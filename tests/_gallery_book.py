"""The model-checking gallery's simulated motor book, ported for the stage-5 lesson tests.

Policies carry a driver age, a vehicle power, a region and an exposure; claim counts are
Poisson with a driver-age by vehicle-power interaction, and claim amounts follow a splice at
``U = 25,000``: a log-normal body whose median and spread fall with age, truncated at ``U``,
and above it, with probability ``q(age, power)``, a generalized Pareto excess (shape 0.3)
whose scale falls with age. ``book(seed)`` draws exactly the frames of the gallery's
``book.py`` for the same seed (the same generator calls in the same order); the lessons fit on
``book(SEED)`` and score on ``book(SEED + 1)``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import special, stats

SEED = 20261130
N_POLICIES = 120_000
U = 25_000.0
TAIL_SHAPE = 0.3
REGIONS = ("A", "B", "C", "D", "E")
REGION_P = (0.30, 0.25, 0.20, 0.15, 0.10)
REGION_REL = {"A": 1.00, "B": 1.15, "C": 0.90, "D": 1.30, "E": 0.80}


def _young(age, tau):
    return np.exp(-(np.asarray(age, dtype=float) - 18.0) / tau)


def log_rate(age, power, region):
    """Expected claims per policy-year, on the log scale."""
    age, power = np.asarray(age, dtype=float), np.asarray(power, dtype=float)
    relativity = np.vectorize(REGION_REL.get)(np.asarray(region))
    f_age = 0.9 * _young(age, 7.0) + 0.15 * ((age - 45.0) / 30.0) ** 2
    f_power = 0.05 * (power - 7.0)
    f_both = 0.45 * _young(age, 9.0) * (power - 7.0) / 4.0
    return math.log(0.075) + f_age + f_power + f_both + np.log(relativity)


def _body_median(age):
    return 1500.0 * (1.0 + 0.5 * _young(age, 10.0))


def _body_sigma(age):
    return 0.85 + 0.45 * _young(age, 9.0)


def _exceed_prob(age, power):
    return special.expit(-4.6 + 1.3 * _young(age, 9.0) + 0.12 * (np.asarray(power, float) - 7.0))


def _tail_scale(age):
    return 12_000.0 * (1.0 + 0.6 * _young(age, 12.0))


def draw_amounts(rng: np.random.Generator, age: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Claim amounts from the spliced truth, in the gallery's order of generator calls."""
    n = len(age)
    big = rng.random(n) < _exceed_prob(age, power)
    amount = np.empty(n)
    reach = stats.norm.cdf((np.log(U) - np.log(_body_median(age[~big]))) / _body_sigma(age[~big]))
    v = rng.random(int((~big).sum())) * reach
    amount[~big] = _body_median(age[~big]) * np.exp(_body_sigma(age[~big]) * stats.norm.ppf(v))
    amount[big] = U + stats.genpareto.rvs(
        TAIL_SHAPE, scale=_tail_scale(age[big]), size=int(big.sum()), random_state=rng
    )
    return amount


@lru_cache(maxsize=4)
def book(seed: int = SEED, n: int = N_POLICIES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(policies, claims)`` of one simulated book."""
    rng = np.random.default_rng(seed)
    age = 18.0 + 67.0 * rng.beta(1.6, 2.4, n)
    power = np.clip(4.0 + rng.gamma(1.6 + (age - 18.0) / 15.0, 1.2), 4.0, 15.0)
    region = rng.choice(np.array(REGIONS), size=n, p=REGION_P)
    exposure = np.clip(rng.beta(4.0, 1.2, n), 0.1, 1.0)
    mu = np.exp(log_rate(age, power, region)) * exposure
    count = rng.poisson(mu)
    policies = pd.DataFrame(
        {
            "driver_age": age,
            "vehicle_power": power,
            "region": pd.Categorical(region, categories=REGIONS),
            "exposure": exposure,
            "claims": count,
        }
    )
    index = np.repeat(np.arange(n), count)
    claims = policies.iloc[index][["driver_age", "vehicle_power", "region"]].reset_index(drop=True)
    claims["policy"] = index
    claims["amount"] = draw_amounts(
        rng, claims["driver_age"].to_numpy(), claims["vehicle_power"].to_numpy()
    )
    return policies, claims


def severity_lss(claims: pd.DataFrame, *, spread_by_age: bool = True):
    """The lessons' log-normal severity: mean (and optionally spread) smooth in driver age."""
    import superglm as sg

    family = sg.LogNormalLS()
    scale = family.scale(sg.s("driver_age", kind="cr", k=8)) if spread_by_age else family.scale()
    model = sg.SuperLSS(family, family.mean(sg.s("driver_age", kind="cr", k=10)), scale)
    return model.fit_reml(claims[["driver_age"]], claims["amount"].to_numpy())


def splice(claims: pd.DataFrame, *, age: bool = True):
    """The lessons' splice at ``U``: log-normal body, binomial exceedance, GPD tail.

    ``age=False`` is lesson 16's variant fitted on vehicle power alone.
    """
    import superglm as sg

    body, tail = sg.LogNormalLS(), sg.GeneralizedParetoLSS()
    column = "driver_age" if age else "vehicle_power"
    exceedance = [sg.s("vehicle_power", kind="cr", k=6)]
    if age:
        exceedance.insert(0, sg.s("driver_age", kind="cr", k=6))
    model = sg.Splice.from_models(
        threshold=U,
        body=sg.SuperLSS(
            body, body.mean(sg.s(column, kind="cr", k=8)), body.scale(sg.s(column, kind="cr", k=6))
        ),
        exceedance=sg.SuperGLM(family="binomial", terms=exceedance),
        tail=sg.SuperLSS(tail, tail.scale(sg.s(column, kind="cr", k=5)), tail.shape()),
    )
    return model.fit_reml(claims[["driver_age", "vehicle_power"]], claims["amount"].to_numpy())
