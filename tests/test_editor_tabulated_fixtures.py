"""A fixture for the browser's tabulated laws (``distribution/tabulated.js``).

Each case of ``tests/test_editor_lss_laws.py`` stores its law table, built as the
panel builds it, and 40 probes inside the table's knots, where the browser
evaluates the interpolant rather than its extrapolation: the family's quantile at
``u = logit p'`` on ``[-PROBE_U, PROBE_U]``, its cdf and survival function there,
and its log10 density in the axis coordinate. The node tests hold the browser's
law to the stored ``bound``, the precision every table is built to.

The fixture is current while its probes are the families' values to ``CURRENT`` and
its tables, evaluated here with ``laws.hermite``, meet that bound against the
families now. A table's knots are not compared: another platform's last digits may
move them, or flip a split, without moving anything a user reads.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from superglm.editor.lss.laws import (
    TOLERANCE,
    amount_scale,
    hermite,
    law_moments,
    law_tables,
    log_density,
)
from tests.test_editor_lss_laws import CASES

FIXTURE = Path(__file__).parent / "editor_frontend" / "fixtures" / "tabulated_laws.json"
# The probes reach a chance of about 1e-6 either way, inside the tables' U_LIMIT.
PROBE_U = 13.8
PROBES = 40
# A stored family value must match a fresh one to this, relative: far below the bound, and far
# above the last-digit spread of another libm or SciPy build.
CURRENT = 1e-6


def _family(name: str):
    cls, options, natural = CASES[name]
    family = cls(**options)
    return family, np.asarray([natural], dtype=np.float64), amount_scale(family)


def _values(family, theta, zero: float, log10: bool, u: np.ndarray) -> dict[str, np.ndarray]:
    """The family's chance, quantile, cdf, sf and axis log10 density at ``u = logit p'``."""
    p = np.minimum(zero + (1.0 - zero) * expit(u), np.nextafter(1.0, 0.0))
    rows = np.repeat(theta, len(u), axis=0)
    q = np.asarray(family.quantile(p, rows), dtype=np.float64)
    usable = np.isfinite(q) & (q >= np.finfo(np.float64).tiny if log10 else True)
    at = np.where(usable, q, 1.0)
    cdf = np.asarray(family.cdf(at, rows), dtype=np.float64)
    density = log_density(family, at, rows) / math.log(10.0)
    if log10:
        # The density of log10 Y is f(y) y ln 10.
        density = density + np.log10(at) + math.log10(math.log(10.0))
    return {"p": p, "q": q, "usable": usable, "cdf": cdf, "sf": 1.0 - cdf, "log10_density": density}


def _iqr(family, theta, zero: float) -> float:
    quartiles = np.array([0.269, 0.731])
    ends = np.asarray(family.quantile(zero + (1 - zero) * quartiles, theta[[0, 0]]))
    return float(ends[1] - ends[0])


def _case(name: str) -> dict:
    family, theta, scale = _family(name)
    table = law_tables(family, theta, scale=scale, tolerance=TOLERANCE)[0]
    table["mean"] = law_moments(family, theta, scale=scale)[0]["mean"]
    log10 = scale == "log10"
    u = np.linspace(-PROBE_U, PROBE_U, PROBES)
    values = _values(family, theta, table["zero"], log10, u)
    # A probe is kept where the family's quantile could be a knot, inside the knots.
    inside = values["usable"] & (u >= table["u"][0]) & (u <= table["u"][-1])
    fields = ("p", "q", "cdf", "sf", "log10_density")
    probes = [
        {"u": float(u[i]), **{key: float(values[key][i]) for key in fields}}
        for i in np.flatnonzero(inside)
    ]
    iqr = None if log10 else _iqr(family, theta, table["zero"])
    return {"name": name, "scale": scale, "iqr": iqr, "table": table, "probes": probes}


def _content() -> dict:
    return {"bound": 2 * TOLERANCE, "cases": [_case(name) for name in CASES]}


def _close(stored, fresh, *, floor: float = 0.0) -> bool:
    return stored == pytest.approx(fresh, rel=CURRENT, abs=CURRENT * floor)


def _table_errors(case: dict) -> tuple[float, float]:
    """The stored table's largest quantile and chance errors, against the family now.

    They are measured at the probes and at 15 interior points of every interval, where the
    family's quantile is a normal number on log10. The quantile error is relative, to
    ``max(|Q|, iqr)`` on linear; the chance error is in ``u = logit p'``, from the family's cdf
    at the table's quantile, as ``tests/test_editor_lss_laws.py`` measures them.
    """
    family, theta, scale = _family(case["name"])
    table, log10 = case["table"], case["scale"] == "log10"
    zero = table["zero"]
    knots, t, d = (np.asarray(table[key]) for key in ("u", "t", "slope"))
    interior = knots[:-1, None] + np.diff(knots)[:, None] * (np.arange(1, 16) / 16)
    x = np.concatenate([[probe["u"] for probe in case["probes"]], interior.ravel()])
    values = _values(family, theta, zero, log10, x)
    x, q = x[values["usable"]], values["q"][values["usable"]]
    i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    t_hat = hermite(knots[i], knots[i + 1], t[i], t[i + 1], d[i], d[i + 1], x)
    q_hat = 10.0**t_hat if log10 else t_hat
    if log10:
        q_error = np.abs(q_hat - q) / q
    else:
        q_error = np.abs(q_hat - q) / np.maximum(np.abs(q), _iqr(family, theta, zero))
    cdf = np.asarray(family.cdf(q_hat, np.repeat(theta, len(x), axis=0)), dtype=np.float64)
    below, above = (cdf - zero) / (1.0 - zero), (1.0 - cdf) / (1.0 - zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_hat = np.where(x > 0, np.log1p(-above) - np.log(above), np.log(below) - np.log1p(-below))
    return float(q_error.max()), float(np.abs(u_hat - x).max())


def _assert_current(stored: dict) -> None:
    """The stored fixture still describes the families: its probes are the families' values,
    and its tables meet the bound against them. Knots, slopes and errors are not compared, so
    another platform's last digits, or a split decision they flip, change nothing here."""
    assert stored["bound"] == 2 * TOLERANCE
    assert [case["name"] for case in stored["cases"]] == list(CASES)
    for case in stored["cases"]:
        name = case["name"]
        family, theta, scale = _family(name)
        assert case["scale"] == scale, name
        assert len(case["probes"]) >= PROBES // 2, name
        zero = case["table"]["zero"]
        fresh_table = law_tables(family, theta, scale=scale, tolerance=TOLERANCE)[0]
        assert _close(zero, fresh_table["zero"], floor=1e-6), name
        mean = law_moments(family, theta, scale=scale)[0]["mean"]
        stored_mean = case["table"]["mean"]
        assert _close(stored_mean, mean) if isinstance(mean, float) else stored_mean == mean, name
        log10 = scale == "log10"
        iqr = None if log10 else _iqr(family, theta, zero)
        assert (case["iqr"] is None) if log10 else _close(case["iqr"], iqr), name
        x = np.array([probe["u"] for probe in case["probes"]])
        values = _values(family, theta, zero, log10, x)
        assert values["usable"].all(), name
        for key in ("p", "q", "cdf", "sf", "log10_density"):
            # q on linear is held to its row's spread; a log10 density to an absolute 1e-6.
            floor = {"q": 0.0 if log10 else iqr, "log10_density": 1.0}.get(key, 0.0)
            for probe, value in zip(case["probes"], values[key].tolist(), strict=True):
                assert _close(probe[key], value, floor=floor), (name, probe["u"], key)
        q_error, u_error = _table_errors(case)
        assert q_error <= stored["bound"] and u_error <= stored["bound"], (name, q_error, u_error)


def test_tabulated_fixture_is_current():
    if os.environ.get("SUPERGLM_WRITE_FIXTURES") == "1":
        FIXTURE.write_text(json.dumps(_content(), allow_nan=False) + "\n")
    stored = json.loads(FIXTURE.read_text())
    _assert_current(stored)
    assert len({case["name"].split("[")[0] for case in stored["cases"]}) >= 10


def test_a_stored_table_that_misses_the_bound_is_not_current():
    stored = json.loads(FIXTURE.read_text())
    case = next(case for case in stored["cases"] if case["name"] == "LogNormalLS")
    slope = case["table"]["slope"]
    slope[len(slope) // 2] *= 1.5
    assert _table_errors(case)[0] > stored["bound"]
    with pytest.raises(AssertionError):
        _assert_current(stored)
