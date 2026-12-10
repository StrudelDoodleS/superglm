"""Build the figures and numbers for *A rule on an interaction* in the how-to *Interactions*.

Every model is a binned Poisson frequency on every row of the French motor book ``freMTPL2``,
with the same main effects and one interaction, with the interaction's rule and without it::

    uv run python scripts/fetch_fremtpl.py --dest data/
    uv run python docs/scripts/interaction_rules_figures.py
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
from fremtpl2_data import load_corrected_freq  # noqa: E402

C = sg.Constraint.fit
BANDS = ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"]
# One policy, whose other columns every ratio holds fixed.
POLICY = dict(DrivAge=40.0, VehAge=5.0, VehPower=6.0, BonusMalus=50.0, LogDensity=5.0)
POLICY |= dict(VehGas="Diesel", Region="R24", VehBrand="B1", AgeBand="31-40")


def load(data_dir):
    """The rating factors and the claims per year of every policy, and its years."""
    df = load_corrected_freq(str(data_dir)).reset_index(drop=True)
    X = df[["VehGas", "Region", "VehBrand"]].astype(str)
    for column, top in dict(DrivAge=85, VehAge=20, VehPower=12, BonusMalus=120).items():
        X[column] = df[column].clip(upper=top).astype(float)
    X["LogDensity"] = np.log(df.Density.astype(float))
    edges = [17, 20, 25, 30, 40, 50, 60, 70, 200]
    X["AgeBand"] = pd.cut(df.DrivAge, edges, labels=BANDS).astype(str)
    years = df.Exposure.to_numpy(float)
    return X, df.ClaimNb.to_numpy(float) / years, years


def fits(book, first, second, rule):
    """The book's frequency with one interaction, without ``rule`` and with it."""
    X, y, years = book
    knots = dict(DrivAge=8, VehAge=8, VehPower=6, BonusMalus=8, LogDensity=8)
    terms = {column: sg.s(column, k=k) for column, k in knots.items()}
    terms |= {column: sg.cat(column, base=POLICY[column]) for column in X.columns[:3]}
    if first == "AgeBand":
        del terms["DrivAge"]
        basis = sg.OrderedCategorical(order=BANDS, base="31-40", basis=sg.Spline(k=7))
        terms["AgeBand"] = sg.term("AgeBand", basis)
    models = []
    for each in (None, rule):
        crossed = sg.interaction(terms[first], terms[second], constraint=each)
        model = sg.SuperGLM(
            family="poisson", terms=[*terms.values(), crossed], selection_penalty=0.0, discrete=True
        )
        models.append(model.fit_reml(X, y, sample_weight=years))
    print(f"\n{first} by {second}: {rule}")
    print("deviance without and with:", *(f"{model.result.deviance:,.1f}" for model in models))
    text = "".join(line.strip("║").strip() + " " for line in str(models[1].summary()).splitlines())
    print(text[text.index("mono=") :][:120])
    return models


def ratio(model, column, high, low, along, at):
    """The prediction at one value of ``column`` over that at another, at each value of ``along``."""
    rows = pd.DataFrame({**POLICY, along: at})
    return model.predict(rows.assign(**{column: high})) / model.predict(
        rows.assign(**{column: low})
    )


def show(at, curves):
    print(pd.DataFrame(dict(zip(["at", "without", "with"], [at, *curves]))).round(3).to_string())


def draw(name, at, curves, xlabel, ylabel, title, bounds=()):
    """One curve without the rule and one with it."""
    with plt.style.context(str(ROOT / "docs" / "_static" / "superglm.mplstyle")):
        fig, ax = plt.subplots(figsize=(8.0, 3.8))
        for bound in (1.0, *bounds):
            ax.axhline(bound, color="#8a8a8a", linewidth=0.8, linestyle="-" if bound == 1 else "--")
        ax.plot(at, curves[0], color="#8a8a8a", label="Without the rule")
        ax.plot(at, curves[1], color="#257de0", label="With the rule")
        if at[0] < 10:
            ax.set_xscale("log")
            ticks = [1, 10, 100, 1_000, 10_000]
            ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
            ax.minorticks_off()
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.legend(loc="best")
        fig.savefig(ROOT / "docs" / "images" / "interaction-rules" / f"{name}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    book = load(parser.parse_args().data_dir)
    power = "The extra for a powerful car, by "

    models = fits(book, "VehPower", "DrivAge", C.decreasing_differences)
    ages = np.arange(18, 86)
    curves = [ratio(model, "VehPower", 10.0, 5.0, "DrivAge", ages) for model in models]
    show(ages[[0, 32, 62]], [curve[[0, 32, 62]] for curve in curves])
    labels = "Driver's age", "Power 10 over power 5", power + "the driver's age"
    draw("decreasing_differences", ages, curves, *labels)

    models = fits(book, "VehPower", "LogDensity", C.increasing_differences)
    density = np.r_[10, 1_000, np.geomspace(1, 27_000, 120)]
    curves = [
        ratio(model, "VehPower", 10.0, 5.0, "LogDensity", np.log(density)) for model in models
    ]
    show(density[[0, 1, -1]], [curve[[0, 1, -1]] for curve in curves])
    labels = (
        "People per square kilometre",
        "Power 10 over power 5",
        power + "how built-up the area is",
    )
    draw("increasing_differences", density[2:], [curve[2:] for curve in curves], *labels)

    models = fits(book, "DrivAge", "Region", C.cap(0.8, 1.25))
    terms = [model.term_inference("DrivAge:Region") for model in models]
    curves = [term.per_level["R94"]["relativity"] for term in terms]
    show([18, 40], [np.interp([18, 40], terms[0].x, curve) for curve in curves])
    labels = "Driver's age", "Interaction's relativity"
    title = "The interaction of age and region, in Corsica (R94)"
    draw("cap", terms[0].x, curves, *labels, title, bounds=(0.8, 1.25))

    models = fits(book, "AgeBand", "Region", C.max_step(0.1))
    show(BANDS, [ratio(model, "Region", "R94", "R24", "AgeBand", BANDS) for model in models])


if __name__ == "__main__":
    main()
