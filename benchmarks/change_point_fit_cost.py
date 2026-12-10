"""Fit cost of a stretch end the fit finds, on freMTPL2: one JSON line for one fit.

The book, the split and the held-out scores are those of ``shape_rules_fit_cost.py``: Poisson
claim counts, log link, ``log(Exposure)`` offset. One spline of 12 interior knots carries the
rule, and the other terms carry none:

    turn  DrivAge falls up to one change point and rises from it
    knee  VehAge falls up to one change point and is level from it
    two   DrivAge falls up to one, is level up to another, and rises from that

Each has three arms: ``found`` (the fit finds the positions), ``typed`` (the same rule at
``--positions``, which the line of ``found`` gives), and ``none`` (that term without its rule).
A position at an end of the input's range, or two in one place, leave a stretch of the rule
empty, and ``typed`` is the rule without it.

    uv run python benchmarks/change_point_fit_cost.py --case turn --arm found --rows 125000
    uv run python benchmarks/change_point_fit_cost.py --case turn --arm found --discrete

One process runs one arm, so its peak memory is its own. Threads are not pinned here; pin them on
the command line. ``wall_s`` is around the fit call, after an untimed fit of 3,000 rows that
compiles; it finds its positions, since those rows may not reach the typed ones. ``search_s`` is the part of it spent in the search, which starts from the fit without
the rule. ``fits`` and ``fit_iterations`` count the search's constrained fits; each reads the rows
once more than it iterates.
"""

from __future__ import annotations

import argparse
import functools
import json
import operator
import resource
import time
import warnings

import shape_rules_fit_cost as shapes
from shape_rules_fit_cost import books, fremtpl2_data

from superglm import Categorical, Constraint, PSpline, change_point
from superglm.model import change_point_ops

RULED = {"turn": "DrivAge", "knee": "VehAge", "two": "DrivAge"}
POINTS = {"turn": 1, "knee": 1, "two": 2}


def stretched(kind, start, stop):
    """The rule ``kind`` from ``start`` to ``stop``, each None where it runs on to the end."""
    if None not in (start, stop):
        return kind.within(start, stop)
    if start is None:
        return kind if stop is None else kind.below(stop)
    return kind.above(start)


def rule(case, ends, lo=None, hi=None):
    """The rule of ``case``, its stretches ending at ``ends``, with none of no length.

    ``lo`` and ``hi`` are the ends of the input's range, and None where ``ends`` are to be found.
    """
    fit = Constraint.fit
    kinds = {
        "turn": (fit.decreasing, fit.increasing),
        "knee": (fit.decreasing, fit.flat),
        "two": (fit.decreasing, fit.flat, fit.increasing),
    }[case]
    stretches = [
        stretched(kind, None if start == lo else start, None if stop == hi else stop)
        for kind, start, stop in zip(kinds, (lo, *ends), (*ends, hi))
        if start != stop
    ]
    return functools.reduce(operator.and_, stretches)


def build_features(case, ends, lo=None, hi=None):
    tempered = {"knot_strategy": "quantile_tempered", "knot_alpha": 0.2}
    splines = {
        "DrivAge": {"n_knots": 12},
        "VehAge": {"n_knots": 12, **tempered},
        "BonusMalus": {"n_knots": 12, **tempered},
        "LogDensity": {"n_knots": 8},
        "VehPower": {"n_knots": 6},
    }
    if ends:
        splines[RULED[case]]["constraint"] = rule(case, ends, lo, hi)
    return {
        **{name: PSpline(**spline) for name, spline in splines.items()},
        "Region": Categorical(),
        "VehBrand": Categorical(),
    }


class SearchCount:
    """Count the search's fits and their iterations, and time the search."""

    def __init__(self):
        self.fits = self.iterations = 0
        self.seconds = 0.0
        self.originals = {
            name: getattr(change_point_ops, name) for name in ("fit_irls_direct", "search")
        }

    def __enter__(self):
        def solve(*args, **kwargs):
            output = self.originals["fit_irls_direct"](*args, **kwargs)
            if not kwargs.get(
                "compute_rank_info", True
            ):  # the last one publishes, and fits nothing
                self.fits += 1
                self.iterations += int(output[0].n_iter)
            return output

        def search(*args, **kwargs):
            started = time.perf_counter()
            try:
                return self.originals["search"](*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - started

        change_point_ops.fit_irls_direct = solve
        change_point_ops.search = search
        return self

    def __exit__(self, *exc):
        for name, original in self.originals.items():
            setattr(change_point_ops, name, original)


def run(case, arm, positions, train, test, method, discrete):
    points = [change_point() for _ in range(POINTS[case])] if arm == "found" else []
    ends = {"found": points, "typed": positions, "none": ()}[arm]
    ruled = train[RULED[case]]
    span = (ruled.min(), ruled.max()) if arm == "typed" else ()
    to_find = [change_point() for _ in ends]
    warm = train.iloc[: shapes.WARMUP_ROWS]
    few = {"max_reml_iter": 2} if method == "fit_reml" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shapes.fit_model(build_features(case, to_find), warm, method, discrete, **few)
        with SearchCount() as searched, shapes.QPCount() as qp:
            features = build_features(case, ends, *span)
            model, wall = shapes.fit_model(features, train, method, discrete)
        held_out = books.glm_results(shapes.SPEC, model, test)
    found = model.change_points
    profile = getattr(model, "_reml_profile", None) or {}
    return {
        "case": case,
        "arm": arm,
        "method": method,
        "discrete": discrete,
        "rows": len(train),
        "test_rows": len(test),
        "wall_s": wall,
        "search_s": searched.seconds,
        "positions": [f.position for f in found] or list(ends),
        "about_as_well": [list(f.about_as_well) for f in found],
        "combinations": found[0].combinations if found else 0,
        "fits": searched.fits,
        "fit_iterations": searched.iterations,
        "smoothing_iterations": profile.get("irls_iters"),
        "published_iterations": model.result.n_iter,
        "qp_calls": qp.calls,
        "qp_iterations": qp.iterations,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "backend": model.result.direct_backend,
        "converged": bool(model.result.converged),
        "deviance": model.result.deviance,
        "effective_df": model.result.effective_df,
        "smoothing": getattr(model, "_reml_lambdas", None),
        "test_deviance": held_out["test_deviance"],
        "test_nll": held_out["test_nll"],
        "gini": held_out["gini"],
        "commit": shapes.commit(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", required=True, choices=tuple(RULED))
    parser.add_argument("--arm", required=True, choices=("found", "typed", "none"))
    parser.add_argument("--positions", default="", help="comma-separated, for --arm typed")
    parser.add_argument("--rows", type=int, default=None, help="total rows used (default: all)")
    parser.add_argument("--data-dir", default=None, help="folder with the freMTPL2 parquet files")
    parser.add_argument("--method", default="fit_reml", choices=("fit_reml", "fit"))
    parser.add_argument("--discrete", action="store_true", help="discretised covariates")
    args = parser.parse_args(argv)
    positions = [float(x) for x in args.positions.split(",") if x]
    if (args.arm == "typed") != bool(positions) or len(positions) not in (0, POINTS[args.case]):
        parser.error(f"--arm typed takes {POINTS[args.case]} --positions for {args.case}")
    train, test = shapes.load_split(fremtpl2_data.find_data_dir(args.data_dir), args.rows)
    line = run(args.case, args.arm, positions, train, test, args.method, args.discrete)
    print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
