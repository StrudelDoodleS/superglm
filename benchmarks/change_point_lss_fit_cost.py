"""Fit cost of a stretch end a SuperLSS fit finds, on freMTPL2: one JSON line for one fit.

The book, the split, the cases and the arms are those of ``change_point_fit_cost.py``, and the
model is ``lss_nb`` of ``books.py``: a negative binomial with terms and an offset on both
parameters. ``--on`` is the parameter the rule is on, or ``both``, at one position. The ruled term
of ``theta`` takes the knots of the mean's.

    uv run python benchmarks/change_point_lss_fit_cost.py --case turn --arm found --rows 125000
    uv run python benchmarks/change_point_lss_fit_cost.py --case turn --arm found --discrete

One process runs one arm, so its peak memory is its own. Threads are not pinned here; pin them on
the command line. ``wall_s`` is around the fit call, after an untimed fit of 60,000 rows that
compiles. ``search_s`` is the part of it spent in the search, ``fits`` the refits the search made,
and ``fit_iterations`` their steps before each was refined on the rows that bind.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
import warnings

import change_point_fit_cost as scalar
import numpy as np
import shape_rules_fit_cost as shapes
from shape_rules_fit_cost import books, fremtpl2_data

import superglm as sg
from superglm.distributional.solver import change_points

ON = {"mean": ("mean",), "theta": ("theta",), "both": ("mean", "theta")}


def build(case, ends, on, discrete, lo=None, hi=None):
    ruled = scalar.RULED[case]
    rules = {"constraint": scalar.rule(case, ends, lo, hi)} if ends else {}
    declared = {name: list(terms) for name, terms in books.CASES["lss_nb"]["predictors"]}
    curve = next(term for term in declared["mean"] if term[1] == ruled)
    for name in on:
        others = [term for term in declared[name] if term[1] != ruled]
        declared[name] = [["s", ruled, curve[2] | rules], *others]
    make = {"s": sg.s, "cat": sg.cat}
    family = sg.NegativeBinomialLS()
    predictors = [
        getattr(family, name)(
            *(make[kind](column, **options) for kind, column, options in terms),
            offset="log_exposure",
        )
        for name, terms in declared.items()
    ]
    return sg.SuperLSS(family, *predictors, discrete=discrete)


class SearchCount:
    """Count the search's refits and their iterations, and time the search."""

    def __init__(self):
        self.fits = self.iterations = 0
        self.seconds = 0.0
        self.originals = {
            name: getattr(change_points, name) for name in ("refit_with_shape_rules", "search")
        }

    def __enter__(self):
        def refit(*args, **kwargs):
            result, record = self.originals["refit_with_shape_rules"](*args, **kwargs)
            self.fits += 1
            self.iterations += record.iterations
            return result, record

        def search(*args, **kwargs):
            started = time.perf_counter()
            try:
                return self.originals["search"](*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - started

        change_points.refit_with_shape_rules = refit
        change_points.search = search
        return self

    def __exit__(self, *exc):
        for name, original in self.originals.items():
            setattr(change_points, name, original)


def run(case, arm, positions, train, test, on, discrete):
    points = [sg.change_point() for _ in range(scalar.POINTS[case])] if arm == "found" else []
    ends = {"found": points, "typed": positions, "none": ()}[arm]
    ruled = train[scalar.RULED[case]]
    span = (ruled.min(), ruled.max()) if arm == "typed" else ()
    to_find = [sg.change_point() for _ in ends]
    warm = train.iloc[: books.CASES["lss_nb"]["warmup"]["rows"]]
    counts = [frame["ClaimNb"].to_numpy(np.float64) for frame in (warm, train, test)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build(case, to_find, ON[on], discrete).fit_reml(warm, counts[0], max_reml_iter=2)
        model = build(case, ends, ON[on], discrete, *span)
        with SearchCount() as searched:
            started = time.perf_counter()
            model.fit_reml(train, counts[1])
            wall = time.perf_counter() - started
        held_out = model.scores(test, counts[2], which=("log",))
    found, result = model.change_points, model.result_
    return {
        "case": case,
        "arm": arm,
        "on": on,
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
        "smoothing_iterations": result.n_smoothing_iter,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "backend": model._model.result.execution_backend_identifier,
        "converged": bool(result.converged),
        "log_likelihood": result.log_likelihood,
        "effective_df": result.total_effective_df,
        "smoothing": dict(model.smoothing_parameters_),
        "test_nll": float(held_out.iloc[:, 0].sum()),
        "commit": shapes.commit(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", required=True, choices=tuple(scalar.RULED))
    parser.add_argument("--arm", required=True, choices=("found", "typed", "none"))
    parser.add_argument("--on", default="mean", choices=tuple(ON))
    parser.add_argument("--positions", default="", help="comma-separated, for --arm typed")
    parser.add_argument("--rows", type=int, default=None, help="total rows used (default: all)")
    parser.add_argument("--data-dir", default=None, help="folder with the freMTPL2 parquet files")
    parser.add_argument("--discrete", action="store_true", help="discretised covariates")
    args = parser.parse_args(argv)
    positions = [float(x) for x in args.positions.split(",") if x]
    wanted = scalar.POINTS[args.case]
    if (args.arm == "typed") != bool(positions) or len(positions) not in (0, wanted):
        parser.error(f"--arm typed takes {wanted} --positions for {args.case}")
    train, test = shapes.load_split(fremtpl2_data.find_data_dir(args.data_dir), args.rows)
    for frame in (train, test):
        frame["log_exposure"] = np.log(frame["Exposure"].to_numpy(np.float64))
    line = run(args.case, args.arm, positions, train, test, args.on, args.discrete)
    print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
