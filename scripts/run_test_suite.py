"""Run the test suite the way CI does, locally or on a CI shard.

Stage 1 runs every selected test not marked ``threads`` under pytest-xdist,
with one worker per logical CPU and each worker pinned to one BLAS, OpenMP
and numba thread. Unpinned workers each start a full thread pool and
oversubscribe the machine. Each test file stays on one worker so its shared
fixtures are built once, and the longest files start first. Stage 2 runs the
``threads`` tests serially with the default thread pools, whatever the calling
shell pinned, because they assert on thread counts or need a pool with more
than one thread.

    uv run python scripts/run_test_suite.py                  # the full suite
    uv run python scripts/run_test_suite.py -m "not slow"    # the quick pass
    uv run python scripts/run_test_suite.py --splits 4 --group 1   # a CI shard

``--splits N --group G`` runs one of ``N`` groups of whole test files,
balanced by the seconds recorded in ``.test_durations``. A file without a
record is given the median recorded file duration.

Every other argument goes to both stages; no ``--`` separator is needed, so
the same command line works under PowerShell. Select tests with ``-m`` or
``-k``: the runner runs ``tests/``, so it refuses a file path or node ID.
It passes every test file to pytest by name, so ``--ignore`` has no effect and
is refused; use ``--deselect PATH`` instead.
``--files-from PATH`` runs the test files ``PATH`` lists, one per line,
instead of ``tests/`` (``scripts/pre_push.py`` passes its selection so).
A junit report from stage 2 is written beside stage 1's (``-threads``
suffix), whether it is named here or in ``PYTEST_ADDOPTS``. One named in
the pytest config file is not renamed, so stage 2 would overwrite stage
1's; this repository's config names none. Coverage from stage 2 is
appended to stage 1's. Both stages need the ``dev`` extra's plugins
loaded: both pass ``-n``, which pytest-xdist defines, and stage 2 also
passes ``--cov-append``, which pytest-cov defines. Neither stage inherits
``SUPERGLM_BLAS_THREADS``, so the solver's BLAS cap follows its automatic
policy throughout.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

PINNED_POOLS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    # superglm's own worker pool (``_parallel``): the data-rank factor's leaves
    # and every Gram assembly, so stage 1 runs both serially; the pooled path
    # is reached only through the tests' explicit overrides.
    "SUPERGLM_N_JOBS",
)
# The solver's own BLAS cap: a caller's value would widen a pinned worker's
# pool inside every fit, or change what the threads tests see.
SOLVER_BLAS_OVERRIDE = "SUPERGLM_BLAS_THREADS"
DEFAULT_MARKERS = "not browser and not docs"
JUNIT_OPTIONS = ("--junitxml", "--junit-xml")
NO_TESTS_COLLECTED = 5
ROOT = Path(__file__).resolve().parents[1]


def _beside(path: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}-threads{ext or '.xml'}"


def _junit_beside(args: list[str]) -> list[str]:
    """``args`` with every junit report path moved beside the original."""
    arguments, rename_next = [], False
    for arg in args:
        if rename_next:
            arg, rename_next = _beside(arg), False
        elif arg in JUNIT_OPTIONS:
            rename_next = True
        elif arg.startswith(tuple(f"{option}=" for option in JUNIT_OPTIONS)):
            option, _, path = arg.partition("=")
            arg = f"{option}={_beside(path)}"
        arguments.append(arg)
    return arguments


def _threads_arguments(passthrough: list[str]) -> list[str]:
    """Stage 2's arguments: its junit report beside stage 1's, coverage appended."""
    # Coverage may be enabled here, in PYTEST_ADDOPTS or in the pytest config;
    # appending keeps stage 1's data in every case and does nothing without it.
    return ["--cov-append", *_junit_beside(passthrough)]


def test_files(root: Path = ROOT) -> list[str]:
    """Return sorted POSIX paths under ``tests/`` matching pytest's default file patterns."""
    found = {path for name in ("test_*.py", "*_test.py") for path in (root / "tests").rglob(name)}
    return sorted(path.relative_to(root).as_posix() for path in found)


def longest_first(files: Iterable[str], recorded: Mapping[str, float]) -> dict[str, float]:
    """Map each file to its total seconds from per-test ``recorded`` times, longest first.

    Unrecorded files take the median recorded file total; ties break by path name.
    """
    seconds: dict[str, float] = {}
    for test, time in recorded.items():
        name = test.partition("::")[0]
        seconds[name] = seconds.get(name, 0.0) + time
    unrecorded = statistics.median(seconds.values()) if seconds else 0.0
    timed = {name: seconds.get(name, unrecorded) for name in files}
    return dict(sorted(timed.items(), key=lambda item: (-item[1], item[0])))


def divide(seconds: Mapping[str, float], splits: int) -> list[list[str]]:
    """Assign files in order to ``splits`` groups, each to the group with the fewest seconds."""
    groups: list[list[str]] = [[] for _ in range(splits)]
    totals = [0.0] * splits
    for name, time in seconds.items():
        emptiest = totals.index(min(totals))
        groups[emptiest].append(name)
        totals[emptiest] += time
    return groups


def stage_commands(
    markers: str, passthrough: list[str], tests: str
) -> list[tuple[list[str], bool]]:
    """Return the two pytest commands for ``tests`` and whether each pins its thread pools."""
    base = [sys.executable, "-m", "pytest", tests, "-q", "--maxfail=0"]
    parallel = [*base, "-m", f"({markers}) and not threads", "-n", "logical"]
    # Keep the longest-first file order; by default xdist runs files with the most tests first.
    parallel += ["--dist", "loadfile", "--no-loadscope-reorder"]
    threaded = [*base, "-m", f"({markers}) and threads"]
    return [
        ([*parallel, *passthrough], True),
        # Last, so a -n from the arguments or PYTEST_ADDOPTS cannot distribute it.
        ([*threaded, *_threads_arguments(passthrough), "-n", "0"], False),
    ]


def stage_environment(pinned: bool, base: Mapping[str, str]) -> dict[str, str]:
    """The caller's environment without its pool or solver-cap settings.

    When ``pinned``, every pool is then set to one thread. Otherwise (stage 2)
    a junit report named in ``PYTEST_ADDOPTS``, which pytest reads as
    arguments, moves beside stage 1's as well.
    """
    inherited = (*PINNED_POOLS, SOLVER_BLAS_OVERRIDE)
    environment = {key: value for key, value in base.items() if key not in inherited}
    if pinned:
        environment.update(dict.fromkeys(PINNED_POOLS, "1"))
    elif "PYTEST_ADDOPTS" in environment:
        addopts = shlex.split(environment["PYTEST_ADDOPTS"])
        environment["PYTEST_ADDOPTS"] = shlex.join(_junit_beside(addopts))
    return environment


# Options that take a separate value, which may itself be a path (``--deselect
# tests/x.py``) and so is not a test this runner would add. Any other option's
# value can be joined to it with ``=``.
VALUE_OPTIONS = frozenset(
    {
        "-k",
        "-m",
        "-p",
        "-o",
        "-c",
        "-n",
        "-W",
        "-r",
        "--deselect",
        "--junitxml",
        "--junit-xml",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--config-file",
        "--override-ini",
        "--cov",
        "--cov-report",
        "--cov-config",
        "--cov-fail-under",
        "--log-file",
        "--durations",
        "--durations-min",
        "--maxfail",
        "--dist",
        "--timeout",
    }
)


def _looks_like_tests(arg: str) -> bool:
    return (
        "::" in arg or arg.endswith(".py") or arg.rstrip("/") == "tests" or arg.startswith("tests/")
    )


def named_tests(passthrough: list[str]) -> list[str]:
    """Arguments that name test files or node IDs, which this runner cannot honour.

    Both stages run all of ``tests/``, so a file named here would be run beside
    the whole suite rather than instead of it. A value following an option in
    ``VALUE_OPTIONS`` is that option's, not a test.
    """
    named, previous = [], None
    for arg in passthrough:
        if not arg.startswith("-") and previous not in VALUE_OPTIONS and _looks_like_tests(arg):
            named.append(arg)
        previous = arg
    return named


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Only -m: pytest's own --markers lists the registered markers.
    parser.add_argument("-m", dest="markers", default=DEFAULT_MARKERS, help="pytest -m expression")
    parser.add_argument(
        "--files-from", type=Path, help="run the test files this file lists instead of tests/"
    )
    parser.add_argument(
        "--splits", type=int, help="divide the test files into this many balanced groups"
    )
    parser.add_argument("--group", type=int, help="group of test files to run, from 1 to --splits")
    # Drop "--" before parsing: a -m after it would reach pytest and override both stages.
    argv = [arg for arg in (sys.argv[1:] if argv is None else argv) if arg != "--"]
    args, passthrough = parser.parse_known_args(argv)
    whole = args.splits is None and args.group is None
    splits, group = (1, 1) if whole else (args.splits or 0, args.group or 0)
    if not 1 <= group <= splits:
        parser.error("pass --splits and --group together, with --group from 1 to --splits")
    if any(arg.startswith("--ignore") for arg in passthrough):
        parser.error(
            "--ignore and --ignore-glob have no effect because every test file is passed by name; "
            "use --deselect=PATH instead"
        )
    named = named_tests(passthrough)
    if named:
        parser.error(
            f"it always runs all of tests/, so {', '.join(named)} would run beside the whole "
            "suite; select with -k or -m, give an option's path value as --option=value, or run "
            "`uv run python -m pytest <file>` directly"
        )
    if args.files_from is not None:
        files = args.files_from.read_text(encoding="utf-8").split()
    else:
        files = test_files()
    recorded = json.loads((ROOT / ".test_durations").read_text(encoding="utf-8"))
    files = divide(longest_first(files, recorded), splits)[group - 1]
    if not files:
        return NO_TESTS_COLLECTED
    with tempfile.TemporaryDirectory() as scratch:
        # Pass the paths via an @file: listing every test file on the command line nears
        # Windows' length limit.
        listed = Path(scratch) / "files.txt"
        listed.write_text("\n".join(files) + "\n", encoding="utf-8")
        codes = [
            subprocess.call(command, cwd=ROOT, env=stage_environment(pinned, os.environ))
            for command, pinned in stage_commands(args.markers, passthrough, f"@{listed}")
        ]
    # Either stage may be empty (a shard without ``threads`` tests, a threads-only
    # selection); both empty means the selection matched nothing.
    if all(code == NO_TESTS_COLLECTED for code in codes):
        return NO_TESTS_COLLECTED
    failed = [code for code in codes if code not in (0, NO_TESTS_COLLECTED)]
    if not failed:
        return 0
    return failed[0] if failed[0] > 0 else 1  # a signal (negative code) is a failure too


if __name__ == "__main__":
    sys.exit(main())
