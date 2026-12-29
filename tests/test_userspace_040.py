"""Never break userspace: what v0.40.0 accepted keeps working (the 0.41 audit's guard).

The fixtures in ``fixtures/saved_v0_40_0`` were written by the v0.40.0 release
(commit 542f5826) with ``scripts/make_saved_v040_fixtures.py``.  A model saved
by that release loads, predicts what it predicted then, and refits.

``fixtures/release_differential_v0_40_0.jsonl`` holds v0.40.0's outcomes on the
release differential's compact subset (``benchmarks/release_differential.py
run --subset`` on 542f5826): every case converged there, so each must converge
here, at an objective and held-out results no worse than the harness's
tolerances.

``fixtures/release_differential_history_v0_39_0.jsonl`` holds v0.39.0's outcomes
on the three history cases rows 2, 3 and 13 of the release-history sweep. It was
produced on the v0.39.0 release (tag commit 30167bfb), installed non-editable
into a venv from its frozen lock (``git archive v0.39.0``, ``uv sync --frozen
--no-dev --no-editable``), by running this branch's harness with that venv's
interpreter: ``python benchmarks/release_differential.py run --only '^hist/'
--out FILE``. The harness needs only the public API, so no shim was used; the
three rows were kept from the output. Rerunning it reproduces the file's
objectives and held-out deviances bit for bit.

``fixtures/saved_v0_17_0``, ``saved_v0_18_0`` and ``saved_v0_25_0`` hold small
models those releases saved (the same script, run with each release): one per
class and era of a term that gained predict-time state after its saver, which
the 0.41 audit found failing at predict until ``__setstate__`` gave it the
state its saver scored with.
"""

from __future__ import annotations

import json
import lzma
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from benchmarks import release_differential

from superglm import NegativeBinomialLS, SuperLSS
from superglm._group_matrix import _group_matrix_centered

from .test_saved_fs_models import assert_predicts_as_saved

FIXTURES = Path(__file__).parent / "fixtures" / "saved_v0_40_0"
GLM_RECORDS = sorted(path.stem for path in FIXTURES.glob("glm_*.pkl")) + ["sklearn_regressor"]


def _load(name: str) -> dict:
    with open(FIXTURES / f"{name}.pkl", "rb") as handle:
        return pickle.load(handle)


def test_the_fixture_set_covers_every_saved_glm_route() -> None:
    assert len(GLM_RECORDS) == 11


@pytest.mark.parametrize("name", GLM_RECORDS)
def test_a_model_saved_by_v0_40_0_loads_predicts_and_refits(name: str) -> None:
    """Predictions are v0.40.0's within two evaluations' rounding
    (``assert_predicts_as_saved``), and the loaded model refits the same data
    with the fit method that made it."""
    record = _load(name)
    assert record["version"] == "0.40.0"
    loaded, frame, y = record["model"], record["frame"], record["y"]
    model = getattr(loaded, "_model", loaded)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model is loaded:
            assert_predicts_as_saved(model, frame, record["prediction"])
        else:  # the sklearn wrapper predicts through its SuperGLM
            np.testing.assert_array_equal(loaded.predict(frame), model.predict(frame))
            assert_predicts_as_saved(model, frame, record["prediction"])
        assert str(model.summary())
        getattr(loaded, record["fit"])(frame, y)
    assert np.all(np.isfinite(np.asarray(loaded.predict(frame), dtype=np.float64)))


@pytest.mark.parametrize("name", [*GLM_RECORDS, "0.45.0"])
def test_a_saved_model_has_errors_parts_and_an_interval(name: str) -> None:
    """Models saved by v0.40.0 and v0.45.0 (including a REML-held level) must compute link SEs, contributions, and intervals without refitting."""
    if name == "0.45.0":
        with lzma.open(FIXTURES.parent / "saved_v0_45_0" / "held_level.pkl.xz", "rb") as handle:
            record = pickle.load(handle)
    else:
        record = _load(name)
    model = record["model"]
    rows = record["frame" if "frame" in record else "quotes"].iloc[:12]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        link, error = model.predict_link(rows, se_fit=True)
        parts, band = model.term_contributions(rows, reference=None), model.mean_interval(rows)
        change, its_error = model.predict_link(rows, reference=rows.iloc[[3]], se_fit=True)
    assert np.isfinite(error).all() and (error > 0.0).all()
    np.testing.assert_allclose(parts.sum(axis=1), link, atol=1e-8)
    np.testing.assert_allclose(change, link - link[3], atol=1e-12)
    assert np.isfinite(its_error).all() and its_error[3] < 1e-12
    assert (band["mean_lower"] < band["mean"]).all() and (band["mean"] < band["mean_upper"]).all()


def test_a_model_saved_with_fast_prediction_metadata_loads_without_it() -> None:
    """Releases through 0.40.0 pickled the metadata of a fast discrete predictor.

    The binned fixture carries it; the model loads without it and predicts as saved.
    """
    record = _load("glm_poisson_binned")
    model = record["model"]
    assert "_fast_prediction_state" not in model.__dict__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert_predicts_as_saved(model, record["frame"], record["prediction"])


LEGACY_RECORDS = [
    (saver, path.stem)
    for saver in ("0.17.0", "0.18.0", "0.25.0")
    for path in sorted((FIXTURES.parent / f"saved_v{saver.replace('.', '_')}").glob("*.pkl"))
]


def test_the_older_savers_cover_every_term_that_gained_predict_state() -> None:
    """A spline-by-category term saved before 0.18 lacks its parent's grouping
    and, before 0.26, its level universe and unseen policy; an
    OrderedCategorical saved before 0.19 lacks specials.  The numeric,
    polynomial and categorical by-category terms share that restore
    (``_restore_parent_policy``)."""
    assert LEGACY_RECORDS == [
        ("0.17.0", "spline_cat"),
        ("0.18.0", "ordered_cat"),
        ("0.25.0", "spline_cat"),
    ]


def _load_legacy(saver: str, name: str) -> dict:
    with open(
        FIXTURES.parent / f"saved_v{saver.replace('.', '_')}" / f"{name}.pkl", "rb"
    ) as handle:
        return pickle.load(handle)


@pytest.mark.parametrize(("saver", "name"), LEGACY_RECORDS)
def test_a_model_saved_by_an_older_release_predicts_as_it_did_then(
    saver: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Predictions are the saver's own within two evaluations' rounding
    (``assert_predicts_as_saved``); without the ``__setstate__`` defaults the
    first predict raises ``AttributeError``.  The loaded model also summarises
    and refits.

    ``summary`` runs twice: as these small designs route it, and through the
    raw-moment route a design of ``_MIN_MIXED_RAW_MOMENT_CELLS`` cells takes,
    which forms each group's Gram (a spline-by-category block saved by 0.17
    has no ``_dense_level``).
    """
    record = _load_legacy(saver, name)
    assert record["version"] == saver
    model, frame = record["model"], record["frame"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert_predicts_as_saved(model, frame, record["prediction"])
        assert str(model.summary())
        getattr(model, record["fit"])(frame, record["y"])
        assert np.all(np.isfinite(np.asarray(model.predict(frame), dtype=np.float64)))

        monkeypatch.setattr(_group_matrix_centered, "_MIN_MIXED_RAW_MOMENT_CELLS", 0)
        assert str(_load_legacy(saver, name)["model"].summary())


RELEASE_OUTCOMES = release_differential.load(FIXTURES.parent / "release_differential_v0_40_0.jsonl")


def test_the_pinned_outcomes_are_the_subset_and_all_converged_on_v0_40_0() -> None:
    assert list(RELEASE_OUTCOMES) == list(release_differential.SUBSET)
    assert all(release_differential.sensible(record) for record in RELEASE_OUTCOMES.values())


def _record(**changes) -> dict:
    record = {
        "status": "ok",
        "converged": True,
        "objective": 1000.0,
        "test_nll": 0.5,
        "test_deviance": 800.0,
        "gini": 0.3,
        "max_mu": 4.0,
    }
    return {**record, **changes}


@pytest.mark.parametrize(
    "broken",
    [
        {"objective": float("nan")},
        {"test_nll": float("nan")},
        {"test_deviance": float("inf")},
        {"gini": float("nan")},
        {"max_mu": float("inf")},
        {"max_mu": float("nan")},
    ],
)
def test_the_differential_flags_a_converged_candidate_with_non_finite_results(broken) -> None:
    """Fails on eedfa48e, where non-finite candidate metrics skipped every comparison."""
    name = "glm/poisson/log/small/mains/exact/fit_reml"
    assert release_differential.flags(name, _record(), _record(), "v0.40.0") == []
    assert release_differential.flags(name, _record(), _record(**broken), "v0.40.0")


def test_the_criterion_change_exempts_only_bases_that_predate_it() -> None:
    """The objective of a pair whose criterion changed in v0.41 is compared again from a
    v0.41 base on. Fails on eedfa48e, which exempted the pair for every base."""
    name = "glm/gamma/log/small/mains/binned/fit_reml"
    worse = _record(objective=1000.0 + 1.0)
    assert release_differential.flags(name, _record(), worse, "v0.40.0") == []
    assert release_differential.flags(name, _record(), worse, "v0.41.0")
    assert release_differential.flags(name, _record(), worse, "v0.42.0")
    assert release_differential.flags(name, _record(), worse, "v0.41")  # read as 0.41.0


def test_the_engine_change_exempts_only_bases_that_predate_it() -> None:
    """A constrained P-spline fits on the QP from v0.42, a different model whose REML
    criterion is not SCOP's: its objective is compared again only from a v0.42 base on,
    and its held-out results always."""
    name = "glm/poisson/log/small/scop/exact/fit_reml"
    worse = _record(objective=1000.0 + 1.0)
    assert release_differential.flags(name, _record(), worse, "v0.41.0") == []
    assert (
        release_differential.flags("hist/r01/convex-beside-cr/exact", _record(), worse, "v0.41.0")
        == []
    )
    assert release_differential.flags(name, _record(), worse, "v0.42.0")
    assert release_differential.flags(name, _record(), _record(test_deviance=900.0), "v0.41.0")
    assert release_differential.flags(
        name.replace("/scop/", "/mains/"), _record(), worse, "v0.41.0"
    )
    # From v0.46 three more term kinds fit a different model.
    for term in ("sz", "qp", "splcat"):
        changed = name.replace("/scop/", f"/{term}/")
        assert release_differential.flags(changed, _record(), worse, "v0.45.0") == []
        assert release_differential.flags(changed, _record(), worse, "v0.46.0")
        assert release_differential.flags(
            changed, _record(), _record(test_deviance=900.0), "v0.45.0"
        )


@pytest.mark.parametrize("ref", ["master", "3681b0c1", "v0.41.0rc1"])
def test_a_base_that_is_not_a_release_tag_is_compared_without_a_criterion_exemption(ref) -> None:
    """``release REF`` ends in a compare against REF. Fails on df503618, where a REF other
    than ``vX.Y.Z`` raised ValueError there after both corpora had run."""
    name = "glm/gamma/log/small/mains/binned/fit_reml"
    assert release_differential.flags(name, _record(), _record(objective=1001.0), ref)


@pytest.mark.parametrize(
    ("ref", "stem"), [("v0.40.0", "v0.40.0"), ("origin/master", "origin_master")]
)
def test_the_release_command_gives_the_baseline_an_absolute_output_path(
    tmp_path, monkeypatch, ref, stem
) -> None:
    """The baseline runs with its own tree as the working directory, so a relative --out
    would point inside that tree. Fails on eedfa48e, which passed the path as given. A
    ref with a slash names a flat file (fails on 951f0e4: ``results/origin/master``)."""
    from types import SimpleNamespace

    launched = []
    books = SimpleNamespace(
        _resolve=lambda ref: ref,
        prepare_tree=lambda ref: tmp_path / "tree",
        _venv_python=lambda tree: "python",
        _clean_env=dict,
    )
    monkeypatch.setitem(sys.modules, "books", books)
    monkeypatch.setattr(
        release_differential.subprocess, "run", lambda command, **kwargs: launched.append(command)
    )
    monkeypatch.setattr(release_differential, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(release_differential, "load", lambda path: {})
    monkeypatch.chdir(tmp_path)

    assert release_differential.main(["release", ref, "--out", "results"]) == 0
    baseline = Path(launched[0][launched[0].index("--out") + 1])
    assert baseline.is_absolute()
    assert baseline == tmp_path / "results" / f"{stem}.jsonl"


def _compare_printed(tmp_path, capsys, base, candidate) -> tuple[int, list[str]]:
    paths = {}
    for side, records in (("base", base), ("candidate", candidate)):
        paths[side] = tmp_path / f"{side}.jsonl"
        lines = [json.dumps({**record, "case": name}) for name, record in records.items()]
        paths[side].write_text("\n".join(lines), encoding="utf-8")
    command = ["compare", str(paths["base"]), str(paths["candidate"]), "v0.42.0"]
    status = release_differential.main(command)
    return status, capsys.readouterr().out.splitlines()


_REFUSED = "TypeError: NegativeBinomialLS.mean() got an unexpected keyword argument 'offset'"
_UNCOMPARED_BASE = {
    "lss/NegativeBinomialLS/simple/small/exact/efs": {"status": "error", "error": _REFUSED},
    "lss/GammaLS/simple/small/exact/efs": {"status": "error", "error": _REFUSED},
    "lss/GammaLS/simple/mid/exact/efs": {"status": "timeout"},
    "glm/poisson/log/small/mains/exact/fit_reml": _record(),
}


def test_compare_counts_the_cases_a_failing_base_left_uncompared(tmp_path, capsys) -> None:
    """A base that cannot run a case flags nothing for it, so ``compare`` says how many
    it skipped and why, lists those the candidate ran and exits 1 for them, as for a
    flag. Fails on d34ddd69,
    where v0.42.0 errored all 144 SuperLSS cases and ``compare`` reported only
    "0 flagged" and exited 0."""
    candidate = dict.fromkeys(_UNCOMPARED_BASE, _record())
    status, printed = _compare_printed(tmp_path, capsys, _UNCOMPARED_BASE, candidate)

    assert status == 1
    assert printed[0] == "0 flagged"
    assert printed[1] == "3 of 4 cases not compared: the base errored or timed out"
    assert printed[2:4] == [f"  2 x error: {_REFUSED}", "  1 x timeout"]
    assert printed[4].startswith("3 of them ran on the candidate")
    assert printed[5:] == [f"  {name}" for name in sorted(_UNCOMPARED_BASE)[1:]]


def test_compare_passes_cases_refused_on_both_sides(tmp_path, capsys) -> None:
    """A case both releases refuse (the history cases refused by design) is a standing
    decision: ``compare`` counts it and exits 0. A flag still exits 1."""
    candidate = {**_UNCOMPARED_BASE, "glm/poisson/log/small/mains/exact/fit_reml": _record()}
    status, printed = _compare_printed(tmp_path, capsys, _UNCOMPARED_BASE, candidate)
    assert status == 0
    assert printed[:2] == ["0 flagged", "3 of 4 cases not compared: the base errored or timed out"]
    assert not any("ran on the candidate" in line for line in printed)

    worse = {**candidate, "glm/poisson/log/small/mains/exact/fit_reml": {"status": "timeout"}}
    assert _compare_printed(tmp_path, capsys, _UNCOMPARED_BASE, worse)[0] == 1


def test_compare_lists_the_cases_only_the_base_refused_beside_a_flag(tmp_path, capsys) -> None:
    """A flag does not hide the cases only the base refused: v0.41.0's stored run
    flags 11 cases and has 13 that ran only on the candidate. Both print, and the
    exit status is the flag's, so a reader of either sees both."""
    flagged = "glm/poisson/log/small/mains/exact/fit_reml"
    candidate = {**dict.fromkeys(_UNCOMPARED_BASE, _record()), flagged: {"status": "timeout"}}
    status, printed = _compare_printed(tmp_path, capsys, _UNCOMPARED_BASE, candidate)

    assert status == 1
    assert printed[0].startswith(f"{flagged}: ") and printed[1] == "1 flagged"
    assert printed[5].startswith("3 of them ran on the candidate")


class _ReleaseUpToV042:
    """SuperLSS as v0.40.0 to v0.42.0 take offsets: at fit, with none on the helpers.

    Built on this release's classes, so a fit it runs is this release's fit with
    each offset moved back to ``fit_reml(offsets=)``.
    """

    class Family:
        def __init__(self) -> None:
            self.current = NegativeBinomialLS()
            self.parameters = self.current.parameters

        def __getattr__(self, helper: str):
            def declare(*terms, **options):
                if "offset" in options:
                    raise TypeError(f"{helper}() got an unexpected keyword argument 'offset'")
                return helper, terms, options

            return declare

    class Model:
        def __init__(self, family, *declarations, **options) -> None:
            self._declared = family, declarations, options

        def fit_reml(self, X, y, sample_weight=None, *, offsets=None, **kwargs):
            family, declarations, options = self._declared
            offsets = offsets or {}
            bound = [
                getattr(family.current, helper)(
                    *terms, **given, **({"offset": offsets[p.name]} if p.name in offsets else {})
                )
                for p, (helper, terms, given) in zip(family.parameters, declarations, strict=True)
            ]
            model = SuperLSS(family.current, *bound, **options)
            self.fitted = model.fit_reml(X, y, sample_weight, **kwargs)
            return self

        def __getattr__(self, name: str):
            return getattr(self.__dict__["fitted"], name)


def test_an_lss_case_declares_its_offsets_where_the_release_takes_them(monkeypatch) -> None:
    """Up to v0.42 SuperLSS offsets go to ``fit_reml(offsets=)``, from v0.43 to the
    predictor helpers. The case fits the same model either way. Fails on d34ddd69,
    whose harness errored every SuperLSS case on v0.42.0's API."""
    import superglm

    case = ("NegativeBinomialLS", "simple", "small", "exact", "efs")
    current = release_differential.run_lss(*case)
    monkeypatch.setattr(superglm, "SuperLSS", _ReleaseUpToV042.Model)
    monkeypatch.setattr(superglm, "NegativeBinomialLS", _ReleaseUpToV042.Family)
    earlier = release_differential.run_lss(*case)

    assert earlier.keys() == current.keys()
    for key, value in current.items():
        assert earlier[key] == (value if isinstance(value, (bool, str)) else pytest.approx(value))


@pytest.mark.slow
@pytest.mark.parametrize("name", release_differential.SUBSET)
def test_a_fit_v0_40_0_converged_still_converges_no_worse(name: str) -> None:
    """The fit is not refused, converges, and its objective (where the criterion
    is unchanged), held-out NLL, deviance and Gini are no worse than v0.40.0's
    beyond the harness's tolerances (``release_differential.flags``)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = {"status": "ok", **release_differential.run_case(name)}
    assert release_differential.flags(name, RELEASE_OUTCOMES[name], record, "v0.40.0") == []


HISTORY_OUTCOMES = release_differential.load(
    FIXTURES.parent / "release_differential_history_v0_39_0.jsonl"
)


@pytest.mark.parametrize("name", release_differential.HISTORY_SUBSET)
def test_a_fit_an_earlier_release_converged_converges_here(name: str) -> None:
    """Breaks the release-history sweep found, fixed: v0.40.0 refused rows 2 and 13 and
    left row 3 unconverged. v0.39.0 (``release_differential_history_v0_39_0.jsonl``) fitted
    rows 2 and 13 to convergence and row 3 to the same objective, at its iteration cap.
    The fit here converges at that objective and held-out deviance, except a row whose
    shape constraint fitted on SCOP then and fits on the QP now: that row is held
    converged and no worse on held-out rows. The rest are held on both
    sides, as these fixes restore the same fit rather than a no-worse one: the objective
    to the harness's ``OBJECTIVE_TOLERANCE`` (relative to ``1 + |V|``, above the REML
    stop's own resolution), the deviance to its ``HELDOUT_TOLERANCE``, which is above
    criterion-level moves."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = {"status": "ok", **release_differential.run_case(name)}
    assert release_differential.sensible(record), record
    recorded = HISTORY_OUTCOMES[name]
    if any(name.split("/")[2] in terms for terms in release_differential.ENGINE_CHANGES.values()):
        # The row's shape constraint fitted on SCOP in v0.39.0 and fits on the QP
        # here: a different fit of the same declaration, held converged and no
        # worse on held-out rows rather than at the same objective.
        assert release_differential.flags(name, recorded, record, "v0.39.0") == []
        return
    scale = 1.0 + abs(recorded["objective"])
    assert abs(record["objective"] - recorded["objective"]) <= (
        release_differential.OBJECTIVE_TOLERANCE * scale
    ), (record["objective"], recorded["objective"])
    assert abs(record["test_deviance"] - recorded["test_deviance"]) <= (
        release_differential.HELDOUT_TOLERANCE * abs(recorded["test_deviance"])
    ), (record["test_deviance"], recorded["test_deviance"])
