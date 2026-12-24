"""Export superglm's penalised Gamma problems for mgcv and merge mgcv's standard-error fits.

    uv run python tests/oracles/penalized_standard_errors_mgcv_reference.py export {thin,book} DIR
    Rscript tests/oracles/penalized_standard_errors_mgcv_reference.R DIR
    uv run python tests/oracles/penalized_standard_errors_mgcv_reference.py merge {thin,book} DIR

``thin`` updates ``mgcv_factor_by_spline_gamma.json`` for
``tests/test_penalized_standard_errors.py``; ``book`` updates
``mgcv_gamma_severity_book.json`` for ``tests/test_penalized_standard_errors_book.py`` and
requires both freMTPL2 parquet files.

The fixture's smoothing parameters, dispersion scale and coefficient coordinates stay fixed: the
refit's design and penalties are mapped into those coordinates through the recorded
solver-to-raw-basis maps, matching ``fixture_contrasts``. ``merge`` rewrites mgcv's outputs, its
version and the ``measured`` comparison summary while leaving superglm's recorded fields unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from tests.test_penalized_standard_errors import (  # noqa: E402
    FIXTURES,
    _design,
    _thin_level,
    _thin_level_model,
)
from tests.test_penalized_standard_errors_book import _books  # noqa: E402

from superglm.features.interaction import TensorInteraction  # noqa: E402
from superglm.reml.penalty_algebra import build_penalty_matrix  # noqa: E402

FIXTURE = {
    "thin": FIXTURES / "mgcv_factor_by_spline_gamma.json",
    "book": FIXTURES / "mgcv_gamma_severity_book.json",
}


def _refit(which: str, fixture: dict):
    """Return the test's refitted model, response vector and fixture-to-raw-basis maps."""
    if which == "thin":
        frame, y = _thin_level()
        model = _thin_level_model()
        model.lambda2 = dict(fixture["lambda_solver"])
        model.fit(frame, y, tol=1e-12, max_iter=500)
        return model, y, dict(np.load(FIXTURES / "mgcv_thin_level_spline_maps.npz"))
    books = _books()
    case = books.CASES[fixture["case"]]
    frame, y, _, _ = books._glm_inputs(case, books.load_book(case["dataset"])[0])
    model = books._glm_model(case)
    model.fit_reml(frame, y)
    maps = json.loads((FIXTURES / "mgcv_gamma_severity_spline_maps.json").read_text("utf-8"))
    return model, y, maps | dict(np.load(FIXTURES / "mgcv_gamma_severity_interaction_maps.npz"))


def export(which: str, out: Path) -> None:
    fixture = json.loads(FIXTURE[which].read_text("utf-8"))
    model, y, maps = _refit(which, fixture)
    p, lambdas = 1 + model._dm.p, fixture["lambda_solver"]
    # Maps coefficients from the fixture's coordinates into the refit's coordinates.
    to_current = np.eye(p)
    for g, gm in zip(model._groups, model._dm.group_matrices, strict=True):
        if g.name in maps:
            current, tensor = gm.R_inv, model._interaction_specs.get(g.feature_name)
            if isinstance(tensor, TensorInteraction):
                projections = tensor._marginal1.projection, tensor._marginal2.projection
                current = np.kron(*projections) @ current
            block = slice(1 + g.start, 1 + g.end)
            to_current[block, block] = np.linalg.lstsq(current, maps[g.name], rcond=None)[0]
    penalties = np.zeros((len(lambdas), p, p))
    for S, name in zip(penalties, lambdas, strict=True):
        S[1:, 1:] = build_penalty_matrix(
            list(model._dm.group_matrices),
            list(model._groups),
            {other: float(other == name) for other in lambdas},
            p - 1,
            reml_penalties=getattr(model, "_reml_penalties", None),
        )
        S[:] = to_current.T @ S @ to_current
        S[:] = (S + S.T) / 2
    np.savetxt(out / "size.txt", [len(y), p, len(lambdas)], fmt="%d")
    np.savetxt(out / "phi_lambda.txt", [fixture["phi"], *lambdas.values()], fmt="%.17g")
    (_design(model) @ to_current).T.astype("<f8").tofile(out / "X.f64")
    penalties.astype("<f8").tofile(out / "S.f64")
    np.asarray(y, dtype="<f8").tofile(out / "y.f64")
    beta = np.r_[model.result.intercept, model.result.beta]
    np.linalg.solve(to_current, beta).tofile(out / "superglm_coef.f64")


def merge(which: str, out: Path) -> None:
    fixture = json.loads(FIXTURE[which].read_text("utf-8"))
    new = json.loads((out / "reference.json").read_text("utf-8"))
    n, p, m = np.loadtxt(out / "size.txt", dtype=int)
    X = np.fromfile(out / "X.f64").reshape(p, n).T
    S = np.fromfile(out / "S.f64").reshape(m, p, p)
    S = np.tensordot(np.loadtxt(out / "phi_lambda.txt")[1:], S, axes=1)
    coef, vp, ve = (np.asarray(new[k]) for k in ("coef", "se_vp", "se_ve"))
    # Log-link Gamma has unit Fisher working weights, so Ve = phi (H^-1 - H^-1 S H^-1)
    # with H = X'X + S.
    inverse = np.linalg.inv(X.T @ X + S)
    ve_dense = np.sqrt(fixture["phi"] * np.diag(inverse - inverse @ S @ inverse))
    gap = np.fromfile(out / "superglm_coef.f64") - coef
    fixture["description"] = fixture["description"].replace(
        fixture["mgcv_version"], new["mgcv_version"]
    )
    fixture |= {
        "mgcv_version": new["mgcv_version"],
        "mgcv_coef": new["coef"],
        "mgcv_se_vp": new["se_vp"],
        "mgcv_se_ve": new["se_ve"],
        "mgcv_edf": new["edf"],
        "mgcv_dropped": np.flatnonzero(vp == 0).tolist(),
        "mgcv_rank": new["rank"],
    }
    fixture["measured"] |= {
        "coef_max_abs_over_max": float(np.max(np.abs(gap)) / np.max(np.abs(coef))),
        "se_vp_max_rel": float(np.max(np.abs(np.asarray(fixture["superglm_se_vp"]) / vp - 1))),
        "se_ve_max_rel": float(np.max(np.abs(ve_dense / ve - 1))),
        "edf_mgcv": float(np.sum(new["edf"])),
    }
    fixture["mgcv_default_scale"]["se_vp"] = new["default_scale_se_vp"]
    FIXTURE[which].write_text(json.dumps(fixture), encoding="utf-8")


if __name__ == "__main__":
    command, which, directory = sys.argv[1:]
    {"export": export, "merge": merge}[command](which, Path(directory))
