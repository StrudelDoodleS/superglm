"""Term importance and drop-term diagnostics.

# Internal submodules: import siblings directly, not through this __init__.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.features.missing import BLOCK, without_level
from superglm.inference._term_helpers import _resolve_group_lambda
from superglm.types import reported_groups

if TYPE_CHECKING:
    pass


# ── Term importance (Phase 7) ─────────────────────────────────────


def term_importance(
    model,
    X: FrameLike,
    sample_weight: NDArray | None = None,
    *,
    offset: NDArray | None = None,
) -> pd.DataFrame:
    """Weighted variance of each term's contribution to eta.

    For each group, computes the centered variance of X_g @ beta_g
    (the partial linear predictor). Aggregates subgroups at the
    feature level for select=True.

    Parameters
    ----------
    model : SuperGLM
        A fitted model.
    X : pandas or eager Polars DataFrame
        Data to evaluate on (typically training data).
    sample_weight : array-like, optional
        Nonnegative observation weights, read under the declared contract. For
        Tweedie models, finite, strictly positive EDM prior weights.
    offset : array-like, optional
        The rows' offset. Read only by a model with a smooth of its own offset
        (``offset_smooth``), which needs it, as ``predict`` does.

    Returns
    -------
    DataFrame
        Columns: term, feature, subgroup_type, variance_eta, sd_eta,
        edf, lambda, group_norm.
    """
    if model._result is None:
        raise RuntimeError("Model must be fitted before calling term_importance().")

    frame = as_eager_frame(X)
    beta = model.result.beta
    n = len(frame)
    from superglm._utils import contract_weights
    from superglm.solvers.dispersion import model_weight_semantics

    weights = contract_weights(
        sample_weight,
        n,
        family=model._distribution,
        weight_semantics=model_weight_semantics(model),
    )
    w_sum = float(np.sum(weights, dtype=np.float64))
    if not np.isfinite(w_sum):
        raise ValueError("sample_weight must have a finite sum")
    from superglm.offset_input import offset_frame

    # The rows as the model reads them: a smooth of its own offset reads ``offset``.
    frame = as_eager_frame(offset_frame(model, X, offset))
    weighted = weights > 0.0
    group_edf = model._group_edf or {}
    reml_lam = getattr(model, "_reml_lambdas", None) or {}
    lambda2 = getattr(model, "lambda2", None)

    from superglm.features.factor_smooth import FactorSmooth, population_curve_shift
    from superglm.model import base
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)
    plan = base._prediction_plan(model)
    terms_by_name = {term["name"]: term for term in (*plan["features"], *plan["interactions"])}
    main_names = {term["name"] for term in plan["features"]}
    # each term's share of ``predict`` as the reports split it: an sz term by
    # the rule ``predict`` applies (#432), unfolded, and a main term it folds
    # with its held levels at the identified mean (``base._held_level_shift``)
    features = base.report_features(
        {term["name"]: term for term in plan["features"]}, model._interaction_specs
    )

    def _diag_lambda(g_name):
        return _resolve_group_lambda(g_name, reml_lam, lambda2, group_edf)

    rows = []
    # Fold each term's blank-row level block into the term's first diagnostic row.
    levels = {g.feature_name: [g] for g in model._groups if g.subgroup_type == BLOCK}
    for g in reported_groups(without_level(model._groups)):
        own = [g, *levels.pop(g.feature_name, ())]
        columns = np.concatenate([np.arange(part.start, part.end) for part in own])
        norm_g = float(np.linalg.norm(beta[columns]))
        edf = [group_edf[part.name] for part in own if part.name in group_edf]
        edf_g = sum(edf) if edf else None

        if not np.any(beta[columns]):
            rows.append(
                {
                    "term": g.name,
                    "feature": g.feature_name,
                    "subgroup_type": g.subgroup_type,
                    "variance_eta": 0.0,
                    "sd_eta": 0.0,
                    "edf": edf_g,
                    "lambda": _diag_lambda(g.name),
                    "group_norm": norm_g,
                }
            )
            continue

        term = terms_by_name.get(g.feature_name)
        if term is None:
            raise RuntimeError(f"prediction plan does not define fitted term {g.feature_name!r}")
        term_indices = np.asarray(term["beta_idx"], dtype=np.intp)
        group_positions = np.isin(term_indices, columns)
        if np.count_nonzero(group_positions) != len(columns):
            raise RuntimeError(
                f"prediction plan coefficient layout disagrees with group {g.name!r}"
            )
        term_beta = np.zeros(len(term_indices), dtype=np.float64)
        term_beta[group_positions] = beta[term_indices[group_positions]]
        spec = term["spec"]
        if isinstance(spec, FactorSmooth) and spec._has_population_offset:
            # Subtract the unseen-level population curve, which is reported on the main curve.
            own, shared = (
                base._score_unidentified_factor_smooth(
                    term, frame, beta, population=population, features=features
                )[0]
                for population in (False, True)
            )
            eta_g = own - shared
        else:
            eta_g = base._score_prediction_term_local_exact(term, frame, term_beta)
        if term["name"] in main_names:
            eta_g = eta_g + base._held_level_shift(
                term,
                frame,
                lambda labels, term=term, local=term_beta: base._score_prediction_term_local_exact(
                    term, as_eager_frame(pd.DataFrame({term["name"]: labels})), local
                ),
                model._interaction_specs,
            )
            if g.subgroup_type != "spline":
                x = frame.column_array(term["name"])
                eta_g = eta_g + population_curve_shift(
                    term["name"], spec, x, model._interaction_specs, model._groups, beta
                )

        # Centered weighted variance over the rows of positive weight: a row of weight
        # zero adds nothing, however far its term extrapolates.
        eta_g = eta_g[weighted]
        wmean = np.sum(weights[weighted] * eta_g) / w_sum
        eta_centered = eta_g - wmean
        var_eta = float(np.sum(weights[weighted] * eta_centered**2) / w_sum)

        rows.append(
            {
                "term": g.name,
                "feature": g.feature_name,
                "subgroup_type": g.subgroup_type,
                "variance_eta": var_eta,
                "sd_eta": float(np.sqrt(var_eta)),
                "edf": edf_g,
                "lambda": _diag_lambda(g.name),
                "group_norm": norm_g,
            }
        )

    return pd.DataFrame(rows)


# ── Drop-term diagnostics (Phase 8) ──────────────────────────────


def term_drop_diagnostics(
    model,
    X: FrameLike,
    y: NDArray,
    sample_weight: NDArray | None = None,
    offset: NDArray | None = None,
    *,
    mode: str = "refit",
    X_val: FrameLike | None = None,
    y_val: NDArray | None = None,
    sample_weight_val: NDArray | None = None,
    offset_val: NDArray | None = None,
) -> pd.DataFrame:
    """Drop-term diagnostics wrapper.

    Parameters
    ----------
    X, y : training rows and response
        Rows used by ``mode="refit"``. They also identify the training-row
        objects eligible for same-object holdout fallback.
    sample_weight, offset : array-like, optional
        Training/refit weights and offset, read under the model's declared
        ``weight_semantics``. A Tweedie fit under ``"prior"`` needs finite,
        strictly positive EDM prior weights, because its normalizer carries
        ``log w``; every other combination admits a zero weight. In holdout
        mode these are reused only when ``X_val is X`` and ``y_val is y``.
    mode : {"refit", "holdout"}
        ``"refit"``: the ``drop1()`` table with ``delta_aic`` and ``delta_bic``
        (see :meth:`~superglm.SuperGLM.term_drop_diagnostics` for their meaning
        and when they return ``NaN``).
        ``"holdout"``: zeros each term's contribution on validation set,
        computes loss delta without refitting.
    X_val, y_val : validation rows and response, optional
        Required by ``mode="holdout"``.
    sample_weight_val, offset_val : array-like, optional
        Validation-specific weights and offset, with the same family-specific
        contract as the training weights. Separate validation objects never
        inherit training vectors merely because their lengths match.
        Offset-fitted models require an evaluation offset.
    """

    if mode == "refit":
        return _drop_term_refit(model, X, y, sample_weight, offset)
    elif mode == "holdout":
        if X_val is None or y_val is None:
            raise ValueError("mode='holdout' requires X_val and y_val.")
        same_validation_rows = X_val is X and y_val is y
        if sample_weight_val is None:
            if same_validation_rows:
                sample_weight_val = sample_weight
            elif sample_weight is not None:
                raise ValueError(
                    "separate validation rows require sample_weight_val; "
                    "training sample_weight is not reused by length"
                )
        if offset_val is None:
            if same_validation_rows:
                offset_val = offset
            elif offset is not None or getattr(model, "_fit_used_offset", False):
                raise ValueError(
                    "offset-based holdout diagnostics on separate validation rows "
                    "require offset_val"
                )
        if offset_val is None and getattr(model, "_fit_used_offset", False):
            raise ValueError(
                "holdout diagnostics for an offset-fitted model require offset_val "
                "or the matching training offset on same-object validation rows"
            )
        from superglm.offset_input import offset_frame

        return _drop_term_holdout(
            model,
            as_eager_frame(offset_frame(model, X_val, offset_val)),
            y_val,
            sample_weight_val=sample_weight_val,
            offset_val=offset_val,
        )
    else:
        raise ValueError(f"mode must be 'refit' or 'holdout', got {mode!r}")


def _drop_term_refit(model, X, y, sample_weight, offset) -> pd.DataFrame:
    """Compute refit-based drop-term diagnostics via ``drop1()``.

    Populates ``delta_aic`` and ``delta_bic`` only when ``y``, ``sample_weight``
    and ``offset`` match the fitted data, because AIC and BIC compare fits on
    the same data only.
    """
    from superglm._warn import warn_caller
    from superglm.diagnostics.separation import disclosure_scope
    from superglm.inference._term_model_ops import drop1
    from superglm.model.fit_state import vectors_of_the_fit

    sample_weight, offset, _ = vectors_of_the_fit(model, X, y, sample_weight, offset)
    with model._parallel_scope(), disclosure_scope(model):
        own = on_the_fitted_data(model, y, sample_weight, offset)
        table = drop1(model, X, y, sample_weight, offset, criteria=own)
    if not own:
        warn_caller(
            "delta_aic and delta_bic are NaN because these rows could not be matched with the "
            "rows the model was fitted on; AIC and BIC compare fits on the same data only. Pass "
            "the X, y, sample_weight and offset of the fit, or fit the model again if it was "
            "saved by release 0.14 or earlier."
        )
        table[["delta_aic", "delta_bic"]] = np.nan
    return table


def on_the_fitted_data(model, y, sample_weight, offset) -> bool:
    """Return whether ``y``, ``sample_weight`` and ``offset`` match ``model``'s fit.

    An omitted vector matches a fit made without one, and rows excluded by the
    fit receive weight 0. ``X`` is not hashed because identical rows in pandas
    and Polars produce different frame digests.
    """
    from superglm.diagnostics.separation import left_out_notes
    from superglm.model.fit_data_guard import _same_numeric_vector

    guard, n, fitted = model._fit_geometry_guard, len(y), model._fit_weights
    weights = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if left_out_notes(model._interaction_specs) and np.shape(fitted) == weights.shape:
        weights = np.where(fitted == 0.0, 0.0, weights)
    # NEON: The editor may have scored the model on other rows than it was fitted on.
    held = model._fit_data_guard
    scored = held is None or _same_numeric_vector(y, held.y_snapshot)
    return scored and guard is not None and guard.records_vectors(y, weights, offset)


def _drop_term_holdout(
    model,
    X_val: EagerFrame,
    y_val,
    sample_weight_val=None,
    offset_val=None,
) -> pd.DataFrame:
    """Holdout-based drop-term diagnostics (zero each term, compute loss delta)."""

    if model._result is None:
        raise RuntimeError("Model must be fitted.")

    from superglm._utils import contract_weights
    from superglm._warn import warn_caller
    from superglm.distributions import validate_response
    from superglm.model import base
    from superglm.model.input_validation import _finite_vector, validate_prediction_offset
    from superglm.solvers.dispersion import model_weight_semantics

    beta = model.result.beta
    dist = model._distribution
    n_val = len(X_val)
    y_arr = _finite_vector(
        "y_val",
        y_val,
        n_val,
        require_nonempty=True,
        check_finite=False,
    )
    validate_response(y_arr, dist)
    w = contract_weights(
        sample_weight_val,
        n_val,
        family=dist,
        weight_semantics=model_weight_semantics(model),
        name="sample_weight_val",
    )
    offset_arr = (
        np.zeros(n_val, dtype=np.float64)
        if offset_val is None
        else validate_prediction_offset(offset_val, n_val, frame=X_val, name="offset_val")
    )

    plan = base._prediction_plan(model)
    terms = [*plan["features"], *plan["interactions"]]
    # ``predict`` split as the reports split it: a main term an sz term folds
    # reads its held levels at its identified mean, the sz term unfolded
    # (``base._held_level_shift``), so dropping either drops no walk
    main_names = {term["name"] for term in plan["features"]}
    features = base.report_features(
        {term["name"]: term for term in plan["features"]}, model._interaction_specs
    )
    # The public predictor (``base._predict_eta``): the fit's centred intercept,
    # a term whose dense columns keep a centre scored about it, a compensated
    # intercept's remainder added at the rows' scale and the offset last, so
    # the full model's deviance is the one predict() and metrics() read.  From
    # the raw intercept, X beta cancels against it at a column's offset.
    intercept, centre, intercept_lo = base.prediction_centred_state(model.result)
    accumulated = base.EtaSum(
        n_val,
        intercept,
        intercept_lo,
        compensated=centre is not None
        and bool(getattr(model.result, "centred_sum_compensated", False)),
    )
    # Each term's ``EtaSum`` handles: the drop removes them all, a compensated
    # pair's carried ``c' beta`` included.
    contributions: dict[str, list] = {}
    from superglm.features.factor_smooth import FactorSmooth, population_curve_shift
    from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

    _ensure_factor_smooth_levels_recorded(model)
    # Dropping a term zeros its raw contribution x' beta = (x - c)' beta + c' beta:
    # the c' beta its centred contribution leaves in the intercept goes too.
    centre_shifts: dict[str, float] = {}
    for term in terms:
        spec = term["spec"]
        block = None if centre is None else centre[term["beta_idx"]]
        centre_shifts[term["name"]] = 0.0
        if isinstance(spec, FactorSmooth) and spec._has_population_offset:
            # as ``predict`` scores it (#432): thin and unseen levels from the population
            own, shared = (
                base._score_unidentified_factor_smooth(
                    term, X_val, beta, population=population, features=features
                )[0]
                for population in (False, True)
            )
            handle = accumulated.add(own - shared)
            # Keep the population curve when dropping the sz term; it belongs to the main curve.
            accumulated.add(shared)
        elif block is not None and np.any(block != 0.0):
            if accumulated.compensated:
                handle = base._add_centred_term(accumulated, term, X_val, beta, block)
            else:
                handle = accumulated.add(base._centred_term_contribution(term, X_val, beta, block))
            centre_shifts[term["name"]] = math.fsum(block * beta[term["beta_idx"]])
        else:
            handle = accumulated.add(base._score_prediction_term_exact(term, X_val, beta))
        contributions[term["name"]] = [handle]
        if term["name"] in main_names:
            share = population_curve_shift(
                term["name"],
                spec,
                X_val.column_array(term["name"]),
                model._interaction_specs,
                model._groups,
                beta,
            )
            if np.any(share != 0.0):
                # Move the population share into the main curve's contribution so it drops with it.
                contributions[term["name"]].append(accumulated.add(share))
                accumulated.add(-share)
            shift = base._held_level_shift(
                term,
                X_val,
                lambda labels, term=term: base._score_prediction_term_exact(
                    term, as_eager_frame(pd.DataFrame({term["name"]: labels})), beta
                ),
                model._interaction_specs,
            )
            if np.any(shift != 0.0):
                contributions[term["name"]].append(accumulated.add(shift))
        if accumulated.compensated and centre_shifts[term["name"]] != 0.0:
            # A compensated pair holds a carried c dbeta that the dropped term's
            # c' beta cancels: subtract it inside the sum, as exact products,
            # not after the one rounding at |alpha|.
            from superglm.solvers.mode_score import constant_addend, two_product

            shift = two_product(block, np.asarray(beta[term["beta_idx"]], dtype=np.float64))
            pieces = [value for part in shift for value in np.ravel(part)]
            contributions[term["name"]].append(constant_addend(pieces, centre_shifts[term["name"]]))
            centre_shifts[term["name"]] = 0.0

    # Each predictor's deviance as a score reads it (``base.scored_deviance``): at the
    # means its sums hold, a binomial row past the solver's clip from the likelihood. A
    # weighted row the full model gives no mean leaves every comparison, named in a
    # warning, so each term's delta is read on the same rows. A term whose removal leaves
    # further rows with no mean reports its delta as unavailable (NaN) with their count:
    # read without them, it would leave out the rows that removing the term prices worst.
    eta_full = accumulated.finish() + offset_arr
    mu_full, unpriced = base._response_mean_and_missing(model, eta_full)
    left_out = unpriced & (w != 0.0)
    if np.any(left_out):
        if not np.any(w[~left_out]):
            base.require_priced_rows(model, mu_full, w, "the holdout deviances", missing=unpriced)
        warn_caller(base.left_out_message(model, left_out, "the holdout term drop"))
        w = np.where(left_out, 0.0, w)
    carried = w != 0.0
    dev_full = base.scored_deviance(model, y_arr, w, eta_full, mu_full)
    rows = []
    unavailable = []
    for term in terms:
        eta_drop = (
            accumulated.finish(without=contributions[term["name"]])
            - centre_shifts[term["name"]]
            + offset_arr
        )
        mu_drop, missing = base._response_mean_and_missing(model, eta_drop)
        n_missing = int(np.count_nonzero(missing & carried))
        if n_missing:
            unavailable.append(f"{term['name']!r} ({n_missing})")
        rows.append(
            {
                "feature": term["name"],
                "delta_deviance": np.nan
                if n_missing
                else base.scored_deviance(model, y_arr, w, eta_drop, mu_drop) - dev_full,
                "rows_without_mean": n_missing,
            }
        )
    table = pd.DataFrame(rows, columns=["feature", "delta_deviance", "rows_without_mean"])
    if not unavailable:
        return table.drop(columns="rows_without_mean")
    warn_caller(
        f"Without {', '.join(unavailable)} the model has no predicted mean under the "
        f"{type(model._link).__name__} on that many held-out rows of positive weight that "
        "the full model predicts, so those terms' delta_deviance is unavailable (NaN) and "
        "rows_without_mean counts the rows: without them it would leave out the rows that "
        "removing the term predicts worst."
    )
    return table
