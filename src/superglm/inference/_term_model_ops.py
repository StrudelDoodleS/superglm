"""Internal model-facing term helpers used by explain/diagnostic surfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import scipy.linalg
from numpy.typing import NDArray

from superglm._frame import FrameLike, as_eager_frame
from superglm._warn import warn_caller
from superglm.distributions import prior_weights_in_normalizer, scale_is_known
from superglm.features._spline_runtime import closes
from superglm.features.interaction import SplineNumeric
from superglm.features.missing import BLOCK, centred_on
from superglm.features.points import found_points
from superglm.inference._number_slope import number_slope
from superglm.inference._term_covariance import as_determinacy, blank_level, feature_se_from_cov
from superglm.inference._term_helpers import _VALID_CENTERING
from superglm.inference._term_types import MissingLevel, _safe_exp
from superglm.inference.covariance import covariance_selected_block, own_influence
from superglm.inference.information import (
    carry_estimates,
    counted_parameters,
    information_criteria,
)
from superglm.stats.wood_pvalue import shrunk_tail

if TYPE_CHECKING:
    from superglm.solvers.pirls import PIRLSResult
    from superglm.types import GroupSlice


def relativities(
    feature_order: list[str],
    interaction_order: list[str],
    specs: dict[str, Any],
    interaction_specs: dict[str, Any],
    groups: list[GroupSlice],
    result: PIRLSResult,
    *,
    with_se: bool = False,
    covariance_fn=None,
    centering: str = "native",
    determines=None,
) -> dict[str, pd.DataFrame]:
    """Extract plot-ready relativity DataFrames for all features.

    ``determines`` is ``term_inference``'s: each main-effect error the covariance does
    not determine is NaN, a random effect's levels aside.  A callable is the earlier
    form: ``determines(name)`` gives term ``name``'s decider of a contrast, or ``None``.
    ``None`` reports every one. ``SplineNumeric``, the one interaction that carries
    standard errors here, queries ``determines`` under its own term name (``number_slope``).
    """
    if centering not in _VALID_CENTERING:
        raise ValueError(f"centering must be one of {_VALID_CENTERING}, got {centering!r}")
    if with_se:
        Cov_active, active_groups = covariance_fn()

    def _determinacy(name: str):
        rule = determines(name) if callable(determines) else determines
        return as_determinacy(rule, len(result.beta))

    def _feature_groups(name: str) -> list[GroupSlice]:
        return [g for g in groups if g.feature_name == name]

    def _reconstruct(name: str) -> dict[str, Any]:
        fgroups = _feature_groups(name)
        beta_combined = np.concatenate([result.beta[g.sl] for g in fgroups])
        if name in specs:
            from superglm.features.factor_smooth import with_population_curve

            raw = cast(dict[str, Any], specs[name].reconstruct(beta_combined))
            return with_population_curve(
                raw, name, interaction_specs, groups, result.beta, specs[name]
            )
        if name in interaction_specs:
            return cast(dict[str, Any], interaction_specs[name].reconstruct(beta_combined))
        raise KeyError(f"Feature not found: {name}")

    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.model.separated_levels import level_flags, pair_flags, separation_flags

    # One reading of the fit's separation record serves every term below.
    flags = separation_flags(groups, specs, interaction_specs)

    # The shift below is the mean of the frame's own coefficients, so a centred
    # frame's errors are those of a contrast ``C b``, propagated at each SE call
    # site (this function sees only the shifted values, not the covariance).
    center_se = centering == "mean"

    def _center_df(df: pd.DataFrame, centre_on: NDArray | None = None) -> pd.DataFrame:
        if centering != "mean" or "log_relativity" not in df.columns:
            return df
        log_rel = df["log_relativity"].values.copy()
        shift = float(np.mean(log_rel if centre_on is None else log_rel[centre_on]))
        df = df.copy()
        df["log_relativity"] = log_rel - shift
        df["relativity"] = _safe_exp(df["log_relativity"].values)
        return df

    def _with_blank(name: str, df: pd.DataFrame, centre: NDArray | None = None) -> pd.DataFrame:
        """Append the blank-row relativity row below a numeric term's table when opted in."""
        spec = specs[name]
        if getattr(spec, "_blank", None) is None:
            return df
        value, se = blank_level(
            spec,
            name,
            groups,
            result.beta,
            centre=centre,
            covariance=(Cov_active, active_groups) if with_se else None,
            determines=_determinacy(name) if with_se else None,
        )
        return MissingLevel._of(spec, value, se, 0.0)._below(df)

    out: dict[str, pd.DataFrame] = {}
    for name in feature_order:
        raw = _reconstruct(name)
        spec_cur = specs.get(name)

        if isinstance(spec_cur, OrderedCategorical) and spec_cur.basis == "spline":
            levels = raw["levels"]
            df = pd.DataFrame(
                {
                    "level": levels,
                    "relativity": [raw["level_relativities"][lv] for lv in levels],
                    "log_relativity": [raw["level_log_relativities"][lv] for lv in levels],
                }
            )
            if with_se:
                df["se_log_relativity"] = feature_se_from_cov(
                    name,
                    Cov_active,
                    active_groups,
                    result,
                    groups,
                    specs,
                    interaction_specs,
                    center=center_se,
                    determines=_determinacy(name),
                )
            out[name] = _center_df(df, centred_on(spec_cur, len(levels)))
            continue

        if "x" in raw:
            df = pd.DataFrame(
                {
                    "x": raw["x"],
                    "relativity": raw["relativity"],
                    "log_relativity": raw["log_relativity"],
                }
            )
            if with_se:
                df["se_log_relativity"] = feature_se_from_cov(
                    name,
                    Cov_active,
                    active_groups,
                    result,
                    groups,
                    specs,
                    interaction_specs,
                    center=center_se,
                    determines=_determinacy(name),
                )
            out[name] = _with_blank(name, _center_df(df), raw["x"] if center_se else None)
        elif "levels" in raw:
            levels = raw["levels"]
            rels = raw["relativities"]
            log_rels = raw["log_relativities"]
            df = pd.DataFrame(
                {
                    "level": levels,
                    "relativity": [rels[lv] for lv in levels],
                    "log_relativity": [log_rels[lv] for lv in levels],
                }
            )
            if with_se:
                df["se_log_relativity"] = feature_se_from_cov(
                    name,
                    Cov_active,
                    active_groups,
                    result,
                    groups,
                    specs,
                    interaction_specs,
                    center=center_se,
                    flags=flags,
                    determines=_determinacy(name),
                )
            # A level a separating direction moves keeps its relativity, flagged, and
            # leaves the centre (``separated_levels.level_flags``).
            separated, centre_on = level_flags(
                groups, specs, interaction_specs, name, levels, centering=centering, flags=flags
            )
            if separated is not None:
                df["separated"] = separated
            out[name] = _center_df(df, centre_on)
        elif "relativity_per_unit" in raw:
            df = pd.DataFrame(
                {
                    "label": ["per_unit"],
                    "relativity": [raw["relativity_per_unit"]],
                    "log_relativity": [raw["coef"]],
                }
            )
            if with_se:
                df["se_log_relativity"] = feature_se_from_cov(
                    name,
                    Cov_active,
                    active_groups,
                    result,
                    groups,
                    specs,
                    interaction_specs,
                    determines=_determinacy(name),
                )
            out[name] = _with_blank(name, df)

    for iname in interaction_order:
        ispec = interaction_specs[iname]
        if isinstance(ispec, SplineNumeric):
            out[iname] = pd.DataFrame(
                number_slope(
                    iname,
                    specs,
                    interaction_specs,
                    groups,
                    result.beta,
                    covariance_fn=covariance_fn if with_se else None,
                    determines=_determinacy(iname),
                )
            )
            continue
        raw = _reconstruct(iname)

        if "per_level" in raw and "x" in raw:
            for level in raw["levels"]:
                level_data = raw["per_level"][level]
                key = f"{iname}[{level}]"
                out[key] = pd.DataFrame(
                    {
                        "x": raw["x"],
                        "relativity": level_data["relativity"],
                        "log_relativity": level_data["log_relativity"],
                    }
                )

        elif "pairs" in raw:
            from superglm.features.interaction import interaction_cells

            rels = interaction_cells(raw)
            log_rels = interaction_cells(raw, "log_relativities")
            # "level" is "level1:level2", which two cells share once a level holds a colon;
            # the trailing parent-level columns name each row's cell.
            out[iname] = pd.DataFrame(
                {
                    "level": [f"{l1}:{l2}" for l1, l2 in rels],
                    "relativity": list(rels.values()),
                    "log_relativity": list(log_rels.values()),
                    "level1": [l1 for l1, _ in rels],
                    "level2": [l2 for _, l2 in rels],
                }
            )
            separated = pair_flags(groups, specs, interaction_specs, iname, list(rels), flags=flags)
            if separated is not None:
                out[iname]["separated"] = separated

        elif "relativities_per_unit" in raw:
            levels = raw["levels"]
            rels = raw["relativities_per_unit"]
            log_rels = raw["log_relativities_per_unit"]
            out[iname] = pd.DataFrame(
                {
                    "level": levels,
                    "relativity_per_unit": [rels[lv] for lv in levels],
                    "log_relativity_per_unit": [log_rels[lv] for lv in levels],
                }
            )

        elif "relativity_per_unit_unit" in raw:
            out[iname] = pd.DataFrame(
                {
                    "label": ["per_unit_unit"],
                    "relativity": [raw["relativity_per_unit_unit"]],
                    "log_relativity": [raw["coef"]],
                }
            )

    return out


def _requires_reml_term_names(model) -> list[str]:
    """Return configured terms that require variance-component fitting."""
    configured_terms = [(name, model._specs[name]) for name in model._feature_order] + [
        (name, model._interaction_specs[name]) for name in model._interaction_order
    ]
    return [name for name, spec in configured_terms if getattr(spec, "requires_reml", False)]


def _drop1_reduced_frame(model, X: FrameLike) -> FrameLike:
    """Select a reduced model's physical columns without changing label identity.

    The model's own offset column (``OFFSET``) is not the caller's: the reduced
    fit builds it from ``offset=``, as every fit does.
    """
    from superglm.offset_input import OFFSET

    frame = as_eager_frame(X)
    columns = list(model._feature_order)
    for name in model._interaction_order:
        columns.extend(model._interaction_specs[name].parent_names)
    selected = tuple(name for name in dict.fromkeys(columns) if name != OFFSET)
    if not selected:
        # An intercept-only refit still needs the original row count.
        return X
    if frame.backend == "pandas":
        # A plain Python list makes pandas coerce a mixed label sequence such
        # as (None, "") to [nan, ""]. An object Index preserves the exact
        # arbitrary-hashable labels configured on the model.
        return cast(pd.DataFrame, frame.native).loc[:, pd.Index(selected, dtype=object)]
    return frame.select_native(selected)


def _dropped_tail(model, dropped: set, statistic: float, res_df: float = -1.0) -> float:
    """Return the drop-in-deviance p-value for dropping a closed curve or full-circle interaction.

    Under the null with fixed smoothing, the scaled deviance drop follows
    ``sum(F_j (2 - F_j) chi2_1)`` over the eigenvalues of the dropped columns' own influence block
    ``F_tt``. Solves the symmetric generalised eigenproblem ``(F_tt V_tt, V_tt)`` to halve the cost.
    """
    inference = model._fit_inference_info
    active = [g for g in inference["active_groups"] if g.feature_name in dropped]
    if not active:
        return 1.0
    columns = np.concatenate([np.arange(g.start, g.end) for g in active])
    own = own_influence(inference["XtWX_inv_aug"], inference["R_a"], columns)
    covariance = covariance_selected_block(inference["XtWX_inv_aug"], columns + 1)
    try:
        shares = scipy.linalg.eigh(own @ covariance, covariance, eigvals_only=True)
    except np.linalg.LinAlgError:  # Fallback when the covariance block is singular.
        shares = np.linalg.eigvals(own).real
    return shrunk_tail(statistic, shares, res_df, dropped=True)


def _parts_test(rows: list, dropped: set) -> tuple[float, float, str]:
    """Return ``(statistic, p_value, untested)`` for ``dropped`` from ``summary()`` rows.

    Used when a dropped term has ``select=True`` and a deviance-drop reference does
    not apply. Combines the active parts removed (each curve, per-level curve, factor
    block or free level) via Bonferroni (Dunn 1961, *JASA* 56(293), 52-64): ``p_value``
    is the smallest part p-value times the number of parts, at most 1, and ``statistic``
    is that part's statistic. If any part lacks a test, returns ``NaN`` for both and
    names the untested parts in ``untested``; returns ``(NaN, NaN, "")`` if no part is active.
    """
    import scipy.spatial
    from scipy.stats import norm

    own = [row for row in rows if row.term in dropped]
    whole = {row.term for row in own if row.heading or row.is_spline}
    parts = []
    for row in own:
        block = row.heading or row
        free = row.point or row.subgroup_type == BLOCK or row.level_fit == "free"
        # Exclude blocks shrunk out by the selection penalty (inactive or zero standard error).
        if block.is_spline and block.active:
            parts.append((block.wald_p, block.wald_chi2, block.name))
        elif (free or row.term not in whole) and not block.is_spline and row.se != 0.0:
            z = np.nan if row.se is None else row.coef / row.se
            parts.append((2.0 * float(norm.sf(abs(z))), z * z, row.name))
    untested = [name for p, _, name in parts if p is None or np.isnan(p)]
    if untested or not parts:
        return np.nan, np.nan, ", ".join(untested)
    p_value, statistic, _ = min(parts, key=lambda part: (part[0], -part[1]))
    return float(statistic), min(1.0, len(parts) * float(p_value)), ""


def _criteria_moved(model, reduced) -> dict[str, float]:
    """Return ``delta_aic`` and ``delta_bic`` for ``reduced`` minus ``model``.

    Both likelihoods use ``model``'s dispersion estimator so AIC is not shifted
    (by roughly ``effective_df**2 / (2 * n)``) by reading one fit at a REML
    dispersion and the other at a maximum-likelihood dispersion.
    """
    from superglm.model.fit_ops import _compute_fit_stats
    from superglm.model.reml_finalize import profiled_likelihood_scale
    from superglm.model.reml_setup import fitted_penalties
    from superglm.solvers import dispersion as scales

    carry_estimates(model, reduced)
    counted, y = counted_parameters(model), np.asarray(reduced._fit_y_ref, dtype=np.float64)
    stats, result = reduced._fit_stats, reduced._solver_pirls_result()
    method = scales.likelihood_scale_method(model.result)
    if method != scales.ML_AT_MEAN and not scale_is_known(model._distribution):
        phi = None  # Falls back to Pearson's dispersion when the model's likelihood uses it.
        if method in (scales.REML_PROFILE, scales.DEVIANCE_FORM):
            penalties = fitted_penalties(reduced) or []
            phi, _ = profiled_likelihood_scale(
                reduced,
                y=y,
                sample_weight=reduced._fit_weights,
                lambdas={component.name: value for component, value in penalties},
                reml_penalties=[component for component, _ in penalties],
                pirls_result=result,
            )
        stats = _compute_fit_stats(
            y,
            reduced._fit_mu,
            reduced._fit_weights,
            reduced._fit_offset,
            reduced._distribution,
            reduced._link,
            result.phi if phi is None else phi,
            null_mu=reduced._fit_null_mu,
            weight_semantics=scales.model_weight_semantics(reduced),
            solver_result=result,
        )
    # A model edited without evaluation rows carries no stored log-likelihood.
    before, size = getattr(model._fit_stats, "log_likelihood", np.nan), stats.likelihood_size
    full = information_criteria(before, counted, cast(float, size))
    less = information_criteria(
        stats.log_likelihood, counted_parameters(reduced), cast(float, size)
    )
    moved = {f"delta_{name}": less[name] - full[name] for name in ("aic", "bic")}
    if counted.smoothing is None:
        moved["delta_aic"] = np.nan  # Smoothing shares are unavailable for the full fit.
    return moved


def drop1(
    model,
    X: FrameLike,
    y: NDArray,
    sample_weight: NDArray | None = None,
    offset: NDArray | None = None,
    *,
    test: str = "Chisq",
    criteria: bool = False,
) -> pd.DataFrame:
    """Drop-one deviance analysis for each feature.

    ``test="Chisq"`` compares the deviance change divided by the family's
    dispersion with a chi-square reference on the effective-d.f. difference.
    Estimated-scale families divide by the fitted ``phi``; known-scale
    families such as Poisson and Binomial divide by their unit scale, taken
    from the family. ``test="F"`` compares
    ``(delta_deviance / reference_df) / phi`` (where ``reference_df`` is
    ``max(delta_df, 1)``, or ``delta_df`` when a closed curve is dropped) with
    an F reference whose residual d.f. follows the fitted family's
    sample-weight contract; an F reference presumes an estimated scale, so
    that path always divides by the fitted dispersion. For an estimated-scale
    fit with zero dispersion, an unchanged reduced deviance reports statistic
    0 and p-value 1; a non-zero deviance change raises an explicit error.

    Dropping a closed curve, or an interaction with the whole of one, refers
    the deviance drop to the chi-square mixture of its own shrinkage rather
    than to ``delta_df``. When a dropped term has ``select=True`` (and
    ``phi > 0``), smoothing selection on the same rows can shrink a curve to
    zero and invalidates a standard chi-square or F reference; ``statistic``
    and ``p_value`` then come from ``summary()``'s tests of the active parts
    removed via ``_parts_test`` (Bonferroni: smallest p-value times the number
    of parts, at most 1; ``NaN`` with a warning if any part lacks a test).
    When other columns explain all of a non-closed, non-``select`` term
    (``edf_full - edf_reduced <= 1e-4``), ``p_value`` is ``NaN``; when
    ``delta_df`` is positive but below 1, both the F statistic and the
    chi-square or F reference use 1 degree of freedom. For estimated-scale
    families, a warning names any term with ``p_value < 0.05`` where one row
    contributes over a quarter of the reduced model's Pearson chi-square.
    Pass ``criteria=True`` to append ``delta_aic`` and ``delta_bic`` columns
    (via ``_criteria_moved``).
    """
    import scipy.spatial
    from scipy.stats import chi2
    from scipy.stats import f as f_dist

    if model._result is None:
        raise RuntimeError("Model must be fitted before calling drop1().")
    if test not in {"Chisq", "F"}:
        raise ValueError(f"test must be 'Chisq' or 'F', got {test!r}")

    reml_only_terms = _requires_reml_term_names(model)
    if reml_only_terms:
        raise NotImplementedError(
            "drop1() does not support variance-component terms "
            f"{reml_only_terms!r}; boundary-aware REML comparison requires "
            "a dedicated model-comparison contract."
        )

    dev_full = model._result.deviance
    edf_full = model._result.effective_df
    n = len(y)
    from superglm._weight_units import solved_weights, solver_dispersion
    from superglm.diagnostics.separation import left_out_notes
    from superglm.model.input_validation import check_offset_index

    check_offset_index(offset, as_eager_frame(X))
    left_out = bool(left_out_notes(model._interaction_specs))
    if left_out and model._fit_weights is None:
        raise ValueError(
            "drop1() compares fits on the rows this one read, some of the training rows, and "
            "retain_fit_state=False released which; refit with retain_fit_state=True"
        )
    if left_out and np.shape(model._fit_weights) == (n,):
        # Every comparison is on the rows the model was fitted on.
        fitted = np.flatnonzero(model._fit_weights)
        X, n = as_eager_frame(X).take_rows(fitted), len(fitted)
        y, sample_weight, offset = (
            None if values is None else np.asarray(values)[fitted]
            for values in (y, sample_weight, offset)
        )

    phi = solver_dispersion(model._result)
    exponent = model._result.weight_exponent
    # A known-scale family's chi-square reference is its unit dispersion, not the
    # result's: fit() pins phi to 1.0 but fit_path() publishes Pearson dispersion.
    chisq_scale = 1.0 if scale_is_known(model._distribution) else phi
    if sample_weight is None:
        diagnostic_weights = np.ones(n, dtype=np.float64)
    else:
        from superglm.solvers.dispersion import PRIOR_WEIGHTS, model_weight_semantics

        if prior_weights_in_normalizer(model._distribution) and (
            model_weight_semantics(model) == PRIOR_WEIGHTS
        ):
            from superglm._utils import _validate_strict_prior_weights

            diagnostic_weights = _validate_strict_prior_weights(sample_weight, n)
        else:
            diagnostic_weights = np.asarray(sample_weight, dtype=np.float64)

    def deviance_in_units(fitted, frame):
        if not exponent:
            return fitted.result.deviance
        from superglm.model.base import score_rows
        from superglm.solvers.clip_rows import on_likelihood_rows, weighted_deviance_sum

        # Re-form from the fitting means, predicting on the supplied frame
        # after row retirement. Lifting a rounded subnormal deviance afterwards
        # cannot recover the digits its ratio needs. A prediction is read as the
        # fit's deviance reads it: a binomial row past the solver's clip at the
        # clipped mean, or from the likelihood where the fit holds one (``score_rows``).
        mu, held = fitted._fit_mu, None
        if mu is None or len(mu) != n or on_likelihood_rows(fitted.result):
            mu, held = score_rows(
                fitted, frame, offset, y, diagnostic_weights, fitted.predict(frame, offset=offset)
            )
        return weighted_deviance_sum(
            fitted._distribution, y, np.ldexp(diagnostic_weights, exponent), mu, held
        )

    if exponent:
        dev_full = deviance_in_units(model, X)
    rows = []
    separated = []
    led, untested, summary_rows = {}, {}, None
    for name in model._feature_order:
        drop_set = {name}
        for iname in model._interaction_order:
            ispec = model._interaction_specs[iname]
            p1, p2 = ispec.parent_names
            if p1 == name or p2 == name:
                drop_set.add(iname)

        reduced = model._clone_without_features(drop_set, smoothing_resolved=True)
        # A comparison fit is read for its deviance and discarded, so it does not
        # publish its runtime separation finding (``capture_fit_state``); the
        # table does, naming the dropped feature, below.
        reduced._discarded_fit = True
        if criteria:  # Keep fit rows on the reduced fit to score its likelihood scale.
            reduced._config = reduced._config.with_value(retain_fit_state=True)
        reduced_X = _drop1_reduced_frame(reduced, X)
        reduced.fit(reduced_X, y, sample_weight=sample_weight, offset=offset)
        if reduced.result.separation_message is not None:
            separated.append((name, reduced.result.separation_message))
        dev_reduced = deviance_in_units(reduced, reduced_X)
        edf_reduced = reduced.result.effective_df
        delta_dev = dev_reduced - dev_full
        delta_df = max(edf_full - edf_reduced, 1e-4)
        closed = any(closes(model._specs, model._interaction_specs, term) for term in drop_set)
        # Floor the reference d.f. at 1 so a partially collinear term with a fractional
        # delta_df is not given an artificially small p-value.
        reference_df = delta_df if closed else max(delta_df, 1.0)
        shrinks = any(
            getattr(spec, "select", False) or getattr(spec, "_select", False)
            for spec in ({**model._specs, **model._interaction_specs}[term] for term in drop_set)
        )

        if not np.isfinite(phi) or phi < 0.0:
            raise ValueError(
                f"drop1 requires a finite nonnegative fitted dispersion; got phi={phi!r}"
            )
        if phi == 0.0:
            if delta_dev != 0.0:
                raise ValueError(
                    f"drop1 {test} statistic for feature {name!r} is undefined: "
                    "the fitted dispersion phi is zero but dropping the feature "
                    f"changes deviance by {delta_dev!r}"
                )
            stat = 0.0
            p_value = 1.0
        elif test == "F":
            from superglm.solvers.dispersion import (
                model_weight_semantics,
                pearson_residual_degrees_of_freedom,
            )

            stat = (delta_dev / reference_df) / phi
            if exponent and (
                scale_is_known(model._distribution)
                or getattr(model._result, "solver_phi", None) is None
            ):
                stat = float(np.ldexp(stat, -exponent))
            resid_df = pearson_residual_degrees_of_freedom(
                solved_weights(diagnostic_weights, model._result),
                model._result.free_df,
                weight_semantics=model_weight_semantics(model),
            )
            p_value = (
                _dropped_tail(model, drop_set, stat * delta_df, resid_df)
                if closed
                else float(f_dist.sf(stat, reference_df, resid_df))
            )
        else:
            stat = delta_dev / chisq_scale
            if exponent and (
                scale_is_known(model._distribution)
                or getattr(model._result, "solver_phi", None) is None
            ):
                stat = float(np.ldexp(stat, -exponent))
            p_value = (
                _dropped_tail(model, drop_set, stat)
                if closed
                else float(chi2.sf(stat, reference_df))
            )
        if shrinks and phi > 0.0:
            summary_rows = summary_rows or model.summary()._coef_rows
            stat, p_value, part = _parts_test(summary_rows, drop_set)
            if part:
                untested[name] = part
        if found_points(model._specs[name]):
            p_value = np.nan  # its place was chosen on these data
        elif not (shrinks or closed) and edf_full - edf_reduced <= 1e-4:
            p_value = np.nan  # Other columns explain the term, leaving no effective d.f. drop.
        if p_value < 0.05 and not scale_is_known(model._distribution):
            mu = np.asarray(reduced.predict(reduced_X, offset=offset), dtype=np.float64)
            spread = diagnostic_weights * (np.asarray(y, dtype=np.float64) - mu) ** 2
            spread /= reduced._distribution.variance(mu)
            if spread.max() > 0.25 * spread.sum():
                led[name] = spread.max() / spread.sum()

        rows.append(
            {
                "feature": name,
                "deviance_full": float(np.ldexp(dev_full, -exponent)) if exponent else dev_full,
                "deviance_reduced": float(np.ldexp(dev_reduced, -exponent))
                if exponent
                else dev_reduced,
                "delta_deviance": float(np.ldexp(delta_dev, -exponent)) if exponent else delta_dev,
                "delta_df": delta_df,
                "statistic": stat,
                "p_value": p_value,
                **(_criteria_moved(model, reduced) if criteria else {}),
            }
        )

    from superglm.diagnostics.separation import (
        disclose_runtime_separation,
        format_drop1_runtime_message,
    )

    disclose_runtime_separation(
        format_drop1_runtime_message(separated), getattr(model, "_separation", "warn")
    )
    if led:
        named = ", ".join(f"{name!r} ({share:.0%})" for name, share in led.items())
        warn_caller(
            f"drop1(): one row holds over a quarter of the Pearson chi-square of the reduced "
            f"model without {named}. Adding the term can pull down the estimated dispersion and "
            "make an unrelated term appear significant; cap or model extreme responses separately "
            "before relying on these p-values."
        )
    if untested:
        named = "; ".join(f"{name!r}: {part}" for name, part in untested.items())
        warn_caller(
            f"drop1(): no statistic or p_value for {named}. Every listed part lacks a test in "
            "summary(), and dropping the feature removes it alongside the other parts. Check "
            "summary() to see why it has no test and to inspect the remaining parts."
        )
    if not rows:  # No terms to drop: return an empty table with the standard columns.
        columns = "feature deviance_full deviance_reduced delta_deviance delta_df statistic p_value"
        return pd.DataFrame(columns=[*columns.split(), *(["delta_aic", "delta_bic"] * criteria)])
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


def refit_unpenalised(
    model,
    X: FrameLike,
    y: NDArray,
    sample_weight: NDArray | None = None,
    offset: NDArray | None = None,
    *,
    keep_smoothing: bool = True,
):
    """Refit the model with only the active features and no selection penalty."""
    if model._result is None:
        raise RuntimeError("Model must be fitted before calling refit_unpenalised().")

    reml_only_terms = _requires_reml_term_names(model)
    if reml_only_terms:
        raise NotImplementedError(
            "refit_unpenalised() does not support variance-component terms "
            f"{reml_only_terms!r}; an ordinary unpenalised fit cannot preserve "
            "their REML variance-component contract."
        )

    from superglm.solvers.rank import selected_group_name_set

    selected_names = selected_group_name_set(model._result, model._groups)

    inactive = set()
    for name in model._feature_order:
        fgroups = [g for g in model._groups if g.feature_name == name]
        if all(group.name not in selected_names for group in fgroups):
            inactive.add(name)

    for iname in model._interaction_order:
        ispec = model._interaction_specs[iname]
        p1, p2 = ispec.parent_names
        if p1 in inactive or p2 in inactive:
            inactive.add(iname)

    lam2: Any
    if not keep_smoothing:
        lam2 = 0.0
    else:
        lam2 = ...

    new_model = model._clone_without_features(
        inactive, lambda1=0.0, lambda2=lam2, smoothing_resolved=True
    )
    new_model.fit(
        X,
        y,
        sample_weight=sample_weight,
        offset=offset,
    )
    carry_estimates(model, new_model, y)
    return new_model


__all__ = [
    "drop1",
    "refit_unpenalised",
    "relativities",
]
