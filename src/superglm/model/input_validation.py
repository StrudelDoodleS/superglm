"""Pure validation and normalization for public fit entry points."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._count_lattice import _not_a_whole_number, whole_yeses
from superglm._frame import EagerFrame, as_eager_frame
from superglm._utils import contract_weights
from superglm.distributions import (
    Binomial,
    Distribution,
    NegativeBinomial,
    Poisson,
    resolve_distribution,
    validate_response,
)
from superglm.features.missing import check_values, numbers_of, refuse_counts, takes_blanks
from superglm.solvers.dispersion import (
    CASE_WEIGHTS,
    FREQUENCY_WEIGHTS,
    PRIOR_WEIGHTS,
    model_weight_semantics,
)


class PriorWeightLatticeWarning(UserWarning):
    """Warned when responses or weights lack an exact discrete probability law.

    Emitted for non-integral Poisson or negative-binomial responses under
    ``weight_semantics="frequency"``, and for non-integer ``sample_weight`` on
    0/1 rows in ``Binomial`` fits under ``weight_semantics="prior"``. Reported
    log-likelihood, AIC, and BIC are then quasi-likelihood values rather than
    exact probabilities; for fixed-parameter fits, coefficients and deviance
    are unaffected.
    """


class FractionalFrequencyWeightWarning(UserWarning):
    """Warned when ``sample_weight`` has non-integral values under ``weight_semantics="frequency"``.

    Replication counts must be whole numbers for exact likelihoods and
    ``sum(w) - edf`` residual degrees of freedom; fractional values produce
    quasi-likelihood criteria. Use ``weight_semantics="prior"`` for precisions
    or exposures.
    """


#: What the caller is doing with theta, which decides how far an interpolated
#: density reaches. The family alone cannot say: a finished auto-theta fit
#: carries a numeric theta, and scoring it refits nothing.
THETA_FIXED = "fixed"  #: given constant, or an already-fitted model being scored
THETA_ESTIMATED = "estimated"  #: profiled and fed back into IRLS (an auto fit)


def _interpolated_density_reach(family, *, theta_role: str) -> str:
    """How far an interpolated counting density reaches into the results.

    It applies wherever a counting family evaluates ``gammaln`` at a fractional
    argument.  Under ``THETA_FIXED`` (a given theta, or a fitted model being
    scored) only the reported likelihood moves; under ``THETA_ESTIMATED`` theta
    is profiled and re-enters ``V(mu)`` and the IRLS weights, so the estimates
    move too.
    """
    if not isinstance(family, NegativeBinomial):
        return " Coefficients, fitted means and deviance are unaffected."
    if theta_role == THETA_FIXED:
        # No theta_hat here, but the interpolated NB factor
        # Gamma(wy + w theta) / Gamma(w theta) is theta-dependent, so any theta
        # inference drawn from this likelihood inherits the interpolation.
        return (
            " Coefficients, fitted means and deviance are unaffected. The "
            "interpolated factor is theta-dependent, so any profile of theta "
            "taken from this likelihood moves with it."
        )
    return (
        " theta_hat is profiled from that interpolated density and then "
        "enters the variance and the IRLS weights, so the coefficients, "
        "fitted means and deviance move as well."
    )


def _theta_role_for(family) -> str:
    """Whether this family will have theta profiled back into the fit.

    ``theta="auto"`` means the fitter will profile it and feed it back, so the
    estimates move.  Any numeric theta -- given by the caller, or stamped in by
    a finished auto fit -- is a constant from here on.
    """
    if isinstance(family, NegativeBinomial) and getattr(family, "theta", None) in ("auto", None):
        return THETA_ESTIMATED
    return THETA_FIXED


def _warn_frequency_counting_response(
    y: NDArray,
    weights: NDArray,
    family,
    theta_role: str | None = None,
    *,
    weight_semantics: str = FREQUENCY_WEIGHTS,
) -> None:
    """Warn when a unit-law counting response (frequency or case weights) is not a whole count.

    Under ``"frequency"`` and ``"case"`` the likelihood is ``w log f(y; mu)``, so the
    weight cannot rescue a fractional response to Poisson or the negative binomial:
    ``gammaln`` at a fractional argument is not a probability, and the reported
    log-likelihood, AIC and BIC are a quasi-likelihood.
    """
    # Carried rows only: a zero weight contributes nothing.
    carried = weights > 0.0
    values = y[carried]
    count = int(np.count_nonzero(_not_a_whole_number(values)))
    if count == 0:
        return
    import warnings

    kind = "A replication count" if weight_semantics == FREQUENCY_WEIGHTS else "A case weight"
    warnings.warn(
        f"{count} of {int(carried.sum())} carried rows have a non-integral response under "
        f'weight_semantics="{weight_semantics}" with a {type(family).__name__} family, '
        f"whose support is the non-negative integers. {kind} "
        "multiplies the per-row density rather than entering it, so it cannot "
        "put a fractional response back on the lattice: the density evaluates "
        "gammaln at a fractional argument, and the reported log-likelihood, "
        "AIC and BIC are a quasi-likelihood rather than an exact density."
        + _interpolated_density_reach(family, theta_role=theta_role or _theta_role_for(family))
        + ' Pass weight_semantics="prior" with y = count / exposure and '
        "sample_weight = exposure if the response is a rate.",
        PriorWeightLatticeWarning,
        stacklevel=5,
    )


def _warn_prior_weighted_binomial(weights: NDArray) -> None:
    """Warn when a Binomial prior ``sample_weight`` on 0/1 rows is not an integer trial count.

    ``w Y ~ Binomial(w, mu)`` requires an integer trial count ``w``; at fractional ``w``, only
    the endpoint terms ``(1 - mu)**w`` and ``mu**w`` are evaluated and they do not sum to 1.
    """
    # A zero weight is an integer and contributes log-density 0.0, so it is excluded from count.
    count = int(np.count_nonzero(_not_a_whole_number(weights)))
    if count == 0:
        return
    import warnings

    warnings.warn(
        f"{count} of {len(weights)} rows have a non-integer sample_weight under "
        'weight_semantics="prior" with a Binomial family, where sample_weight is the '
        "number of trials. At a fractional weight, the endpoint terms (1 - mu)**w and "
        "mu**w do not sum to one: coefficients, fitted means and deviance are unaffected, "
        "but reported log-likelihood, AIC and BIC are quasi-likelihood values and quantile "
        "residuals treat those rows as single trials. Pass integer trial counts under "
        'weight_semantics="prior", or use weight_semantics="case" for non-integer row weights.',
        PriorWeightLatticeWarning,
        stacklevel=5,
    )


#: Relative tolerance for snapping a Binomial prior weight to an integer trial count
#: when floating-point arithmetic introduces drift (for example ``0.07 * 100``).
_WHOLE_TRIALS_TOLERANCE = 1e-9
#: Maximum gap between a supplied binomial proportion and its nearest whole count over its
#: trials: admits three-decimal inputs whether rounded or truncated (``0.667`` or ``0.666``
#: of 3). R's ``glm`` checks ``0.001`` on the count instead, warning at 37 of 300 typed as
#: ``0.123`` (36.9).
_SHARE_TOLERANCE = 1e-3


def contract_rows(
    y: NDArray, sample_weight, *, family, weight_semantics: str, name: str = "sample_weight"
) -> tuple[NDArray, NDArray]:
    """Return ``(y, weights)`` validated and normalised for ``family`` and ``weight_semantics``.

    Weights are validated by ``contract_weights``. For ``Binomial`` under prior weights, each
    weight is the row's trial count: floating-point drift within ``_WHOLE_TRIALS_TOLERANCE``
    snaps to the nearest integer (so ``0.07 * 100`` becomes ``7``), and proportions in ``(0, 1)``
    snap to the nearest whole count over their trials (``0.333`` of 3 becomes ``1 / 3``) when
    within ``_SHARE_TOLERANCE``, otherwise raising ``ValueError`` with remediation guidance.
    Binary 0/1 rows retain fractional prior weights. Zero-weight binomial rows are skipped here.
    """
    weights = contract_weights(
        sample_weight, len(y), family=family, weight_semantics=weight_semantics, name=name
    )
    if not isinstance(family, Binomial):
        return y, weights
    given, y = y, np.asarray(y, dtype=np.float64)
    carried, nearest = weights > 0.0, np.rint(weights)
    validate_response(y[carried], family)
    whole = np.abs(weights - nearest) <= _WHOLE_TRIALS_TOLERANCE * nearest
    if weight_semantics == PRIOR_WEIGHTS and np.any(whole & (weights != nearest)):
        weights = np.where(whole, nearest, weights)
    split = carried & (y > 0.0) & (y < 1.0)
    if not np.any(split):
        return given, weights
    found = f"y contains proportions between 0 and 1 (row {np.argmax(split)}: {y[split][0]:.6g}), "
    if weight_semantics != PRIOR_WEIGHTS:
        raise ValueError(
            f'{found}which weight_semantics="{weight_semantics}" does not accept because '
            "sample_weight weights 0/1 rows rather than giving trial counts. For proportions "
            'of successes, use weight_semantics="prior" with sample_weight=trials.'
        )
    if np.all(weights[carried] == 1.0):
        raise ValueError(
            f"{found}but every row has one trial. Pass the number of trials for each row "
            "as sample_weight=trials; for a proportion that is not a count out of trials, "
            "use SuperLSS with BetaLSS()."
        )
    share = whole_yeses(y, weights)
    broken = np.flatnonzero(split & ~(whole & (np.abs(share - y) < _SHARE_TOLERANCE)))
    if broken.size:
        row = broken[0]
        remedy = (
            f" gives {y[row] * weights[row]:.6g} successes). Each proportion must lie within "
            f"{_SHARE_TOLERANCE:g} of a whole count over its trials; for coarser rounding, pass "
            "np.rint(y * trials) / trials."
            if whole[row]
            else "). Pass the integer number of trials for each proportion as sample_weight."
        )
        raise ValueError(
            f"In {broken.size} of {len(y)} rows, y is not a whole count of successes out of "
            f"integer trials (row {row}: y = {y[row]:.6g} at sample_weight {weights[row]:.6g}"
            f"{remedy}"
        )
    return share, weights


def rows_of(model, y, sample_weight, *, name: str = "sample_weight") -> tuple[NDArray, NDArray]:
    """Apply ``contract_rows`` under the family and weight contract of ``model`` (fitted or not)."""
    family = model._distribution or resolve_distribution(model._family_config)
    semantics = model_weight_semantics(model)
    return contract_rows(y, sample_weight, family=family, weight_semantics=semantics, name=name)


def shared_rows(models, y, sample_weight) -> tuple[Any, Any]:
    """Return normalised ``(y, sample_weight)`` shared across every model in a comparison.

    Applies ``rows_of`` for any binomial ``SuperGLM`` in ``models`` so every compared side
    receives identical snapped proportions and trial counts; returns inputs unchanged otherwise.
    """
    for model in models:
        if y is not None and isinstance(getattr(model, "_distribution", None), Binomial):
            y, trials = rows_of(model, y, sample_weight)
            sample_weight = None if sample_weight is None else trials
    return y, sample_weight


def _check_frequency_counts(weights: NDArray, weight_semantics: str) -> None:
    """Warn when a declared replication count is not a whole number.

    ``"frequency"`` says row ``i`` appears ``w_i`` times, which a fractional
    count cannot, so the likelihood criteria and the ``sum(w) - edf``
    residual d.f. are no longer exact. It warns rather than raises because
    the contract has always accepted fractional weights; under ``"prior"``
    they are well defined and nothing fires.
    """
    if weight_semantics != FREQUENCY_WEIGHTS:
        return
    carried = weights > 0.0
    values = weights[carried]
    count = int(np.count_nonzero(_not_a_whole_number(values)))
    if count == 0:
        return
    import warnings

    warnings.warn(
        f"{count} of {int(carried.sum())} carried rows have a non-integral "
        'sample_weight under weight_semantics="frequency", which declares a '
        "replication count. A row cannot appear a fractional number of times, "
        "so the reported log-likelihood, AIC, BIC and the sum(w) - edf "
        "residual degrees of freedom are a quasi-likelihood rather than exact. "
        'Pass weight_semantics="prior" if the weights are precisions or '
        "exposure -- fractional values are well defined there.",
        FractionalFrequencyWeightWarning,
        stacklevel=4,
    )


def _check_counting_lattice(
    y: NDArray,
    weights: NDArray,
    family,
    weight_semantics: str,
    *,
    theta_role: str | None = None,
) -> None:
    """Warn about replicated counting responses and prior binomial weights.

    Prior Poisson/NB rates may be deliberately adjusted, or carry round-off
    from dividing counts by exposure. They are accepted without an integrality
    warning; fitting and likelihood evaluation use the supplied values.
    """
    if weight_semantics in (FREQUENCY_WEIGHTS, CASE_WEIGHTS):
        # Replication and case weights leave each row's counting support unchanged.
        if not isinstance(family, Poisson | NegativeBinomial):
            return
        _warn_frequency_counting_response(
            y, weights, family, theta_role, weight_semantics=weight_semantics
        )
        return
    if weight_semantics != PRIOR_WEIGHTS:
        return
    if isinstance(family, Binomial):
        _warn_prior_weighted_binomial(weights)


def check_weight_contract(
    y: NDArray,
    weights: NDArray,
    family,
    weight_semantics: str,
    *,
    theta_role: str | None = None,
) -> None:
    """Check frequency replication and binomial likelihood interpretations.

    Fit and evaluation boundaries share this warning policy. Prior-weighted
    Poisson/NB rates are accepted quietly, including fractional adjustments.
    """
    _check_frequency_counts(weights, weight_semantics)
    _check_counting_lattice(y, weights, family, weight_semantics, theta_role=theta_role)


@dataclass(frozen=True)
class ValidatedFitInput:
    """Normalized arrays that are safe to pass into design construction."""

    X: EagerFrame
    y: NDArray[np.float64]
    sample_weight: NDArray[np.float64]
    offset: NDArray[np.float64] | None


def _finite_vector(
    name: str,
    value,
    n_rows: int,
    *,
    require_nonempty: bool = False,
    check_finite: bool = True,
) -> NDArray[np.float64]:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric one-dimensional array") from exc
    if require_nonempty and raw.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    if getattr(raw.dtype, "kind", None) in {"M", "m"}:
        raise ValueError(f"{name} must contain only real numeric values")
    if len(raw) != n_rows:
        raise ValueError(f"{name} must have length {n_rows}, got {len(raw)}")
    try:
        normalized = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain only real numeric values") from exc
    if check_finite and not np.all(np.isfinite(normalized)):
        raise ValueError(f"{name} must contain only finite values")
    return normalized


def _reject_unhashable_values(name: object, values: NDArray) -> None:
    """Raise unless every element of an object column can serve as a level.

    Level tables, encoders and interaction keys all hash these values, so the
    test is `hash` itself; dtype inference cannot see a `str` subclass with
    `__hash__ = None` or a tuple nesting an unhashable member. `deque(...,
    maxlen=0)` drives the map in C, one `hash` call per element.
    """
    try:
        deque(map(hash, values), maxlen=0)
    except (TypeError, ValueError) as exc:
        # `hash` reports refusal as TypeError for the unhashable types and as
        # ValueError for the few objects that hash conditionally, such as a
        # memoryview over a writable buffer. Both mean the same thing here.
        raise ValueError(
            f"X column {name!r} must contain only scalar values or hashable tuple levels"
        ) from exc


def validate_x_columns(
    frame: EagerFrame,
    columns: Iterable[object],
    terms: Mapping[Any, Any] | None = None,
    *,
    numbers: bool = False,
) -> None:
    """Validate configured model columns before feature construction or scoring.

    With ``numbers=True``, columns are validated as numeric inputs so string
    spellings such as ``"inf"`` and ``"nan"`` and non-numeric text are rejected
    with the column name. ``terms`` maps each column to its feature spec; ``NaN``
    is accepted on columns whose term opts in.
    """
    for name in tuple(dict.fromkeys(columns)):
        if not numbers and frame.arrow_strings(name) is not None:
            continue  # every value is a string or missing, which no check below refuses
        values = frame.column_array(name)
        dtype_kind = getattr(values.dtype, "kind", None)
        inferred_dtype = ""
        object_has_complex = False
        if dtype_kind == "O":
            _reject_unhashable_values(name, values)
            inferred_dtype = pd.api.types.infer_dtype(values, skipna=True)
            object_has_complex = inferred_dtype == "complex" or (
                inferred_dtype.startswith("mixed")
                and any(isinstance(value, complex | np.complexfloating) for value in values)
            )
        if dtype_kind == "c" or object_has_complex:
            raise ValueError(f"X column {name!r} must be real-valued")
        numeric_like_object = inferred_dtype in {
            "decimal",
            "floating",
            "integer",
            "mixed-integer-float",
        }
        physical_numeric = dtype_kind in {"b", "i", "u", "f"}
        numeric_column = (
            frame.column_kind(name) in {"numeric", "boolean"}
            or physical_numeric
            or numeric_like_object
        )
        if numeric_column or numbers:
            spec = (terms or {}).get(name)
            try:
                numeric = numbers_of(spec, values)
            except (TypeError, ValueError, OverflowError) as exc:
                if not numeric_column:
                    said = (
                        f"X column {name!r} must contain only values convertible to numbers: {exc}"
                    )
                    if inferred_dtype == "string" and getattr(spec, "period", None) is None:
                        said += f"; for text labels use cat({name!r}) or Categorical()"
                    raise ValueError(said) from exc
                raise ValueError(
                    f"X column {name!r} must contain only real numeric values"
                ) from exc
            if takes_blanks(spec):
                check_values(name, numeric)
            elif not np.all(np.isfinite(numeric)):
                raise ValueError(
                    f"X column {name!r} must contain only finite values; "
                    "non-finite or missing values are not allowed"
                )
            if numeric_column:
                refuse_counts(spec, name, numeric)
            if spec is not None:
                frame._finite_columns.add((name, takes_blanks(spec)))


def check_offset_index(
    value: object,
    frame: EagerFrame | None,
    *,
    name: str = "offset",
) -> None:
    """Refuse a pandas Series offset whose index does not match a pandas frame in row order."""
    if frame is None or not isinstance(value, pd.Series):
        return
    index = getattr(frame.native, "index", None)
    if index is not None and not value.index.equals(index):
        raise ValueError(f"{name} index must match X in row order")


def validate_prediction_offset(
    value,
    n_rows: int,
    *,
    frame: EagerFrame | None = None,
    name: str = "offset",
) -> NDArray[np.float64] | None:
    """Validate a public prediction offset against the scored frame."""
    if value is None:
        return None
    check_offset_index(value, frame, name=name)
    return _finite_vector(name, value, n_rows)


def validate_fit_input(
    X,
    y,
    sample_weight,
    offset,
    *,
    family: Distribution,
    weight_semantics: str,
    required_columns: Iterable[object],
    check_all_columns: bool = False,
    theta_role: str | None = None,
    terms: Mapping[Any, Any] | None = None,
) -> ValidatedFitInput:
    """Validate a public fit call before any feature is built or learned."""
    frame = as_eager_frame(X)
    if len(frame) == 0:
        raise ValueError("X must be non-empty")

    required = tuple(dict.fromkeys(required_columns))
    frame.require_columns(required)
    columns_to_check = frame.columns if check_all_columns else required
    validate_x_columns(frame, columns_to_check, terms)

    n_rows = len(frame)
    # validate_response() performs the universal finite check together with the
    # family-domain check, so avoid scanning the response twice here.
    y_arr = _finite_vector("y", y, n_rows, require_nonempty=True, check_finite=False)
    y_arr, weight_arr = contract_rows(
        y_arr, sample_weight, family=family, weight_semantics=weight_semantics
    )
    offset_arr = validate_prediction_offset(offset, n_rows, frame=frame)
    validate_response(y_arr, family)
    # Contract warnings run after every ordinary validation, so under -W error
    # they never mask the ValueError for invalid input.
    check_weight_contract(y_arr, weight_arr, family, weight_semantics, theta_role=theta_role)
    return ValidatedFitInput(frame, y_arr, weight_arr, offset_arr)
