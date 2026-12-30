"""Box-Cox t distributional family (``BoxCoxTLSS``) for centile curves of positive responses.

Entry point: :class:`BoxCoxTLSS`, modelling ``location``, ``scale``, ``power`` and (when
``heavy_tails=True``) ``df``. Setting ``heavy_tails=False`` drops ``df`` to give Cole and Green's
LMS method.

Not here: row derivatives, window integrals, distribution functions, tail means, CRPS and starting
values (:mod:`superglm.distributional.kernels.box_cox_t`), and compiled Box-Cox jets
(:mod:`superglm.distributional.kernels._box_cox_engines`).

Method: Rigby and Stasinopoulos (2006, *Statistical Modelling* 6(3), 209–229); normal limit,
Cole and Green (1992, *Statistics in Medicine* 11(10), 1305–1319).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

import superglm.distributional.kernels.box_cox_t as law
from superglm.distributional.families._base import readonly
from superglm.distributional.families._compiled_rows import CompiledThirdRows, multiplied_rows
from superglm.distributional.families._declared import (
    DeclaredDirectionsMixin,
    DeclaredDistributionMixin,
    DeclaredInformationMixin,
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
)
from superglm.distributional.families._predictors import (
    DfPredictor,
    LocationPredictor,
    PowerPredictor,
    ScalePredictor,
)
from superglm.distributional.families.gaussian import LowerBoundedLogLink, _validate_scale_floor
from superglm.distributional.families.student_t import _majority, _start_rows, df_limit_note
from superglm.distributional.family import (
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
)
from superglm.distributional.kernels._mean_excess import finite_amounts
from superglm.distributional.likelihood_identity import LOG_ERROR_UNITS
from superglm.links import IdentityLink, LogLink

_LOCATION = "Location: median of the response (unless part of the distribution is cut off at 0)."
_SCALE = "Scale: relative spread around the median (about the coefficient of variation)."
_POWER = (
    "Power: Box-Cox power (1 is symmetric, 0 is symmetric on the log scale, "
    "below 1 lengthens the right tail, above 1 lengthens the left tail)."
)
_DF = (
    "Degrees of freedom: smaller values give heavier tails; "
    "large values approach Cole and Green's LMS method."
)


# Threshold on scale * |power| above which truncation at y = 0 removes a material part of the
# standard law; as it grows, location and scale can diverge together without a finite peak.
_WIDE = 1.0


@lru_cache(maxsize=64)
def _spec(heavy_tails: bool, floor: float) -> DeclaredScalarSpec:
    parameters = tuple(
        # Positive lower parameter support bounds are closed because floor + exp(eta) can round onto them.
        ParameterSpec(
            name,
            link,
            role,
            ParameterSupport(lower=lower, lower_inclusive=bool(lower)),
            label=label,
            description=description,
            raising=raising,
        )
        for name, link, role, lower, label, description, raising in (
            ("location", LogLink(), "location", 0.0, "Location", _LOCATION, None),
            ("scale", LowerBoundedLogLink(floor), "scale", floor, "Scale", _SCALE, "widens"),
            ("power", IdentityLink(), "shape", None, "Power", _POWER, "neither"),
            ("df", LowerBoundedLogLink(1.0), "shape", 1.0, "Degrees of freedom", _DF, "narrows"),
        )[: 4 if heavy_tails else 3]
    )
    return DeclaredScalarSpec(
        law_key=f"box-cox-{'t' if heavy_tails else 'normal'}/v1",
        schema_version=1,
        kernel_module="superglm.distributional.kernels.box_cox_t",
        parameters=parameters,
        response_lower=0.0,
        response_lower_inclusive=False,
        capabilities=FamilyCapabilities(2, True, True, True, False, False, censored_response=True),
        # Carrier -multiplier * log(y), with no constant term.
        carrier_rounding_parameters=(LOG_ERROR_UNITS, 0.0),
    )


@dataclass(frozen=True)
class BoxCoxTLSS(
    CompiledThirdRows,
    DeclaredDistributionMixin,
    DeclaredInformationMixin,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    LocationPredictor,
    ScalePredictor,
    PowerPredictor,
    DfPredictor,
):
    """Box-Cox t responses for centile curves of positive measurements.

    Declare ``location`` (log link), ``scale`` (``log(scale - scale_floor)``),
    ``power`` (identity link) and, when ``heavy_tails=True``, ``df``
    (``log(df - 1)``) predictors. Suitable for positive measurements such as
    height, weight, body-mass index or blood pressure that may lean to one side
    and carry occasional extreme values; call ``predict_quantile(X, p)`` for
    fitted centile curves.

    ``location`` is the median unless part of the distribution is cut off at 0,
    ``scale`` is the relative spread (about the coefficient of variation),
    ``power`` controls skewness (1 is symmetric, 0 is symmetric on the log
    scale, below 1 lengthens the right tail), and ``df`` controls tail weight as
    in :class:`StudentTLSS`.

    ``predict()`` returns the median, ``predict_quantile(X, 0.5)``, not the
    mean: the conditional mean exists only when ``power * df > 1`` for
    ``power > 0`` (always when ``heavy_tails=False`` and ``power >= 0``) or
    ``power < -1``. Rescaling the response multiplies ``location`` and the
    centiles while leaving ``scale``, ``power`` and ``df`` unchanged.

    Parameters
    ----------
    heavy_tails : bool, default=True
        When ``False``, drops ``df`` to fit Cole and Green's (1992) LMS method
        (Box-Cox normal).
    scale_floor : float, default=0.001
        Nonnegative lower bound on ``scale``. Relative to the median, so it
        carries no units.

    See Also
    --------
    StudentTLSS : Symmetric heavy-tailed responses on the real line, modelled by their mean.
    GeneralizedGammaLSS : Skewed positive responses modelled by their mean.
    """

    heavy_tails: bool = True
    scale_floor: float = 0.001

    def __post_init__(self) -> None:
        if not isinstance(self.heavy_tails, bool):
            raise TypeError("heavy_tails must be True or False.")
        object.__setattr__(self, "scale_floor", _validate_scale_floor(self.scale_floor))
        object.__setattr__(self, "_parameters", deepcopy(self.spec.parameters))

    @property
    def spec(self) -> DeclaredScalarSpec:  # ty: ignore[invalid-attribute-override] -- by its form
        return _spec(self.heavy_tails, self.scale_floor)

    def to_config(self) -> dict[str, Any]:
        own = {"heavy_tails": self.heavy_tails, "scale_floor": self.scale_floor}
        return {**super().to_config(), **own}

    def _law_rows(self, y, plan):
        name = "box_cox_t" if self.heavy_tails else "box_cox_normal"
        return multiplied_rows(name, y, self._plan(plan, len(y)))

    def predicted_median(self, theta: NDArray) -> NDArray[np.float64]:
        return readonly(law.quantile(0.5, self._theta(theta)))

    def mean_excess(self, v, theta) -> NDArray[np.float64]:
        values = self._theta(theta)
        return readonly(law.mean_excess(finite_amounts(v, len(values)), values))

    def crps(self, y, theta, threshold: float | None = None) -> NDArray[np.float64]:
        return readonly(law.crps(y, self._theta(theta), threshold))

    @property
    def start_law(self) -> _LogNormalStart | None:
        """Return the log-normal (or log-t on bounded rows) start law used to initialise fits."""
        return _LogNormalStart(self.heavy_tails, self.scale_floor)

    def initialize(self, y, plan) -> InitialParameterState:
        response = self.validate_likelihood_plan(y, plan)
        return self.starts_at(response, plan, self.start_law.initialize(response, plan).theta)[0]

    def _state(self, location, scale, *shape: float) -> InitialParameterState:
        """Return an initial state with ``scale`` kept strictly above ``scale_floor``."""
        scale = np.maximum(scale, 1.5 * self.scale_floor or np.finfo(float).tiny)
        columns = np.broadcast_arrays(location, scale, *shape[: len(self.parameters) - 2])
        return InitialParameterState(np.column_stack(columns))

    def starts_at(self, y, plan, theta, design=None) -> tuple[InitialParameterState, ...]:
        """Build candidate starting states from the log-scale start-law fit ``theta``.

        On complete data, shifts each row's log ``location`` in proportion to its
        scale (up to the median scale), rescales ``scale`` and picks a shared
        ``power`` (and ``df``) from the log residuals. On censored or truncated
        data, keeps ``theta`` directly because the start law already fits ``df``
        to the observed bounds. When ``heavy_tails=True`` and more than half of
        the uncensored weight sits on one value, adds a second start there.
        """
        rows, mass, location, scale = _start_rows(len(y)), plan.multiplier, theta[:, 0], theta[:, 1]
        starts = [InitialParameterState(theta)]
        if plan.observation.is_complete:
            x = np.log(y[rows] / location[rows])
            shift, factor, *shape = law.box_cox_start(x, scale[rows], mass[rows], self.heavy_tails)
            moved = location * np.exp(shift * np.minimum(scale, np.median(scale[rows])))
            starts = [self._state(moved, scale * factor, *shape)]
        if self.heavy_tails and (value := _majority(y, plan)) is not None:
            starts.append(self._state(np.full(len(y), value), 1e-3 * scale, 0.0, 1.2))
        return tuple(starts)

    def censored_recession(self, bounds) -> NDArray[np.bool_]:
        """Flag censored rows whose open censoring bound lets ``location`` diverge."""
        open_end = (bounds.side > 0) & np.isposinf(bounds.upper)
        open_end |= (bounds.side < 0) & ~(bounds.lower > 0.0)
        flags = np.zeros((bounds.n_rows, len(self.parameters)), dtype=bool)
        flags[:, 0] = open_end
        return flags

    def tail_index(self, theta) -> NDArray[np.float64]:
        """Return per-row upper tail index below which positive moments exist."""
        return law.tail_index(self._theta(theta))

    def limited_rows(self, theta: NDArray, y: NDArray, plan) -> NDArray[np.bool_]:
        """Return a ``(rows, parameters)`` mask of where each row's law is near a limit.

        Marks ``location`` and ``scale`` where ``scale * abs(power) > 1``, and ``scale``
        where it sits on ``scale_floor``.
        """
        del y, plan
        rows = np.zeros(theta.shape, dtype=np.bool_)
        rows[:, :2] = (theta[:, 1] * np.abs(theta[:, 2]) > _WIDE)[:, None]
        rows[:, 1] |= theta[:, 1] <= 1.01 * self.scale_floor
        return rows

    def limit_notes(
        self, theta: NDArray, y: NDArray, plan, log_likelihood: float, *, lost: NDArray, names=()
    ) -> tuple[str, ...]:
        """Return the fit warning for rows with ``lost[:, 0]`` set, naming coefficients ``names``."""
        del y, log_likelihood
        rows, each = lost[:, 0], plan.weights.geometry_values
        if not rows.any():
            return ()
        where = {
            1.0: "crowd towards 0 (location goes to 0)",
            -1.0: "spread to very large values (location grows)",
        }
        ends = [
            f"in {each[at].sum():.0f} of {each.sum():.0f} rows the responses {what}"
            for side, what in where.items()
            if (at := rows & (np.sign(theta[:, 2]) == side)).any()
        ]
        return (
            f"SuperLSS BoxCoxTLSS fit: {' and '.join(ends)}, so scale grows without bound or "
            "cannot be distinguished from doing so. Location and scale have no finite estimate "
            f"or usable standard error there ({' and '.join(map(repr, names))}). Fitted centiles, "
            "predict(), scores and expected shortfall still hold; try GeneralizedGammaLSS() for "
            "responses that crowd towards 0.",
        )

    def limit_disclosure(self, names, theta, y, plan, **_) -> str:
        """Return the fit warning when the training rows do not determine ``power`` or ``df`` coefficients ``names``."""
        own = {of: [n for n in names if n.startswith(f"{of}:")] for of in ("power", "df")}
        notes = []
        if own["power"]:
            notes.append(
                "SuperLSS BoxCoxTLSS fit: the training rows do not determine the Box-Cox power for "
                f"{', '.join(map(repr, own['power']))}; the standard error is blank. The responses "
                "vary so little around their median that every power gives nearly the same centiles."
            )
        if own["df"]:
            heaviest = (
                "the mean may not exist), though the bulk centiles still hold; inspect extreme rows"
            )
            light = (
                "The fitted centiles are unaffected; use BoxCoxTLSS(heavy_tails=False) "
                "for the same curves"
            )
            said = {"value": "median", "heaviest": heaviest, "light": light}
            notes.append(df_limit_note(self, own["df"], theta, y, plan, **said))
        return " ".join(note for note in notes if note)


@dataclass(frozen=True)
class _LogNormalStart(BoxCoxTLSS):
    """Start law holding ``power = 0`` (log-normal on complete rows, log-t on bounded rows).

    On censored or truncated data, residuals do not expose the tails directly, so ``df`` is
    estimated during the starting fit.
    """

    start_law: ClassVar[None] = None

    def initialize(self, y, plan) -> InitialParameterState:
        # Rows right-censored at or below 0 carry no information about positive responses.
        mass, x = plan.multiplier * (y > 0.0), np.log(np.where(y > 0.0, y, 1.0))
        centre = np.average(x, weights=mass)
        spread = np.sqrt(np.average((x - centre) ** 2, weights=mass))
        return self._state(
            np.full(len(y), np.exp(centre)),
            spread,
            0.0,
            law.NORMAL_DF if plan.observation.is_complete else 10.0,
        )

    def predictor_rows(self, y, plan, links, shared_last) -> None:
        return None

    @property
    def _kernel(self) -> Any:
        return self

    def _held(self, jets) -> None:
        """Zero every derivative entry involving ``power`` in packed ``jets``."""
        for level, jet in enumerate(jets[1:], 1):
            of = combinations_with_replacement(range(len(self.parameters)), level)
            jet[:, [2 in parameters for parameters in of]] = 0.0

    def carrier(self, y: NDArray, multiplier: NDArray) -> NDArray[np.float64]:
        return law.carrier(y, multiplier)

    def density_jets(self, y, theta, multiplier, *, order: int):
        result = law.density_jets(y, theta, multiplier, order=order)
        self._held(result.jets)
        return result

    def window_jets(self, lower, upper, theta, *, order: int):
        jets, valid = law.window_jets(lower, upper, theta, order=order)
        self._held(jets)
        return jets, valid

    def expected_information(self, theta, multiplier) -> NDArray[np.float64]:
        return law.expected_information(theta, multiplier)


_register_likelihood_reuse_contract(
    BoxCoxTLSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink,),
)

__all__ = ["BoxCoxTLSS"]
