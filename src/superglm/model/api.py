"""SuperGLM: main model class."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as _numpy  # noqa: F401  # Initialize NumPy before importing numpy.typing.
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from superglm._blas_threads import solver_blas_threads
from superglm._fit_gate import fit_record
from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._warn import quiet_warnings
from superglm.distributions import Distribution
from superglm.features.free_levels import FitProgress
from superglm.links import Link
from superglm.offset_input import offset_frame
from superglm.penalties.base import Penalty
from superglm.solvers.pirls import PIRLSResult
from superglm.terms import BoundTerm, TermInput, TermResults, resolve_label
from superglm.types import FeatureSpec

from . import (
    base,
    explain_ops,
    fit_method,
    fit_ops,
    plot_ops,
    profile_ops,
    report_ops,
    state_ops,
)
from .fit_state import (
    configured_family,
    configured_lambda2,
    configured_link,
    configured_penalty,
    restore_legacy_edited_statistics,
)

_SPLINES_DEPRECATION_MESSAGE = (
    "`splines=` auto-detection is deprecated and will be removed in a future "
    "release; use explicit features such as `features={'age': Spline(...)}`."
)

if TYPE_CHECKING:
    from superglm.diagnostics.discretize import DiscretizationResult
    from superglm.features.change_point import ChangePoint, FoundChangePoint
    from superglm.inference._sandwich_core import SandwichCovariance
    from superglm.inference._term_types import InteractionInference, TermInference
    from superglm.inference.explanation import Explanation
    from superglm.inference.factor_smooths import FactorSmoothResult
    from superglm.inference.metrics import ModelMetrics
    from superglm.inference.random_effects import RandomEffectResult
    from superglm.inference.report import Report
    from superglm.model.fit_ops import PathResult
    from superglm.types import GroupSlice


class SuperGLM:
    """Penalised generalised linear model with splines, group penalties, and REML.

    Supports Poisson, Gaussian, Gamma, NB2, Tweedie, and Binomial families with
    group lasso, group elastic net, sparse group lasso, or ridge penalties.
    Smoothing parameters can be estimated via REML (``fit_reml``) or
    cross-validation (``cross_validate``).
    """

    _specs: dict[Hashable, FeatureSpec]
    _interaction_specs: dict[str, Any]

    def __init__(
        self,
        family: str | Distribution = "poisson",
        link: str | Link | None = None,
        penalty: Penalty | str | None = None,
        selection_penalty: float | Literal["auto"] | None = None,
        spline_penalty: float | dict[str, float] | None = None,
        penalty_features: str | list[str] | None = None,
        # Feature configuration
        features: Mapping[Hashable, FeatureSpec] | None = None,
        splines: list[str] | None = None,
        n_knots: int | list[int] = 10,
        degree: int = 3,
        categorical_base: str = "most_exposed",
        # Interactions
        interactions: list[tuple[str, str] | object] | None = None,
        # Solver options
        active_set: bool = False,
        direct_solve: str = "auto",
        # Discretization
        discrete: bool = False,
        n_bins: int | dict[str, int] = 256,
        # Convergence
        tol: float = 1e-6,
        max_iter: int = 100,
        convergence: str = "deviance",
        retain_fit_state: bool = True,
        separation: str = "warn",
        group_pricing: Literal["rank", "spanned"] = "rank",
        weight_semantics: Literal["prior", "frequency", "case"] = "prior",
        # Threads
        n_jobs: int | Literal["auto"] = "auto",
        max_memory: int | str = "auto",
        *,
        terms: Sequence[TermInput] | None = None,
        cluster: Hashable | None = None,
        horizon: int | None = None,
    ):
        """
        Parameters
        ----------
        family : str or Distribution
            Response distribution. Strings ``"poisson"``, ``"gaussian"``,
            ``"gamma"``, ``"binomial"`` are accepted for parameter-free families.
            For parameterized families use Distribution objects:
            ``Tweedie(p=1.5)``, ``NegativeBinomial(theta=1.0)``, or
            the ``families`` module (e.g. ``families.tweedie(p=1.5)``).
            For ``"binomial"``, ``y`` is 0/1 for single-trial rows or the
            proportion of successes in ``[0, 1]`` with trial counts in
            ``sample_weight``; ``predict()`` returns success probabilities.
        link : str or Link, optional
            Link function. Defaults to the family's configured default link.
        penalty : str or Penalty, optional
            Penalty type. One of ``"group_lasso"``, ``"sparse_group_lasso"``,
            ``"group_elastic_net"``, ``"ridge"``, or a Penalty object.
            Defaults to ``GroupLasso``.
        selection_penalty : float, {"auto"}, or None, optional
            Regularisation strength for the group penalty (feature selection).
            ``None`` (default) and ``0.0`` disable selection. ``"auto"``
            explicitly requests calibration to 10% of lambda_max at fit time.
        spline_penalty : float or dict[str, float], optional
            How strongly ``fit`` smooths each spline: the weight on its
            wiggliness penalty. Defaults to 0.1; ``fit_reml`` estimates its
            own weights. A float sets every term. A dict sets terms by name,
            and a term it does not name is not smoothed (weight 0.0):

            - ``"x"`` sets every penalty of the main effect ``x``, and
              ``"x:z"`` a tensor interaction that is not decomposed.
            - ``"x:<penalty>"`` sets one penalty of a term that has several:
              ``"x:wiggle"`` and ``"x:null"`` under ``select=True``,
              ``"x:d1"`` and ``"x:d2"`` under ``m=(1, 2)``, or
              ``"x:z:margin_x"`` for one margin of a tensor
              (``"x:z:wiggly:margin_x"`` when it is decomposed).
            - ``"x:c[a]"`` sets the level ``a`` of a spline by the
              categorical ``c``; each level takes its own key.

            The more specific key wins: under ``select=True``,
            ``{"x": 5.0, "x:null": 1.0}`` puts 1.0 on the null-space penalty
            and 5.0 on the other. A key that names nothing in the model is
            ignored.
        penalty_features : str or list[str], optional
            Restrict the selection penalty to specific feature or group names.
            ``None`` (default) applies to all penalizable groups.
        features : mapping[hashable, FeatureSpec], optional
            Explicit feature specifications mapping hashable column labels to
            feature objects (``Spline``, ``Categorical``, ``OrderedCategorical``,
            ``Numeric``, ``Polynomial``, ``Piecewise``, ``RandomEffect``).
            Mutually exclusive with *splines* and *terms*. A list of term
            declarations belongs in *terms*; ``features=`` refuses one with a
            ``TypeError``.
        splines : list[str], optional
            Deprecated auto-detection shorthand. Column names in this list are
            treated as splines and all other columns are inferred as categorical
            or numeric. Use explicit ``features={"age": Spline(...)}`` for new
            code. Mutually exclusive with *features*.
        n_knots : int or list[int], default 10
            Number of interior knots for auto-detected ``splines=``. A list gives
            one knot count per column in ``splines``, in order.
        degree : int, default 3
            B-spline degree for auto-detected ``splines=``.
        categorical_base : str, default "most_exposed"
            Base-level strategy for auto-detected categoricals: ``"most_exposed"``,
            ``"first"``, or an explicit level name.
        interactions : list[tuple[str, str] or interaction spec], optional
            Pairs of feature names to interact, or explicit interaction
            specifications such as ``FactorSmooth`` or
            ``TensorInteraction("age", "value", n_knots=(3, 3))``. Each exported
            interaction class fits identically to ``interaction(spec)`` in
            *terms*; custom interaction classes carrying ``parent_names`` and
            ``name`` work here too. Tuple interaction types are auto-detected
            from their parent feature specs. Mutually exclusive with *terms*.
        terms : list of str, BoundTerm, BoundInteraction or mapping, optional
            Keyword only. The model's terms as one list, in the form the
            ``SuperLSS`` family helpers such as ``family.location`` take: a
            column name for a numeric linear term; ``s``, ``cat``, ``re`` and
            ``term`` for main effects; ``ti`` and ``interaction`` for
            interactions; and ``{column: spec}`` mappings, each standing for
            one ``term(column, spec)`` per entry, in the mapping's order. For
            example, ``terms=[s("age", k=10), s("value", k=8), cat("region"),
            "density", ti("age", "value")]``. A list gives the same model as
            the equivalent ``features=`` and ``interactions=``, bit for bit,
            with main effects then interactions in declaration order. Cannot
            be combined with *features*, *splines* or *interactions*. A
            non-default *n_knots*, *degree* or *categorical_base* raises
            ``ValueError``; set those options on each term instead, as in
            ``s("age", n_knots=8)``.
        active_set : bool, default False
            Use active-set cycling in the block coordinate descent solver during
            penalised feature-selection fits (nonzero ``selection_penalty``).
        direct_solve : {"auto", "gram", "qr", "structured"}, default "auto"
            Strategy for the direct IRLS solver (``selection_penalty`` disabled).
            ``"auto"`` uses compact structured elimination for large
            random-effect and factor-smooth (``basis="fs"`` or ``"sz"``)
            terms and the Gram solver otherwise; the choice reads only the
            terms, their sizes and the grouping columns' nesting, and
            ``result.direct_fallback_reason`` says why Gram was chosen. A fit
            never switches solver: when the structured solver cannot proceed
            the fit stops with an error naming the cause, and ``"gram"`` fits
            the model with the dense solver instead. ``"qr"`` uses QR on the
            materialised weighted design, backward-stable but O(n·p²) per
            iteration, for smaller datasets. ``"structured"`` forces
            structured elimination for an eligible random-effect, FS or SZ
            block, and raises for any other model.
        discrete : bool, default False
            Use discretized spline basis matrices for large-*n* fits and REML
            (fREML-style).
        n_bins : int or dict[str, int], default 256
            Number of discretization bins per continuous feature when
            ``discrete=True``. A dict overrides specific features; unnamed
            features default to 256.
        tol : float
            Convergence tolerance for IRLS / PIRLS.  Default ``1e-6``.
            Can also be set per-call via ``fit(tol=...)`` or
            ``fit_reml(pirls_tol=...)``.  Fit-time values take precedence.
            Larger values converge faster but may stop before
            near-separated coefficients have stabilised.
        max_iter : int
            Maximum IRLS / PIRLS outer iterations.  Default ``100``.
        convergence : {"deviance", "coefficients"}
            Convergence criterion.  ``"deviance"`` (default) stops when the
            relative deviance change drops below *tol* and every fitted mean
            has less than about ``sqrt(tol)`` of its scale left to move
            (excluding rows still heading toward a boundary response).
            ``"coefficients"`` (**experimental**) stops when the maximum
            relative coefficient change drops below *tol*.  May not
            converge for near-separated levels where the MLE is at −∞.
        retain_fit_state : bool
            If True (default), keep training-scale fit state such as the fitted
            design matrix for later diagnostics. If False, eagerly computes
            compact inference state after fitting, then releases row-scale
            training caches while preserving prediction, summaries, and term
            confidence intervals.
        separation : {"warn", "error", "ignore"}
            Check for separated cells: categorical levels or crossed cells
            with exposure whose responses all sit on the response boundary
            (no positive response under a log-link Poisson fit, say), so they
            have no finite maximum-likelihood effect. ``"warn"``
            (default) fits them and, once the fit is solved, emits one
            ``SeparationWarning`` naming each with its rows, exposure, the
            response its rows would expect at the base level's rate and the
            response the fit gives them, and the remedies; ``summary()`` flags
            them and leaves their standard errors and p-values blank.
            ``"error"`` raises ``SeparationError`` before fitting;
            ``"ignore"`` turns off both the check and the level hold, so
            ``fit_reml`` keeps separated rows in its smoothing search where they
            can move other rows' predictions and standard errors. To silence the
            warning without disabling the hold, filter ``SeparationWarning`` with
            Python's ``warnings`` module. Terms under an
            active selection penalty, and a ``Categorical`` under a
            ``Constraint.fit.cap`` in ``fit`` and ``fit_reml`` (which enforce
            it, unlike ``fit_path``), are exempt.
            The same mode governs the solver's backstop
            for separation the build scan cannot see (read on the fit
            returned, or each point ``fit_path`` returns, not on a search's
            trial solves), the hold on a
            spline-by-factor level's curve over a boundary-only range, the
            warning for one the fit drives to almost nothing there (never
            refused), and the warning that names the levels of a
            ``FactorSmooth(basis="sz")`` with too few non-zero responses for a
            curve (never refused; such a level keeps a level offset instead of a
            curve in every mode).
            See the how-to *Interactions*, section *Separated cells*.
        group_pricing : {"rank", "spanned"}
            Dimension ``p_g`` at which the selection penalty and the fallback
            df ledger price a group whose spec emits fewer columns than the
            term spans (a categorical interaction with empty or nested
            cells).  ``"rank"`` (default) prices the emitted, identifiable
            width, following the group-lasso literature's derivation of
            ``sqrt(p_g)`` from the df of the group's score statistic.
            ``"spanned"`` prices the width the term spans, so cell pruning is
            a pure reparametrisation of the fit.  The choice moves fitted
            results only for models that combine such an interaction with an
            active group penalty, and moves the reported
            ``effective_df``/``phi``/AIC/BIC of any fit whose df falls back
            to the Breheny-Huang allocation.
        weight_semantics : {"prior", "frequency", "case"}
            What ``sample_weight`` says about a row.  ``"prior"`` (default)
            reads it as an EDM prior weight -- a statement of precision,
            ``Var(Y_i) = phi V(mu_i) / w_i`` -- which is what you have when the
            response is an arithmetic average of ``w_i`` unit observations.
            This is the reading R's ``glm`` and glum give their single weight
            argument, and the one statsmodels calls ``var_weights``.
            ``"frequency"`` reads it as a literal integer replication count, so
            an integer weight is equivalent to repeating the row; that is
            statsmodels' ``freq_weights`` and Stata's ``fweight``.
            ``"case"`` reads it as a nonnegative real observation weight in the
            weighted unit-row log-likelihood ``sum_i w_i log f_unit(y_i | x_i)``,
            with physical-row spline knot geometry, physical-row observation
            count ``n_pos`` for BIC/residual d.f., and ``w_i^2`` variance in
            robust/sandwich checks. Because ``sum(w_i)`` enters the weighted
            likelihood magnitude, rescale positive case weights to mean 1
            (``sum(w_i) = n_pos``) when using penalized fits, REML, or
            model-based standard errors.

            All three agree at ``w == 1``. At fixed smoothing they share
            ``beta``; ``phi``, Wald standard errors, residual degrees of
            freedom, AIC/BIC, and through REML the smoothing parameters and
            fitted surface differ, as does learned knot placement. See the
            explanation *Families and Dispersion Estimation*.
        n_jobs : int or "auto"
            The most threads a fit uses for its heaviest steps: forming the
            weighted Gram block by block and checking the rank of the design.
            Refits and inference on the fitted model (``summary``,
            ``metrics``, ``drop1``, ``estimate_p`` and the like) keep it.
            ``"auto"`` (default) uses the ``SUPERGLM_N_JOBS`` environment
            variable when it is set and the number of physical cores
            otherwise; ``1`` runs those steps on the calling thread.  The
            fitted model does not depend on it: every thread count gives the
            same coefficients, bit for bit.
        max_memory : int, str or "auto"
            The working memory those threads may hold at once, in bytes or as
            a size such as ``"4G"``.  A fit starts fewer threads when each
            needs more than this budget allows, so it is the limit to set on
            a shared machine.  ``"auto"`` (default) uses
            ``SUPERGLM_MAX_MEMORY`` when it is set and otherwise a quarter
            of the machine's memory, or of the container's memory limit
            where that is lower.
        cluster : hashable, optional
            Keyword only. Name of the column in ``X`` identifying rows that
            share noise, such as a week, date, patient or site. When rows in
            the same cluster move together for reasons the model's terms do
            not explain, treating them as independent makes curves too wiggly
            and confidence bands too narrow. With ``cluster`` set,
            ``fit_reml`` measures the shared noise on each curve and adjusts
            smoothing, standard errors, confidence bands and p-values; ``fit``
            and ``fit_ncv`` adjust standard errors, confidence bands and
            p-values. Read only at fit time (never by ``predict``); a missing
            label on any positive-weight row raises an error, and a curve
            carried by fewer than 10 equal clusters emits a warning, because
            its shape can swing between them. Omitting it leaves the standard
            independent-row fit unchanged. Unlike ``re(column)``, which
            estimates a random effect level per label, ``cluster`` estimates
            no levels and makes no assumption about how rows within a cluster
            are related; both can be used together.
        horizon : int, optional
            Keyword only. Number of consecutive distinct sorted labels of
            ``cluster`` covered by each response, such as ``21`` when each
            row's response is a 21-day return. Rows whose labels are fewer
            than ``horizon`` steps apart then share noise too. Requires
            ``cluster``.
        """
        if splines is not None:
            import warnings

            warnings.warn(
                _SPLINES_DEPRECATION_MESSAGE,
                FutureWarning,
                stacklevel=2,
            )

        base.init_model(
            self,
            family=family,
            link=link,
            penalty=penalty,
            lambda1=selection_penalty,
            lambda2=spline_penalty if spline_penalty is not None else 0.1,
            penalty_features=penalty_features,
            features=features,
            splines=splines,
            n_knots=n_knots,
            degree=degree,
            categorical_base=categorical_base,
            interactions=interactions,
            active_set=active_set,
            direct_solve=direct_solve,
            discrete=discrete,
            n_bins=n_bins,
            tol=tol,
            max_iter=max_iter,
            convergence=convergence,
            retain_fit_state=retain_fit_state,
            separation=separation,
            group_pricing=group_pricing,
            weight_semantics=weight_semantics,
            n_jobs=n_jobs,
            max_memory=max_memory,
            terms=terms,
            cluster=cluster,
            horizon=horizon,
        )

    def _parallel_scope(self):
        """The fit's thread and memory limits (``_parallel.estimator_scope``).

        Every public method that can refit, build a Gram or factor the design
        enters it in its own body, not through a wrapper, whose extra frame
        would shift every warning's ``stacklevel``.
        """
        from superglm._parallel import estimator_scope

        return estimator_scope(
            getattr(self, "_n_jobs", "auto"), getattr(self, "_max_memory", "auto")
        )

    def __setstate__(self, state: dict) -> None:
        """Restore a pickle; a retained solver state naming a retired class is dropped.

        Such a model loads and predicts as saved, and its first inference call
        rebuilds the linear system with the current engine
        (``superglm.model.retired_state``).  A v0.35.0 Tweedie model's REML
        memo is dropped, and so is a summary v0.35.0 cached after
        ``estimate_theta`` or one cached beside a record saved before fits
        recorded which standard errors they show
        (``release_saved_mask_summaries``).  A kindless spline the saved fit built as a SCOP
        P-spline is marked to warn at its next build
        (``mark_kindless_saved_on_scop``).  A capped level an older build recorded
        separated is cleared where the fit enforced the cap, and a summary cached beside
        a separated level is dropped (``release_capped_separation_records``,
        ``release_separated_level_summaries``), as is one cached beside a blank in the
        saved mask, from before it blanked what a fit does not determine
        (``release_undetermined_row_summaries``), and standard errors cached beside a
        random effect or factor smooth saved before between-level spreads used their
        own dispersion (``release_single_scale_errors``). Summaries cached before AIC
        counted estimated smoothing or family parameters are dropped
        (``release_uncounted_summaries``), and claim-free levels omitted from
        saved REML ``effective_df`` values are counted on load
        (``count_saved_held_levels``). Terms saved before date units were recorded
        take their unit from the retained training frame (``mark_saved_dates``).
        """
        self.__dict__.update(state)
        restore_legacy_edited_statistics(self)
        # Metadata of a retired fast discrete predictor; nothing reads it.
        self.__dict__.pop("_fast_prediction_state", None)
        from superglm.model.retired_state import (
            count_saved_held_levels,
            mark_retired_linear_state,
            mark_saved_dates,
            release_capped_separation_records,
            release_retired_tweedie_state,
            release_saved_mask_summaries,
            release_separated_level_summaries,
            release_single_scale_errors,
            release_uncounted_summaries,
            release_undetermined_row_summaries,
            release_v0_35_nb_summaries,
        )
        from superglm.offset_input import remember_retained_frame

        # A retained frame carrying the model's own offset column is still the library's.
        remember_retained_frame(self)
        mark_saved_dates(self)
        mark_retired_linear_state(self)
        release_retired_tweedie_state(self)
        release_v0_35_nb_summaries(self)
        release_saved_mask_summaries(self)
        release_capped_separation_records(self)
        release_separated_level_summaries(self)
        release_undetermined_row_summaries(self)
        release_single_scale_errors(self)
        release_uncounted_summaries(self)
        count_saved_held_levels(self)
        from superglm.features._spline_build import mark_kindless_saved_on_scop

        mark_kindless_saved_on_scop(self)

    def __repr__(self) -> str:
        family = type(self._distribution).__name__ if self._distribution else self.family
        fitted = self._result is not None
        if fitted:
            n_params = int(self._result.effective_df)
            dev = self._result.deviance
            return f"SuperGLM(family={family}, fitted=True, {n_params} params, dev={dev:.1f})"
        n_features = len(self._specs) if self._specs else "?"
        return f"SuperGLM(family={family}, fitted=False, {n_features} features)"

    def clone_unfitted(self) -> SuperGLM:
        """Return an independent unfitted model with the same constructor intent.

        The inherited implementation owns the :class:`SuperGLM` constructor
        contract. Subclasses that add constructor parameters must override this
        method so their additional configuration cannot be silently reset.
        """
        if type(self) is SuperGLM:
            return self._config.materialize(SuperGLM)

        import inspect

        base_parameters = set(inspect.signature(SuperGLM.__init__).parameters) - {"self"}
        subclass_parameters = inspect.signature(type(self).__init__).parameters
        additional_parameters = {
            name
            for name, parameter in subclass_parameters.items()
            if name != "self"
            and parameter.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            and name not in base_parameters
        }
        if additional_parameters:
            raise TypeError(
                f"{type(self).__name__} adds constructor configuration "
                f"{sorted(additional_parameters)!r}; override clone_unfitted() "
                "to preserve it explicitly"
            )

        with (
            quiet_warnings(UserWarning, "convergence='coefficients' is experimental"),
            quiet_warnings(FutureWarning, re.escape(_SPLINES_DEPRECATION_MESSAGE) + r"\Z"),
        ):
            try:
                cloned = type(self)(**self._config.constructor_kwargs())
            except TypeError as exc:
                raise TypeError(
                    f"{type(self).__name__} cannot be reconstructed from the "
                    "SuperGLM constructor contract; override clone_unfitted()"
                ) from exc

        cloned._interaction_specs = {
            name: copy.deepcopy(spec) for name, spec in self._config.interaction_templates
        }
        cloned._interaction_order = list(self._config.interaction_order)
        cloned._pending_interactions = tuple(self._config.interactions)
        cloned._config = type(self._config).capture(cloned)
        return cloned

    def to_python(self) -> str:
        """The model as Python that, run on the rows it was fitted on, fits this model again.

        Each term is one variable, places are ``sg.change_point`` objects, and the fit call
        is the one a refit replays, with the non-default arguments from the model's fit call
        that apply to it (after ``fit_ncv``, a ``fit`` call at the chosen smoothing, without
        the search arguments of ``fit_ncv``). Anything the text cannot carry, such as hand
        edits, is a ``#`` line at its head.
        """
        from superglm.model_code import python_text

        return python_text(self)

    def to_c(self, *, within: float | None = None, name: str = "score") -> str:
        """Return the fitted model as a self-contained C99 header that scores one row.

        Use this when a compiled C or C++ program, another language calling C, or a small device
        needs single-row predictions matching :meth:`predict` in nanoseconds without Python; for
        scoring DataFrames in Python, keep using :meth:`predict`. By default each curve is written
        as piecewise cubic polynomials matching :meth:`predict` to floating-point rounding; pass
        ``within`` to write whole-number look-up tables with a proven maximum gap on the scale of
        the linear predictor, together with a whole-number core function.

        Writing the returned string to ``score.h`` (avoid standard C header names such as
        ``math.h`` or ``signal.h``) defines ``double score(...)`` (or ``name``) with one argument
        per input column in term order: ``double`` for numeric terms and curves, ``int`` using the
        header's ``enum`` constants for factor levels, and ``double offset`` last if fitted with
        an offset. The function returns the mean prediction after the inverse link. Pass ``NAN``
        for a blank numeric input and the header's blank level constant for a blank factor where
        the model supports blanks; any row that :meth:`predict` refuses returns ``NAN``. The
        header needs only ``<math.h>`` and ``<stdint.h>``, allocates no memory, holds no state
        (thread-safe), compiles as C99 or C++, and refuses ``-ffast-math``.

        Parameters
        ----------
        within : float, optional
            Write each curve as a look-up table of whole numbers instead, never further than
            ``within`` from :meth:`predict` on the scale of the linear predictor (the prediction
            itself under the identity link, and about ``100 * within`` per cent of it under a log
            link). The header states the actual largest gap (computed over every input, before
            any offset is added) and also defines ``<name>_core()`` in whole numbers only. A curve
            that is not flat past its ends returns ``NAN`` outside the range stated in the header,
            which extends the fitted range to the end of its outer cell.
        name : str, default "score"
            Name of the generated C scoring function: a free C identifier of at most 31
            characters.

        Returns
        -------
        str
            Text of the self-contained C99 header (also valid C++).

        Raises
        ------
        NotImplementedError
            If the model contains interactions other than a curve by factor, a curve by factor
            with ``within`` set, a curve of degree above 3, or a link or term class not shipped
            by superglm.
        ValueError
            If ``name`` is not a free C identifier, ``within`` is not a positive finite number,
            or the requested ``within`` exceeds the cell limit or 32-bit whole-number precision.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import superglm as sg
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame({"momentum": rng.normal(size=500)})
        >>> model = sg.SuperGLM(family="gaussian", terms=[sg.s("momentum")])
        >>> model = model.fit_reml(X, np.tanh(X["momentum"]) + rng.normal(0, 0.1, 500))
        >>> "double score(double momentum)" in model.to_c()
        True
        """
        from superglm.export.c_header import c_text

        return c_text(self, within, name)

    def bind_levels(
        self,
        X: FrameLike,
        sample_weight: NDArray | None = None,
        *,
        offset: NDArray | None = None,
    ) -> SuperGLM:
        """Bind categorical level universes from the outermost frame.

        Runs the same pre-pass ``cross_validate`` applies to its own input:
        for every categorical-family feature, resolve the level universe and
        any unresolved ``most_exposed`` base from *X*, and store the result on
        this model's configuration.  Call it with the FULL frame before any
        train/val/test carve; every subsequent fit on any slice then shares one
        universe, and a level living only in the holdout is a pinned known
        level rather than a predict-time error.

        Explicit ``levels=`` on a term always wins, and a frame value outside
        such a declared universe fails here rather than at fit.  Re-calling
        replaces the stored bindings.  Returns ``self`` so construction chains:
        ``model = SuperGLM(...).bind_levels(df)``.  ``offset`` is the rows'
        offset, which a term on the model's own offset (``OFFSET``) reads.
        """
        from superglm.model.binding_ops import (
            binding_frame,
            resolve_level_bindings,
            validate_binding_weight,
        )

        frame = binding_frame(self, as_eager_frame(X), offset)
        # The weight decides the pinned base and which levels count as empty
        # for every later fit, so it is validated here as `fit` validates its own.
        sample_weight = validate_binding_weight(sample_weight, len(frame))
        # strict=True: this frame is the caller's stated universe source, so a
        # column that cannot bind is an error now, not a surprise per fold.
        bindings = resolve_level_bindings(self, frame, sample_weight, strict=True)
        stored = tuple(bindings.items()) if bindings else None
        self._level_bindings = stored
        self._config = self._config.with_value(level_bindings=stored)
        self._config_revision += 1
        return self

    @property
    def features(self) -> dict:
        """Defensive fitted/configured feature-spec view."""
        return copy.deepcopy(self._specs)

    @property
    def family(self):
        """Defensive copy of configured family intent."""
        return copy.deepcopy(configured_family(self))

    @family.setter
    def family(self, value) -> None:
        owned = copy.deepcopy(value)
        self._family_config = owned
        if hasattr(self, "_config"):
            self._config = self._config.with_value(family=owned)
            self._config_revision += 1

    @property
    def link(self):
        """Defensive copy of configured link intent."""
        return copy.deepcopy(configured_link(self))

    @link.setter
    def link(self, value) -> None:
        owned = copy.deepcopy(value)
        self._link_config = owned
        if hasattr(self, "_config"):
            self._config = self._config.with_value(link=owned)
            self._config_revision += 1

    @property
    def penalty(self):
        """Defensive copy of the configured penalty template."""
        return copy.deepcopy(configured_penalty(self))

    @penalty.setter
    def penalty(self, value) -> None:
        owned = copy.deepcopy(value)
        self._penalty_config = owned
        if hasattr(self, "_config"):
            self._config = self._config.with_value(penalty=owned)
            self._config_revision += 1

    @property
    def selection_penalty(self) -> float | Literal["auto"] | None:
        """Configured selection-penalty intent."""
        return configured_penalty(self).lambda1

    @selection_penalty.setter
    def selection_penalty(self, value: float | Literal["auto"] | None) -> None:
        penalty = copy.deepcopy(configured_penalty(self))
        penalty.lambda1 = base.normalize_selection_penalty(value)
        self.penalty = penalty

    @property
    def selection_penalty_(self) -> float:
        """Resolved selection penalty from the latest successful fit."""
        if self._fit_state is None:
            raise RuntimeError("Model is not fitted")
        return self._fit_state.selection_penalty

    @property
    def lambda2(self):
        """Defensive copy of configured smoothing penalties."""
        return copy.deepcopy(configured_lambda2(self))

    @lambda2.setter
    def lambda2(self, value) -> None:
        owned = copy.deepcopy(value)
        self._lambda2_config = owned
        if hasattr(self, "_config"):
            self._config = self._config.with_value(lambda2=owned)
            self._config_revision += 1

    @property
    def distribution_(self) -> Distribution:
        """Resolved distribution from the latest successful fit."""
        if self._fit_state is None:
            raise RuntimeError("Model is not fitted")
        return copy.deepcopy(self._fit_state.distribution)

    @property
    def theta_(self) -> float:
        """Resolved NB2 dispersion parameter from the latest successful fit."""
        distribution = self.distribution_
        theta = getattr(distribution, "theta", None)
        if theta is None or theta == "auto":
            raise AttributeError("theta_ is only available after fitting a negative-binomial model")
        return float(theta)

    # ── Core model operations ─────────────────────────────────────

    def _clone_without_features(self, drop, *, lambda1=..., lambda2=..., smoothing_resolved=False):
        return base.clone_without_features(
            self, drop, lambda1=lambda1, lambda2=lambda2, smoothing_resolved=smoothing_resolved
        )

    def _auto_detect_features(self, X, sample_weight=None):
        return base.auto_detect(self, as_eager_frame(X), sample_weight)

    def _add_interaction(self, feat1, feat2, name=None, **kwargs):
        return base.model_add_interaction(self, feat1, feat2, name=name, **kwargs)

    def _build_design_matrix(self, X, y, sample_weight, offset):
        return base.model_build_design_matrix(
            self,
            as_eager_frame(X),
            y,
            sample_weight,
            offset,
        )

    # ── Fit ───────────────────────────────────────────────────────

    @property
    def free_levels_model_(self) -> SuperGLM | None:
        """The last fit's alternate with ordered levels free, or None (``compare_free_levels``)."""
        return getattr(self, "_free_levels_model", None)

    def fit(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        tol: float | None = None,
        max_iter: int | None = None,
        convergence: str | None = None,
        record_diagnostics: bool = False,
        compare_free_levels: bool | BoundTerm = False,
        progress_callback: FitProgress | None = None,
    ) -> SuperGLM:
        """Fit the model to data.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Feature matrix with columns matching registered features. Lazy frames
            must be collected before fitting.
        y : array-like
            Response variable.
        sample_weight : array-like, optional
            Observation weights, read under the model's declared
            ``weight_semantics``. Defaults to 1 for all observations.

            Under ``"prior"`` (the default) they are EDM prior weights:
            ``Y_i ~ ED(mu_i, phi / w_i)``, so
            ``Var(Y_i | x_i) = phi * V(mu_i) / w_i``, and estimated dispersion
            uses the count of positive-weight rows minus ``edf``. Under
            ``"frequency"`` they are replication counts: once feature geometry
            is fixed, integer weights are likelihood-equivalent to row
            replication, and estimated dispersion uses ``sum(w) - edf``. A
            Tweedie fit under ``"prior"`` additionally requires finite,
            strictly positive weights, because its compound-Poisson normalizer
            carries ``log w``.

            Weights affect fitting but do not enter the linear predictor or
            automatically scale the conditional mean. The model mean is
            ``mu_i = g**-1(x_i.T @ beta + offset_i)``.
        offset : array-like, optional
            Offset added to the linear predictor. ``sample_weight`` does not supply an
            offset. To make a raw-count mean scale with exposure, pass
            ``offset=np.log(exposure)``. For a per-exposure response, pass exposure as
            ``sample_weight`` without adding it again to the linear predictor. A pandas
            ``Series`` must match ``X``'s index in row order (otherwise ``ValueError``
            is raised).
        tol : float, optional
            Convergence tolerance for IRLS / PIRLS, overriding constructor ``tol``
            for this call.
        max_iter : int, optional
            Maximum IRLS / PIRLS iterations, overriding constructor ``max_iter``
            for this call.
        convergence : {"deviance", "coefficients"}, optional
            Convergence criterion, overriding constructor ``convergence`` for this
            call. ``"coefficients"`` is experimental and emits a ``UserWarning``.
        record_diagnostics : bool, default False
            If True, record per-iteration IRLS diagnostics (W range,
            mu/eta range, step halvings, worst-observation indices) on
            ``result.iteration_log``.  Useful for debugging convergence.
        compare_free_levels : bool or BoundTerm, default=False
            Fit one alternate model with all eligible ordered terms (``True``)
            or the given term replaced by plain categoricals. Read the fitted
            alternate from ``free_levels_model_``.
        progress_callback : callable, optional
            Called as ``progress_callback(phase, details)`` when the primary
            fit and any free-level fit begin.

        Returns
        -------
        SuperGLM
            The fitted model (self).
        """
        with fit_record(self, "fit", locals()):
            arguments = fit_method.changed_arguments(_FIT, locals())
            # Resolve fit controls: explicit kwargs > constructor fallback
            resolved_tol = tol if tol is not None else self._tol
            resolved_max_iter = max_iter if max_iter is not None else self._max_iter
            resolved_convergence = convergence if convergence is not None else self._convergence
            if resolved_convergence not in ("deviance", "coefficients"):
                raise ValueError(
                    f"convergence must be 'deviance' or 'coefficients', got {resolved_convergence!r}"
                )
            if convergence == "coefficients":
                import warnings

                warnings.warn(
                    "convergence='coefficients' is experimental. Near-separated levels "
                    "have no finite MLE, so coefficient-based convergence may not "
                    "terminate or may produce numerically unstable results. "
                    "Use convergence='deviance' (default) for production fits.",
                    UserWarning,
                    stacklevel=2,
                )

            from superglm.diagnostics.separation import disclosure_scope

            with solver_blas_threads(), self._parallel_scope(), disclosure_scope(self):
                return fit_ops.fit(
                    self,
                    X,
                    y,
                    sample_weight,
                    offset,
                    tol=resolved_tol,
                    max_iter=resolved_max_iter,
                    convergence=resolved_convergence,
                    record_diagnostics=record_diagnostics,
                    compare_free_levels=compare_free_levels,
                    progress_callback=progress_callback,
                    arguments=arguments,
                )

    def fit_path(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        n_lambda: int = 50,
        lambda_ratio: float = 1e-3,
        lambda_seq: NDArray | None = None,
    ) -> PathResult:
        """Fit a regularization path from lambda_max down to lambda_min.

        Warm-starts each lambda from the previous solution, and leaves the
        model fitted at the last one.  The returned ``coef_path`` and
        ``intercept_path`` are raw coefficients: beside a numeric column far
        from zero, rebuilding predictions from them cancels the column's
        offset (``PathResult``); predict with a fitted model instead.
        With ``NegativeBinomial("auto")``, one size is estimated as in :meth:`fit`
        and held fixed across the whole path.
        """
        with fit_record(self, "fit_path", locals()):
            from superglm.diagnostics.separation import disclosure_scope

            with solver_blas_threads(), self._parallel_scope(), disclosure_scope(self):
                return fit_ops.fit_path(
                    self,
                    X,
                    y,
                    sample_weight,
                    offset,
                    n_lambda=n_lambda,
                    lambda_ratio=lambda_ratio,
                    lambda_seq=lambda_seq,
                )

    def fit_reml(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        max_reml_iter: int | None = None,
        reml_tol: float | None = None,
        pirls_tol: float | None = None,
        max_pirls_iter: int | None = None,
        lambda2_init: float | Mapping[str, float] | None = None,
        interaction_mode: str = "full",
        runtime_validation: str | bool | None = None,
        verbose: bool = False,
        w_correction_order: int = 1,
        compare_free_levels: bool | BoundTerm = False,
        progress_callback: FitProgress | None = None,
    ) -> SuperGLM:
        """Fit with REML estimation of per-term smoothing parameters.

        It optimizes a Laplace approximate REML objective over per-term
        smoothing parameters, and does not support a selection penalty:
        configure ``selection_penalty=None`` or ``0.0``. For sparse/group
        selection, use ``fit()`` or ``fit_path()``; to let REML shrink spline
        null spaces, use ``select=True`` on the spline terms.

        A Tweedie power within about 0.005 of 1, or further out for repeated
        responses, makes the dispersion profile multimodal; each solve then
        searches it globally, and a power too close to 1 for that search
        raises ``superglm.NearPoissonDispersionError``.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Feature matrix. Lazy frames must be collected before fitting.
        y : array-like
            Response variable.
        sample_weight : array-like, optional
            Observation weights, read under the model's declared
            ``weight_semantics``. Under ``"prior"`` (the default) they state a
            precision, ``Var(Y_i | x_i) = phi * V(mu_i) / w_i``; under
            ``"frequency"`` they are replication counts and integer weights are
            likelihood-equivalent to row replication once feature geometry is
            fixed. The contract sets the likelihood size the REML criterion
            profiles against, and so reaches the selected smoothing parameters
            as well as the dispersion. Weights affect fitting but do not enter
            the linear predictor or automatically scale the conditional mean.
        offset : array-like, optional
            Offset added to the linear predictor (not supplied by
            ``sample_weight``).
        max_reml_iter : int, optional
            Maximum REML outer iterations (default 50), at least 1 when there
            is a smoothing parameter to estimate. The cap only stops
            the search: no step before it depends on it, so a fit's path up
            to any cap is the same. A fit that reaches the cap is returned
            with a ``ConvergenceWarning``,
            ``reml_diagnostics()["converged"]`` is ``False``, and ``summary()``
            states why. A cold exact fit with at least eight smoothing
            parameters and no ``RandomEffect`` or ``FactorSmooth`` term may
            first run up to 20 fast approximate pre-solve updates, whatever
            the cap;
            ``reml_diagnostics()["n_reml_iter"]`` counts the exact loop and
            ``["n_presolve_iter"]`` the pre-solve.
        reml_tol : float, optional
            Stopping tolerance for smoothing-parameter selection, a positive
            number. Defaults to ``1e-9`` (``1e-6`` for
            ``interaction_mode="fast_candidate"`` on models with
            interactions, and for ``estimate_p`` search candidates;
            explicit values on the discrete path are floored at ``1e-12``). The
            optimizer stops when both the log-lambda gradient and objective
            change drop below ``reml_tol * (1 + |objective|)`` on active terms
            (with the score test also capped at ``1e-4`` nats per log-lambda at
            default fidelity, scaling proportionally with ``reml_tol``), or when
            the Newton step and estimated remaining distance drop below
            ``min(1e-3, 1e6 * reml_tol)`` in log-lambda on an unmodified
            positive-definite Hessian
            (``termination_reason="newton_step_tolerance"``). Near-flat
            directions with gradient below that score limit and negligible
            relative row curvature are frozen in place and recorded under
            ``reml_diagnostics()["profile"]["reml_freeze_decision"]``. Stopping
            at line-search precision reports
            ``termination_reason="converged_at_precision"`` with
            ``converged=True``; ``"line_search_failed"`` with
            ``converged=False`` indicates an unresolved stall. Looser values
            (such as ``1e-6``) run faster but leave standard errors less
            settled before predictions change.
        pirls_tol : float, optional
            Inner PIRLS/IRLS convergence tolerance. Defaults to constructor
            ``tol`` (1e-6).
        max_pirls_iter : int, optional
            Maximum inner PIRLS iterations per REML step. Defaults to
            constructor ``max_iter`` (100).
        lambda2_init : float or mapping, optional
            Starting smoothing parameters. A mapping keyed by smoothing
            component or group name (such as an earlier fit's
            ``reml_diagnostics()["lambdas"]``) warm-starts each named component
            so refits on similar data take fewer outer iterations. Values must
            be finite and positive; unnamed and fixed-policy components start as
            usual. Partially named terms start cold and unknown keys are
            ignored, each with a ``UserWarning``. Coefficients are not carried
            over, and in a flat objective region a different start can stop at
            a different point. A float or ``None`` uses the default start. When
            no mapping warm-starts the search, the fit checks at the end
            whether the criterion has a lower minimum in another basin and, if
            so, runs a second search and keeps the lower-criterion answer; a
            mapping that warm-starts a term turns this check off, and
            ``reml_diagnostics()["second_search"]`` and
            ``["second_search_kept"]`` record what happened. The kept answer is
            the one with the lower criterion, which is not always closer to the
            truth when the two minima are nearly tied. Models with more than
            300 slope coefficients, a random effect or factor smooth kept in
            compact structured form, or fit-time rules with a change point to
            find are not checked.
        interaction_mode : {"full", "fast_candidate"}, default "full"
            ``"full"`` runs standard REML. ``"fast_candidate"`` caps outer
            updates at 5 (and defaults ``reml_tol`` to ``1e-6`` when
            ``reml_tol`` is not passed) for models with interactions before
            running the normal final refit; models without interactions run
            unchanged. Intended for screening candidate interactions before a
            full final fit.
        compare_free_levels : bool or BoundTerm, default=False
            Fit one alternate with all eligible ordered terms as categoricals
            (``True``), or the selected bound term. Read the fitted alternate
            from ``free_levels_model_``.
        progress_callback : callable, optional
            Called as ``progress_callback(phase, details)`` when the primary
            fit and any free-level fit begin.
        runtime_validation : optional
            Deprecated and ignored. Emits a ``FutureWarning`` when passed.
        verbose : bool, default False
            If True, print per-iteration REML progress.
        w_correction_order : {1, 2}, default 1
            Order of the implicit-differentiation working-weight correction on
            the exact REML path. ``1`` gives the exact objective and gradient
            with a modified-Newton Hessian (faster); ``2`` adds the exact
            d²W/dη² Hessian cross-terms (Wood 2011, Appendix C).

        Returns
        -------
        SuperGLM
            The fitted model (self).
        """
        if runtime_validation is not None:
            import warnings

            warnings.warn(
                "fit_reml(runtime_validation=...) has no effect: the post-fit check it "
                "controlled has been retired. Remove the argument; it will be removed "
                "in a future release.",
                FutureWarning,
                stacklevel=2,
            )
        with fit_record(self, "fit_reml", locals()):
            arguments = fit_method.changed_arguments(_FIT_REML, locals())
            # Resolve PIRLS controls: explicit kwargs > constructor fallback
            resolved_pirls_tol = pirls_tol if pirls_tol is not None else self._tol
            resolved_max_pirls_iter = (
                max_pirls_iter if max_pirls_iter is not None else self._max_iter
            )

            from superglm.diagnostics.separation import disclosure_scope
            from superglm.solvers.centered_system import reuse_data_factors

            with (
                solver_blas_threads(),
                self._parallel_scope(),
                reuse_data_factors(),
                disclosure_scope(self),
            ):
                return fit_ops.fit_reml(
                    self,
                    X,
                    y,
                    sample_weight,
                    offset,
                    max_reml_iter=max_reml_iter,
                    reml_tol=reml_tol,
                    pirls_tol=resolved_pirls_tol,
                    max_pirls_iter=resolved_max_pirls_iter,
                    lambda2_init=lambda2_init,
                    interaction_mode=interaction_mode,
                    verbose=verbose,
                    w_correction_order=w_correction_order,
                    compare_free_levels=compare_free_levels,
                    progress_callback=progress_callback,
                    arguments=arguments,
                )

    def update(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        last: int | None = None,
        half_life: float | None = None,
        replace: bool = False,
    ) -> SuperGLM:
        """Refit a Gaussian identity-link model from new rows alone, matching ``fit_reml()``.

        Use this when a model fitted with :meth:`fit_reml` is refitted repeatedly as new batches
        arrive and you want the same fit over all rows kept without re-reading the old rows. It
        requires ``family="gaussian"`` with the identity link, because only then can old rows be
        replaced by weighted sums; cost scales with the labels kept and column count rather than
        total real rows, and old rows need not be kept on disk.

        The model retains at most ``q + 2`` squeezed rows per label of the ``cluster=`` column
        (or in total without ``cluster=``) for ``q`` raw columns, and pickling saves them so the
        next update can load from a file. After updating, the model matches :meth:`fit_reml` on
        all rows kept using the first fit's knots, known levels and boundaries.

        The updated model retains no training rows, as after ``retain_fit_state=False``: methods
        that read training rows raise an error asking for a refit, and ``free_levels_model_`` is
        ``None``. Under ``discrete=True``, covariates are read exactly, not binned.
        Values outside the first fit's range follow :meth:`predict`, and a level whose last rows
        have left predicts as the base level until it returns.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            The new rows, with the same columns supplied to :meth:`fit_reml`.
        y : array-like
            Responses for the new rows.
        sample_weight : array-like, optional
            Sample weights for the new rows, interpreted under the model's ``weight_semantics``.
        offset : array-like, optional
            Offsets for the new rows.
        last : int, optional
            Keep only the newest ``last`` labels of the ``cluster=`` column once the new rows are
            added. Older labels are dropped permanently for subsequent updates as well.
        half_life : float, optional
            Exponential fade over ``cluster=`` labels: a label ``k`` labels before the newest
            receives weight ``0.5 ** (k / half_life)``. Applies to this fit only; the stored
            squeezed rows remain unfaded.
        replace : bool, default False
            Replace all held rows for incoming ``cluster=`` labels with the new rows (for
            example, after revising an earlier date). Supplying only zero-weight rows for a label
            withdraws it. When ``False``, passing a label already held raises ``ValueError``.

        Returns
        -------
        SuperGLM
            The updated model (``self``). A refused call leaves the model unchanged.

        See Also
        --------
        fit_reml : The first fit, from real rows.
        """
        from superglm.diagnostics.separation import disclosure_scope
        from superglm.model import update_ops
        from superglm.solvers.centered_system import reuse_data_factors

        with (
            fit_record(self, "update", locals()),
            solver_blas_threads(),
            self._parallel_scope(),
            reuse_data_factors(),
            disclosure_scope(self),
        ):
            return update_ops.update(
                self,
                X,
                y,
                sample_weight,
                offset,
                last=last,
                half_life=half_life,
                replace=replace,
            )

    def fit_ncv(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        groups: Any = None,
        cv: Any = None,
        neighbours: Any = None,
        max_ncv_iter: int | None = None,
        ncv_tol: float | None = None,
        pirls_tol: float | None = None,
        max_pirls_iter: int | None = None,
        lambda2_init: Mapping[str, float] | None = None,
    ) -> SuperGLM:
        """Fit with smoothing parameters chosen by held-out prediction.

        Uses neighbourhood cross-validation (Wood, arXiv 2404.16490) to choose
        smoothing parameters when rows are not conditionally independent — for
        example repeated policies, fleets, calendar periods or neighbouring
        spatial cells. For each neighbourhood, a set of rows is removed from
        the fit and a subset of those rows is predicted; the search minimises
        the summed weighted held-out deviance over the estimated smoothing
        parameters. Leave-out fits are exact for a Gaussian identity model; for
        every other family and link, each leave-out prediction is one Newton step
        from the full fit using the observed Hessian.

        Once smoothing is chosen, the model is fitted and published at those
        smoothing parameters just like :meth:`fit`: coefficients, standard
        errors, effective degrees of freedom and the Pearson scale are the
        ordinary ones at the chosen smoothing (standard errors are not adjusted
        for residual dependence).

        What is held out depends on the arguments passed:

        - none of ``groups``, ``cv`` and ``neighbours``: every row is removed
          and scored on its own;
        - ``groups`` alone: every distinct group label is removed and scored as
          one block;
        - ``cv`` (optionally with ``groups`` forwarded to ``cv.split``): for
          each ``(train, test)`` split, rows outside ``train`` are removed and
          ``test`` rows are scored, so a forward-in-time splitter scores later
          periods from earlier ones;
        - ``neighbours`` alone: each row is scored after removing the rows
          listed for it (including itself).

        Every built-in family and link of ``SuperGLM`` is supported without
        binning (``discrete=False``), as is any custom family or link that
        declares ``reml_curvature`` and supplies the derivatives needed for
        observed curvature. With ``NegativeBinomial("auto")``, ``fit_reml``
        estimates the size first and holds it fixed while smoothing is searched.
        Unsupported configurations — ``discrete=True``,
        a nonzero or ``"auto"`` ``selection_penalty``, ``RandomEffect``,
        ``FactorSmooth``, fit-time shape-constrained terms,
        ``direct_solve="structured"``, invalid controls or hold-out arguments,
        and any neighbourhood that removes every positive-weight row of an
        unpenalised categorical level (including the reference level) — are
        refused before any solve runs, leaving any earlier fit intact. A
        neighbourhood whose remaining rows fail to identify the model is
        refused before the search starts. Splines with ``select=True`` or a
        fixed :class:`~superglm.LambdaPolicy` are supported.

        Fewer than 10 neighbourhoods (including a single train/test split) fit
        with a ``UserWarning`` that the criterion is noisy. An unconverged
        search or final coefficient fit, a search that finds no finite
        criterion (returning a coefficient fit at the starting smoothing
        without held-out tables), or an estimated smoothing parameter left on a
        search-range limit returns a fitted model with a
        ``ConvergenceWarning``. So does a response that lies very far from
        zero compared with its spread (less its offset): the coefficient fits
        then stop at the limit of floating-point accuracy, and the model is
        returned with the smoothing the search chose, its held-out tables and
        the advice to subtract a constant from the response.
        :meth:`ncv_diagnostics` records every verdict,
        :meth:`summary` names ``NCV`` and repeats any convergence or bound
        note, and :meth:`reml_diagnostics` reports ``enabled=False`` with
        ``criterion="ncv"``.

        See :doc:`Choose smoothing by held-out prediction </how-to/choose-smoothing-by-holdout>`.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Feature matrix. Lazy frames must be collected before fitting.
        y : array-like
            Response variable.
        sample_weight : array-like, optional
            Observation weights (default ``None``, equivalent to 1 for every
            row), read under the model's declared ``weight_semantics``. Under
            either ``"prior"`` or ``"frequency"``, each scored row's held-out
            deviance is multiplied by its weight; ``weight_semantics`` sets the
            likelihood-size divisor of ``criterion_mean`` (the count of
            positive-weight scored pairs under ``"prior"``, the sum of their
            weights under ``"frequency"``). A zero-weight row stays out of
            every fit and adds nothing to the criterion, though it is still
            predicted when scored. Under ``"frequency"``, a row's replicates
            leave the fit together. Weights do not enter the linear predictor or
            automatically scale the conditional mean.
        offset : array-like, optional
            Offset added to the linear predictor (default ``None``), applied to
            both the full fit and every held-out prediction (not supplied by
            ``sample_weight``).
        groups : array-like, optional
            One non-missing label per row of ``X`` (default ``None``). Passed
            alone, each distinct label is held out in turn (at least two labels
            are required). Passed with ``cv``, forwarded to
            ``cv.split(X, y, groups)``. Cannot be combined with ``neighbours``.
        cv : splitter, optional
            Object with a ``split(X, y, groups)`` method, such as scikit-learn's
            ``KFold``, ``GroupKFold`` or ``TimeSeriesSplit`` (default ``None``).
            Called once and frozen for the whole search. Each split must have
            non-empty test rows disjoint from training rows, with no repeated
            row positions. Cannot be combined with ``neighbours``.
        neighbours : sequence of array-like or scipy sparse matrix, optional
            Per-row neighbourhoods (default ``None``): either a sequence of
            length ``len(X)`` giving, for each row, the integer positions of the
            rows removed with it, or an ``n x n`` sparse matrix whose stored
            entries in row ``i`` mark the rows removed with row ``i``. Only the
            focal row itself is scored, and it is added to its own removed set
            if omitted. Cannot be combined with ``groups`` or ``cv``.
        max_ncv_iter : int, optional
            Maximum accepted steps of the smoothing search. Defaults to ``100``
            (must be a whole number of at least 1).
        ncv_tol : float, optional
            First-order stopping tolerance of the smoothing search, relative to
            the criterion (default ``1e-6``, must be finite and positive). The
            search converges when no free slope of the held-out deviance in a
            log smoothing parameter exceeds ``ncv_tol`` times the criterion — a
            first-order stop of a local search, not a proof of a global minimum.
            The chosen smoothing does not depend on the units of the response.
        pirls_tol : float, optional
            Coefficient-fit tolerance. Defaults to constructor ``tol``
            (``1e-6``). Inner and final coefficient fits aim for a convergence
            certificate at a thousandth of ``ncv_tol`` and are accepted at a
            hundredth of ``ncv_tol``; ``pirls_tol`` applies where that
            certificate is not used.
        max_pirls_iter : int, optional
            Maximum iterations per coefficient fit. Defaults to constructor
            ``max_iter`` (``100``).
        lambda2_init : mapping, optional
            Starting smoothing parameters (default ``None``), mapping penalty
            component names (the keys of ``ncv_diagnostics()["lambdas"]``) or
            term names to finite positive values. Unnamed estimated components
            use the default data-scaled start, or ``fit_reml()``'s smoothing
            when a categorical level, crossed cell, or numeric value beside the
            single value with off-boundary responses has only zero responses
            (with any such level's own interaction curve starting nearly
            straight), unless ``separation="ignore"`` is set. Fixed components
            keep their values, and unknown keys are ignored with a
            ``UserWarning``.

        Returns
        -------
        SuperGLM
            The fitted model (self).

        See Also
        --------
        fit_reml : Choose smoothing parameters by REML (for independent rows).
        ncv_diagnostics : Plain-Python record of the smoothing search and verdicts.
        ncv_heldout : Row-level held-out predictions and deviances.
        ncv_heldout_groups : Held-out actual-versus-expected summary by group.

        Examples
        --------
        >>> model = SuperGLM(family="poisson", features={"age": Spline(kind="cr", k=12)})
        >>> model.fit_ncv(X, claims, offset=np.log(exposure), groups=df["policy_id"])
        >>> model.ncv_diagnostics()["converged"]
        True
        """
        with fit_record(self, "fit_ncv", locals()):
            arguments = fit_method.changed_arguments(_FIT_NCV, locals())
            from superglm.diagnostics.separation import disclosure_scope
            from superglm.model import ncv_ops
            from superglm.solvers.centered_system import reuse_data_factors

            with (
                solver_blas_threads(),
                self._parallel_scope(),
                reuse_data_factors(),
                disclosure_scope(self),
            ):
                return ncv_ops.fit_ncv(
                    self,
                    X,
                    y,
                    sample_weight,
                    offset,
                    groups=groups,
                    cv=cv,
                    neighbours=neighbours,
                    max_ncv_iter=max_ncv_iter,
                    ncv_tol=ncv_tol,
                    pirls_tol=pirls_tol,
                    max_pirls_iter=max_pirls_iter,
                    lambda2_init=lambda2_init,
                    arguments=arguments,
                )

    def screen_interactions(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        *,
        offset: NDArray | None = None,
        candidates: list[tuple[str, str]] | None = None,
        edf0: float | tuple[float, ...] = (2.0, 4.0, 8.0, 16.0),
        max_cells: int = 5_000_000,
        screen_bins: int = 256,
        phi: float | None = None,
    ) -> pd.DataFrame:
        """Rank candidate pair interactions by PSST.

        PSST (Penalized Smooth Score Test) asks, for each candidate pair of
        fitted features, how much of the model's leftover working signal the
        interaction the pair would actually refit as could absorb at a
        fixed screening complexity, after profiling out what the pair's own
        main effects already explain.  The ``kind`` column names that refit
        target — ``ti`` for spline x spline, ``spline_cat`` for a spline
        crossed with a factor, ``cat_cat`` for two factors, ``numeric_cat``
        for a per-level numeric slope, ``numeric_numeric`` for a product
        of two numerics and ``spline_numeric`` for a numeric slope varying along
        a spline (refit with ``sg.interaction(value, year)``) — and ``z`` normalises each kind against its own
        noise floor, so the one sorted table ranks them together, though not
        on equal terms: the null maxima differ by kind, so compare like with
        like before spending a refit (see the floors in the screening
        guide).  A spline-mode ``OrderedCategorical`` margin screens as a
        spline on its mapped level scores, so its pairs carry the spline
        kinds.  A kind whose block carries no penalty (``cat_cat``,
        ``numeric_cat``, ``numeric_numeric``) has no bandwidth to scan and is
        evaluated at a single rung: ``edf0`` then reports the block's
        achieved rank with ``lambda0`` 0.  ``edf0`` is a probe bandwidth; the
        default ladder evaluates each pair at several budgets and ranks by
        the best noise-normalized score ``z`` (the statistic is scaled by
        the fit's Pearson dispersion estimate first, so the noise floor
        stays honest beyond unit-dispersion families), so smooth and
        high-frequency interactions are both visible.  One O(n) cell pass
        per pair; no refits.  ``offset`` and ``sample_weight`` both default
        to the values the model was fitted with (weights only when the
        fit's were non-unit); inheriting requires ``X``/``y`` to be the
        training data — pass both arrays explicitly to screen a holdout,
        subsample, or reordered frame.  The dispersion used is attached as
        ``table.attrs["phi"]`` and can be overridden via ``phi=``.
        Spline knot placement, centering and fallback bins follow the model's
        weight semantics. Frequency weights count as row mass. Prior weights
        count each positive-weight row once for geometry.

        Fitted mains with no screenable margin — ``Polynomial``,
        ``RandomEffect``, splines with ``polynomial_ranges`` or multiple
        penalty orders such as ``m=(1, 2)``, step-mode ``OrderedCategorical``,
        and ``OrderedCategorical`` terms carrying ``specials=`` or such an
        inner spline — are excluded from the sweep and reported in
        ``table.attrs["deferred_features"]``, a ``{feature: reason}`` mapping
        that is empty when everything fitted was screened. Naming one of them
        in ``candidates`` raises with the same reason.

        A ``spline_numeric`` row profiles out the numeric parent's squared term
        first on the fitted model's working scale. That absorbs a mild bend (such
        as a single unusual year) but not a strong curve, so check whether a
        curved numeric column belongs as a spline before trusting the score. The
        other numeric pair kinds do not profile out the square.

        The returned frame is sorted by ``z`` descending; rank by ``z`` —
        ``statistic``/``edf0``/``lambda0`` describe each pair's winning
        rung, so ``statistic`` is not comparable across rows.  Pairs whose
        unique-value grid exceeds ``max_cells`` are quantile-binned to
        ``screen_bins`` support points per margin and flagged
        ``approx=True``; pairs within budget are always computed exactly.
        ``max_cells`` bounds allocation AND time: the probe block's dimension
        ``k`` enters every rung as a ``(k, k)`` decomposition — a pivoted QR
        of the pair's design factor with one SVD beside it — so per-pair time
        grows as ``k^3`` where the allocations grow as ``k^2``.  A probe
        column collinear with the overlap span is routine rather than
        exceptional (one empty ``cat_cat`` cell or one singleton level does
        it) and is settled by a rank cut on that factor.  A cubic-work gate
        caps ``k`` at the FLOOR of ``(1000 * max_cells)^(1/3)`` for an
        unpenalized block and of ``(500 * max_cells)^(1/3)`` for a penalized
        one, whose ladder can bisect: 1709 and 1357 at the default.  Take the
        floor — at ``max_cells`` 1e4 the penalized root is 170.998 and the cap
        is 170, not 171.  That cap is NOT a constant — ``max_cells`` sets it
        and nothing else does.  Penalized ceilings: 1357 at 5e6, 793 at 1e6,
        368 at 1e5, 292 at 5e4, 170 at 1e4, with an allocation gate
        ``k <= 2 * sqrt(max_cells)`` binding instead below ``max_cells`` ~3906
        (the crossover is ~15625 for an unpenalized block, so a wide
        ``cat_cat`` reaches the allocation gate at a ``max_cells`` four times
        larger).  Family, link, ``phi``, penalty order, basis kind, prior
        weights and the ``edf0`` ladder move none of it; only the block's own
        width does, and for ``spline_cat`` that width is ``k_spline`` times
        the factor's CONTRAST count — the levels that carry a column, not the
        declared universe, since a level with no effective training rows is
        pinned to base and contributes none.

        Which kernel scores a pair follows from that.  The dense path gets
        first refusal and keeps every pair it can score exactly.  A
        ``spline_cat`` pair it cannot is RETRIED through the arrow kernel —
        linear in the level count, with no block-dimension ceiling — rather
        than refused, at any of three exits.  First, the block over the cap
        above: at the default a library-default ``Spline()`` margin (a ``cr``
        of 10 knots, 11 probe columns) crosses it at 124 contrasts, so from
        ``L = 125`` UNPINNED levels (``ps(10)`` from 106, ``ps(15)`` from 77,
        ``ps(20)`` from 61) — a declared ``levels=`` universe can be
        far larger and still route dense, since only the unpinned levels
        widen the block.  Second, the pair's dense support intermediate over
        budget where the arrow kernel's transposed one still fits, which
        fires with the dense block far BELOW the cap (measured at
        ``k = 231``: a 22-level factor against a ``ps(8)`` margin with 46,119
        distinct values).  Third, the exhaustion of the binning fallback.
        Only ``spline_cat`` has that retry: ``ti`` and ``cat_cat`` are
        gridded and dense-only, so for them the cap IS the refusal.  The three
        numeric kinds are neither — they enter through the z-moment kernels
        rather than the gridded one, and ``numeric_numeric`` contracts to a
        five-column design whatever the supports, so it never meets the cap at
        all.  Every kind is reduced to a triangular FACTOR of its own weighted
        design rather than to a curvature matrix.

        A NaN row is not by itself a routing signal.  A ``spline_cat`` pair
        reaches one either because the arrow gates or its ladder refused
        after a handoff, or because the ladder that ran — on EITHER path —
        resolved no direction at any rung, which is reported as no test
        rather than as an infinite ``z``.

        A categorical margin never bins — its support is the fitted level
        set — and a numeric margin never grids at all: it enters its probe
        linearly, so a ``numeric_cat``/``numeric_numeric`` row that carries a
        statistic is exact.  Those kinds have no binning fallback, so their
        only degradation is refusal: a ``numeric_cat`` pair whose factor is
        too wide for the pair's blocks to fit ``max_cells`` — or to be solved
        inside it, which binds first and admits 1710 UNPINNED levels (1709
        contrasts) at the default, counted the same way as the
        ``spline_cat`` threshold above — gets a NaN row, and raising
        ``max_cells`` computes it exactly.  Screening always probes exact
        bases, so a pair whose confirmatory refit would discretize LOSSILY is
        flagged ``approx=True`` to make that support-discretization gap, the
        same class as the quantile fallback, visible in the output.  The flag
        applies the refit's own gate, which differs by kind: a ``ti`` refit
        bins its marginals only when BOTH parents resolve to fit-time
        discretization, a ``spline_cat`` refit bins its spline margin whenever
        that ONE parent does, a ``spline_numeric`` refit bins both the spline
        column and the numeric column whenever its spline parent does, and the
        ``cat_cat``/``numeric_cat``/``numeric_numeric`` refits bin nothing.
        Lossless binning returns the exact support and stays ``approx=False``.
        Pairs already fitted as an interaction of any class are excluded from
        the sweep.  The statistic is a ranking device, not a calibrated
        p-value: confirm the top-ranked pairs by refitting them as the
        interaction their ``kind`` names.
        """
        with self._parallel_scope():
            from superglm.model.screening_ops import screen_interactions

            return screen_interactions(
                self,
                X,
                y,
                sample_weight,
                offset=offset,
                candidates=candidates,
                edf0=edf0,
                max_cells=max_cells,
                screen_bins=screen_bins,
                phi=phi,
            )

    # ── Properties ────────────────────────────────────────────────

    @property
    def result(self) -> PIRLSResult:
        """The fitted public PIRLS result (canonical coefficients and fit stats).

        ``converged`` reports whether the whole fit converged, matching
        ``summary()`` and ``diagnostics()``: it is ``False`` after a
        ``fit_reml()`` or ``fit_ncv()`` whose smoothing search stopped early
        (a model saved by an older version keeps the flag it was saved with
        until refitted). ``termination_reason`` and ``n_iter`` describe the
        final coefficient fit; the smoothing search's stop reason is in
        ``summary()`` and ``diagnostics()``.

        Raises ``RuntimeError`` if the model has not been fitted.
        """
        if self._result is None:
            raise RuntimeError("Not fitted")
        return self._result

    def _solver_pirls_result(self) -> PIRLSResult:
        """Return the private solver-space PIRLS result for internal helpers."""
        if self._solver_result is None:
            raise RuntimeError("Not fitted")
        return self._solver_result

    @cached_property
    def _coef_covariance(self):
        with self._parallel_scope():
            return state_ops.coef_covariance(self)

    @cached_property
    def _fit_active_info(self):
        with self._parallel_scope():
            return state_ops.fit_active_info(self)

    @cached_property
    def _fit_inference_info(self):
        with self._parallel_scope():
            return state_ops.fit_inference_info(self)

    @cached_property
    def _group_edf(self):
        with self._parallel_scope():
            return state_ops.group_edf(self)

    # ── Diagnostics & summary ─────────────────────────────────────

    def change_point(self, point: ChangePoint) -> FoundChangePoint:
        """Where the fit put a change point, and how the other positions compare.

        Parameters
        ----------
        point : ChangePoint
            The :func:`~superglm.change_point` a term was given.

        Returns
        -------
        FoundChangePoint
            The position, and one entry per position searched.

        Raises
        ------
        KeyError
            If no term of the model uses ``point``.
        RuntimeError
            If the model is not fitted, or was fitted by :meth:`fit_path`,
            which searches for no change point.
        """
        from superglm.model import change_point_ops

        return change_point_ops.find(self, point)

    @property
    def change_points(self) -> tuple[FoundChangePoint, ...]:
        """What the fit found for every change point, in order of declaration."""
        from superglm.model import change_point_ops

        return change_point_ops.reports(self)

    def random_effects(
        self,
        name: Hashable,
        *,
        exposure: NDArray | None = None,
        X: FrameLike | None = None,
        y: NDArray | None = None,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
    ) -> RandomEffectResult:
        """Return variance-component and per-level credibility diagnostics.

        ``posterior_se`` pairs row noise at ``result.phi`` with the pull towards
        the average at ``random_effects(name).phi`` (REML's dispersion when REML
        estimates ``lambda``, or ``result.phi`` when ``lambda`` is fixed); a
        level with no training rows has standard error ``sqrt(tau_squared)``.
        Warns when row noise and credibilities indicate that ``tau_squared`` and
        ``credibility`` are likely overstated so new rows are expected to show
        less than half of a fitted effect (verify on held-out data); silent when
        ``lambda`` is fixed.
        """
        with self._parallel_scope():
            from superglm.inference.random_effects import random_effect_result

            return random_effect_result(
                self,
                self._term_label(name),
                exposure=exposure,
                X=X,
                y=y,
                sample_weight=sample_weight,
                offset=offset,
            )

    def factor_smooth(
        self,
        name: str,
        *,
        grid: int | NDArray | None = 100,
        levels: list[object] | tuple[object, ...] | None = None,
        confidence_level: float = 0.95,
    ) -> FactorSmoothResult:
        """Return basis-aware penalties, level diagnostics, and smooth curves.

        Standard errors follow the same two-dispersion rule as
        :meth:`random_effects`. For ``basis="fs"``, checks only whether row
        noise exceeds twice the likelihood dispersion and warns that the spread
        and credibilities are overstated without estimating how much of a curve
        holds on new rows (verify on held-out data); silent for ``basis="sz"``
        and when smoothing parameters are fixed.

        Under ``basis="sz"`` without ``select=True``, ``curves["own_range"]`` marks
        grid points inside each level's positive-weight training range. For count,
        Tweedie (positive-response rows), and binary (1s) fits, ``table`` adds
        ``claims``, ``own_curve``, ``effect``, and ``posterior_se``; a level without
        its own curve records its log offset from the population curve in ``effect``
        and that level's standard error (excluding the population curve's) in
        ``posterior_se``. When several such terms share a group column, the last term
        holds the shared level offset (earlier terms leave ``effect`` and
        ``posterior_se`` blank, and none carries them if the last term fits a curve
        for that level).
        """
        with self._parallel_scope():
            from superglm.inference.factor_smooths import factor_smooth_result

            return factor_smooth_result(
                self,
                cast(str, self._term_label(name)),
                grid=grid,
                levels=levels,
                confidence_level=confidence_level,
            )

    def iteration_diagnostics(self):
        """Return per-iteration IRLS diagnostics as a DataFrame.

        Only available if ``fit(record_diagnostics=True)`` was used.
        Shows W range, mu/eta range, deviance, step halvings, and the
        observation indices with the largest/smallest working weights
        at each iteration.
        """
        import pandas as pd

        log = self.result.iteration_log
        if log is None:
            raise RuntimeError(
                "No iteration diagnostics recorded. Refit with fit(record_diagnostics=True)."
            )
        rows = []
        for d in log:
            rows.append(
                {
                    "iter": d.iteration,
                    "deviance": d.deviance,
                    "W_min": d.w_min,
                    "W_max": d.w_max,
                    "W_ratio": d.w_ratio,
                    "raw_W_min": d.raw_w_min,
                    "raw_W_max": d.raw_w_max,
                    "raw_W_ratio": d.raw_w_ratio,
                    "mu_min": d.mu_min,
                    "mu_max": d.mu_max,
                    "eta_min": d.eta_min,
                    "eta_max": d.eta_max,
                    "eta_min_unclipped": d.eta_min_unclipped,
                    "eta_max_unclipped": d.eta_max_unclipped,
                    "eta_clipped": d.eta_clipped,
                    "working_mu_min": d.working_mu_min,
                    "working_mu_max": d.working_mu_max,
                    "working_eta_min": d.working_eta_min,
                    "working_eta_max": d.working_eta_max,
                    "working_eta_min_unclipped": d.working_eta_min_unclipped,
                    "working_eta_max_unclipped": d.working_eta_max_unclipped,
                    "working_eta_clipped": d.working_eta_clipped,
                    "intercept": d.intercept,
                    "step_halvings": d.step_halvings,
                    "step_rejected": d.step_rejected,
                    "rank_truncated": d.rank_truncated,
                    "top_W_obs": list(d.top_w_indices),
                    "bottom_W_obs": list(d.bottom_w_indices),
                    "cond_estimate": d.cond_estimate,
                    "used_svd_fallback": d.used_svd_fallback,
                }
            )
        return pd.DataFrame(rows)

    def training_telemetry(self) -> dict[str, Any]:
        """Return dependency-free training telemetry for external tracking.

        The payload contains plain JSON-serializable Python objects. SuperGLM
        does not import or own any experiment-tracking backend; callers can send
        this payload to MLflow, files, logs, or governance systems.
        """
        from superglm.model import telemetry_ops

        return telemetry_ops.training_telemetry(self)

    def reml_diagnostics(self) -> dict[str, Any]:
        """Return dependency-free REML telemetry for external tracking."""
        from superglm.model import telemetry_ops

        return telemetry_ops.reml_diagnostics(self)

    def ncv_diagnostics(self) -> dict[str, Any]:
        """Return plain-Python diagnostics for a ``fit_ncv`` fit.

        The returned dictionary and all nested containers are copies, suitable
        for logging or JSON serialisation. See
        :doc:`Choose smoothing by held-out prediction </how-to/choose-smoothing-by-holdout>`.

        Returns
        -------
        dict[str, Any]
            Diagnostic payload with the following keys:

            - ``"method"`` : ``"fit_ncv"``.
            - ``"criterion"`` : float or None. Summed weighted held-out
              deviance at the chosen smoothing; ``None`` if no finite criterion
              was found or after a curve was changed post-fit.
            - ``"criterion_mean"`` : float or None. ``criterion`` divided by
              the likelihood size of the scored pairs (sum of weights under
              ``weight_semantics="frequency"``, count of positive-weight scored
              pairs under ``"prior"``), counting a row scored in several
              neighbourhoods once per neighbourhood; ``None`` when
              ``criterion`` is ``None``.
            - ``"left_out_rows"`` : list[int]. 0-based row positions left out of
              the held-out criterion after landing outside the link's range at a
              candidate start when no start yielded a finite criterion. Every fit
              still includes them; ``criterion`` and the held-out tables exclude
              them (their weight there is ``0.0``). Empty for ordinary fits.
            - ``"largest_row"`` : dict or None. Dict with keys ``"row"`` (0-based
              int) and ``"share"`` (float) for the row with the largest share of
              the held-out loss at any feasible trial. When ``"share"`` exceeds
              ``0.5`` and a smoothing was chosen, ``fit_ncv`` warns and
              :meth:`summary` notes it. ``None`` when no positive loss was scored
              or any neighbourhood used cached Gaussian cross-products without
              per-row losses.
            - ``"neighbourhoods"`` : dict with keys ``"form"`` (``"rows"``,
              ``"groups"``, ``"cv"`` or ``"neighbours"``), ``"splitter"``
              (splitter class name for ``"cv"``, else ``None``), ``"count"``,
              ``"size_min"``, ``"size_median"``, ``"size_max"`` (removed rows
              per neighbourhood), ``"pairs_scored"``, ``"rows_scored"`` and
              ``"rows_scored_more_than_once"``.
            - ``"n_iter"`` : int. Accepted outer steps of the smoothing search.
            - ``"n_evaluations"`` : int. Total criterion evaluations, including
              infeasible trials.
            - ``"infeasible_trials"`` : int. Evaluations that yielded no finite
              criterion.
            - ``"infeasible_reasons"`` : dict[str, int]. Counts of infeasible
              trials by reason.
            - ``"termination_reason"`` : str. Why the search ended:
              ``"gradient"`` or ``"no_smoothing_parameters"`` (converged);
              ``"max_iter"``, ``"line_search"``, ``"criterion_settled"`` or
              ``"no_finite_criterion"`` (unconverged); or
              ``"coefficients_revised"`` after a curve was changed post-fit.
            - ``"converged"`` : bool. ``True`` only when both
              ``search_converged`` and ``coefficients_converged`` are ``True``.
            - ``"search_converged"`` : bool. Whether the smoothing search met
              its first-order test.
            - ``"coefficients_converged"`` : bool. Whether every coefficient
              fit the result rests on met its convergence test: the final fit
              at the chosen smoothing and each fit the search took a criterion
              from (also ``False`` after a curve was changed post-fit).
            - ``"coefficient_termination"`` : str or None. Why a coefficient
              fit fell short, else ``None``: the final fit's termination
              reason, or ``"score_stagnated"`` when fits of the search or the
              final fit stopped at the limit of floating-point accuracy for
              the data.
            - ``"theta_converged"`` : bool or None. Whether the negative binomial
              size estimated before the search settled inside its search range
              (``None`` when no size was estimated). Reported separately from
              ``"converged"``.
            - ``"heldout_available"`` : bool. Whether :meth:`ncv_heldout` and
              :meth:`ncv_heldout_groups` have results to read.
            - ``"heldout_failure"`` : str or None. Reason held-out results
              could not be computed at the published fit, else ``None``.
            - ``"lambdas"`` : dict[str, float]. Chosen smoothing parameter per
              penalty component (fixed components included).
            - ``"start_lambdas"`` : dict[str, float]. Starting smoothing
              parameter for each estimated component.
            - ``"gradient"`` : list[float] or None. Slope of the criterion in
              each estimated log smoothing parameter at ``lambdas``; ``None``
              if no finite criterion was found or after a curve was changed post-fit.
            - ``"at_bound"`` : list[tuple[str, str]]. ``(component, side)``
              pairs (``"floor"`` or ``"ceiling"``) for estimated components
              sitting on a search-range limit.
            - ``"bound_pressure"`` : list[tuple[str, str]]. Subset of
              ``at_bound`` where the criterion was still falling outward at the
              limit by at least the stopping tolerance.
            - ``"lambda_floor"`` : float or None. Lower limit of the search
              range.
            - ``"lambda_ceiling"`` : float or None. Upper limit of the search
              range.
            - ``"lambda_history"`` : list[dict[str, float]]. Smoothing
              parameters at each start and accepted step.
            - ``"criterion_history"`` : list[float]. Criterion value at each
              start and accepted step.
            - ``"work"`` : dict[str, int or float]. Cumulative work counts of
              the search (``inner_solves``, ``fallback_solves``,
              ``stagnated_fits``, ``pirls_iterations``, ``factorisations``,
              ``small_factorisations``, ``stacks``, ``stacked``, ``solves``,
              ``rows_read``, ``rows_multiplied``, ``rows_streamed``,
              ``resolved_by_factor``, ``kept_fits``).

        Raises
        ------
        RuntimeError
            If the model has not been fitted with :meth:`fit_ncv`.

        Notes
        -----
        After a curve is changed post-fit (by hand in the browser editor or by a
        post-fit shape repair), ``"termination_reason"`` becomes
        ``"coefficients_revised"``, all convergence flags read ``False``, and
        ``"criterion"``, ``"criterion_mean"``, ``"gradient"``,
        ``"bound_pressure"`` and the held-out tables are withdrawn because they
        described the fitted coefficients; ``"lambdas"`` and ``"at_bound"`` are
        retained.

        See Also
        --------
        fit_ncv, ncv_heldout, ncv_heldout_groups
        """
        from superglm.model import ncv_ops

        return ncv_ops.ncv_diagnostics(self)

    def ncv_heldout(self) -> pd.DataFrame:
        """Return per-row held-out predictions from a ``fit_ncv`` fit.

        Contains one row per scored ``(neighbourhood, row)`` pair in
        neighbourhood order; a row scored by several neighbourhoods (for
        example under repeated K-fold) appears once per neighbourhood. A
        zero-weight row is still predicted when scored and carries zero
        ``heldout_deviance``. The returned DataFrame is a copy. See
        :doc:`Choose smoothing by held-out prediction </how-to/choose-smoothing-by-holdout>`.

        Returns
        -------
        pandas.DataFrame
            Table with columns:

            - ``"neighbourhood"`` : integer neighbourhood index.
            - ``"label"`` : group label for a ``groups`` fit, otherwise the
              neighbourhood index.
            - ``"row"`` : zero-based row position in ``X``.
            - ``"weight"`` : observation weight.
            - ``"actual"`` : observed response ``y``.
            - ``"heldout"`` : mean predicted for the row with its neighbourhood
              removed (offset included), evaluated at the unclipped inverse link
              at which the row was scored rather than the solver's ``1e-7``
              working clip.
            - ``"fitted"`` : mean predicted by the full published fit (offset
              included).
            - ``"heldout_deviance"`` : weighted unit deviance evaluated at
              ``heldout`` (``0.0`` when ``weight == 0``).

        Raises
        ------
        RuntimeError
            If the model was not fitted with :meth:`fit_ncv`, if coefficients
            were revised after fitting, if held-out results could not be
            computed at the published coefficients, or if the model was
            constructed with ``retain_fit_state=False`` (which releases
            row-level arrays; use :meth:`ncv_heldout_groups` instead).

        See Also
        --------
        fit_ncv, ncv_heldout_groups, ncv_diagnostics
        """
        from superglm.model import ncv_ops

        return ncv_ops.ncv_heldout(self)

    def ncv_heldout_groups(self, by: Any = None) -> pd.DataFrame:
        """Return held-out actual-versus-expected totals summed by group.

        Aggregates the scored ``(neighbourhood, row)`` pairs of a
        :meth:`fit_ncv` fit by group or split without refitting. A row scored
        by several neighbourhoods counts once per neighbourhood, and a
        zero-weight row counts in ``rows`` while adding nothing to weighted
        totals. The returned DataFrame is a copy. See
        :doc:`Choose smoothing by held-out prediction </how-to/choose-smoothing-by-holdout>`.

        Parameters
        ----------
        by : array-like, optional
            One non-missing label per row of ``X`` (default ``None``). When
            ``None``, aggregates over the fit's own groups (for a ``groups``
            fit) or splits (for a ``cv`` fit); that table is kept even when
            ``retain_fit_state=False``. Required after a single-row or
            ``neighbours`` fit, and passing ``by`` requires
            ``retain_fit_state=True``.

        Returns
        -------
        pandas.DataFrame
            Table indexed by ``"group"`` (for a ``groups`` fit or an unnamed
            ``by``), ``"split"`` (for a ``cv`` fit with ``by=None``), or
            ``by.name`` (when ``by`` is a named Series or Index), with columns:

            - ``"rows"`` : count of scored ``(neighbourhood, row)`` pairs.
            - ``"weight"`` : sum of positive observation weights.
            - ``"actual"`` : weighted sum of observed responses.
            - ``"heldout_expected"`` : weighted sum of held-out predicted means.
            - ``"actual_over_expected"`` : ``actual / heldout_expected``, or
              ``NaN`` where ``heldout_expected <= 0``.
            - ``"heldout_deviance"`` : sum of ``heldout_deviance`` over
              positive-weight scored pairs.

        Raises
        ------
        RuntimeError
            If the model was not fitted with :meth:`fit_ncv`, if coefficients
            were revised after fitting, if held-out results are unavailable at
            the published fit, or if ``by`` is passed with
            ``retain_fit_state=False``.
        ValueError
            If ``by=None`` on a single-row or ``neighbours`` fit, if ``by``
            does not have length ``len(X)``, or if ``by`` contains missing
            labels on scored rows.

        See Also
        --------
        fit_ncv, ncv_heldout, ncv_diagnostics

        Examples
        --------
        >>> model = SuperGLM(family="poisson", features={"veh_age": Spline(kind="cr", k=14)})
        >>> model.fit_ncv(X, claims, offset=np.log(exposure), groups=fleets)
        >>> by_fleet = model.ncv_heldout_groups().sort_values(
        ...     "actual_over_expected", ascending=False
        ... )
        """
        from superglm.model import ncv_ops

        return ncv_ops.ncv_heldout_groups(self, by)

    def diagnostics(self) -> dict[str, Any]:
        """Per-group diagnostic dict for programmatic / audit access."""
        with self._parallel_scope():
            return report_ops.diagnostics(self)

    def design_summary(self) -> pd.DataFrame:
        """Describe fitted design storage and static route eligibility.

        The summary does not build an accelerated matrix or prove that an
        eligible kernel executed. Fit and REML traces remain authoritative for
        actual dispatch.
        """
        if self._result is None:
            raise RuntimeError("Model must be fitted before calling design_summary().")
        from superglm.model.design_summary import build_design_summary

        return build_design_summary(self)

    def summary(
        self,
        alpha: float = 0.05,
        detail: str = "compact",
        level_display: str = "expanded",
        *,
        covariance: SandwichCovariance | None = None,
    ):
        """Rich model summary with coefficient table (statsmodels-style).

        ``level_display="expanded"`` shows exact original categorical levels.
        Use ``"grouped"`` for one row per fitted group plus a membership legend.

        By default, coefficient rows use fitted-family covariance: known-scale
        families retain ``phi=1`` and estimated-scale families use fitted ``phi``.
        Pass ``covariance=model.sandwich_covariance(...)`` to substitute a
        fit-bound robust sandwich covariance (showing the covariance method and
        sample or cluster count, and omitting Bayesian Wood smooth p-values).
        Pearson quasi-likelihood diagnostics are available separately from
        :meth:`metrics` through ``coefficient_se``, ``intercept_se``, and
        ``feature_se``. The dict-like ``standard_errors`` payload labels its
        coefficient-SE scale explicitly as ``"fitted-family"`` or ``"sandwich"``.

        The deviance, log-likelihood, information criteria and Pearson
        statistic reported here are the fit's own, computed when it was
        fitted on its fitting design.  On a ``discrete=True`` fit that design
        is the binned one, so these differ slightly from
        :meth:`metrics` on the same data, which evaluates the model's
        predictions on the rows passed.

        An editor revision reports the statistics of its scoring rows. When
        those statistics are unavailable, this method raises with the reason.

        See Also
        --------
        curve_check : Check whether each curve needs more functions; not run by ``summary()``.
        """
        with self._parallel_scope():
            return report_ops.summary(
                self,
                alpha,
                detail=detail,
                level_display=level_display,
                covariance=covariance,
            )

    def sandwich_covariance(
        self,
        cluster: Any = None,
        *,
        correction: bool = False,
        center: Literal["auto", "mean", "none"] | bool = "auto",
        max_memory: int | str | None = None,
    ) -> SandwichCovariance:
        """Compute an opt-in, fit-bound robust (sandwich) covariance estimate.

        Holds the fitted basis, quadratic penalty, and smoothing parameters
        fixed (including after :meth:`fit_reml`), with observation or one-way
        cluster scores as the meat. The bread is the negative observed Hessian,
        except when ``cluster`` is supplied beside a ``RandomEffect`` or
        ``FactorSmooth``, where both the bread and the cluster shares use
        expected Fisher information (with uncentred scores).

        On a penalised fit, scores capture row noise while the penalties' prior
        contribution (``phi * S``, using each spread's own dispersion for random
        effects and factor smooths) is added as in the model covariance.

        Beside a ``RandomEffect`` or ``FactorSmooth``, each cluster carries its
        share of every level's pull by that level's Fisher working information.
        A level inside one cluster reads the model's own standard error given
        what the clusters show of the rest; in a correctly specified linear
        model the squared errors are right on average. An unmodelled cluster
        effect cannot be detected for a level inside one cluster and must enter
        the model. Clusters should hold whole levels or split each into many; in
        count or binary fits, read the model's own standard error for levels
        with few or no events, however many rows.

        A level counts as lying in one or two clusters when most of its
        information comes from one cluster or two uneven ones; two equal halves
        are not counted, so silence does not mean no level is cut in two.
        Without a ``RandomEffect`` or ``FactorSmooth``, such levels of a
        categorical term, factor pair or factor-by-spline interaction (and the
        intercept when the base level is affected) read understated standard
        errors, with one warning giving the count per term (not which levels);
        factor-by-numeric slopes behave similarly without a warning.

        Parameters
        ----------
        cluster : array-like, optional
            One-way cluster labels aligned by original input row position
            (length equal to the fitted row count). Zero-weight rows are
            ignored; positive-weight rows must have non-missing hashable labels
            forming at least two clusters. When ``None``, computes row-level
            HC0/HC1 covariance.
        correction : bool, default False
            Apply a finite-sample multiplier on unpenalised full-rank fits:
            ``n / (n - k)`` (HC1) when unclustered, or
            ``[G / (G - 1)] * [(n - 1) / (n - k)]`` (statsmodels-style CR1)
            when clustered, where ``k`` includes the intercept. Raises
            ``ValueError`` on penalised or rank-deficient fits, or when
            ``n <= k``.
        center : {"auto", "mean", "none"} or bool, default "auto"
            Whether to centre independent-unit scores at their empirical mean
            before forming the meat (Commenges et al. penalized M-estimation).
            ``"auto"`` centres penalised fits and leaves unpenalised fits
            uncentred.
        max_memory : int or str, optional
            Cap, in bytes or as ``"128M"``, on the dense workspace the request
            holds at once: the covariance, a bread it has to form, the cluster
            score sums and the replay chunk, whose rows shrink to fit. A
            request that cannot fit returns ``workspace_budget_exceeded``. The
            fit's own per-row vectors are outside the cap.

        Returns
        -------
        SandwichCovariance
            A fit-bound result with ``status="available"`` or
            ``status="unavailable"`` (with ``unavailable_reason`` and
            ``message``). On an available result, ``message`` gives the count of
            levels concentrated in one or two clusters for each affected term
            and how that affects their standard errors; :meth:`summary` repeats
            it. Pass available results as ``covariance=`` to :meth:`summary`, :meth:`relativities`,
            :meth:`term_inference`, :meth:`predict_link`, :meth:`mean_interval`,
            :meth:`term_contributions` or :meth:`simultaneous_bands`.
        """
        with self._parallel_scope():
            from superglm.inference.sandwich import compute_superglm_sandwich_covariance

            return compute_superglm_sandwich_covariance(
                self,
                cluster=cluster,
                correction=correction,
                center=center,
                max_memory=max_memory,
            )

    def _term_label(self, name: Hashable) -> Any:
        """The term ``name`` names, by its label or by its label's text."""
        model = cast(Any, self)
        return resolve_label(name, [*model._specs, *model._interaction_specs])

    def _feature_groups(self, name: Hashable) -> list[GroupSlice]:
        """Get all groups belonging to a feature."""
        return report_ops.feature_groups(self, cast(Any, name))

    def reconstruct_feature(self, name: Hashable) -> dict[str, Any]:
        """Reconstruct a fitted feature's curve or effect on its original scale."""
        with self._parallel_scope():
            return report_ops.reconstruct_feature(self, self._term_label(name))

    def knot_summary(self) -> dict[str, dict[str, Any]]:
        """Return fitted knot metadata for all spline features."""
        return TermResults(report_ops.knot_summary(self))

    # ── Inference ─────────────────────────────────────────────────

    def metrics(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: ArrayLike | None = None,
    ) -> ModelMetrics:
        """Compute comprehensive diagnostics for the fitted model.

        The deviance, likelihoods, Pearson statistic and ``residuals()`` are
        computed from the model's predictions on ``X``, the values ``predict``
        returns, except on a binomial row predicted outside the range the solver
        works in (the :class:`ModelMetrics` notes say how it is read).
        They do not depend on object identity: equal copies of the
        training data and a saved and reloaded model give the same values as
        the objects the model was fitted on.  Leverage-based diagnostics do
        depend on it.  On the fit's own objects, ``leverage``, the standardized
        residuals and Cook's distance read the fit's own geometry; see the
        :class:`ModelMetrics` notes.

        :meth:`summary` instead reports the fit's own statistics from its
        fitting design.  On a ``discrete=True`` fit that design is the binned
        one, so the two differ slightly on the training data.

        Raises
        ------
        NoPredictedMeanError
            A ``ValueError`` naming the rows of positive weight that
            :meth:`predict` gives no mean (NaN), such as rows past an inverse
            link's ``eta = 0``: no deviance or likelihood exists for them. Give
            those rows weight zero or leave them out; zero-weight rows are
            excluded from loss metrics, their residuals and Cook's distance read
            NaN, and ``eta`` reports their raw linear predictor.

        Warns
        -----
        CappedPredictionWarning
            Once, naming the rows of positive weight whose model mean lies
            outside the family's range (see :meth:`predict`): their deviance
            and likelihood are computed at the capped mean.
        """
        with self._parallel_scope():
            return explain_ops.metrics(self, X, y, sample_weight, offset)

    def drop1(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        test: str = "Chisq",
    ) -> pd.DataFrame:
        """Drop-one deviance analysis for each feature.

        When ``sample_weight`` or ``offset`` is omitted, the fitted values are
        reused if ``X`` and ``y`` match the training rows in order (regardless
        of index) and the fit retained them. Otherwise, or whenever ``X``,
        ``y``, ``sample_weight`` or ``offset`` differs from the fit, the full
        model is refitted on the supplied data at the fit's smoothing so every
        test compares two fits on the same data, with a warning if a fitted
        ``sample_weight`` or ``offset`` could not be reused.

        At zero fitted dispersion, a zero deviance change has statistic zero
        and p-value one; a non-zero deviance change is undefined and raises.
        Comparison fits report each separation notice once per call.

        Whenever a drop removes any smooth curve (open, closed or
        ``select=True``) and ``phi > 0``, ``statistic`` and ``p_value`` come
        from ``summary()`` tests of the active removed parts (each curve,
        per-level curve, factor block, blank level or special level) because a
        fixed-smoothing deviance drop ignores smoothing selection: ``p_value``
        is the smallest part p-value multiplied by the number of parts, capped
        at 1 (Bonferroni; Dunn 1961), and ``statistic`` is that part's
        statistic. With one active part this equals the ``summary()`` p-value
        (Wood 2013). If any removed part lacks a test in ``summary()``, a drop
        containing a ``Spline(select=True)`` curve returns ``NaN`` for both
        with a warning naming the part; otherwise it falls back to the
        deviance-drop test.

        In Gamma and Tweedie fits (not Gaussian, where both dispersions agree),
        any non-curve term with more than one coefficient (such as a factor
        with three or more levels, a polynomial or a numeric slope paired with
        a factor) divides its deviance drop by the larger of the fitted
        dispersion and the dispersion implied by the reduced fit without that
        term, guarding against deflated dispersion on sparse levels. A warning
        names any such term with ``p_value < 0.05`` and fewer than 10 non-zero
        responses per tested coefficient.

        A term whose effective d.f. drops by at most ``1e-4`` receives ``NaN``
        unless ``summary()`` tests it as a curve; a positive drop below 1
        degree of freedom is referred to 1 degree of freedom (including the
        denominator of an F statistic). For estimated-scale families, a
        warning also names any term with ``p_value < 0.05`` where a single row
        accounts for over a quarter of the reduced model's Pearson chi-square.
        """
        from superglm.diagnostics.separation import disclosure_scope

        with self._parallel_scope(), disclosure_scope(self):
            return explain_ops.drop1(self, X, y, sample_weight, offset, test=test)

    def refit_unpenalised(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        keep_smoothing: bool = True,
    ) -> SuperGLM:
        """Refit with only active features and no selection penalty.

        The refit keeps the model's declared ``separation`` mode. A level whose
        separation the selection penalty exempted is not exempt without it, so
        under ``separation="error"`` the refit raises :class:`SeparationError`
        for that level, and under ``"warn"`` it fits with a
        :class:`SeparationWarning`.

        ``sample_weight`` and ``offset`` are not reused from the original fit:
        omitting either refits without it and emits a warning if ``X`` and ``y``
        match the training rows.
        """
        with self._parallel_scope():
            return explain_ops.refit_unpenalised(
                self,
                X,
                y,
                sample_weight,
                offset,
                keep_smoothing=keep_smoothing,
            )

    def relativities(
        self,
        with_se: bool = False,
        centering: str = "native",
        *,
        covariance: SandwichCovariance | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Extract plot-ready relativity DataFrames for all features.

        With default ``centering="native"`` on a log link, the base that goes
        with :meth:`relativities` is ``exp(model.summary()["intercept"])``.
        Multiplied by the reported relativities, it gives the prediction of a
        model made of curves, lines, factors and numbers; it leaves out a known
        level's own ``sz`` or ``fs`` curve (``factor_smooth(name).curves``,
        column ``effect``, on the log scale), a surface, and an offset.
        ``result.intercept`` differs beside an ``OrderedCategorical`` with a
        spline or polynomial basis, and beside a ``FactorSmooth(basis="sz")`` of
        an unbounded continuous response (normal, gamma) when a level has too few
        distinct covariate values or no weight (not for count, Tweedie, or binary
        responses).

        On additive links (any link other than log, floored log or logit), read
        the ``log_`` column for the amount added to the linear predictor:
        ``log_relativity`` for most terms, ``log_relativity_per_unit`` for a
        numeric-by-factor slope, and ``log_total_relativity`` (or
        ``log_extra_relativity``) for a varying slope along a curve. The
        paired non-``log_`` column is ``exp`` of that effect on every link and
        is only a multiplier on the response when the response itself is
        logged.

        Parameters
        ----------
        with_se : bool, default False
            If True, include link-scale standard errors (``se_log_relativity``)
            where available. Withheld with a ``UserWarning`` for post-fit
            shape-repaired terms or after curves were changed by hand.
        centering : {"native", "mean"}, default "native"
            ``"native"`` returns the canonical fitted term contribution under
            the model's identifiability constraint. ``"mean"`` shifts each term
            so the geometric mean of its relativities is 1 — a reporting
            convenience, not the fitted term decomposition. Because this changes
            the identifiability contrast, ``se_log_relativity`` changes with it.
        covariance : SandwichCovariance, optional
            Fit-bound robust covariance returned by
            :meth:`sandwich_covariance`. When supplied with ``with_se=True``,
            replaces the default model-based covariance for standard errors.

        Returns
        -------
        dict[str, pd.DataFrame]
            Mapping from term name to its relativity table. For a varying slope
            along a spline or ordered term (``interaction(value, year)``), the
            frame has columns ``x`` (curve value or level), ``per`` (display step
            of the number, such as 1 for years or 100,000 for sum insured),
            ``total_relativity`` and ``log_total_relativity`` (effect of one step
            of the number at ``x``, averaged over other columns on the training
            rows using the fitting weights), ``extra_relativity`` and
            ``log_extra_relativity`` (the pair's own contribution on top of the
            number's main effect), and with ``with_se=True`` the matching
            ``se_log_total_relativity`` and ``se_log_extra_relativity`` columns.
            When another term absorbs the number's overall trend (such as a
            factor of the same year), ``se_log_total_relativity`` is ``NaN``
            while ``se_log_extra_relativity`` remains finite. ``centering`` does
            not alter these tables.
        """
        with self._parallel_scope():
            return TermResults(
                explain_ops.relativities(self, with_se, centering=centering, covariance=covariance)
            )

    def simultaneous_bands(
        self,
        feature: Hashable,
        *,
        alpha: float = 0.05,
        n_sim: int = 10_000,
        n_points: int = 200,
        seed: int = 42,
        covariance: SandwichCovariance | None = None,
    ) -> pd.DataFrame:
        """Simultaneous confidence bands for a spline feature."""
        with self._parallel_scope():
            return explain_ops.simultaneous_bands(
                self,
                self._term_label(feature),
                alpha=alpha,
                n_sim=n_sim,
                n_points=n_points,
                seed=seed,
                covariance=covariance,
            )

    def term_inference(
        self,
        name: Hashable,
        *,
        with_se: bool = True,
        simultaneous: bool = False,
        n_points: int = 200,
        alpha: float = 0.05,
        n_sim: int = 10_000,
        seed: int = 42,
        centering: str = "native",
        covariance: SandwichCovariance | None = None,
    ) -> TermInference | InteractionInference:
        """Per-term inference: curve, uncertainty, and metadata in one object.

        When combining reported curves or relativities with an intercept to
        reconstruct predictions, use ``summary()["intercept"]`` rather than
        ``result.intercept`` (see :meth:`relativities`).

        On additive links (any link other than log, floored log or logit), read
        ``log_relativity`` and ``se_log_relativity`` for the amount added to
        the linear predictor; ``relativity``, ``ci_lower`` and ``ci_upper``
        are exponentiated on every link. For interactions, the added amount is
        ``log_relativities_per_unit`` (numeric by factor), ``coef`` (numeric
        by numeric), ``pair_log_relativity`` (factor by factor), or
        ``log_total_relativity`` and ``log_extra_relativity`` (varying slope
        along a curve).

        Parameters
        ----------
        name : hashable
            Registered feature or interaction label (or its string text).
        with_se : bool, default True
            If True, compute pointwise standard errors and confidence intervals.
        simultaneous : bool, default False
            If True, also compute simultaneous confidence bands by posterior
            simulation for smooth terms.
        n_points : int, default 200
            Evaluation grid size for continuous curves.
        alpha : float, default 0.05
            Significance level for ``1 - alpha`` confidence intervals and bands.
        n_sim : int, default 10_000
            Number of posterior draws for simultaneous confidence bands.
        seed : int, default 42
            Random seed for simultaneous confidence bands.
        centering : {"native", "mean"}, default "native"
            ``"native"`` returns the canonical fitted term contribution under
            the model's identifiability constraint. ``"mean"`` shifts so the
            geometric mean of relativities is 1; standard errors and intervals
            then describe the centred contrast and the reference level no longer
            has zero width.
        covariance : SandwichCovariance, optional
            Fit-bound robust covariance returned by
            :meth:`sandwich_covariance`. When supplied, replaces the default
            model-based covariance for pointwise SEs, intervals, and
            simultaneous bands.

        Returns
        -------
        TermInference or InteractionInference
            Fitted effect values, optional standard errors and intervals, and
            term metadata. A varying slope along a curve has
            ``kind="spline_numeric"`` and exposes the columns of its
            ``relativities()`` table as attributes.
        """
        with self._parallel_scope():
            return explain_ops.term_inference(
                self,
                self._term_label(name),
                with_se=with_se,
                simultaneous=simultaneous,
                n_points=n_points,
                alpha=alpha,
                n_sim=n_sim,
                seed=seed,
                centering=centering,
                covariance=covariance,
            )

    # ── Profile estimation ────────────────────────────────────────

    def estimate_p(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        fit_mode: str | None = None,
        search_fit_mode: str | None = None,
        p_bounds: tuple[float, float] = (1.05, 1.95),
        xatol: float = 1e-3,
        ci_alpha: float | None = None,
        max_reml_iter: int | None = None,
        progress_callback: Callable[..., None] | None = None,
    ):
        """Estimate Tweedie ``p``, refit at the selected power, and return the profile result.

        At each candidate ``p`` the mean is refitted. Under an ordinary search,
        ``phi`` is its maximum-likelihood value at that mean and ``p`` minimises
        the profile negative log-likelihood (Dunn & Smyth 2005). Under a REML
        search, ``p`` minimises the REML criterion that also chooses the
        smoothing parameters, with ``phi`` profiled inside it (Wood, Pya &
        Säfken 2016, section 3.3), accounting for the degrees of freedom used by
        curves, random effects and unpenalised terms. The published model is
        then refitted at the selected ``p``. The search is local: if the profile
        has more than one interior minimum in ``p_bounds``, it can return one
        that is not the global minimum without warning. An estimate on a bound
        or next to an infeasible power is flagged.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Feature matrix. Lazy frames must be collected before fitting.
        y : array-like
            Response variable.
        sample_weight : array-like, optional
            Finite, strictly positive EDM prior weights, not replication or frequency weights.
            The Tweedie variance convention is
            ``Var(Y_i | x_i) = phi * mu_i**p / w_i``.
            Remove zero-weight rows consistently from ``X``, ``y``, ``sample_weight``,
            and ``offset`` before calling this method.
        offset : array-like, optional
            Offset added to the linear predictor.
        fit_mode : {"fit", "reml", "inherit"}, optional
            Fitting regime for the published fit and, by default, for each
            candidate ``p`` evaluation. ``None`` (default) means ``"inherit"``,
            which uses REML if this model was last fitted with :meth:`fit_reml`
            and ordinary :meth:`fit` otherwise.
        search_fit_mode : {"fit", "reml", "inherit"}, optional
            Fitting regime for the candidate ``p`` evaluations alone, when it
            should differ from ``fit_mode``. ``None`` (default) matches ``fit_mode``.

            Setting ``fit_mode="reml", search_fit_mode="fit"`` selects ``p`` by
            profile likelihood at the configured smoothing and then publishes one
            REML fit at the selected ``p``. That is a different estimator, biased
            downward when the model uses many degrees of freedom relative to its
            rows, and it cannot fit a :class:`~superglm.RandomEffect`. Either way the published
            refit runs at the publication tolerance and re-profiles dispersion
            against its own mean. A coupled REML search warns if its optimum
            sits against a boundary beyond which REML cannot verify a converged
            penalised optimum; a decoupled REML refit raises
            :class:`~superglm.PublicationModeError` if that happens at the
            selected ``p``, and its likelihood-ratio intervals describe the
            ``search_fit_mode`` profile.
        p_bounds : tuple of float, default (1.05, 1.95)
            Search interval for ``p``, strictly inside ``(1, 2)``. An estimate
            on a bound is warned about and recorded in ``result.warnings``: a
            maximum as ``p -> 1`` can be an artefact of rounded responses. Near
            ``p = 1`` the dispersion profile is multimodal and its global search
            grows like ``1 / (p - 1)``; a power whose search would exceed its
            bound (``superglm.NearPoissonDispersionError``) is skipped as
            infeasible and recorded.
        xatol : float, default 1e-3
            Absolute resolution of the search in ``p``.
        ci_alpha : float, optional
            Significance level for an explicitly requested likelihood-ratio
            profile confidence interval. For example, ``0.05`` computes a 95%
            interval and caches it for ``model.summary(alpha=0.05)``. The
            default ``None`` performs no confidence-interval evaluations. If
            the searched winner's fit, or a fit the interval evaluates, did not
            converge, the interval is still computed, and the cause is warned
            and recorded in ``result.warnings``.
        max_reml_iter : int, optional
            Outer-iteration budget (integer ``>= 1``) for the REML publication
            refit alone; candidate search fits keep their own budget of 20.
            Requires a REML publication (``fit_mode="reml"``, or ``None`` or
            ``"inherit"`` after :meth:`fit_reml`); raises ``ValueError`` under
            an ordinary ML publication. Defaults to the same budget as
            :meth:`fit_reml` (50), which only stops the refit's search and
            never changes a step before it.
        progress_callback : callable, optional
            Called as ``progress_callback(phase, payload)``: ``"profiling"``
            with ``{"profile_trace": [row]}`` for each feasible search
            candidate, then ``"best_found"`` and ``"final_refit"`` with
            ``{"profile_estimate": ...}``.

        Returns
        -------
        TweedieProfileResult
            Profiled ``p_hat``, dispersion ``phi_hat``, profile curve, and
            warnings.
        """
        with fit_record(self, "estimate_p", locals()):
            from superglm.diagnostics.separation import disclosure_scope

            with solver_blas_threads(), self._parallel_scope(), disclosure_scope(self):
                return profile_ops.estimate_p(
                    self,
                    X,
                    y,
                    sample_weight,
                    offset,
                    fit_mode=fit_mode,
                    search_fit_mode=search_fit_mode,
                    p_bounds=p_bounds,
                    xatol=xatol,
                    ci_alpha=ci_alpha,
                    max_reml_iter=max_reml_iter,
                    progress_callback=progress_callback,
                )

    def estimate_theta(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        fit_mode: str = "inherit",
        theta_bounds: tuple[float, float] = (1e-8, 1e8),
        xatol: float = 1e-2,
        ci_alpha: float | None = None,
        max_reml_iter: int | None = None,
        progress_callback: Callable[..., None] | None = None,
    ):
        """Estimate NB2 theta, refit, and return the profile result.

        Under an ordinary fit, the mean fit alternates with the root of the
        closed-form profile score in theta (Venables & Ripley 2002, ch. 7.4;
        Lawless 1987) until theta settles, then refits at the estimate. Under
        REML, that alternation supplies a starting value and the size and
        smoothing parameters are estimated jointly by the REML criterion
        (Wood, Pya & Säfken 2016, §3.3), matching :meth:`fit_reml` with
        ``NegativeBinomial("auto")``.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Feature matrix. Lazy frames must be collected before fitting.
        y : array-like
            Count response.
        sample_weight : array-like, optional
            Observation weights, read under the model's ``weight_semantics``.
        offset : array-like, optional
            Offset added to the linear predictor.
        fit_mode : {"fit", "reml", "inherit"}, default "inherit"
            Fitting regime for the published final fit. ``"inherit"`` uses REML
            if this model was last fitted with :meth:`fit_reml`, and ordinary
            :meth:`fit` otherwise. Under REML, a fixed-smoothing alternation
            supplies a starting value, and theta and the smoothing parameters
            are then chosen together by the REML criterion as in
            :meth:`fit_reml` with ``theta="auto"``. Under ``"fit"``, the
            alternation uses ordinary fits and the fixed-mean profile score.
        theta_bounds : tuple of float, default (1e-8, 1e8)
            Search range for theta. An estimate on a bound warns with
            ``NBThetaBoundWarning`` and reports ``converged=False``. Only
            bounds at or beyond the default range are interpreted as extreme
            overdispersion or the Poisson limit; a narrower bound reports only
            that the search stopped there.
        xatol : float, default 1e-2
            Relative move in theta at which the starting alternation stops
            between successive mean fits. Under REML this controls only that
            initial estimate; the joint theta and smoothing search stops at
            ``1e-3`` relative.
        ci_alpha : float, optional
            Compute the ``1 - ci_alpha`` likelihood-ratio interval before
            returning (after a REML fit, profiling the REML criterion with two
            to seven REML refits). For fixed-mean intervals, the interval is
            inverted from the published mean's own profile optimum; where
            ``theta_hat`` differs (an alternation or joint search that stopped
            short, or ``theta_hat`` outside the interval), a caution is warned,
            recorded, and shown in the interval's status.
        max_reml_iter : int, optional
            Outer-iteration budget for each REML fit in the joint search.
            Requires ``fit_mode="reml"`` or ``"inherit"`` resolving to REML;
            raises ``ValueError`` under an ordinary fit. Defaults to the same
            budget as :meth:`fit_reml` (50), which only stops a fit's search
            and never changes a step before it.
        progress_callback : callable, optional
            Called as ``progress_callback(phase, payload)``: ``"profiling"``
            with ``{"profile_trace": [row]}`` for each step, then
            ``"best_found"`` and ``"final_refit"`` with ``{"profile_estimate": ...}``.
            Under REML, ``"profiling"`` also includes each refit of the joint
            search, and ``"best_found"`` and ``"final_refit"`` follow the final
            refit with the returned estimate.

        Returns
        -------
        NBProfileResult
            Profiled ``theta_hat``, profile log-likelihood, and warnings.
        """
        with fit_record(self, "estimate_theta", locals()):
            from superglm.diagnostics.separation import disclosure_scope

            with solver_blas_threads(), self._parallel_scope(), disclosure_scope(self):
                return profile_ops.estimate_theta(
                    self,
                    X,
                    y,
                    sample_weight,
                    offset,
                    fit_mode=fit_mode,
                    theta_bounds=theta_bounds,
                    xatol=xatol,
                    ci_alpha=ci_alpha,
                    max_reml_iter=max_reml_iter,
                    progress_callback=progress_callback,
                )

    # ── Offset check ──────────────────────────────────────────────

    def offset_check(
        self,
        X: FrameLike,
        y: NDArray,
        *,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        offset_source: Any = None,
        n_bins: int = 10,
        edges: Any = None,
        alpha: float = 0.05,
    ):
        """Check the offset: actual over expected by offset band, and its free slope.

        The same as :func:`superglm.offset_check` on this model; read it on
        held-out rows. Pass ``offset=`` for these rows, as ``predict`` takes it.

        Returns
        -------
        OffsetCheck
        """
        from superglm.offset_diagnostics import offset_check

        return offset_check(
            self,
            X,
            y,
            sample_weight=sample_weight,
            offset=offset,
            offset_source=offset_source,
            n_bins=n_bins,
            edges=edges,
            alpha=alpha,
        )

    # ── Curve check ───────────────────────────────────────────────

    def curve_check(self, *, k: int | None = None, cluster: Any = None) -> pd.DataFrame:
        """Check whether each fitted curve misses a pattern its rows leave, without refitting.

        Reads the retained fit rows and returns one row per smooth term. Rows
        with something to type in ``try`` come first, then the remaining rows,
        each group sorted by descending ``saves``. Nothing is refitted and the
        model is unchanged; ``summary()`` does not run this check.

        Each row stands alone with all other curves held fixed. An empty ``try``
        cell does not prove a curve is large enough: small patterns below the
        reporting thresholds and step jumps are not reported. Because the check
        searches across curves and sizes, a saving that only just clears the
        thresholds reads high on average.

        Parameters
        ----------
        k : int, optional
            Evaluate this basis size (at least 3) for every curve instead of
            searching across sizes and values held off the curve.
        cluster : array-like, optional
            Group label for each row passed to the fit when rows are not
            independent (for example repeated customers or towns). After
            ``fit_ncv(groups=...)`` those groups are used automatically. No
            saving is reported when a curve would use degrees of freedom for
            half the clusters or more.

        Returns
        -------
        pandas.DataFrame
            One row per smooth term, with columns:

            - ``term``: term name.
            - ``k``: current number of basis functions (missing when a term is
              skipped before its curve is read, such as a random effect,
              interaction or flat curve; every unchecked term has ``NaN`` in
              ``saves``).
            - ``try``: what to type, or ``""`` when no change clears the thresholds
              (``Spline(...)`` for a larger curve or better placed knots, or
              ``specials=[...]`` for values held off the curve).
            - ``saves``: estimated deviance saved on as many new rows from the
              same book by the best change looked at (typed or not), after
              paying for the extra coefficients — estimating the drop in
              ``deviance + 2 * dispersion * effective_df`` on refit (equal to
              ``-2 * log_likelihood + 2 * effective_df`` when dispersion is 1,
              and ``result.phi`` times it when dispersion is estimated, so
              divide by ``result.phi`` before comparing with AIC; smoothing's
              own AIC cost is excluded).
            - ``saves_se``: empirical standard error of ``saves``.
            - ``values``: each held-off value with its weighted actual-to-expected
              ratio (or weighted mean residual on an identity link).
            - ``note``: caveats, competing remedies, random-levels advice for
              distinct places or customers, or why a term was not checked.

            ``attrs["explained"]`` holds the deviance the whole model saves
            against the intercept alone.

        Raises
        ------
        RuntimeError
            If the model is unfitted, was fitted with ``retain_fit_state=False``,
            was hand-edited or rescored on different rows, or has an active
            selection penalty (call ``curve_check()`` on the model returned by
            :meth:`refit_unpenalised`).
        TypeError
            If ``k`` is not an integer.
        ValueError
            If ``k`` is smaller than 3, or if ``cluster`` does not match the
            number of rows passed to the fit.

        Examples
        --------
        To hold values off a numeric spline curve, keep the curve unchanged and
        add a categorical factor beside it with one level per named value and
        one for all others (an ``OrderedCategorical`` accepts ``specials=[...]``
        directly):

        >>> print(model.curve_check().loc[0, "try"])
        specials=["62", "58"]
        >>> label = X["BonusMalus"].map("{:.10g}".format)
        >>> X["apart"] = label.where(label.isin(["62", "58"]), "other")
        >>> features["apart"] = Categorical(base="other")
        """
        from superglm.curve_diagnostics import glm_curve_check

        with self._parallel_scope():
            return glm_curve_check(self, k=k, cluster=cluster)

    # ── Plotting ──────────────────────────────────────────────────

    def plot(
        self,
        terms: Hashable | Sequence[Hashable] | None = cast(Any, plot_ops.TERMS_UNSET),
        *,
        kind: str = "global",
        ci: str | bool | None = "pointwise",
        X: FrameLike | None = None,
        sample_weight: NDArray | None = None,
        show_density: bool = True,
        show_knots: bool = False,
        show_bases: bool = False,
        scale: str | None = None,
        ci_style: str = "band",
        categorical_display: str = "auto",
        grouped_level_display: str = "auto",
        engine: str = "matplotlib",
        n_points: int = 200,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        plotly_style: dict[str, Any] | None = None,
        alpha: float = 0.05,
        n_sim: int = 10_000,
        seed: int = 42,
        centering: str = "native",
        **kwargs,
    ):
        """Plot model terms.

        Single entry point for all plotting.  Dispatches based on *terms*:

        - ``None`` — all main effects in a grid.
        - ``"age"`` — one main effect.
        - ``["age", "region"]`` — subset of main effects.
        - ``"age:region"`` — one interaction.

        A varying slope along a curve (such as ``"value:year"``) is plotted as
        the total relativity for one step of the number along the curve with its
        pointwise confidence band (controlled by ``alpha``) and a dashed line at
        the training-row average. The caption names any other interactions of the
        number averaged over and any factor levels excluded from that average.
        When another term shares the number's overall trend, the plot shows the
        pair's extra relativity instead and labels the axis accordingly. Passing
        ``X`` adds a density strip underneath and, for a spline, trims the
        horizontal axis to the 0.1% and 99.9% quantiles of ``X`` (weighted by
        ``sample_weight`` when given); without ``X`` — or for an ordered term —
        the full range is drawn. On an additive scale (see ``scale``), the plot
        draws the amount added for one step instead of a factor.

        Parameters
        ----------
        terms : hashable label, list of labels, or None
            Which term(s) to plot. ``None`` plots all main effects unless the
            fitted model has a feature whose exact column label is ``None``.
        kind : {"global", "local"}
            ``"global"`` shows model-wide fitted effects (default).
            ``"local"`` is reserved for per-row explanations (not yet
            implemented).
        ci : {None, False, True, "pointwise", "simultaneous", "both"}, default "pointwise"
            Confidence interval style. ``None`` or ``False`` disables bands;
            ``True`` is equivalent to ``"pointwise"``.
        X : pandas or eager Polars DataFrame, optional
            Training data for density overlays.
        sample_weight : array-like, optional
            Observation weights for density overlays. When reusing fitting
            weights, they keep the model's declared ``weight_semantics``:
            replication counts under ``"frequency"``, precisions under
            ``"prior"``.
        show_density : bool
            Show sample-weighted observation density (strip for continuous,
            bars for categorical).  Default True.
        show_knots : bool
            Show interior knot ticks (spline terms only).
        show_bases : bool
            Initial visibility for coefficient-weighted spline basis
            contributions in the Plotly explorer. Drawn whenever the explorer
            displays link-scale effects: with ``scale="link"``, and by default
            on additive links. Ignored by matplotlib.
        scale : {None, "response", "link"}, default None
            Scale of the plotted values, respected by both engines and every
            term type:

            - ``None`` (default) matches the model's link: the factor
              ``exp(effect)`` on log or floored log links and the odds ratio on
              a logit link (labelled ``"Relativity"``, no effect at 1); the
              amount added to the linear predictor on any other link (no effect
              at 0, and in response units on an identity link).
            - ``"response"`` draws ``exp(effect)`` on every link (useful, for
              example, when fitting a Gaussian model to ``log(y)``).
            - ``"link"`` draws the additive effect on the linear predictor for
              every link.

            With ``centering="native"``, each view shows the fitted term
            contribution under the model's identifiability constraint rather
            than a comparison against the average row.
        ci_style : {"band", "lines"}
            Plotly CI presentation. ``"band"`` (default) draws filled
            confidence bands. ``"lines"`` draws line-only CI bounds with
            no fill.
        categorical_display : {"auto", "bars", "markers", "bars+markers"}
            Plotly categorical rendering mode. ``"auto"`` (default) uses
            bars+markers up to 30 levels and markers-only above that.
        grouped_level_display : {"auto", "expanded", "collapsed"}
            Display option for grouped categorical levels in main-effect plots.
            ``"auto"`` collapses grouped ordered-categorical terms and leaves
            unordered categoricals expanded. This is a plotting-only option;
            scoring, inference tables, and exports remain expanded over the
            original levels.
        engine : {"matplotlib", "plotly"}
            Plotting backend. ``"matplotlib"`` is the chart/export path for
            single terms and grids. ``"plotly"`` is the interactive
            main-effect explorer path, with a term selector. Where the link
            uses factors (or with ``scale="response"``), the explorer also
            includes buttons to switch between factors and the link scale; on
            an additive view it displays one scale. For main effects, Plotly
            requires at least two terms (or ``terms=None``); use
            ``engine="matplotlib"`` for a single-term chart. Requires the
            ``plotly`` optional dependency
            (``pip install superglm[plotting]``).
        centering : {"native", "mean"}
            ``"native"`` (default) returns the canonical fitted term
            contribution under the model's identifiability constraint.
            ``"mean"`` is a reporting convenience that shifts so the
            geometric mean of relativities = 1.  It is a change of
            identifiability constraint, so the standard errors and intervals
            change with it: they become those of the centered contrast, and
            the level the fit pinned stops carrying a zero-width interval.
        n_points : int
            Grid resolution for spline/polynomial curves.
        figsize : tuple, optional
            Figure size override.
        title, subtitle : str, optional
            Figure-level title and subtitle.
        plotly_style : dict, optional
            Plotly main-effect explorer style overrides. Supported keys include
            ``line_color``, ``bar_color``, ``density_fill_color``,
            ``density_edge_color``, ``error_bar_color``, ``text_color``, and
            ``text_outline_color``. Ignored by the matplotlib renderer.
        alpha : float
            Significance level for CIs (default 0.05).
        n_sim : int
            Posterior simulations for simultaneous bands.
        seed : int
            Random seed for simultaneous bands.
        **kwargs
            Forwarded to the underlying renderer (e.g. ``ncols`` for
            grid plots, ``colormap`` for interactions).

        Returns
        -------
        matplotlib.figure.Figure or plotly.graph_objects.Figure

        Examples
        --------
        >>> fig = model.plot(engine="plotly", X=X_train, sample_weight=w)
        >>> fig.show()                      # interactive main-effect explorer
        >>> fig.write_html("effects.html") # standalone HTML export
        """
        with self._parallel_scope():
            return plot_ops.plot(
                self,
                terms,
                kind=kind,
                ci=ci,
                X=X,
                sample_weight=sample_weight,
                show_density=show_density,
                show_knots=show_knots,
                show_bases=show_bases,
                scale=scale,
                ci_style=ci_style,
                categorical_display=categorical_display,
                grouped_level_display=grouped_level_display,
                engine=engine,
                n_points=n_points,
                figsize=figsize,
                title=title,
                subtitle=subtitle,
                plotly_style=plotly_style,
                alpha=alpha,
                n_sim=n_sim,
                seed=seed,
                centering=centering,
                **kwargs,
            )

    def plot_diagnostics(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        n_sim: int = 100,
        figsize: tuple[float, float] | None = None,
        max_points: int = 50_000,
        seed: int = 42,
        residual_type: str = "auto",
    ):
        """GLM/GAM diagnostic figure with simulation-based Q-Q envelope.

        Four panels using quantile residuals (Dunn & Smyth 1996):

        1. Q-Q with simulation envelope
        2. Calibration (sample-weighted observed vs predicted)
        3. Residuals vs Linear Predictor
        4. Residual distribution (histogram + N(0,1) overlay)

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Design matrix.
        y : NDArray
            Response vector.
        sample_weight : NDArray or None
            Observation weights, read under the model's declared
            ``weight_semantics``: replication counts under ``"frequency"``,
            precisions under ``"prior"``. The quantile residuals below take
            the row's own marginal distribution from that contract, so a
            prior weight enters the reference distribution and a replication
            count does not.
        offset : NDArray or None
            Optional offset.
        n_sim : int
            Number of simulation replicates for the Q-Q envelope.
        figsize : tuple or None
            Figure size in inches. Defaults to ``(10, 8)``.
        max_points : int
            Threshold for scatter vs hexbin rendering.
        seed : int
            Random seed for quantile residuals, simulation, and
            subsampling.
        residual_type : str
            .. deprecated::
                Ignored. All residual panels use quantile residuals.

        Returns
        -------
        matplotlib.figure.Figure
            A figure with 4 diagnostic subplots.
        """
        with self._parallel_scope():
            from superglm.plotting.diagnostics import plot_diagnostics

            return plot_diagnostics(
                self,
                X,
                y,
                sample_weight=sample_weight,
                offset=offset,
                n_sim=n_sim,
                figsize=figsize,
                max_points=max_points,
                seed=seed,
                residual_type=residual_type,
            )

    def diagnostics_data(
        self,
        kind: str,
        X: FrameLike,
        y: NDArray,
        *,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """The data behind one model check, as a JSON-clean dict.

        Each kind is one builder of :mod:`superglm.inference.checks`, called on this model
        and these rows; the dict is that payload's ``to_json()`` with ``check`` (the kind)
        and ``builder`` (the function behind it). ``kwargs`` go to the builder.

        - ``"qq"``: :func:`~superglm.qq_check`, the quantile residuals
          against a band that holds for every point at once.
        - ``"qq_envelope"``: :func:`~superglm.qq_envelope`, the simulated
          pointwise envelope :meth:`plot_diagnostics` draws.
        - ``"pit"``: :func:`~superglm.pit_check`, the histogram of the
          probability integral transform against its binomial band.
        - ``"residuals_fitted"``: :func:`~superglm.residual_bins` against the
          predicted mean, in 30 bins.
        - ``"residuals_by"``: the same against ``covariate=``, a column of ``X``.
        - ``"actual_expected"``: :func:`~superglm.actual_expected_table`, by
          band of the predicted mean or by ``covariate=`` (with ``above=``,
          counting rows whose outcome exceeds an amount instead of totals).

        Parameters
        ----------
        kind : str
            One of the kinds above.
        X : pandas or eager Polars DataFrame
            The rows to check.
        y : NDArray
            Their responses.
        sample_weight, offset : NDArray or None
            Read as :meth:`plot_diagnostics` reads them, under the model's
            ``weight_semantics``.
        seed : int
            The seed of the residuals' randomisation and of any simulation.

        Raises
        ------
        ValueError
            For an unknown ``kind``, a ``covariate`` the kind does not read or ``X`` lacks, or
            rows the builder refuses.
        """
        with self._parallel_scope():
            from superglm.inference.checks import diagnostics_data

            return diagnostics_data(
                self,
                kind,
                X,
                y,
                sample_weight=sample_weight,
                offset=offset,
                seed=seed,
                **kwargs,
            )

    def plot_data(
        self,
        terms: Hashable | Sequence[Hashable] | None = cast(Any, plot_ops.TERMS_UNSET),
        *,
        kind: str = "global",
        ci: str | bool | None = "pointwise",
        X: FrameLike | None = None,
        sample_weight: NDArray | None = None,
        show_density: bool = True,
        show_knots: bool = False,
        show_bases: bool = False,
        n_points: int = 200,
        alpha: float = 0.05,
        n_sim: int = 10_000,
        seed: int = 42,
        centering: str = "native",
    ) -> dict[str, Any]:
        """Return plain data needed to recreate SuperGLM plots.

        This is the data/export companion to :meth:`plot`. It returns plain
        pandas DataFrames, NumPy arrays, and metadata dictionaries instead of a
        figure object, so users can rebuild charts in matplotlib, plotly, Excel,
        or another reporting system.

        For main effects, the payload includes per-term fitted effects and, when
        requested, density overlays, spline knot positions, and basis
        contributions. For interactions, it includes the reconstructed effect
        data and, for continuous x continuous surfaces, optional density / HDR
        grid data when ``X`` and ``sample_weight`` are supplied.

        A ``FactorSmooth`` term exports like a ``SplineCategorical``, with
        ``plot_kind="varying_coefficient"``: ``effect`` has one row per level
        and grid value of the smoothed variable (``n_points`` values), with
        columns named by the variable and the group, ``log_relativity``,
        ``relativity``, ``is_base_level`` (always ``False``: every level has a
        curve) and ``se_log_relativity``, the curve's posterior standard error.
        These are the curves :meth:`factor_smooth` reports: each level's own
        curve for ``basis="fs"``, its deviation from the population curve for
        ``basis="sz"``.

        A varying slope along a curve uses ``plot_kind="spline_numeric"``, with
        ``effect`` holding its ``relativities(with_se=True)`` table evaluated at
        ``n_points`` values.

        With ``centering="native"`` (default), relativity values are
        the exponentiated fitted term contributions under the model's
        identifiability constraint — not portfolio-average relativities.
        Pass ``centering="mean"`` for a reporting view where the
        geometric mean of relativities = 1.

        A grouped ``OrderedCategorical`` is always exported on the **expanded**
        axis, one row per original level, where :meth:`plot` defaults to the
        collapsed view. For a merged group the two payload pieces then live
        on different axes: ``effect["x_position"]`` holds the declared level
        values, while ``smooth_curve["x"]`` spans the fitted axis, on which a
        merged group sits at its members' mean position. Join the two on the
        level table, not on x.

        Examples
        --------
        >>> payload = model.plot_data("DrivAge", X=X_train, sample_weight=w, show_knots=True)
        >>> curve_df = payload["terms"][0]["effect"]
        >>> knots_df = payload["terms"][0]["knots"]
        """
        with self._parallel_scope():
            return plot_ops.plot_data(
                self,
                terms,
                kind=kind,
                ci=ci,
                X=X,
                sample_weight=sample_weight,
                show_density=show_density,
                show_knots=show_knots,
                show_bases=show_bases,
                n_points=n_points,
                alpha=alpha,
                n_sim=n_sim,
                seed=seed,
                centering=centering,
            )

    # ── Prediction ────────────────────────────────────────────────

    def _predict_eta_exact(
        self,
        X: FrameLike,
        offset: NDArray | None = None,
        *,
        random_effects: str = "conditional",
        fitted: bool = False,
    ) -> NDArray:
        """Private exact canonical predictor on the link scale (``fitted``: ``base._predict_eta``)."""
        return base.predict_eta_exact(
            self, X, offset, random_effects=random_effects, fitted=fitted, warn=not fitted
        )

    def _predict_eta_raw_exact(
        self,
        X: FrameLike,
        offset: NDArray | None = None,
        *,
        random_effects: str = "conditional",
    ) -> NDArray:
        """Private unstabilized exact predictor for raw link-scale APIs."""
        return base.predict_eta_raw_exact(
            self,
            X,
            offset,
            random_effects=random_effects,
        )

    def _predict_exact(
        self,
        X: EagerFrame | FrameLike,
        offset: NDArray | None = None,
        *,
        random_effects: str = "conditional",
    ) -> NDArray:
        """Private exact canonical predictor on the response scale."""
        return base.predict_exact(self, X, offset, random_effects=random_effects)

    def _predict_with_complement(
        self, X: FrameLike, offset: NDArray | None = None
    ) -> tuple[NDArray, NDArray]:
        """``predict``'s means and ``1 - mean``, each at the row's own predictor.

        For a reader of a binary model's other class (``base.predict_with_complement``).
        """
        frame = as_eager_frame(X)
        pair = base.predict_with_complement(self, frame, offset)
        from superglm.model.estimability_ops import disclose_non_estimable

        disclose_non_estimable(self, frame, "conditional")
        return pair

    def predict(
        self,
        X: FrameLike,
        offset: NDArray | None = None,
        *,
        random_effects: str = "conditional",
    ) -> NDArray:
        """Predict the response mean for new data.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Eager input features with the same columns used during fitting.
        offset : NDArray or None
            Optional offset added to the linear predictor before
            applying the inverse link. A pandas ``Series`` must match
            ``X``'s index in row order (otherwise ``ValueError`` is raised).
        random_effects : {"conditional", "population"}
            Whether to include fitted random-effect and factor-smooth
            deviations. Population prediction sets all such contributions to
            zero, except that a ``basis="sz"`` FactorSmooth with levels its
            data identify only in part, or levels whose line separates the
            response, contributes its population curve's offset (see "SZ
            levels the data cannot identify" in the interactions guide).

        Returns
        -------
        NDArray
            Predicted mean on the response scale (inverse-link of eta). A
            binomial model under the logit, probit or cloglog link returns
            the link's inverse with no floor or cap: a row whose mean is 1e-16
            predicts 1e-16. Float64 ends it: a row within 1e-16 of certainty
            predicts exactly 1.0, and one below about 1e-308 can predict 0.0.
            For an interval around this mean, see :meth:`mean_interval`.

        Warns
        -----
        UserWarning
            When a row has no mean, it predicts NaN and every other row is
            unaffected: the warning counts those rows and names the first.
            Under the ``"inverse"`` or ``"inverse_squared"`` link or a
            ``PowerLink`` of negative power, a row has a mean only at
            ``0 < eta < inf``: not at ``eta <= 0``, nor where the predictor
            overflows (covariate values or offsets too large for float64).
            A custom link declares such a domain as ``eta_domain``
            (``links.declared_eta_domain``).
            Those links are fitted on their positive branch, so this holds for
            a Gaussian too, whose negative reciprocal the fit never reaches.
            Every other link is unchanged. The fit keeps every row it uses
            inside on its own design (the binned one, for ``discrete=True``),
            but a new combination of covariate values or offsets can cross, and
            so can the exact design on the training rows of a coarsely binned
            fit.
        CappedPredictionWarning
            When a row's model mean lies outside the family's range, as a
            binomial's can past ``[0, 1]`` under the log or identity link, or a
            positive family's below 0 under the identity link: the row is
            returned, as before, at the nearest end of the band the fit holds
            means in (``[1e-7, 1 - 1e-7]`` for a binomial, ``[1e-50, 1e50]``
            otherwise), and the warning names it. A logit, probit or cloglog
            link cannot leave ``[0, 1]``, nor the log link ``[0, inf]``.
        NonEstimablePredictionWarning
            When a row combines covariate values neither the training data
            nor the penalty determine: its design row leans on a direction of
            the training design's null space that no penalty curves, past R's
            ``predict.lm`` tolerance (``1e-6`` of the row's size;
            ``model.estimability_ops``). The prediction is returned
            unchanged; the warning's ``rows`` names those rows. A fit with no
            such direction never gives it. As in ``predict.lm``, a row the
            fit's rank decision treats as determined only up to its cut (a
            near alias) can warn, a training row included. For binned fits,
            an exact prediction row can warn if it lies outside the space
            spanned by the fitted bin rows and the penalty. A structured
            random-effect fit tests the directions its factor dropped. Fits
            with a ``FactorSmooth`` term, older binned saves, and fits
            without usable rank records are silent.
        """
        # One frame for both, so each column is read from the caller's frame once.
        frame = as_eager_frame(offset_frame(self, X, offset))
        mu = self._predict_exact(frame, offset, random_effects=random_effects)
        from superglm.model.estimability_ops import disclose_non_estimable

        disclose_non_estimable(self, frame, random_effects)
        return mu

    def predict_link(
        self,
        X: FrameLike,
        offset: NDArray | None = None,
        *,
        se_fit: bool = False,
        reference: Any = None,
        reference_offset: Any = None,
        random_effects: str = "conditional",
        covariance: Any = None,
    ) -> Any:
        """Return each row's linear predictor, its standard error, or its difference from a reference row.

        Standard errors describe uncertainty in the fitted mean on the link scale, not the
        spread of an individual outcome, using the same covariance as :meth:`summary` and
        rating tables. When ``reference`` is given, returns ``predict_link(X) - predict_link(reference)``
        and the standard error of that difference (zero for identical rows).

        For an unseen level of a ``RandomEffect`` or ``FactorSmooth(basis="fs")``, the value
        is the middle level's prediction and the standard error includes the between-level
        spread. Where the training rows leave a value undetermined, its standard error is
        ``NaN`` and one warning names the cause, terms, levels, and rows.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Rows to evaluate, with the same columns as :meth:`predict`.
        offset : NDArray or None
            Optional link-scale offset, as in :meth:`predict`; shifts values without adding
            uncertainty.
        se_fit : bool
            If ``True``, return ``(link, se)``.
        reference : mapping, Series or DataFrame, optional
            One row applied to every row of ``X``, or a frame with one row per row of ``X``
            in matching index order.
        reference_offset : NDArray or float, optional
            Offset for ``reference``. When omitted, ``reference`` uses ``X``'s offset.
        random_effects : {"conditional", "population"}
            Whether to include fitted random-effect and factor-smooth deviations, as in
            :meth:`predict`.
        covariance : SandwichCovariance, optional
            Robust covariance from :meth:`sandwich_covariance`, matching robust
            rating tables. A covariance saved by superglm 0.45 or earlier is
            refused when the model contains a ``RandomEffect`` or
            ``FactorSmooth``; recompute it with :meth:`sandwich_covariance`.

        Returns
        -------
        NDArray or tuple of NDArray
            Linear-predictor values (or differences), or ``(values, se)`` when ``se_fit=True``.
        """
        from superglm.inference.prediction_errors import glm_link

        with self._parallel_scope():
            return glm_link(
                self,
                X,
                offset,
                se_fit=se_fit,
                reference=reference,
                reference_offset=reference_offset,
                random_effects=random_effects,
                covariance=covariance,
            )

    def term_contributions(
        self,
        X: FrameLike,
        offset: NDArray | None = None,
        *,
        reference: Any,
        reference_offset: Any = None,
        se_fit: bool = False,
        random_effects: str = "conditional",
        covariance: Any = None,
    ) -> Any:
        """Return each term's contribution to the linear predictor relative to a reference row.

        Row sums match :meth:`predict_link` with the same arguments, and ``np.exp`` of each
        column gives a multiplicative factor on a log link. Passing ``reference=None``
        explicitly returns rating-table contributions measured from each term's own base
        together with an ``"Intercept"`` column; without a shared reference, which term
        appears largest depends on those bases. Per-term standard errors do not add up to
        the row's standard error; use :meth:`predict_link` for the row's own error.

        Parameters
        ----------
        X, offset, reference_offset, random_effects, covariance
            As in :meth:`predict_link`.
        reference : mapping, Series, DataFrame or None
            Required keyword argument. Reference row(s) as in :meth:`predict_link`, or
            ``None`` for rating-table contributions from each term's own base.
        se_fit : bool
            If ``True``, return ``(contributions, se)`` as two DataFrames of the same shape.

        Returns
        -------
        DataFrame or tuple of DataFrame
            Indexed like ``X``, with ``"Intercept"`` first when ``reference=None``, one
            column per term under its term name, and ``"Offset"`` last whenever offsets
            contribute. Columns are assembled by position, so a term named ``"Offset"`` is
            preserved alongside the offset column.
        """
        from superglm.inference.prediction_errors import glm_parts

        with self._parallel_scope():
            return glm_parts(
                self,
                X,
                offset,
                reference=reference,
                reference_offset=reference_offset,
                se_fit=se_fit,
                random_effects=random_effects,
                covariance=covariance,
            )

    def reference_row(self, X: FrameLike) -> pd.DataFrame:
        """Return a one-row reference from ``X`` for ``explain()``.

        Numeric and date columns take their median (blanks ignored); columns read by their levels
        take their commonest fitted level in ``X``, ties broken by fitted level order. Each column
        is chosen on its own, so the row need not occur in ``X``. It is a starting row, not a
        category's base level (the level a fit measures the others against).
        """
        from superglm.inference.explanation import reference_row
        from superglm.inference.prediction_errors import _glm_predictor

        return reference_row([_glm_predictor(self).predictor], X)

    def explain(
        self,
        X: FrameLike,
        offset: NDArray | None = None,
        *,
        reference: Any,
        reference_offset: Any = None,
        random_effects: str = "conditional",
    ) -> Explanation:
        """Explain why each row's prediction differs from a reference row's.

        Moves each input alone from ``reference`` to ``X`` and gives each pair its extra beyond
        both single moves; moves sum on the link scale to
        ``predict_link(X) - predict_link(reference)`` regardless of base levels, unlike
        :meth:`term_contributions`. ``reference`` is one row (e.g. :meth:`reference_row`) or one per
        row of ``X``; other arguments match :meth:`predict_link`, with ``reference_offset=None``
        reusing ``X``'s offset (no offset step).
        """
        from superglm.inference.explanation import glm_explanation

        own = {"offset": offset, "random_effects": random_effects}
        its = {"reference": reference, "reference_offset": reference_offset}
        return glm_explanation(self, X, own, its)

    def report(
        self,
        X: FrameLike,
        y: ArrayLike,
        *,
        against: Any = None,
        clusters: Any = None,
        average_limit: float | None = None,
        chance_limit: float | None = None,
        sample_weight: ArrayLike | None = None,
        offset: ArrayLike | None = None,
        exposure: Any = None,
        held_out: bool = True,
        rows: Sequence[int] = (),
        seed: int = 42,
    ) -> Report:
        """Report how far the model misses on ``X``, ``y``, ideally on held-out rows.

        Checks averages, spread, surprises (outer 1% of each row's predicted range) and (when
        common) zeros across all rows, each input's levels or bins, and up to ten prediction bins.
        Each check's 95% ranges share one 5% error rate on rows like these when ``clusters`` names
        which rows belong together (or ``False`` if none do). Nothing is refitted.

        Parameters
        ----------
        X, y : DataFrame, array-like
            Rows and outcomes.
        against : SuperGLM, SuperLSS, Splice, Forecast or array-like, optional
            Model or predicted averages compared on the same rows.
        clusters : str, array-like or False, optional
            Column of ``X`` or per-row labels for related rows (e.g. a day); ``False`` if none.
        average_limit, chance_limit : float, optional
            Accepted miss as a fraction (``0.05`` = 5% of an average, or 5 in 100 on spread,
            surprises and zeros). Answers ``"over your limit"``, ``"within your limit"`` or
            ``"could be either"`` once ``clusters`` is set; ``average_limit`` skips below/near 0.
        sample_weight, offset : array-like, optional
            As in :meth:`metrics`; whole frequency weights count as that many rows (spread and
            surprises sample up to 100,000).
        exposure : str or array-like, optional
            Rate denominator (column or array) for per-unit averages; offsets are never exposure.
        held_out : bool, default True
            Whether rows were held out (printed unless all training rows match in order).
        rows : sequence of int, optional
            Positions in ``X`` to explain one by one (see :meth:`explain`).
        seed : int, default 42
            Seed for randomised residuals and subsampling.
        """
        from superglm.inference.report import build

        own = {"sample_weight": sample_weight, "offset": offset}
        asked = against, clusters, exposure, held_out, rows, seed
        return build(self, X, y, own, (average_limit, chance_limit), *asked)

    def mean_interval(
        self,
        X: FrameLike,
        offset: NDArray | None = None,
        *,
        level: float = 0.95,
        random_effects: str = "conditional",
        covariance: Any = None,
    ) -> pd.DataFrame:
        """Return each row's predicted mean and a confidence interval for that mean.

        The interval is for the **average of many such risks** under the fitted model — how
        far the predicted mean would move if refitted on other data from the same book —
        never for one claim or single outcome (for one outcome, use
        ``SuperLSS.predict_quantile`` or ``SuperLSS.posterior_predictive``). It does not
        measure whether the model is correctly specified at ``X``. Endpoints map the
        link-scale interval ``eta -/+ q * se`` through the inverse link, so they are
        asymmetric on non-identity links.

        The interval excludes smoothing-parameter uncertainty and post-selection bias. After
        fitting with a selection penalty (``selection_penalty=``), intervals can be much too
        narrow; call :meth:`refit_unpenalised` first, or fit with ``select=True`` under
        :meth:`fit_reml`.

        Parameters
        ----------
        X, offset, random_effects, covariance
            As in :meth:`predict_link`.
        level : float
            Nominal central coverage, strictly between ``0`` and ``1``.

        Returns
        -------
        DataFrame
            Indexed like ``X``, with columns ``mean`` (matching :meth:`predict`),
            ``mean_lower``, and ``mean_upper``. Both endpoints are ``NaN`` where the
            training rows leave the prediction undetermined; an endpoint outside the inverse
            link's domain is also ``NaN``.
        """
        from superglm.inference.prediction_errors import glm_mean_interval

        with self._parallel_scope():
            return glm_mean_interval(
                self,
                X,
                offset,
                level=level,
                random_effects=random_effects,
                covariance=covariance,
            )

    def compare(self, other: Any, X: FrameLike, y: NDArray, **kwargs: Any) -> Any:
        """Compare this model's predictions with ``other``'s on the same rows, row by row.

        The mean difference of a score for the mean, per unit of weight, with its paired
        standard error: below zero, these rows prefer this model. It is
        :func:`superglm.compare` with this model as ``a``.

        Parameters
        ----------
        other : SuperGLM, SuperLSS, Splice or array-like
            The model to compare with, or its predicted means.
        X : pandas or eager Polars DataFrame
            The rows to predict.
        y : array-like
            The observed outcomes.
        **kwargs
            Passed to :func:`superglm.compare`: ``which``, ``by``, ``clusters``,
            ``murphy``, ``thresholds``, ``sample_weight``, ``exposure``, ``offset``,
            ``a_offset`` and ``b_offset`` among them.

        Returns
        -------
        Comparison
            ``overall`` (``mean_diff``, ``se``, ``t``, ``n``) and, when asked for, segments,
            clusters, the mean Murphy diagram and the power sweep.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> from superglm import SuperGLM, Categorical
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame({"g": rng.choice(["a", "b"], 400)})
        >>> y = rng.poisson(np.where(X["g"] == "a", 0.1, 0.3)).astype(float)
        >>> fitted = SuperGLM(family="poisson", features={"g": Categorical()}).fit(X, y)
        >>> flat = np.full(400, y.mean())
        >>> fitted.compare(flat, X, y).overall["mean_diff"] < 0
        True
        """
        from superglm.evaluation.paired import compare

        return compare(self, other, X, y, **kwargs)

    # ── Monotone repair ─────────────────────────────────────────

    def monotonize(
        self,
        X: FrameLike,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        n_grid: int = 500,
    ) -> SuperGLM:
        """Repair post-fit shape-constrained spline terms after fitting.

        Manual post-fit repair step. Finds every spline feature (and spline-mode
        ``OrderedCategorical``) configured with ``Constraint.postfit.*``,
        applies the corresponding weighted shape projection to the fitted curve,
        and projects the repaired curve back to spline coefficients. Where no
        curve with the required shape fits better than dropping the term, the
        term is published flat (zero curve) with a ``RuntimeWarning``.

        Idempotent: calling twice does not re-repair already-repaired features.
        Requires ``retain_fit_state=True`` and the same training data used for
        the fit.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Training data matching the fit, used to validate the fit guard and
            compute density-based grid weights.
        sample_weight : array-like, optional
            Fitting weights used to weight the post-fit projection and refresh
            fit statistics, read under the model's declared
            ``weight_semantics``: replication counts under ``"frequency"``,
            precisions under ``"prior"``. Must match the weights used to fit.
        offset : array-like, optional
            Fitting offset, validated against the fit and used to evaluate the
            penalised objective and refresh fit statistics. Must match the
            offset used to fit.
        n_grid : int, default 500
            Grid resolution for the shape repair.

        Returns
        -------
        SuperGLM
            The model (self), with post-fit shape repairs stored.
        """
        with self._parallel_scope():
            from superglm.model import shape_ops

            return shape_ops.apply_shape_postfit(self, X, sample_weight, offset, n_grid=n_grid)

    def apply_shape_postfit(
        self,
        X: FrameLike,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        n_grid: int = 500,
    ) -> SuperGLM:
        """Repair post-fit monotone and curvature-constrained spline terms.

        Under a log link the intercept is shifted to preserve the weighted
        predicted total of the training rows, except on edited models or
        canonical links whose likelihood holds the design total directly. A
        ``RuntimeWarning`` is emitted whenever a repair moves the training
        predicted total by more than 1%.
        """
        with self._parallel_scope():
            from superglm.model import shape_ops

            return shape_ops.apply_shape_postfit(self, X, sample_weight, offset, n_grid=n_grid)

    def apply_monotone_postfit(
        self,
        X: FrameLike,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        *,
        n_grid: int = 500,
    ) -> SuperGLM:
        """Compatibility alias for :meth:`superglm.SuperGLM.monotonize`."""
        with self._parallel_scope():
            return self.monotonize(X, sample_weight, offset, n_grid=n_grid)

    # ── Diagnostics ───────────────────────────────────────────────

    def term_importance(
        self,
        X: FrameLike,
        sample_weight: NDArray | None = None,
        *,
        offset: NDArray | None = None,
    ) -> pd.DataFrame:
        """Weighted variance of each term's contribution to eta.

        Returns a DataFrame with columns: ``term``, ``feature``,
        ``subgroup_type``, ``variance_eta``, ``sd_eta``, ``edf``,
        ``lambda``, ``group_norm``. ``offset`` is the rows' offset, which
        a model with a smooth of its own offset (``offset_smooth``) reads.
        """
        with self._parallel_scope():
            return explain_ops.term_importance(self, X, sample_weight, offset=offset)

    def term_drop_diagnostics(
        self,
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
        """Drop-term diagnostics: AIC/BIC deltas or holdout loss deltas.

        Parameters
        ----------
        X : pandas or eager Polars DataFrame
            Training features, used for refit mode and as the identity anchor
            for same-object holdout fallback.
        y : array-like
            Training response vector.
        sample_weight : array-like, optional
            Training or refit observation weights.
        offset : array-like, optional
            Training or refit linear-predictor offset. In ``mode="refit"``,
            omitted ``sample_weight`` and ``offset`` are reused from the fit
            when ``X`` and ``y`` match the training rows (see :meth:`drop1`).
        mode : {"refit", "holdout"}, default "refit"
            ``"refit"`` calls :meth:`drop1` and appends ``delta_aic`` and
            ``delta_bic`` (how far AIC and BIC change when each term is dropped;
            positive values favour keeping the term under that criterion). Other
            terms' smoothing parameters and any estimated family size or power
            stay fixed at this fit's values, so a fresh :meth:`fit_reml` without
            the term can differ slightly — or by several points, sign included,
            when the dropped term was the only smoothed term, because an
            unsmoothed fit uses a different dispersion estimator. The dropped
            term's smoothing share leaves with it. On claim amounts that vary
            more than the family allows (noted by :meth:`summary`),
            ``delta_aic`` favours keeping terms that do nothing; use ``p_value``
            or ``cross_validate`` instead. When ``X``, ``y``, ``sample_weight``
            or ``offset`` differs from the fit, both columns compare against the
            full model refitted on the supplied data, as :meth:`drop1` does.
            Refuses models with a random effect or a
            curve per level (:class:`NotImplementedError`). After a hand edit
            both columns are populated, except that ``delta_aic`` is ``NaN``
            for models edited in an earlier release.
            ``"holdout"`` zeroes each term on a validation set without refitting.
        X_val : pandas or eager Polars DataFrame, optional
            Validation features for ``mode="holdout"``.
        y_val : array-like, optional
            Validation response vector for ``mode="holdout"``.
        sample_weight_val, offset_val : array-like, optional
            Validation weights and offset for ``mode="holdout"``. Training
            vectors are reused only when ``X_val is X`` and ``y_val is y``;
            separate validation objects require ``sample_weight_val`` when
            ``sample_weight`` is supplied and ``offset_val`` for an
            offset-fitted model.

        Returns
        -------
        pd.DataFrame
            Per-term drop diagnostics (delta deviance, AIC/BIC, or holdout loss).

        Notes
        -----
        In holdout mode, a validation row of positive weight that the full
        model gives no predicted mean (:meth:`predict` returns NaN) is excluded
        from every comparison with a warning naming it. A term whose removal
        produces further rows without a predicted mean has ``delta_deviance``
        set to NaN and ``rows_without_mean`` counting those rows, with a
        warning explaining why.
        """
        with self._parallel_scope():
            return explain_ops.term_drop_diagnostics(
                self,
                X,
                y,
                sample_weight,
                offset,
                mode=mode,
                X_val=X_val,
                y_val=y_val,
                sample_weight_val=sample_weight_val,
                offset_val=offset_val,
            )

    def spline_redundancy(
        self,
        X: FrameLike,
        sample_weight: NDArray | None = None,
        *,
        offset: NDArray | None = None,
    ) -> dict:
        """Spline redundancy diagnostics: knot spacing, basis correlation, effective rank.

        ``offset`` is the rows' offset, which a model with a smooth of its own
        offset (``offset_smooth``) reads.
        """
        with self._parallel_scope():
            return explain_ops.spline_redundancy(self, X, sample_weight, offset=offset)

    # ── Discretization ────────────────────────────────────────────

    def discretization_impact(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        **kwargs,
    ) -> DiscretizationResult:
        """Analyse the impact of discretizing this fit's smooth terms.

        Discretizes spline and polynomial main effects into bins, and
        continuous-by-continuous interactions onto the grid used by their
        rating-table blocks.

        Rows with no predicted mean read NaN in the prediction arrays. Positive-
        weight rows that the fitted model cannot predict are excluded from the
        comparison with a warning; if only the discretized predictor leaves
        rows without a mean, metrics are NaN and
        ``metrics["rows_without_binned_mean"]`` counts those rows.
        """
        with self._parallel_scope():
            return explain_ops.discretization_impact(self, X, y, sample_weight, **kwargs)

    def export_rating_tables(
        self,
        file_path,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        **kwargs,
    ):
        """Export deployment rating tables for the fitted model."""
        with self._parallel_scope():
            from superglm.export import export_rating_tables

            return export_rating_tables(
                self, file_path, X, y, sample_weight=sample_weight, **kwargs
            )

    def rating_table_payload(
        self,
        X: FrameLike,
        y: NDArray,
        sample_weight: NDArray | None = None,
        **kwargs,
    ):
        """Build the renderer-independent deployment rating-table payload."""
        with self._parallel_scope():
            from superglm.export.rating_tables import build_rating_table_payload

            return build_rating_table_payload(self, X, y, sample_weight=sample_weight, **kwargs)


SuperGLM.__module__ = "superglm.model"
# Original unbound fit methods whose defaults ``changed_arguments`` inspects,
# in case a later wrapper on the class uses ``*args, **kwargs``.
_FIT, _FIT_REML, _FIT_NCV = SuperGLM.fit, SuperGLM.fit_reml, SuperGLM.fit_ncv
