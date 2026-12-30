"""Statically declared family helpers; binding imports remain lazy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from superglm.distributional.binding import BoundPredictor
    from superglm.distributional.family import DistributionalFamily
    from superglm.links import Link
    from superglm.terms import TermInput


class TweediePredictors:
    """Predictors for the Tweedie mean, dispersion and power."""

    _predictor_helpers = {"mean": "mu", "dispersion": "phi", "power": "p"}

    def mu(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the Tweedie conditional-mean predictor.

        Pass numeric column names and terms such as ``s("age")`` or
        ``cat("region")``. The default link is log, so term effects multiply
        the mean after exponentiation. Results and offsets use ``"mean"``.

        Calling ``mu()`` with no terms declares an intercept-only predictor.
        Set ``intercept=False`` to omit its intercept, or ``link=`` to supply
        a link supported by the family. Pass the declaration to ``SuperLSS``
        with this same family instance.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "mean",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def phi(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the Tweedie dispersion predictor.

        At unit prior weight, variance is ``phi * mean**power``. The default
        link is log. Results and offsets use the name ``"dispersion"``.

        Pass numeric column names and bound terms. Calling ``phi()`` with
        no terms declares an intercept-only predictor. ``intercept=False``
        omits its intercept; ``link=`` overrides the family's default link
        where supported.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "dispersion",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def p(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the Tweedie variance-power predictor.

        The family's default link keeps power inside the configured
        ``power_lower`` and ``power_upper`` bounds. Results and offsets use
        the name ``"power"``.

        Pass numeric column names and bound terms, or call ``p()`` for an
        intercept-only predictor. ``intercept=False`` omits its intercept; a
        custom ``link`` must preserve the family's permitted power range.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "power",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class MeanPredictor:
    """Typed helper for a family's mean predictor."""

    _predictor_helpers = {"mean": "mean"}

    def mean(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare a predictor for the conditional response mean.

        Pass numeric column names and bound terms such as ``s("age")`` and
        ``cat("region")``. The family supplies the default link. An empty
        call declares an intercept-only predictor; ``intercept=False`` omits
        the intercept. ``link=`` overrides the default where supported.

        This helper is valid when ``mean`` is a parameter of the selected
        family parametrization. Pass its result to ``SuperLSS`` with the
        same family instance and a declaration for every other parameter.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "mean",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class LocationPredictor:
    """Typed helper for a family's location predictor."""

    _predictor_helpers = {"location": "location"}

    def location(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the family's location predictor.

        Gaussian location is the response mean. In lognormal, generalized
        gamma and two-piece lognormal location forms, it is a location on
        the log-response scale. Check the family definition before treating
        location as a mean or median.

        Pass numeric column names and bound terms, or call ``location()``
        for an intercept-only predictor. ``intercept=False`` omits the
        intercept; ``link=`` overrides the default where supported. Families
        with a ``parametrisation`` option require its ``"location"`` form
        for this helper.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "location",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class ScalePredictor:
    """Typed helper for a family's scale predictor."""

    _predictor_helpers = {"scale": "scale"}

    def scale(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the family's scale predictor.

        Scale is the standard deviation for ``GaussianLS``, the coefficient
        of variation for ``GammaLS``, and the standard deviation of the log
        response for ``LogNormalLS``. Other families define their own scale
        parameter; it need not be a standard deviation.

        Pass numeric column names and bound terms, or call ``scale()`` for
        an intercept-only predictor. ``intercept=False`` omits its intercept;
        ``link=`` overrides the default where supported. The family's link
        and support determine the permitted scale values.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "scale",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class ThetaPredictor:
    """Typed helper for a family's theta predictor."""

    _predictor_helpers = {"theta": "theta"}

    def theta(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the negative-binomial size predictor.

        For NB2, variance is ``mean + mean**2 / theta``. Larger ``theta``
        means less overdispersion. The default link is log, and results and
        offsets use the name ``"theta"``.

        Pass numeric column names and bound terms, or call ``theta()`` for
        an intercept-only size predictor. ``intercept=False`` omits its
        intercept; ``link=`` overrides the default where supported.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "theta",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class ShapePredictor:
    """Typed helper for a family's shape predictor."""

    _predictor_helpers = {"shape": "shape"}

    def shape(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the family's shape predictor.

        For generalized Pareto this is the tail-shape parameter xi; for
        generalized gamma it is Prentice's Q. Their domains and default links
        differ, so the selected family owns those choices.

        Pass numeric column names and bound terms, or call ``shape()`` for
        an intercept-only predictor. ``intercept=False`` omits its intercept;
        a custom ``link`` must respect the family's parameter support.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "shape",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class TailPredictor:
    """Typed helper for a family's tail predictor."""

    _predictor_helpers = {"tail": "tail"}

    def tail(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the family's tail predictor (strictly positive, log link; larger is heavier).

        For ``GB2LSS`` this is Prentice's ``P`` (``tail = 0`` is the generalised gamma); for
        ``SHASHLSS`` ``1`` is normal, values above ``1`` are heavier and values below ``1`` are lighter.

        Pass numeric column names and bound terms, or call ``tail()`` for an
        intercept-only predictor. ``intercept=False`` omits its intercept; a custom
        ``link`` must respect the parameter's positive support.

        ``offset=`` accepts a column, row array, or list of sources, added on the
        link scale with fixed coefficient one. Arrays are copied; new-row
        predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for ``SuperGLM``
        can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "tail",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class SkewPredictor:
    """Typed helper for a family's skew predictor."""

    _predictor_helpers = {"skew": "skew"}

    def skew(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the family's asymmetry predictor.

        For ``TwoPieceNormalLSS`` and ``TwoPieceLogNormalLSS`` this is the epsilon parameter
        controlling the two piece widths (positive values widen the right piece on the response or
        log-response scale) rather than the standardised third moment. For ``SHASHLSS`` it is the
        lean between ``-1`` and ``1`` (``0`` symmetric, positive values lengthening the upper tail).

        Pass numeric column names and bound terms, or call ``skew()`` for an
        intercept-only predictor. ``intercept=False`` omits its intercept.
        The default link keeps values within the family's skew bounds;
        a custom ``link`` must respect that support.

        ``offset=`` accepts a column, row array, or list of sources, added
        on the link scale with fixed coefficient one. Arrays are copied;
        new-row predictions need replacements for their summed contribution.

        A ``{column: spec}`` mapping among the terms adds ``term(column, spec)``
        for each entry, in order, so a ``features`` dict written for
        ``SuperGLM`` can be passed as it is.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "skew",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class DfPredictor:
    """Typed helper for a degrees-of-freedom predictor."""

    _predictor_helpers = {"df": "df"}

    def df(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the degrees-of-freedom predictor (parameter name ``"df"``).

        Defaults to the shifted log link ``log(df - 1)``. Smaller values produce
        heavier tails and large values approach a normal distribution. Accepts
        the same term specifications, ``{column: spec}`` mappings, ``intercept``
        and ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "df",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class PowerPredictor:
    """Typed helper for a Box-Cox power predictor."""

    _predictor_helpers = {"power": "power"}

    def power(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the Box-Cox power predictor (parameter name ``"power"``).

        Defaults to the identity link. A power of 1 is symmetric, 0 is
        symmetric on the log scale, values below 1 lengthen the right tail and
        values above 1 lengthen the left tail. Accepts the same term
        specifications, ``{column: spec}`` mappings, ``intercept`` and
        ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "power",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class ZeroPredictor:
    """Typed helper for a hurdle's chance of a zero."""

    _predictor_helpers = {"zero": "zero"}

    def zero(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal["logit", "cloglog", "probit", "cauchit"] | Link | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for ``P(Y = 0)`` (parameter name ``"zero"``).

        Defaults to the logit link, where a positive effect increases the odds of a zero.
        Passing ``link="cloglog"`` selects :class:`ZeroCloglogLink`
        (``log(-log P(Y = 0))``), where a positive effect scales ``-log P(Y = 0)``
        upwards and lowers ``P(Y = 0)``; for Poisson counts this matches a log offset for
        observation period or exposure. Accepts the same term specifications,
        ``{column: spec}`` mappings, ``intercept`` and ``offset`` options as other
        predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "zero",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class ExtraZeroPredictor:
    """Typed helper for an inflated law's share of extra zeros."""

    _predictor_helpers = {"extra_zero": "extra_zero"}

    def extra_zero(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal["logit", "probit", "cloglog", "cauchit"] | Link | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for the extra-zero probability (parameter name ``"extra_zero"``).

        Defaults to the logit link, where a positive effect increases the odds of an extra
        zero. This models only the structural extra-zero share, not total ``P(Y = 0)``
        (the base distribution also contributes zeros). Calling ``family.extra_zero()``
        with no terms fits one constant share across all rows; adding covariates requires
        enough information to separate extra zeros from the base distribution's zeros.
        Accepts the same term specifications, ``{column: spec}`` mappings, ``intercept``
        and ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "extra_zero",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class MixturePredictors:
    """Typed predictor helpers for a two-group mixture's share, mean ratio and separate CVs."""

    _predictor_helpers = {
        "high_share": "high_share",
        "mean_ratio": "mean_ratio",
        "low_scale": "low_scale",
        "high_scale": "high_scale",
    }

    def high_share(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal["logit", "probit", "cloglog", "cauchit"] | Link | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for the larger group's probability (parameter name ``"high_share"``).

        Defaults to the logit link, where a positive effect increases the odds of belonging to
        the group with the larger mean. Accepts the same term specifications, ``{column: spec}``
        mappings, ``intercept`` and ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "high_share",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def mean_ratio(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for the ratio of group means (parameter name ``"mean_ratio"``).

        Models the larger group's mean divided by the smaller group's mean (strictly above 1),
        defaulting to the shifted log link ``log(value - 1)``. Accepts the same term
        specifications, ``{column: spec}`` mappings, ``intercept`` and ``offset`` options as
        other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "mean_ratio",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def low_scale(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for the smaller group's CV (parameter name ``"low_scale"``).

        Available when ``shared_scale=False``. Defaults to the shifted log link
        ``log(value - scale_floor)``. Accepts the same term specifications, ``{column: spec}``
        mappings, ``intercept`` and ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "low_scale",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def high_scale(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for the larger group's CV (parameter name ``"high_scale"``).

        Available when ``shared_scale=False``. Defaults to the shifted log link
        ``log(value - scale_floor)``. Accepts the same term specifications, ``{column: spec}``
        mappings, ``intercept`` and ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "high_scale",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )


class BetaPredictors:
    """Typed predictor helpers for ``BetaLSS`` precision and boundary-mass odds."""

    _predictor_helpers = {
        "precision": "precision",
        "zero_odds": "zero_odds",
        "one_odds": "one_odds",
    }

    def precision(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the precision predictor (parameter name ``"precision"``).

        Larger values narrow the spread on ``(0, 1)``, with variance
        ``mean * (1 - mean) / (1 + precision)``; defaults to the log link. Accepts the same
        term specifications, ``{column: spec}`` mappings, ``intercept`` and ``offset`` options
        as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "precision",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def zero_odds(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for exact-zero odds (parameter name ``"zero_odds"``).

        Models ``P(Y = 0) / P(0 < Y < 1)`` with a log link by default; requires
        ``BetaLSS(zeros=True)``. Accepts the same term specifications, ``{column: spec}``
        mappings, ``intercept`` and ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "zero_odds",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def one_odds(
        self,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare the predictor for exact-one odds (parameter name ``"one_odds"``).

        Models ``P(Y = 1) / P(0 < Y < 1)`` with a log link by default; requires
        ``BetaLSS(ones=True)``. Accepts the same term specifications, ``{column: spec}``
        mappings, ``intercept`` and ``offset`` options as other predictor helpers.
        """
        from superglm.distributional.binding import bind_predictor

        return bind_predictor(
            cast("DistributionalFamily", self),
            "one_odds",
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )
