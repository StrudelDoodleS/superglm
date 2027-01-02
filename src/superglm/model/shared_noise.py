"""Persisted shared-noise state that readers ask after a ``cluster=`` fit.

``SharedNoise`` holds the noise factors, equal clusters and covariances of a finished fit, and
answers three questions for any coefficient, contrast or design row: its error, its Student's t
degrees of freedom, and whether clusters can judge it at all. ``MeanFreedom``, ``Shares`` and
``Slope`` compute degrees of freedom for predicted means, and ``SettledAlone`` tracks directions
settled by one cluster.

Not here: pre-fit checks (``model.cluster_ops``), fit publication (``model.cluster_finish``), the
smoothing search (``model.cluster_search``), the fitted mode (``reml.cluster_mode``), cluster noise
and jackknife covariances (``reml.cluster_noise``), single-cluster level errors
(``reml.cluster_inside``), and the smoothing uncertainty allowance (``reml.cluster_allowance``).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg  # noqa: F401  Import before scipy.special for BLAS/LAPACK load order (test_import_compat.py).
import scipy.special
from numpy.typing import NDArray

from superglm._weight_units import covariance_exponent, solver_dispersion
from superglm.reml.cluster_noise import _SHARE_ROWS, MIN_CLUSTERS

if TYPE_CHECKING:
    from superglm.distributional.prediction_design import DesignRows


@dataclass(frozen=True)
class SettledAlone:
    """Coefficient directions over ``(public intercept, slopes)`` settled by a single cluster.

    Columns of ``null`` span those directions. A contrast ``t`` moves along them when
    ``|t @ null|`` is non-negligible relative to its column-standardised length
    ``size @ t^2 - 2 t_0 (t @ cross)``.
    """

    null: NDArray[np.float64]
    size: NDArray[np.float64]
    cross: NDArray[np.float64]

    @classmethod
    def of(cls, rows: NDArray, scale: NDArray, centre: NDArray, inside: NDArray) -> SettledAlone:
        """Build from ``LeftOut.alone``, ``Mode.scale`` and public column means ``centre``.

        Levels ``inside`` one cluster are left out, as the model judges those by its own spread.
        """
        null, own = (rows / scale).T, scale[1:] ** -2.0
        null[0] -= centre @ null[1:]
        null[inside] = 0.0
        size = np.concatenate([[1.0 + centre**2 @ own], own])
        return cls(null, size, np.concatenate([[0.0], centre * own]))

    def moves(self, contrasts: DesignRows) -> NDArray[np.bool_]:
        """Return whether each row of ``contrasts`` moves along a single-cluster direction."""
        from superglm.model.estimability_ops import PREDICTION_TOLERANCE

        first = contrasts @ np.eye(1, len(self.size))[0]
        along = np.sum((contrasts @ self.null) ** 2, axis=1)
        length = contrasts.squares() @ self.size - 2.0 * first * (contrasts @ self.cross)
        return along > PREDICTION_TOLERANCE**2 * length

    def judges(self, contrast, intercept: float = 0.0) -> bool:
        """Return whether clusters can judge ``contrast`` over coefficients plus ``intercept``."""
        whole = np.concatenate([[intercept], np.asarray(contrast, dtype=np.float64)])
        return not self.moves(design_row(whole))[0]

    @cached_property
    def moved(self) -> NDArray[np.bool_]:
        """Return whether each individual coefficient moves along a single-cluster direction."""
        from superglm.model.estimability_ops import PREDICTION_TOLERANCE

        return np.sum(self.null**2, axis=1) > PREDICTION_TOLERANCE**2 * self.size


@dataclass(frozen=True)
class Shares:
    """Each cluster's share of a predicted mean, and the equal-cluster count behind it.

    ``pull`` times a design row gives how far that row's mean would move if every row of a
    cluster moved by one (scaled by ``sqrt(alike) / cover`` for runs of overlapping labels,
    ``alike`` of which tell as much as one). Past ``_SHARE_ROWS`` clusters, the first
    ``_SHARE_ROWS`` rows of ``pull`` bin clusters, and ``squares`` holds the unbinned sum of outer
    products, less any trailing rows of ``pull`` (a root of it, kept beside near-copies).
    ``squares`` is ``None`` up to that many clusters.
    """

    pull: NDArray[np.float64]
    squares: NDArray[np.float64] | None
    alike: float
    # Whether cluster shares of a predicted mean sum to one (true when the predictor has an
    # intercept; false without an intercept, where shares are normalised by their sum).
    whole: bool = True

    def clusters(self, rows: DesignRows) -> NDArray[np.float64]:
        """Return the equal clusters behind the mean at each of ``rows``.

        For unscaled shares ``s`` summing to one, takes the largest of ``1 / sum s^2`` (from
        ``pull`` directly up to ``_SHARE_ROWS`` clusters, else from its trailing rows and
        ``squares``),
        ``sum |s| / sum s^2`` (right when one cluster leads; Kish, *Survey Sampling*, 1965), and
        Satterthwaite's ``(sum s^2)^2 / sum s^4`` (right when several factors or extrapolation
        produce shares of both signs), divided by ``alike``. Without an intercept
        (``whole=False``), shares are normalised by their sum before evaluating those counts. When
        shares of opposite sign cancel in a binned row of ``pull``, the ratio of binned to
        unbinned squared sums marks down the two binned counts so an interval can only widen. A
        row that no cluster moves (such as zero without an intercept) has infinitely many.
        """
        moved, root = np.split(rows @ self.pull.T, [_SHARE_ROWS], axis=1)
        share = np.abs(moved)
        whole = 1.0 if self.whole else np.abs(np.sum(moved, axis=1)) / np.sqrt(self.alike)
        total, fourth = np.sum(share**2, axis=1), np.sum(share**4, axis=1)
        exact = total
        if self.squares is not None:
            exact = np.sum(root**2, axis=1) + rows.quadratic_forms(self.squares)
        # Shares of both signs may cancel in a row of ``pull`` that bins several clusters.
        with np.errstate(divide="ignore", invalid="ignore"):
            kept = np.minimum(total / exact, 1.0)
            counts = (
                whole**2 / exact,
                kept * whole * np.sum(share, axis=1) / (np.sqrt(self.alike) * total),
                kept * total**2 / (self.alike * fourth),
            )
        found = np.fmax.reduce(counts)  # The binned counts are NaN where every bin cancels.
        return np.where(exact > 0.0, found, np.inf)


@dataclass(frozen=True)
class Slope:
    """Curve or numeric term as read for predicted-mean degrees of freedom.

    ``average`` holds the mean of columns ``at`` in one row (one row per level for a
    ``basis="fs"`` factor smooth), and ``freedom`` holds the degrees of freedom behind each
    column. ``blank`` is the column index of the term's blank-row level, if it has one.
    """

    at: slice
    average: NDArray[np.float64]
    freedom: NDArray[np.float64]
    blank: int | None = None

    def moved(self, rows: DesignRows) -> NDArray[np.float64]:
        """Return how far each row's columns in ``at`` lie from their reference average.

        Uses the row's own level average for a factor smooth, and returns zeros where a row is off
        the curve (where it leaves the term out, or where its value is blank).
        """
        own = np.asarray(rows.part(self.at))
        if len(self.average) == 1:
            away = own - self.average
        else:
            held = np.any(own.reshape(len(own), *self.average.shape) != 0.0, axis=2)
            away = own - (held[:, :, None] * self.average).reshape(own.shape)
        if self.blank is not None:
            away[np.asarray(rows.part(slice(self.blank, self.blank + 1)))[:, 0] != 0.0] = 0.0
        return away


@dataclass(frozen=True)
class MeanFreedom:
    """Student's t degrees of freedom behind a predicted mean, read from its design row.

    Counts clusters with every curve and numeric term in ``slopes`` held at its average (a factor
    smooth at its own level's row average), and factor levels, two-valued columns and random
    effect levels at the row's own values. ``centre`` is ``(1, average of every column)``.
    """

    shares: Shares
    slopes: tuple[Slope, ...]
    centre: NDArray[np.float64]

    def clusters(self, rows: DesignRows) -> NDArray[np.float64]:
        """Return the equal clusters behind the mean at each design row, ``slopes`` aside."""
        return self.shares.clusters(self._averaged(rows)[0])

    def of(self, rows: DesignRows, errors: NDArray, apart: tuple | None = None) -> NDArray:
        """Return the degrees of freedom of the mean at each design row, given its covariance.

        Away from its average each slope adds its variance with its own degrees of freedom by
        Satterthwaite's approximation (*Biometrics Bulletin* 2, 1946), up to what the levels allow.
        Where a slope's columns differ in degrees of freedom (such as ``Piecewise`` knots), each
        column's reciprocal degrees of freedom is weighted by its absolute share of that variance.
        ``apart`` is as in ``SharedNoise``.
        """
        averaged, moved = self._averaged(rows)
        level = freedom_of(self.shares.clusters(averaged))
        if apart is not None:  # Each near-copy's own variance would drown the other slopes'.
            errors, *swap = apart
            away = rows.plus(averaged.columns, 0.0).minus(averaged).onto(*swap)
            averaged, moved = averaged.onto(*swap), [np.array(away.part(s.at)) for s in self.slopes]
        found = np.maximum(averaged.quadratic_forms(errors), 0.0)
        below = found**2 / level
        for slope, away in zip(self.slopes, moved, strict=True):
            each = (away @ errors[slope.at, slope.at]) * away
            part, size = np.sum(each, axis=1), np.sum(np.abs(each), axis=1)
            share = np.divide(
                np.abs(each) @ (1.0 / slope.freedom), size, out=size, where=size > 0.0
            )
            found, below = found + part, below + part**2 * share
        return np.minimum(level, np.divide(found**2, below, out=np.array(level), where=below > 0.0))

    def _averaged(self, rows: DesignRows) -> tuple[DesignRows, list[NDArray]]:
        """Return ``rows`` with ``slopes`` at their averages, and how far each was from its own."""
        moved = [slope.moved(rows) for slope in self.slopes]
        if moved:
            columns = np.concatenate([np.arange(s.at.start, s.at.stop) for s in self.slopes])
            rows = rows.plus(columns, -np.hstack(moved))
        return rows, moved


def freedom_of(clusters: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return Student's t df from equal-cluster counts: count minus one, at least one.

    Two clusters of unequal size have fewer than two equal clusters yet still leave 1 df.
    """
    return np.maximum(clusters, MIN_CLUSTERS) - 1.0


def root_at(root: NDArray[np.float64], columns) -> NDArray[np.float64] | None:
    """Return ``root`` at ``columns``, or ``None`` where it leaves one of them out (all zeros)."""
    found = root[columns]
    return found if np.all(np.any(found, axis=1)) else None


@dataclass(frozen=True)
class SharedNoise:
    """Persisted shared-noise results for a ``cluster=`` fit, in physical covariance units.

    ``owned`` maps each group name to its smoothing component names. ``factors`` and ``carried``
    map each component to its measured noise factor and equal-cluster count; ``priors`` holds
    the combined noise factor of each estimated component of a ``fit_reml`` fit.
    ``errors`` is the covariance of ``(public intercept, slopes)`` for standard errors and
    confidence bands; ``tests`` omits the smoothing-estimation allowance for curve tests;
    ``scatter`` is the data-noise part without smoothing penalties (null variance for closed
    curves).

    ``clusters`` gives equal clusters per entry of ``(intercept, slopes)`` (index 0 is the
    overall mean), infinite for a curve spanned by other columns and for a random effect or factor
    smooth level inside one cluster (whose error comes from the model or the term's other levels).
    ``means`` computes degrees of freedom for predicted means, including the printed intercept.
    ``alone`` holds directions settled by one cluster (or one run under ``horizon=``), and
    ``silent`` flags coefficients moving along them whose standard errors are withheld. Beside
    near-copies, ``root @ root.T`` is ``tests[1:, 1:]`` with the small variances that ``tests``
    rounds away, its rows zero at solved-out and single-cluster levels; otherwise ``None``.
    ``apart`` holds ``(covariance, columns, loadings)`` there: with ``rows @ loadings`` in place of
    their ``columns``, design rows have their variance under ``covariance``, where neither the
    near-copies' large variances in ``errors`` nor the distance from zero must cancel. It is
    ``None`` where a near-copy is the intercept, another predictor's or a single-cluster level.
    """

    column: Hashable
    horizon: int | None
    labels: int
    owned: dict[str, tuple[str, ...]]
    factors: dict[str, float]
    carried: dict[str, float]
    priors: dict[str, float]
    errors: NDArray[np.float64]
    tests: NDArray[np.float64]
    scatter: NDArray[np.float64]
    clusters: NDArray[np.float64]
    means: MeanFreedom
    silent: NDArray[np.bool_]
    alone: SettledAlone
    steps: int = 0
    root: NDArray[np.float64] | None = None
    apart: tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.float64]] | None = None

    def noise_of(self, group: str) -> tuple[float, float, float] | None:
        """Return ``(min_factor, max_factor, min_equal_clusters)`` across ``group``'s components.

        Returns ``None`` when no cluster judges any smoothing parameter of ``group``.
        """
        mine = [name for name in self.owned.get(group, ()) if self.carried[name] > 0.0]
        if not mine:
            return None
        found = [self.factors[name] for name in mine]
        return min(found), max(found), min(self.carried[name] for name in mine)

    def freedom(self, at: NDArray[np.intp] | int) -> float:
        """Return degrees of freedom for coefficients ``at`` of ``(intercept, slopes)``.

        Takes the fewest equal clusters behind those coefficients, minus one, and at least one.
        """
        return float(np.min(self.each_freedom(at), initial=np.inf))

    def each_freedom(self, at: NDArray[np.intp] | int) -> NDArray[np.float64]:
        """Return Student's t df for each coefficient ``at`` of ``(intercept, slopes)``."""
        return freedom_of(np.atleast_1d(self.clusters[at]))

    def level_freedom(self, at: slice, levels: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return degrees of freedom of the mean at each row of ``levels`` on columns ``at``."""
        return freedom_of(self.means.shares.clusters(level_rows(self.means.centre, at, levels)))

    def mean_freedom(self, slopes: NDArray[np.float64]) -> float:
        """Return the degrees of freedom of the mean at one design row, given its ``slopes``."""
        return float(self.means.of(design_row(np.append(1.0, slopes)), self.errors, self.apart)[0])

    def reach(self, rows: DesignRows, alpha: float) -> NDArray[np.float64]:
        """Return two-sided Student's t quantiles at level ``1 - alpha`` for each row's mean."""
        return scipy.special.stdtrit(self.means.of(rows, self.errors, self.apart), 1 - 0.5 * alpha)

    def unjudged(self, rows: DesignRows) -> NDArray[np.bool_]:
        """Return whether each design row or contrast moves along a single-cluster direction.

        Under ``horizon=``, this checks directions settled by a single run of consecutive labels.
        """
        return self.alone.moves(rows)

    def judges(self, contrast, intercept: float = 0.0) -> bool:
        """Return whether clusters can judge ``contrast`` over coefficients plus ``intercept``."""
        return self.alone.judges(contrast, intercept)

    def unscaled(self, result) -> NDArray[np.float64]:
        """Divide ``errors`` by the fit's dispersion in solver objective units.

        Matches the unscaled inverse format stored by ``state_ops``.
        """
        return _unscaled(self.errors, result)


def design_row(values: NDArray[np.float64]) -> DesignRows:
    """Wrap ``values`` over ``(intercept, slopes)`` as a single-row ``DesignRows``."""
    from superglm.distributional.prediction_design import DesignRows

    return DesignRows(values[None], np.arange(len(values)), (), len(values))


def level_rows(centre: NDArray, at: slice, own: NDArray | None = None) -> DesignRows:
    """Return the design row of the mean at each level of a factor, with all else at its average.

    ``own`` holds each level's entries in the factor's columns ``at`` of ``(intercept, slopes)``; it
    is ``None`` where every level has one column. ``centre`` is ``(1, average of every column)``.
    """
    from superglm.distributional.prediction_design import DesignRows

    mine, width = np.arange(at.start, at.stop), len(centre)
    count, others = len(mine) if own is None else len(own), np.delete(np.arange(width), mine)
    rest = np.tile(centre[others], (count, 1))
    if own is None:
        return DesignRows(rest, others, (mine,), width)
    return DesignRows(np.hstack([rest, own]), np.append(others, mine), (), width)


def _unscaled(covariance: NDArray[np.float64], result) -> NDArray[np.float64]:
    scale, exponent = float(solver_dispersion(result)), int(covariance_exponent(result))
    found = covariance / scale if scale > 0.0 else np.zeros_like(covariance)
    return np.ldexp(found, -exponent) if exponent else found
