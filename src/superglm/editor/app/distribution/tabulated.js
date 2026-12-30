// @ts-check
/**
 * A family's law read from the table the server sends (`editor/lss/laws.py`), for the families
 * the browser has no closed-form maths for, and a count law read from its count table.
 *
 * Method. The table is a monotone cubic Hermite interpolant of the inverse cdf in the
 * coordinates u = logit p' and T, the axis coordinate of the quantile: log10 of it on a "log10"
 * axis, the quantile itself on a "linear" one. p' is the chance below an amount within the law
 * above an atom at zero, p = zero + (1 - zero) p'. The knot slopes dT/du arrive already limited
 * to Fritsch and Carlson's monotone region (Fritsch and Carlson, *Monotone piecewise cubic
 * interpolation*, SIAM J. Numer. Anal. 17(2), 1980), so every piece rises and this module
 * evaluates exactly the interpolant the server checked: `hermite` in laws.py. This is HINV
 * (Hörmann and Leydold, *Continuous random variate generation by fast numerical inversion*,
 * ACM TOMACS 13(4), 2003) read in both directions.
 *  - `quantile` finds the interval of u by binary search and evaluates the cubic there.
 *  - `cdf`, `sf` and `log10Density` invert it: a binary search on T finds the interval, then
 *    Newton's method on the cubic in the interval's fraction s, kept inside a bracket that every
 *    step narrows, takes a bisection step whenever Newton would leave the bracket, and stops when
 *    a step is below STEP_TOLERANCE or after MAX_STEPS steps. A rising cubic has one root in its
 *    bracket, so the iteration converges from any start.
 *  - `log10Density` is log10((1 - zero) p'(1 - p') / T'(u)), the density of the axis coordinate:
 *    the derivative of the interpolated cdf, so a drawn curve and its chances come from one
 *    interpolant.
 * Past the first and last knots the table is extended by straight lines in u with the end
 * slopes, so the cdf and sf stay monotone and sum to one there.
 *
 * Accuracy. The server checks every interval to TOLERANCE (1e-4) in the quantile's relative error
 * and in the error in u, which is the relative error of min(p', 1 - p');
 * tests/editor_frontend/tabulated_law.test.js holds every family to twice that against its own
 * quantile and cdf, inside the knots. The table spans u in [-U_LIMIT, U_LIMIT], one in a million
 * either way; a chance beyond is printed as a floor text whatever its value.
 *
 * Domain, and what throws. `tabulatedLaw` throws a RangeError for a table with fewer than two
 * knots (an empty table is a row the server could not tabulate), for unequal lists, or for an
 * atom outside [0, 1). `quantile` takes p of the whole law strictly between 0 and 1 and gives 0
 * for p at or below the atom. Above an atom p' can lie past the knots where p does not: the median
 * of the positive part of a law that is zero but for one in a million is at p = 1 - 5e-7. There it
 * follows the straight line `cdf` and `sf` follow. The views take a typed percentile only from
 * TABLE_PROBABILITY_MIN to 1 minus it, so the one typed percentile read past the knots lies within
 * TABLE_PROBABILITY_MIN (1 - zero) above the atom. `cdf`, `sf` and `log10Density` throw a
 * RangeError for a NaN argument.
 */

import { fromAxis, toAxis } from "../chart/amount_axis.js";

/** @typedef {import('./families.js').Law} Law */
/**
 * @typedef {object} LawTable
 * @property {number} zero the chance of exactly zero; 0 on a linear axis unless the law is a share
 * @property {number} [one] the chance of exactly 1, for a share that can be 1
 * @property {number | "infinite" | null} mean
 * @property {number[]} u knots in logit p'
 * @property {number[]} t the axis coordinate of the quantile at each knot
 * @property {number[]} slope dT/du at each knot, after the monotone limit
 */
/** @typedef {{pmf: number[], sf: number[]}} CountTable  P(Y = k) and P(Y >= k) to COUNT_REACH */
/**
 * @typedef {object} CountLaw
 * @property {number} mean
 * @property {(k: number) => number} pmf P(Y = k); 0 past COUNT_REACH
 * @property {(k: number) => number} sf P(Y >= k); 0 past COUNT_REACH
 */

/** A percentile typed for a tabulated law is read from this to 1 minus this, its knots' reach. */
export const TABLE_PROBABILITY_MIN = 1e-6;
/** The largest count a count table holds. */
export const COUNT_REACH = 13;
/** Newton's method stops at a step in the interval's fraction below this... */
const STEP_TOLERANCE = 1e-13;
/** ...or after this many steps. */
const MAX_STEPS = 40;

/** @param {string} what @param {unknown} got @param {string} rule @returns {never} */
function refuse(what, got, rule) {
  const shown = JSON.stringify(got, (_, v) =>
    typeof v === "number" && !Number.isFinite(v) ? String(v) : v
  );
  throw new RangeError(`tabulatedLaw: ${what} must be ${rule}, got ${shown}`);
}

/** @param {number} value @param {string} what */
function requireNumber(value, what) {
  if (Number.isNaN(value)) refuse(what, value, "a number");
}

/**
 * A moment as a number: Infinity where the law has an infinite one, NaN where it is not known.
 * @param {number | "infinite" | null | undefined} value
 */
export const momentOf = (value) =>
  value === "infinite" ? Infinity : typeof value === "number" ? value : Number.NaN;

/** @param {number} u */
const expit = (u) => 1 / (1 + Math.exp(-u));

/** ln(1 + e^x) without overflow. @param {number} x */
const softplus = (x) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));

/**
 * The index i of the interval [xs[i], xs[i + 1]] holding x, for xs[0] <= x <= xs[n - 1].
 * @param {readonly number[]} xs @param {number} x
 */
function intervalOf(xs, x) {
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  return lo;
}

/**
 * A law read from its table.
 * @param {LawTable} table
 * @param {"log10" | "linear"} scale the axis the table's T is on
 * @returns {Law}
 */
export function tabulatedLaw(table, scale) {
  if (scale !== "log10" && scale !== "linear") refuse("scale", scale, '"log10" or "linear"');
  const { zero, u, t, slope: d } = table;
  const n = u.length;
  if (!(n >= 2)) refuse("the table", n, "two or more knots");
  if (t.length !== n || d.length !== n) {
    refuse("the table's t and slope", [t.length, d.length], `${n} long, as u is`);
  }
  if (!(zero >= 0 && zero < 1)) refuse("zero", zero, "in [0, 1)");
  const one = table.one ?? 0;
  if (!(one >= 0 && zero + one < 1)) refuse("one", one, "in [0, 1 - zero)");
  const axis = { scale };
  const positive = 1 - zero - one;
  // A bounded or positive law places no probability below 0, or above 1 when capped at 1.
  /** @param {number} y */
  const underneath = (y) => (scale === "log10" || zero > 0) && y < 0;
  /** @param {number} y */
  const onTop = (y) => one > 0 && y >= 1;
  const last = n - 1;
  const log10Positive = Math.log10(positive);

  /** The cubic on interval i at fraction s, as laws.py's `hermite` evaluates it. */
  const cubic = (/** @type {number} */ i, /** @type {number} */ s) => {
    const h = u[i + 1] - u[i];
    const r = 1 - s;
    return (
      (1 + 2 * s) * r * r * t[i] +
      s * r * r * h * d[i] +
      s * s * (3 - 2 * s) * t[i + 1] -
      s * s * r * h * d[i + 1]
    );
  };
  /** dT/ds of the cubic on interval i at fraction s. */
  const cubicSlope = (/** @type {number} */ i, /** @type {number} */ s) => {
    const h = u[i + 1] - u[i];
    const r = 1 - s;
    const ends = r * (1 - 3 * s) * d[i] + s * (3 * s - 2) * d[i + 1];
    return 6 * s * r * (t[i + 1] - t[i]) + h * ends;
  };

  /**
   * The fraction s in [0, 1] where the cubic on interval i reaches x.
   * @param {number} i @param {number} x
   */
  function solve(i, x) {
    let lo = 0;
    let hi = 1;
    let s = (x - t[i]) / (t[i + 1] - t[i]);
    for (let step = 0; step < MAX_STEPS; step++) {
      const miss = cubic(i, s) - x;
      if (miss === 0) break;
      if (miss < 0) lo = s;
      else hi = s;
      let next = s - miss / cubicSlope(i, s);
      if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
      const moved = Math.abs(next - s);
      s = next;
      if (moved < STEP_TOLERANCE) break;
    }
    return s;
  }

  /**
   * u where the interpolant reaches the axis coordinate x, and dT/du there.
   * @param {number} x
   * @returns {[number, number]}
   */
  function invert(x) {
    if (x <= t[0]) return [u[0] + (x - t[0]) / d[0], d[0]];
    if (x >= t[last]) return [u[last] + (x - t[last]) / d[last], d[last]];
    const i = intervalOf(t, x);
    const s = solve(i, x);
    const h = u[i + 1] - u[i];
    return [u[i] + s * h, cubicSlope(i, s) / h];
  }

  /** @param {number} p */
  function quantile(p) {
    if (!(p > 0 && p < 1)) refuse("p", p, "strictly between 0 and 1");
    if (p <= zero) return 0;
    const above = (p - zero) / positive;
    if (one > 0 && !(above < 1)) return 1;
    const x = Math.log(above) - Math.log1p(-above);
    if (x <= u[0]) return fromAxis(axis, t[0] + (x - u[0]) * d[0]);
    if (x >= u[last]) return Math.min(fromAxis(axis, t[last] + (x - u[last]) * d[last]), one > 0 ? 1 : Infinity);
    const i = intervalOf(u, x);
    return fromAxis(axis, cubic(i, (x - u[i]) / (u[i + 1] - u[i])));
  }

  /**
   * log10 of the axis coordinate's density at u = x, where dT/du = dt.
   * @param {number} x @param {number} dt
   */
  const log10DensityAt = (x, dt) =>
    log10Positive - (softplus(x) + softplus(-x)) / Math.LN10 - Math.log10(dt);

  /** The knot amount of highest density of Y; 0 where it is the lowest knot of a log10 axis. */
  function knotMode() {
    let best = 0;
    let bestValue = -Infinity;
    for (let k = 0; k < n; k++) {
      // On log10 the density of Y is that of T divided by y ln 10.
      const value = log10DensityAt(u[k], d[k]) - (scale === "log10" ? t[k] : 0);
      if (value > bestValue) {
        best = k;
        bestValue = value;
      }
    }
    return scale === "log10" && best === 0 ? 0 : fromAxis(axis, t[best]);
  }

  /** @type {number | undefined} */
  let modeValue;
  return {
    mean: momentOf(table.mean),
    zero,
    ...(one > 0 ? { one } : {}),
    median: quantile(0.5),
    get mode() {
      if (modeValue === undefined) modeValue = zero >= 0.5 ? 0 : knotMode();
      return modeValue;
    },
    cdf(y) {
      requireNumber(y, "y");
      if (underneath(y)) return 0;
      if (onTop(y)) return 1;
      return zero + positive * expit(invert(toAxis(axis, y))[0]);
    },
    sf(y) {
      requireNumber(y, "y");
      if (underneath(y)) return 1;
      if (onTop(y)) return 0;
      return one + positive * expit(-invert(toAxis(axis, y))[0]);
    },
    quantile,
    log10Density(l) {
      requireNumber(l, "l");
      if (!Number.isFinite(l)) return -Infinity;
      return log10DensityAt(...invert(l));
    },
  };
}

/**
 * A count law read from its count table.
 * @param {CountTable} table
 * @param {number | "infinite" | null} mean the law's mean as the payload sends it
 * @returns {CountLaw}
 */
export function tabulatedCountLaw(table, mean) {
  const { pmf, sf } = table;
  if (pmf.length !== COUNT_REACH + 1 || sf.length !== COUNT_REACH + 1) {
    const got = `${pmf.length} and ${sf.length}`;
    const rule = `must hold counts 0 to ${COUNT_REACH}`;
    throw new RangeError(`tabulatedCountLaw: the table ${rule}, got ${got}`);
  }
  /** @param {number} k */
  const requireCount = (k) => {
    if (Number.isNaN(k)) throw new RangeError("tabulatedCountLaw: k must be a number, got NaN");
  };
  return {
    mean: momentOf(mean),
    pmf(k) {
      requireCount(k);
      return Number.isInteger(k) && k >= 0 && k <= COUNT_REACH ? pmf[k] : 0;
    },
    sf(k) {
      requireCount(k);
      if (k <= 0) return 1;
      const at = Math.ceil(k);
      return at <= COUNT_REACH ? sf[at] : 0;
    },
  };
}
