// @ts-check
/**
 * The spliced law of one row, rebuilt in the browser from its pieces' link-scale predictors: a
 * body below the threshold u, and above it u plus a generalized Pareto excess, reached with the
 * chance q. Explain and the distribution panel draw it, and Explain's layer column reads it.
 *
 *  - split: q comes from the exceedance model, and the body below u is the body's law truncated
 *    at u and weighted by 1 - q, so its density is (1 - q) f(y) / F(u).
 *  - layer: q is the body's own chance above u, S(u), and the body below u is the body's law
 *    itself, f(y), never rescaled.
 *
 * Sources
 *  - Reynkens, Verbelen, Beirlant & Antonio (2017), "Modelling censored losses using splicing: a
 *    global fit strategy with mixed Erlang and extreme value distributions", Insurance: Mathematics
 *    and Economics 77, 65-77 (arXiv:1608.01566): section 2.1 for the spliced density and
 *    distribution function, section 5.1, eq. 7, for a layer as the integral of the survival
 *    function, split at the threshold.
 *  - Coles (2001), An Introduction to Statistical Modeling of Extreme Values, chapter 4: the
 *    generalized Pareto survival (1 + xi x / sigma)^(-1 / xi), its quantile and its mean excess
 *    sigma / (1 - xi).
 *  - Partial moments E[Y 1(lo < Y <= hi)] and log windows of the body (Loss Models, appendix A):
 *    `logPartialMoment` and `logWindow` in families.js, exact at every CV.
 *  - Davis & Rabinowitz (1984), Methods of Numerical Integration, 2nd ed., section 2.7: Gauss-
 *    Legendre quadrature, its nodes the roots of P_n found by Newton's method on the three-term
 *    recurrence from cos(pi (i - 1/4) / (n + 1/2)).
 * The library's `superglm.Splice` is the reference these are tested against
 * (tests/editor_frontend/fixtures/splice_laws.json, written by
 * tests/test_editor_distribution_fixtures.py).
 *
 * Log probability. The body's normalisation F(u), its windows and partial moments, the density's
 * weight (1 - q) / F(u) and the level a body quantile solves for stay logarithms until a value is
 * formed, so a threshold far in the body's lower tail, where F(u) is below the smallest float64,
 * keeps a finite law.
 *
 * Accuracy. Each value is a few units of roundoff times its condition number, as the body laws
 * of families.js are. Three of them are differences of two rounded quantities: every value below
 * u in the split method subtracts ln F(u) from a log of its own; a layer's ramp
 * E[(Y - a) 1(a < Y <= b)] is a partial moment less a times a window; and P(y < Y <= u) is
 * F(u) - F(y). Each log carries up to LOG_ROUNDINGS roundings of terms no larger than itself
 * (math.js's log tails are within 25 u (1 + |ln tail|)), so such a difference loses that many
 * units of roundoff times its terms over its own size. Where that exceeds LOSS_TOLERANCE, the
 * value is integrated from the density instead, in tau = ln(anchor / y) by Gauss-Legendre on
 * panels, from the body's `logMassBelow`, whose drop in log mass from the anchor is formed
 * without either log. In the split method, when ln F(u) itself is too large to subtract, the
 * anchor is u and every value below u is read from that frame: the law conditioned on Y <= u in
 * tau = ln(u / y), near u the distance (u - y) / u, normalised by its own integral (the join
 * frame). Neither path runs on an ordinary row's density, cdf, sf, quantile or wide layer.
 *
 * Domain, and what throws. `splicedLaw` throws a RangeError for a threshold that is not a positive
 * finite number, a method other than "split" or "layer", a split law without a drawn chance, a
 * layer law given one, a body with no mass at or below u, and whatever `lawOf` and `gpdLaw`
 * refuse. `quantile` takes p in [PROBABILITY_MIN, 1 - PROBABILITY_MIN] and returns an amount in
 * [0, u] below the cut; `layer` takes finite a <= b.
 */

import { PROBABILITY_MIN, lawOf } from "./families.js";
import { normCdf, normSf } from "./math.js";

/** @typedef {import("./families.js").Law} Law */
/** @typedef {import("./families.js").LinkSpec} LinkSpec */
/** @typedef {import("./families.js").MassFrame} MassFrame */

/**
 * A binomial link as the browser inverts it: the links a binomial SuperGLM fits under.
 * @typedef {{kind: "logit"} | {kind: "probit"} | {kind: "cloglog"} | {kind: "cauchit"} |
 *   {kind: "log"} | {kind: "identity"} | {kind: "sqrt"} | {kind: "inverse"} |
 *   {kind: "inverse_squared"} | {kind: "power", power: number} |
 *   {kind: "negative_binomial", theta: number}} BinomialLink
 */

/**
 * The chance above the threshold, q, and the chance at or below it, 1 - q, each formed at the
 * row's predictor; or why the row is not drawn.
 * @typedef {{kind: "drawn", q: number, mass: number} | {kind: "not_drawn", reason: string}}
 *   ExceedanceChance
 */

/**
 * The generalized Pareto law of an excess X over the threshold.
 * @typedef {object} GpdLaw
 * @property {number} scale sigma
 * @property {number} shape xi, the float the library represents: strictly inside the walls
 * @property {number} decay 1 - xi of that float
 * @property {number} mean sigma / (1 - xi)
 * @property {(x: number) => number} logSf ln P(X > x)
 * @property {(x: number) => number} logDensity ln g(x); -Infinity below 0
 * @property {(d: number) => number} excessAt the x with ln P(X > x) = -d, d >= 0
 * @property {(a: number, b: number) => number} layer E[min(max(X - a, 0), b - a)], 0 <= a <= b
 */

/**
 * @typedef {object} SplicedParts
 * @property {number} u the threshold
 * @property {"split" | "layer"} method
 * @property {{family: "gamma" | "lognormal_mean", eta: readonly number[],
 *   links: readonly LinkSpec[]}} body the body's predictors [mean, CV] and links
 * @property {{eta: readonly number[], links: readonly LinkSpec[]}} tail the tail's predictors
 *   [scale, shape] and links
 * @property {ExceedanceChance | null} [q] the split method's chance above u, from
 *   `exceedanceChance`; null or absent in the layer method
 */

/**
 * A spliced law: a `Law`, with the threshold, the chance above it and the layer.
 * @typedef {Law & {
 *   threshold: number,
 *   above: number,
 *   density: (y: number) => number,
 *   layer: (a: number, b: number) => number,
 * }} SplicedLaw
 */

/** Not drawn: the exceedance link is one the browser does not invert. */
export const LINK_NOT_DRAWN = "The chance of passing the threshold uses a link this page does not draw.";
/** Not drawn: the link has no mean at the row's predictor. */
export const CHANCE_NOT_DRAWN =
  "This row's predictor lies outside the range its link turns into a chance of passing the threshold.";

const LN_LN10 = Math.log(Math.LN10);
// A binomial mean under a link other than logit, probit or cloglog is clipped to
// [BINOMIAL_MEAN_FLOOR, 1 - BINOMIAL_MEAN_FLOOR].
const BINOMIAL_MEAN_FLOOR = 1e-7;
// The cauchit predictor's band: the link at a chance of 1e-15, |-1 / tan(pi 1e-15)|.
const CAUCHIT_ETA_MAX = Math.abs(-1 / Math.tan(Math.PI * 1e-15));
// The square-root predictor's band: half the square root of the largest float64.
const SQRT_ETA_MAX = 0.5 * Math.sqrt(Number.MAX_VALUE);
// The negative binomial link's predictor band, its `clip_eta`.
const NEGATIVE_BINOMIAL_BAND = /** @type {[number, number]} */ ([-30, -1e-10]);
// Newton on a log tail of the body stops once a step moves ln y by at most this, or once steps
// below 1e-6 stop shrinking at the rounding floor of the tail itself.
const NEWTON_STEP = 4 * Number.EPSILON;
const NEWTON_FLOOR = 1e-6;
const NEWTON_ITERATIONS = 200;
// A difference of two rounded logs is off by up to LOG_ROUNDINGS units of roundoff times their
// sizes; one that loses more than LOSS_TOLERANCE of its value is integrated instead.
const LOG_ROUNDINGS = 32;
const UNIT_ROUNDOFF = Number.EPSILON / 2;
const LOSS_TOLERANCE = 2 ** -36;
// Quadrature panels double in width away from the peak until the integrand has fallen this far
// in log below the largest value it reached, at most PANELS_MAX a side.
const PANEL_STOP = 64;
const PANELS_MAX = 64;
const GAUSS_NODES = 20;

/** @param {string} what @param {unknown} got @param {string} rule @returns {never} */
function refuse(what, got, rule) {
  const shown = JSON.stringify(got, (_, v) =>
    typeof v === "number" && !Number.isFinite(v) ? String(v) : v
  );
  throw new RangeError(`splice: ${what} must be ${rule}, got ${shown}`);
}

/** @param {number} value @param {string} what */
function requireNumber(value, what) {
  if (Number.isNaN(value)) refuse(what, value, "a number");
}

/** @param {number} a @param {number} b */
function requireLayer(a, b) {
  if (!(Number.isFinite(a) && Number.isFinite(b) && b >= a)) {
    refuse("the layer [a, b]", [a, b], "finite, with a <= b");
  }
}

/** @param {number} p */
function requireQuantileLevel(p) {
  if (!(p >= PROBABILITY_MIN && p <= 1 - PROBABILITY_MIN)) {
    refuse("p", p, `in [${PROBABILITY_MIN}, 1 - ${PROBABILITY_MIN}]`);
  }
}

/** The logistic function 1 / (1 + exp(-eta)), its small tail kept. @param {number} eta */
function expit(eta) {
  if (eta >= 0) return 1 / (1 + Math.exp(-eta));
  const e = Math.exp(eta);
  return e / (1 + e);
}

/** ln(1 + z) / z, 1 at z = 0. @param {number} z */
const log1pOver = (z) => (z === 0 ? 1 : Math.log1p(z) / z);
/** (exp(t) - 1) / t, 1 at t = 0. @param {number} t */
const exprel = (t) => (t === 0 ? 1 : Math.expm1(t) / t);
/** (1 - exp(-k)) / k, 1 at k = 0. @param {number} k */
const decayRatio = (k) => (k === 0 ? 1 : -Math.expm1(-k) / k);

/**
 * The float64 next to x, upward or downward: the library's `np.nextafter`.
 * @param {number} x finite @param {boolean} up
 */
function nextFloat(x, up) {
  if (x === 0) return up ? Number.MIN_VALUE : -Number.MIN_VALUE;
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  view.setBigInt64(0, view.getBigInt64(0) + ((x > 0) === up ? 1n : -1n));
  return view.getFloat64(0);
}

/**
 * [P_n(x), P_n'(x)] by the recurrence (k + 1) P_{k+1} = (2k + 1) x P_k - k P_{k-1}.
 * @param {number} n @param {number} x
 */
function legendre(n, x) {
  let previous = 1;
  let value = x;
  for (let k = 1; k < n; k++) {
    const next = ((2 * k + 1) * x * value - k * previous) / (k + 1);
    previous = value;
    value = next;
  }
  return [value, (n * (x * value - previous)) / (x * x - 1)];
}

/**
 * The i-th root of P_n and its Gauss-Legendre weight 2 / ((1 - x^2) P_n'(x)^2), by Newton's
 * method from cos(pi (i - 1/4) / (n + 1/2)).
 * @param {number} n @param {number} i 1 to n
 * @returns {[number, number]}
 */
function legendreNode(n, i) {
  let x = Math.cos((Math.PI * (i - 0.25)) / (n + 0.5));
  let [value, slope] = legendre(n, x);
  for (let iteration = 0; iteration < NEWTON_ITERATIONS; iteration++) {
    const step = value / slope;
    x -= step;
    [value, slope] = legendre(n, x);
    if (Math.abs(step) <= NEWTON_STEP) break;
  }
  return [x, 2 / ((1 - x * x) * slope * slope)];
}

/** Gauss-Legendre nodes and weights on [-1, 1]. */
const GAUSS = Array.from({ length: GAUSS_NODES }, (_, i) => legendreNode(GAUSS_NODES, i + 1));

/** ln(sum of exp(values)), every value at most a finite maximum or -Infinity. @param {number[]} values */
function logSumExp(values) {
  const top = Math.max(...values);
  if (top === -Infinity) return -Infinity;
  return top + Math.log(values.reduce((sum, v) => sum + Math.exp(v - top), 0));
}

/**
 * The relative error of a value e^logValue formed as a difference of terms no larger than
 * e^logTerm, each from a rounded log: LOG_ROUNDINGS u (1 + |ln term|) times term / value.
 * Infinity for a value that rounded to nothing.
 * @param {number} logTerm @param {number} logValue
 */
const cancellation = (logTerm, logValue) =>
  LOG_ROUNDINGS * UNIT_ROUNDOFF * (1 + Math.abs(logTerm)) * Math.exp(logTerm - logValue);

/**
 * ln(y0 / y) for y0 > 0 and y >= 0, from (y0 - y) / y where the two are close; Infinity at 0.
 * @param {number} y0 @param {number} y
 */
function logQuotient(y0, y) {
  if (!(y > 0)) return Infinity;
  const ratio = y0 / y;
  return ratio > 0.5 && ratio < 2 ? Math.log1p((y0 - y) / y) : Math.log(y0) - Math.log(y);
}

/**
 * y0 e^-tau, as y0 + y0 (e^-tau - 1) near y0 so that it rounds once there.
 * @param {number} y0 @param {number} tau
 */
const amountBelow = (y0, tau) => (tau < Math.LN2 ? y0 + y0 * Math.expm1(-tau) : y0 * Math.exp(-tau));

/**
 * ln of the integral over tau in [lo, hi] of exp(logFactor(tau) - frame.drop(tau)); hi may be
 * Infinity. 20-point Gauss-Legendre on panels that start at the point of [lo, hi] nearest the
 * frame's peak, where drop is least, as wide as the log mass there takes to change by about one,
 * 1 / (|drop'| + sqrt(drop'')), and double in width outward until an end of the range or until
 * the integrand has fallen PANEL_STOP in log below the largest value it reached. drop is convex
 * and each factor here log-concave, so the integrand falls at least as fast beyond that point.
 * @param {MassFrame} frame @param {number} lo @param {number} hi
 * @param {(tau: number) => number} [logFactor]
 */
function logIntegral(frame, lo, hi, logFactor = () => 0) {
  if (!(hi > lo)) return -Infinity;
  const start = Math.min(Math.max(frame.peak, lo), hi);
  let unit = 1 / (Math.abs(frame.slope(start)) + Math.sqrt(frame.curvature(start)));
  if (!(unit > 0 && unit < Infinity)) unit = Number.isFinite(hi - lo) ? hi - lo : 1;
  const integrand = (/** @type {number} */ tau) => logFactor(tau) - frame.drop(tau);
  /** @type {number[]} */
  const terms = [];
  let top = -Infinity;
  for (const end of [hi, lo]) {
    let from = start;
    let width = end > start ? unit : -unit;
    for (let panel = 0; panel < PANELS_MAX && from !== end; panel++) {
      const to = width > 0 ? Math.min(from + width, end) : Math.max(from + width, end);
      const half = 0.5 * (to - from);
      const middle = from + half;
      for (const [node, weight] of GAUSS) {
        const value = integrand(middle + half * node);
        if (value > top) top = value;
        terms.push(Math.log(weight * Math.abs(half)) + value);
      }
      if (integrand(to) < top - PANEL_STOP) break;
      from = to;
      width *= 2;
    }
  }
  return logSumExp(terms);
}

/**
 * Each link's inverse, the band its predictor is clipped to first (the link's `clip_eta`), and
 * the open interval of predictors it has a mean on (the library's `eta_domain`), if bounded.
 * @type {Record<string, {inverse: (eta: number) => number, band: [number, number],
 *   etaDomain?: [number, number]}>}
 */
const CLIPPED_LINKS = {
  log: { inverse: Math.exp, band: [-80, 80] },
  identity: { inverse: (eta) => eta, band: [-Infinity, Infinity] },
  // 1/2 + atan(eta) / pi, read in each tail from atan(1 / eta) so that it keeps its digits.
  cauchit: {
    inverse: (eta) =>
      eta < -1
        ? Math.atan(-1 / eta) / Math.PI
        : eta > 1
          ? 1 - Math.atan(1 / eta) / Math.PI
          : 0.5 + Math.atan(eta) / Math.PI,
    band: [-CAUCHIT_ETA_MAX, CAUCHIT_ETA_MAX],
  },
  sqrt: { inverse: (eta) => eta * eta, band: [-SQRT_ETA_MAX, SQRT_ETA_MAX] },
  inverse: { inverse: (eta) => 1 / eta, band: [1e-12, 1e12], etaDomain: [0, Infinity] },
  inverse_squared: {
    inverse: (eta) => 1 / Math.sqrt(eta),
    band: [1e-12, 1e12],
    etaDomain: [0, Infinity],
  },
};

/**
 * A link with a parameter: power p (eta^(1 / p), defined for eta > 0 when p != 1) or negative
 * binomial theta (theta e^eta / (1 - e^eta), defined for eta < 0), as the library forms them;
 * null for a parameter the library does not accept.
 * @param {unknown} link
 * @returns {{inverse: (eta: number) => number, band: [number, number],
 *   etaDomain?: [number, number]} | null}
 */
function parameterisedLink(link) {
  const { kind, power, theta } = /** @type {{kind?: unknown, power?: number, theta?: number}} */ (
    link ?? {}
  );
  if (kind === "power" && Number.isFinite(power) && power !== 0) {
    const p = /** @type {number} */ (power);
    if (p === 1) return CLIPPED_LINKS.identity;
    return {
      inverse: (value) => value ** (1 / p),
      band: [1e-12, 1e12],
      etaDomain: [0, Infinity],
    };
  }
  if (kind === "negative_binomial" && /** @type {number} */ (theta) > 0 && Number.isFinite(theta)) {
    const size = /** @type {number} */ (theta);
    return {
      inverse: (value) => (size * Math.exp(value)) / -Math.expm1(value),
      band: NEGATIVE_BINOMIAL_BAND,
      etaDomain: [-Infinity, 0],
    };
  }
  return null;
}

/**
 * The chance above the threshold under the exceedance model's link, and its complement, as the
 * library's `predict_with_complement` forms them. Under the logit, probit and cloglog links both
 * are formed at the row's own predictor, so a chance that rounds to 1 keeps its complement.
 * Under the others the predictor is first clipped to the link's band, the mean to the binomial's
 * [1e-7, 1 - 1e-7], and the complement is 1 - q. A link whose mean exists only on an open
 * `etaDomain` gives no chance outside it.
 * @param {number} eta the exceedance model's link-scale predictor
 * @param {unknown} link the link, a `BinomialLink`
 * @returns {ExceedanceChance}
 */
export function exceedanceChance(eta, link) {
  if (!Number.isFinite(eta)) refuse("the exceedance eta", eta, "a finite number");
  const kind = /** @type {{kind?: unknown}} */ (link)?.kind;
  if (kind === "logit") return { kind: "drawn", q: expit(eta), mass: expit(-eta) };
  if (kind === "probit") return { kind: "drawn", q: normCdf(eta), mass: normSf(eta) };
  if (kind === "cloglog") {
    return { kind: "drawn", q: -Math.expm1(-Math.exp(eta)), mass: Math.exp(-Math.exp(eta)) };
  }
  const rule =
    typeof kind === "string" && Object.hasOwn(CLIPPED_LINKS, kind)
      ? CLIPPED_LINKS[kind]
      : parameterisedLink(link);
  if (rule === null) return { kind: "not_drawn", reason: LINK_NOT_DRAWN };
  if (rule.etaDomain && !(eta > rule.etaDomain[0] && eta < rule.etaDomain[1])) {
    return { kind: "not_drawn", reason: CHANCE_NOT_DRAWN };
  }
  const [low, high] = rule.band;
  const mean = rule.inverse(Math.min(Math.max(eta, low), high));
  const q = Math.min(Math.max(mean, BINOMIAL_MEAN_FLOOR), 1 - BINOMIAL_MEAN_FLOOR);
  return { kind: "drawn", q, mass: 1 - q };
}

/**
 * The generalized Pareto law of the excess over the threshold, from the tail's predictors: a log
 * link for the scale and a bounded logit between walls 0 <= lower < upper <= 1 for the shape.
 * @param {number} scaleEta @param {number} shapeEta
 * @param {readonly LinkSpec[]} links [scale, shape]
 * @returns {GpdLaw}
 */
export function gpdLaw(scaleEta, shapeEta, links) {
  if (!Number.isFinite(scaleEta) || !Number.isFinite(shapeEta)) {
    refuse("the tail eta", [scaleEta, shapeEta], "two finite link-scale numbers [scale, shape]");
  }
  const [scaleLink, shapeLink] = /** @type {any[]} */ (links ?? []);
  if (scaleLink?.kind !== "log") refuse("the tail scale link", scaleLink, 'a link of kind "log"');
  if (shapeLink?.kind !== "bounded_logit") {
    refuse("the tail shape link", shapeLink, 'a link of kind "bounded_logit"');
  }
  const { lower, upper } = shapeLink;
  if (!(lower >= 0 && upper <= 1 && lower < upper)) {
    refuse("the tail shape walls", [lower, upper], "numbers with 0 <= lower < upper <= 1");
  }
  const scale = Math.exp(scaleEta);
  if (!(scale > 0 && Number.isFinite(scale))) refuse("the tail scale", scale, "positive and finite");
  // The library's represented shape: the inverse clipped to the floats strictly inside the walls,
  // so a saturated predictor gives the float next to the wall, and its mean, as Splice.predict's.
  const shape = Math.min(
    Math.max(lower + (upper - lower) * expit(shapeEta), nextFloat(lower, true)),
    nextFloat(upper, false)
  );
  const decay = 1 - shape;

  /** @param {number} x */
  const logSf = (x) => {
    requireNumber(x, "x");
    if (!(x > 0)) return 0;
    if (x === Infinity) return -Infinity;
    // -ln(1 + xi x / sigma) / xi, whose xi -> 0 limit is -x / sigma.
    return -(x / scale) * log1pOver((shape * x) / scale);
  };
  /** E[min(X, a + w) - a)+] = P(X > a) * sigma_a (1 - (1 + xi w / sigma_a)^(-(1 - xi) / xi)) / (1 - xi),
   * with sigma_a = sigma + xi a the scale of the excess over a. @param {number} a @param {number} w */
  const layerWidth = (a, w) => {
    if (!(w > 0)) return 0;
    const survival = Math.exp(logSf(a));
    if (!(survival > 0)) return 0;
    const scaleAt = scale + shape * a;
    if (w === Infinity) return Math.min(survival * (scaleAt / decay), w);
    // h = ln(1 + xi w / sigma_a) / xi, k = h (1 - xi); the area is sigma_a h (1 - e^-k) / k.
    const h = (w / scaleAt) * log1pOver((shape * w) / scaleAt);
    return Math.min(survival * scaleAt * h * decayRatio(h * decay), w);
  };

  return {
    scale,
    shape,
    decay,
    mean: scale / decay,
    logSf,
    logDensity(x) {
      requireNumber(x, "x");
      if (x < 0 || x === Infinity) return -Infinity;
      const z = (shape * x) / scale;
      // -ln sigma - (1 + 1 / xi) ln(1 + z) = -ln sigma - (x / sigma) ln(1 + z) / z - ln(1 + z).
      return -Math.log(scale) - (x / scale) * log1pOver(z) - Math.log1p(z);
    },
    excessAt(d) {
      requireNumber(d, "d");
      // sigma ((e^(xi d)) - 1) / xi = sigma d exprel(xi d).
      return scale * d * exprel(shape * d);
    },
    layer(a, b) {
      if (!(a >= 0 && b >= a)) refuse("the tail layer [a, b]", [a, b], "a window with 0 <= a <= b");
      return layerWidth(a, b - a);
    },
  };
}

/**
 * ln(y f(y)) of a body law from its density of log10 Y: f_L(log10 y) = ln 10 * y f(y).
 * @param {Law} law @param {number} y
 */
const bodyLogMass = (law, y) => law.log10Density(Math.log10(y)) * Math.LN10 - LN_LN10;

/**
 * ln f(y) of a body law.
 * @param {Law} law @param {number} y
 */
const bodyLogDensity = (law, y) => bodyLogMass(law, y) - Math.log(y);

/**
 * A start for `bodyQuantileAtLog`: the body's own quantile at the level, or 0 (start from the
 * bracket's top) where that quantile does not converge, as the plain gamma one need not at a
 * shape far below any the plain panel draws. The bracketed solve finds the root either way.
 * @param {Law} law @param {number} level
 */
function seedQuantile(law, level) {
  try {
    return law.quantile(Math.min(Math.max(Math.exp(level), PROBABILITY_MIN), 1 - PROBABILITY_MIN));
  } catch (error) {
    if (error instanceof RangeError) return 0;
    throw error;
  }
}

/**
 * The body's quantile at ln F = level, at most u (whose own ln F is at least `level`). Newton's
 * method on t = ln y for ln F(e^t) = level, or above the median for ln S(e^t) = ln(1 - e^level),
 * kept inside a bracket that bisection takes over when a step leaves it. Both tails of ln Y are
 * log-concave, because the gamma and log-normal laws of ln Y have log-concave densities, so Newton
 * converges to the root from one side once inside the bracket (Gil, Segura & Temme (2012) section
 * 3.3 make the same argument for P(a, x)). It starts from the body's `quantile` at the level, or
 * at the nearest level it takes, inside the bracket [ln of the smallest float64, ln u]. A root
 * below the smallest float64 is 0, the float nearest it.
 * @param {Law} law @param {number} level ln F(y), at most ln F(u) @param {number} u
 */
function bodyQuantileAtLog(law, level, u) {
  const logWindow = /** @type {NonNullable<Law["logWindow"]>} */ (law.logWindow);
  if (logWindow(0, Number.MIN_VALUE) > level) return 0;
  const upper = level > -Math.LN2;
  const target = upper ? Math.log(-Math.expm1(level)) : level;
  const start = seedQuantile(law, level);
  let lo = Math.log(Number.MIN_VALUE);
  let hi = Math.log(u);
  let t = start > 0 ? Math.min(Math.max(Math.log(start), lo), hi) : hi;
  let previous = Infinity;
  for (let iteration = 0; iteration < NEWTON_ITERATIONS; iteration++) {
    const y = Math.exp(t);
    const tail = upper ? logWindow(y, Infinity) : logWindow(0, y);
    // Increasing in t: ln F - level, or ln(1 - p) - ln S.
    const residual = upper ? target - tail : tail - target;
    if (residual === 0) break;
    if (residual > 0) hi = Math.min(hi, t);
    else lo = Math.max(lo, t);
    const step = -residual / Math.exp(bodyLogMass(law, y) - tail);
    const size = Math.abs(step);
    if (size <= NEWTON_STEP || (size < NEWTON_FLOOR && size >= previous)) {
      t = Math.min(t + step, Math.log(u));
      break;
    }
    previous = size;
    let next = t + step;
    if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
    t = next;
  }
  return Math.min(Math.exp(t), u);
}

/**
 * The spliced law of one row.
 * @param {SplicedParts} parts
 * @returns {SplicedLaw}
 */
export function splicedLaw({ u, method, body: bodyParts, tail: tailParts, q: chance = null }) {
  if (!(u > 0 && Number.isFinite(u))) refuse("the threshold", u, "a positive finite number");
  if (method !== "split" && method !== "layer") refuse("the method", method, '"split" or "layer"');
  if (bodyParts?.family !== "gamma" && bodyParts?.family !== "lognormal_mean") {
    refuse("the body family", bodyParts?.family, '"gamma" or "lognormal_mean"');
  }
  // The spliced law reads only the body's log windows, partial moments, `logMassBelow` and
  // density, which are exact at every CV, so its gamma body is not capped at GAMMA_CV_MAX.
  const body = lawOf(bodyParts.family, bodyParts.eta, bodyParts.links, { cvCapped: false });
  const tailEta = tailParts?.eta ?? [];
  const tail = gpdLaw(tailEta[0], tailEta[1], tailParts?.links ?? []);
  const logWindow = /** @type {NonNullable<Law["logWindow"]>} */ (body.logWindow);
  const logPartialMoment = /** @type {NonNullable<Law["logPartialMoment"]>} */ (
    body.logPartialMoment
  );
  const logMassBelow = /** @type {NonNullable<Law["logMassBelow"]>} */ (body.logMassBelow);
  const logAtU = logWindow(0, u);
  if (!(logAtU > -Infinity)) refuse("the body's chance at or below the threshold", 0, "positive");

  /** q, 1 - q, and ln of the weight on the body's own density below u. */
  let q;
  let mass;
  let logWeight;
  if (method === "layer") {
    if (chance != null) refuse("q", chance, "absent in the layer method: q is the body's S(u)");
    q = Math.exp(logWindow(u, Infinity));
    mass = Math.exp(logAtU);
    logWeight = 0;
  } else {
    if (chance?.kind !== "drawn") refuse("q", chance, "a drawn chance from exceedanceChance");
    ({ q, mass } = chance);
    logWeight = Math.log(mass) - logAtU;
  }

  // Every value below u in the split method subtracts ln F(u) from a log of about its size, and
  // so carries up to 2 LOG_ROUNDINGS u |ln F(u)| more error than its own. Where that is above the
  // tolerance (F(u) below about e^-2000), every value below u is read from the join frame: the
  // body's log mass seen from u, and ln of the weight (1 - q) / I that turns its integral into the
  // weighted body's probability, I = F(u) / h(ln u) being that frame's own integral.
  const deep =
    method === "split" && 2 * LOG_ROUNDINGS * UNIT_ROUNDOFF * Math.abs(logAtU) > LOSS_TOLERANCE;
  const join = logMassBelow(u);
  const logJoinMass = deep ? logIntegral(join, 0, Infinity) : NaN;
  const logJoinScale = Math.log(mass) - logJoinMass;

  /** f(y) below u, the body's density weighted; at u, its left limit. @param {number} y */
  const logBodyPart = (y) =>
    deep
      ? logJoinScale - join.drop(logQuotient(u, y)) - Math.log(y)
      : logWeight + bodyLogDensity(body, y);

  /**
   * ln of the weighted body's integral of g(y) f(y) over (lo, hi], 0 <= lo < hi <= u, by
   * quadrature in tau = ln(anchor / y): from u in the join frame, else from the point of the
   * window where the body's log mass is highest, whose weight is formed from its own log mass.
   * @param {number} lo @param {number} hi
   * @param {(anchor: number) => (tau: number) => number} [factorAt] ln g in tau, from the anchor
   */
  const logBodyIntegral = (lo, hi, factorAt = () => () => 0) => {
    if (deep) {
      return logJoinScale + logIntegral(join, logQuotient(u, hi), logQuotient(u, lo), factorAt(u));
    }
    const peak = Math.min(Math.max(logMassBelow(hi).peak, 0), logQuotient(hi, lo));
    let anchor = Math.min(Math.max(hi * Math.exp(-peak), lo), hi);
    if (!(anchor > 0)) anchor = hi;
    const logScale = logWeight + bodyLogMass(body, anchor);
    const frame = logMassBelow(anchor);
    return (
      logScale +
      logIntegral(frame, logQuotient(anchor, hi), logQuotient(anchor, lo), factorAt(anchor))
    );
  };
  /** ln y in tau from the anchor. @param {number} anchor */
  const amountFactor = (anchor) => {
    const logAnchor = Math.log(anchor);
    return (/** @type {number} */ tau) => logAnchor - tau;
  };
  /** ln(anchor - y) in tau from the anchor: ln anchor + ln(1 - e^-tau). @param {number} anchor */
  const shortfallFactor = (anchor) => {
    const logAnchor = Math.log(anchor);
    return (/** @type {number} */ tau) => logAnchor + Math.log(-Math.expm1(-tau));
  };
  /** ln(y - a) in tau from the anchor: ln a + ln(e^(tau_a - tau) - 1). @param {number} a */
  const rampFactor = (a) => (/** @type {number} */ anchor) => {
    const logA = Math.log(a);
    const tauA = logQuotient(anchor, a);
    return (/** @type {number} */ tau) => logA + Math.log(Math.max(Math.expm1(tauA - tau), 0));
  };

  /**
   * ln of the weighted body's P(y < Y <= u), 0 < y < u: a difference of the smaller of the tails
   * F(u) and S(y), or integrated where it is small against that tail. @param {number} y
   */
  const logBodyAbove = (y) => {
    if (deep) return logBodyIntegral(y, u);
    const logInside = logWindow(y, u);
    const logTerm = Math.min(logAtU, logWindow(y, Infinity));
    if (cancellation(logTerm, logInside) > LOSS_TOLERANCE) return logBodyIntegral(y, u);
    return logWeight + logInside;
  };

  /**
   * ln of the weighted body's E[(Y - a) 1(a < Y <= b)]: the partial moment less a times the
   * window, each a difference of the smaller tail at the window's ends, or integrated where the
   * ramp is small against those tails. @param {number} a @param {number} b
   */
  const logBodyRamp = (a, b) => {
    if (!(a > 0)) return deep ? logBodyIntegral(0, b, amountFactor) : logWeight + logPartialMoment(0, b);
    if (deep) return logBodyIntegral(a, b, rampFactor(a));
    const logA = Math.log(a);
    const logMoment = logPartialMoment(a, b);
    const logFlat = logA + logWindow(a, b);
    const logRamp =
      logFlat < logMoment ? logMoment + Math.log(-Math.expm1(logFlat - logMoment)) : -Infinity;
    const logTerm = Math.max(
      Math.min(logPartialMoment(0, b), logPartialMoment(a, Infinity)),
      logA + Math.min(logWindow(0, b), logWindow(a, Infinity))
    );
    if (cancellation(logTerm, logRamp) > LOSS_TOLERANCE) return logBodyIntegral(a, b, rampFactor(a));
    return logWeight + logRamp;
  };

  /**
   * The body's part of the layer [a, a + w], a + w <= u: E[(min(Y, a + w) - a)+ ; Y <= u] of the
   * weighted body, at most (1 - q) w. The width is passed, as the library passes it, so that a
   * narrow layer keeps it when a + w rounds. @param {number} a @param {number} w
   */
  const bodyLayer = (a, w) => {
    const b = Math.min(a + w, u);
    // w P(b < Y <= u) + E[(Y - a) 1(a < Y <= b)], each weighted.
    const flat = b < u ? Math.exp(Math.log(w) + logBodyAbove(b)) : 0;
    const ramp = b > a ? Math.exp(logBodyRamp(a, b)) : 0;
    return Math.min(flat + ramp, mass * w);
  };

  /**
   * The body's quantile at p < 1 - q in the join frame: the tau = ln(u / y) where the frame's
   * integral beyond tau is p / (1 - q) of I, or, for p above half of 1 - q, where its integral up
   * to tau is (1 - q - p) / (1 - q) of I. Newton's method from the exponential law of slope
   * drop'(0), kept inside a bracket that bisection (or doubling, while it is open) takes over;
   * each integral is log-concave in tau, as in `bodyQuantileAtLog`. @param {number} p
   */
  const joinQuantile = (p) => {
    const near = p > 0.5 * mass;
    const level = (near ? mass - p : p) / mass;
    const target = Math.log(level) + logJoinMass;
    const logTail = (/** @type {number} */ tau) =>
      near ? logIntegral(join, 0, tau) : logIntegral(join, tau, Infinity);
    let tau = (near ? -Math.log1p(-level) : -Math.log(level)) / join.slope(0);
    let lo = 0;
    let hi = Infinity;
    let previous = Infinity;
    for (let iteration = 0; iteration < NEWTON_ITERATIONS; iteration++) {
      const tail = logTail(tau);
      // Increasing in tau.
      const residual = near ? tail - target : target - tail;
      if (residual === 0) break;
      if (residual > 0) hi = Math.min(hi, tau);
      else lo = Math.max(lo, tau);
      const step = -residual / Math.exp(-join.drop(tau) - tail);
      const size = Math.abs(step);
      if (size <= NEWTON_STEP * tau || (size < NEWTON_FLOOR * tau && size >= previous)) {
        tau = Math.min(Math.max(tau + step, lo), hi);
        break;
      }
      previous = size;
      let next = tau + step;
      if (!(next > lo && next < hi)) next = hi < Infinity ? 0.5 * (lo + hi) : 2 * tau;
      tau = next;
    }
    return Math.min(Math.max(amountBelow(u, tau), 0), u);
  };

  /** @param {number} y */
  const cdf = (y) => {
    requireNumber(y, "y");
    if (!(y > 0)) return 0;
    if (y < u) {
      if (deep) return Math.min(Math.exp(logBodyIntegral(0, y)), mass);
      const logBelow = logWindow(0, y);
      return method === "layer" ? Math.exp(logBelow) : mass * Math.exp(Math.min(logBelow - logAtU, 0));
    }
    if (y === u) return mass;
    if (q === 0 || y === Infinity) return 1;
    return Math.min(mass - q * Math.expm1(tail.logSf(y - u)), 1);
  };
  /** @param {number} y */
  const sf = (y) => {
    requireNumber(y, "y");
    if (!(y > 0)) return 1;
    if (y < u) {
      if (method === "layer") return Math.exp(logWindow(y, Infinity));
      return Math.min(Math.exp(logBodyAbove(y)), mass) + q;
    }
    if (y === u) return q;
    if (q === 0 || y === Infinity) return 0;
    return q * Math.exp(tail.logSf(y - u));
  };
  /** @param {number} p */
  const quantile = (p) => {
    requireQuantileLevel(p);
    // Layer: the body itself below u, so ln F_body(y) = ln p, read against ln F_body(u) and
    // never against its rounded exponential, which can equal p on either side of the cut.
    if (method === "layer" && Math.log(p) <= logAtU) {
      return bodyQuantileAtLog(body, Math.log(p), u);
    }
    if (method !== "layer" && p === mass) return u;
    if (method !== "layer" && p < mass) {
      if (deep) return joinQuantile(p);
      // Split: ln F_body(y) = ln(p / (1 - q)) + ln F_body(u).
      const ratio = p / mass;
      const logRatio = ratio > 0.5 ? Math.log1p((p - mass) / mass) : Math.log(ratio);
      return bodyQuantileAtLog(body, logRatio + logAtU, u);
    }
    // P(Y > y) = q G(y - u) = 1 - p, so ln G = ln((1 - p) / q). Near the cut, subtract before the
    // difference disappears in 1 - p: from p itself for q >= 1/2, else from q.
    const remaining = 1 - p;
    let distance = -Math.log(remaining / q);
    if (remaining > 0.5 * q) {
      const delta = q >= 0.5 ? p - mass : q - remaining;
      distance = -Math.log1p(-delta / q);
    }
    return u + tail.excessAt(distance);
  };

  /** @param {number} y */
  const density = (y) => {
    requireNumber(y, "y");
    if (!(y > 0) || y === Infinity) return 0;
    if (y <= u) return Math.exp(logBodyPart(y));
    return q > 0 ? q * Math.exp(tail.logDensity(y - u)) : 0;
  };

  // The peak of the density. Above u the tail's density falls from q / sigma at u. Below u the
  // weighted body's peaks at its mode, at u (its left limit) when the mode is at or above u, or
  // at 0 when its density falls from there: without bound for a gamma CV above 1, or a mode
  // below the smallest float64, and from 1 / mean at a gamma CV of exactly 1. The higher of the
  // two is the peak; a body with no mass leaves the tail's.
  const tailStart = q > 0 ? Math.log(q) - Math.log(tail.scale) : -Infinity;
  const [bodyAt, bodyPeak] =
    body.mode >= u
      ? [u, logBodyPart(u)]
      : body.mode > 0
        ? [body.mode, logBodyPart(body.mode)]
        : [0, startOfBody(bodyParts, logWeight)];
  const mode = bodyPeak >= tailStart && mass > 0 ? bodyAt : u;

  // In the join frame, (1 - q) u less the weighted E[u - Y], u - y = u (1 - e^-tau), so that only
  // the last subtraction rounds at the scale of u.
  const bodyMean = deep
    ? mass * u - Math.min(Math.exp(logBodyIntegral(0, u, shortfallFactor)), mass * u)
    : mass * Math.exp(Math.min(logPartialMoment(0, u) - logAtU, Math.log(u)));
  // The side of u a log10 amount reads, decided on l itself so that log10(u) reads the body's
  // left limit, as the density at u does, whichever way 10^l rounds.
  const logU = Math.log10(u);
  return {
    threshold: u,
    above: q,
    mean: q * u + bodyMean + (q > 0 ? q * tail.mean : 0),
    zero: 0,
    median: quantile(0.5),
    mode,
    cdf,
    sf,
    quantile,
    density,
    log10Density(l) {
      requireNumber(l, "l");
      if (!Number.isFinite(l)) return -Infinity;
      if (l <= logU) {
        // ln(ln 10 * y * f(y)), weighted, over ln 10: in the join frame, y f(y) is h(ln y).
        // tau = ln(u / y) from the chart's own coordinate: exactly 0 at the join, with no
        // round trip through the amount, whose rounding there exceeds the law's scale.
        if (deep) return (LN_LN10 + logJoinScale - join.drop((logU - l) * Math.LN10)) / Math.LN10;
        return body.log10Density(l) + logWeight / Math.LN10;
      }
      if (!(q > 0)) return -Infinity;
      const y = 10 ** l;
      // ln(ln 10 * y * q * g(y - u)) / ln 10.
      return (LN_LN10 + l * Math.LN10 + Math.log(q) + tail.logDensity(y - u)) / Math.LN10;
    },
    layer(a, b) {
      requireLayer(a, b);
      // E[min(max(Y - a, 0), b - a)] = the integral of P(Y > t) over [a, b], split at 0 and at u.
      const width = b - a;
      const certain = Math.min(Math.max(-a, 0), width);
      const start = Math.max(a, 0);
      const remaining = width - certain;
      const belowU = Math.min(Math.max(u - start, 0), remaining);
      const tailWidth = remaining - belowU;
      let out = certain + q * belowU;
      if (belowU > 0 && mass > 0) out += bodyLayer(start, belowU);
      if (tailWidth > 0 && q > 0) {
        const from = Math.max(start - u, 0);
        out += q * tail.layer(from, from + tailWidth);
      }
      return Math.min(out, width);
    },
  };
}

/**
 * ln of the weighted body's density as y falls to 0, where its mode is 0: 1 / mean for a gamma
 * of CV exactly 1, else without bound.
 * @param {SplicedParts["body"]} parts @param {number} logWeight
 */
function startOfBody(parts, logWeight) {
  const [eta0, eta1] = parts.eta;
  return parts.family === "gamma" && Math.exp(-2 * eta1) === 1 ? logWeight - eta0 : Infinity;
}
