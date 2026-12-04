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
 * of families.js are. Inside the body, a layer's ramp E[(Y - a) 1(a < Y <= b)] is a partial
 * moment less a times a window; where the window holds under 1/64 of the body's smaller tail at
 * it, those would cancel on top of the tails' own difference, so the ramp is integrated from the
 * density over the window instead, by Gauss-Legendre in ln y.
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
export const LINK_NOT_DRAWN = "The chance above the threshold uses a link this page does not draw.";
/** Not drawn: the link has no mean at the row's predictor. */
export const CHANCE_NOT_DRAWN =
  "This row's predictor lies outside the range its link turns into a chance above the threshold.";

const LN_LN10 = Math.log(Math.LN10);
// The binomial/power link's inverse floors the predictor here, as the library's does.
const POWER_FLOOR = 1e-15;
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
// A ramp window holding less than 1 / 64 of the body's smaller tail at it, and at most e times
// its start wide, is integrated from the density.
const LOG_NARROW_SHARE = -Math.log(64);
const NARROW_LOG_WIDTH = 1;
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
 * Each link's inverse, the band its predictor is clipped to first (the link's `clip_eta`), and
 * whether it has a mean only at 0 < eta (the library's `eta_domain`).
 * @type {Record<string, {inverse: (eta: number) => number, band: [number, number],
 *   positive?: boolean}>}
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
  inverse: { inverse: (eta) => 1 / eta, band: [1e-12, 1e12], positive: true },
  inverse_squared: { inverse: (eta) => 1 / Math.sqrt(eta), band: [1e-12, 1e12], positive: true },
};

/**
 * A link with a parameter: power p (eta^(1 / p), its predictor floored at 1e-15) or negative
 * binomial theta (theta e^eta / (1 - e^eta)), as the library forms them; null for a parameter the
 * library does not accept.
 * @param {unknown} link
 * @returns {{inverse: (eta: number) => number, band: [number, number], positive?: boolean} | null}
 */
function parameterisedLink(link) {
  const { kind, power, theta } = /** @type {{kind?: unknown, power?: number, theta?: number}} */ (
    link ?? {}
  );
  if (kind === "power" && Number.isFinite(power) && power !== 0) {
    const p = /** @type {number} */ (power);
    if (p === 1) return CLIPPED_LINKS.identity;
    return {
      inverse: (value) => Math.max(value, POWER_FLOOR) ** (1 / p),
      band: [1e-12, 1e12],
      positive: p < 0,
    };
  }
  if (kind === "negative_binomial" && /** @type {number} */ (theta) > 0 && Number.isFinite(theta)) {
    const size = /** @type {number} */ (theta);
    return {
      inverse: (value) => {
        const e = Math.exp(value);
        return (size * e) / (1 - e);
      },
      band: NEGATIVE_BINOMIAL_BAND,
    };
  }
  return null;
}

/**
 * The chance above the threshold under the exceedance model's link, and its complement, as the
 * library's `predict_with_complement` forms them. Under the logit, probit and cloglog links both
 * are formed at the row's own predictor, so a chance that rounds to 1 keeps its complement.
 * Under the others the predictor is first clipped to the link's band, the mean to the binomial's
 * [1e-7, 1 - 1e-7], and the complement is 1 - q. A link whose mean exists only at a positive
 * predictor gives no chance at eta <= 0.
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
  if (rule.positive && !(eta > 0)) return { kind: "not_drawn", reason: CHANCE_NOT_DRAWN };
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
  const start = law.quantile(Math.min(Math.max(Math.exp(level), PROBABILITY_MIN), 1 - PROBABILITY_MIN));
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
  const body = lawOf(bodyParts.family, bodyParts.eta, bodyParts.links);
  const tailEta = tailParts?.eta ?? [];
  const tail = gpdLaw(tailEta[0], tailEta[1], tailParts?.links ?? []);
  const logWindow = /** @type {NonNullable<Law["logWindow"]>} */ (body.logWindow);
  const logPartialMoment = /** @type {NonNullable<Law["logPartialMoment"]>} */ (
    body.logPartialMoment
  );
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

  /** f(y) below u, the body's density weighted; at u, its left limit. @param {number} y */
  const logBodyPart = (y) => logWeight + bodyLogDensity(body, y);

  /**
   * ln E[(Y - a) 1(a < Y <= a + w)] of the body over a window holding a small share of its tail,
   * by Gauss-Legendre in tau = ln(y / a): the integrand a (e^tau - 1) y f(y), its factor
   * e^tau - 1 formed from tau so that it keeps its digits at the window's start.
   * @param {number} a @param {number} w
   */
  const logRampByQuadrature = (a, w) => {
    const span = Math.log1p(w / a);
    const logStart = Math.log10(a);
    const terms = GAUSS.map(([node, weight]) => {
      const tau = 0.5 * span * (1 + node);
      const logMass = body.log10Density(logStart + tau / Math.LN10) * Math.LN10 - LN_LN10;
      return Math.log(weight) + Math.log(Math.expm1(tau)) + logMass;
    });
    return Math.log(a) + Math.log(0.5 * span) + logSumExp(terms);
  };

  /**
   * ln E[(Y - a) 1(a < Y <= b)] of the body, w = b - a, as the partial moment less a times the
   * window, or by quadrature where that window holds under 1/64 of the body's smaller tail at it
   * and the two would cancel. @param {number} a @param {number} b @param {number} w
   */
  const logRamp = (a, b, w) => {
    const logMoment = logPartialMoment(a, b);
    if (!(a > 0)) return logMoment;
    const logMass = logWindow(a, b);
    const share = logMass - Math.min(logWindow(0, b), logWindow(a, Infinity));
    if (share < LOG_NARROW_SHARE && Math.log1p(w / a) <= NARROW_LOG_WIDTH) {
      return logRampByQuadrature(a, w);
    }
    const gap = Math.min(Math.log(a) + logMass - logMoment, 0);
    return logMoment + Math.log(-Math.expm1(gap));
  };

  /**
   * The body's part of the layer [a, a + w], a + w <= u: (1 - q) E[(min(Y, a + w) - a)+ | Y <= u]
   * of the body truncated at u. The width is passed, as the library passes it, so that a narrow
   * layer keeps it when a + w rounds. @param {number} a @param {number} w
   */
  const bodyLayer = (a, w) => {
    const b = Math.min(a + w, u);
    // w P(b < Y <= u) + E[(Y - a) 1(a < Y <= b)], over F(u).
    const flat = b < u ? Math.exp(Math.log(w) + logWindow(b, u) - logAtU) : 0;
    const ramp = b > a ? Math.exp(logRamp(a, b, a + w <= u ? w : u - a) - logAtU) : 0;
    return mass * Math.min(flat + ramp, w);
  };

  /** @param {number} y */
  const cdf = (y) => {
    requireNumber(y, "y");
    if (!(y > 0)) return 0;
    if (y < u) {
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
      return mass * Math.exp(Math.min(logWindow(y, u) - logAtU, 0)) + q;
    }
    if (y === u) return q;
    if (q === 0 || y === Infinity) return 0;
    return q * Math.exp(tail.logSf(y - u));
  };
  /** @param {number} p */
  const quantile = (p) => {
    requireQuantileLevel(p);
    if (p === mass) return u;
    if (p < mass) {
      // ln F_body(y) = ln(p / (1 - q)) + ln F_body(u); in the layer method 1 - q is F_body(u).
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

  const bodyMean = mass * Math.exp(Math.min(logPartialMoment(0, u) - logAtU, Math.log(u)));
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
      if (l <= logU) return body.log10Density(l) + logWeight / Math.LN10;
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
