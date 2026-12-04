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
 *  - Partial moments E[Y 1(Y <= c)] of the body (Loss Models, appendix A): `partialMoment` in
 *    families.js.
 * The library's `superglm.Splice` is the reference these are tested against
 * (tests/editor_frontend/fixtures/splice_laws.json, written by
 * tests/test_editor_distribution_fixtures.py).
 *
 * Accuracy. Each value is a few units of roundoff times its condition number, as the body laws
 * of families.js are, with one exception: inside the body, a layer narrower than about one
 * hundredth of its attachment forms E[(Y - a) 1(a < Y <= b)] as a partial moment less a times a
 * window, which cancel, so it carries the window's condition number F(b) / (b f(b)) on top of
 * the layer's own. The library integrates such windows by quadrature instead.
 *
 * Domain, and what throws. `splicedLaw` throws a RangeError for a threshold that is not a positive
 * finite number, a method other than "split" or "layer", a split law without a drawn chance, a
 * layer law given one, a body whose distribution function at u is 0, and whatever `lawOf` and
 * `gpdLaw` refuse. `quantile` takes p in [PROBABILITY_MIN, 1 - PROBABILITY_MIN]; `layer` takes
 * finite a <= b.
 */

import { PROBABILITY_MIN, lawOf } from "./families.js";
import { normCdf, normSf } from "./math.js";

/** @typedef {import("./families.js").Law} Law */
/** @typedef {import("./families.js").LinkSpec} LinkSpec */

/**
 * A binomial link as the browser inverts it: the links a binomial SuperGLM fits under.
 * @typedef {{kind: "logit"} | {kind: "probit"} | {kind: "cloglog"} | {kind: "cauchit"} |
 *   {kind: "log"} | {kind: "identity"} | {kind: "sqrt"} | {kind: "inverse"} |
 *   {kind: "inverse_squared"} | {kind: "power", power: number}} BinomialLink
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
 * @property {number} shape xi, in [0, 1)
 * @property {number} decay 1 - xi, formed from the predictor so that it keeps its digits near 1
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
// Newton on a log tail of the body stops once a step moves ln y by at most this.
const NEWTON_STEP = 4 * Number.EPSILON;
const NEWTON_ITERATIONS = 200;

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
  let rule = typeof kind === "string" && Object.hasOwn(CLIPPED_LINKS, kind) ? CLIPPED_LINKS[kind] : null;
  if (kind === "power") {
    const { power } = /** @type {{power: number}} */ (link);
    if (Number.isFinite(power) && power !== 0) {
      rule =
        power === 1
          ? CLIPPED_LINKS.identity
          : {
              inverse: (value) => Math.max(value, POWER_FLOOR) ** (1 / power),
              band: [1e-12, 1e12],
              positive: power < 0,
            };
    }
  }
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
  const span = upper - lower;
  const shape = lower + span * expit(shapeEta);
  // 1 - xi = (upper - xi) + (1 - upper), with upper - xi = span * expit(-eta) formed directly.
  const decay = span * expit(-shapeEta) + (1 - upper);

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
 * P(lo < Y <= hi) under a body law, read from its smaller tail.
 * @param {Law} law @param {number} lo @param {number} hi
 */
function bodyWindow(law, lo, hi) {
  const below = law.cdf(hi);
  const above = law.sf(lo);
  return Math.max(below <= above ? below - law.cdf(lo) : above - law.sf(hi), 0);
}

/**
 * ln f(y) of a body law from its density of log10 Y: f(y) = f_L(log10 y) / (y ln 10).
 * @param {Law} law @param {number} y
 */
const bodyLogDensity = (law, y) =>
  law.log10Density(Math.log10(y)) * Math.LN10 - Math.log(y) - LN_LN10;

/**
 * The body's p-quantile, past the range its `quantile` takes by Newton's method on t = ln y for
 * ln F(e^t) = ln p (or ln S(e^t) = ln(1 - p)). Both are concave in t, because the gamma and
 * log-normal laws of ln Y have log-concave densities, so the iterates reach the root from one side.
 * @param {Law} law @param {number} p in (0, 1)
 */
function bodyQuantile(law, p) {
  if (p >= PROBABILITY_MIN && p <= 1 - PROBABILITY_MIN) return law.quantile(p);
  const lower = p < PROBABILITY_MIN;
  const target = lower ? Math.log(p) : Math.log1p(-p);
  let y = law.quantile(lower ? PROBABILITY_MIN : 1 - PROBABILITY_MIN);
  for (let i = 0; i < NEWTON_ITERATIONS; i++) {
    const tail = lower ? law.cdf(y) : law.sf(y);
    // d ln F / d ln y = y f(y) / F(y), with y f(y) = f_L(log10 y) / ln 10.
    const slope = 10 ** law.log10Density(Math.log10(y)) / Math.LN10 / tail;
    const step = (Math.log(tail) - target) / (lower ? slope : -slope);
    if (!Number.isFinite(step)) break;
    y *= Math.exp(-step);
    if (Math.abs(step) <= NEWTON_STEP) break;
  }
  return y;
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
  const atU = body.cdf(u);
  if (!(atU > 0)) refuse("the body's chance at or below the threshold", atU, "positive");

  /** q, 1 - q, and the weight of the body's own density below u. */
  let q;
  let mass;
  let weight;
  if (method === "layer") {
    if (chance != null) refuse("q", chance, "absent in the layer method: q is the body's S(u)");
    q = body.sf(u);
    mass = atU;
    weight = 1;
  } else {
    if (chance?.kind !== "drawn") refuse("q", chance, "a drawn chance from exceedanceChance");
    ({ q, mass } = chance);
    weight = mass / atU;
  }
  const logWeight = Math.log(weight);

  /** f(y) below u, the body's density weighted; at u, its left limit. @param {number} y */
  const logBodyPart = (y) => logWeight + bodyLogDensity(body, y);

  const partialMoment = /** @type {NonNullable<Law["partialMoment"]>} */ (body.partialMoment);
  /**
   * The body's part of the layer [a, a + w], a + w <= u: the body's own E[(min(Y, a + w) - a)+]
   * over Y <= u, weighted. The width is passed, as the library passes it, so that a narrow layer
   * keeps it when a + w rounds. @param {number} a @param {number} w
   */
  const bodyLayer = (a, w) => {
    const b = Math.min(a + w, u);
    // w P(b < Y <= u) + E[(Y - a) 1(a < Y <= b)], the second a partial moment less a window.
    const flat = w * bodyWindow(body, b, u);
    const ramp = Math.max(partialMoment(a, b) - a * bodyWindow(body, a, b), 0);
    return method === "layer" ? flat + ramp : (mass * (flat + ramp)) / atU;
  };

  /** @param {number} y */
  const cdf = (y) => {
    requireNumber(y, "y");
    if (!(y > 0)) return 0;
    if (y < u) return method === "layer" ? body.cdf(y) : mass * Math.min(body.cdf(y) / atU, 1);
    if (y === u) return mass;
    if (q === 0 || y === Infinity) return 1;
    return Math.min(mass - q * Math.expm1(tail.logSf(y - u)), 1);
  };
  /** @param {number} y */
  const sf = (y) => {
    requireNumber(y, "y");
    if (!(y > 0)) return 1;
    if (y < u) {
      return method === "layer" ? body.sf(y) : mass * Math.min(bodyWindow(body, y, u) / atU, 1) + q;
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
      // F_body(y) = p F_body(u) / (1 - q) in the split method, p itself in the layer method.
      const level = method === "layer" ? p : (p / mass) * atU;
      return Math.min(bodyQuantile(body, level), u);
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

  // The peak of the density: the body's mode while it lies below u and stands above the tail's
  // start q / sigma, else u, where the body's side rises to its left limit or the tail starts. A
  // body whose mode is 0 (a gamma CV of 1 or more) peaks at 0, which at a CV of exactly 1 takes
  // its finite start to stand above the tail's.
  const tailStart = q > 0 ? Math.log(q) - Math.log(tail.scale) : -Infinity;
  let mode = u;
  if (body.mode === 0) mode = 0;
  else if (body.mode < u && logBodyPart(body.mode) >= tailStart) mode = body.mode;

  const bodyMean = Math.min(weight * partialMoment(0, u), mass * u);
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
