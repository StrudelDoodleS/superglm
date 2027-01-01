// @ts-check
/**
 * The distribution panel's line: reading what is typed into its text box, writing the readouts,
 * and pinning the line to the amount axis. All three are pure functions of their arguments.
 *
 * The line is either an amount or a percentile. A typed percentile or amount is recognised in
 * either mode; only a bare number follows the mode the panel is in.
 *
 * Grammar, after lower-casing, removing whitespace and commas and writing a minus sign `−` as `-`,
 * then, for a signed amount, one leading `-` before or after the unit or symbol, then the unit as a
 * leading or trailing token, then one currency symbol (`€`, `£`, `$`) at each end:
 *  - `1inN`          the percentile p = 1 - 1/N, written (N - 1) / N so that it is rounded once;
 *  - `v` + `st|nd|rd|th|%|pct`   the percentile p = v / 100;
 *  - `v` + `k|m`     the amount v * 1e3 or v * 1e6;
 *  - `v`             an amount if a currency symbol, the unit or a sign was removed, otherwise
 *                    per mode.
 * The unit is matched before the symbols so that a unit made of letters and a symbol (`US$`, `R$`)
 * is found, and neither is removed from the middle of the text, so `2€5` is not 25.
 * An amount must be finite, and positive unless it is signed: on a linear axis it may be zero or
 * negative. p must lie strictly between 0 and 1, and a percentile refuses a sign.
 */

import { niceTicks } from "../chart/fan.js";
import { withUnit } from "../format.js";

/** @typedef {"amount" | "percentile"} LineMode */
/** @typedef {{ok: true, mode: LineMode, value: number} | {ok: false, hint: string}} LineParse */
/** @typedef {import('../chart/amount_axis.js').AmountAxis} AmountAxis */

const HINT = "Type an amount such as 25k or a percentile such as 99.5th or 1 in 200.";
const ONE_IN_N_HINT = "Type N as a number above 1, such as 200 or 10k.";
const NUMBER = String.raw`(\d*\.?\d+)`;
const ONE_IN = new RegExp(`^1in${NUMBER}$`);
const PERCENTILE = new RegExp(`^${NUMBER}(st|nd|rd|th|%|pct)$`);
const AMOUNT = new RegExp(`^${NUMBER}([km]?)$`);
const EDGE_CURRENCY_SYMBOLS = /^[€£$]|[€£$]$/g;
const MINUS = "−";
/** @type {Record<string, number>} */
const AMOUNT_SCALE = { "": 1, k: 1e3, m: 1e6 };

// A chance below this is written as "less than" the smallest value shown.
const CHANCE_MIN = 1e-6;
const CHANCE_FLOOR_TEXT = "<0.0001%";
const ONE_IN_FLOOR_N = ">1,000,000";

const GROUPED = new Intl.NumberFormat("en-GB");
const SIGNIFICANT = 3;
// Intl accepts at most 21; past 15 the digits of a float64 say nothing.
const MOST_SIGNIFICANT = 15;
/** @type {Map<number, Intl.NumberFormat>} */
const AMOUNT_FORMATS = new Map();

/** @param {number} digits */
function amountFormat(digits) {
  let format = AMOUNT_FORMATS.get(digits);
  if (!format) {
    format = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: digits });
    AMOUNT_FORMATS.set(digits, format);
  }
  return format;
}

/** @returns {LineParse} */
const refused = () => ({ ok: false, hint: HINT });

/**
 * @param {number} p
 * @returns {LineParse}
 */
const asPercentile = (p) =>
  p > 0 && p < 1 ? { ok: true, mode: "percentile", value: p } : refused();

/**
 * @param {number} v
 * @param {boolean} [signed] zero and negative amounts are allowed
 * @returns {LineParse}
 */
const asAmount = (v, signed = false) =>
  (signed || v > 0) && Number.isFinite(v) ? { ok: true, mode: "amount", value: v + 0 } : refused();

/**
 * The text without one leading "-", and whether it had one.
 * @param {string} text
 * @returns {[string, boolean]}
 */
const unsigned = (text) => (text.startsWith("-") ? [text.slice(1), true] : [text, false]);

/**
 * Removes the unit when it opens or closes the text, and nowhere else.
 * @param {string} text
 * @param {string} unit  lower-case, without whitespace or commas; empty for no unit
 * @returns {string}
 */
function withoutEdgeUnit(text, unit) {
  if (!unit) return text;
  if (text.startsWith(unit)) return text.slice(unit.length);
  return text.endsWith(unit) ? text.slice(0, -unit.length) : text;
}

/**
 * Reads the line's text box.
 * @param {string} raw
 * @param {LineMode} mode  what a bare number means
 * @param {string | null} unit  the panel's amount unit, read like a currency symbol
 * @param {boolean} [signed]  an amount may carry a sign and be zero or negative, as on a linear axis
 * @returns {LineParse}
 */
export function parseLine(raw, mode, unit, signed = false) {
  const typed = raw.toLowerCase().replace(/[\s,]/g, "").replaceAll(MINUS, "-");
  const bareUnit = unit ? unit.toLowerCase().replace(/[\s,]/g, "") : "";
  // One sign, before the unit or symbol ("-£50") or after it ("£-50").
  const [outer, signedOutside] = signed ? unsigned(typed) : [typed, false];
  const stripped = withoutEdgeUnit(outer, bareUnit).replace(EDGE_CURRENCY_SYMBOLS, "");
  const [text, signedInside] = signed && !signedOutside ? unsigned(stripped) : [stripped, false];
  const negative = signedOutside || signedInside;
  const markedAsAmount = text.length < typed.length;

  const oneIn = ONE_IN.exec(text);
  if (oneIn) {
    const n = Number(oneIn[1]);
    return negative ? refused() : asPercentile((n - 1) / n);
  }
  const percentile = PERCENTILE.exec(text);
  if (percentile) return negative ? refused() : asPercentile(Number(percentile[1]) / 100);

  const amount = AMOUNT.exec(text);
  if (!amount) return refused();
  const [, digits, suffix] = amount;
  if (suffix || markedAsAmount || mode === "amount") {
    const size = Number(digits) * AMOUNT_SCALE[suffix];
    return asAmount(negative ? -size : size, signed);
  }
  return asPercentile(Number(digits) / 100);
}

/**
 * Reads the box beside a fixed "1 in": only N, as a number that may end in k or m. A pasted
 * "1 in 200" reads as 200.
 * @param {string} raw
 * @returns {LineParse}
 */
export function parseOneInN(raw) {
  const text = raw.toLowerCase().replace(/[\s,]/g, "").replace(/^1in/, "");
  const number = AMOUNT.exec(text);
  if (!number) return { ok: false, hint: ONE_IN_N_HINT };
  const n = Number(number[1]) * AMOUNT_SCALE[number[2]];
  const parsed = asPercentile((n - 1) / n);
  return parsed.ok ? parsed : { ok: false, hint: ONE_IN_N_HINT };
}

/**
 * Two significant figures, grouped in thousands, with one decimal place below 10.
 * @param {number} n
 * @returns {string}
 */
function niceN(n) {
  if (n < 10) return n.toFixed(1);
  const step = 10 ** Math.max(0, Math.floor(Math.log10(n)) - 1);
  return GROUPED.format(Math.round(n / step) * step);
}

/**
 * The N of a chance written "1 in N".
 * @param {number} p
 * @returns {string}
 */
export function formatOneInN(p) {
  return p < CHANCE_MIN ? ONE_IN_FLOOR_N : niceN(1 / p);
}

/**
 * A chance as a percentage or as "1 in N". Small chances keep their significant figures instead of
 * rounding to zero; a chance of one half or more is always a percentage, since "1 in 1.0" says
 * nothing.
 * @param {number} p
 * @param {"percent" | "one_in"} style
 * @returns {string}
 */
export function formatChance(p, style) {
  if (style === "one_in" && p < 0.5) return `1 in ${formatOneInN(p)}`;
  if (p >= 0.01) return `${(100 * p).toFixed(1)}%`;
  return p >= CHANCE_MIN ? `${(100 * p).toPrecision(2)}%` : CHANCE_FLOOR_TEXT;
}

/**
 * An amount to three significant figures, grouped in thousands, with its unit (`withUnit`); a
 * negative amount's minus sign stands before a currency, as "−£1,200". With `resolution`, the power
 * of ten a linear axis is read to (`axisResolution`), it keeps every figure down to that one, so
 * two amounts the axis tells apart never read alike.
 * @param {number} v
 * @param {string | null} unit
 * @param {number} [resolution]
 * @returns {string}
 */
export function formatAmount(v, unit, resolution = 0) {
  const size = Math.abs(v);
  const resolved = resolution > 0 && size > 0 && Number.isFinite(size)
    ? Math.floor(Math.log10(size)) - Math.round(Math.log10(resolution)) + 1
    : SIGNIFICANT;
  const text = amountFormat(Math.min(MOST_SIGNIFICANT, Math.max(SIGNIFICANT, resolved))).format(size);
  return `${v < 0 ? MINUS : ""}${withUnit(text, unit)}`;
}

const ORDINAL_SUFFIX = ["th", "st", "nd", "rd"];

// toFixed accepts at most this many decimals.
const MAX_DECIMALS = 100;

/** @param {string} text */
const isOpenPercent = (text) => Number(text) > 0 && Number(text) < 100;

/**
 * A percentile as an ordinal: whole numbers up to the 99th, one decimal above it. Where that would
 * print 0 or 100 for a p strictly between 0 and 1 (below the 0.5th percentile, from the 99.95th),
 * it adds decimals until the printed percentile lies strictly between 0 and 100, so the text is
 * never `0th` or `100th` and `parseLine` reads it back as the printed digits divided by 100. The
 * widening reaches every p in float64 from 1e-100 up to the largest double below 1.
 * @param {number} p
 * @returns {string}
 */
export function ordinal(p) {
  const percent = p * 100;
  let decimals = p > 0.99 ? 1 : 0;
  let text = percent.toFixed(decimals);
  while (percent > 0 && percent < 100 && !isOpenPercent(text) && decimals < MAX_DECIMALS) {
    decimals += 1;
    text = percent.toFixed(decimals);
  }
  const digits = text.replace(/\.0$/, "");
  const v = Number(digits);
  const n = Math.round(v);
  const teen = n % 100 >= 11 && n % 100 <= 13;
  const suffix = v !== n || teen ? "th" : (ORDINAL_SUFFIX[n % 10] ?? "th");
  return `${digits}${suffix}`;
}

// A starting amount keeps this share of the axis clear below its top: 0.05 decades on log10.
const TOP_ROOM = 0.05;

/**
 * A starting amount that lies inside the axis, so some of the tail past it is drawn and the slider
 * can move right. On log10 a value on or past the axis's top becomes the largest 1, 2 or 5 times a
 * power of ten just below the top; on linear, the largest multiple of the axis's 1-2-5 step for
 * five ticks that lies below it.
 * @param {number} value
 * @param {AmountAxis} axis
 * @returns {number}
 */
export function amountInsideAxis(value, axis) {
  if (axis.scale === "linear") {
    const room = axis.max - TOP_ROOM * (axis.max - axis.min);
    if (value < room) return value;
    const ticks = niceTicks(axis.min, room, 5);
    return ticks[ticks.length - 1];
  }
  const room = axis.max - TOP_ROOM;
  if (Math.log10(value) < room) return value;
  const decade = Math.floor(room);
  return [5, 2, 1].map((m) => m * 10 ** decade).find((v) => Math.log10(v) <= room) ?? 10 ** decade;
}

/**
 * Clamps a point in the axis coordinate (log10 of the amount, or the amount on a linear axis) onto
 * the axis; `pinned` is true when the clamp moved it.
 * @param {number} t
 * @param {Pick<AmountAxis, "min" | "max">} axis
 * @returns {{t: number, pinned: boolean}}
 */
export function pinToAxis(t, axis) {
  const at = Math.min(Math.max(t, axis.min), axis.max);
  return { t: at, pinned: at !== t };
}
