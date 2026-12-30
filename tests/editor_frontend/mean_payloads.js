// @ts-nocheck
/**
 * Hand-made /report bodies for the mean cards (Mean reliability, Exceedance reliability, Edit
 * against fit), in the shapes `api/contracts.js` types (`MeanStats`, `ExceedanceStats`,
 * `CompareStats`), until the Python fixture holds them. Each is drawn from a seeded generator and
 * is consistent with itself: a step is flagged exactly when it leaves its band, and `outside`
 * counts them. A calm set stays near the diagonal; `wrong` lifts the top steps; `counts` is a
 * count family with steps of no events.
 */

function generator(seed) {
  let state = seed % 2147483647 || 1;
  return () => (state = (state * 16807) % 2147483647) / 2147483647;
}

const normal = (u) => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());

/** A body's common head: available, its flag and the counts the face reads. */
const head = (outside, cells) => ({ available: true, reason: null, flagged: outside > 0, outside, cells });

/**
 * A staircase of `steps` steps over predictions from `lo` to `hi` (log spaced), each step's rows
 * from `u`; `lift(i)` multiplies a step's height, `zeroBelow` empties the lowest steps (counts).
 */
function staircase(u, { steps, lo, hi, lift = () => 1, cv = 0.6, zeroBelow = 0, count = false }) {
  const edges = Array.from({ length: steps + 1 }, (_, i) => lo * (hi / lo) ** (i / steps));
  const x_lo = edges.slice(0, -1);
  const x_hi = edges.slice(1).map((v, i) => (i === steps - 1 ? v : v * 0.999));
  const rows = x_lo.map(() => 120 + Math.floor(u() * 400));
  const mid = x_lo.map((v, i) => Math.sqrt(v * x_hi[i]));
  const sd = count ? mid.map((m, i) => Math.sqrt(m / rows[i])) : rows.map((r, i) => (cv * mid[i]) / Math.sqrt(r));
  const recalibrated = mid.map((m, i) => (i < zeroBelow ? 0 : Math.max(count ? 0 : m * 0.05, m * lift(i) + 0.5 * sd[i] * normal(u))));
  // A band that holds for the whole staircase: about three of each step's SDs.
  const lower = mid.map((m, i) => m - 3 * sd[i]);
  const upper = mid.map((m, i) => m + 3 * sd[i]);
  const flagged = recalibrated.map((v, i) => v < lower[i] || v > upper[i]);
  return {
    blocks: {
      x_lo, x_hi, recalibrated, weight: rows, rows, actual: recalibrated.map((v, i) => v * rows[i]),
      expected: mid.map((m, i) => m * rows[i]), zero: recalibrated.map((v) => v === 0), lower, upper, flagged,
    },
    outside: flagged.filter(Boolean).length,
  };
}

/** A weight strip of 40 bins over the staircase's predictions. */
function strip(blocks, log) {
  const lo = blocks.x_lo[0];
  const hi = blocks.x_hi.at(-1);
  const edges = Array.from({ length: 41 }, (_, i) => (log ? lo * (hi / lo) ** (i / 40) : lo + ((hi - lo) * i) / 40));
  const weight = edges.slice(1).map((_, i) => 10 + 30 * Math.sin((Math.PI * (i + 0.5)) / 40));
  return { edges, weight, log };
}

/** The library's reliability JSON around `stairs`, with its score parts. */
function reliability(stairs, { score, unit = "per row", pearson = null, luck = 0.12, mcb = 0.08 }) {
  const n_rows = stairs.blocks.rows.reduce((t, r) => t + r, 0);
  return {
    kind: "mean_reliability", schema_version: 1, blocks: stairs.blocks, band_level: 0.95, band_source: "holdout_predictive",
    score, mean_score: 1.24, mcb, dsc: 0.31, unc: 1.47, r_star: 0.004, mcb_luck: luck, mcb_p: mcb > luck ? 0.01 : 0.4,
    unit, weight_reading: "", pearson_dispersion: pearson, outside: stairs.outside, n_rows, n_redraws: 99, seed: 42, notes: [],
  };
}

/** Mean reliability's body for the set `name`. */
export function meanBody(name = "calm", seed = 7) {
  const u = generator(seed + name.length * 13);
  const counts = name === "counts";
  const stairs = counts
    ? staircase(u, { steps: 18, lo: 0.004, hi: 0.6, zeroBelow: 2, count: true })
    : staircase(u, { steps: 25, lo: 1400, hi: 6200, lift: name === "wrong" ? (i) => (i > 18 ? 1.3 : 1) : () => 1 });
  const rel = reliability(stairs, {
    score: counts ? "Poisson deviance" : "Gamma deviance", pearson: counts ? 1.02 : 1.4,
    mcb: name === "wrong" ? 0.25 : 0.08,
  });
  return {
    ...head(stairs.outside, stairs.blocks.recalibrated.length),
    level_source: name === "train" ? "known" : "simulated", n_draws: 99, level_note: null,
    reliability: rel, strip: strip(stairs.blocks, true),
    response: counts ? { kind: "count", suggested: [1, 2, 3] } : { kind: "amount", suggested: [2600, 9100, 25000] },
    score_label: counts ? "Poisson deviance" : "Gamma deviance", unit_label: "per row", notes: [],
  };
}

/** Exceedance reliability's body at 25,000 for the set `name`. */
export function exceedanceBody(name = "calm", seed = 11) {
  const u = generator(seed + name.length * 17);
  const stairs = staircase(u, {
    steps: 14, lo: 0.002, hi: 0.35, count: true, lift: name === "wrong" ? (i) => (i > 10 ? 1.6 : 1) : () => 1,
  });
  return {
    ...head(stairs.outside, stairs.blocks.recalibrated.length),
    level_source: "simulated", n_draws: 99, level_note: null,
    reliability: reliability(stairs, { score: "Brier score", luck: 0.00012, mcb: name === "wrong" ? 0.0004 : 0.00015 }),
    strip: strip(stairs.blocks, false), threshold: 25000, event_label: "at least 25,000",
    score_label: "Brier score", unit_label: "per row", notes: [],
  };
}

/** A Murphy diagram over `grid`, the edit `a` and the fit `b` from `u`, `gap` the edit's cost. */
function murphy(u, grid, { level = 0.5, functional = "mean", gap = 0.004, supT = 2.9 }) {
  const shape = grid.map((t, i) => Math.sin((Math.PI * (i + 1)) / (grid.length + 1)));
  const b = shape.map((v) => 0.05 + 0.2 * v);
  const difference = shape.map((v, i) => gap * v * (1 + 0.6 * Math.sin(i / 7)) + 0.0006 * normal(u));
  const a = b.map((v, i) => v + difference[i]);
  const difference_se = shape.map((v) => 0.0012 + 0.002 * v);
  return {
    kind: "murphy", schema_version: 1, level, n_observations: 8846, thresholds: grid, a, b, difference, difference_se,
    functional, sup_t: supT, unit: "per row",
  };
}

const SWEEP = [0, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2];

/** Edit against fit's body for the set `name`: `counts` has no quantile mode, `split` a split, `median` no mean mode. */
export function compareBody(name = "edited", seed = 23) {
  const u = generator(seed + name.length * 19);
  const counts = name === "counts";
  const grid = Array.from({ length: counts ? 61 : 101 }, (_, i) => (counts ? 0.01 + i * 0.05 : 500 * (40 ** (i / 100))));
  const levels = [0.5, 0.75, 0.9, 0.95];
  const split = name === "split";
  // Each group of the split: its label, rows and weight, and its difference under a score.
  const segments = (/** @type {(i: number) => number} */ gap) => [2019, 2020, 2021, 2022].map((year, i) => ({
    label: String(year), n: 2000 + i * 100, weight: 2000 + i * 100, mean_diff: gap(i), se: 0.08, t: gap(i) / 0.08,
  }));
  const curves = Object.fromEntries(levels.map((level) => [String(level), {
    ...murphy(u, grid, { level, functional: "quantile", gap: 0.003 * level }),
    total: { mean_diff: 0.002 * level, se: 0.001, t: 2 * level, n: 8846 },
    ...(split ? { segments: segments((i) => 0.01 * level * (i + 1)) } : {}),
  }]));
  const median = name === "median";
  const by = split ? { column: "year", kind: "levels", segments: segments((i) => 0.1 * (i - 1)) } : null;
  return {
    available: true, reason: null, flagged: false, outside: 0, cells: grid.length,
    fitted_rows: name === "train", score: counts ? "poisson_deviance" : "gamma_deviance",
    score_label: counts ? "Poisson deviance" : "Gamma deviance", unit_label: "per row",
    overall: { mean_diff: 0.219, se: 0.097, t: 2.26, n: 8846 },
    power_sweep: SWEEP.map((power) => ({
      power, score: power === 0 ? "squared error" : `Tweedie deviance, power ${power}`, mean_diff: 0.2 + 0.01 * power, se: 0.1,
      t: 2 + 0.1 * power, defined: true, heavy_tail: power === 0, note: power === 0 ? "heavy tail" : null,
    })),
    mean: median ? null : murphy(u, grid, {}),
    ...(median ? { power_sweep: [], mean_reason: "Mean mode is left out: this model's family predicts a median, not a mean." } : {}),
    quantile: counts ? null : { levels, curves },
    quantile_reason: counts ? "Quantile mode is left out for counts: their quantiles take one or two values, so the chart would be one or two steps." : null,
    by, notes: [],
  };
}

/** Each mean card's body maker, by report. */
export const MEAN_BODIES = { check_mean: meanBody, check_exceedance: exceedanceBody, check_compare: compareBody };
