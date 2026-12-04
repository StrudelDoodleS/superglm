// @ts-nocheck
/**
 * Hand-made /report payloads for CRPS by threshold (Calibration by threshold, and Edit against
 * fit's By threshold facet), in the shapes `api/contracts.js` types (`ThresholdCalibrationStats`,
 * `ThresholdCompareStats`), until the Python fixture holds them. Each is consistent with itself:
 * `outside` counts exactly the thresholds whose MCB is above its luck line, UNC is the events'
 * own Brier score (0 below the smallest outcome and from the largest on), and the totals add up.
 *
 * `amounts` reads 200 thresholds from 0, geometric above it; `wrong` lifts MCB past the luck
 * line at high values; `counts` reads whole numbers 0 … `top` with outcomes up to `largest`;
 * `line` is a law on the whole line, its thresholds below 0 too.
 */

function generator(seed) {
  let state = seed % 2147483647 || 1;
  return () => (state = (state * 16807) % 2147483647) / 2147483647;
}

/** The thresholds of each set. */
function grid(name, { top = 40 } = {}) {
  if (name === "counts") return Array.from({ length: top + 1 }, (_, k) => k);
  if (name === "line") return Array.from({ length: 200 }, (_, i) => -50 + i * 0.5);
  return [0, ...Array.from({ length: 199 }, (_, i) => 100 * 10_000 ** (i / 198))];
}

/** A share of rows at most each threshold, rising from 0 to 1 over the outcomes' range. */
function shares(z, name, largest) {
  if (name === "counts") return z.map((k) => (k >= largest ? 1 : 1 - 0.6 ** (k + 1)));
  if (name === "line") return z.map((v) => 1 / (1 + Math.exp(-v / 8)));
  return z.map((v) => (v === 0 ? 0 : 1 - Math.exp(-((v / 5000) ** 0.8))));
}

/**
 * The library's scores JSON for one model (or a pair, with `pair`).
 * @param {string} name @param {{pair?: boolean, top?: number, largest?: number, lift?: number, seed?: number}} options
 */
export function thresholdScores(name = "amounts", { pair = false, top = 40, largest = 6, lift = 1, seed = 5 } = {}) {
  const u = generator(seed);
  const z = grid(name === "wrong" ? "amounts" : name, { top });
  const p = shares(z, name, largest);
  const unc = p.map((q) => q * (1 - q));
  const luck = unc.map((v) => 0.06 * v + 1e-7);
  const high = (i) => (name === "wrong" && i > z.length * 0.7 ? 3 * lift : 0.4);
  const mcb = unc.map((v, i) => (v === 0 ? 0 : luck[i] * (high(i) + 0.3 * u())));
  const dsc = unc.map((v) => 0.2 * v);
  const brierA = unc.map((v, i) => v + mcb[i] - dsc[i]);
  const brierB = brierA.map((v, i) => v + (i % 7 === 0 ? -1 : 1) * 0.002 * unc[i]);
  const difference = brierA.map((v, i) => v - brierB[i]);
  const outside = mcb.filter((m, i) => m > luck[i]).length;
  const totals = {
    a: { crps: 812.4, area: 812.3, gap: 0.1, mcb: 12.1, dsc: 40.2, unc: 840.4, mcb_luck: 4.95, mcb_p: 0.025, mcb_on_thresholds: 12.0, outside },
    ...(pair ? { b: { crps: 811.2, area: 811.1, gap: 0.1 } } : {}),
  };
  return {
    kind: "threshold_scores", schema_version: 1, z, brier_a: brierA, brier_b: pair ? brierB : null,
    difference: pair ? difference : null, difference_se: pair ? unc.map((v) => 0.0015 * v + 1e-9) : null, sup_t: pair ? 2.9 : null,
    unc: pair ? null : unc, mcb_a: pair ? null : mcb, dsc_a: pair ? null : dsc, luck_a: pair ? null : luck,
    mcb_b: null, dsc_b: null, luck_b: null, totals, n_rows: 8846, weight_reading: "unit", lattice: name === "counts",
    clusters: null, n_redraws: pair ? null : 39, alpha: 0.05, seed: 42, averaged: "per_row", notes: [],
  };
}

/**
 * Where `scores`' MCB is above its luck line, as the body says it (`above_luck`): the lowest and
 * highest threshold above, the stretches they make, and the share of rows from the one to the
 * other, read off the set's shares at most each threshold. Null where none is above.
 */
export function aboveLuck(scores, name = "amounts", { largest = 6 } = {}) {
  const { z, mcb_a: mcb, luck_a: luck } = scores;
  const where = z.flatMap((_, i) => (mcb[i] > luck[i] ? [i] : []));
  if (!where.length) return null;
  const p = shares(z, name === "wrong" ? "amounts" : name, largest);
  const [first, last] = [where[0], where.at(-1)];
  const stretches = 1 + where.filter((i, k) => k > 0 && i - where[k - 1] > 1).length;
  return { low: z[first], high: z[last], stretches, share: p[last] - (first > 0 ? p[first - 1] : 0) };
}

/** Calibration by threshold's body for the set `name`. */
export function calibrationBody(name = "amounts", options = {}) {
  const scores = thresholdScores(name, options);
  const outside = scores.totals.a.outside;
  return {
    available: true, reason: null, flagged: outside > 0, outside, cells: scores.z.length, scores,
    level_source: "simulated", n_draws: 39, level_note: null, unit_label: "per row",
    kind: name === "counts" ? "count" : "amount", notes: [], above_luck: aboveLuck(scores, name, options),
  };
}

/** Edit against fit's By threshold body for the set `name`, with a split by year when `split`. */
export function thresholdCompareBody(name = "amounts", { split = false, ...options } = {}) {
  const scores = thresholdScores(name, { ...options, pair: true });
  const segments = [2019, 2020, 2021].map((year, i) => ({
    label: String(year), n: 2900 + i, weight: 2900 + i, mean_diff: 0.0012 * (i - 1), se: 0.0005, t: 2.4 * (i - 1),
  }));
  return {
    available: true, reason: null, flagged: false, outside: 0, cells: scores.z.length, fitted_rows: false, scores,
    overall: { mean_diff: 0.0012, se: 0.0004, t: 3.0, n: 8846 },
    by: split ? { column: "year", kind: "levels", segments } : null, notes: [],
  };
}

/** A /report payload around `body`: the model in force alone, on Validation. */
export function thresholdPayload(report, body, { comparesEdit = true } = {}) {
  return {
    report, available: true, reason: null, compares_edit: comparesEdit,
    split: { name: "validation", label: "Validation", n_obs: 8846, rows_id: 1 },
    models: { edited: body, original: null },
  };
}
