// @ts-nocheck
/**
 * Hand-made /report payloads for the graphs PR C adds, in the shape `api/contracts.js` types
 * (`ResidualsStats`, `ResidualMapStats`, `WormStats`). Each is drawn from a seeded generator, and
 * every band, flag and count in it is computed from its own values, so a body is consistent with
 * itself: a value is outside exactly when it leaves its band. A model that fits keeps its values
 * near the null; a wrong one moves the skewness (`wrong`) or the mean (`wrong_mean`).
 */

import { MEAN_BODIES } from "./mean_payloads.js";

/** A seeded uniform generator (Park and Miller's minimal standard). */
function generator(seed) {
  let state = seed % 2147483647 || 1;
  return () => (state = (state * 16807) % 2147483647) / 2147483647;
}

/** A standard normal draw from two uniforms (Box and Muller). */
const normal = (u) => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());

const Z_CUT = 3.0;
const MOMENT_MIN_ROWS = 8;

/**
 * One Residuals panel of `bins` bins, from `u`, with `shift` added to each moment named: the
 * predicted Mean's (`role` "prediction") or an input's.
 */
function residualPanel(u, name, axis, shift, role = "input") {
  const k = axis.levels ? axis.levels.length : axis.edges.length - 1;
  const n = Array.from({ length: k }, (_, i) => (i === 0 ? 6 : 30 + Math.floor(u() * 90)));
  const mean = n.map((rows) => normal(u) / Math.sqrt(rows) + (shift.mean ?? 0));
  const sd = n.map((rows) => (rows < 2 ? null : 1 + normal(u) / Math.sqrt(2 * rows) + (shift.sd ?? 0)));
  const skew = n.map((rows) => (rows < 3 ? null : normal(u) * Math.sqrt(6 / rows) + (shift.skew ?? 0)));
  const mean_half = n.map((rows) => Z_CUT / Math.sqrt(rows));
  const sd_lower = n.map((rows) => (rows < 2 ? null : Math.max(0, 1 - Z_CUT / Math.sqrt(2 * rows))));
  const sd_upper = n.map((rows) => (rows < 2 ? null : 1 + Z_CUT / Math.sqrt(2 * rows)));
  const skew_half = n.map((rows) => (rows < MOMENT_MIN_ROWS ? null : Z_CUT * Math.sqrt(6 / rows)));
  const out = (values, lo, hi) => values.flatMap((v, i) => (v !== null && lo[i] !== null && (v < lo[i] || v > hi[i]) ? [i] : []));
  return {
    role, name, ...axis, n, mean, sd, skew, mean_half, sd_lower, sd_upper, skew_half,
    outside: {
      mean: out(mean, mean_half.map((h) => -h), mean_half),
      sd: out(sd, sd_lower, sd_upper),
      skew: out(skew, skew_half.map((h) => (h === null ? null : -h)), skew_half),
    },
  };
}

/** A Residuals by input body for the fixture set `name`. */
export function residualsBody(name, seed = 7) {
  const u = generator(seed);
  const shift = name === "wrong" ? { skew: 1.6 } : name === "wrong_mean" ? { mean: 0.45 } : {};
  const panels = [
    residualPanel(u, "Predicted Mean", { edges: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], levels: null }, shift, "prediction"),
    residualPanel(u, "age", { edges: [18, 22, 26, 30, 35, 40, 47, 55, 63, 72, 85], levels: null }, shift),
    residualPanel(u, "group", { edges: null, levels: ["A", "B", "C", "D"] }, {}),
  ];
  const counts = { mean: 0, sd: 0, skew: 0 };
  let cells = 0;
  for (const panel of panels) {
    for (const moment of ["mean", "sd", "skew"]) counts[moment] += panel.outside[moment].length;
    cells += panel.mean_half.length + panel.sd_lower.filter((v) => v !== null).length + panel.skew_half.filter((v) => v !== null).length;
  }
  const outside = counts.mean + counts.sd + counts.skew;
  const worst = outside === 0 ? null : ["mean", "sd", "skew"].reduce((most, m) => (counts[m] > counts[most] ? m : most), "mean");
  return { available: true, reason: null, flagged: outside > 0, outside, cells, panels, worst, level_note: null };
}

/** A Residual map body of a numeric input across and a levelled one up, `planted` in one corner. */
export function residualMapBody(name, seed = 11) {
  const u = generator(seed);
  const x_edges = [18, 25, 32, 40, 48, 57, 66, 75, 85];
  const y_levels = ["A", "B", "C", "D", "E"];
  const zBand = 3.23;
  const count = [];
  const mean = [];
  const z = [];
  for (let i = 0; i < x_edges.length - 1; i++) {
    count.push([]);
    mean.push([]);
    z.push([]);
    for (let j = 0; j < y_levels.length; j++) {
      const rows = i === 0 && j === 0 ? 0 : 12 + Math.floor(u() * 40);
      const planted = name === "wrong_mean" && i >= 6 && j >= 3 ? 0.9 : 0;
      const m = rows === 0 ? null : normal(u) / Math.sqrt(rows) + planted;
      count[i].push(rows);
      mean[i].push(m);
      z[i].push(m === null ? null : m * Math.sqrt(rows));
    }
  }
  const outside = [];
  for (const [i, column] of z.entries()) for (const [j, v] of column.entries()) if (v !== null && Math.abs(v) >= zBand) outside.push([i, j]);
  return {
    available: true, reason: null, flagged: outside.length > 0, outside: outside.length, outside_cells: outside,
    cells: (x_edges.length - 1) * y_levels.length - 1,
    inputs: ["age", "group"], x_edges, x_levels: null, x_keys: null, y_edges: null, y_levels, y_keys: y_levels.map((level) => `str:${level}`),
    count, mean, z, z_band: zBand, level_note: null,
  };
}

/** The normal quantile of `p` (Acklam's rational approximation, to about 1e-9). */
function probit(p) {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const tail = (q) => (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  if (p < 0.02425) return tail(Math.sqrt(-2 * Math.log(p)));
  if (p > 1 - 0.02425) return -tail(Math.sqrt(-2 * Math.log(1 - p)));
  const q = p - 0.5;
  const r = q * q;
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

/** A worm plot body, a panel per level, the last one's tail heavier in `wrong`. */
export function wormBody(name, seed = 13) {
  const u = generator(seed);
  const levels = ["A", "B", "C"];
  const panels = levels.map((label, g) => {
    const rows = 40 + 20 * g;
    const z = Array.from({ length: rows }, (_, i) => probit((i + 0.5) / rows));
    const heavy = name === "wrong" && g === levels.length - 1 ? 0.35 : 0;
    const deviation = z.map((q) => normal(u) * 0.06 + heavy * q * Math.abs(q) / 4);
    const half = z.map((q) => 2.8 * Math.sqrt((0.5 * 0.5) / rows) / Math.max(0.05, Math.exp(-q * q / 2) / Math.sqrt(2 * Math.PI)) / 2.5);
    const band_lower = half.map((h) => -h);
    const band_upper = half;
    const outside = deviation.filter((v, i) => v < band_lower[i] || v > band_upper[i]).length;
    return { label, key: `str:${label}`, n: rows, z, deviation, band_lower, band_upper, outside };
  });
  const q_statistics = [...panels.map((panel) => ({
    group: panel.label, n: panel.n, mean_z: normal(u), variance_z: normal(u), skewness_z: normal(u),
    kurtosis_z: panel.outside > 0 ? 3.4 : normal(u), extreme: {}, flagged: panel.outside > 0,
  })), { group: "all", n: panels.reduce((t, p) => t + p.n, 0), mean_z: 0.1, variance_z: -0.2, skewness_z: 0.3, kurtosis_z: 0.4, extreme: {}, flagged: false }];
  const outside = panels.reduce((t, p) => t + p.outside, 0);
  return {
    available: true, reason: null, flagged: outside > 0, outside, cells: panels.reduce((t, p) => t + p.n, 0),
    input: "group", panels, q_statistics, q_band: 2.8, level_note: null,
  };
}

const BODIES = { check_residuals: residualsBody, check_residual_map: residualMapBody, check_worm: wormBody, ...MEAN_BODIES };

/**
 * A /report payload of `report` for the fixture set `name`: on Validation rows, comparing an edit
 * (with the fit's own body beside it) only in the `edited` set.
 */
export function graphPayload(report, name = "calm") {
  const body = BODIES[report];
  // Edit against fit is one body, the edit against the fit, so it has no fitted body of its own,
  // and a model as fitted has nothing to compare.
  if (report === "check_compare") {
    const compares = ["edited", "split", "counts", "train"].includes(name);
    const split = name === "train" ? { label: "Train", n_obs: 6000, name: "train" } : { label: "Validation", n_obs: 8846, name: "validation" };
    const edited = compares ? body(name) : { available: false, reason: NO_EDIT, flagged: false, outside: 0, cells: 0 };
    return { report, available: true, reason: null, compares_edit: compares, split, models: { edited, original: null } };
  }
  const compares = name === "edited";
  return {
    report, available: true, reason: null, compares_edit: compares,
    split: { label: "Validation", n_obs: name.startsWith("wrong") ? 1000 : 200, name: "validation" },
    models: { edited: body(name), original: compares ? body("calm", 101) : null },
  };
}

/** Edit against fit's sentence where the model is as fitted. */
export const NO_EDIT = "There is nothing to compare: the current model is the original. Change it in the Editor and this view shows where these rows prefer the current model or the original.";
