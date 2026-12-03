// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { checkScene, nearestMark } from "../../src/superglm/editor/app/chart/check_plots.js";
import { COLUMN, PREFERS, staircaseSteps } from "../../src/superglm/editor/app/chart/mean_plots.js";
import { clipPolygon, clipPolyline, linear, polyline } from "../../src/superglm/editor/app/chart/scene_kit.js";
import { graphPayload } from "./graph_payloads.js";
import { compareBody, exceedanceBody, meanBody } from "./mean_payloads.js";
import { neutralCopy } from "./neutral_copy.js";

const BOX = { width: 720, height: 420 };
const THUMB = { width: 160, height: 62, thumb: true };
const OFF = { compare: false, highlight: false };
const ON = { compare: false, highlight: true };

/** A payload around one edited body, and the fit's when given. */
const payload = (report, edited, original = null) => ({
  report, available: true, reason: null, compares_edit: original !== null,
  split: { name: "validation", label: "Validation", n_obs: 8846 }, models: { edited, original },
});

/** A Mean reliability body from its steps: [x_lo, x_hi, height, rows, lower, upper], and `count`. */
function stairBody(steps, { count = false, expected = null } = {}) {
  const col = (k) => steps.map((s) => s[k]);
  const flagged = steps.map((s) => s[2] < s[4] || s[2] > s[5]);
  return {
    available: true, reason: null, flagged: flagged.some(Boolean), outside: flagged.filter(Boolean).length, cells: steps.length,
    reliability: {
      blocks: {
        x_lo: col(0), x_hi: col(1), recalibrated: col(2), weight: col(3), rows: col(3),
        actual: steps.map((s) => s[2] * s[3]), expected: expected ?? steps.map((s) => s[0] * s[3]),
        zero: steps.map((s) => s[2] === 0), lower: col(4), upper: col(5), flagged,
      },
      band_level: 0.95, band_source: "holdout_predictive", score: "Gamma deviance", mean_score: 1, mcb: 0.1, dsc: 0.2, unc: 1.1,
      r_star: 0.01, mcb_luck: 0.05, mcb_p: 0.01, unit: "per row", weight_reading: "", pearson_dispersion: 1, outside: 0,
      n_rows: 1000, n_redraws: 99, seed: 42, notes: [],
    },
    strip: null, response: { kind: count ? "count" : "amount", suggested: [] }, score_label: "Gamma deviance", unit_label: "per row", notes: [],
  };
}

/** Every number written in a path. */
const numbers = (d) => (d.match(/-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|NaN|Infinity/g) ?? []).map(Number);

/** A path's subpaths, as px points (absolute M, L, H, V and Z). */
function subpaths(d) {
  const tokens = d.trim().split(/\s+/).filter(Boolean);
  const out = [];
  for (let i = 0; i < tokens.length;) {
    const command = tokens[i++];
    const pen = out.at(-1)?.at(-1);
    if (command === "M") out.push([[Number(tokens[i++]), Number(tokens[i++])]]);
    else if (command === "L") out.at(-1).push([Number(tokens[i++]), Number(tokens[i++])]);
    else if (command === "H") out.at(-1).push([Number(tokens[i++]), pen[1]]);
    else if (command === "V") out.at(-1).push([pen[0], Number(tokens[i++])]);
    else if (command === "Z") out.at(-1).push(out.at(-1)[0]);
  }
  return out;
}

/** The closed polygons of a band path, as px points. */
const polygons = (d) => subpaths(d);

/** Whether (x, y) lies inside any of `shapes` (even-odd ray cast). */
function inside(shapes, x, y) {
  return shapes.some((points) => {
    let hit = false;
    for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
      const [[xi, yi], [xj, yj]] = [points[i], points[j]];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
    }
    return hit;
  });
}

const layer = (scene, role) => scene.layers.find((l) => l.role === role)?.d ?? "";

test("no vertex is at or below zero on a log axis: a band edge there runs to the axis floor", () => {
  // Counts with a step of no events and band edges at and below zero.
  const body = stairBody([[0.01, 0.02, 0, 300, -0.01, 0.03], [0.02, 0.05, 0.03, 400, 0, 0.06], [0.05, 0.2, 0.12, 500, 0.08, 0.16]], { count: true });
  for (const box of [BOX, THUMB]) {
    const scene = checkScene("check_mean", payload("check_mean", body), box, ON);
    for (const { role, d } of scene.layers) {
      for (const v of numbers(d)) assert.ok(Number.isFinite(v), `${role}: ${v}`);
    }
    if (box.thumb) continue;
    const plot = scene.zoom.plots[0];
    const floor = Math.max(...plot.y);
    // The band's lowest vertex is the axis floor, never below it.
    const band = polygons(layer(scene, "band")).flat();
    assert.ok(Math.abs(Math.max(...band.map(([, y]) => y)) - floor) < 0.02, `band reaches ${Math.max(...band.map(([, y]) => y))}, floor ${floor}`);
  }
});

test("the band encloses exactly the steps the body calls inside, and Highlight colours only those outside", () => {
  for (const name of ["calm", "wrong"]) {
    const body = meanBody(name);
    const steps = staircaseSteps(body.reliability);
    const scene = checkScene("check_mean", payload("check_mean", body), BOX, ON);
    const band = polygons(layer(scene, "band"));
    assert.equal(scene.marks.length, steps.length);
    for (const [i, mark] of scene.marks.entries()) {
      assert.equal(inside(band, mark.x, mark.y), !steps[i].flagged, `${name} step ${i}: ${mark.text}`);
      assert.equal(mark.text.endsWith(" · outside"), steps[i].flagged, mark.text);
    }
    assert.equal(Boolean(layer(scene, "outside")), steps.some((s) => s.flagged), name);
    assert.equal(layer(checkScene("check_mean", payload("check_mean", body), BOX, OFF), "outside"), "");
  }
});

test("the zero strip holds exactly the steps of no events, below the plot's foot", () => {
  const body = meanBody("counts");
  const steps = staircaseSteps(body.reliability);
  assert.ok(steps.some((s) => s.zero) && steps.some((s) => !s.zero));
  const scene = checkScene("check_mean", payload("check_mean", body), BOX, OFF);
  const foot = Math.max(...scene.zoom.plots[0].y);
  for (const [i, mark] of scene.marks.entries()) assert.equal(mark.y > foot, steps[i].height === 0, mark.text);
  assert.ok(scene.labels.some((l) => l.text === "0" && l.y - 4 > foot));
  // Amounts with no step of no events have no strip.
  const amounts = checkScene("check_mean", payload("check_mean", meanBody("calm")), BOX, OFF);
  assert.ok(amounts.marks.every((m) => m.y <= Math.max(...amounts.zoom.plots[0].y) + 1e-6));
});

test("a step reads its predictions, its height, its rows and its band; a step of no events its weight and expected", () => {
  const body = stairBody([[1950, 2310, 2640, 412, 2020, 2580], [2310, 2900, 2600, 380, 2350, 2950]]);
  const scene = checkScene("check_mean", payload("check_mean", body), BOX, OFF);
  assert.deepEqual(scene.marks.map((m) => m.text), [
    "Predicted 1,950 to 2,310 · actual 2,640 · 412 rows · band 2,020 to 2,580 · outside",
    "Predicted 2,310 to 2,900 · actual 2,600 · 380 rows · band 2,350 to 2,950",
  ]);
  const zero = stairBody([[0.004, 0.006, 0, 312, 0, 0.02], [0.006, 0.05, 0.03, 300, 0.01, 0.05]], { count: true, expected: [1.7, 9] });
  assert.equal(checkScene("check_mean", payload("check_mean", zero), BOX, OFF).marks[0].text,
    "Predicted 0.004 to 0.006 · 0 events · weight 312 · expected 1.7");
});

test("a light end step beyond the axes is drawn at the plot's edge and still read out", () => {
  // The last step holds under 1% of the weight, far above the rest.
  const body = stairBody([[100, 200, 150, 5000, 120, 180], [200, 400, 300, 5000, 250, 350], [400, 800, 9000, 10, 300, 900]]);
  const scene = checkScene("check_mean", payload("check_mean", body), BOX, OFF);
  const top = Math.min(...scene.zoom.plots[0].y);
  assert.equal(scene.marks.length, 3);
  assert.ok(Math.abs(scene.marks[2].y - top) < 1e-6, `${scene.marks[2].y} at the top ${top}`);
  assert.equal(nearestMark(scene.marks, scene.marks[2].x, top + 3), 2);
});

test("under Compare the fit's staircase is drawn grey beside the edit's, each step naming its model", () => {
  const p = { ...payload("check_mean", meanBody("wrong"), meanBody("calm", 101)), compares_edit: true };
  const scene = checkScene("check_mean", p, BOX, { compare: true, highlight: false });
  assert.ok(layer(scene, "original") && layer(scene, "line"));
  const named = scene.marks.map((m) => m.text.split(" · ")[0]);
  assert.equal(named.filter((t) => t === "As fitted").length, staircaseSteps(p.models.original.reliability).length);
  assert.equal(named.filter((t) => t === "As edited").length, staircaseSteps(p.models.edited.reliability).length);
  // The band is the edit's alone, and Compare off draws no fit.
  assert.equal(layer(checkScene("check_mean", p, BOX, OFF), "original"), "");
});

test("a staircase at 2,000 steps is still a handful of paths, one mark a step", () => {
  const steps = Array.from({ length: 2000 }, (_, i) => {
    const lo = 100 * 1.002 ** i;
    return [lo, lo * 1.0019, lo * 1.001, 50, lo * 0.9, lo * 1.1];
  });
  const scene = checkScene("check_mean", payload("check_mean", stairBody(steps)), BOX, ON);
  assert.ok(scene.layers.length <= 6, scene.layers.map((l) => l.role).join());
  assert.equal(scene.marks.length, 2000);
  assert.ok(scene.marks.every((m, i) => i === 0 || m.x >= scene.marks[i - 1].x));
});

test("nearestMark returns the step or cut-off under the pointer", () => {
  const mean = checkScene("check_mean", payload("check_mean", meanBody("calm")), BOX, OFF);
  for (const i of [0, 7, mean.marks.length - 1]) assert.equal(nearestMark(mean.marks, mean.marks[i].x + 0.5, mean.marks[i].y), i);
  const compare = checkScene("check_compare", graphPayload("check_compare", "edited"), BOX, OFF);
  const lower = compare.marks.filter((m) => m.text.startsWith("Cut-off"));
  const pick = lower[40];
  assert.equal(compare.marks[nearestMark(compare.marks, pick.x, pick.y)], pick);
});

test("thumbnails draw the staircase with its band and diagonal, and the difference with its band, and no text", () => {
  const mean = checkScene("check_mean", payload("check_mean", meanBody("wrong")), THUMB, ON);
  assert.deepEqual(mean.layers.map((l) => l.role).filter((r) => r !== "outside"), ["band", "reference", "line"]);
  assert.deepEqual(mean.labels, []);
  const compare = checkScene("check_compare", graphPayload("check_compare", "edited"), THUMB, ON);
  assert.deepEqual(compare.layers.map((l) => l.role), ["band", "band-inner", "reference", "line"]);
  assert.deepEqual([compare.labels, compare.band], [[], undefined]);
  for (const scene of [mean, compare]) {
    for (const { d } of scene.layers) for (const v of numbers(d)) assert.ok(v >= -0.01 && v <= 160.01, d.slice(0, 80));
    for (const mark of scene.marks) assert.ok(mark.x >= 0 && mark.x <= 160 && mark.y >= 0 && mark.y <= 62, mark.text);
  }
});

test("Exceedance reliability draws chances on linear axes in percent, whole, with no zero strip", () => {
  const scene = checkScene("check_exceedance", payload("check_exceedance", exceedanceBody("wrong")), BOX, ON);
  assert.equal(scene.zoom, null);
  assert.ok(scene.labels.filter((l) => !l.axis).every((l) => /%$/.test(l.text)), scene.labels.map((l) => l.text).join());
  assert.ok(scene.labels.some((l) => l.axis && l.text === "Share at least 25,000"));
  assert.match(scene.marks[0].text, /^Predicted [\d.]+% to [\d.]+% · actual [\d.]+% · \d+ rows · band /);
  assert.ok(layer(scene, "outside"));
});

test("Edit against fit has no outside role in either mode, and draws the diagram its mode names", () => {
  const p = graphPayload("check_compare", "edited");
  const body = p.models.edited;
  for (const mode of [{ state: "mean", level: 0.5 }, { state: "quantile", level: 0.9 }]) {
    const scene = checkScene("check_compare", p, BOX, { compare: true, highlight: true, mode });
    assert.ok(scene.layers.every((l) => !l.role.startsWith("outside")), mode.state);
    assert.deepEqual(scene.layers.map((l) => l.role).filter((r) => r.startsWith("band")), ["band", "band-inner"]);
    const curve = mode.state === "mean" ? body.mean : body.quantile.curves["0.9"];
    const cuts = scene.marks.filter((m) => m.text.startsWith("Cut-off"));
    assert.equal(cuts.length, curve.thresholds.length);
    // The difference drawn is the fit's minus the edit's: above zero these rows prefer the edit.
    for (const [i, d] of curve.difference.entries()) {
      assert.ok(cuts[i].text.endsWith(d < 0 ? PREFERS.edit : d > 0 ? PREFERS.fit : "no difference"), `${d}: ${cuts[i].text}`);
    }
    assert.ok(scene.labels.some((l) => l.text === PREFERS.edit) && scene.labels.some((l) => l.text === PREFERS.fit));
    assert.ok(scene.marks.some((m) => m.text.startsWith("As fitted · Cut-off")) && scene.marks.some((m) => m.text.startsWith("As edited · Cut-off")));
    assert.equal(scene.zoom, null);
    assert.equal(scene.band?.text, "95% band");
  }
  // A count body has no quantile mode: the quantile view draws the mean diagram.
  const counts = graphPayload("check_compare", "counts");
  const scene = checkScene("check_compare", counts, BOX, { compare: false, highlight: false, mode: { state: "quantile", level: 0.9 } });
  assert.equal(scene.marks.filter((m) => m.text.startsWith("Cut-off")).length, counts.models.edited.mean.thresholds.length);
});

test("every label and readout of the mean scenes is in neutral words", () => {
  const scenes = [
    checkScene("check_mean", payload("check_mean", meanBody("counts")), BOX, ON),
    checkScene("check_mean", { ...payload("check_mean", meanBody("wrong"), meanBody("calm")), compares_edit: true }, BOX, { compare: true, highlight: true }),
    checkScene("check_exceedance", payload("check_exceedance", exceedanceBody("calm")), BOX, ON),
    checkScene("check_compare", graphPayload("check_compare", "edited"), BOX, { compare: false, highlight: false, mode: { state: "quantile", level: 0.75 } }),
  ];
  for (const scene of scenes) {
    const text = [...scene.labels.map((l) => l.text), ...scene.marks.map((m) => m.text), scene.band?.text ?? ""].join(" | ");
    assert.deepEqual(neutralCopy(text), []);
  }
  assert.deepEqual(neutralCopy(JSON.stringify([meanBody("counts"), exceedanceBody(), compareBody("split")])), []);
});

/**
 * A staircase at the view's cap, 2,000 steps of jittered heights from 1,000 to 9,000, each with
 * a band of a fifth either side; every 97th step leaves its band, alone.
 */
function capBody() {
  let state = 4242;
  const u = () => (state = (state * 16807) % 2147483647) / 2147483647;
  const steps = Array.from({ length: 2000 }, (_, i) => {
    const [lo, hi] = [1000 * 9 ** (i / 2000), 1000 * 9 ** ((i + 1) / 2000)];
    const mid = Math.sqrt(lo * hi);
    const height = Math.min(8800, Math.max(1050, mid * (i % 97 === 50 ? 1.5 : 1 + 0.3 * (u() - 0.5))));
    return [lo, hi, height, 100, mid * 0.8, mid * 1.2];
  });
  return stairBody(steps);
}

/**
 * The pixel cells, `COLUMN` px square, that a path's lines pass through: each segment of its M, L,
 * H, V and Z commands sampled at a fortieth of a cell.
 */
function lit(d) {
  const cells = new Set();
  const segment = (a, b) => {
    const count = Math.ceil(Math.max(Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1])) / (COLUMN / 40)) + 1;
    for (let k = 0; k <= count; k++) {
      const t = k / count;
      cells.add(`${Math.floor((a[0] + t * (b[0] - a[0])) / COLUMN)},${Math.floor((a[1] + t * (b[1] - a[1])) / COLUMN)}`);
    }
  };
  for (const points of subpaths(d)) points.forEach((p, i) => segment(points[Math.max(0, i - 1)], p));
  return cells;
}

/**
 * The whole staircase and band the scene's frame places, every step drawn, as the scene drew them
 * before it kept each column's extremes: the oracle the drawing is read against.
 */
function wholeDrawing(scene, steps) {
  const { domain, plots: [{ rect, y }] } = scene.zoom;
  const plot = { left: rect.left, right: rect.right, top: y[1], bottom: y[0] };
  const sx = linear(domain.x[0], domain.x[1], plot.left, plot.right);
  const sy = linear(domain.y[0], domain.y[1], plot.bottom, plot.top);
  const edge = (v) => Math.max(plot.top - 2, Math.min(plot.bottom + 2, sy(Math.log10(v))));
  const [line, upper, lower] = [[], [], []];
  for (const s of steps) {
    const [a, b, h] = [sx(Math.log10(s.lo)), sx(Math.log10(s.end)), sy(Math.log10(s.height))];
    if (line.length > 0) line.push([a, line[line.length - 1][1]]);
    line.push([a, h], [b, h]);
    upper.push([a, edge(s.upper)], [b, edge(s.upper)]);
    lower.push([a, edge(s.lower)], [b, edge(s.lower)]);
  }
  return { plot, sx, sy, line: clipPolyline(line, plot), band: `${polyline(clipPolygon([...upper, ...lower.reverse()], plot))} Z` };
}

test("a staircase of 2,000 steps kept to each column's extremes lights the pixels the whole one does", () => {
  const body = capBody();
  const steps = staircaseSteps(body.reliability);
  const whole = checkScene("check_mean", payload("check_mean", body), BOX, ON);
  const [x0, x1] = whole.zoom.base.x;
  // Whole, at a fifth of the axis, and at a twentieth (where each step is wider than a pixel).
  for (const [from, to] of [[x0, x1], [x0 + 0.3 * (x1 - x0), x0 + 0.5 * (x1 - x0)], [x0 + 0.6 * (x1 - x0), x0 + 0.65 * (x1 - x0)]]) {
    const domain = { x: [from, to], y: whole.zoom.base.y };
    const scene = checkScene("check_mean", payload("check_mean", body), BOX, { ...OFF, domain });
    const oracle = wholeDrawing(scene, steps);
    for (const [role, d] of [["line", oracle.line], ["band", oracle.band]]) {
      const [drawn, expected] = [lit(layer(scene, role)), lit(d)];
      const missing = [...expected].filter((cell) => !drawn.has(cell));
      const extra = [...drawn].filter((cell) => !expected.has(cell));
      assert.deepEqual([missing.length, extra.length], [0, 0], `${role} at ${from}..${to}: missing ${missing.slice(0, 4)}, extra ${extra.slice(0, 4)}`);
    }
  }
});

test("a staircase with more steps than columns is drawn in at most four points a column", () => {
  const body = capBody();
  for (const box of [{ width: 360, height: 300 }, THUMB]) {
    const scene = checkScene("check_mean", payload("check_mean", body), box, OFF);
    const plot = scene.zoom ? scene.zoom.plots[0].rect : { left: 2, right: box.width - 2 };
    const columns = Math.ceil((plot.right - plot.left) / COLUMN) + 1;
    for (const role of ["line", "band"]) {
      const points = subpaths(layer(scene, role)).flat().length;
      // The band is two edges, each kept to four points a column.
      assert.ok(points <= (role === "band" ? 8 : 4) * columns, `${role}: ${points} points in ${columns} columns`);
    }
    assert.equal(scene.marks.length, 2000);
  }
});

test("a flagged step narrower than a pixel still shows, at least a px across, at its height", () => {
  const body = capBody();
  const steps = staircaseSteps(body.reliability);
  const scene = checkScene("check_mean", payload("check_mean", { ...body }), { width: 360, height: 300 }, ON);
  const { sx, sy } = wholeDrawing(scene, steps);
  const pieces = subpaths(layer(scene, "outside")).map((points) => points.flat());
  const flagged = steps.filter((s) => s.flagged);
  assert.ok(flagged.length >= 15, `${flagged.length} flagged`);
  for (const s of flagged) {
    const [a, b, y] = [sx(Math.log10(s.lo)), sx(Math.log10(s.end)), sy(Math.log10(s.height))];
    assert.ok(b - a < 1, `step ${s.lo} is ${b - a} px`);
    const piece = pieces.find(([px0, py0, px1]) => Math.abs(py0 - y) < 0.01 && px0 <= (a + b) / 2 && px1 >= (a + b) / 2);
    assert.ok(piece, `flagged step at ${s.lo} has no outside piece`);
    assert.ok(piece[2] - piece[0] >= 1 - 0.02, `flagged step at ${s.lo} drawn ${piece[2] - piece[0]} px across`);
  }
});

test("a staircase at one prediction is drawn a dot across, with its band, its flag and its zero strip", () => {
  // An intercept-only model: every row predicts the same, so its staircase is one step at one point.
  const width = (points) => Math.max(...points.map(([x]) => x)) - Math.min(...points.map(([x]) => x));
  const exceedance = { ...stairBody([[0.4, 0.4, 0.55, 100, 0.45, 0.6]]), threshold: 2, event_label: "at least 2", score_label: "Brier score" };
  for (const [report, body] of [["check_mean", stairBody([[2, 2, 3, 100, 2.5, 3.5]])], ["check_exceedance", exceedance]]) {
    for (const [box, dot] of [[BOX, 6], [THUMB, 3]]) {
      const scene = checkScene(report, payload(report, body), box, OFF);
      const lines = subpaths(layer(scene, "line"));
      assert.equal(lines.length, 1, `${report} ${dot}: ${layer(scene, "line")}`);
      assert.ok(width(lines[0]) >= dot - 0.02 && lines[0].every(([, y]) => y === lines[0][0][1]), `${report} ${dot}: ${lines[0]}`);
      const band = polygons(layer(scene, "band"));
      assert.equal(band.length, 1, `${report} ${dot}: no band`);
      assert.ok(width(band[0]) >= dot - 0.02);
      const mid = (Math.max(...lines[0].map(([x]) => x)) + Math.min(...lines[0].map(([x]) => x))) / 2;
      assert.ok(inside(band, mid, lines[0][0][1]), `${report} ${dot}: the step is outside its band`);
    }
  }
  // Outside its band under Highlight: the flag is as wide as the step it marks.
  const flagged = checkScene("check_mean", payload("check_mean", stairBody([[2, 2, 4, 100, 2.5, 3.5]])), BOX, ON);
  const flags = subpaths(layer(flagged, "outside"));
  assert.equal(flags.length, 1);
  assert.ok(width(flags[0]) >= 6 - 0.02, `${flags[0]}`);
  // A count of no events at one prediction: its piece of the zero strip.
  const none = checkScene("check_mean", payload("check_mean", stairBody([[2, 2, 0, 100, 0, 0.5]], { count: true })), BOX, OFF);
  const foot = Math.max(...none.zoom.plots[0].y);
  const strip = subpaths(layer(none, "line")).filter((points) => points.every(([, y]) => y > foot));
  assert.equal(strip.length, 1, layer(none, "line"));
  assert.ok(width(strip[0]) >= 6 - 0.02, `${strip[0]}`);
});
