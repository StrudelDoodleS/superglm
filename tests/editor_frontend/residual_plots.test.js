// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { MAP_STEPS, checkScene, drawsFit, mapRole, nearestMark, sceneMarkup } from "../../src/superglm/editor/app/chart/check_plots.js";
import { checkFace } from "../../src/superglm/editor/app/views/assess_check.js";
import { graphPayload, residualsBody, residualMapBody, wormBody } from "./graph_payloads.js";
import { neutralCopy } from "./neutral_copy.js";

const BOX = { width: 900, height: 560 };
const THUMB = { width: 160, height: 62, thumb: true };
const GRAPHS = ["check_residuals", "check_residual_map", "check_worm"];
const ON = { compare: false, highlight: true };

/** The layer drawn in `role`, or undefined. */
const layer = (scene, role) => scene.layers.find((l) => l.role === role);
/** Each subpath's bounding box, from its absolute M, L, H and V commands. */
const rects = (d) => (d ?? "").split("M").filter((s) => s.trim()).map((piece) => {
  const xs = [];
  const ys = [];
  for (const [, command, args] of `M${piece}`.matchAll(/([MLHVZ])([^MLHVZ]*)/g)) {
    const v = [...args.matchAll(/-?\d+(?:\.\d+)?/g)].map(Number);
    if (command === "M" || command === "L") { xs.push(v[0]); ys.push(v[1]); }
    if (command === "H") xs.push(v[0]);
    if (command === "V") ys.push(v[0]);
  }
  return { left: Math.min(...xs), right: Math.max(...xs), top: Math.min(...ys), bottom: Math.max(...ys) };
});
/** Each subpath's vertices, from its absolute M, L, H and V commands. */
const polygons = (d) => (d ?? "").split("M").filter((s) => s.trim()).map((piece) => {
  const points = [];
  let [x, y] = [0, 0];
  for (const [, command, args] of `M${piece}`.matchAll(/([MLHVZ])([^MLHVZ]*)/g)) {
    const v = [...args.matchAll(/-?\d+(?:\.\d+)?/g)].map(Number);
    if (command === "M" || command === "L") [x, y] = v;
    else if (command === "H") x = v[0];
    else if (command === "V") y = v[0];
    else continue;
    points.push([x, y]);
  }
  return points;
});
/**
 * Whether `point` lies in a polygon or on its edge, within 0.02 px: on an edge, or inside by the
 * even-odd rule along a horizontal ray.
 */
function insidePolygon(points, { x, y }) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [[xi, yi], [xj, yj]] = [points[i], points[j]];
    const onEdge = (Math.abs(yi - yj) < 1e-9 && Math.abs(y - yi) <= 0.02 && x >= Math.min(xi, xj) - 0.02 && x <= Math.max(xi, xj) + 0.02)
      || (Math.abs(xi - xj) < 1e-9 && Math.abs(x - xi) <= 0.02 && y >= Math.min(yi, yj) - 0.02 && y <= Math.max(yi, yj) + 0.02);
    if (onEdge) return true;
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
/** Each point's centre in a path of dots (two arcs from the left edge, radius r). */
const dots = (d) => [...(d ?? "").matchAll(/M (-?[\d.]+) (-?[\d.]+) m (-?[\d.]+) 0/g)].map(([, x, y]) => ({ x: Number(x), y: Number(y) }));

test("each scene is a handful of paths, one per role, whatever the rows", () => {
  for (const report of GRAPHS) {
    for (const name of ["calm", "wrong", "wrong_mean", "edited"]) {
      const scene = checkScene(report, graphPayload(report, name), BOX, { compare: true, highlight: true });
      assert.ok(scene.layers.length <= 12, `${report} ${name}: ${scene.layers.length}`);
      assert.equal(new Set(scene.layers.map((l) => l.role)).size, scene.layers.length, report);
    }
  }
});

test("Residuals by input: a point is outside exactly when the body says so, and outside its band's step", () => {
  for (const name of ["calm", "wrong", "wrong_mean"]) {
    const payload = graphPayload("check_residuals", name);
    const body = payload.models.edited;
    const scene = checkScene("check_residuals", payload, BOX, ON);
    const bands = polygons(layer(scene, "band")?.d);
    const outside = dots(layer(scene, "outside")?.d);
    const inside = dots(layer(scene, "edited")?.d);
    const expected = body.panels.reduce((t, p) => t + p.outside.mean.length + p.outside.sd.length + p.outside.skew.length, 0);
    assert.equal(outside.length, expected, name);
    // Rows and bins do not overlap, so a point lies in some band's step exactly when it lies in its
    // own: every point drawn outside lies in none, and every point drawn inside lies in one unless
    // its bin has no band.
    const holds = (point) => bands.some((polygon) => insidePolygon(polygon, point));
    assert.ok(outside.every((point) => !holds(point)), name);
    const unbanded = body.panels.reduce((t, p) => t
      + p.mean.filter((v, i) => v !== null && p.mean_half[i] === null).length
      + p.sd.filter((v, i) => v !== null && p.sd_lower[i] === null).length
      + p.skew.filter((v, i) => v !== null && p.skew_half[i] === null).length, 0);
    assert.equal(inside.filter((point) => !holds(point)).length, unbanded, name);
    // Off, the same points are drawn as the rest of the edit is.
    assert.equal(layer(checkScene("check_residuals", payload, BOX, { compare: false, highlight: false }), "outside"), undefined);
  }
});

test("Residuals by input reads out a bin's moment against its band, and its rows for the mean", () => {
  const scene = checkScene("check_residuals", graphPayload("check_residuals", "calm"), BOX, ON);
  const texts = scene.marks.map((m) => m.text);
  assert.ok(texts.some((t) => /^age 18 to 22 · mean -?\d[\d.]* against -?\d[\d.]* to \d[\d.]* · \d+ rows$/.test(t)), texts[0]);
  assert.ok(texts.some((t) => /^age 18 to 22 · SD \d[\d.]* against \d[\d.]* to \d[\d.]*$/.test(t)));
  assert.ok(texts.some((t) => /^group B · skewness -?\d[\d.]* against -?\d[\d.]* to \d[\d.]*$/.test(t)));
  // The first bin of 6 rows has no skewness band.
  assert.ok(texts.some((t) => /^Predicted Mean 0 to 1 · skewness -?\d[\d.]* · no band$/.test(t)));
  // The keys read panel by panel, moment by moment, bin by bin.
  const read = scene.steps.map((i) => scene.marks[i].text);
  assert.match(read[0], /^Predicted Mean 0 to 1 · mean/);
  assert.match(read.at(-1), /^group D · skewness/);
  assert.deepEqual([...scene.steps].sort((a, b) => a - b), scene.marks.map((_, i) => i));
});

/** `panel` cut to its bins `from` to `to`, none outside. */
const binsOf = (panel, from, to) => ({
  ...panel,
  edges: panel.edges ? panel.edges.slice(from, to + 1) : null,
  levels: panel.levels ? panel.levels.slice(from, to) : null,
  ...Object.fromEntries(["n", "mean", "sd", "skew", "mean_half", "sd_lower", "sd_upper", "skew_half"].map((key) => [key, panel[key].slice(from, to)])),
  outside: { mean: [], sd: [], skew: [] },
});
/** A compared Residuals payload of `edited` panels beside `original` ones. */
const comparedResiduals = (edited, original) => ({
  report: "check_residuals", available: true, reason: null, compares_edit: true,
  split: { label: "Validation", n_obs: 200, name: "validation" },
  models: { edited: { ...residualsBody("calm"), panels: edited }, original: { ...residualsBody("calm", 101), panels: original } },
});
/** Each panel's column, by its title: its left and right edges, from its grid lines. */
function columns(scene) {
  const lines = rects(layer(scene, "grid")?.d);
  return new Map(scene.labels.filter((l) => l.axis).map((l) => {
    const right = lines.find((line) => Math.abs(line.left - l.x) < 0.01).right;
    return [l.text.split(" · ")[0], { left: l.x, right }];
  }));
}

test("Residuals by input under Compare: each model's points sit in their own panel, by its own bins", () => {
  // The edit's predicted Mean is one bin where the fit keeps ten.
  const [mean, age, group] = residualsBody("calm").panels;
  const [fitMean, fitAge, fitGroup] = residualsBody("calm", 101).panels;
  const scene = checkScene("check_residuals", comparedResiduals([binsOf(mean, 4, 5), age, group], [fitMean, fitAge, fitGroup]), BOX, { compare: true, highlight: false });
  const cols = columns(scene);
  assert.equal(cols.size, 3);
  const fitted = scene.marks.filter((m) => m.text.startsWith("As fitted · "));
  assert.equal(fitted.length, [fitMean, fitAge, fitGroup].reduce((t, p) => t + 3 * p.n.length, 0));
  for (const mark of fitted) {
    const name = mark.text.slice("As fitted · ".length).split(" ")[0];
    const { left, right } = cols.get(name === "Predicted" ? "Predicted Mean" : name);
    assert.ok(mark.x >= left && mark.x <= right, `${mark.text} at ${mark.x}, not in ${left} to ${right}`);
    assert.ok(mark.y >= 0 && mark.y <= scene.height);
  }
  // Each readout names its own model's bin.
  assert.ok(fitted.some((m) => m.text.startsWith("As fitted · Predicted Mean 9 to 10 · ")));
  assert.ok(scene.marks.some((m) => m.text.startsWith("As edited · Predicted Mean 4 to 5 · ")));
});

test("Residuals by input under Compare pairs panels by input, in the large view and the thumbnail", () => {
  // The edit names no finite Mean, so it has no predicted Mean panel; the fit does.
  const [, , group] = residualsBody("calm").panels;
  const [fitMean, , fitGroup] = residualsBody("calm", 101).panels;
  const payload = comparedResiduals([group], [fitMean, fitGroup]);
  const scene = checkScene("check_residuals", payload, BOX, { compare: true, highlight: false });
  const fitted = scene.marks.filter((m) => m.text.startsWith("As fitted · "));
  assert.equal(fitted.length, 3 * fitGroup.n.length);
  assert.ok(fitted.every((m) => m.text.startsWith("As fitted · group ")), fitted[0]?.text);
  // An edited panel the fit lacks says so.
  const lone = checkScene("check_residuals", comparedResiduals([fitMean, group], [fitGroup]), BOX, { compare: true, highlight: false });
  assert.ok(lone.labels.some((l) => l.text === "Predicted Mean · not in the fitted model"));
  const thumb = checkScene("check_residuals", payload, THUMB, { compare: true, highlight: false });
  assert.equal(dots(layer(thumb, "original")?.d).length, fitGroup.skew.filter((v) => v !== null).length);
});

test("Residuals by input under Compare pairs an input named Predicted Mean with the fit's input, not the predicted Mean", () => {
  const [mean, , group] = residualsBody("calm").panels;
  const [fitMean, , fitGroup] = residualsBody("calm", 101).panels;
  const named = (panel) => ({ ...panel, name: "Predicted Mean" });
  const scene = checkScene("check_residuals", comparedResiduals([mean, named(group)], [fitMean, named(fitGroup)]), BOX, { compare: true, highlight: false });
  const fitted = scene.marks.filter((m) => m.text.startsWith("As fitted · Predicted Mean "));
  // Each fitted point names a bin of its own panel: the fit's ten predicted Mean bins, and its
  // four levels.
  const levels = fitted.filter((m) => /^As fitted · Predicted Mean [A-D] · /.test(m.text));
  assert.equal(levels.length, 3 * fitGroup.n.length);
  assert.equal(fitted.length - levels.length, 3 * fitMean.n.length);
});

test("the map and the worm under Compare read the fit's cell and panel of the same group", () => {
  const edited = residualMapBody("calm");
  const fit = residualMapBody("calm", 101);
  // The fit's levels up the map in another order, and its last level gone.
  const order = [4, 2, 0, 1];
  const original = {
    ...fit, y_levels: order.map((j) => fit.y_levels[j]), y_keys: order.map((j) => fit.y_keys[j]), z: fit.z.map((column) => order.map((j) => column[j])),
  };
  const mapOf = (fitted) => checkScene("check_residual_map", {
    report: "check_residual_map", available: true, reason: null, compares_edit: true,
    split: { label: "Validation", n_obs: 200, name: "validation" }, models: { edited, original: fitted },
  }, BOX, { compare: true, highlight: false });
  const readout = (scene, where) => scene.marks.find((m) => m.text.startsWith(where)).text;
  // Each cell reads as it does beside the fit in the edit's own order.
  const [map, same] = [mapOf(original), mapOf(fit)];
  for (const where of ["age 40 to 48 · group C · ", "age 18 to 25 · group E · ", "age 75 to 85 · group B · "]) {
    assert.match(readout(same, where), / · as fitted z -?[\d.]+$/);
    assert.equal(readout(map, where), readout(same, where));
  }
  assert.ok(readout(map, "age 40 to 48 · group D · ").endsWith(" · no fitted cell alike"));
  // The worm: the fit's panels in another order, one gone.
  const worm = wormBody("calm");
  const fitWorm = wormBody("calm", 101);
  const scene = checkScene("check_worm", {
    report: "check_worm", available: true, reason: null, compares_edit: true,
    split: { label: "Validation", n_obs: 200, name: "validation" },
    models: { edited: worm, original: { ...fitWorm, panels: [fitWorm.panels[2], fitWorm.panels[0]] } },
  }, BOX, { compare: true, highlight: false });
  for (const label of ["A", "C"]) {
    const n = fitWorm.panels.find((p) => p.label === label).n;
    assert.equal(scene.marks.filter((m) => m.text.startsWith(`As fitted · group ${label} · `)).length, n, label);
  }
  assert.equal(scene.marks.filter((m) => m.text.startsWith("As fitted · group B · ")).length, 0);
  assert.ok(scene.labels.some((l) => l.text === "B · 60 rows · not in the fitted model"));
});

test("Compare pairs levels that print alike, such as 1 and \"1\", by their identity, in the worm and the map", () => {
  const compared = (report, edited, original) => checkScene(report, {
    report, available: true, reason: null, compares_edit: true,
    split: { label: "Validation", n_obs: 200, name: "validation" }, models: { edited, original },
  }, BOX, { compare: true, highlight: false });
  // The worm: both groups titled "1", the fit's in the other order and of other sizes.
  const one = (panel, key) => ({ ...panel, label: "1", key });
  const [a, b] = wormBody("calm").panels;
  const [fitA, fitB] = wormBody("calm", 101).panels;
  const worm = { ...wormBody("calm"), panels: [one(a, "int:1"), one(b, "str:1")] };
  const scene = compared("check_worm", worm, { ...wormBody("calm", 101), panels: [one(fitB, "str:1"), one(fitA, "int:1")] });
  // Each fitted point lies in the panel whose title is the nearest to its left.
  const lefts = scene.labels.filter((l) => l.axis && l.text.startsWith("1 · ")).map((l) => l.x);
  assert.equal(lefts.length, 2);
  const counts = lefts.map(() => 0);
  for (const mark of scene.marks.filter((m) => m.text.startsWith("As fitted · "))) counts[lefts.findLastIndex((x) => x <= mark.x)] += 1;
  assert.deepEqual(counts, [fitA.n, fitB.n]);
  assert.ok(!scene.labels.some((l) => l.text.endsWith("not in the fitted model")));
  // The map: two levels "1" up it, the fit's two swapped.
  const relabel = (body) => ({ ...body, y_levels: ["1", "1", "C", "D", "E"], y_keys: ["int:1", "str:1", "str:C", "str:D", "str:E"] });
  const [edited, fit] = [relabel(residualMapBody("calm")), relabel(residualMapBody("calm", 101))];
  const swap = (list) => [list[1], list[0], ...list.slice(2)];
  const swapped = { ...fit, y_levels: swap(fit.y_levels), y_keys: swap(fit.y_keys), z: fit.z.map(swap) };
  const [map, same] = [compared("check_residual_map", edited, swapped), compared("check_residual_map", edited, fit)];
  assert.deepEqual(map.marks.map((m) => m.text), same.marks.map((m) => m.text));
  // The two "1" cells of a column read two fitted cells, not one twice.
  const ones = same.marks.filter((m) => m.text.startsWith("age 40 to 48 · group 1 · ")).map((m) => m.text.split(" · as fitted ")[1]);
  assert.equal(ones.length, 2);
  assert.notEqual(ones[0], ones[1]);
});

test("the map's colour is symmetric in z, and its deepest step starts at the band", () => {
  const band = 3.36;
  for (const z of [0, 0.3, 0.6, 1.4, 1.6, 2.4, 2.6, 3.35, 3.36, 5]) {
    const [up, down] = [mapRole(z, band), mapRole(-z, band)];
    assert.equal(up.replace("map-p", "map-n"), down, String(z));
  }
  assert.equal(mapRole(band * (1 - 1e-9), band), "map-p3");
  assert.equal(mapRole(band, band), "map-p4");
  assert.equal(mapRole(-band, band), "map-n4");
  assert.equal(mapRole(0.1, band), "map-zero");
  assert.equal(mapRole(null, band), null);
  assert.deepEqual([...MAP_STEPS], [0.15, 0.45, 0.75, 1]);
});

test("the map colours each cell by its z, outlines those outside only under the highlight, and outlines an empty cell", () => {
  const payload = graphPayload("check_residual_map", "wrong_mean");
  const body = payload.models.edited;
  assert.ok(body.outside > 0 && body.outside === body.outside_cells.length);
  const scene = checkScene("check_residual_map", payload, BOX, ON);
  const filled = scene.layers.filter((l) => l.role.startsWith("map-")).flatMap((l) => rects(l.d));
  const cells = body.z.flat().filter((z) => z !== null).length;
  // Every non-empty cell is filled once, and the colour bar's nine steps beside the grid.
  assert.equal(filled.length, cells + 9);
  assert.equal(rects(layer(scene, "outside-cell")?.d).length, body.outside);
  assert.equal(layer(checkScene("check_residual_map", payload, BOX, { compare: false, highlight: false }), "outside-cell"), undefined);
  assert.equal(rects(layer(scene, "grid")?.d).length, 1);
  // The deepest steps hold exactly the cells outside the band.
  const deepest = ["map-n4", "map-p4"].flatMap((role) => rects(layer(scene, role)?.d)).filter((r) => r.right - r.left > 13);
  assert.equal(deepest.length, body.outside);
  // The colour bar is labelled with the band, its ends marked.
  const labels = scene.labels.map((l) => l.text);
  assert.equal(scene.band.text, "95% band ±3.23");
  assert.ok(labels.includes("+3.23") && labels.includes("-3.23"));
  assert.ok(labels.includes("age") && labels.includes("group"));
});

test("a thumbnail of a map with 116 levels across colours every cell, none erased by the gap", () => {
  const levels = Array.from({ length: 116 }, (_, i) => `L${i}`);
  const body = {
    ...residualMapBody("calm"), x_edges: null, x_levels: levels, x_keys: levels.map((level) => `str:${level}`),
    y_edges: null, y_levels: ["A", "B"], y_keys: ["str:A", "str:B"],
    count: levels.map(() => [30, 30]), mean: levels.map(() => [1, 1]), z: levels.map(() => [5.5, 5.5]),
    outside_cells: levels.flatMap((_, i) => [[i, 0], [i, 1]]),
  };
  const payload = { ...graphPayload("check_residual_map", "calm"), models: { edited: body, original: null } };
  const cells = rects(layer(checkScene("check_residual_map", payload, THUMB, ON), "map-p4")?.d);
  assert.equal(cells.length, 232);
  for (const cell of cells) assert.ok(cell.right > cell.left && cell.bottom > cell.top, JSON.stringify(cell));
});

test("hovering a map cell reads out that cell", () => {
  const payload = graphPayload("check_residual_map", "calm");
  const body = payload.models.edited;
  const scene = checkScene("check_residual_map", payload, BOX, ON);
  const [i, j] = [3, 1];
  const text = `age 40 to 48 · group B · mean ${String(Number(body.mean[i][j].toFixed(3)))}`;
  const mark = scene.marks.find((m) => m.text.startsWith("age 40 to 48 · group B"));
  assert.ok(mark);
  // A point a few px off the cell's middle reads that cell.
  assert.equal(scene.marks[nearestMark(scene.marks, mark.x + 3, mark.y - 2)], mark);
  assert.match(mark.text, new RegExp(`^age 40 to 48 · group B · mean -?[\\d.]+ over ${body.count[i][j]} rows · z -?[\\d.]+$`));
  assert.ok(text.length > 0);
  assert.equal(scene.marks.find((m) => m.text.startsWith("age 18 to 25 · group A")).text, "age 18 to 25 · group A · no rows");
  // Compared, the fit's z is read beside the edit's; the map draws the edit alone.
  const edited = checkScene("check_residual_map", graphPayload("check_residual_map", "edited"), BOX, { compare: true, highlight: false });
  assert.ok(edited.marks.some((m) => / · as fitted z -?[\d.]+$/.test(m.text)));
  assert.equal(layer(edited, "original"), undefined);
});

test("the worm draws a panel per group with its own band, the points outside it under the highlight", () => {
  for (const name of ["calm", "wrong"]) {
    const payload = graphPayload("check_worm", name);
    const body = payload.models.edited;
    const scene = checkScene("check_worm", payload, BOX, ON);
    assert.equal(rects(layer(scene, "band")?.d).length, body.panels.length);
    const outside = dots(layer(scene, "outside")?.d).length;
    assert.ok(outside <= body.outside, name);
    if (name === "calm") assert.equal(outside, body.outside);
    // The Q-statistics table: a heading and a row per group.
    for (const heading of ["Group", "Rows", "Mean z", "Variance z", "Skewness z", "Kurtosis z"]) {
      assert.ok(scene.labels.some((l) => l.text === heading), heading);
    }
    assert.ok(scene.labels.some((l) => l.text === "all"));
    assert.match(scene.marks[0].text, /^group [ABC] · z -?[\d.]+ · deviation -?[\d.]+ · band -?[\d.]+ to -?[\d.]+$/);
  }
  const comparedPayload = graphPayload("check_worm", "edited");
  const compared = checkScene("check_worm", comparedPayload, BOX, { compare: true, highlight: false });
  assert.ok(layer(compared, "original"));
  assert.equal(drawsFit("check_worm", comparedPayload, true), true);
  // Under Compare each drawn point, the fit's as well as the edit's, reads its own values and names
  // its model.
  const named = (prefix) => compared.marks.filter((m) => m.text.startsWith(prefix)).length;
  assert.equal(named("As fitted · "), dots(layer(compared, "original").d).length);
  assert.equal(named("As edited · "), dots(layer(compared, "edited").d).length);
  assert.equal(named("As fitted · ") + named("As edited · "), compared.marks.length);
});

test("thumbnails hold no text and stay in their box: residuals the worst panel's skewness, the map its grid, the worm its first panel", () => {
  for (const report of GRAPHS) {
    for (const name of ["calm", "wrong", "wrong_mean"]) {
      const scene = checkScene(report, graphPayload(report, name), THUMB, ON);
      const markup = sceneMarkup(scene);
      assert.ok(!/<text/.test(markup), report);
      assert.ok(markup.startsWith('<svg class="check-plot" viewBox="0 0 160 62" width="160" height="62">'), report);
      for (const { d } of scene.layers) {
        for (const v of [...d.matchAll(/[MLHV] (-?[\d.]+)(?: (-?[\d.]+))?/g)]) {
          const [x, y] = [Number(v[1]), v[2] === undefined ? null : Number(v[2])];
          assert.ok(x >= -0.5 && x <= 160.5, `${report} x ${x}`);
          if (y !== null) assert.ok(y >= -0.5 && y <= 62.5, `${report} y ${y}`);
        }
      }
    }
  }
  // Residuals draws one row of one panel: the one with the most bins outside, in skewness.
  const wrong = graphPayload("check_residuals", "wrong");
  const points = dots(layer(checkScene("check_residuals", wrong, THUMB, { compare: false, highlight: false }), "edited")?.d);
  const count = (p) => p.outside.mean.length + p.outside.sd.length + p.outside.skew.length;
  const worst = wrong.models.edited.panels.reduce((most, p) => (count(p) > count(most) ? p : most));
  assert.equal(points.length, worst.skew.filter((v) => v !== null).length);
  const grid = checkScene("check_residual_map", graphPayload("check_residual_map", "calm"), THUMB, ON);
  assert.equal(grid.layers.filter((l) => l.role.startsWith("map-")).flatMap((l) => rects(l.d)).length, 39);
  const worm = graphPayload("check_worm", "calm");
  assert.equal(dots(layer(checkScene("check_worm", worm, THUMB, { compare: false, highlight: false }), "edited")?.d).length,
    worm.models.edited.panels[0].n);
});

test("axis titles, tables and readouts use neutral words", () => {
  for (const report of GRAPHS) {
    for (const name of ["calm", "edited", "wrong"]) {
      const scene = checkScene(report, graphPayload(report, name), BOX, { compare: true, highlight: true });
      assert.deepEqual(neutralCopy([...scene.labels.map((l) => l.text), ...scene.marks.map((m) => m.text)].join(" ")), [], report);
    }
  }
});

test("the worm card counts a flagged group named all, and not the overall row", () => {
  const payload = graphPayload("check_worm", "wrong");
  const body = payload.models.edited;
  body.panels[0].label = body.q_statistics[0].group = "all";
  for (const row of body.q_statistics) row.flagged = false;
  body.q_statistics[0].flagged = body.q_statistics.at(-1).flagged = true;
  assert.equal(checkFace("check_worm", payload, "current").note, `Q-statistics outside in 1 of ${body.panels.length} groups`);
});

test("the worm table reads a kurtosis past the pole as extremely low, and one of too few rows as a dash", () => {
  const payload = graphPayload("check_worm", "wrong");
  const [past, few] = payload.models.edited.q_statistics;
  past.kurtosis_z = null; // -inf, which JSON sends as null, in a group of 40 rows
  past.extreme = { kurtosis_z: "low" };
  few.n = 19;
  few.kurtosis_z = null; // not read below 20 rows
  const texts = checkScene("check_worm", payload, BOX, ON).labels.map((l) => l.text);
  assert.equal(texts.filter((t) => t === "extremely low").length, 1);
  assert.equal(texts.filter((t) => t === "—").length, 1);
});

test("the worm table puts a variance of zero's score on the variance, the moments it leaves unread a dash", () => {
  const payload = graphPayload("check_worm", "wrong");
  const [still] = payload.models.edited.q_statistics;
  // Twenty equal residuals: the variance's score is -inf, the skewness and kurtosis are not read.
  Object.assign(still, { n: 20, mean_z: 0, variance_z: null, skewness_z: null, kurtosis_z: null, extreme: { variance_z: "low" } });
  const labels = checkScene("check_worm", payload, BOX, ON).labels;
  const row = labels.filter((l) => Math.abs(l.y - labels.find((each) => each.text === still.group && !each.axis).y) < 0.01);
  assert.deepEqual(row.map((l) => l.text).slice(2), ["0", "extremely low", "—", "—"]);
});

test("the Residuals card counts the bins its worst moment is read in, not every bin", () => {
  const payload = graphPayload("check_residuals", "wrong");
  const body = payload.models.edited;
  assert.equal(body.worst, "skew");
  // Bins too small for a skewness band: every one no bin left, in the first panel.
  const [first] = body.panels;
  const unread = first.skew_half.map((_, i) => i).filter((i) => !first.outside.skew.includes(i)).slice(0, 3);
  for (const i of unread) first.skew_half[i] = null;
  const read = body.panels.reduce((total, panel) => total + panel.skew_half.filter((v) => v !== null).length, 0);
  const off = body.panels.reduce((total, panel) => total + panel.outside.skew.length, 0);
  assert.ok(unread.length > 0 && off > 0);
  assert.equal(checkFace("check_residuals", payload, "current").note, `Skewness off in ${off} of ${read} bins`);
});
