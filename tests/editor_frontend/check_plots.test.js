// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { CHECK_REPORTS } from "../../src/superglm/editor/app/api/contracts.js";
import { fmt } from "../../src/superglm/editor/app/format.js";
import { ZOOMING_GRAPHS, checkScene, nearestMark, sceneMarkup } from "../../src/superglm/editor/app/chart/check_plots.js";
import { ZOOM_IN, zoomAbout, zoomToBox } from "../../src/superglm/editor/app/chart/check_zoom.js";
import { CHECK_FIXTURE } from "./check_evidence.js";
import { neutralCopy } from "./neutral_copy.js";

const FIXTURE = CHECK_FIXTURE;
const BOX = { width: 820, height: 520 };
const THUMB = { width: 160, height: 62, thumb: true };

/** The layer drawn in `role`, or undefined. */
const layer = (scene, role) => scene.layers.find((l) => l.role === role);
/** Each `M` subpath of a path as its numbers, in order. */
const subpaths = (d) => d.split("M").filter((s) => s.trim()).map((s) => [...s.matchAll(/-?\d+(?:\.\d+)?/g)].map(Number));
/**
 * The absolute points a path visits, as [x, y] with null for the axis a command leaves alone; a
 * point's arcs are relative to its centre, which is listed.
 */
const absolutePoints = (d) => [...d.matchAll(/([MLHVZmaz])([^MLHVZmaz]*)/g)].flatMap(([, command, args]) => {
  const v = [...args.matchAll(/-?\d+(?:\.\d+)?/g)].map(Number);
  if (command === "M" || command === "L") return [[v[0], v[1]]];
  if (command === "H") return [[v[0], null]];
  if (command === "V") return [[null, v[0]]];
  return [];
});
/** The pixel map through two known (value, px) pairs. */
const affine = (v1, p1, v2, p2) => (v) => p1 + ((v - v1) * (p2 - p1)) / (v2 - v1);
/** Path coordinates are written to 0.01 px. */
const near = (actual, expected, tol = 0.011) => assert.ok(Math.abs(actual - expected) < tol, `${actual} vs ${expected}`);

test("the Q-Q scene puts each drawn point at its residual and keeps y = x on the diagonal", () => {
  const payload = FIXTURE.calm.check_qq, body = payload.models.edited;
  const scene = checkScene("check_qq", payload, BOX, { compare: false, highlight: true });
  assert.equal(scene.marks.length, body.index.length);
  const [a, b] = [scene.marks[0], scene.marks.at(-1)];
  const sx = (b.x - a.x) / (body.theoretical.at(-1) - body.theoretical[0]);
  for (const [i, mark] of scene.marks.entries()) {
    assert.ok(Math.abs(mark.x - (a.x + sx * (body.theoretical[i] - body.theoretical[0]))) < 1e-6);
  }
  // The vertical map, read from the points, sends the diagonal's ends to the values the
  // horizontal map gives them: both axes share one scale.
  const y = affine(body.observed[0], a.y, body.observed.at(-1), b.y);
  for (const [i, mark] of scene.marks.entries()) assert.ok(Math.abs(mark.y - y(body.observed[i])) < 1e-6);
  const xValue = (px) => body.theoretical[0] + (px - a.x) / sx;
  const [x0, y0, x1, y1] = subpaths(layer(scene, "reference").d)[0];
  near(y0, y(xValue(x0)), 0.03);
  near(y1, y(xValue(x1)), 0.03);
  assert.ok(!scene.layers.some((l) => l.role === "original"));
});

test("the Q-Q axes span the points with a 5% margin, and the band is clipped to the plot", () => {
  const calm = FIXTURE.calm.check_qq, body = calm.models.edited;
  const wide = structuredClone(calm);
  wide.models.edited.band_lower = body.theoretical.map((v) => v - 10);
  wide.models.edited.band_upper = body.theoretical.map((v) => v + 10);
  const values = [...body.theoretical, ...body.observed];
  const [lo, hi] = [Math.min(...values), Math.max(...values)];
  const pad = (hi - lo) * 0.05;
  const plain = checkScene("check_qq", calm, BOX, { compare: false, highlight: true });
  for (const scene of [plain, checkScene("check_qq", wide, BOX, { compare: false, highlight: true })]) {
    // The diagonal runs corner to corner of the plot: its ends are the range's.
    const [left, bottom, right, top] = subpaths(layer(scene, "reference").d)[0];
    const sx = affine(lo - pad, left, hi + pad, right);
    const sy = affine(lo - pad, bottom, hi + pad, top);
    for (const [i, mark] of scene.marks.entries()) {
      near(mark.x, sx(body.theoretical[i]), 0.02);
      near(mark.y, sy(body.observed[i]), 0.02);
    }
    for (const [x, y] of absolutePoints(layer(scene, "band").d)) {
      if (x !== null) assert.ok(left - 0.011 <= x && x <= right + 0.011, `x ${x}`);
      if (y !== null) assert.ok(top - 0.011 <= y && y <= bottom + 0.011, `y ${y}`);
    }
  }
});

test("a flagged Q-Q draws its outside points in their own role", () => {
  const scene = checkScene("check_qq", FIXTURE.wrong.check_qq, BOX, { compare: false, highlight: true });
  const outside = layer(scene, "outside");
  assert.equal((outside.d.match(/M/g) ?? []).length, FIXTURE.wrong.check_qq.models.edited.outside);
  // 918 points drawn, 591 of them outside the band.
  assert.equal((layer(scene, "edited").d.match(/M/g) ?? []).length, 918 - 591);
});

test("a wrong Mean flags actual over expected, its groups outside drawn in their own role", () => {
  const payload = FIXTURE.wrong_mean.check_ae, body = payload.models.edited;
  assert.ok(body.flagged && body.outside === 2);
  const scene = checkScene("check_ae", payload, BOX, { compare: false, highlight: true });
  assert.equal(subpaths(layer(scene, "outside").d).length, body.outside);
  // Each group outside lies wholly above 1 or wholly below it, one of each.
  const sides = body.tables.flatMap((t) => t.ratio.map((_, i) => (t.lower[i] > 1 ? 1 : t.upper[i] < 1 ? -1 : 0)));
  assert.deepEqual(sides.filter(Boolean).sort(), [-1, 1]);
});

test("Highlight outside the band off draws what left a band as the rest of the edit", () => {
  const cases = { check_qq: FIXTURE.wrong, check_pit: FIXTURE.wrong, check_calibration: FIXTURE.wrong, check_ae: FIXTURE.wrong_mean };
  for (const [report, fixture] of Object.entries(cases)) {
    const payload = fixture[report];
    assert.ok(payload.models.edited.outside > 0, report);
    for (const box of [BOX, THUMB]) {
      const on = checkScene(report, payload, box, { compare: false, highlight: true });
      const off = checkScene(report, payload, box, { compare: false, highlight: false });
      const count = (scene, role) => (layer(scene, role) ? subpaths(layer(scene, role).d).length : 0);
      assert.equal(count(off, "outside"), 0, report);
      // A/E's thumbnail draws the predicted-Mean bands alone, where a wrong Mean by group leaves none.
      if (!box.thumb) assert.ok(count(on, "outside") > 0, report);
      assert.equal(count(off, "edited"), count(on, "edited") + count(on, "outside"), report);
      // Everything else, the band and A/E's intervals among it, is drawn the same either way.
      for (const role of ["band", "reference", "interval", "weight", "grid"]) {
        assert.equal(layer(off, role)?.d, layer(on, role)?.d, `${report} ${role}`);
      }
      assert.deepEqual(off.marks, on.marks, report);
    }
  }
});

test("compare draws the model as fitted only when the payload has it", () => {
  const edited = FIXTURE.edited.check_ae;
  assert.ok(checkScene("check_ae", edited, BOX, { compare: true, highlight: true }).layers.some((l) => l.role === "original"));
  assert.ok(!checkScene("check_ae", edited, BOX, { compare: false, highlight: true }).layers.some((l) => l.role === "original"));
  assert.ok(!checkScene("check_ae", FIXTURE.calm.check_ae, BOX, { compare: true, highlight: true }).layers.some((l) => l.role === "original"));
  for (const report of CHECK_REPORTS) {
    assert.ok(layer(checkScene(report, FIXTURE.edited[report], BOX, { compare: true, highlight: true }), "original"), report);
  }
});

test("PIT bars read count over expected against the band", () => {
  // The wrong case: 1000 rows in 20 bins, 50 expected in each, and a band of 29 to 75 values.
  const payload = FIXTURE.wrong.check_pit, body = payload.models.edited;
  assert.equal(body.expected, 1000 / 20);
  const scene = checkScene("check_pit", payload, BOX, { compare: false, highlight: true });
  // Bin 1 holds 9 values, 9 / 50 = 0.18 of expected; bin 5 holds 85, 85 / 50 = 1.7.
  const y = affine(9 / 50, scene.marks[0].y, 85 / 50, scene.marks[4].y);
  const bars = ["edited", "outside"].flatMap((role) => subpaths(layer(scene, role).d)).sort((p, q) => p[0] - q[0]);
  assert.equal(bars.length, 20);
  for (const [i, [, base, top]] of bars.entries()) {
    near(top, y(body.counts[i] / 50));
    near(base, y(0));
  }
  const [, upper, , lower] = subpaths(layer(scene, "band").d)[0];
  near(upper, y(75 / 50)); // 1.5
  near(lower, y(29 / 50)); // 0.58
  near(subpaths(layer(scene, "reference").d)[0][1], y(1));
  // 9 and 23 lie below 29, 84 and 85 above 75: four bars outside.
  assert.equal(subpaths(layer(scene, "outside").d).length, 4);
});

test("A/E draws a panel per table with its interval around each ratio", () => {
  const payload = FIXTURE.edited.check_ae, tables = payload.models.edited.tables;
  // Band 1 of predicted Mean: 36.36 actual over 34.49 expected is 1.054, interval 0.715 to 1.394.
  assert.ok(Math.abs(tables[0].actual[0] / tables[0].expected[0] - tables[0].ratio[0]) < 1e-12);
  const scene = checkScene("check_ae", payload, BOX, { compare: false, highlight: true });
  const references = subpaths(layer(scene, "reference").d);
  const intervals = subpaths(layer(scene, "interval").d);
  assert.equal(references.length, tables.length);
  for (const table of tables) {
    const marks = scene.marks.filter((m) => m.text.startsWith(`${table.covariate} `));
    assert.equal(marks.length, table.ratio.length, table.covariate);
    const j = table.ratio.reduce((best, r, k) => (Math.abs(r - table.ratio[0]) > Math.abs(table.ratio[best] - table.ratio[0]) ? k : best), 0);
    const y = affine(table.ratio[0], marks[0].y, table.ratio[j], marks[j].y);
    // Panels in one column share their left and right: the reference is the one at y(1).
    const spanning = references.filter(([left, , right]) => left <= marks[0].x && marks.at(-1).x <= right);
    assert.ok(spanning.some(([, at]) => Math.abs(at - y(1)) < 0.011), table.covariate);
    for (const [i, mark] of marks.entries()) {
      assert.ok(Math.abs(mark.y - y(table.ratio[i])) < 1e-6);
      const tick = intervals.find(([x, a, b]) => Math.abs(x - mark.x) < 0.011 && Math.min(a, b) <= mark.y && mark.y <= Math.max(a, b));
      near(tick[1], y(table.lower[i]));
      near(tick[2], y(table.upper[i]));
    }
  }
  const texts = scene.labels.map((l) => l.text);
  for (const name of ["1", "10", "a", "b", "c"]) assert.ok(texts.includes(name), name);
});

test("A/E keeps a finite domain and draws a ratio near the largest float", () => {
  const payload = structuredClone(FIXTURE.edited.check_ae);
  const table = payload.models.edited.tables[0];
  [table.ratio[0], table.lower[0], table.upper[0]] = [1.75e308, 1.7e308, Number.MAX_VALUE];
  const scene = checkScene("check_ae", payload, BOX, { compare: false, highlight: true });
  for (const v of scene.zoom.domain.y) assert.ok(Number.isFinite(v), `domain ${scene.zoom.domain.y}`);
  for (const { role, d } of scene.layers) assert.doesNotMatch(d, /NaN|Infinity/, role);
  const mark = scene.marks.find((m) => m.text.startsWith(`${table.covariate} `));
  const { rect } = scene.zoom.plots[0];
  assert.ok(Number.isFinite(mark.y) && rect.top - 1e-6 <= mark.y && mark.y <= rect.bottom + 1e-6, `mark at ${mark.y}`);
});

/** The first `k` groups of an A/E table. */
const firstGroups = (table, k) => ({
  ...table,
  ...Object.fromEntries(["ratio", "lower", "upper", "n", "weight", "actual", "expected"].map((key) => [key, table[key].slice(0, k)]))
});

test("A/E compare draws every band of both models when they bin predicted Mean differently", () => {
  const band = FIXTURE.edited.check_ae.models.edited.tables[0];
  for (const [ke, kf] of [[1, 10], [10, 1]]) {
    const payload = structuredClone(FIXTURE.edited.check_ae);
    const fitted = firstGroups(band, kf);
    // The fitted model's last band reaches highest: the scale must reach it, and only it.
    fitted.upper[kf - 1] = 3;
    payload.models.edited.tables = [firstGroups(band, ke)];
    payload.models.original.tables = [fitted];
    const scene = checkScene("check_ae", payload, BOX, { compare: true, highlight: true });
    const [left, , right] = subpaths(layer(scene, "reference").d)[0];
    const top = scene.labels.find((l) => l.text === "Predicted Mean").y + 8;
    const bottom = subpaths(layer(scene, "weight").d)[0][1];
    const drawn = [1];
    for (const t of [payload.models.edited.tables[0], fitted]) drawn.push(...t.ratio, ...t.lower, ...t.upper);
    const [lo, hi] = [Math.min(...drawn), Math.max(...drawn)];
    const pad = (hi - lo) * 0.04;
    const y = affine(lo - pad, bottom, hi + pad, top);
    // Each series sits at its own ordinals, the middle of k equal slots across the panel.
    const ordinal = (i, k) => left + ((i + 0.5) * (right - left)) / k;
    const case_ = `${ke} against ${kf}`;
    // Each model's points read its own groups, named as its own.
    const marks = (model) => scene.marks.filter((m) => m.text.startsWith(`${model} · `));
    assert.equal(marks("As edited").length, ke, case_);
    assert.equal(marks("As fitted").length, kf, case_);
    for (const [i, mark] of marks("As edited").entries()) {
      assert.ok(Math.abs(mark.x - ordinal(i, ke)) <= 4.011, case_);
      near(mark.y, y(payload.models.edited.tables[0].ratio[i]), 0.02);
      assert.ok(mark.text.startsWith(`As edited · predicted Mean band ${i + 1} `), mark.text);
    }
    for (const [i, mark] of marks("As fitted").entries()) {
      near(mark.y, y(fitted.ratio[i]), 0.02);
      assert.ok(mark.text.startsWith(`As fitted · predicted Mean band ${i + 1} · ${fmt(fitted.ratio[i])} `), mark.text);
    }
    // The fit's points and its intervals are drawn in their own roles, so each takes its own stroke.
    const dots = subpaths(layer(scene, "original").d);
    const ticks = subpaths(layer(scene, "original-interval").d);
    assert.ok(dots.every((p) => p.length > 3) && ticks.every((p) => p.length === 3), case_);
    assert.equal(dots.length, kf, case_);
    for (const [i, [x, at]] of dots.entries()) {
      assert.ok(Math.abs(x - ordinal(i, kf)) <= 4.011, case_);
      near(at, y(fitted.ratio[i]), 0.02);
      near(ticks[i][1], y(fitted.lower[i]), 0.02);
      near(ticks[i][2], y(fitted.upper[i]), 0.02);
    }
  }
});

test("A/E keeps each panel 120 px tall when there are many inputs, and the view grows to hold them", () => {
  const payload = structuredClone(FIXTURE.edited.check_ae);
  const [band, input] = payload.models.edited.tables;
  payload.models.edited.tables = [band, ...Array.from({ length: 16 }, (_, j) => ({ ...input, covariate: `x${j + 1}` }))];
  const scene = checkScene("check_ae", payload, BOX, { compare: false, highlight: true });
  assert.ok(scene.height > BOX.height, String(scene.height));
  assert.ok(sceneMarkup(scene).startsWith(`<svg class="check-plot" viewBox="0 0 820 ${scene.height}"`));
  // A panel's group names sit 16 px below its plot and its title 8 px above; the title is
  // written after the panel's other labels.
  let names = [];
  const heights = [];
  for (const label of scene.labels) {
    if (label.anchor === "middle") names.push(label);
    if (label.axis && label.text !== "Actual over expected") {
      heights.push(names[0].y - 16 - (label.y + 8));
      names = [];
    }
  }
  assert.equal(heights.length, 17);
  for (const h of heights) assert.ok(h >= 120, String(h));
  for (const { d } of scene.layers) {
    for (const [, y] of absolutePoints(d)) if (y !== null) assert.ok(y <= scene.height, String(y));
  }
  // The thumbnail is still the predicted-Mean bands alone.
  assert.equal(subpaths(layer(checkScene("check_ae", payload, THUMB, { compare: false, highlight: true }), "reference").d).length, 1);
});

test("A/E draws a table of 200,000 groups, more than a call takes as arguments", () => {
  const payload = structuredClone(FIXTURE.edited.check_ae);
  const [band, , input] = payload.models.edited.tables;
  const k = 200_000;
  const n = input.levels.length;
  const many = Object.fromEntries(
    Object.entries(input).map(([key, value]) => [key, Array.isArray(value) ? Array.from({ length: k }, (_, i) => value[i % n]) : value])
  );
  many.levels = Array.from({ length: k }, (_, i) => `g${i}`);
  payload.models.edited.tables = [band, many];
  const scene = checkScene("check_ae", payload, BOX, { compare: false, highlight: true });
  // The weight bars scale to the heaviest group, and the names are thinned to fit.
  assert.ok(layer(scene, "weight").d.length > 0);
  const names = scene.labels.filter((label) => label.anchor === "middle" && label.text.startsWith("g"));
  assert.ok(names.length > 0 && names.length < 100, String(names.length));
});

test("quantile calibration reads shares on a log axis against 1 - p", () => {
  const payload = FIXTURE.wrong.check_calibration, body = payload.models.edited, q = body.quantiles;
  const scene = checkScene("check_calibration", payload, BOX, { compare: false, highlight: true });
  assert.equal(scene.marks.length, 11);
  const step = scene.marks[1].x - scene.marks[0].x;
  for (const [i, mark] of scene.marks.entries()) near(mark.x, scene.marks[0].x + i * step, 1e-6);
  // 99.1% of rows exceed the 5% quantile and 1.5% exceed the 99.5% quantile: equal ratios of
  // share are equal steps up the axis.
  const log = affine(Math.log10(0.991), scene.marks[1].y, Math.log10(0.015), scene.marks[10].y);
  for (const [i, mark] of scene.marks.entries()) near(mark.y, log(Math.log10(q.realised_exceedance[i])), 1e-6);
  const reference = subpaths(layer(scene, "reference").d)[0];
  for (const [i, expected] of q.expected.entries()) near(reference[2 * i + 1], log(Math.log10(expected)));
  assert.equal(subpaths(layer(scene, "outside").d).length, body.outside);
  const texts = scene.labels.map((l) => l.text);
  for (const name of ["1%", "50%", "97.5%", "99.5%"]) assert.ok(texts.includes(name), name);
});

test("on 20 rows every positive share keeps its log, and a zero share sits on its own row", () => {
  const payload = structuredClone(FIXTURE.wrong.check_calibration), body = payload.models.edited, q = body.quantiles;
  q.n = q.n.map(() => 20);
  q.realised_exceedance = [1, 0.95, 0.9, 0.75, 0.5, 0.25, 0.1, 0.05, 0.05, 0, 0];
  body.band_lower = [0.85, 0.75, 0.7, 0.55, 0.3, 0.1, 0, 0, 0, 0, 0];
  body.band_upper = [1, 1, 1, 0.95, 0.7, 0.45, 0.25, 0.15, 0.1, 0.05, 0.05];
  const scene = checkScene("check_calibration", payload, BOX, { compare: false, highlight: true });
  const reference = subpaths(layer(scene, "reference").d)[0];
  const at = (i) => reference[2 * i + 1];
  // 2.5%, 1% and 0.5% expected above the three top quantiles: three heights, a step apart by
  // their logs, as every other reference point is.
  assert.ok(at(8) < at(9) && at(9) < at(10), `${at(8)} ${at(9)} ${at(10)}`);
  const log = affine(Math.log10(q.expected[0]), at(0), Math.log10(q.expected[10]), at(10));
  for (const [i, expected] of q.expected.entries()) near(at(i), log(Math.log10(expected)), 0.03);
  // No row above the 99% and 99.5% quantiles: both points on the row labelled 0, below the
  // least positive share and inside the view.
  const zero = scene.labels.find((l) => l.text === "0");
  assert.ok(zero, scene.labels.map((l) => l.text).join(" "));
  for (const i of [9, 10]) {
    near(scene.marks[i].y, zero.y - 4);
    assert.ok(scene.marks[i].y > at(10) + 6 && scene.marks[i].y <= BOX.height, String(scene.marks[i].y));
  }
});

test("compare keeps both models' quantile points at their quantile, inside the band", () => {
  const payload = FIXTURE.edited.check_calibration, q = payload.models.edited.quantiles;
  const scene = checkScene("check_calibration", payload, BOX, { compare: true, highlight: true });
  const columns = q.p.map((p) => scene.labels.find((l) => l.text === `${Math.round(p * 1000) / 10}%` && l.anchor === "middle").x);
  const band = absolutePoints(layer(scene, "band").d).map(([x]) => x).filter((x) => x !== null);
  const [left, right] = [Math.min(...band), Math.max(...band)];
  const fitted = subpaths(layer(scene, "original").d).map(([x]) => x);
  const edited = scene.marks.filter((m) => m.text.startsWith("As edited · "));
  assert.equal(edited.length, q.p.length);
  assert.equal(scene.marks.length, 2 * q.p.length);
  assert.equal(fitted.length, q.p.length);
  for (const [i, x] of columns.entries()) {
    near(edited[i].x, x);
    near(fitted[i], x);
    assert.ok(left - 0.011 <= x && x <= right + 0.011, `${x} outside ${left} to ${right}`);
  }
});

test("each readout says what its point is, in the stated form", () => {
  const calm = FIXTURE.calm;
  const first = (report) => checkScene(report, calm[report], BOX, { compare: false, highlight: true }).marks;
  assert.equal(first("check_qq")[0].text, "Rank 1 of 200 · expected -2.7 · observed -2.91 · band -4.63 to -1.76");
  assert.equal(first("check_pit")[0].text, "0 to 0.05 · 10 values · band 2 to 20");
  const ae = first("check_ae").map((m) => m.text);
  assert.ok(ae.includes("predicted Mean band 1 · 1.05 · interval 0.676 to 1.36 · 20 rows"), ae.join("\n"));
  assert.ok(ae.includes("g a · 1.15 · interval 0.925 to 1.34 · 53 rows"), ae.join("\n"));
  assert.equal(first("check_calibration")[0].text, "Quantile 1% · exceeded by 99% · band 96.5% to 100%");
});

test("a band edge sent as null is open: the band reaches the plot's edge and no point leaves it there", () => {
  // JSON has no infinity, so a body sends an edge its band leaves open as null.
  const options = { compare: false, highlight: true };
  const qq = structuredClone(FIXTURE.calm.check_qq), body = qq.models.edited;
  const last = body.index.length - 1;
  const open = [0, 1, 2, 3, 4];
  for (const k of open) {
    body.band_lower[k] = null;
    body.band_upper[last - k] = null;
  }
  const scene = checkScene("check_qq", qq, BOX, options);
  // The diagonal runs corner to corner of the plot, the same rectangle in every large view.
  const [, bottom, , top] = subpaths(layer(scene, "reference").d)[0];
  const reaches = (path, x, y) => absolutePoints(path.d).some(
    ([px, py]) => px !== null && py !== null && Math.abs(px - x) < 0.011 && Math.abs(py - y) < 0.011
  );
  for (const k of open) {
    assert.ok(reaches(layer(scene, "band"), scene.marks[k].x, bottom), `lower edge at point ${k}`);
    assert.ok(reaches(layer(scene, "band"), scene.marks[last - k].x, top), `upper edge at point ${last - k}`);
  }
  assert.equal(body.outside, 0);
  assert.equal(layer(scene, "outside"), undefined);
  assert.equal(layer(scene, "edited").d.match(/M/g).length, body.index.length);
  assert.equal(scene.marks[0].text, "Rank 1 of 200 · expected -2.7 · observed -2.91 · band −∞ to -1.76");
  assert.match(scene.marks[last].text, / · band \d\.\d+ to ∞$/);
  assert.equal(layer(checkScene("check_qq", qq, THUMB, options), "outside"), undefined);

  const calibration = structuredClone(FIXTURE.calm.check_calibration), shares = calibration.models.edited;
  const end = shares.band_upper.length - 1;
  shares.band_upper[0] = null;
  shares.band_lower[end] = null;
  const cal = checkScene("check_calibration", calibration, BOX, options);
  assert.equal(layer(cal, "outside"), undefined);
  assert.ok(reaches(layer(cal, "band"), cal.marks[0].x, top), "open upper edge at the first quantile");
  assert.ok(reaches(layer(cal, "band"), cal.marks[end].x, bottom), "open lower edge at the last quantile");
  assert.equal(cal.marks[0].text, "Quantile 1% · exceeded by 99% · band 96.5% to ∞");

  const pit = structuredClone(FIXTURE.calm.check_pit);
  pit.models.edited.band_upper = null;
  const bars = checkScene("check_pit", pit, BOX, options);
  assert.equal(layer(bars, "outside"), undefined);
  near(subpaths(layer(bars, "band").d)[0][1], top);
  assert.equal(bars.marks[0].text, "0 to 0.05 · 10 values · band 2 to ∞");
});

test("a thumbnail has no text, at most 60 Q-Q points, and stays in its box", () => {
  for (const report of CHECK_REPORTS) {
    const scene = checkScene(report, FIXTURE.wrong[report], THUMB, { compare: false, highlight: true });
    const markup = sceneMarkup(scene);
    assert.ok(!/<text/.test(markup), report);
    assert.ok(markup.startsWith('<svg class="check-plot" viewBox="0 0 160 62" width="160" height="62">'), report);
    for (const { d } of scene.layers) {
      for (const [x, y] of absolutePoints(d)) {
        if (x !== null) assert.ok(x >= -1 && x <= 161, `${report}: x ${x}`);
        if (y !== null) assert.ok(y >= -1 && y <= 63, `${report}: y ${y}`);
      }
    }
  }
  const qq = checkScene("check_qq", FIXTURE.wrong.check_qq, THUMB, { compare: false, highlight: true });
  const count = (role) => (layer(qq, role)?.d.match(/M/g) ?? []).length;
  assert.ok(count("edited") + count("outside") <= 60);
  assert.equal(count("outside"), 20);
  // Compared, the two models share the one budget of 60 points.
  const both = checkScene("check_qq", FIXTURE.edited.check_qq, THUMB, { compare: true, highlight: true });
  const drawn = (role) => (layer(both, role)?.d.match(/M/g) ?? []).length;
  assert.ok(drawn("original") > 0);
  assert.ok(drawn("edited") + drawn("outside") + drawn("original") <= 60, String(drawn("original")));
  // The thumbnail of A/E is its predicted-Mean bands alone.
  const ae = checkScene("check_ae", FIXTURE.wrong.check_ae, THUMB, { compare: false, highlight: true });
  assert.equal(subpaths(layer(ae, "reference").d).length, 1);
  assert.equal(ae.marks.length, 10);
});

test("the markup draws one path per layer, escaped labels and an empty hidden readout", () => {
  const payload = structuredClone(FIXTURE.calm.check_ae);
  payload.models.edited.tables[2].levels = ["a<b", "b", "c"];
  const scene = checkScene("check_ae", payload, BOX, { compare: false, highlight: true });
  const markup = sceneMarkup(scene);
  assert.ok(markup.startsWith('<svg class="check-plot" viewBox="0 0 820 520"'));
  assert.equal((markup.match(/<path /g) ?? []).length, scene.layers.length);
  for (const { role } of scene.layers) assert.ok(markup.includes(`<path class="check-${role}" d="`), role);
  assert.ok(markup.includes(">a&lt;b</text>"));
  assert.ok(markup.endsWith('<g class="check-readout" hidden></g></svg>'));
});

test("an unavailable check draws nothing", () => {
  const body = { available: false, reason: "No rows.", flagged: false, outside: 0, cells: 0 };
  const payload = { ...FIXTURE.calm.check_qq, available: false, models: { edited: body, original: null } };
  const scene = checkScene("check_qq", payload, BOX, { compare: true, highlight: true });
  assert.deepEqual([scene.layers, scene.labels, scene.marks], [[], [], []]);
});

test("nearestMark is the closest mark by x, or in the plane when given y", () => {
  const marks = checkScene("check_qq", FIXTURE.calm.check_qq, BOX, { compare: false, highlight: true }).marks;
  let seed = 7; const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 200; i++) {
    const x = random() * BOX.width;
    const brute = marks.reduce((best, m, k) => (Math.abs(m.x - x) < Math.abs(marks[best].x - x) ? k : best), 0);
    assert.equal(Math.abs(marks[nearestMark(marks, x)].x - x), Math.abs(marks[brute].x - x));
  }
  // A/E's panels stack two rows: in the plane, the nearest is the mark under the pointer.
  const grid = checkScene("check_ae", FIXTURE.wrong.check_ae, BOX, { compare: false, highlight: true }).marks;
  const distance = (m, x, y) => Math.hypot(m.x - x, m.y - y);
  for (let i = 0; i < 200; i++) {
    const [x, y] = [random() * BOX.width, random() * BOX.height];
    const brute = grid.reduce((best, m, k) => (distance(m, x, y) < distance(grid[best], x, y) ? k : best), 0);
    assert.equal(distance(grid[nearestMark(grid, x, y)], x, y), distance(grid[brute], x, y));
  }
  assert.equal(nearestMark([], 10), -1);
  // Of two marks at one spot, the first is read, from either side: a scene makes the edit's first,
  // so a fitted point exactly under an edited one reads as the point drawn on top.
  for (const x of [0.996, 1.004]) assert.equal(nearestMark([{ x: 1, y: 1 }, { x: 1, y: 1 }], x, 1), 0);
  const calibration = checkScene("check_calibration", FIXTURE.edited.check_calibration, BOX, { compare: true, highlight: true });
  const median = calibration.marks.filter((m) => m.text.includes("Quantile 50%"));
  assert.equal(median.length, 2);
  assert.deepEqual([median[1].x, median[1].y], [median[0].x, median[0].y], "the fixture's two medians share a spot");
  assert.match(calibration.marks[nearestMark(calibration.marks, median[0].x + 0.004, median[0].y)].text, /^As edited · /);
});

test("axis titles and readouts use neutral words", () => {
  for (const report of CHECK_REPORTS) {
    const scene = checkScene(report, FIXTURE.edited[report], BOX, { compare: true, highlight: true });
    assert.deepEqual(neutralCopy([...scene.labels.map((l) => l.text), ...scene.marks.map((m) => m.text)].join(" ")), []);
  }
});

/** The middle part of each axis `whole` zooms, from `from` to `to` of its range. */
const part = (whole, from, to) => ({
  x: whole.x && [whole.x[0] + from * (whole.x[1] - whole.x[0]), whole.x[0] + to * (whole.x[1] - whole.x[0])],
  y: [whole.y[0] + from * (whole.y[1] - whole.y[0]), whole.y[0] + to * (whole.y[1] - whole.y[0])],
});
/** The plot whose rect holds px (x, y). */
const plotOf = (scene, x, y) => scene.zoom.plots.find(({ rect }) => rect.left - 0.02 <= x && x <= rect.right + 0.02
  && rect.top - 0.02 <= y && y <= rect.bottom + 0.02);
/** The value at px along `axis` of `plot`, drawn at the scene's domain. */
const valueAt = (scene, plot, axis, px) => {
  const [p0, p1] = plot[axis];
  const [d0, d1] = scene.zoom.domain[axis];
  return d0 + ((px - p0) * (d1 - d0)) / (p1 - p0);
};
/** A tick label's number: a plain number, or a percentage as a share. */
const tickValue = (text) => (text.endsWith("%") ? Number(text.slice(0, -1).replaceAll(",", "")) / 100 : Number(text.replaceAll(",", "")));
/** A large view's x and y tick labels (an x tick is centred under the plot, a y tick ends at it). */
const ticksOf = (scene) => ({
  x: scene.labels.filter((l) => !l.axis && l.anchor === "middle"),
  y: scene.labels.filter((l) => !l.axis && l.anchor === "end"),
});
const ZOOMED = { check_qq: [0.55, 0.8], check_pit: [0.3, 0.6], check_ae: [0.35, 0.6], check_calibration: [0.2, 0.7], check_mean: [0.3, 0.7] };
test("the graphs that zoom are the five with a zoom frame", () => {
  assert.deepEqual([...ZOOMING_GRAPHS].sort(), Object.keys(ZOOMED).sort());
  for (const report of CHECK_REPORTS) assert.equal(checkScene(report, FIXTURE.wrong[report], BOX, { compare: false, highlight: false }).zoom !== null, ZOOMING_GRAPHS.includes(report), report);
});

test("with a domain, every drawn mark lies inside it, and the ticks cover it", () => {
  for (const report of Object.keys(ZOOMED)) {
    const payload = FIXTURE.wrong[report];
    const whole = checkScene(report, payload, BOX, { compare: false, highlight: true });
    const domain = part(whole.zoom.base, ...ZOOMED[report]);
    const scene = checkScene(report, payload, BOX, { compare: false, highlight: true, domain });
    assert.deepEqual(scene.zoom.domain, domain, report);
    assert.deepEqual(scene.zoom.base, whole.zoom.base, report);
    assert.ok(scene.marks.length > 0 && scene.marks.length < whole.marks.length, `${report}: ${scene.marks.length}`);
    for (const mark of scene.marks) assert.ok(plotOf(scene, mark.x, mark.y), `${report}: a mark outside every plot`);
    for (const { d } of scene.layers.filter((l) => l.role !== "weight")) {
      for (const [x, y] of absolutePoints(d)) {
        const inside = scene.zoom.plots.some(({ rect }) => (x === null || (rect.left - 0.011 <= x && x <= rect.right + 0.011))
          && (y === null || (rect.top - 0.011 <= y && y <= rect.bottom + 0.011)));
        assert.ok(inside, `${report}: a path point (${x}, ${y}) outside every plot`);
      }
    }
    const ticks = ticksOf(scene);
    const plot = scene.zoom.plots[0];
    // At least two ticks on each zoomed axis, every one inside the domain, and none more than a
    // tick step from either end of it. The y axis spans the plot's y px, which leave out
    // quantile calibration's zero row.
    const [yLo, yHi] = [Math.min(...plot.y), Math.max(...plot.y)];
    const ys = ticks.y.filter((l) => l.y - 4 >= yLo - 0.02 && l.y - 4 <= yHi + 0.02)
      .map((l) => valueAt(scene, plot, "y", l.y - 4));
    assert.ok(ys.length >= 2, `${report}: y ticks ${ys}`);
    const [y0, y1] = domain.y;
    for (const v of ys) assert.ok(v >= y0 - 1e-6 && v <= y1 + 1e-6, `${report}: y tick ${v} outside ${domain.y}`);
    const step = Math.max(...ys.slice(1).map((v, i) => Math.abs(v - ys[i])));
    assert.ok(Math.min(...ys) - y0 <= step + 1e-9 && y1 - Math.max(...ys) <= step + 1e-9, `${report}: y ticks ${ys} in ${domain.y}`);
    if (report === "check_qq" || report === "check_pit") {
      const xs = ticks.x.map((l) => tickValue(l.text));
      assert.ok(xs.length >= 2, `${report}: x ticks ${xs}`);
      for (const v of xs) assert.ok(v >= domain.x[0] - 1e-6 && v <= domain.x[1] + 1e-6, `${report}: x tick ${v} outside ${domain.x}`);
      for (const l of ticks.x) near(valueAt(scene, plot, "x", l.x), tickValue(l.text), (domain.x[1] - domain.x[0]) * 0.01);
    }
  }
});

test("a zoomed Q-Q draws the points inside its domain and keeps y = x as the diagonal", () => {
  const payload = FIXTURE.wrong.check_qq, body = payload.models.edited;
  const whole = checkScene("check_qq", payload, BOX, { compare: false, highlight: true });
  const domain = part(whole.zoom.base, 0.6, 0.9);
  const scene = checkScene("check_qq", payload, BOX, { compare: false, highlight: true, domain });
  const inside = body.index.filter((_, i) => body.theoretical[i] >= domain.x[0] && body.theoretical[i] <= domain.x[1]
    && body.observed[i] >= domain.y[0] && body.observed[i] <= domain.y[1]);
  assert.equal(scene.marks.length, inside.length);
  const plot = scene.zoom.plots[0];
  for (const [x, y] of subpaths(layer(scene, "reference").d)[0].reduce((pairs, v, i, all) => (i % 2 ? pairs : [...pairs, [v, all[i + 1]]]), [])) {
    near(valueAt(scene, plot, "x", x), valueAt(scene, plot, "y", y), 0.01 * (domain.x[1] - domain.x[0]));
  }
  // Zoomed off the diagonal, there is none to draw.
  const off = { x: [whole.zoom.base.x[0], whole.zoom.base.x[0] + 0.1], y: [whole.zoom.base.y[1] - 0.1, whole.zoom.base.y[1]] };
  assert.equal(layer(checkScene("check_qq", payload, BOX, { compare: false, highlight: true, domain: off }), "reference"), undefined);
});

test("a Q-Q box wider than it is tall zooms to exactly that box, and y = x stays drawn true", () => {
  const payload = FIXTURE.wrong.check_qq;
  const opts = { compare: false, highlight: true };
  const whole = checkScene("check_qq", payload, BOX, opts);
  const plot = whole.zoom.plots[0];
  const { rect } = plot;
  // A box 60% of the plot wide and 20% of it tall, about the middle.
  const [a, b] = [{ x: rect.left + 0.2 * (rect.right - rect.left), y: rect.top + 0.4 * (rect.bottom - rect.top) },
    { x: rect.left + 0.8 * (rect.right - rect.left), y: rect.top + 0.6 * (rect.bottom - rect.top) }];
  const domain = zoomToBox(whole.zoom, a, b);
  for (const axis of ["x", "y"]) {
    const ends = [valueAt(whole, plot, axis, a[axis]), valueAt(whole, plot, axis, b[axis])].sort((p, q) => p - q);
    near(domain[axis][0], ends[0], 1e-9); near(domain[axis][1], ends[1], 1e-9);
  }
  assert.ok(domain.x[1] - domain.x[0] > 2.5 * (domain.y[1] - domain.y[0]));
  // Drawn at it, the diagonal is still the line y = x in values, at whatever angle it now has.
  const scene = checkScene("check_qq", payload, BOX, { ...opts, domain });
  assert.deepEqual(scene.zoom.domain, domain);
  const ends = absolutePoints(layer(scene, "reference").d);
  assert.equal(ends.length, 2);
  for (const [x, y] of ends) near(valueAt(scene, plot, "x", x), valueAt(scene, plot, "y", y), 0.01 * (domain.y[1] - domain.y[0]));
  // A wheel zoom still narrows both axes by one factor.
  const wheeled = zoomAbout(scene.zoom, { x: (rect.left + rect.right) / 2, y: (rect.top + rect.bottom) / 2 }, ZOOM_IN);
  for (const axis of ["x", "y"]) near((wheeled[axis][1] - wheeled[axis][0]) / (domain[axis][1] - domain[axis][0]), ZOOM_IN, 1e-9);
});

test("A/E's panels share one zoomed y domain", () => {
  const payload = FIXTURE.wrong.check_ae;
  const whole = checkScene("check_ae", payload, BOX, { compare: false, highlight: true });
  assert.equal(whole.zoom.base.x, null);
  assert.ok(whole.zoom.plots.length > 1);
  const domain = part(whole.zoom.base, 0.4, 0.7);
  const scene = checkScene("check_ae", payload, BOX, { compare: false, highlight: true, domain });
  // Each panel's ticks read the same values at the same place in its own plot.
  const perPanel = scene.zoom.plots.map((plot) => scene.labels
    .filter((l) => !l.axis && l.anchor === "end" && l.x === plot.rect.left - 6
      && l.y - 4 >= plot.rect.top - 0.02 && l.y - 4 <= plot.rect.bottom + 0.02)
    .map((l) => [l.text, Math.round((l.y - 4 - plot.rect.top) * 100) / 100]));
  for (const ticks of perPanel) assert.deepEqual(ticks, perPanel[0]);
  assert.ok(perPanel[0].length >= 2);
  // Every drawn ratio lies in the one domain, read through its own panel.
  const drawn = payload.models.edited.tables.flatMap((t) => t.ratio.filter((r, i) => [r, t.lower[i], t.upper[i]].every(Number.isFinite)
    && r >= domain.y[0] && r <= domain.y[1]));
  assert.equal(scene.marks.length, drawn.length);
  for (const mark of scene.marks) {
    const ratio = Number(mark.text.split(" · ")[1]);
    near(valueAt(scene, plotOf(scene, mark.x, mark.y), "y", mark.y), ratio, 0.006);
  }
});

test("nearestMark in a zoomed scene finds the nearest drawn point", () => {
  for (const report of ["check_qq", "check_ae"]) {
    const whole = checkScene(report, FIXTURE.wrong[report], BOX, { compare: false, highlight: true });
    const domain = part(whole.zoom.base, ...ZOOMED[report]);
    const marks = checkScene(report, FIXTURE.wrong[report], BOX, { compare: false, highlight: true, domain }).marks;
    for (let i = 1; i < marks.length; i++) assert.ok(marks[i - 1].x <= marks[i].x, "marks sorted by x");
    let seed = 11; const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const distance = (m, x, y) => Math.hypot(m.x - x, m.y - y);
    for (let i = 0; i < 200; i++) {
      const [x, y] = [random() * BOX.width, random() * BOX.height];
      const brute = marks.reduce((best, m, k) => (distance(m, x, y) < distance(marks[best], x, y) ? k : best), 0);
      assert.equal(distance(marks[nearestMark(marks, x, y)], x, y), distance(marks[brute], x, y));
    }
  }
});

test("a zoomed quantile calibration keeps its zero row at the foot", () => {
  const payload = structuredClone(FIXTURE.wrong.check_calibration);
  payload.models.edited.quantiles.realised_exceedance[0] = 0;
  const whole = checkScene("check_calibration", payload, BOX, { compare: false, highlight: true });
  const domain = part(whole.zoom.base, 0, 0.5);
  domain.y = part(whole.zoom.base, 0.5, 0.9).y;
  const scene = checkScene("check_calibration", payload, BOX, { compare: false, highlight: true, domain });
  const { rect } = scene.zoom.plots[0];
  assert.ok(scene.marks.some((m) => m.y === rect.bottom && m.text.includes("exceeded by 0%")));
  assert.ok(scene.labels.some((l) => l.text === "0" && l.y - 4 === rect.bottom));
});

test("with a zero row, a wheel keeps the share under the pointer, and the reference stays out of the row", () => {
  const payload = structuredClone(FIXTURE.wrong.check_calibration);
  payload.models.edited.quantiles.realised_exceedance[0] = 0;
  const opts = { compare: false, highlight: false };
  const whole = checkScene("check_calibration", payload, BOX, opts);
  const { rect } = whole.zoom.plots[0];
  // The zero row is the plot's last 24 px; the shares' axis runs from above it to the top.
  const foot = rect.bottom - 24;
  assert.deepEqual(whole.zoom.plots[0].y, [foot, rect.top]);
  // A wheel at a point with a positive share leaves that point where it was.
  const mark = whole.marks.find((m) => m.text.includes("Quantile 75%"));
  const zoomed = checkScene("check_calibration", payload, BOX, { ...opts, domain: zoomAbout(whole.zoom, mark, ZOOM_IN ** 3) });
  const same = zoomed.marks.find((m) => m.text === mark.text);
  near(same.x, mark.x, 0.02); near(same.y, mark.y, 0.02);
  // Zoomed above the least expected share, the reference is cut at the shares' foot.
  const domain = part(whole.zoom.base, 0, 1);
  domain.y = part(whole.zoom.base, 0.5, 0.9).y;
  const cut = checkScene("check_calibration", payload, BOX, { ...opts, domain });
  const ys = absolutePoints(layer(cut, "reference").d).map(([, y]) => y);
  assert.ok(ys.length > 0);
  for (const y of ys) assert.ok(y <= foot + 0.011, `reference at ${y}, in the zero row below ${foot}`);
  near(Math.max(...ys), foot);
});
