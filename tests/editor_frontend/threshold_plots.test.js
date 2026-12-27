// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { checkScene, nearestMark, sceneMarkup } from "../../src/superglm/editor/app/chart/check_plots.js";
import { PREFERS } from "../../src/superglm/editor/app/chart/mean_plots.js";
import { plotRect } from "../../src/superglm/editor/app/chart/scene_kit.js";
import {
  MOST_FIGURES, countReach, countTailNote, thresholdAxis, thresholdCalibrationScene, thresholdGainScene, thresholdText,
} from "../../src/superglm/editor/app/chart/threshold_plots.js";
import { neutralCopy } from "./neutral_copy.js";
import { calibrationBody, thresholdCompareBody, thresholdPayload } from "./threshold_payloads.js";

const BOX = { width: 820, height: 520 };
const THUMB = { width: 160, height: 62, thumb: true };
// These tests pin the reading of where the score is lost; the luck reading has its own below.
const DRAW = { highlight: false, domain: null, label: true, mode: null, reading: "score" };

/** A layer's path by its role, or "". */
const layer = (scene, role) => scene.layers.find((each) => each.role === role)?.d ?? "";
/** The points a path's dots are centred on: each dot is a move to its centre, then two arcs. */
const dotCentres = (d) => [...d.matchAll(/M (-?[\d.]+) (-?[\d.]+) m/g)].map((m) => [Number(m[1]), Number(m[2])]);
/** How many closed bars a path holds. */
const barCount = (d) => (d.match(/Z/g) ?? []).length;
/** Every coordinate pair a path visits. */
const vertices = (d) => [...d.matchAll(/[ML] (-?[\d.]+) (-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])]);

test("amounts on [0, ∞) are drawn against a log axis: the threshold at 0 has no place, every other one does", () => {
  const body = calibrationBody("amounts");
  const scene = thresholdCalibrationScene(body, null, BOX, DRAW);
  const z = body.scores.z;
  assert.equal(z[0], 0);
  assert.equal(scene.marks.length, z.length - 1);
  assert.ok(scene.marks.every((mark) => !mark.text.startsWith("At most 0 ")), "z = 0 is dropped");
  const rect = plotRect(BOX);
  for (const role of ["line", "reference"]) {
    const points = vertices(layer(scene, role));
    assert.ok(points.length > 100, role);
    for (const [x, y] of points) assert.ok(x >= rect.left - 1e-6 && x <= rect.right + 1e-6 && y >= rect.top - 1e-6 && y <= rect.bottom + 1e-6, `${role} ${x} ${y}`);
  }
  // Each curve is drawn times the value, so its area is true on the log axis: the largest drawn
  // height is at the threshold with the largest z·MCB.
  const tops = body.scores.mcb_a.map((m, i) => (z[i] > 0 ? m * z[i] : -1));
  const at = tops.indexOf(Math.max(...tops));
  const highest = scene.marks.reduce((best, mark) => (mark.y < best.y ? mark : best));
  assert.ok(highest.text.includes(`MCB ${highest.text.match(/MCB ([\d.e-]+)/)[1]}`));
  assert.equal(scene.marks.indexOf(highest), at - 1);
  assert.equal(scene.columns, true);
  assert.deepEqual(thresholdAxis(body.scores, body, [[body.scores.mcb_a]]).kind, "log");
});

test("a law on the whole line is drawn against its values, below 0 too", () => {
  const body = calibrationBody("line");
  const axis = thresholdAxis(body.scores, body, [[body.scores.mcb_a]]);
  assert.equal(axis.kind, "linear");
  const scene = thresholdCalibrationScene(body, null, BOX, DRAW);
  assert.equal(scene.marks.length, body.scores.z.length);
  assert.ok(scene.labels.some((label) => label.axis && label.text === "Threshold"));
});

test("Highlight colours exactly the thresholds above the luck line, and nothing without it", () => {
  const body = calibrationBody("wrong");
  const { mcb_a: mcb, luck_a: luck, z } = body.scores;
  const above = z.flatMap((v, i) => (v > 0 && mcb[i] > luck[i] ? [i] : []));
  assert.ok(above.length > 10 && above.length < z.length - 10);
  assert.equal(body.outside, above.length);
  assert.equal(layer(thresholdCalibrationScene(body, null, BOX, DRAW), "outside"), "");
  const lit = thresholdCalibrationScene(body, null, BOX, { ...DRAW, highlight: true });
  const centres = dotCentres(layer(lit, "outside"));
  assert.equal(centres.length, above.length);
  // Each dot sits on the line's own point at that threshold: the mark of that threshold.
  for (const [k, i] of above.entries()) {
    const mark = lit.marks[i - 1];
    assert.ok(Math.abs(centres[k][0] - mark.x) < 0.01 && Math.abs(centres[k][1] - mark.y) < 0.01, `threshold ${i}`);
    assert.match(mark.text, /above the luck line, [\d.,]+×$/);
  }
  // A count body lights bars: as many as thresholds above, the rest stay blue.
  const counts = calibrationBody("counts");
  counts.scores.mcb_a = counts.scores.mcb_a.map((m, i) => (i === 2 ? counts.scores.luck_a[i] * 2 : m));
  const countsAbove = counts.scores.mcb_a.filter((m, i) => m > counts.scores.luck_a[i]).length;
  const bars = thresholdCalibrationScene(counts, null, BOX, { ...DRAW, highlight: true });
  assert.equal(barCount(layer(bars, "outside")), countsAbove);
  assert.equal(barCount(layer(thresholdCalibrationScene(counts, null, BOX, DRAW), "outside")), 0);
});

test("against the luck line, by default: MCB as a multiple of its luck line on a log axis, the line flat at 1", () => {
  const body = calibrationBody("wrong");
  const { mcb_a: mcb, luck_a: luck, z } = body.scores;
  const luckDraw = { ...DRAW, reading: "luck", highlight: true };
  const scene = thresholdCalibrationScene(body, null, BOX, luckDraw);
  // With no reading asked for, the view reads against the luck line.
  assert.deepEqual(thresholdCalibrationScene(body, null, BOX, { ...luckDraw, reading: undefined }), scene);
  const texts = scene.labels.map((label) => label.text);
  assert.ok(texts.includes("Times the luck line (log scale)") && texts.includes("1×"), texts.join(" | "));
  // The luck line is one level line, at the 1× tick.
  const reference = layer(scene, "reference");
  const level = reference.match(/^M (-?[\d.]+) (-?[\d.]+) H (-?[\d.]+)$/);
  assert.ok(level, reference);
  // The 1× tick's label sits 4 px under its line; the path's coordinates are rounded.
  const one = scene.labels.find((label) => label.text === "1×").y - 4;
  assert.ok(Math.abs(Number(level[2]) - one) < 0.01);
  // Each threshold sits as far above or below the line as its multiple, on a log scale: twice the
  // decades sits twice as far from it.
  const rect = plotRect(BOX);
  const shown = z.flatMap((v, i) => (v > 0 && luck[i] > 0 && mcb[i] > 0 ? [i] : []));
  const decades = (i) => Math.log10(mcb[i] / luck[i]);
  const placed = shown.filter((i) => Math.abs(decades(i)) > 0.05 && scene.marks[i - 1].y > rect.top && scene.marks[i - 1].y < rect.bottom);
  const perDecade = placed.map((i) => (one - scene.marks[i - 1].y) / decades(i));
  assert.ok(placed.length > 20 && perDecade.every((v) => Math.abs(v - perDecade[0]) < 1e-6 * Math.abs(perDecade[0])));
  // The orange points are the thresholds above the line, each drawn above it.
  const above = z.flatMap((v, i) => (v > 0 && mcb[i] > luck[i] ? [i] : []));
  const centres = dotCentres(layer(scene, "outside"));
  assert.equal(centres.length, above.length);
  assert.ok(centres.every(([, y]) => y < one));
  assert.match(scene.marks[above[0] - 1].text, /above the luck line, [\d.,]+×$/);
  // A count's bars rise or fall from the line at 1.
  const counts = calibrationBody("counts");
  counts.scores.mcb_a = counts.scores.mcb_a.map((m, i) => (i === 2 ? counts.scores.luck_a[i] * 2 : m));
  const bars = thresholdCalibrationScene(counts, null, BOX, luckDraw);
  const base = Number(layer(bars, "reference").match(/^M -?[\d.]+ (-?[\d.]+) H/)[1]);
  const all = `${layer(bars, "edited")} ${layer(bars, "outside")}`;
  const feet = [...all.matchAll(/M -?[\d.]+ (-?[\d.]+) V/g)].map((m) => Number(m[1]));
  assert.ok(feet.length > 2 && feet.every((y) => Math.abs(y - base) < 0.01));
  assert.equal(barCount(layer(bars, "outside")), 1);
});

test("against the luck line, MCB over a luck line of 0 or a tiny one is drawn at the top, a tie reads as on the line, and 1× is always a tick", () => {
  const luckDraw = { ...DRAW, reading: "luck", highlight: true };
  const rect = plotRect(BOX);
  const body = (mcb, luck) => {
    const made = calibrationBody("amounts");
    made.scores = { ...made.scores, z: [1, 2, 3], mcb_a: mcb, luck_a: luck, brier_a: [0.1, 0.1, 0.1], unc: [0.1, 0.1, 0.1] };
    return made;
  };
  const clean = (scene) => {
    for (const each of scene.layers) assert.doesNotMatch(each.d, /NaN|Infinity/, each.role);
    for (const mark of scene.marks) assert.ok(Number.isFinite(mark.y) && mark.y >= rect.top - 1e-6 && mark.y <= rect.bottom + 1e-6, mark.text);
  };
  // No redraw rose at the middle threshold, so its luck line is 0, and MCB is above it.
  const zero = thresholdCalibrationScene(body([0.01, 0.5, 0.01], [0.02, 0, 0.02]), null, BOX, luckDraw);
  clean(zero);
  const [dot] = dotCentres(layer(zero, "outside"));
  assert.ok(dot && Math.abs(dot[1] - rect.top) < 0.01, `${dot}`);
  assert.match(zero.marks[1].text, /^At most 2 · MCB 0\.50 · luck 0 · above the luck line$/);
  // A luck line so small the multiple overflows: drawn at the top, said as past a million.
  const tiny = thresholdCalibrationScene(body([0.01, 0.5, 0.01], [0.02, Number.MIN_VALUE, 0.02]), null, BOX, luckDraw);
  clean(tiny);
  assert.equal(dotCentres(layer(tiny, "outside")).length, 1);
  assert.match(tiny.marks[1].text, /above the luck line, over 1,000,000,000,000,000×$/);
  // Multiples past the axis's top are drawn there, and their readouts still tell them apart.
  const two = thresholdCalibrationScene(body([0.01, 0.5, 0.5], [0.01, 5e-8, 5e-13]), null, BOX, luckDraw);
  clean(two);
  assert.match(two.marks[1].text, /, 10,000,000×$/);
  assert.match(two.marks[2].text, /, 1,000,000,000,000×$/);
  // A tie is on the line, not below it.
  const tie = thresholdCalibrationScene(body([0.01, 0.08, 0.03], [0.01, 0.01, 0.01]), null, BOX, luckDraw);
  assert.match(tie.marks[0].text, / · on the luck line$/);
  assert.match(tie.marks[2].text, / · above the luck line, 3\.0×$/);
  // A range spanning under a decade still has a tick at the luck line.
  assert.ok(tie.labels.some((label) => label.text === "1×"), tie.labels.map((label) => label.text).join(" | "));
});

test("counts draw a bar for each of 0 … K, K the largest observed count or the last that holds 0.1% of a curve", () => {
  // Outcomes up to 6 events; past it no curve holds 0.1% of its largest: K is the largest observed.
  const body = calibrationBody("counts", { top: 40, largest: 6 });
  assert.equal(countReach(body.scores, body, [[body.scores.mcb_a, body.scores.luck_a]]), 6);
  let scene = thresholdCalibrationScene(body, null, BOX, DRAW);
  assert.equal(barCount(layer(scene, "edited")), 7);
  assert.equal((layer(scene, "reference").match(/M/g) ?? []).length, 7, "a luck tick per bar");
  assert.equal(countTailNote(thresholdAxis(body.scores, body, [[body.scores.mcb_a, body.scores.luck_a]]), body.scores),
    "Counts above 6 are left out: every curve there is under 0.1% of its largest.");
  // A luck line that still holds 0.1% of its largest at 11 events takes K past the outcomes.
  const wide = calibrationBody("counts", { top: 40, largest: 6 });
  const most = Math.max(...wide.scores.luck_a);
  wide.scores.luck_a = wide.scores.luck_a.map((v, k) => (k <= 11 ? Math.max(v, most * 0.002) : v));
  assert.equal(countReach(wide.scores, wide, [[wide.scores.mcb_a, wide.scores.luck_a]]), 11);
  scene = thresholdCalibrationScene(wide, null, BOX, DRAW);
  assert.equal((layer(scene, "reference").match(/M/g) ?? []).length, 12);
  // A body that names its largest count reads it where it has no UNC.
  const pair = thresholdCompareBody("counts", { top: 40, largest: 6 });
  assert.equal(countReach(pair.scores, { largest_count: 9 }, []), 9);
  // Every count drawn: no note.
  const all = calibrationBody("counts", { top: 6, largest: 6 });
  assert.equal(countTailNote(thresholdAxis(all.scores, all, [[all.scores.mcb_a]]), all.scores), null);
});

test("By threshold draws both models above and fit minus edit below, never orange, above zero preferring the edit", () => {
  const body = thresholdCompareBody("amounts");
  const scene = thresholdGainScene(body, null, BOX, DRAW);
  const roles = scene.layers.map((each) => each.role);
  for (const role of ["line", "original", "band", "band-inner", "reference", "grid"]) assert.ok(roles.includes(role), role);
  assert.equal(roles.includes("outside"), false);
  const prefers = scene.labels.filter((label) => label.text === PREFERS.edit || label.text === PREFERS.fit);
  assert.deepEqual(prefers.map((label) => label.text), [PREFERS.edit, PREFERS.fit]);
  assert.ok(prefers[0].y < prefers[1].y, "the edit's side is above");
  // Where the edit scores less (difference below zero), its mark sits above the zero line.
  const zero = Number(layer(scene, "reference").match(/M [\d.]+ ([\d.]+) H/)[1]);
  const editWins = scene.marks.find((mark) => mark.text.includes(PREFERS.edit));
  const fitWins = scene.marks.find((mark) => mark.text.includes(PREFERS.fit));
  assert.ok(editWins.y < zero && fitWins.y > zero);
  assert.match(editWins.text, /^At most [\d,.]+ · original minus current \+/);
  // The band's direct label sits on the lower panel.
  assert.equal(scene.band?.text, "95% band");
  // A thumbnail draws the difference alone, with no labels.
  const thumb = thresholdGainScene(body, null, THUMB, DRAW);
  assert.deepEqual(thumb.labels, []);
  assert.equal(thumb.layers.some((each) => each.role === "original"), false);
});

test("By threshold for counts: paired bars above, difference bars with their bands below, a bar per count", () => {
  const body = thresholdCompareBody("counts", { top: 40, largest: 6 });
  body.largest_count = 6;
  const scene = thresholdGainScene(body, null, BOX, DRAW);
  const axis = thresholdAxis(body.scores, body, [[body.scores.brier_a, body.scores.brier_b], [body.scores.difference]]);
  const k = axis.index.length;
  assert.equal(barCount(layer(scene, "original-interval")), k);
  // The edit's bars above and its difference bars below.
  assert.equal(barCount(layer(scene, "edited")), 2 * k);
  assert.equal(barCount(layer(scene, "band")), k);
  assert.equal(barCount(layer(scene, "band-inner")), k);
  assert.equal(scene.layers.some((each) => each.role === "outside"), false);
  assert.ok(scene.marks.some((mark) => /^At most 1 event ·/.test(mark.text)));
  assert.ok(scene.marks.some((mark) => /^Original · At most 2 events · Brier score/.test(mark.text)));
});

test("a scene stays a handful of paths at 2,048 bars, and the hover reads the bar under the pointer", () => {
  const body = calibrationBody("counts", { top: 2047, largest: 2047 });
  // Every count up to 2,047 holds a share of the curve: 2,048 bars.
  body.scores.mcb_a = body.scores.mcb_a.map((_, k) => 0.001 + (k % 5) * 1e-4);
  body.scores.luck_a = body.scores.luck_a.map(() => 0.0012);
  const scene = thresholdCalibrationScene(body, null, BOX, { ...DRAW, highlight: true });
  assert.equal(barCount(layer(scene, "edited")) + barCount(layer(scene, "outside")), 2048);
  assert.ok(scene.layers.length <= 6, scene.layers.map((each) => each.role).join());
  assert.ok(sceneMarkup(scene).split("<path").length - 1 <= 6);
  const pair = thresholdCompareBody("counts", { top: 2047, largest: 2047 });
  const gain = thresholdGainScene(pair, null, BOX, DRAW);
  assert.ok(gain.layers.length <= 8, gain.layers.map((each) => each.role).join());
  // The pointer over bar k reads count k.
  for (const k of [0, 1, 700, 2047]) {
    const mark = scene.marks.find((each) => each.text.startsWith(`At most ${k.toLocaleString("en-US")} event`));
    const index = nearestMark(scene.marks, mark.x + 0.05);
    assert.ok(scene.marks[index].text.startsWith(`At most ${k.toLocaleString("en-US")} event`), String(k));
  }
});

test("a count read at 200 thresholds draws every one of them, 0 among them, as lines on a log axis of 1 + count", () => {
  // The library's wide count grid: 200 thresholds from 0 to 2,500, not whole numbers, so lines, not bars.
  const wide = (body) => {
    body.scores.z = Array.from({ length: 200 }, (_, i) => (2500 * i) / 199);
    body.scores.lattice = false;
    body.kind = "count";
    return body;
  };
  const body = wide(calibrationBody("counts", { top: 199, largest: 199 }));
  body.scores.mcb_a[0] = 2 * body.scores.luck_a[0];
  const above = body.scores.mcb_a.filter((m, i) => m > body.scores.luck_a[i]).length;
  const scene = thresholdCalibrationScene(body, null, BOX, { ...DRAW, highlight: true });
  assert.equal(scene.marks.length, 200);
  assert.match(scene.marks[0].text, /^At most 0 events · MCB \S+ · luck \S+ · above the luck line, 2\.0×$/);
  assert.equal(dotCentres(layer(scene, "outside")).length, above);
  assert.equal(barCount(layer(scene, "edited")), 0);
  const texts = scene.labels.map((label) => label.text);
  assert.ok(texts.includes("Threshold (log scale of 1 + threshold)") && texts.includes("Miscalibration × (1 + threshold)"), texts.join(" | "));
  // The axis starts at 0: its first tick is 0, at the plot's left edge, where the threshold at 0 is drawn.
  const zero = scene.labels.find((label) => label.text === "0" && label.anchor === "middle");
  assert.ok(zero && Math.abs(zero.x - scene.marks[0].x) < 1e-9 && Math.abs(zero.x - plotRect(BOX).left) < 1e-9);
  const pair = wide(thresholdCompareBody("counts", { top: 199, largest: 199 }));
  const gain = thresholdGainScene(pair, null, BOX, DRAW);
  assert.match(gain.marks[0].text, /^At most 0 events · original minus current /);
  assert.equal(gain.marks.length, 3 * 200);
  assert.equal(barCount(layer(gain, "edited")), 0);
});

test("a count threshold between whole numbers names the whole count it scores, and fit minus edit names its multiplier", () => {
  const wide = (body) => {
    body.scores.z = Array.from({ length: 200 }, (_, i) => (2500 * i) / 199);
    body.scores.lattice = false;
    body.kind = "count";
    return body;
  };
  const scene = thresholdCalibrationScene(wide(calibrationBody("counts", { top: 199, largest: 199 })), null, BOX, DRAW);
  // 2,500 × 55 / 199 = 690.95…: a row of 691 events lies above that threshold, so it reads 690.
  assert.match(scene.marks[55].text, /^At most 690 events · /);
  assert.match(scene.marks[1].text, /^At most 12 events · /);
  const gain = thresholdGainScene(wide(thresholdCompareBody("counts", { top: 199, largest: 199 })), null, BOX, DRAW);
  const lower = gain.marks.filter((mark) => mark.text.startsWith("At most "));
  assert.match(lower[55].text, /^At most 690 events · original minus current /);
  const titles = (each) => each.labels.filter((label) => label.axis).map((label) => label.text);
  // The lower panel is multiplied as the upper one is, so its title says so.
  assert.ok(titles(gain).includes("Original minus current × (1 + threshold)"), titles(gain).join(" | "));
  const amounts = titles(thresholdGainScene(thresholdCompareBody("amounts"), null, BOX, DRAW));
  assert.ok(amounts.includes("Brier score × threshold") && amounts.includes("Original minus current × threshold"), amounts.join(" | "));
  assert.ok(titles(thresholdGainScene(thresholdCompareBody("counts"), null, BOX, DRAW)).includes("Original minus current"));
});

test("a TweedieLSS's zero threshold, which carries its zeros, is drawn at the left end of a log axis of s + value and counted", () => {
  // tests/test_editor_threshold_checks.py::_tweedie_bodies: held-out rows with more zeros than the
  // fit expects, so MCB at 0 is above its luck line.
  const tweedie = JSON.parse(readFileSync(new URL("./fixtures/threshold_tweedie.json", import.meta.url), "utf8"));
  const body = tweedie.calibration;
  const { z } = body.scores;
  assert.equal(z[0], 0);
  const s = Math.min(...z.filter((v) => v > 0));
  const axis = thresholdAxis(body.scores, body, [[body.scores.mcb_a]]);
  assert.deepEqual([axis.kind, axis.shift, axis.index.length], ["log", s, z.length]);
  const scene = thresholdCalibrationScene(body, null, BOX, { ...DRAW, highlight: true });
  assert.equal(scene.marks.length, z.length);
  assert.match(scene.marks[0].text, /^At most 0 · MCB \S+ · luck \S+ · above the luck line, [\d.,]+×$/);
  // The orange points are the card's count, the zero threshold among them.
  assert.equal(dotCentres(layer(scene, "outside")).length, body.outside);
  const texts = scene.labels.map((label) => label.text);
  assert.ok(texts.includes("Threshold (log scale of 0.0024 + threshold)") && texts.includes("Miscalibration × (0.0024 + threshold)"), texts.join(" | "));
  // The axis starts at 0: its first tick is 0, at the plot's left edge, where the threshold at 0 is drawn.
  const zero = scene.labels.find((label) => label.text === "0" && label.anchor === "middle");
  assert.ok(zero && Math.abs(zero.x - scene.marks[0].x) < 1e-9 && Math.abs(zero.x - plotRect(BOX).left) < 1e-9);
  const gain = thresholdGainScene(tweedie.compare, null, BOX, DRAW);
  assert.equal(gain.marks.length, 3 * z.length);
  assert.match(gain.marks[0].text, /^At most 0 · original minus current /);
  // An amount with no outcome at 0 still leaves its zero threshold out, on a log axis of the value.
  const plain = calibrationBody("amounts");
  assert.deepEqual(thresholdAxis(plain.scores, plain, [[plain.scores.mcb_a]]).shift, 0);
});

test("each readout names its own threshold: neighbouring thresholds read differently in both views, to at most 12 figures", () => {
  /** A body cut to the thresholds `z`, each curve's values kept for the first `z.length`. */
  const onGrid = (body, z) => {
    for (const key of ["brier_a", "brier_b", "difference", "difference_se", "unc", "mcb_a", "dsc_a", "luck_a"]) {
      if (body.scores[key]) body.scores[key] = body.scores[key].slice(0, z.length);
    }
    body.scores.z = z;
    return body;
  };
  /** The threshold each mark that opens with one names. */
  const opening = (scene) => scene.marks.filter((mark) => mark.text.startsWith("At most")).map((mark) => mark.text.split(" · ")[0]);
  // Tiny positive amounts, which the count format writes as 0.
  const tiny = onGrid(calibrationBody("amounts"), [0, 1e-8, 2e-8, 1e-7]);
  assert.deepEqual(opening(thresholdCalibrationScene(tiny, null, BOX, DRAW)), ["At most 0.00000001", "At most 0.00000002", "At most 0.0000001"]);
  // A tight law on the whole line: 200 thresholds 0.00038 apart about 10, which two decimals cannot tell apart.
  const tight = Array.from({ length: 200 }, (_, i) => 9.962 + 0.00038 * i);
  for (const scene of [thresholdCalibrationScene(onGrid(calibrationBody("line"), tight), null, BOX, DRAW),
    thresholdGainScene(onGrid(thresholdCompareBody("line"), tight), null, BOX, DRAW)]) {
    // One mark per threshold opens with it: the MCB, or By threshold's difference.
    const own = opening(scene);
    assert.deepEqual([own.length, new Set(own).size], [200, 200]);
  }
  // A grid the readout keeps as it was, and counts read at each count keep whole numbers.
  assert.match(thresholdCalibrationScene(calibrationBody("amounts"), null, BOX, DRAW).marks[0].text, /^At most 100 · /);
  assert.match(thresholdCalibrationScene(calibrationBody("counts"), null, BOX, DRAW).marks[2].text, /^At most 2 events · /);
  // Neighbours no 12 figures tell apart stop at 12.
  const crowded = thresholdAxis({ z: [1, 1 + 1e-15, 1 + 2e-15], lattice: false }, {}, []);
  assert.equal(MOST_FIGURES, 12);
  assert.equal(thresholdText({ ...crowded, kind: "linear" })(1 + 1e-15), "1");
});

test("the readouts say the threshold, the MCB, the luck, the side and the multiple; every label is in neutral words", () => {
  const body = calibrationBody("wrong");
  const scene = thresholdCalibrationScene(body, null, BOX, DRAW);
  assert.match(scene.marks.findLast((mark) => mark.text.includes("above")).text,
    /^At most [\d,]+ · MCB [\d.e-]+ · luck [\d.e-]+ · above the luck line, [\d.,]+×$/);
  assert.match(scene.marks[3].text, /^At most [\d,.]+ · MCB [\d.e-]+ · luck [\d.e-]+ · below the luck line, 0\.\d+×$/);
  const counts = thresholdCalibrationScene(calibrationBody("counts"), null, BOX, DRAW);
  assert.match(counts.marks[2].text, /^At most 2 events · MCB /);
  for (const each of [scene, counts, thresholdGainScene(thresholdCompareBody("amounts"), null, BOX, DRAW),
    thresholdGainScene(thresholdCompareBody("counts"), null, BOX, DRAW)]) {
    const words = [...each.labels.map((label) => label.text), ...each.marks.map((mark) => mark.text)].join(" ");
    assert.deepEqual(neutralCopy(words), []);
  }
});

test("both views are drawn through checkScene by their kind, and a card's thumbnail is the same scene, small", () => {
  const card = thresholdPayload("check_threshold_calibration", calibrationBody("wrong"));
  const large = checkScene("check_threshold_calibration", card, BOX, { compare: true, highlight: true });
  assert.equal(large.layers.some((each) => each.role === "outside"), true);
  const thumb = checkScene("check_threshold_calibration", card, THUMB, { compare: false, highlight: false });
  assert.deepEqual(thumb.labels, []);
  assert.ok(thumb.layers.some((each) => each.role === "line"));
  const facet = thresholdPayload("check_compare_threshold", thresholdCompareBody("amounts"));
  const pair = checkScene("check_compare_threshold", facet, BOX, { compare: false, highlight: true });
  assert.equal(pair.layers.some((each) => each.role === "outside"), false);
  assert.ok(pair.layers.some((each) => each.role === "original"));
});

// ---------------------------------------------------------------------------------------------
// A splice's threshold

/** Every vertical segment of a path: its x and its two ends. */
const verticals = (d) => [...d.matchAll(/M (-?[\d.]+) (-?[\d.]+) V (-?[\d.]+)/g)].map((m) => m.slice(1).map(Number));

test("a splice's threshold is marked at its x on Calibration by threshold, in both readings, and on both panels of By threshold", () => {
  const k = 120;
  const calibration = calibrationBody("amounts");
  const u = calibration.scores.z[k];
  calibration.threshold_mark = u;
  const rect = plotRect(BOX);
  for (const reading of ["luck", "score"]) {
    const scene = thresholdCalibrationScene(calibration, null, BOX, { ...DRAW, reading });
    // The thresholds are drawn from z[1] on, one mark each in order, so z[k]'s is the (k - 1)th.
    const x = scene.marks[k - 1].x;
    const lines = verticals(layer(scene, "threshold"));
    assert.equal(lines.length, 1, reading);
    // The luck line keeps the dashed reference style; the threshold is drawn apart from it.
    assert.deepEqual(verticals(layer(scene, "reference")), [], reading);
    assert.ok(layer(scene, "reference") !== "", `${reading}: the luck line is drawn`);
    assert.ok(Math.abs(lines[0][0] - x) < 0.01, `${reading}: ${lines[0][0]} against ${x}`);
    assert.deepEqual(lines[0].slice(1), [rect.top, rect.bottom]);
    const label = scene.labels.find((each) => each.text.startsWith("threshold "));
    assert.equal(label.text, `threshold ${u.toLocaleString("en-US", { maximumSignificantDigits: 12 })}`);
    assert.ok(Math.abs(label.x - x) <= 4.01, "the label sits beside its line");
  }
  const compare = thresholdCompareBody("amounts");
  compare.threshold_mark = u;
  const scene = thresholdGainScene(compare, null, BOX, DRAW);
  const gaps = scene.marks.filter((mark) => mark.text.includes("original minus current")).sort((a, b) => a.x - b.x);
  const lines = verticals(layer(scene, "threshold"));
  assert.equal(lines.length, 2, "one line on each panel");
  for (const line of lines) assert.ok(Math.abs(line[0] - gaps[k - 1].x) < 0.01, `${line[0]} against ${gaps[k - 1].x}`);
  assert.ok(scene.labels.some((each) => each.text.startsWith("threshold ")));
});

test("a thumbnail marks the threshold without its label", () => {
  const body = { ...calibrationBody("amounts"), threshold_mark: 10_000 };
  const scene = thresholdCalibrationScene(body, null, THUMB, DRAW);
  assert.equal(verticals(layer(scene, "threshold")).length, 1);
  assert.deepEqual(scene.labels, []);
});

test("a model with no threshold, a SuperLSS, has no mark on either view", () => {
  for (const reading of ["luck", "score"]) {
    const scene = thresholdCalibrationScene(calibrationBody("amounts"), null, BOX, { ...DRAW, reading });
    assert.equal(layer(scene, "threshold"), "", reading);
    assert.ok(!scene.labels.some((each) => each.text.startsWith("threshold ")));
  }
  const gain = thresholdGainScene(thresholdCompareBody("amounts"), null, BOX, DRAW);
  assert.equal(layer(gain, "threshold"), "");
});

test("a threshold past the last score-grid level widens the x range, so its line and label are drawn in both readings and on By threshold", () => {
  // The review's case: no validation row comes near the threshold, so the grid stops at about
  // 40% of it (last level 39,805 against a threshold of 100,000).
  const calibration = calibrationBody("amounts");
  const last = Math.max(...calibration.scores.z);
  const u = 2.5 * last;
  calibration.threshold_mark = u;
  const rect = plotRect(BOX);
  for (const reading of ["luck", "score"]) {
    const scene = thresholdCalibrationScene(calibration, null, BOX, { ...DRAW, reading });
    const lines = verticals(layer(scene, "threshold"));
    assert.equal(lines.length, 1, reading);
    assert.ok(Math.abs(lines[0][0] - rect.right) < 0.01, `${reading}: the threshold is the range's right end`);
    const lastMark = Math.max(...scene.marks.map((mark) => mark.x));
    assert.ok(lastMark < lines[0][0] - 1, `${reading}: the grid stops short of the threshold`);
    // At the right end there is no room after the line, so the label sits before it.
    assert.ok(scene.labels.some((each) => each.text.startsWith("threshold ") && each.anchor === "end"), reading);
  }
  const compare = { ...thresholdCompareBody("amounts"), threshold_mark: 2.5 * Math.max(...thresholdCompareBody("amounts").scores.z) };
  const gain = thresholdGainScene(compare, null, BOX, DRAW);
  assert.equal(verticals(layer(gain, "threshold")).length, 2);
  assert.ok(gain.labels.some((each) => each.text.startsWith("threshold ")));
});
