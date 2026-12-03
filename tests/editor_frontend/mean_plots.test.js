// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { checkScene, nearestMark } from "../../src/superglm/editor/app/chart/check_plots.js";
import { PREFERS, staircaseSteps } from "../../src/superglm/editor/app/chart/mean_plots.js";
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

/** The closed polygons of a band path, as px points (absolute M and L only). */
function polygons(d) {
  return d.split("M").filter((part) => part.trim()).map((part) => {
    const values = numbers(part.replace(/[LZ]/g, " "));
    return Array.from({ length: values.length / 2 }, (_, i) => [values[2 * i], values[2 * i + 1]]);
  });
}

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
  assert.ok(layer(scene, "original") && layer(scene, "edited"));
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
  assert.deepEqual(mean.layers.map((l) => l.role).filter((r) => r !== "outside"), ["band", "reference", "edited"]);
  assert.deepEqual(mean.labels, []);
  const compare = checkScene("check_compare", graphPayload("check_compare", "edited"), THUMB, ON);
  assert.deepEqual(compare.layers.map((l) => l.role), ["band", "band-inner", "reference", "edited"]);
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
