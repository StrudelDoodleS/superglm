// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  GAMMA_CV_MAX,
  PROBABILITY_MIN,
  lawOf,
} from "../../src/superglm/editor/app/distribution/families.js";
import { formatAmount, formatChance } from "../../src/superglm/editor/app/distribution/line.js";
import { createEditorClient } from "../../src/superglm/editor/app/api/client.js";
import {
  DISTRIBUTION_FAILED,
  DISTRIBUTION_UNDRAWABLE,
  defaultLineState,
  distributionFailure,
  guardedPanelModel,
  panelModel,
  thresholdMark,
} from "../../src/superglm/editor/app/views/distribution_panel.js";
import { CHANCE_NOT_DRAWN } from "../../src/superglm/editor/app/distribution/splice.js";
import {
  clampToPlot,
  fanBeyondRegion,
  fanPixels,
  rampColour,
  spreadLabels,
} from "../../src/superglm/editor/app/chart/fan.js";
import {
  decadeTicks,
  dotPosition,
  ridgeLayout,
  ridgeShape,
} from "../../src/superglm/editor/app/chart/ridges.js";

const LOG = { kind: "log" };
const FLOORED = { kind: "floored_log", floor: 0.05 };

/** A log-normal panel: row 1 is edited, rows 0 and 2 are as fitted. */
function lognormalPanel(overrides = {}) {
  const fitted = [[7.0, -0.2], [7.2, 0.0], [7.5, 0.1]];
  const edited = [[7.0, -0.2], [7.2, 0.3], [7.5, 0.1]];
  return {
    feature: "age",
    family: "lognormal_mean",
    kind: "numeric",
    empty_reason: null,
    rows: [
      { label: "18", x: 18, level: null },
      { label: "1.25e+04", x: 12500, level: null },
      { label: "60", x: 60, level: null },
    ],
    columns: [{ x: 18, level: null }, { x: 39, level: null }, { x: 60, level: null }],
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      { name: "scale", label: "CV", role: "spread", link: FLOORED },
    ],
    term_keys: { mean: "mean:age", scale: "scale:age" },
    eta: { fitted: { rows: fitted, columns: fitted }, edited: { rows: edited, columns: edited } },
    amount_axis: { min_log10: 1, max_log10: 6, clipped_below: false },
    amount_unit: "€",
    reference: [{ column: "region", value: "North" }],
    cap_note: null,
    ...overrides,
  };
}

const LINKS = [LOG, FLOORED];
const lawAt = (eta) => lawOf("lognormal_mean", eta, LINKS);
const AMOUNT = { mode: "amount", value: 25000, style: "percent" };

test("in amount mode beyond is each row's chance above the line", () => {
  const panel = lognormalPanel();
  const model = panelModel(panel, AMOUNT, "edited");
  assert.equal(model.rows.length, 3);
  model.rows.forEach((row, i) => {
    const expected = lawAt(panel.eta.edited.rows[i]).sf(AMOUNT.value);
    assert.equal(row.beyond, expected);
    assert.equal(row.readout, formatChance(expected, "percent"));
  });
  assert.equal(model.line.pinned, false);
});

test("in percentile mode the readout is the amount at the percentile", () => {
  const panel = lognormalPanel();
  const state = { mode: "percentile", value: 0.995, style: "percent" };
  const model = panelModel(panel, state, "edited");
  model.rows.forEach((row, i) => {
    const amount = lawAt(panel.eta.edited.rows[i]).quantile(0.995);
    assert.equal(row.beyond, amount);
    assert.equal(row.readout, formatAmount(amount, "€"));
  });
});

test("the parameters are read by role, whatever their payload order", () => {
  const panel = lognormalPanel();
  const swap = (rows) => rows.map(([mean, spread]) => [spread, mean]);
  const swapped = lognormalPanel({
    parameters: [...panel.parameters].reverse(),
    eta: {
      fitted: { rows: swap(panel.eta.fitted.rows), columns: swap(panel.eta.fitted.columns) },
      edited: { rows: swap(panel.eta.edited.rows), columns: swap(panel.eta.edited.columns) },
    },
  });
  const a = panelModel(panel, AMOUNT, "edited").rows.map((row) => row.beyond);
  const b = panelModel(swapped, AMOUNT, "edited").rows.map((row) => row.beyond);
  assert.deepEqual(b, a);
});

test("ghost is the fitted readout, present only where the fitted eta differs", () => {
  const panel = lognormalPanel();
  const edited = panelModel(panel, AMOUNT, "edited");
  assert.equal(edited.rows[0].ghost, undefined);
  assert.equal(edited.rows[2].ghost, undefined);
  const fittedChance = lawAt(panel.eta.fitted.rows[1]).sf(AMOUNT.value);
  assert.equal(edited.rows[1].ghost, formatChance(fittedChance, "percent"));
  assert.equal(edited.rows[1].ghostBeyond, fittedChance);

  const fitted = panelModel(panel, AMOUNT, "fitted");
  assert.ok(fitted.rows.every((row) => row.ghost === undefined));

  // Task 17's preview: explicit rows and columns.
  const preview = {
    rows: [[7.0, -0.2], [7.2, 0.0], [7.6, 0.1]],
    columns: panel.eta.edited.columns,
  };
  const previewed = panelModel(panel, AMOUNT, preview);
  assert.deepEqual(previewed.rows.map((row) => row.ghost !== undefined), [false, false, true]);
  assert.equal(previewed.rows[2].beyond, lawAt(preview.rows[2]).sf(AMOUNT.value));
});

test("a ghost appears for any eta change, even one that prints the same readout", () => {
  const panel = lognormalPanel();
  // A change far below the readout's printed digits is still a change.
  const edited = panel.eta.fitted.rows.map(([mean, spread], i) => [i === 0 ? mean + 1e-12 : mean, spread]);
  const nudged = lognormalPanel({ eta: { ...panel.eta, edited: { rows: edited, columns: edited } } });
  const model = panelModel(nudged, AMOUNT, "edited");
  assert.equal(model.rows[0].readout, model.rows[0].ghost);
  assert.equal(model.rows[1].ghost, undefined);
});

test("an amount outside the axis keeps its readouts and pins the line", () => {
  const panel = lognormalPanel();
  for (const value of [5e7, 0.5]) {
    const model = panelModel(panel, { mode: "amount", value, style: "one_in" }, "edited");
    assert.equal(model.line.pinned, true);
    assert.equal(model.line.value, value);
    assert.equal(model.line.log10, value > 1 ? 6 : 1);
    model.rows.forEach((row, i) => {
      const expected = lawAt(panel.eta.edited.rows[i]).sf(value);
      assert.equal(row.beyond, expected);
      assert.equal(row.readout, formatChance(expected, "one_in"));
    });
    assert.match(model.line.hint, /axis/);
    // The text box keeps the typed amount, not the axis edge.
    // The box holds the number alone; the unit is in the line's label.
    assert.equal(model.line.text, formatAmount(value, null));
    assert.equal(model.line.label, formatAmount(value, "€"));
  }
});

test("a probability outside the computable range is clamped and shown pinned", () => {
  const panel = lognormalPanel();
  for (const [value, clamped] of [[1 - 1e-15, 1 - PROBABILITY_MIN], [1e-15, PROBABILITY_MIN]]) {
    // Unclamped, the law refuses it.
    assert.throws(() => lawAt(panel.eta.edited.rows[0]).quantile(value), RangeError);
    const model = panelModel(panel, { mode: "percentile", value, style: "percent" }, "edited");
    assert.equal(model.line.pinned, true);
    assert.equal(model.line.p, clamped);
    assert.equal(model.line.value, value);
    assert.ok(model.line.hint);
    model.rows.forEach((row, i) => {
      assert.equal(row.beyond, lawAt(panel.eta.edited.rows[i]).quantile(clamped));
    });
  }
  const inside = panelModel(panel, { mode: "percentile", value: 0.99, style: "percent" }, "edited");
  assert.equal(inside.line.pinned, false);
  assert.equal(inside.line.hint, null);
});

test("a gamma CV above GAMMA_CV_MAX is drawn at GAMMA_CV_MAX and shown pinned", () => {
  const tooWide = Math.log(GAMMA_CV_MAX) + 1;
  const rows = [[6.0, Math.log(0.8)], [6.0, tooWide]];
  const panel = lognormalPanel({
    family: "gamma",
    rows: [{ label: "a", x: null, level: "a" }, { label: "b", x: null, level: "b" }],
    columns: [{ x: null, level: "a" }, { x: null, level: "b" }],
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      { name: "scale", label: "CV", role: "spread", link: LOG },
    ],
    kind: "levels",
    eta: { fitted: { rows, columns: rows }, edited: { rows, columns: rows } },
  });
  // Unclamped, the law refuses it.
  assert.throws(() => lawOf("gamma", rows[1], [LOG, LOG]), RangeError);
  const model = panelModel(panel, AMOUNT, "edited");
  assert.equal(model.rows[0].spreadPinned, false);
  assert.equal(model.rows[1].spreadPinned, true);
  const capped = lawOf("gamma", [6.0, Math.log(GAMMA_CV_MAX)], [LOG, LOG]);
  assert.equal(model.rows[1].beyond, capped.sf(AMOUNT.value));
  assert.ok(
    model.rows[1].title.endsWith(
      `The CV is drawn at ${GAMMA_CV_MAX}, the largest the panel computes.`
    )
  );
  assert.ok(!model.rows[0].title.includes("The CV is drawn"));
  assert.equal(
    model.spreadNote,
    `Where the CV exceeds ${GAMMA_CV_MAX}, the panel draws it at ${GAMMA_CV_MAX}, the largest it computes: age b.`
  );
  assert.ok(model.fan.columns[1].spreadPinned);
  // Level rows are labelled by their level.
  assert.deepEqual(model.rows.map((row) => row.label), ["a", "b"]);
});

test("numeric rows are labelled from x with the editor's number format", () => {
  const model = panelModel(lognormalPanel(), AMOUNT, "edited");
  assert.deepEqual(model.rows.map((row) => row.label), ["18", "12500", "60"]);
});

test("a count payload renders only its empty reason", () => {
  const panel = lognormalPanel({
    family: "negative_binomial",
    kind: "empty",
    empty_reason: "Count distributions are not drawn in this panel.",
    amount_axis: null,
  });
  const model = panelModel(panel, AMOUNT, "edited");
  assert.equal(model.empty, panel.empty_reason);
  assert.deepEqual(model.rows, []);
  assert.deepEqual(model.fan.columns, []);

  // The kind alone decides: an empty payload that still carries an axis draws nothing either.
  const withAxis = panelModel({ ...panel, amount_axis: lognormalPanel().amount_axis }, AMOUNT, "edited");
  assert.equal(withAxis.empty, panel.empty_reason);
  assert.deepEqual(withAxis.rows, []);
  assert.deepEqual(withAxis.fan.columns, []);
});

test("predictors a law refuses give the panel's message instead of a throw", () => {
  const panel = lognormalPanel();
  // exp(1000) overflows float64, so lawOf refuses the mean.
  const huge = panel.eta.edited.rows.map(([, spread]) => [1000, spread]);
  assert.throws(() => panelModel(panel, AMOUNT, { rows: huge, columns: huge }), RangeError);
  assert.deepEqual(guardedPanelModel(panel, AMOUNT, { rows: huge, columns: huge }), {
    ok: false,
    message: DISTRIBUTION_UNDRAWABLE,
  });
  const fine = guardedPanelModel(panel, AMOUNT, "edited");
  assert.equal(fine.ok, true);
  assert.equal(fine.model.rows.length, 3);
});

test("a server refusal keeps its own message; a failure to answer offers a retry", () => {
  const refusal = Object.assign(new Error("Refit it with a log link to see its distribution here."), {
    status: 400,
  });
  assert.deepEqual(distributionFailure(refusal), {
    message: "Refit it with a log link to see its distribution here.",
    retry: false,
  });
  assert.deepEqual(distributionFailure(Object.assign(new Error("Internal"), { status: 500 })), {
    message: DISTRIBUTION_FAILED,
    retry: true,
  });
  assert.deepEqual(distributionFailure(new TypeError("Failed to fetch")), {
    message: DISTRIBUTION_FAILED,
    retry: true,
  });
});

test("a timeout or too many requests is offered a retry, whatever the reply's text", () => {
  for (const status of [408, 429]) {
    assert.deepEqual(distributionFailure(Object.assign(new Error(`HTTP ${status}`), { status })), {
      message: DISTRIBUTION_FAILED,
      retry: true,
    });
  }
});

test("a clipped axis carries the lower-tail hover note", () => {
  const clipped = lognormalPanel({ amount_axis: { min_log10: 1, max_log10: 6, clipped_below: true } });
  assert.equal(panelModel(clipped, AMOUNT, "edited").axisNote, "Part of the lower tail lies below the axis.");
  assert.equal(panelModel(lognormalPanel(), AMOUNT, "edited").axisNote, null);
});

test("the fan carries one column per payload column, each cut at the line", () => {
  const panel = lognormalPanel();
  const model = panelModel(panel, AMOUNT, "edited");
  assert.equal(model.fan.columns.length, 3);
  // A law with no chance of zero is drawn whole, and its marks are its own median and mean.
  assert.equal(model.aboveZero, false);
  model.fan.columns.forEach((column, i) => {
    const law = lawAt(panel.eta.edited.columns[i]);
    assert.equal(column.median, law.median);
    assert.equal(column.mean, law.mean);
    assert.equal(column.cut, Math.log10(AMOUNT.value));
  });
  const pct = panelModel(panel, { mode: "percentile", value: 0.9, style: "percent" }, "edited");
  assert.equal(pct.fan.columns[2].cut, Math.log10(lawAt(panel.eta.edited.columns[2]).quantile(0.9)));
});

test("fan lines are clamped to the plot", () => {
  const axis = { min_log10: 1, max_log10: 6 };
  assert.equal(clampToPlot(-Infinity, axis), 1);
  assert.equal(clampToPlot(9, axis), 6);
  assert.equal(clampToPlot(3.5, axis), 3.5);
  assert.equal(clampToPlot(Number.NaN, axis), 1);
});

test("fan pixels shade by density in the ramp they are given", () => {
  const panel = lognormalPanel();
  const model = panelModel(panel, AMOUNT, "edited");
  const width = 30;
  const height = 50;
  const pixels = fanPixels(model.fan, width, height, panel.amount_axis, [[255, 255, 255], [0, 0, 255]]);
  assert.equal(pixels.length, width * height * 4);
  const column = [];
  for (let y = 0; y < height; y += 1) column.push(Array.from(pixels.slice(4 * (y * width + 15), 4 * (y * width + 15) + 4)));
  // Along the white-to-blue ramp, reaching its dark end at the law's peak.
  assert.ok(column.every(([r, g, b, a]) => r === g && b === 255 && a === 255));
  assert.ok(Math.min(...column.map(([r]) => r)) <= 5);
});

test("the region past the line is the plot above the cut, whichever way the fan runs", () => {
  const axis = { min_log10: 1, max_log10: 6 };
  const numeric = { kind: "numeric", columns: [{ x: 0, cut: 4 }, { x: 1, cut: 4 }, { x: 2, cut: 2 }] };
  assert.deepEqual(fanBeyondRegion(numeric, 100, 50, axis), [
    [0, 0], [100, 0], [100, 40], [100, 40], [50, 20], [0, 20], [0, 20],
  ]);
  const levels = { kind: "levels", columns: [{ level: "a", cut: 6 }, { level: "b", cut: 1 }] };
  assert.deepEqual(fanBeyondRegion(levels, 100, 50, axis), [
    [0, 0], [100, 0], [100, 50], [50, 50], [50, 0], [0, 0],
  ]);
  // A cut off the axis stays on the plot's edge, and one that is not a number passes nothing.
  const off = { kind: "levels", columns: [{ level: "a", cut: 9 }, { level: "b", cut: Number.NaN }] };
  assert.deepEqual(fanBeyondRegion(off, 100, 50, axis), [
    [0, 0], [100, 0], [100, 50], [50, 50], [50, 0], [0, 0],
  ]);
});

test("ramp colours interpolate between their stops", () => {
  const stops = [[0, 0, 0], [100, 200, 50]];
  assert.deepEqual(rampColour(0, stops), [0, 0, 0]);
  assert.deepEqual(rampColour(1, stops), [100, 200, 50]);
  assert.deepEqual(rampColour(0.5, stops), [50, 100, 25]);
  assert.deepEqual(rampColour(7, stops), [100, 200, 50]);
});

test("fan labels are pushed apart and kept inside the plot", () => {
  const ys = spreadLabels([100, 101, 103, 300], 12, 20, 260);
  const sorted = [...ys].sort((a, b) => a - b);
  for (let i = 1; i < sorted.length; i += 1) assert.ok(sorted[i] - sorted[i - 1] >= 12 - 1e-9);
  assert.ok(ys.every((y) => y >= 20 && y <= 260));
});

test("a ridge stays inside its row, peaking at its height", () => {
  const layout = ridgeLayout(680, 3);
  const law = lawAt([7.2, 0.0]);
  const axis = { min_log10: 1, max_log10: 6 };
  const shape = ridgeShape(law, axis, layout, 1);
  const base = layout.baseOf(1);
  assert.equal(shape.points[0][0], 1);
  assert.equal(shape.points.at(-1)[0], 6);
  const ys = shape.points.map(([, y]) => y);
  assert.ok(ys.every((y) => y <= base && y >= base - layout.height - 1e-9));
  assert.ok(Math.min(...ys) <= base - layout.height * 0.99);
});

test("the dot column clamps to its fixed log scale", () => {
  assert.equal(dotPosition(1e-9, [-4, 0], 548, 612), 548);
  assert.equal(dotPosition(1, [-4, 0], 548, 612), 612);
  assert.equal(dotPosition(1e-2, [-4, 0], 548, 612), 580);
  assert.equal(dotPosition(0, [-4, 0], 548, 612), 548);
});

test("decade ticks thin out so their labels do not collide", () => {
  const all = decadeTicks({ min_log10: 1, max_log10: 6 }, 500, 40);
  assert.deepEqual(all, [1, 2, 3, 4, 5, 6]);
  const thin = decadeTicks({ min_log10: -4, max_log10: 6 }, 200, 40);
  for (let i = 1; i < thin.length; i += 1) assert.ok((thin[i] - thin[i - 1]) * 20 >= 40);
  assert.ok(thin.includes(6));
});

test("the client posts the feature to /distribution", async () => {
  const requests = [];
  const client = createEditorClient({
    fetchImpl: async (url, options) => {
      requests.push({ url: String(url), body: JSON.parse(String(options?.body)) });
      return new Response(JSON.stringify({ status: "superseded", model_revision: 2 }), { status: 200 });
    },
  });
  assert.deepEqual(await client.distribution("scale:age"), { status: "superseded", model_revision: 2 });
  assert.deepEqual(requests, [{ url: "/distribution", body: { feature: "scale:age" } }]);
});

test("the line starts at the decade nearest the middle row's 95th percentile", () => {
  const panel = lognormalPanel();
  const q = lawAt(panel.eta.edited.rows[1]).quantile(0.95);
  assert.deepEqual(defaultLineState(panel), {
    mode: "amount",
    value: 10 ** Math.round(Math.log10(q)),
    style: "percent",
  });
});

// ---------------------------------------------------------------------------------------------
// A splice term's panel

// Written by tests/test_editor_distribution_fixtures.py from the library's Splice: each row's
// per-piece predictors, and the library's answers at them with their condition numbers.
const SPLICE_LAWS = JSON.parse(
  readFileSync(new URL("./fixtures/splice_laws.json", import.meta.url), "utf8")
);
const SPLICE_AXIS = { min_log10: -4, max_log10: 8, clipped_below: false };

/** A splice panel whose rows are a fixture splice's rows, each its own level. */
function splicePanelOf(splice, { edited = null, sweep = "levels", link = splice.exceedance_link } = {}) {
  const fitted = splice.rows.map((row) => row.eta);
  const points = splice.rows.map((_, i) => ({ label: `r${i}`, x: null, level: `r${i}` }));
  const shown = edited ?? fitted;
  return {
    kind: "splice",
    sweep,
    feature: "row",
    empty_reason: null,
    rows: points,
    columns: points.map(({ x, level }) => ({ x, level })),
    parameters: [],
    term_keys: { "body.mean": "body.mean:row" },
    pieces: { fitted: { rows: fitted, columns: fitted }, edited: { rows: shown, columns: shown } },
    slot: { piece: "body", index: 0 },
    splice: {
      threshold: splice.threshold,
      method: splice.method,
      body_family: splice.body_family,
      body_links: splice.body_links,
      tail_links: splice.tail_links,
      exceedance_link: link,
    },
    amount_axis: SPLICE_AXIS,
    amount_unit: null,
    reference: [],
    cap_note: null,
  };
}

const within = (actual, r, what) =>
  assert.ok(
    Math.abs(actual - r.value) <= 1e4 * Number.EPSILON * Math.max(1, r.kappa) * Math.abs(r.value),
    `${what}: ${actual} against the library's ${r.value}`
  );

test("a splice panel draws each row's whole spliced law: its chance above the threshold and its 99th percentile are the library's", () => {
  for (const splice of SPLICE_LAWS.splices) {
    const panel = splicePanelOf(splice);
    const above = panelModel(panel, { mode: "amount", value: splice.threshold, style: "percent" }, "edited");
    const at99 = panelModel(panel, { mode: "percentile", value: 0.99, style: "percent" }, "edited");
    const label = `${splice.body_family} ${splice.method}`;
    splice.rows.forEach((row, i) => {
      within(above.rows[i].beyond, row.above, `${label} row ${i} chance above u`);
      within(at99.rows[i].beyond, row.quantile.find((r) => r.p === 0.99), `${label} row ${i} 99th`);
      within(above.rows[i].mean, row.mean, `${label} row ${i} mean`);
      assert.equal(above.rows[i].ghost, undefined, "nothing edited, no ghost");
    });
    assert.equal(above.threshold, splice.threshold);
    assert.equal(above.empty, null);
  }
});

test("a splice row moved by an edit keeps the fitted row's readout as its ghost", () => {
  const splice = SPLICE_LAWS.splices[0];
  const edited = splice.rows.map((row) => row.eta);
  edited[1] = { ...edited[1], exceedance: edited[1].exceedance + 0.5 };
  const panel = splicePanelOf(splice, { edited });
  const model = panelModel(panel, { mode: "amount", value: splice.threshold, style: "percent" }, "edited");
  model.rows.forEach((row, i) => assert.equal(row.ghost === undefined, i !== 1, `row ${i}`));
  within(model.rows[1].ghostBeyond, splice.rows[1].above, "the ghost is the fitted law's");
  // In the split method the chance above the threshold is the chance-above model's own.
  const q = 1 / (1 + Math.exp(-edited[1].exceedance));
  assert.ok(Math.abs(model.rows[1].beyond - q) <= 64 * Number.EPSILON * q);
});

test("a splice panel's fan follows how its term sweeps the column", () => {
  const splice = SPLICE_LAWS.splices[1];
  const line = { mode: "amount", value: splice.threshold, style: "percent" };
  assert.equal(panelModel(splicePanelOf(splice), line, "edited").fan.kind, "levels");
  assert.equal(panelModel(splicePanelOf(splice, { sweep: "numeric" }), line, "edited").fan.kind, "numeric");
});

test("a split row whose chance above its link cannot give is not drawn, and the panel says why", () => {
  const splice = SPLICE_LAWS.splices[0];
  const edited = splice.rows.map((row) => ({ ...row.eta, exceedance: -1 }));
  const panel = splicePanelOf(splice, { edited, link: { kind: "inverse" } });
  const guarded = guardedPanelModel(panel, { mode: "amount", value: 1000, style: "percent" }, "edited");
  assert.deepEqual(guarded, { ok: false, message: CHANCE_NOT_DRAWN });
});

test("a splice panel the server does not draw shows its reason", () => {
  const panel = {
    ...splicePanelOf(SPLICE_LAWS.splices[0]),
    kind: "unavailable",
    sweep: null,
    empty_reason: "The distribution panel does not draw GeneralizedGammaLSS models yet.",
    amount_axis: null,
  };
  const model = panelModel(panel, { mode: "amount", value: 1000, style: "percent" }, "edited");
  assert.equal(model.empty, panel.empty_reason);
  assert.equal(model.threshold, null);
  assert.deepEqual(defaultLineState(panel), { mode: "amount", value: 1e4, style: "percent" });
});

// A split splice of gamma body whose group A had its body CV raised to 36.9 by an edit, and whose
// chance above was lowered by 14 (the review's edges.py case, on tests/_splice_editor_cases.py's
// seeded "split" splice): rows A and B's predictors at the panel's reference row, and the
// library's in-force Splice at those rows (predict_quantile, predict_survival, predict).
const HIGH_CV = {
  splice: { threshold: 10000, method: "split", body_family: "gamma", body_links: [{ kind: "log" }, { kind: "log" }],
    tail_links: [{ kind: "log" }, { kind: "bounded_logit", lower: 0, upper: 1 }], exceedance_link: { kind: "logit" } },
  rows: [
    { body: [7.364488985316879, 3.6080226021102297], tail: [8.327131105179, -1.545767450953562], exceedance: -17.296652154129696 },
    { body: [7.422777212720323, -0.3072815025570344], tail: [8.81528702184981, -1.545767450953562], exceedance: -16.985608731503213 },
  ],
  library: { q99: [0.011404702174249168, 5737.97885431279], above1: [0.006740656075762729, 0.9999980471170226], aboveU: [3.077226053063355e-08, 4.199947270004506e-08], mean: [7.325054773251413, 1672.3800428074667] },
};

test("a gamma body's CV past the panel's largest is drawn at it, and every figure is still the splice's own", () => {
  const splice = { ...HIGH_CV.splice, rows: HIGH_CV.rows.map((eta) => ({ eta })) };
  const panel = splicePanelOf(splice);
  const read = (line) => panelModel(panel, { ...line, style: "percent" }, "edited");
  const at99 = read({ mode: "percentile", value: 0.99 });
  const above1 = read({ mode: "amount", value: 1 });
  const aboveU = read({ mode: "amount", value: HIGH_CV.splice.threshold });
  const close = (actual, expected, what) =>
    assert.ok(Math.abs(actual - expected) <= 1e-10 * Math.abs(expected), `${what}: ${actual} against the library's ${expected}`);
  for (const i of [0, 1]) {
    close(at99.rows[i].beyond, HIGH_CV.library.q99[i], `row ${i} 99th percentile`);
    close(above1.rows[i].beyond, HIGH_CV.library.above1[i], `row ${i} chance above 1`);
    close(aboveU.rows[i].beyond, HIGH_CV.library.aboveU[i], `row ${i} chance above the threshold`);
    close(at99.rows[i].mean, HIGH_CV.library.mean[i], `row ${i} mean`);
  }
  for (const i of [0, 1]) close(at99.fan.columns[i].mean, HIGH_CV.library.mean[i], `column ${i} mean`);
  // Only row A's drawing is capped, and the note says so and that the figures are the model's.
  assert.deepEqual(at99.rows.map((row) => row.spreadPinned), [true, false]);
  assert.notEqual(at99.rows[0].law, at99.rows[0].figures);
  assert.equal(at99.rows[1].law, at99.rows[1].figures);
  assert.match(at99.spreadNote, /draws it at 20.*: row r0\. Every figure reads the model's own CV\./);
});

test("the ridges and the fan mark a splice's threshold, and a SuperLSS panel's none", () => {
  const splice = SPLICE_LAWS.splices[0];
  const line = { mode: "amount", value: 1000, style: "percent" };
  const model = panelModel(splicePanelOf(splice), line, "edited");
  assert.deepEqual(thresholdMark(model, SPLICE_AXIS), {
    log10: Math.log10(splice.threshold),
    label: `threshold ${formatAmount(splice.threshold, null)}`,
    hover: `The threshold, ${formatAmount(splice.threshold, null)}: below it each row's law is the body's, above it the tail's.`,
  });
  assert.equal(thresholdMark(model, { min_log10: 4, max_log10: 8, clipped_below: false }), null, "off the axis");
  const plain = panelModel(lognormalPanel(), line, "edited");
  assert.equal(plain.threshold, null);
  assert.equal(thresholdMark(plain, plain.axis), null);
});
