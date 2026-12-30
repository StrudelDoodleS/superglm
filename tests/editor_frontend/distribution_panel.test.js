// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  GAMMA_CV_MAX,
  PROBABILITY_MIN,
  lawOf,
} from "../../src/superglm/editor/app/distribution/families.js";
import { formatAmount, formatChance, ordinal } from "../../src/superglm/editor/app/distribution/line.js";
import { TABLE_PROBABILITY_MIN, tabulatedLaw } from "../../src/superglm/editor/app/distribution/tabulated.js";
import { axisLabels, axisTicks } from "../../src/superglm/editor/app/chart/amount_axis.js";
import { createEditorClient } from "../../src/superglm/editor/app/api/client.js";
import {
  DISTRIBUTION_FAILED,
  DISTRIBUTION_UNDRAWABLE,
  ZERO_NOTE,
  defaultLineState,
  distributionFailure,
  guardedPanelModel,
  panelLaws,
  panelModel,
  thresholdMark,
} from "../../src/superglm/editor/app/views/distribution_panel.js";
import { CHANCE_NOT_DRAWN } from "../../src/superglm/editor/app/distribution/splice.js";
import {
  clampToPlot,
  fanBeyondRegion,
  fanLine,
  fanPixels,
  fanPositions,
  lineEnd,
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
    amount_axis: { scale: "log10", min: 1, max: 6, clipped_below: false },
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
    assert.equal(model.line.t, value > 1 ? 6 : 1);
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
  // The words say the figures, not only the picture, are read at the cap.
  assert.match(model.rows[1].title, /CV is drawn at 20, the largest the panel computes.*figures.*20/);
  assert.ok(!model.rows[0].title.includes("CV is drawn"));
  assert.match(
    model.spreadNote,
    /^Where the CV exceeds 20, the panel draws it at 20, the largest it computes: age b\..*chance.*percentiles.*20/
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
  const clipped = lognormalPanel({ amount_axis: { scale: "log10", min: 1, max: 6, clipped_below: true } });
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
  const axis = { scale: "log10", min: 1, max: 6 };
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
  const axis = { scale: "log10", min: 1, max: 6 };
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
  const axis = { scale: "log10", min: 1, max: 6 };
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
  const all = decadeTicks({ min: 1, max: 6 }, 500, 40);
  assert.deepEqual(all, [1, 2, 3, 4, 5, 6]);
  const thin = decadeTicks({ min: -4, max: 6 }, 200, 40);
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
const SPLICE_AXIS = { scale: "log10", min: -4, max: 8, clipped_below: false };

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
    hover: `The threshold, ${formatAmount(splice.threshold, null)}: below it each row follows the law for values up to the threshold; above it, the law for values above the threshold.`,
  });
  assert.equal(thresholdMark(model, { scale: "log10", min: 4, max: 8, clipped_below: false }), null, "off the axis");
  const plain = panelModel(lognormalPanel(), line, "edited");
  assert.equal(plain.threshold, null);
  assert.equal(thresholdMark(plain, plain.axis), null);
});

// Written by tests/test_editor_tabulated_fixtures.py: each case's law table, from its family's own maths.
const TABLES = JSON.parse(readFileSync(new URL("./fixtures/tabulated_laws.json", import.meta.url), "utf8"));
const tableOf = (name) => TABLES.cases.find((c) => c.name === name).table;

/**
 * A panel of a family the browser has no maths for, drawn from the server's tables: rows 0 to 2
 * are Lomax laws, row 1 edited to another. `edited` is null where nothing is edited.
 */
function tabulatedPanel(overrides = {}) {
  const [a, b, c, d] = ["LomaxLSS", "LomaxLSS[1000.0, 50.0]", "LomaxLSS[1000.0, 1.1]", "GeneralizedGammaLSS"].map(tableOf);
  const fittedEta = [[6.9, 1.1], [6.9, 3.9], [6.9, 0.1]];
  const editedEta = [[6.9, 1.1], [7.2, 3.9], [6.9, 0.1]];
  return {
    feature: "age",
    family: null,
    kind: "numeric",
    empty_reason: null,
    rows: [
      { label: "18", x: 18, level: null },
      { label: "54", x: 54, level: null },
      { label: "90", x: 90, level: null },
    ],
    columns: [{ x: 18, level: null }, { x: 54, level: null }, { x: 90, level: null }],
    parameters: [
      { name: "scale", label: "Scale", role: "average", link: LOG, description: "The scale." },
      { name: "shape", label: "Shape", role: "spread", link: LOG, description: "The tail's shape." },
    ],
    term_keys: { scale: "scale:age", shape: "shape:age" },
    eta: { fitted: { rows: fittedEta, columns: fittedEta }, edited: { rows: editedEta, columns: editedEta } },
    laws: { fitted: { rows: [a, b, c], columns: [a, b, c] }, edited: { rows: [a, d, c], columns: [a, d, c] } },
    accuracy_note: null,
    amount_axis: { scale: "log10", min: 0, max: 6, clipped_below: false },
    amount_unit: "£",
    reference: [],
    cap_note: null,
    ...overrides,
  };
}

const tabulated = (table, scale = "log10") => tabulatedLaw(table, scale);

test("a tabulated panel reads its rows from the tables", () => {
  const panel = tabulatedPanel();
  const state = { mode: "amount", value: 2000, style: "percent" };
  const model = panelModel(panel, state, "edited");
  model.rows.forEach((row, i) => {
    const expected = tabulated(panel.laws.edited.rows[i]).sf(2000);
    assert.equal(row.beyond, expected);
    assert.equal(row.readout, formatChance(expected, "percent"));
    assert.equal(row.cut, Math.log10(2000));
  });
  // Only the edited row carries the fitted reading beside its own.
  assert.equal(model.rows[0].ghost, undefined);
  assert.equal(model.rows[2].ghost, undefined);
  const fitted = tabulated(panel.laws.fitted.rows[1]).sf(2000);
  assert.equal(model.rows[1].ghostBeyond, fitted);
  assert.equal(model.rows[1].ghost, formatChance(fitted, "percent"));
  model.fan.columns.forEach((column, i) => {
    assert.equal(column.median, tabulated(panel.laws.edited.columns[i]).median);
  });

  const at = panelModel(panel, { mode: "percentile", value: 0.995, style: "percent" }, "edited");
  at.rows.forEach((row, i) => {
    const amount = tabulated(panel.laws.edited.rows[i]).quantile(0.995);
    assert.equal(row.beyond, amount);
    assert.equal(row.readout, formatAmount(amount, "£"));
  });

  // Nothing edited: the fitted tables are drawn, with no ghost.
  const unedited = tabulatedPanel({ laws: { ...panel.laws, edited: null }, eta: { ...panel.eta, edited: panel.eta.fitted } });
  const plain = panelModel(unedited, state, "edited");
  plain.rows.forEach((row, i) => {
    assert.equal(row.beyond, tabulated(panel.laws.fitted.rows[i]).sf(2000));
    assert.equal(row.ghost, undefined);
  });
  // The accuracy note follows the caption.
  const noted = panelModel(tabulatedPanel({ accuracy_note: "Read these as approximate." }), state, "edited");
  assert.equal(noted.caption, "No other feature enters the model. Read these as approximate.");
});

test("a preview on a tabulated panel draws the edited tables", () => {
  const panel = tabulatedPanel();
  const preview = { rows: [[6.9, 1.1], [7.9, 3.9], [6.9, 0.1]], columns: panel.eta.edited.columns };
  const laws = panelLaws(panel, preview);
  assert.equal(laws, panelLaws(panel, "edited"));
  assert.notEqual(laws, panelLaws(panel, "fitted"));
  laws.rows.forEach(({ law, spreadPinned }, i) => {
    assert.equal(spreadPinned, false);
    assert.equal(law.sf(2000), tabulated(panel.laws.edited.rows[i]).sf(2000));
  });
  const model = panelModel(panel, { mode: "amount", value: 2000, style: "percent" }, preview);
  model.rows.forEach((row, i) => assert.equal(row.beyond, tabulated(panel.laws.edited.rows[i]).sf(2000)));
  // A fast path's laws are built from the predictors, once per set of them.
  const fast = lognormalPanel();
  assert.equal(panelLaws(fast, "edited"), panelLaws(fast, "edited"));
  assert.equal(panelLaws(fast, preview).rows[1].law.sf(2000), lawAt(preview.rows[1]).sf(2000));
});

test("a tabulated atom reads zero inside it", () => {
  const atom = tableOf("TweedieLSS[1.0, 2.0, 1.5]");
  const panel = tabulatedPanel({
    laws: { fitted: { rows: [atom, atom, atom], columns: [atom, atom, atom] }, edited: null },
    eta: { fitted: tabulatedPanel().eta.fitted, edited: tabulatedPanel().eta.fitted },
  });
  const inside = panelModel(panel, { mode: "percentile", value: atom.zero / 2, style: "percent" }, "edited");
  for (const row of inside.rows) {
    assert.equal(row.zero, atom.zero);
    assert.equal(row.readsZero, true);
    assert.equal(row.beyond, 0);
    assert.equal(row.readout, formatAmount(0, "£"));
  }
  assert.equal(inside.zeroNote, ZERO_NOTE);
  assert.equal(inside.aboveZero, true);
  const above = panelModel(panel, { mode: "amount", value: 0.5, style: "percent" }, "edited");
  assert.equal(above.rows[0].beyond, tabulated(atom).sf(0.5));
  assert.match(above.rows[0].title, /chance of exactly zero 36\.8%/);
});

test("the line's percentile is pinned to one in a million either way on a tabulated panel", () => {
  assert.equal(ordinal(TABLE_PROBABILITY_MIN), "0.0001th");
  assert.equal(ordinal(1 - TABLE_PROBABILITY_MIN), "99.9999th");
  const panel = tabulatedPanel();
  for (const [value, pinned] of [[1e-9, TABLE_PROBABILITY_MIN], [1 - 1e-9, 1 - TABLE_PROBABILITY_MIN]]) {
    const model = panelModel(panel, { mode: "percentile", value, style: "percent" }, "edited");
    assert.equal(model.line.p, pinned);
    assert.equal(model.line.pinned, true);
    assert.equal(
      model.line.hint,
      `Percentiles are computed from the 0.0001th to the 99.9999th, so the line is drawn at the ${ordinal(pinned)}.`
    );
    model.rows.forEach((row, i) => assert.equal(row.beyond, tabulated(panel.laws.edited.rows[i]).quantile(pinned)));
  }
  for (const value of [TABLE_PROBABILITY_MIN, 0.5, 0.999]) {
    assert.equal(panelModel(panel, { mode: "percentile", value, style: "percent" }, "edited").line.pinned, false);
  }
  // A fast path still computes down to PROBABILITY_MIN.
  const fast = panelModel(lognormalPanel(), { mode: "percentile", value: 1e-9, style: "percent" }, "edited");
  assert.equal(fast.line.pinned, false);
});

test("an infinite mean draws no mean line", () => {
  const heavy = { ...tableOf("LomaxLSS[1000.0, 1.1]"), mean: "infinite" };
  const unknown = { ...tableOf("LomaxLSS"), mean: null };
  const finite = tableOf("LomaxLSS[1000.0, 50.0]");
  const sets = { rows: [heavy, unknown, finite], columns: [finite, heavy, unknown, finite] };
  const panel = tabulatedPanel({
    columns: [18, 42, 66, 90].map((x) => ({ x, level: null })),
    laws: { fitted: sets, edited: null },
  });
  const model = panelModel(panel, { mode: "amount", value: 2000, style: "percent" }, "edited");
  assert.equal(model.rows[0].mean, Infinity);
  assert.ok(Number.isNaN(model.rows[1].mean));
  assert.match(model.rows[0].title, /^age 18: median £[\d,.]+, mean infinite; chance above £2,000: /);
  assert.match(model.rows[1].title, /^age 54: median £[\d,.]+; chance above £2,000: /);
  assert.match(model.rows[2].title, /^age 90: median £[\d,.]+, mean £[\d,.]+; chance above /);

  // The fan's mean line leaves out each column whose mean is not a number it can place, and is
  // named at the last one it reaches.
  const fan = model.fan;
  const placed = (/** @type {{mean: number}} */ c) => (Number.isFinite(c.mean) ? c.mean : null);
  assert.equal(lineEnd(fan, placed), fan.columns[3].mean);
  assert.equal(lineEnd({ ...fan, columns: fan.columns.slice(0, 3) }, placed), fan.columns[0].mean);
  assert.equal(lineEnd({ ...fan, columns: fan.columns.slice(1, 3) }, placed), null);
  const y = (/** @type {number} */ l) => 100 - 10 * l;
  const positions = fanPositions(fan);
  const mean = fanLine(fan, positions, (c) => (Number.isFinite(c.mean) ? y(Math.log10(c.mean)) : null), 0, 300);
  assert.equal(mean, `M0.0,${y(Math.log10(fan.columns[0].mean)).toFixed(1)} M300.0,${y(Math.log10(fan.columns[3].mean)).toFixed(1)}`);
  assert.equal(fanLine(fan, positions, () => null, 0, 300), "");
  const levels = { kind: "levels", columns: fan.columns };
  assert.equal(fanLine(levels, fanPositions(levels), (c) => (Number.isFinite(c.mean) ? 5 : null), 0, 400), "M0.0,5.0 L100.0,5.0 M300.0,5.0 L400.0,5.0");
  // Where every value is finite, the path is the one master drew.
  const all = fanLine(fan, positions, () => 7, 0, 300);
  assert.equal(all, "M0.0,7.0 L100.0,7.0 L200.0,7.0 L300.0,7.0");
});

test("a real-line panel draws on a linear axis and takes a negative line", () => {
  const gaussian = tableOf("GaussianLS");
  const wide = tableOf("GaussianLS[5.0, 1000.0]");
  const panel = tabulatedPanel({
    laws: { fitted: { rows: [gaussian, wide, gaussian], columns: [gaussian, wide, gaussian] }, edited: null },
    eta: { fitted: tabulatedPanel().eta.fitted, edited: tabulatedPanel().eta.fitted },
    amount_axis: { scale: "linear", min: -3000, max: 3000, clipped_below: false },
  });
  const model = panelModel(panel, { mode: "amount", value: -50, style: "percent" }, "edited");
  assert.equal(model.line.t, -50);
  assert.equal(model.line.pinned, false);
  assert.equal(model.line.label, "−£50");
  model.rows.forEach((row, i) => {
    assert.equal(row.beyond, tabulated(panel.laws.fitted.rows[i], "linear").sf(-50));
    assert.equal(row.cut, -50);
    assert.equal(row.zero, 0);
  });
  assert.equal(model.aboveZero, false);
  const at = panelModel(panel, { mode: "percentile", value: 0.1, style: "percent" }, "edited");
  at.rows.forEach((row, i) => {
    const q = tabulated(panel.laws.fitted.rows[i], "linear").quantile(0.1);
    assert.equal(row.cut, q);
    assert.equal(row.readout, formatAmount(q, "£"));
  });
  // Off the axis the line pins to its edge in the axis's own coordinate.
  const off = panelModel(panel, { mode: "amount", value: -5000, style: "percent" }, "edited");
  assert.equal(off.line.t, -3000);
  assert.equal(off.line.pinned, true);
  // The line starts near the middle row's 95th percentile, 1,650, on a round step of the axis.
  assert.equal(defaultLineState(panel).value, 2000);
});

test("a share's hover text names only the ends it has a chance at", () => {
  // Uniform interior on (0, 1), paired with a mass at 1 and then masses at both ends.
  const u = Array.from({ length: 105 }, (_, i) => -13 + i / 4);
  const t = u.map((v) => 1 / (1 + Math.exp(-v)));
  for (const [zero, words] of /** @type {Array<[number, RegExp]>} */ ([
    [0, /chance of exactly 1 25\.0%, so/], [0.25, /chance of exactly 0 25\.0% and of exactly 1 25\.0%, so/],
  ])) {
    const share = { zero, one: 0.25, mean: 0.5, u, t, slope: t.map((p) => p * (1 - p)), error: 0, unchecked: 0 };
    const panel = tabulatedPanel({
      laws: { fitted: { rows: [share, share, share], columns: [share, share, share] }, edited: null },
      amount_axis: { scale: "linear", min: 0, max: 1, clipped_below: false },
    });
    assert.match(panelModel(panel, { mode: "amount", value: 0.5, style: "percent" }, "edited").rows[0].title, words);
  }
});

/** A table of the normal law at `location` and `scale`: the GaussianLS table is location 50, scale 200. */
function normalTable(location, scale) {
  const { t, slope, ...rest } = tableOf("GaussianLS");
  return { ...rest, mean: location, t: t.map((v) => location + ((v - 50) / 200) * scale), slope: slope.map((v) => (v / 200) * scale) };
}

test("a line on a narrow linear axis moves, and its amounts are told apart", () => {
  const table = normalTable(10000, 1);
  const panel = tabulatedPanel({
    laws: { fitted: { rows: [table, table, table], columns: [table, table, table] }, edited: null },
    eta: { fitted: tabulatedPanel().eta.fitted, edited: tabulatedPanel().eta.fitted },
    amount_axis: { scale: "linear", min: 9996, max: 10004, clipped_below: false },
  });
  assert.equal(defaultLineState(panel).value, 10002);
  const above = panelModel(panel, { mode: "amount", value: 9998.25, style: "percent" }, "edited");
  assert.equal(above.line.t, 9998.25);
  assert.deepEqual([above.line.label, above.line.text], ["£9,998.25", "9,998.25"]);
  const at = (value) => panelModel(panel, { mode: "percentile", value, style: "percent" }, "edited").rows[0].readout;
  assert.deepEqual([at(0.05), at(0.5), at(0.95)], ["£9,998.36", "£10,000", "£10,001.64"]);
});

const EMPTY_TABLE = { zero: 0, mean: null, u: [], t: [], slope: [], error: 0, unchecked: 0 };

test("a row whose table is empty is named and left out, and the others are drawn", () => {
  const base = tabulatedPanel();
  const [a, d, c] = base.laws.edited.rows;
  const lost = { rows: [a, EMPTY_TABLE, c], columns: [EMPTY_TABLE, d, EMPTY_TABLE] };
  const panel = { ...base, laws: { ...base.laws, edited: lost } };
  const state = { mode: "amount", value: 2000, style: "percent" };
  const guarded = guardedPanelModel(panel, state, "edited");
  assert.equal(guarded.ok, true);
  const { rows, fan, undrawnNote } = guarded.model;
  const whole = panelModel(base, state, "edited");
  assert.deepEqual([rows[0], rows[2]].map((row) => row.readout), [whole.rows[0], whole.rows[2]].map((row) => row.readout));
  assert.deepEqual([rows[1].law, rows[1].readout, rows[1].ghost], [null, "—", whole.rows[1].ghost]);
  assert.match(rows[1].title, /^age 54: not drawn, because its amounts are too large or too small to compute, .*before the edit: /);
  // The fitted model drew the row, so the edit lost it and undoing brings it back.
  assert.equal(undrawnNote, "Not drawn: age 54. A distribution is left out where its amounts are too large or too small to compute, " +
    "or a parameter is outside the values it can take. Undo the last edit or make it smaller to draw it.");
  assert.equal(whole.undrawnNote, null);

  // The fan leaves a gap for the column: no shade, no point on any line, no edge for the colour.
  assert.deepEqual(fan.columns.map((column) => column.law === null), [true, false, true]);
  const width = 9;
  const axis = base.amount_axis;
  const ramp = [[255, 255, 255], [0, 0, 255]];
  const pixels = fanPixels(fan, width, 12, axis, ramp);
  const column = (x) => Array.from({ length: 12 }, (_, y) => pixels[4 * (y * width + x)]);
  assert.ok(column(0).every((red) => red === 255) && column(8).every((red) => red === 255));
  assert.ok(column(4).some((red) => red < 255));
  assert.ok(fanBeyondRegion(fan, width, 12, axis).flat().every(Number.isFinite));
  const cut = fanBeyondRegion({ ...fan, columns: [fan.columns[1]] }, width, 12, axis).slice(2).map(([, y]) => y);
  assert.deepEqual(new Set(fanBeyondRegion(fan, width, 12, axis).slice(2).map(([, y]) => y)), new Set(cut));

  // An unedited model's own gap blames no edit, and the line starts from the nearest drawn row.
  const fitted = { rows: [a, EMPTY_TABLE, c], columns: [a, EMPTY_TABLE, c] };
  const plain = { ...base, laws: { fitted, edited: null }, eta: { ...base.eta, edited: base.eta.fitted } };
  assert.match(panelModel(plain, state, "edited").undrawnNote, /^Not drawn: age 54\. .* it can take\.$/);
  assert.equal(defaultLineState(plain).value, defaultLineState({ ...plain, laws: { fitted: { ...fitted, rows: [a, a, c] }, edited: null } }).value);
  // With no row left there is nothing to draw, and the panel says so.
  const none = { rows: [EMPTY_TABLE, EMPTY_TABLE, EMPTY_TABLE], columns: [a, a, a] };
  assert.deepEqual(guardedPanelModel({ ...panel, laws: { ...base.laws, edited: none } }, state, "edited"),
    { ok: false, message: DISTRIBUTION_UNDRAWABLE });
});

test("a chance of nearly one of exactly zero leaves the amounts above it drawn", () => {
  const atom = { ...tableOf("TweedieLSS[1.0, 2.0, 1.5]"), zero: 0.9999990000005 };
  const panel = tabulatedPanel({
    laws: { fitted: { rows: [atom, atom, atom], columns: [atom, atom, atom] }, edited: null },
    eta: { fitted: tabulatedPanel().eta.fitted, edited: tabulatedPanel().eta.fitted },
  });
  const guarded = guardedPanelModel(panel, { mode: "percentile", value: 0.5, style: "percent" }, "edited");
  assert.equal(guarded.ok, true);
  assert.equal(guarded.model.rows[0].readsZero, true);
  assert.ok(guarded.model.rows[0].median > 0 && Number.isFinite(guarded.model.rows[0].median));
  assert.ok(defaultLineState(panel).value > 0);
});

// Written from master's panelModel (80e0ec650, and the same at 8836f45dc) for this GammaLS payload on its
// {min_log10: 1, max_log10: 6} axis: every row's readouts, ghost, marks and hover text, the fan's
// cuts and marks, both plots' decade labels and the starting line.
const MASTER = JSON.parse(readFileSync(new URL("./fixtures/fast_path_panel_master.json", import.meta.url), "utf8"));

test("a fast-path panel model is unchanged", () => {
  const { min_log10: min, max_log10: max, clipped_below } = MASTER.panel.amount_axis;
  const axis = { scale: "log10", min, max, clipped_below };
  const panel = { ...MASTER.panel, amount_axis: axis, laws: null, accuracy_note: null };
  for (const [name, state] of Object.entries(MASTER.states)) {
    const model = panelModel(panel, state, "edited");
    const drawn = JSON.parse(JSON.stringify({
      line: { ...model.line, log10: model.line.t, t: undefined },
      rows: model.rows.map(({ law, figures, ...rest }) => rest),
      fan: model.fan.columns.map(({ cut, median, mean }) => ({ cut, median, mean })),
      caption: model.caption,
    }));
    assert.deepEqual(drawn, MASTER.model[name], name);
  }
  const layout = ridgeLayout(680, 3, 46);
  const labelled = (ticks) => ticks.map((t, i) => [t, axisLabels(axis, ticks, "£")[i]]);
  assert.deepEqual(labelled(axisTicks(axis, layout.right - layout.left, 52)), MASTER.ridgeTicks);
  assert.deepEqual(labelled(axisTicks(axis, 228, 16)), MASTER.fanTicks);
  assert.deepEqual(defaultLineState(panel), MASTER.defaultLine);
});
