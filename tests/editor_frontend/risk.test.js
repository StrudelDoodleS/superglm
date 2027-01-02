import assert from "node:assert/strict";
import test from "node:test";

import {
  RISK_REQUEST,
  createRiskProfiles,
  createRiskRequest,
  moveRiskRequest,
  riskRequestKey,
  withRiskAdded,
  withRiskRemoved,
  withRiskSelected,
  withRiskStart,
  withRiskValue,
  withRiskValues
} from "../../src/superglm/editor/app/state/risk.js";
import { createRiskController, riskFailure } from "../../src/superglm/editor/app/views/risk_controller.js";
import {
  RISK_FAILED,
  RISK_SUPERSEDED,
  amountTicks,
  defaultRiskLine,
  densityTicks,
  guardedRiskModel,
  lineAt,
  outsideRange,
  plotAxis,
  riskLayout,
  riskModel,
  riskScales,
  sampleLaw
} from "../../src/superglm/editor/app/views/risk_panel.js";
import { driversModel, renderDrivers, shownValue } from "../../src/superglm/editor/app/views/risk_drivers.js";
import { meanTable, shortened, waterfallModel } from "../../src/superglm/editor/app/views/risk_mean.js";
import { countReach, nbCountLaw } from "../../src/superglm/editor/app/views/risk_counts.js";
import { TABLE_PROBABILITY_MIN } from "../../src/superglm/editor/app/distribution/tabulated.js";
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').RiskProfiles} RiskProfiles */
import { lawOf } from "../../src/superglm/editor/app/distribution/families.js";
import { nbPmf, nbSf } from "../../src/superglm/editor/app/distribution/math.js";
import { formatAmount, formatChance } from "../../src/superglm/editor/app/distribution/line.js";
import { axisLabel } from "../../src/superglm/editor/app/chart/amount_axis.js";
import { decadeLabel } from "../../src/superglm/editor/app/chart/ridges.js";
import { neutralCopy } from "./neutral_copy.js";
import { LINK_NOT_DRAWN, exceedanceChance, splicedLaw } from "../../src/superglm/editor/app/distribution/splice.js";
import {
  layerCheckText,
  parseLayer,
  renderRiskPanel,
  spliceMarkPlaces
} from "../../src/superglm/editor/app/views/risk_panel.js";
import * as riskPanel from "../../src/superglm/editor/app/views/risk_panel.js";
import { readFileSync } from "node:fs";
import { spliceBannedWords, spliceRisk, spliceRiskUnavailable } from "./splice_payloads.js";
import { installRiskDom, shownWords } from "./risk_dom.js";

/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').RiskResponse} RiskResponse */
/** @typedef {import('../../src/superglm/editor/app/state/risk.js').RiskEvent} RiskEvent */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_panel.js').LineState} LineState */

const LOG = /** @type {const} */ ({ kind: "log" });
/** @typedef {{mean: number | "infinite" | null, spread: number | "infinite" | null}} Moments */

/**
 * The walk between two risks as the server sends it, worked out here from predictors: each
 * feature's `effects` over the start's, then what the two `joint` ones add together.
 * @param {any} given @param {any} from @param {any} risk @param {(eta: number[]) => number[]} natural
 */
function walkOf(given, from, risk, natural) {
  const moved = given.features.flatMap((/** @type {any} */ feature, /** @type {number} */ j) =>
    (risk.values[feature.column] === (from.values?.[feature.column] ?? feature.reference) ? [] : [{ feature, j }]));
  /** @param {"fitted" | "edited"} which */
  const parts = (which) => {
    /** @param {any} one @param {number} p */
    const joint = (one, p) => one.joint?.[p] ?? 0;
    const moves = [
      ...moved.map((/** @type {any} */ { feature, j }) => given.parameters.map((/** @type {any} */ parameter, /** @type {number} */ p) =>
        (parameter.name in feature.terms ? risk.effects[which][j][p] - (from.effects?.[which][j][p] ?? 0) : null))),
      ...(risk.joint ? [given.parameters.map((/** @type {any} */ _, /** @type {number} */ p) => joint(risk, p) - joint(from, p) || null)] : []),
    ];
    const etas = [(from.eta ?? from)[which]];
    for (const move of moves) etas.push(etas[etas.length - 1].map((/** @type {number} */ v, /** @type {number} */ p) => v + (move[p] ?? 0)));
    return given.parameters.map((/** @type {any} */ { display }, /** @type {number} */ p) => {
      const turned = display?.kind === "inverse_theta";
      const finite = (/** @type {number} */ v) => (Number.isFinite(v) ? v : null);
      return {
        start: etas[0][p],
        amounts: etas.map((eta) => finite(turned ? 1 / natural(eta)[p] : natural(eta)[p])),
        moves: moves.map((move) => move[p]),
        effects: moves.map(({ [p]: m }) => (m === null ? null : finite(display?.kind === "additive" ? m : Math.exp(turned ? -m : m)))),
        settled: moves.map(() => true),
        held: moves.map(() => ""),
      };
    });
  };
  const steps = moved.map((/** @type {any} */ { feature }) => ({ label: feature.column, column: feature.column }));
  if (risk.joint) steps.push({ label: "age × region", column: null });
  return { steps, fitted: parts("fitted"), edited: parts("edited") };
}

/**
 * The reply with every risk's natural parameters, moments and walks, as the server sends them,
 * worked out here from their predictors. It keeps the `reference` and `effects` it was made from.
 * @param {any} given a reply without them @param {(eta: number[]) => number[]} natural
 * @param {(theta: number[]) => Moments} moments
 * @returns {any}
 */
function described(given, natural, moments) {
  /** @param {{fitted: number[], edited: number[]}} eta */
  const of = (eta) => {
    const theta = { fitted: natural(eta.fitted), edited: natural(eta.edited) };
    return { natural: theta, moments: { fitted: moments(theta.fitted), edited: moments(theta.edited) } };
  };
  return {
    ...given,
    risks: given.risks.map((/** @type {any} */ risk, /** @type {number} */ i) => ({
      ...risk, ...of(risk.eta), law: risk.law ?? null,
      walks: {
        reference: walkOf(given, given.reference, risk, natural),
        first: i ? walkOf(given, given.risks[0], risk, natural) : null,
      },
    })),
  };
}
/** A gamma's natural parameters, the mean and the CV, and its moments. */
const GAMMA = /** @type {const} */ ([
  (/** @type {number[]} */ eta) => eta.map(Math.exp),
  (/** @type {number[]} */ theta) => ({ mean: theta[0], spread: theta[1] }),
]);
/** @type {LineState} */
const LINE = { mode: "amount", value: 1000, style: "percent" };

/**
 * A gamma reply: risk A at the reference row, and risk B when `second` gives its predictors.
 * @param {{fitted?: number[], edited?: number[], second?: number[]}} [eta]
 * @returns {RiskResponse}
 */
function reply({ fitted = [7, -0.5], edited = fitted, second } = {}) {
  const still = [[0, 0], [0, 0]];
  const risks = [{ values: { age: 40, region: "R0" }, eta: { fitted, edited }, effects: { fitted: still, edited: still } }];
  if (second) {
    const moved = [second.map((v, p) => v - fitted[p]), [0, 0]];
    risks.push({ values: { age: 22, region: "R4" }, eta: { fitted: second, edited: second }, effects: { fitted: moved, edited: moved } });
  }
  return described({
    family: "gamma",
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      { name: "scale", label: "CV", role: "spread", link: LOG }
    ],
    amount_unit: "€",
    kind: "risk",
    features: [
      { column: "age", kind: "numeric", min: 18, max: 90, reference: 40, levels: null, terms: { mean: "mean:age", scale: "scale:age" } },
      { column: "region", kind: "levels", min: null, max: null, reference: "R0", levels: ["R0", "R4"], terms: { mean: "mean:region" } }
    ],
    reference: { fitted, edited },
    risks,
    atom: false,
    amount_axis: { scale: "log10", min: 0, max: 5, clipped_below: false },
    accuracy_note: null
  }, ...GAMMA);
}

/** @param {number[]} eta the law the browser builds for these gamma predictors */
const gamma = (eta) => lawOf("gamma", eta, [LOG, LOG]);

// ---------------------------------------------------------------------------------------------
// The request's lifecycle

test("the request's table names every state and event, and every move lands where it says", () => {
  /** @type {Record<string, RiskEvent>} */
  const events = {
    ask: { type: "ask", key: "k2" },
    answer: { type: "answer", key: "k1", reply: reply() },
    fail: { type: "fail", key: "k1", message: "no", retry: true },
    close: { type: "close" }
  };
  assert.deepEqual([...RISK_REQUEST.events].sort(), Object.keys(events).sort());
  for (const status of RISK_REQUEST.states) {
    for (const type of RISK_REQUEST.events) {
      const before = { ...createRiskRequest(), status, key: "k1" };
      const after = moveRiskRequest(before, events[type]);
      const target = RISK_REQUEST.next(status, type);
      if (target === null) assert.strictEqual(after, before, `${status} takes no ${type}`);
      else assert.equal(after.status, target, `${status} --${type}--> ${target}`);
    }
  }
});

test("an answer for a request the view has moved on from changes nothing", () => {
  const first = moveRiskRequest(createRiskRequest(), { type: "ask", key: "k1" });
  const second = moveRiskRequest(first, { type: "ask", key: "k2" });

  assert.strictEqual(moveRiskRequest(second, { type: "answer", key: "k1", reply: reply() }), second);
  assert.strictEqual(moveRiskRequest(second, { type: "fail", key: "k1", message: "no", retry: true }), second);
  assert.strictEqual(moveRiskRequest(second, { type: "ask", key: "k2" }), second);
  assert.equal(moveRiskRequest(second, { type: "answer", key: "k2", reply: reply() }).status, "shown");
});

test("the last answer stays through a newer request and a failure, and goes when the view closes", () => {
  const drawn = reply();
  let request = moveRiskRequest(createRiskRequest(), { type: "ask", key: "k1" });
  request = moveRiskRequest(request, { type: "answer", key: "k1", reply: drawn });
  request = moveRiskRequest(request, { type: "ask", key: "k2" });
  assert.equal(request.status, "loading");
  assert.strictEqual(request.reply, drawn);

  request = moveRiskRequest(request, { type: "fail", key: "k2", message: "No level R9.", retry: false });
  assert.deepEqual(
    { status: request.status, message: request.message, retry: request.retry },
    { status: "failed", message: "No level R9.", retry: false }
  );
  assert.strictEqual(request.reply, drawn);
  assert.deepEqual(moveRiskRequest(request, { type: "close" }), createRiskRequest());
});

test("risks change one value at a time, and a new risk copies the selected one under the next letter", () => {
  const start = createRiskProfiles();
  const aged = withRiskValue(start, "a", "age", 30);

  assert.deepEqual(aged, { risks: [{ id: "a", values: { age: 30 } }], selected: "a", start: "first" });
  assert.strictEqual(withRiskValue(aged, "a", "age", 30), aged);
  assert.strictEqual(withRiskValue(aged, "b", "age", 50), aged, "there is no risk B to change");
  const two = withRiskAdded(aged);
  assert.deepEqual(two, { risks: [{ id: "a", values: { age: 30 } }, { id: "b", values: { age: 30 } }], selected: "b", start: "first" });
  assert.notStrictEqual(two.risks[1].values, two.risks[0].values);
  // Given values, the new risk takes them and not the selected risk's.
  assert.deepEqual(withRiskAdded(aged, { age: 61, region: "R4" }).risks[1], { id: "b", values: { age: 61, region: "R4" } });
  assert.deepEqual(withRiskValues(two, "b", {}).risks[1], { id: "b", values: {} });
  assert.strictEqual(withRiskSelected(two, "b"), two);
  assert.equal(withRiskSelected(two, "a").selected, "a");
  assert.strictEqual(withRiskSelected(two, "c"), two, "there is no risk C to select");
});

test("a removed risk frees its letter, the others keep theirs, and the last one stays", () => {
  let profiles = createRiskProfiles();
  for (let i = 0; i < 3; i += 1) profiles = withRiskAdded(profiles);
  assert.deepEqual(profiles.risks.map((risk) => risk.id), ["a", "b", "c", "d"]);

  const without = withRiskRemoved(withRiskSelected(profiles, "b"), "b");
  assert.deepEqual(without.risks.map((risk) => risk.id), ["a", "c", "d"]);
  assert.equal(without.selected, "a", "the risk before the removed one is selected");
  assert.equal(withRiskRemoved(profiles, "b").selected, "d", "another risk's removal leaves the selection");
  // The next risk takes the freed letter, so C and D keep their colours.
  assert.deepEqual(withRiskAdded(without).risks.map((risk) => risk.id), ["a", "c", "d", "b"]);

  const one = createRiskProfiles();
  assert.strictEqual(withRiskRemoved(one, "a"), one);
  let full = one;
  for (let i = 0; i < 10; i += 1) full = withRiskAdded(full);
  assert.deepEqual(full.risks.map((risk) => risk.id), ["a", "b", "c", "d", "e", "f", "g", "h"]);
  assert.strictEqual(withRiskAdded(full), full, "the tab holds eight");
});

test("a new model, a redrawn chart or a changed risk asks again, and a selection does not", () => {
  const profiles = withRiskAdded(createRiskProfiles());
  const key = riskRequestKey(3, 7, profiles);

  assert.equal(riskRequestKey(3, 7, withRiskSelected(profiles, "a")), key);
  assert.notEqual(riskRequestKey(4, 7, profiles), key);
  assert.notEqual(riskRequestKey(3, 8, profiles), key);
  assert.notEqual(riskRequestKey(3, 7, withRiskValue(profiles, "a", "age", 30)), key);
  assert.notEqual(riskRequestKey(3, 7, withRiskAdded(profiles)), key);
});

// ---------------------------------------------------------------------------------------------
// The controller

/** @param {(risks: unknown[]) => Promise<unknown>} risk */
function controllerWith(risk) {
  let draws = 0;
  const controller = createRiskController({
    client: { risk, riskRow: async () => ({ values: { age: 61, region: "R4" }, index: 5 }) },
    draw: () => { draws += 1; }
  });
  return { controller, draws: () => draws };
}

const WANT = { active: true, generation: 1, revision: 1, profiles: createRiskProfiles() };

test("the controller asks once for what the view wants and draws the answer", async () => {
  /** @type {unknown[][]} */
  const asked = [];
  const answer = reply();
  const { controller, draws } = controllerWith(async (risks) => {
    asked.push(risks);
    return answer;
  });

  controller.sync(WANT);
  controller.sync(WANT);
  assert.equal(controller.view().loading, true);
  await new Promise((resolve) => setImmediate(resolve));

  assert.deepEqual(asked, [[{}]]);
  // The answer takes the letters it was asked under.
  assert.deepEqual(controller.view().reply, { ...answer, risks: [{ ...answer.risks[0], id: "a" }] });
  assert.equal(controller.view().loading, false);
  assert.equal(controller.view().message, null);
  assert.equal(draws(), 2);

  const three = withRiskAdded(withRiskRemoved(withRiskAdded(withRiskAdded(WANT.profiles)), "b"));
  controller.sync({ ...WANT, profiles: three });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(asked[1], [{}, {}, {}]);
  controller.sync({ ...WANT, profiles: withRiskSelected(three, "a") });
  assert.equal(asked.length, 2, "selecting a risk asks nothing");
  controller.sync({ ...WANT, active: false });
  assert.equal(controller.view().reply, null);
  assert.equal(controller.request().status, "idle");
});

test("a refusal shows the server's sentence with no Retry; no answer offers Retry, which asks again", async () => {
  let calls = 0;
  const refusal = Object.assign(new Error("age must be a finite number."), { status: 400 });
  const { controller } = controllerWith(async () => {
    calls += 1;
    if (calls === 1) throw refusal;
    if (calls === 2) throw new TypeError("Failed to fetch");
    if (calls === 3) return { status: "superseded", model_revision: 2 };
    return reply();
  });
  const settle = () => new Promise((resolve) => setImmediate(resolve));

  controller.sync(WANT);
  await settle();
  assert.deepEqual(
    { message: controller.view().message, retry: controller.view().retry },
    { message: "age must be a finite number.", retry: false }
  );
  controller.retry();
  await settle();
  assert.equal(calls, 2, "Retry asks again for the request that failed");
  assert.deepEqual(
    { message: controller.view().message, retry: controller.view().retry },
    { message: RISK_FAILED, retry: true }
  );
  controller.retry();
  await settle();
  assert.equal(controller.view().message, RISK_SUPERSEDED);
  controller.retry();
  await settle();
  assert.equal(controller.view().message, null);
  assert.equal(riskFailure(Object.assign(new Error("slow"), { status: 429 })).retry, true);
});

test("a late answer to an older request is dropped", async () => {
  /** @type {Array<(value: unknown) => void>} */
  const resolvers = [];
  const { controller } = controllerWith(() => new Promise((resolve) => { resolvers.push(resolve); }));
  const older = reply({ fitted: [6, -0.5] });
  const newer = reply({ fitted: [8, -0.5] });

  controller.sync(WANT);
  controller.sync({ ...WANT, revision: 2 });
  resolvers[1](newer);
  resolvers[0](older);
  await new Promise((resolve) => setImmediate(resolve));

  const shown = /** @type {RiskResponse | null} */ (controller.view().reply);
  assert.deepEqual(shown?.risks[0].eta.fitted, newer.risks[0].eta.fitted);
});

test("a row from the book answers its values, or nothing where the server does not", async () => {
  const { controller } = controllerWith(async () => reply());
  assert.deepEqual(await controller.bookRow(), { age: 61, region: "R4" });
  const silent = createRiskController({
    client: { risk: async () => reply(), riskRow: async () => { throw new Error("down"); } },
    draw: () => {}
  });
  assert.equal(await silent.bookRow(), null);
});

// ---------------------------------------------------------------------------------------------
// What the view shows

/**
 * The table's cells by row label and column label.
 * @param {import('../../src/superglm/editor/app/views/risk_panel.js').RiskModel} model
 * @returns {Record<string, Record<string, string>>}
 */
const tableCells = (model) => Object.fromEntries(model.table.rows.map((row) => [
  row.label,
  Object.fromEntries(model.table.columns.map((column, c) => [column.label, row.cells[c]]))
]));
const NUMBER = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 3 });

test("one unedited risk is a row of the table, read from its own law, with the unit shown once", () => {
  const model = riskModel(reply(), LINE);
  const law = gamma([7, -0.5]);

  assert.equal(model.table.unit, "€");
  assert.deepEqual(model.table.columns.map((column) => column.label), ["Mean", "Median", "90th", "99th", "99.5th", "Above 1,000", "CV"]);
  assert.deepEqual(model.table.rows.map((row) => [row.swatch, row.label]), [["a", "A"]]);
  assert.equal(model.curves[0].original, null);
  assert.equal(model.selected, "a");
  const cells = tableCells(model).A;
  assert.equal(cells.Mean, NUMBER.format(law.mean));
  assert.equal(cells["99.5th"], NUMBER.format(law.quantile(0.995)));
  assert.equal(cells["Above 1,000"], `${(100 * law.sf(1000)).toFixed(1)}%`);
  assert.equal(cells.CV, Math.exp(-0.5).toFixed(3));
});

test("two risks are followed by the ratio of the second to the first", () => {
  const model = riskModel(reply({ second: [6.4, 0.1] }), LINE);
  const a = gamma([7, -0.5]);
  const b = gamma([6.4, 0.1]);

  assert.deepEqual(model.table.rows.map((row) => [row.swatch, row.label]), [["a", "A"], ["b", "B"], [null, "B ÷ A"]]);
  const ratio = tableCells(model)["B ÷ A"];
  assert.equal(ratio.Mean, `×${(b.mean / a.mean).toPrecision(3)}`);
  assert.equal(ratio["99.5th"], `×${(b.quantile(0.995) / a.quantile(0.995)).toPrecision(3)}`);
  assert.equal(ratio.CV, `×${Math.exp(0.6).toPrecision(3)}`);
  // The lower mean with the higher CV overtakes in the tail: the point of the view.
  assert.ok(b.mean < a.mean && b.quantile(0.9999) > a.quantile(0.9999));
});

test("three risks keep their letters and have no ratio, and the selection falls back to the first", () => {
  const two = reply({ second: [6.4, 0.1] });
  const three = {
    ...two,
    risks: [{ ...two.risks[0], id: /** @type {const} */ ("a") }, { ...two.risks[1], id: /** @type {const} */ ("d") }, { ...two.risks[1], id: /** @type {const} */ ("b") }]
  };
  const model = riskModel(three, LINE, "d");

  assert.deepEqual(model.curves.map((curve) => [curve.id, curve.name]), [["a", "Row A"], ["d", "Row D"], ["b", "Row B"]]);
  assert.deepEqual(model.table.rows.map((row) => row.label), ["A", "D", "B"]);
  assert.equal(model.selected, "d");
  assert.equal(riskModel(three, LINE, "c").selected, "a", "risk C is not in the reply");
});

test("one edited risk is read beside the original model's, and several are not", () => {
  const model = riskModel(reply({ fitted: [7, -0.5], edited: [7, -0.1] }), LINE);

  assert.deepEqual(
    model.table.rows.map((row) => [row.swatch, row.label]),
    [["original", "A, original"], ["a", "A"], [null, "Current ÷ original"]]
  );
  assert.ok(model.curves[0].original);
  const ratio = tableCells(model)["Current ÷ original"];
  assert.equal(ratio.CV, `×${Math.exp(0.4).toPrecision(3)}`);
  assert.equal(ratio.Mean, "×1.00");
});

test("a percentile line reads each risk's amount at it, headed 1 in N when written so", () => {
  /** @type {LineState} */
  const line = { mode: "percentile", value: 0.999, style: "one_in" };
  const model = riskModel(reply({ second: [6.4, 0.1] }), line);
  const cells = tableCells(model).A;

  assert.ok(model.table.columns.some((column) => column.label === "1 in 1,000"));
  assert.ok(!model.table.columns.some((column) => column.label.startsWith("At ")));
  assert.notEqual(cells["1 in 1,000"], cells["99th"]);
  const percent = riskModel(reply({ second: [6.4, 0.1] }), { ...line, style: "percent" });
  assert.ok(percent.table.columns.some((column) => column.label === "At 99.9th percentile"));
});

test("a percentile line at a column the table always has adds no second column", () => {
  const fixed = ["Mean", "Median", "90th", "99th", "99.5th", "CV"];
  /** @type {Array<[number, "percent" | "one_in"]>} */
  const lines = [
    [0.5, "percent"], [0.9, "percent"], [0.99, "percent"], [0.995, "percent"], [0.99, "one_in"],
    [199 / 200, "one_in"],
  ];
  for (const [value, style] of lines) {
    const model = riskModel(reply({ second: [6.4, 0.1] }), { mode: "percentile", value, style });
    assert.deepEqual(model.table.columns.map((column) => column.label), fixed, `${value} ${style}`);
  }
  const other = riskModel(reply({ second: [6.4, 0.1] }), { mode: "percentile", value: 0.97, style: "percent" });
  assert.deepEqual(other.table.columns.map((column) => column.label), [
    "Mean", "Median", "90th", "99th", "99.5th", "At 97th percentile", "CV",
  ]);
});

/**
 * A negative binomial reply: risk A with mean exp(-3) and theta 2, and risk B where `second` gives
 * its predictors.
 * @param {{edited?: number[], second?: number[]}} [eta]
 * @returns {RiskResponse}
 */
function countsReply({ edited, second } = {}) {
  const base = reply({ fitted: [-3, LN2], edited: edited ?? [-3, LN2], second });
  return described({
    ...base,
    family: "negative_binomial",
    kind: "counts",
    amount_unit: null,
    amount_axis: null,
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      {
        name: "theta", label: "Overdispersion", role: "spread", link: LOG,
        display: { kind: "inverse_theta", link: "log" }, description: OVERDISPERSION,
      }
    ]
  }, (eta) => eta.map(Math.exp), (theta) => ({ mean: theta[0], spread: null }));
}
const OVERDISPERSION = "Overdispersion (1/θ): variance = mean + mean²/θ.";
const LN2 = Math.log(2);

test("a model of counts reads each risk's chance of a count or more", () => {
  const model = riskModel(countsReply({ second: [-2, 0] }), { ...LINE, style: "percent" });
  const cells = tableCells(model);
  const [a, b] = [{ mean: Math.exp(-3), theta: 2 }, { mean: Math.exp(-2), theta: 1 }];

  assert.equal(model.empty, null);
  assert.deepEqual(model.curves, []);
  assert.deepEqual(model.counts?.map((curve) => [curve.id, curve.inForce?.mean, curve.inForce?.pmf(2), curve.original]), [
    ["a", a.mean, nbPmf(2, a.mean, a.theta), null], ["b", b.mean, nbPmf(2, b.mean, b.theta), null],
  ]);
  assert.deepEqual(model.table.columns.map((column) => column.label), ["Mean", "Exactly 0", "1 or more", "2 or more", "3 or more", "Overdispersion"]);
  assert.equal(model.table.columns[5].title, OVERDISPERSION);
  assert.equal(model.table.unit, null);
  assert.equal(cells.A.Mean, Math.exp(-3).toPrecision(3));
  assert.equal(cells.B["Exactly 0"], `${(100 * nbPmf(0, b.mean, b.theta)).toFixed(1)}%`);
  assert.equal(cells["B ÷ A"]["2 or more"], `×${(nbSf(2, b.mean, b.theta) / nbSf(2, a.mean, a.theta)).toPrecision(3)}`);
  // Risk B's mean of exp(6) leaves it next to no chance of zero beside A's.
  assert.equal(tableCells(riskModel(countsReply({ second: [6, 3] }), LINE))["B ÷ A"]["Exactly 0"], "×<0.001");
  // theta 2 against theta 1: the overdispersion 1/theta doubles.
  assert.deepEqual([cells.A.Overdispersion, cells.B.Overdispersion, cells["B ÷ A"].Overdispersion], ["0.500", "1.00", "×2.00"]);
  // The chances of none and of one or more are the whole of it.
  assert.ok(Math.abs(nbPmf(0, a.mean, a.theta) + nbSf(1, a.mean, a.theta) - 1) < 1e-12);
});

test("an edited model of counts is read beside the original, and in 1 in N where asked", () => {
  const model = riskModel(countsReply({ edited: [-3, 0] }), { ...LINE, style: "one_in" });
  assert.deepEqual(model.table.rows.map((row) => row.label), ["A, original", "A", "Current ÷ original"]);
  const original = model.counts?.[0].original;
  assert.equal(original?.mean, Math.exp(-3));
  assert.equal(original?.sf(1), nbSf(1, Math.exp(-3), 2));
  assert.match(tableCells(model).A["1 or more"], /^1 in /);
});

test("a currency stands before its figure and any other unit after it", () => {
  for (const [unit, text] of [["€", "−€1,200"], ["US$", "−US$1,200"], ["GBP", "−GBP1,200"], ["RPM", "−1,200 RPM"], ["kg", "−1,200 kg"], ["°C", "−1,200 °C"], [null, "−1,200"]]) {
    assert.equal(formatAmount(-1200, unit), text);
  }
  const axis = { scale: /** @type {const} */ ("linear"), min: 0, max: 4000, clipped_below: false };
  assert.deepEqual([axisLabel(axis, 0, "kg"), axisLabel(axis, 2000, "kg"), decadeLabel(3, "kg"), decadeLabel(3, "£")], ["0 kg", "2k kg", "1k kg", "£1k"]);
});

test("the count plot reaches the last count some risk gives a chance above its floor, within its limits", () => {
  const rare = nbCountLaw(0.05, 1);
  assert.equal(countReach([rare], -4), 3);
  const common = nbCountLaw(1.5, 1);
  const reach = countReach([rare, common], -4);
  assert.ok(reach > 3 && common.pmf(reach) >= 1e-4);
  assert.ok(reach === 12 || common.pmf(reach + 1) < 1e-4);
});

test("predictors the browser cannot compute say why instead of drawing", () => {
  const guarded = guardedRiskModel(reply({ fitted: [800, -0.5] }), LINE);
  assert.equal(guarded.ok, false);
});

test("the plots span the risks' first percentile to their 1 in 10,000 amount, on quarter decades", () => {
  const model = riskModel(reply({ second: [6.4, 0.1] }), LINE);
  const axis = /** @type {NonNullable<typeof model.axis>} */ (model.axis);
  const laws = [gamma([7, -0.5]), gamma([6.4, 0.1])];
  const low = Math.min(...laws.map((law) => Math.log10(law.quantile(0.01))));
  const high = Math.max(...laws.map((law) => Math.log10(law.quantile(0.9999))));

  assert.equal(axis.scale, "log10");
  assert.ok(axis.min <= Math.max(low, 0) && Math.max(low, 0) - axis.min < 0.25);
  assert.ok(axis.max >= high && axis.max - high < 0.25);
  assert.equal((axis.min * 4) % 1, 0);
  assert.deepEqual(plotAxis(model.curves, { scale: "log10", min: 2.5, max: 5, clipped_below: true }).min, 2.5);
});

test("a wide decade is labelled at 1, 2 and 5, and a narrow one at the decades alone", () => {
  const axis = /** @type {const} */ ({ scale: "log10", min: 2, max: 4, clipped_below: false });

  assert.deepEqual(amountTicks(axis, 600, "€").map((tick) => tick.label), ["€100", "€200", "€500", "€1k", "€2k", "€5k", "€10k"]);
  assert.deepEqual(amountTicks(axis, 200, "€").map((tick) => tick.label), ["€100", "€1k", "€10k"]);
});

test("a sampled law's chance falls as the amount rises and its density integrates to one", () => {
  const axis = /** @type {const} */ ({ scale: "log10", min: -2, max: 6, clipped_below: false });
  const { t, density, chance } = sampleLaw(gamma([7, -0.5]), axis, 800);
  const step = t[1] - t[0];

  assert.ok(chance.every((value, i) => i === 0 || value <= chance[i - 1]));
  assert.ok(Math.abs(density.reduce((sum, value) => sum + value * step, 0) - 1) < 1e-3);
});

test("a press on the plots sets the line to the amount, or to the chance on the lower plot", () => {
  const axis = /** @type {const} */ ({ scale: "log10", min: 2, max: 4, clipped_below: false });
  const layout = riskLayout(600);
  const scales = riskScales(axis, layout, 1);

  assert.deepEqual(lineAt(axis, layout, LINE, scales.x(3), layout.density.top + 10), { ...LINE, value: 1000 });
  assert.equal(lineAt(axis, layout, LINE, layout.left - 5, layout.density.top + 10), null);
  /** @type {LineState} */
  const percentile = { mode: "percentile", value: 0.5, style: "percent" };
  assert.deepEqual(lineAt(axis, layout, percentile, scales.x(3), scales.chance(-2)), { ...percentile, value: 0.99 });
  assert.equal(lineAt(axis, layout, percentile, scales.x(3), layout.density.top + 10), null);
});

test("the two plots share the height the titles and the axis leave, and never fall below a floor", () => {
  const tall = riskLayout(600, 706);
  assert.equal(tall.total, 706);
  assert.equal(tall.density.bottom - tall.density.top, tall.chance.bottom - tall.chance.top);
  assert.equal(tall.density.bottom - tall.density.top, 293);
  assert.equal(riskLayout(600, 100).density.bottom - riskLayout(600, 100).density.top, 110);
});

test("the line starts near risk A's 95th percentile where the panel has none", () => {
  const line = defaultRiskLine(reply());

  assert.equal(line.mode, "amount");
  assert.equal(line.value, Number(gamma([7, -0.5]).quantile(0.95).toPrecision(1)));
});

// ---------------------------------------------------------------------------------------------
// Every family: laws from the payload, moments from the server, a linear axis

/** A log-normal's CV, sqrt(exp(sigma^2) - 1), from its mean and sigma. */
const LOGNORMAL_MOMENTS = (/** @type {number[]} */ [mean, sigma]) => ({ mean, spread: Math.sqrt(Math.expm1(sigma * sigma)) });
const U_LIMIT = Math.log((1 - 1e-6) / 1e-6);
const KNOTS = Array.from({ length: 29 }, (_, i) => -U_LIMIT + (2 * U_LIMIT * i) / 28);

/**
 * A law table whose axis coordinate is a + b u: exactly a log-logistic on log10 (a = log10 of its
 * median, b = 1 / (beta ln 10)) and a logistic on linear (a its location, b its scale).
 * @param {number} a @param {number} b
 */
const straightTable = (a, b) => ({
  zero: 0, mean: null, u: KNOTS, t: KNOTS.map((u) => a + b * u), slope: KNOTS.map(() => b), error: 0, unchecked: 0,
});

/**
 * A reply of a family the browser has no maths for: each risk's law is the table given, and its
 * natural parameters and moments are as given.
 * @param {{scale: "log10" | "linear", tables: Array<{fitted: object, edited: object | null}>, moments: Moments[],
 *   natural?: number[][]}} given
 * @returns {RiskResponse}
 */
function tabulatedReply({ scale, tables, moments, natural }) {
  const base = reply({ second: tables.length > 1 ? [6.4, 0.1] : undefined });
  return {
    ...base,
    family: null,
    parameters: [
      { name: "scale", label: "Scale", role: "average", link: LOG },
      { name: "shape", label: "Shape", role: "spread", link: LOG }
    ],
    amount_axis: scale === "log10"
      ? { scale, min: 0, max: 5, clipped_below: false }
      : { scale, min: -800, max: 800, clipped_below: false },
    risks: base.risks.map((risk, i) => ({
      ...risk,
      natural: { fitted: natural?.[i] ?? [1, 1], edited: natural?.[i] ?? [1, 1] },
      moments: { fitted: moments[i], edited: moments[i] },
      law: /** @type {any} */ (tables[i]),
    })),
  };
}

test("a tabulated risk reads its law from the payload", () => {
  // A log-logistic with median 1,000 and beta 2: its quantile is 1000 (p / (1 - p))^(1/2).
  const b = 1 / (2 * Math.LN10);
  const model = riskModel(tabulatedReply({
    scale: "log10", tables: [{ fitted: straightTable(3, b), edited: null }], moments: [{ mean: 1571, spread: "infinite" }],
  }), LINE);
  const law = model.curves[0].law;
  assert.ok(Math.abs(law.quantile(0.9) / (1000 * 3) - 1) < 1e-9);
  assert.ok(Math.abs(law.sf(1000) - 0.5) < 1e-9);
  const cells = tableCells(model).A;
  assert.equal(cells.Median, "1,000");
  assert.equal(cells["99th"], NUMBER.format(1000 * Math.sqrt(99)));
  assert.equal(cells["Above 1,000"], "50.0%");
  assert.equal(cells.Mean, "1,570");
  assert.equal(model.axis?.scale, "log10");
  // A table spans one in a million either way, and a percentile line is pinned inside it.
  const pinned = riskModel(tabulatedReply({
    scale: "log10", tables: [{ fitted: straightTable(3, b), edited: null }], moments: [{ mean: 1571, spread: 1 }],
  }), { mode: "percentile", value: 1 - 1e-8, style: "percent" });
  assert.equal(pinned.line.p, 1 - TABLE_PROBABILITY_MIN);
  assert.match(String(pinned.line.hint), /from the 0\.0001[a-z]+ to the 99\.9999th/);
  assert.equal(tableCells(pinned).A[pinned.table.columns[5].label], NUMBER.format(1000 * Math.sqrt(1 / TABLE_PROBABILITY_MIN - 1)));
  // The line the tab opens with is near the 95th percentile, read from the table.
  const opened = tabulatedReply({ scale: "log10", tables: [{ fitted: straightTable(3, b), edited: null }], moments: [{ mean: 1571, spread: 1 }] });
  assert.equal(defaultRiskLine(opened).value, Number((1000 * Math.sqrt(19)).toPrecision(1)));
});

test("the CV column reads the server's moments", () => {
  // A log-normal at sigma 0.6: the CV is sqrt(exp(0.36) - 1), not sigma.
  const floored = /** @type {const} */ ({ kind: "floored_log", floor: 0.01 });
  const lognormal = described({
    ...reply({ fitted: [7, Math.log(0.59)] }),
    family: "lognormal_mean",
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      { name: "scale", label: "CV", role: "spread", link: floored, value_label: "σ" }
    ],
  }, (e) => [Math.exp(e[0]), 0.01 + Math.exp(e[1])], LOGNORMAL_MOMENTS);
  const cells = tableCells(riskModel(lognormal, LINE)).A;
  assert.equal(cells.CV, "0.658");
  // A gamma's CV is whatever the server says it is, as is its mean.
  const told = reply();
  told.risks[0].moments = { fitted: { mean: 12345, spread: 0.25 }, edited: { mean: 12345, spread: 0.25 } };
  assert.deepEqual([tableCells(riskModel(told, LINE)).A.Mean, tableCells(riskModel(told, LINE)).A.CV], ["12,300", "0.250"]);
});

test("a real-line risk heads its spread SD", () => {
  // A logistic with location -20 and scale 50.
  const model = riskModel(tabulatedReply({
    scale: "linear", tables: [{ fitted: straightTable(-20, 50), edited: null }], moments: [{ mean: -20, spread: 90.7 }],
  }), { mode: "amount", value: -20, style: "percent" });
  const sd = model.table.columns[model.table.columns.length - 1];
  assert.deepEqual([sd.label, sd.title], ["SD", "The standard deviation."]);
  assert.ok(!model.table.columns.some((column) => column.label === "Exactly 0"));
  const cells = tableCells(model).A;
  assert.deepEqual([cells.Mean, cells.Median, cells.SD, cells["Above −20"]], ["−20", "−20", "90.7", "50.0%"]);
  assert.equal(cells["90th"], NUMBER.format(-20 + 50 * Math.log(9)));
  // The plots span the 1 in 10,000 amount either way, on round steps of the linear axis.
  const axis = /** @type {NonNullable<typeof model.axis>} */ (model.axis);
  const tail = 50 * Math.log(9999);
  assert.equal(axis.scale, "linear");
  assert.ok(axis.min <= -20 - tail && axis.max >= -20 + tail && axis.max - axis.min < 2.5 * tail);
  assert.ok(model.line.t === -20);
  const sampled = sampleLaw(model.curves[0].law, axis, 2000);
  const step = sampled.t[1] - sampled.t[0];
  assert.ok(Math.abs(sampled.density.reduce((sum, d) => sum + d * step, 0) - 1) < 1e-3);
  const ticks = amountTicks(axis, 600, null);
  assert.ok(ticks.some((tick) => tick.label.startsWith("−")) && ticks.some((tick) => tick.t === 0));
  assert.equal(lineAt(axis, riskLayout(600), { mode: "amount", value: 0, style: "percent" }, riskScales(axis, riskLayout(600), 1).x(-123.4), 40)?.value, -123);
});

test("infinite moments print as infinity, and unknown ones as a dash", () => {
  const b = 1 / (2 * Math.LN10);
  const model = riskModel(tabulatedReply({
    scale: "log10",
    tables: [{ fitted: straightTable(3, b), edited: null }, { fitted: straightTable(3.2, b), edited: null }],
    moments: [{ mean: "infinite", spread: "infinite" }, { mean: null, spread: null }],
  }), LINE);
  const cells = tableCells(model);
  assert.deepEqual([cells.A.Mean, cells.A.CV, cells.B.Mean, cells.B.CV], ["∞", "∞", "—", "—"]);
  assert.deepEqual([cells["B ÷ A"].Mean, cells["B ÷ A"].CV], ["", ""]);
});

test("an off-path count family draws its tabulated bars", () => {
  // A Poisson with mean 0.5 that the browser has no maths for.
  const pmf = Array.from({ length: 14 }, (_, k) => Math.exp(-0.5) * 0.5 ** k / [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600, 6227020800][k]);
  const sf = pmf.map((_, k) => 1 - pmf.slice(0, k).reduce((sum, p) => sum + p, 0));
  const base = countsReply({ second: [-2, 0] });
  const counts = /** @type {RiskResponse} */ ({
    ...base,
    family: null,
    parameters: [
      { name: "rate", label: "Rate", role: "average", link: LOG },
      { name: "inflation", label: "Excess zeros", role: "spread", link: { kind: "logit" }, description: "The share of extra zeros." }
    ],
    risks: [
      { ...base.risks[0], natural: { fitted: [0.5, 0.1], edited: [0.5, 0.1] },
        moments: { fitted: { mean: 0.5, spread: null }, edited: { mean: 0.5, spread: null } }, law: { fitted: { pmf, sf }, edited: null } },
      // Far from the training data: no parameters, no law.
      { ...base.risks[1], natural: { fitted: null, edited: null },
        moments: { fitted: null, edited: null }, law: { fitted: { pmf: [], sf: [] }, edited: null } },
    ],
  });
  const model = riskModel(counts, { ...LINE, style: "percent" });
  assert.deepEqual(model.table.columns.map((column) => [column.label, column.title]).slice(5), [["Excess zeros", "The share of extra zeros."]]);
  const cells = tableCells(model);
  assert.deepEqual(Object.values(cells.A), ["0.500", `${(100 * pmf[0]).toFixed(1)}%`, `${(100 * sf[1]).toFixed(1)}%`, `${(100 * sf[2]).toFixed(1)}%`, `${(100 * sf[3]).toFixed(1)}%`, "0.100"]);
  assert.deepEqual(Object.values(cells.B), ["—", "—", "—", "—", "—", "—"]);
  assert.equal(model.counts?.[0].inForce?.pmf(2), pmf[2]);
  assert.equal(model.counts?.[1].inForce, null);
  assert.equal(countReach([/** @type {NonNullable<typeof model.counts>} */ (model.counts)[0].inForce].flatMap((law) => (law ? [law] : [])), -4), 5);
  assert.match(String(model.undrawnNote), /^Not drawn: row B\. .* Choose values nearer the training data\.$/);
});

test("counts too high for a bar each are drawn in the server's groups, in the model's unit and no trade's words", (t) => {
  // The groups given here stand for both models' laws; the plot read no further than 3 before.
  const given = countsReply({ edited: [Math.log(180), LN2] });
  const groups = { edges: [0, 100, 200, 300], fitted: [[0.2, 0.7, 0.1]], edited: [[0, 0.6, 0.4]] };
  const dom = installRiskDom();
  t.after(dom.restore);
  const nothing = () => {};
  const handlers = {
    onValue: nothing, onAdd: nothing, onCopy: nothing, onRemove: nothing, onSelect: nothing,
    onReset: nothing, onBookRow: nothing, onStart: nothing, onLine: nothing, onRetry: nothing,
  };
  /** @param {RiskResponse} reply */
  const drawn = (reply) => {
    const root = /** @type {any} */ (dom.document.createElement("div"));
    riskPanel.renderRiskPanel(root, {
      reply, loading: false, message: null, retry: false,
      profiles: { risks: [{ id: "a", values: reply.risks[0].values }], selected: "a", start: "first" }, line: { ...LINE, style: "percent" }, width: 700, height: 420,
    }, handlers);
    const svg = root.querySelector(".risk-plots");
    return { svg, texts: svg.querySelectorAll("text").map((/** @type {any} */ node) => node.textContent), hovers: svg.querySelectorAll(".risk-count-bar title").map((/** @type {any} */ node) => node.textContent) };
  };
  const { svg, texts, hovers } = drawn({ ...given, amount_unit: "rides", count_groups: groups });
  assert.deepEqual(hovers, ["Row A: 60.0% chance of 100 to 199 rides", "Row A: 40.0% chance of 200 to 299 rides"]);
  // The original's chance of each group is marked, the first too, where the edit leaves no bar.
  const marks = svg.querySelectorAll(".risk-line-original").map((/** @type {any} */ node) => Number(node.getAttribute("y1")));
  const at = (/** @type {number} */ p) => 30 + (Math.log10(p) / -4) * (420 - 44 - 30);
  assert.deepEqual(marks.map(Math.round), [0.2, 0.7, 0.1].map((p) => Math.round(at(p))));
  assert.equal(svg.querySelector(".risk-line-original title").textContent, "Row A, original: 20.0% chance of 0 to 99 rides");
  assert.equal(svg.getAttribute("aria-label"), "How likely each range of counts is for Row A, from 0 to 299: the table beside it holds the means");

  // An edit that leaves the risk no law still shows where the original's chances were.
  const lost = { ...countsReply(), count_groups: { ...groups, edited: [[0, 0, 0]] } };
  Object.assign(lost.risks[0], { eta: { fitted: [-3, LN2], edited: [1000, LN2] }, natural: { ...lost.risks[0].natural, edited: null } });
  assert.equal(drawn(lost).svg.querySelectorAll(".risk-line-original").length, 3);

  // Twenty groups are too narrow for a chance over each: every second bar carries one.
  const twenty = Array.from({ length: 20 }, () => 0.05);
  const narrow = drawn({ ...countsReply(), count_groups: { edges: Array.from({ length: 21 }, (_, i) => 20 * i), fitted: [twenty], edited: null } });
  assert.deepEqual([narrow.hovers.length, narrow.texts.filter((/** @type {string} */ text) => text === "5.0%").length], [20, 10]);
  for (const text of ["0", "100", "200", "300", "rides", "How likely each range of counts is"]) assert.ok(texts.includes(text), text);

  // A small average keeps a bar per count, named under it.
  const few = drawn({ ...countsReply(), count_groups: null });
  assert.equal(few.hovers[2], `Row A: ${formatChance(nbPmf(2, Math.exp(-3), 2), "percent")} chance of 2`);
  for (const text of ["0", "1", "2", "3", "count", "How likely each count is"]) assert.ok(few.texts.includes(text), text);
  const titles = [countsReply(), tweedieReply()].flatMap((reply) => riskModel(reply, LINE).table.columns.flatMap(({ label, title }) => [label, title]));
  assert.deepEqual(neutralCopy([...texts, ...hovers, ...few.texts, ...few.hovers, ...titles].join(" ")), []);
});

test("a negative binomial risk whose parameters cannot be formed is left out, and the others are drawn", (t) => {
  // Risk B's mean is exp(1000), past float64: the server sends null for its values and its moments.
  const none = { natural: { fitted: null, edited: null }, moments: { fitted: null, edited: null } };
  const given = countsReply({ second: [1000, LN2] });
  const near = { ...given.risks[0], id: /** @type {const} */ ("a") };
  const far = { ...given.risks[1], ...none, id: /** @type {const} */ ("b") };
  const alone = tableCells(riskModel({ ...given, risks: [near] }, LINE)).A;
  const dom = installRiskDom();
  t.after(dom.restore);
  const nothing = () => {};
  const handlers = {
    onValue: nothing, onAdd: nothing, onCopy: nothing, onRemove: nothing, onSelect: nothing,
    onReset: nothing, onBookRow: nothing, onStart: nothing, onLine: nothing, onRetry: nothing,
  };
  for (const risks of [[near, far], [far, near]]) {
    for (const selected of /** @type {const} */ (["a", "b"])) {
      const root = /** @type {any} */ (dom.document.createElement("div"));
      riskPanel.renderRiskPanel(root, {
        reply: { ...given, risks }, loading: false, message: null, retry: false,
        profiles: { risks: risks.map(({ id, values }) => ({ id, values })), selected, start: "first" }, line: LINE, width: 700, height: 420,
      }, handlers);
      assert.equal(root.querySelector(".risk-main").hidden, false);
      const bars = root.querySelectorAll(".risk-count-bar");
      assert.deepEqual([...new Set(bars.map((/** @type {any} */ bar) => bar.dataset.risk))], ["a"]);
      const rows = root.querySelectorAll(".risk-table tr").map((/** @type {any} */ row) => row.children.map((/** @type {any} */ cell) => cell.textContent));
      const row = (/** @type {string} */ label) => rows.find((/** @type {string[]} */ cells) => cells[0] === label).slice(1);
      assert.deepEqual(row("A"), Object.values(alone));
      assert.deepEqual(row("B"), Object.values(alone).map(() => "—"));
      const hint = root.querySelector(".risk-linebar").nextSibling;
      assert.match(hint.textContent, /^Not drawn: row B\. .* Choose values nearer the training data\.$/);
      // Its step of the walk, a multiplier of exp(1003), has no figure either.
      assert.ok(!shownWords(root).includes("×"), selected);
    }
  }

  // An edit that loses a risk is read beside the original; one that regains it has none to read.
  const lost = countsReply({ edited: [1000, LN2] });
  Object.assign(lost.risks[0], { natural: { ...lost.risks[0].natural, edited: null } });
  const model = riskModel(lost, LINE);
  assert.deepEqual(Object.values(tableCells(model)["A, original"]), Object.values(alone));
  assert.match(String(model.undrawnNote), /Undo the last edit or make it smaller\.$/);
  Object.assign(lost.risks[0], { natural: { fitted: null, edited: [Math.exp(-3), 2] }, eta: { fitted: [1000, LN2], edited: [-3, LN2] } });
  const regained = riskModel(lost, LINE);
  assert.deepEqual([regained.counts?.[0].original, regained.undrawnNote], [null, null]);
  assert.deepEqual(tableCells(regained).A, alone);
});

test("a theta the walk names as itself heads its column as itself", () => {
  // On a floored link the figure is theta, 2, and not the overdispersion 1/theta, 0.5.
  const base = countsReply();
  const [mean, theta] = base.parameters;
  const floored = /** @type {RiskResponse} */ ({
    ...base,
    parameters: [mean, { ...theta, link: { kind: "floored_log", floor: 0.5 }, value_label: "theta", display: { kind: "relativity", link: "floored_log" } }],
  });
  const at = (/** @type {RiskResponse} */ given) => {
    const model = riskModel(given, LINE);
    const { label, title } = model.table.columns[5];
    return [label, title, tableCells(model).A[label]];
  };
  assert.deepEqual(at(floored), ["theta", `The fitted theta. ${OVERDISPERSION}`, "2.00"]);
  assert.deepEqual(at(base), ["Overdispersion", OVERDISPERSION, "0.500"]);
});

const EMPTY_TABLE = { zero: 0, mean: null, u: [], t: [], slope: [], error: 0, unchecked: 0 };

test("a risk with no distribution leaves a dash in each cell and one note, and the others are drawn", (t) => {
  const b = 1 / (2 * Math.LN10);
  const table = straightTable(3, b);
  const known = { mean: 1571, spread: 1 };
  const given = tabulatedReply({
    scale: "log10",
    tables: [{ fitted: table, edited: null }, { fitted: EMPTY_TABLE, edited: null }],
    moments: [known, { mean: null, spread: null }],
  });
  const [first, second] = given.risks;
  Object.assign(first, { id: "a" });
  // The same predictors, so the walk between the two draws no bar.
  Object.assign(second, { id: "b", eta: first.eta, walks: { reference: first.walks.reference, first: first.walks.reference } });
  const alone = riskModel({ ...given, risks: [given.risks[0]] }, LINE);
  const model = riskModel(given, LINE, "b");
  assert.deepEqual(model.curves.map((curve) => curve.id), ["a"]);
  assert.deepEqual(model.axis, alone.axis);
  const cells = tableCells(model);
  assert.deepEqual(cells.A, tableCells(alone).A);
  assert.ok(Object.values(cells.B).every((cell) => cell === "—"), JSON.stringify(cells.B));
  assert.ok(Object.values(cells["B ÷ A"]).every((cell) => cell === ""));
  const why = "A distribution is left out where its amounts are too large or too small to compute, or a parameter is outside the values it can take.";
  assert.equal(model.undrawnNote, `Not drawn: row B. ${why} Choose values nearer the training data.`);
  // A missing table, as for parameters that cannot be formed, is the same.
  const missing = { ...given, risks: [given.risks[0], { ...given.risks[1], law: { fitted: null, edited: null } }] };
  assert.deepEqual(tableCells(riskModel(missing, LINE)), cells);
  // The line the tab opens with is read from the first risk there is one for.
  assert.equal(defaultRiskLine({ ...given, risks: [given.risks[1], given.risks[0]] }).value, defaultRiskLine(given).value);

  // An edit that loses the risk is what to undo, and the original model is still read beside it.
  const edited = { ...given.risks[0], id: /** @type {const} */ ("b"), eta: { fitted: [7, -0.5], edited: [7, 3] }, law: { fitted: table, edited: EMPTY_TABLE } };
  const lost = riskModel(/** @type {RiskResponse} */ ({ ...given, risks: [given.risks[0], edited] }), LINE);
  assert.match(String(lost.undrawnNote), /^Not drawn: row B\. .* Undo the last edit or make it smaller\.$/);
  assert.deepEqual(guardedRiskModel(/** @type {RiskResponse} */ ({ ...given, risks: [edited] }), LINE), { ok: false, message: riskPanel.RISK_UNDRAWABLE });

  // Drawn with the lost risk selected: risk A's curve stands, and nothing is marked as selected.
  const dom = installRiskDom();
  t.after(dom.restore);
  const nothing = () => {};
  const handlers = {
    onValue: nothing, onAdd: nothing, onCopy: nothing, onRemove: nothing, onSelect: nothing,
    onReset: nothing, onBookRow: nothing, onStart: nothing, onLine: nothing, onRetry: nothing,
  };
  const root = /** @type {any} */ (dom.root);
  const note = "Some readouts may be off by up to 0.03% here.";
  riskPanel.renderRiskPanel(root, {
    reply: { ...given, accuracy_note: note }, loading: false, message: null, retry: false,
    profiles: { risks: [{ id: "a", values: {} }, { id: "b", values: {} }], selected: "b", start: "first" },
    line: LINE, width: 700, height: 420,
  }, handlers);
  assert.equal(root.querySelectorAll(".risk-plots .risk-line").length, 2);
  assert.equal(root.querySelectorAll(".risk-plots .risk-fill").length, 0);
  // The line under the controls carries the tables' accuracy and the risk left out.
  const hint = root.querySelector(".risk-linebar").nextSibling;
  assert.equal(hint.hidden, false);
  assert.equal(hint.textContent, `${note} ${model.undrawnNote}`);
});

test("a line on a narrow linear axis is dragged and read to the axis's resolution", () => {
  // A logistic at 10,000 with scale 0.5: three significant figures of every amount is 10,000.
  const given = tabulatedReply({
    scale: "linear", tables: [{ fitted: straightTable(10000, 0.5), edited: null }], moments: [{ mean: 10000, spread: 0.907 }],
  });
  given.amount_axis = { scale: "linear", min: 9996, max: 10004, clipped_below: false };
  const start = defaultRiskLine(given);
  assert.equal(start.value, 10001);
  const model = riskModel(given, start);
  const axis = /** @type {NonNullable<typeof model.axis>} */ (model.axis);
  const layout = riskLayout(600);
  const { x } = riskScales(axis, layout, 1);
  const dragged = [9998.4, 9999.7, 10000, 10002.6].map((amount) => lineAt(axis, layout, start, x(amount), 40)?.value);
  assert.deepEqual(dragged, [9998.4, 9999.7, 10000, 10002.6]);
  const cells = tableCells(model).A;
  assert.deepEqual([cells.Mean, cells.Median, cells["90th"]], ["10,000", "10,000", "10,001.1"]);
  assert.equal(cells["Above 10,001"], formatChance(1 / (1 + Math.exp(2)), "percent"));
});

test("the plots' linear axis follows its span without a jump at a power of ten", () => {
  const widths = [];
  for (let scale = 5; scale < 500; scale *= 1.01) {
    const given = tabulatedReply({ scale: "linear", tables: [{ fitted: straightTable(0, scale), edited: null }], moments: [{ mean: 0, spread: 1 }] });
    const axis = /** @type {NonNullable<ReturnType<typeof riskModel>["axis"]>} */ (riskModel(given, LINE).axis);
    const span = 2 * scale * Math.log(9999);
    widths.push((axis.max - axis.min) / span);
  }
  assert.ok(Math.min(...widths) >= 1 && Math.max(...widths) < 1.32, `${Math.min(...widths)}..${Math.max(...widths)}`);
});

// ---------------------------------------------------------------------------------------------
// The walk from the starting risk

const BASE = [7, -0.5];
const LN = Math.log;

/**
 * A gamma reply whose reference risk (age 40, region R0) has the predictors `BASE`. A risk's
 * predictors are the reference's plus each feature's own move, plus `joint` where the features
 * add more together than apart.
 * @param {Array<{values: {age: number, region: string}, fitted: number[][], edited?: number[][], joint?: number[]}>} risks
 * @returns {any}
 */
function walked(risks) {
  /** @param {number[][]} moves @param {number[]} joint */
  const sum = (moves, joint) => BASE.map((v, p) => v + moves[0][p] + moves[1][p] + joint[p]);
  return described({
    ...reply(),
    reference: { fitted: BASE, edited: BASE },
    risks: risks.map(({ values, fitted, edited = fitted, joint = [0, 0] }) => ({
      values,
      ...(joint[0] ? { joint } : {}),
      eta: { fitted: sum(fitted, joint), edited: sum(edited, joint) },
      effects: { fitted, edited }
    }))
  }, ...GAMMA);
}

test("the first risk is walked from the reference risk, a feature at a time", () => {
  const model = driversModel(walked([
    { values: { age: 22, region: "R0" }, fitted: [[LN(0.8), LN(1.25)], [0, 0]] }
  ]));

  assert.equal(model.title, "Reference → A");
  assert.equal(model.id, "a");
  assert.deepEqual(model.columns, ["Mean", "CV"]);
  assert.deepEqual(model.start, {
    label: "Reference", swatch: null,
    values: [{ text: "€1,100", was: null }, { text: "0.607", was: null }]
  });
  // region keeps the reference's value, so it moves nothing and has no row.
  assert.deepEqual(model.rows, [{
    label: "age", pair: false, ends: ["40", "22"], held: "", detail: "40 → 22",
    steps: [{ move: LN(0.8), settled: true, text: "×0.800", was: null }, { move: LN(1.25), settled: true, text: "×1.25", was: null }]
  }]);
  assert.deepEqual(model.end, {
    label: "A", swatch: "a",
    values: [{ text: "€877", was: null }, { text: "0.758", was: null }]
  });
});

test("a walk where nothing differs from its start is one line, not two identical rows", () => {
  const REFERENCE = { age: 40, region: "R0" };
  const atReference = driversModel(walked([{ values: REFERENCE, fitted: [[0, 0], [0, 0]] }]));
  assert.equal(atReference.title, "Reference → A");
  assert.equal(
    atReference.empty,
    "Row A is the reference row. Change a value or add a row to see what moves the prediction."
  );
  // Two risks that agree have no steps between them either.
  const twins = walked([
    { values: { age: 30, region: "R4" }, fitted: [[LN(1.1), 0], [LN(0.5), 0]] },
    { values: { age: 30, region: "R4" }, fitted: [[LN(1.1), 0], [LN(0.5), 0]] }
  ]);
  twins.risks.forEach((/** @type {any} */ risk, /** @type {number} */ i) => { risk.id = /** @type {const} */ (["a", "b"])[i]; });
  assert.equal(
    driversModel(twins, "b").empty,
    "Row B has the same values as row A. Change a value to see what moves the prediction."
  );
  // A walk with a step, a joint step, or an edit that moved an end keeps its table.
  const moved = driversModel(walked([{ values: { age: 22, region: "R0" }, fitted: [[LN(0.8), 0], [0, 0]] }]));
  assert.equal(moved.empty, null);
  assert.equal(driversModel(walked([{ values: REFERENCE, fitted: [[0, 0], [0, 0]], joint: [LN(1.2), 0] }])).empty, null);
  const edited = walked([{ values: REFERENCE, fitted: [[0, 0], [0, 0]] }]);
  edited.risks[0].walks.reference.edited[1].amounts = [0.9];
  assert.equal(driversModel(edited).empty, null);
});

test("a whole number is shown in full, and two values that differ never read the same", () => {
  assert.deepEqual([10002, -20260003, 0, 3].map((value) => shownValue(value)), ["10002", "-20260003", "0", "3"]);
  assert.deepEqual([0.123456, 12345.6, "R4"].map((value) => shownValue(value)), ["0.1235", "12346", "R4"]);
  const told = (/** @type {number} */ a, /** @type {number} */ b) => [shownValue(a, b), shownValue(b, a)];
  assert.deepEqual(told(0.123456, 0.123457), ["0.123456", "0.123457"]);
  assert.deepEqual(told(0.25, 7.123456), ["0.25", "7.123"]);
  assert.deepEqual(told(10000, 10000.4), ["10000", "10000.4"]);
  assert.deepEqual(told(0.1, 0.1 + 2 ** -56), ["0.1", "0.10000000000000002"]);
  const codes = walked([{ values: { age: 10001, region: "R0" }, fitted: [[LN(0.8), 0], [0, 0]] }]);
  codes.features[0].reference = 10002;
  assert.equal(driversModel(codes).rows[0].detail, "10002 → 10001");
});

test("a numeric value outside the training rows' range is flagged, one inside is not", () => {
  /** @type {import('../../src/superglm/editor/app/api/contracts.js').RiskFeature} */
  const age = { column: "age", kind: "numeric", min: 18, max: 90, reference: 40, levels: null, terms: {} };
  assert.equal(outsideRange(age, 40), null);
  assert.equal(outsideRange(age, 18), null);
  assert.equal(outsideRange(age, 90), null);
  const below = "Outside the training rows (18 to 90): the model extrapolates here";
  assert.equal(outsideRange(age, 5), below);
  assert.equal(outsideRange(age, 91), below);
  assert.equal(outsideRange(age, "120"), below);
  // No range known, a blank box and a column of levels flag nothing.
  assert.equal(outsideRange({ ...age, min: null, max: null }, 5), null);
  assert.equal(outsideRange(age, ""), null);
  assert.equal(outsideRange({ ...age, kind: "levels", min: null, max: null }, "R4"), null);
});

test("a full bar is the largest step drawn, and never less than a quarter", () => {
  const model = driversModel(walked([
    { values: { age: 22, region: "R4" }, fitted: [[LN(1.02), LN(1.01)], [LN(0.5), 0]] }
  ]));
  assert.deepEqual(model.reach, [LN(2), LN(1.25)]);
  // region has no term in the CV, so that cell stays empty.
  assert.deepEqual(model.rows[1].steps.map((step) => step.text), ["×0.500", ""]);
});

test("another risk is walked from risk A by what each feature puts on it over A", () => {
  const reply3 = walked([
    { values: { age: 30, region: "R4" }, fitted: [[LN(1.1), 0], [LN(0.5), 0]] },
    { values: { age: 22, region: "R4" }, fitted: [[LN(0.8), LN(1.25)], [LN(0.5), 0]] },
    { values: { age: 30, region: "R0" }, fitted: [[LN(1.1), 0], [0, 0]] }
  ]);
  reply3.risks.forEach((/** @type {any} */ risk, /** @type {number} */ i) => { risk.id = /** @type {const} */ (["a", "d", "b"])[i]; });
  const model = driversModel(reply3, "d");

  assert.equal(model.title, "A → D");
  assert.equal(model.id, "d");
  assert.deepEqual([model.start.label, model.start.swatch, model.end.label, model.end.swatch], ["A", "a", "D", "d"]);
  // Only age differs between A and D.
  assert.deepEqual(model.rows.map((row) => [row.label, row.detail]), [["age", "30 → 22"]]);
  assert.deepEqual(model.rows[0].steps.map((step) => step.text), [`×${(0.8 / 1.1).toFixed(3)}`, "×1.25"]);
  // The start times every step is the end.
  assert.equal(model.end.values[0].text, `€${Math.round(Math.exp(BASE[0]) * 1.1 * 0.5 * (0.8 / 1.1))}`);

  const third = driversModel(reply3, "b");
  assert.equal(third.title, "A → B");
  assert.deepEqual(third.rows.map((row) => [row.label, row.detail, row.steps[0].text]), [["region", "R4 → R0", "×2.00"]]);
  // Risk A itself, and a risk the reply does not hold, are walked from the reference risk.
  assert.equal(driversModel(reply3, "a").title, "Reference → A");
  assert.equal(driversModel(reply3, "h").title, "Reference → A");
});

test("what a pair adds only together is a row of its own, and the steps still add up", () => {
  const given = walked([
    { values: { age: 22, region: "R4" }, fitted: [[LN(0.8), 0], [LN(0.5), 0]], joint: [LN(1.2), 0] }
  ]);
  const model = driversModel(given);
  assert.deepEqual(model.rows.map(({ label, detail, pair }) => [label, detail, pair]), [
    ["age", "40 → 22", false], ["region", "R0 → R4", false], ["age × region", "extra from both", true],
  ]);
  // The pair acts on the mean alone, so its other cell is empty.
  assert.deepEqual(model.rows[2].steps.map((step) => step.text), ["×1.20", ""]);
  const walkedTo = model.rows.reduce((sum, row) => sum + row.steps[0].move, BASE[0]);
  assert.ok(Math.abs(Math.exp(walkedTo) - Math.exp(BASE[0]) * 0.8 * 0.5 * 1.2) < 1e-9);
  // The rows keep the server's order: a pair straight after the later of its two, wherever they sit.
  const [walk] = [given.risks[0].walks.reference];
  const turned = (/** @type {any[]} */ list) => [list[1], list[0], list[2]];
  walk.steps = turned(walk.steps);
  for (const part of [...walk.fitted, ...walk.edited]) for (const key of ["moves", "effects"]) part[key] = turned(part[key]);
  assert.deepEqual(driversModel(given).rows.map((row) => row.label), ["region", "age", "age × region"]);
});

test("the walk starts where the switch says: at the first risk, or at the reference risk", () => {
  const given = walked([
    { values: { age: 30, region: "R4" }, fitted: [[LN(1.1), 0], [LN(0.5), 0]] },
    { values: { age: 22, region: "R4" }, fitted: [[LN(0.8), 0], [LN(0.5), 0]] },
  ]);
  given.risks.forEach((/** @type {any} */ risk, /** @type {number} */ i) => { risk.id = ["a", "b"][i]; });
  const read = (/** @type {any[]} */ ...at) => {
    const model = driversModel(given, ...at);
    return [model.title, model.start.swatch, ...model.rows.map((row) => row.steps[0].text)];
  };
  assert.deepEqual(read("b"), ["A → B", "a", "×0.727"]);
  assert.deepEqual(read("b", "first"), read("b"));
  assert.deepEqual(read("b", "reference"), ["Reference → B", null, "×0.800", "×0.500"]);
  // The first risk has no other start, whatever the switch says.
  assert.deepEqual(read("a", "first"), read("a", "reference"));

  const profiles = withRiskAdded(createRiskProfiles());
  assert.equal(profiles.start, "first");
  const moved = withRiskStart(profiles, "reference");
  assert.equal(moved.start, "reference");
  assert.equal(withRiskStart(moved, "reference"), moved);
  // Adding, selecting or removing a risk leaves the switch, and the answer already holds both starts.
  assert.equal(withRiskRemoved(withRiskAdded(moved), "b").start, "reference");
  assert.equal(riskRequestKey(1, 1, moved), riskRequestKey(1, 1, profiles));
});

test("a step the training rows do not settle says so, and one the user holds is marked in grey words", (t) => {
  const given = walked([{ values: { age: 22, region: "R4" }, fitted: [[LN(0.8), LN(1.25)], [LN(0.5), 0]] }]);
  const { fitted, edited: [mean, scale] } = given.risks[0].walks.reference;
  mean.settled = fitted[0].settled = [true, false];
  mean.held = ["edited by hand", ""];
  const model = driversModel(given);
  assert.deepEqual(model.rows.map((row) => [row.detail, row.steps[0].text]), [
    ["40 → 22 · held in Mean: edited by hand", "×0.800"], ["R0 → R4", "not settled by the training rows"],
  ]);
  scale.held = ["shape rule", ""];
  assert.equal(driversModel(given).rows[0].detail, "40 → 22 · held in Mean, CV: edited by hand and shape rule");

  const dom = installRiskDom();
  t.after(dom.restore);
  renderDrivers(/** @type {any} */ (dom.root), model);
  const cells = dom.root.querySelectorAll("td.risk-open").map((/** @type {any} */ cell) => cell.textContent);
  assert.deepEqual(cells, ["not settled by the training rows"]);
  assert.equal(dom.root.querySelectorAll(".risk-bar.is-open").length, 1);
});

test("a step the session's edits moved says what it was under the original model", () => {
  const model = driversModel(walked([{
    values: { age: 22, region: "R0" },
    fitted: [[LN(0.8), LN(1.25)], [0, 0]],
    edited: [[LN(0.8), LN(1.5)], [0, 0]]
  }]));

  assert.deepEqual(model.rows[0].steps.map((step) => [step.text, step.was]), [["×0.800", null], ["×1.50", "×1.25"]]);
  assert.deepEqual(model.end.values[1], { text: "0.910", was: "0.758" });
  assert.equal(model.start.values[1].was, null);
});

test("theta is read as the overdispersion 1/theta, and a log-normal's scale as its sigma", () => {
  const counts = described({
    ...walked([{ values: { age: 22, region: "R0" }, fitted: [[0, LN(2)], [0, 0]] }]),
    family: "negative_binomial",
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      { name: "theta", label: "Overdispersion", role: "spread", link: LOG, display: { kind: "inverse_theta", link: "log" } }
    ],
    features: [{ ...reply().features[0], terms: { mean: "mean:age", theta: "theta:age" } }, reply().features[1]]
  }, (e) => e.map(Math.exp), () => ({ mean: null, spread: null }));
  // Doubling theta halves the overdispersion.
  const step = driversModel(counts).rows[0].steps[1];
  assert.deepEqual([step.text, step.move], ["×0.500", -LN(2)]);

  const floored = /** @type {const} */ ({ kind: "floored_log", floor: 0.01 });
  const lognormal = /** @type {RiskResponse} */ ({
    ...walked([{ values: { age: 22, region: "R0" }, fitted: [[0, 0], [0, 0]] }]),
    family: "lognormal_mean",
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      { name: "scale", label: "CV", role: "spread", link: floored, value_label: "σ" }
    ]
  });
  // A log-normal's walk is in sigma, the quantity its steps multiply above the floor, not in the
  // CV the table shows: a x2 step must read as x2 on the column it sits in.
  const moved = driversModel(described({
    ...lognormal,
    features: [{ ...reply().features[0], terms: { mean: "mean:age", scale: "scale:age" } }, reply().features[1]],
    risks: [{ ...lognormal.risks[0], eta: { fitted: [0, LN(2)], edited: [0, LN(2)] },
      effects: { fitted: [[0, LN(2)], [0, 0]], edited: [[0, LN(2)], [0, 0]] } }],
    reference: { fitted: [0, 0], edited: [0, 0] },
  }, (e) => [Math.exp(e[0]), 0.01 + Math.exp(e[1])], LOGNORMAL_MOMENTS));
  assert.deepEqual(moved.columns, ["Mean", "σ"]);
  const [start, end] = [moved.start.values[1].text, moved.end.values[1].text];
  assert.deepEqual([moved.rows[0].steps[1].text, start, end], ["×2.00", "1.01", "2.01"]);
});

test("the walk reads its values from the payload", () => {
  // The predictors say nothing about the values shown: the server's amounts do.
  const shown = walked([{ values: { age: 22, region: "R0" }, fitted: [[LN(2), LN(2)], [0, 0]] }]);
  const walk = shown.risks[0].walks.reference;
  for (const which of ["fitted", "edited"]) {
    walk[which][0].amounts = [10, -3];
    walk[which][1].amounts = [0.25, null];
  }
  const model = driversModel({ ...shown, amount_unit: null });
  assert.deepEqual(model.start.values.map((value) => value.text), ["10", "0.250"]);
  // An amount the model does not give is blank.
  assert.deepEqual(model.end.values, [{ text: "−3", was: null }, { text: "—", was: null }]);
});

test("an additive parameter's step reads as the amount added, its value the server's", () => {
  const base = walked([{ values: { age: 22, region: "R0" }, fitted: [[150, 0.2], [0, 0]] }]);
  const gaussian = described({
    ...base,
    family: null,
    kind: "unavailable",
    reason: "Not drawn yet.",
    amount_axis: null,
    parameters: [
      { name: "location", label: "Location", role: "average", link: { kind: "identity" }, display: { kind: "additive", link: "identity" } },
      { name: "scale", label: "Scale", role: "spread", link: { kind: "other" }, display: { kind: "additive", link: "inverse" } }
    ],
    features: [{ ...reply().features[0], terms: { location: "location:age", scale: "scale:age" } }, reply().features[1]],
    reference: { fitted: [1000, 1], edited: [1000, 1] },
    risks: [{ ...base.risks[0], eta: { fitted: [1150, 1.2], edited: [1150, 1.2] },
      effects: { fitted: [[150, 0.2], [0, 0]], edited: [[150, 0.2], [0, 0]] } }]
  }, (e) => [e[0], 1 / e[1]], () => ({ mean: null, spread: null }));
  const model = driversModel(gaussian);
  assert.deepEqual(model.rows[0].steps.map((step) => [step.text, step.move]), [["+150", 150], ["+0.200", 0.2]]);
  assert.deepEqual(model.end.values.map((value) => value.text), ["€1,150", "0.833"]);
  // A full bar is a quarter of the parameter's own value, or its largest step where that is
  // larger: an amount added has no fixed unit, as a factor of x1.25 is.
  assert.deepEqual(model.reach, [0.25 * 1150, 0.25 * 1.2]);
  // A step of 3e-4 on an inverse link whose value is 1e-3 is most of a full bar, not none of it.
  const tiny = driversModel(described({
    ...gaussian,
    reference: { fitted: [1000, 1e-3], edited: [1000, 1e-3] },
    risks: [{ ...gaussian.risks[0], eta: { fitted: [1150, 1.3e-3], edited: [1150, 1.3e-3] },
      effects: { fitted: [[150, 3e-4], [0, 0]], edited: [[150, 3e-4], [0, 0]] } }]
  }, (e) => [e[0], 1 / e[1]], () => ({ mean: null, spread: null })));
  assert.ok(tiny.rows[0].steps[1].move / tiny.reach[1] > 0.9, String(tiny.reach[1]));
  // An unavailable reply says why the view draws no distribution.
  assert.equal(riskModel(gaussian, { mode: "amount", value: 100, style: "percent" }).empty, "Not drawn yet.");
});

// ---------------------------------------------------------------------------------------------
// A SuperGLM: its mean's waterfall and table

/**
 * A SuperGLM's reply for these means: each risk's walk from the reference risk, 100, is one step of
 * age, and the walk from the first risk is a step of age, one of region and their pair.
 * @param {number[]} means @param {{kind: "relativity" | "additive", link: string}} [display]
 * @returns {any}
 */
function meanReply(means, display = { kind: "relativity", link: "log" }) {
  const adds = display.kind === "additive";
  const link = (/** @type {number} */ mean) => (adds ? mean : LN(mean));
  /** @param {number[]} amounts @param {any[]} steps */
  const walk = (amounts, steps) => {
    const at = amounts.map(link);
    const moves = at.slice(1).map((v, k) => v - at[k]);
    const part = {
      start: at[0], amounts, moves, effects: adds ? moves : moves.map(Math.exp),
      settled: moves.map(() => true), held: moves.map(() => ""),
    };
    const axis = { low: Math.min(...at) - 0.1, high: Math.max(...at) + 0.1, marks: [{ at: link(100), text: "100" }] };
    return { steps, fitted: [part], edited: [part], axis };
  };
  const [age, region] = ["age", "region"].map((column) => ({ label: column, column }));
  const pair = { label: "age × region", column: null };
  return {
    kind: "mean", amount_unit: null, features: reply().features,
    parameters: [{ name: "mean", label: "Mean", role: "average", display, rule: adds ? "each bar adds" : "each bar multiplies" }],
    risks: means.map((mean, i) => ({
      id: ["a", "b", "c"][i],
      values: i ? { age: 22, region: "R4" } : { age: 30, region: "R0" },
      walks: {
        reference: walk([100, mean], [age]),
        first: i ? walk([means[0], means[0] / 2, means[0] / 4, mean], [age, region, pair]) : null,
      },
      range: { fitted: [mean - 5, mean + 5], edited: [mean - 5, mean + 5] },
    })),
  };
}

test("a waterfall's bars run from the start to the end on the link scale, the pair after its two inputs", () => {
  const given = meanReply([80, 120]);
  const model = waterfallModel(given, "b");
  assert.deepEqual([model.title, model.rule], ["A → B", "Mean: each bar multiplies"]);
  assert.deepEqual(model.rows.map(({ label, pair, steps: [step] }) => [label, pair, step.text]), [
    ["age", false, "×0.500"], ["region", false, "×0.500"], ["age × region", true, "×6.00"],
  ]);
  assert.deepEqual(model.at.map((at) => Math.round(Math.exp(at))), [80, 40, 20, 120]);
  assert.deepEqual(model.rises, [false, false, true]);
  assert.deepEqual([model.start.values[0].text, model.end.values[0].text], ["80", "120"]);
  // The switch draws the other walk of the same answer.
  const other = waterfallModel(given, "b", "reference");
  assert.deepEqual([other.title, other.rows.length, other.start.values[0].text], ["Reference → B", 1, "100"]);
  // A risk at the reference risk has a start and an end, and no bar.
  const still = meanReply([100]);
  still.risks[0].walks.reference = { ...still.risks[0].walks.reference, steps: [] };
  for (const which of ["fitted", "edited"]) {
    still.risks[0].walks.reference[which] = [{ start: LN(100), amounts: [100], moves: [], effects: [], settled: [], held: [] }];
  }
  assert.deepEqual([waterfallModel(still, "a").rows, waterfallModel(still, "a").at], [[], [LN(100)]]);
});

test("a SuperGLM's table has each mean and its range, then the ratio, or the difference where the model adds", () => {
  const rows = (/** @type {any} */ given) => meanTable(given).rows.map(({ label, cells }) => [label, ...cells]);
  assert.deepEqual(rows(meanReply([80, 120])), [["A", "80", "75 to 85"], ["B", "120", "115 to 125"], ["B ÷ A", "×1.50", ""]]);
  assert.deepEqual(rows(meanReply([80, 120], { kind: "additive", link: "identity" }))[2], ["B − A", "+40.0", ""]);
  assert.equal(rows(meanReply([80, 120, 90])).length, 3);
  // An edit or refit that moves the range alone is read beside the original too.
  const ranged = meanReply([80]);
  assert.deepEqual(rows(ranged), [["A", "80", "75 to 85"]]);
  ranged.risks[0].range.edited = [70, 90];
  assert.deepEqual(rows(ranged).slice(0, 2), [["A, original", "80", "75 to 85"], ["A", "80", "70 to 90"]]);
  // A range the training rows leave open is a dash, and an edited risk is read beside the original.
  const edited = meanReply([80]);
  const [risk] = edited.risks;
  risk.walks.reference.fitted = [{ ...risk.walks.reference.fitted[0], amounts: [100, 160] }];
  risk.range.edited = null;
  assert.deepEqual(rows(edited), [["A, original", "160", "75 to 85"], ["A", "80", "—"], ["Current ÷ original", "×0.500", ""]]);
});

test("a SuperGLM draws its waterfall and its switch, and no line or table of steps", (t) => {
  const dom = installRiskDom();
  t.after(dom.restore);
  const nothing = () => {};
  /** @type {string[]} */
  const starts = [];
  const handlers = {
    onValue: nothing, onAdd: nothing, onCopy: nothing, onRemove: nothing, onSelect: nothing,
    onReset: nothing, onBookRow: nothing, onStart: (/** @type {string} */ start) => starts.push(start), onLine: nothing, onRetry: nothing,
  };
  const given = meanReply([80, 120]);
  const root = /** @type {any} */ (dom.root);
  /** @param {any} reply @param {"a" | "b"} selected @param {"reference" | "first"} [start] */
  const draw = (reply, selected, start = "first") => riskPanel.renderRiskPanel(root, {
    reply, loading: false, message: null, retry: false,
    profiles: { risks: reply.risks.map((/** @type {any} */ { id, values }) => ({ id, values })), selected, start }, line: LINE, width: 800, height: 420,
  }, handlers);
  draw(given, "b");
  assert.ok(root.querySelector(".risk-main").classList.contains("is-steps"));
  const bars = () => root.querySelectorAll(".risk-step-bar").map((/** @type {any} */ bar) => bar.getAttribute("class").split(" ")[1]);
  assert.deepEqual(bars(), ["is-fall", "is-fall", "is-rise"]);
  assert.equal(root.querySelectorAll(".risk-step-stripes").length, 1);
  assert.equal(root.querySelector(".risk-plots").getAttribute("aria-label"), "A 80; age ×0.500; region ×0.500; age × region ×6.00; B 120");
  const [reference, first] = root.querySelectorAll("button[data-start]");
  const pressed = () => [reference, first].map((button) => button.getAttribute("aria-pressed"));
  assert.deepEqual([first.textContent, first.disabled, pressed()], ["A", false, ["false", "true"]]);
  reference.dispatch("click");
  assert.deepEqual(starts, ["reference"]);
  draw(given, "b", "reference");
  assert.deepEqual([bars().length, pressed()], [1, ["true", "false"]]);
  // The first risk starts from the reference risk alone, and one risk has no choice to make.
  draw(given, "a");
  assert.deepEqual([first.disabled, pressed()], [true, ["true", "false"]]);
  draw(meanReply([80]), "a");
  assert.equal(root.querySelector(".risk-startbar").hidden, true);

  // A step the rows do not settle has an open bar, and its words in place of its figure.
  given.risks[1].walks.first.edited = [{ ...given.risks[1].walks.first.edited[0], settled: [true, true, false] }];
  draw(given, "b");
  assert.deepEqual([bars()[2], root.querySelectorAll(".risk-step-stripes").length], ["is-open", 0]);
  const words = root.querySelectorAll(".risk-plots text").map((/** @type {any} */ node) => node.textContent);
  assert.ok(words.includes("not settled by") && words.includes("the training rows"));
  // One the edit unsettled says what it was, and one the edit settled says it was not.
  const [now, was] = [given.risks[1].walks.first.edited[0], given.risks[1].walks.first.fitted[0]];
  was.settled = [true, false, true];
  now.held = ["edited by hand", "", ""];
  draw(given, "b");
  const lines = root.querySelectorAll(".risk-plots text").map((/** @type {any} */ node) => node.textContent);
  const after = (/** @type {string} */ text, /** @type {number} */ n) => lines.slice(lines.indexOf(text) + 1).slice(0, n);
  assert.deepEqual(after("not settled by", 2), ["the training rows", "was ×6.00"]);
  assert.deepEqual(after("×0.500", 99).filter((/** @type {string} */ text) => /^was|rows$/.test(text)).slice(0, 2),
    ["was not settled by", "the training rows"]);
  assert.ok(root.querySelector(".risk-plots").getAttribute("aria-label").includes("age ×0.500 · held;"));
  assert.deepEqual(neutralCopy(shownWords(root).join(" ")), []);
});

test("a waterfall with nothing to move says so, and a model with no inputs has its two equal ends", (t) => {
  const dom = installRiskDom();
  t.after(dom.restore);
  const root = /** @type {any} */ (dom.root);
  const still = meanReply([100]);
  const [risk] = still.risks;
  const part = { start: LN(100), amounts: [100], moves: [], effects: [], settled: [], held: [] };
  risk.walks.reference = { ...risk.walks.reference, steps: [], fitted: [part], edited: [{ ...part }] };
  const words = (/** @type {any} */ reply) => {
    riskPanel.renderRiskPanel(root, {
      reply, loading: false, message: null, retry: false,
      profiles: { risks: [{ id: "a", values: {} }], selected: "a", start: "first" }, line: LINE, width: 800, height: 420,
    }, /** @type {any} */ ({}));
    return root.querySelectorAll(".risk-plots text").map((/** @type {any} */ node) => node.textContent);
  };
  assert.deepEqual(words(still), [
    "Steps, Reference → A", "Row A is the reference row.", "Change a value or add a row to see what moves the prediction.",
  ]);
  assert.equal(root.querySelectorAll(".risk-point").length, 0);
  // An edit that moved both ends alike has something to show.
  const edited = structuredClone(still);
  edited.risks[0].walks.reference.edited[0].amounts = [110];
  assert.ok(words(edited).includes("was 100"));
  const bare = words({ ...still, features: [] });
  assert.deepEqual(bare.filter((/** @type {string} */ text) => ["Reference", "A"].includes(text)), ["Reference", "A"]);
  assert.equal(bare.filter((/** @type {string} */ text) => text === "100").length, 3); // Both ends and the axis mark.
  assert.deepEqual([root.querySelectorAll(".risk-point").length, root.querySelectorAll(".risk-step-bar").length], [2, 0]);
});

test("a label too long for its room keeps the arrow, both levels told apart, and held", () => {
  /** @param {string[]} parts @param {number} room @param {string} [tail] */
  const cut = (parts, room, tail = "") => shortened(parts, " → ", tail, (text) => text.length <= room);
  assert.equal(cut(["40", "22"], 30, " · held"), "40 → 22 · held");
  assert.equal(cut(["3", "a very long level"], 20, " · held"), "3 → a very l… · held");
  // Levels that start alike are cut before what tells them apart, wherever that is.
  const area = "Municipal division of the greater urban area ";
  for (const [a, b] of [[`${area}1`, `${area}27`], [`${area}100`, `${area}1000`], [`North ${area}`, `South ${area}`], [`${area}x ${area}`, `${area}y ${area}`]]) {
    for (let room = 20; room < 2 * area.length; room += 1) {
      const text = cut([a, b], room, " · held");
      const [from, to] = text.replace(" · held", "").split(" → ");
      assert.ok(text.length <= room && text.endsWith(" · held") && from !== to, text);
    }
  }
  assert.equal(cut([`${area}1`, `${area}27`], 24, " · held"), "…rea 1 → …rea 27 · held");
  assert.equal(shortened(["MEASUREMENTS", "day"], " × ", "", (text) => text.length <= 12), "MEASU… × day");
  // With no room at all the shortest form stands.
  assert.equal(cut(["abcdef", "abcxyz"], 1), "…d… → …x…");
});

test("a row of a family with no distribution does not offer the steps it does not show", (t) => {
  const dom = installRiskDom();
  t.after(dom.restore);
  const given = { ...walked([{ values: { age: 22, region: "R0" }, fitted: [[LN(0.8), 0], [0, 0]] }]), kind: "unavailable", reason: "Not drawn." };
  riskPanel.renderRiskPanel(/** @type {any} */ (dom.root), {
    reply: given, loading: false, message: null, retry: false,
    profiles: { risks: [{ id: "a", values: {} }], selected: "a", start: "first" }, line: LINE, width: 800, height: 420,
  }, /** @type {any} */ ({}));
  assert.equal(/** @type {any} */ (dom.root).querySelector(".risk-pick").title, "Row A: select it; this model's distributions and steps are not drawn");
});

// ---------------------------------------------------------------------------------------------
// A Tweedie: a chance of zero, and a power no feature moves

const WALLS = /** @type {const} */ ({ kind: "bounded_logit", lower: 1.05, upper: 1.95 });

/**
 * A Tweedie reply: risk A at the reference risk, mean 100, dispersion 20 and the power midway
 * between its walls (1.5); risk B where `second` gives its predictors.
 * @param {number[]} [second]
 * @returns {RiskResponse}
 */
function tweedieReply(second) {
  const eta = [LN(100), LN(20), 0];
  const base = reply({ fitted: eta, second });
  return described({
    ...base,
    family: "tweedie",
    atom: true,
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: LOG },
      { name: "dispersion", label: "Dispersion", role: "spread", link: LOG },
      { name: "power", label: "Power", role: "shape", link: WALLS }
    ],
    features: [
      { ...base.features[0], terms: { mean: "mean:age", dispersion: "dispersion:age" } },
      base.features[1]
    ],
    risks: /** @type {any} */ (base).risks.map((/** @type {any} */ risk, /** @type {number} */ i) => ({
      ...risk,
      id: ["a", "b"][i],
      effects: { fitted: risk.effects.fitted.map((/** @type {number[]} */ row) => [...row, 0].slice(0, 3)), edited: risk.effects.edited.map((/** @type {number[]} */ row) => [...row, 0].slice(0, 3)) }
    })),
    amount_axis: { scale: "log10", min: 0, max: 4, clipped_below: false }
  }, (e) => [Math.exp(e[0]), Math.exp(e[1]), 1.05 + 0.9 / (1 + Math.exp(-e[2]))],
  ([mean, dispersion, power]) => ({ mean, spread: Math.sqrt(dispersion * mean ** (power - 2)) }));
}

test("a Tweedie risk reads its chance of zero, and its CV from mean, dispersion and power", () => {
  const model = riskModel(tweedieReply(), LINE);
  const law = lawOf("tweedie", [LN(100), LN(20), 0], [LOG, LOG, WALLS]);
  const cells = tableCells(model).A;

  // Compound Poisson: the chance of zero is exp(-mean^(2-p) / (dispersion (2-p))).
  assert.ok(Math.abs(law.zero - Math.exp(-(100 ** 0.5) / (20 * 0.5))) < 1e-12);
  assert.deepEqual(model.table.columns.map((column) => column.label).slice(0, 3), ["Mean", "Exactly 0", "Median"]);
  assert.equal(cells.Mean, "100");
  assert.equal(cells["Exactly 0"], `${(100 * law.zero).toFixed(1)}%`);
  // Variance = dispersion x mean^power, so CV = sqrt(20 x 100^-0.5).
  assert.equal(cells.CV, Math.sqrt(20 / 10).toFixed(2));
  // The plots start from the amounts above zero, and so does the line the tab opens with.
  assert.ok(model.axis && model.axis.min >= 0);
  const line = defaultRiskLine(tweedieReply());
  assert.equal(line.value, Number(law.quantile(law.zero + 0.95 * (1 - law.zero)).toPrecision(1)));
});

test("a Tweedie's walk has no column for its constant power", () => {
  const model = driversModel(tweedieReply([LN(150), LN(30), 0]), "b");
  assert.deepEqual(model.columns, ["Mean", "Dispersion"]);
  // age acts on both; region has a term in the mean alone, and moves nothing here.
  assert.deepEqual(model.rows.map((row) => [row.label, ...row.steps.map((step) => step.text)]), [
    ["age", "×1.50", "×1.50"],
    ["region", "×1.00", ""]
  ]);
  assert.deepEqual(model.end.values.map((value) => value.text), ["€150", "30.0"]);
});

test("a Tweedie's curve is its density above zero, so its area is one whatever its chance of zero", () => {
  const axis = /** @type {const} */ ({ scale: "log10", min: -3, max: 5, clipped_below: false });
  for (const eta of [[LN(100), LN(20), 0], [LN(400), LN(60), 0]]) {
    const law = lawOf("tweedie", eta, [LOG, LOG, WALLS]);
    const sampled = sampleLaw(law, axis, 4000);
    const step = (axis.max - axis.min) / 4000;
    const area = sampled.density.reduce((sum, d) => sum + d * step, 0);
    assert.ok(law.zero > 0.05 && law.zero < 0.95);
    assert.ok(Math.abs(area - 1) < 2e-3, `area ${area} at chance of zero ${law.zero}`);
    // The chance plot is not conditional: it starts from the chance of any amount above zero.
    assert.ok(Math.abs(10 ** sampled.chance[0] - (1 - law.zero)) < 1e-3);
  }
});

test("the density axis is labelled at round steps below its peak", () => {
  assert.deepEqual(densityTicks(0.87), [0.2, 0.4, 0.6, 0.8]);
  assert.deepEqual(densityTicks(1.3), [0.5, 1]);
  assert.deepEqual(densityTicks(0.031), [0.01, 0.02, 0.03]);
  assert.deepEqual(densityTicks(6.4), [2, 4, 6]);
  assert.deepEqual(densityTicks(0), []);
});

// ---------------------------------------------------------------------------------------------
// A splice

/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SpliceRiskResponse} SpliceRiskResponse */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').SplicePredictors} SplicePredictors */

// The library's own answers for fitted splices' rows (tests/test_editor_distribution_fixtures.py).
const SPLICES = JSON.parse(readFileSync(new URL("./fixtures/splice_laws.json", import.meta.url), "utf8")).splices;

/**
 * A /risk answer of one fixture splice: risk A at its first row's predictors, risk B at its
 * second's where `two`, and `edited` in place of A's in force where given.
 * @param {any} splice @param {{two?: boolean, edited?: SplicePredictors, layer?: SpliceRiskResponse["layer_check"]}} [options]
 * @returns {SpliceRiskResponse}
 */
function spliceReply(splice, { two = false, edited, layer = null } = {}) {
  /** @param {any} row @param {SplicePredictors} [inForce] */
  const risk = (row, inForce) => ({ values: { x: row.x }, pieces: { fitted: row.eta, edited: inForce ?? row.eta } });
  return {
    kind: "splice",
    reason: null,
    features: [{ column: "x", kind: "numeric", min: 0, max: 1, reference: 0.5, levels: null, terms: {} }],
    reference: { fitted: splice.rows[0].eta, edited: splice.rows[0].eta },
    risks: [risk(splice.rows[0], edited), ...(two ? [risk(splice.rows[1])] : [])],
    splice: {
      threshold: splice.threshold,
      method: splice.method,
      body_family: splice.body_family,
      body_links: splice.body_links,
      tail_links: splice.tail_links,
      exceedance_link: splice.exceedance_link,
    },
    amount_axis: { scale: "log10", min: 0, max: 6, clipped_below: false },
    amount_unit: null,
    layer_check: layer,
  };
}

/** @param {any} row @param {number} p */
const quantileOf = (row, p) => row.quantile.find((/** @type {any} */ r) => r.p === p).value;

test("a splice's table reads Mean, Above the threshold, Median, 99th, 99.5th and In the layer as the library does", () => {
  for (const splice of SPLICES) {
    const row = splice.rows[0];
    const layer = row.layer.find((/** @type {any} */ r) => r.a === 1500 && r.b === 6000);
    // A line at the threshold repeats Above the threshold, so it adds no column.
    const model = riskModel(spliceReply(splice), { mode: "amount", value: splice.threshold, style: "percent" }, "a",
      { attachment: layer.a, end: layer.b });
    const name = `${splice.body_family}/${splice.method}`;
    assert.equal(model.empty, null, name);
    assert.deepEqual(model.table.columns.map((column) => column.label),
      ["Mean", "Above the threshold", "Median", "99th", "99.5th", "In the layer"], name);
    const amount = (/** @type {number} */ v) => formatAmount(v, null);
    assert.deepEqual(model.table.rows[0].cells, [
      amount(row.mean.value),
      formatChance(row.above.value, "percent"),
      amount(quantileOf(row, 0.5)),
      amount(quantileOf(row, 0.99)),
      amount(quantileOf(row, 0.995)),
      amount(layer.value),
    ], name);
    // Split and layer differ where the chance above comes from; the library says which.
    assert.ok(Math.abs(model.curves[0].law.mean - row.mean.value) < 1e-9 * row.mean.value, name);
  }
});

test("without a layer a splice's table has no layer column, a line elsewhere adds its own, and two risks their ratio", () => {
  const splice = SPLICES[0];
  const model = riskModel(spliceReply(splice, { two: true }), LINE, "b");
  assert.deepEqual(model.table.columns.map((column) => column.label),
    ["Mean", "Above the threshold", "Median", "99th", "99.5th", `Above ${model.line.text}`]);
  assert.deepEqual(model.table.rows.map((row) => row.label), ["A", "B", "B ÷ A"]);
  assert.equal(model.selected, "b");
  assert.deepEqual(model.splice, {
    threshold: splice.threshold, layer: null, check: null,
    source: "The chance of passing the threshold comes from its own model.",
  });
});

test("a splice risk the session's edits moved is read beside the opened splice's", () => {
  const splice = SPLICES[1];
  const row = splice.rows[0];
  const edited = { ...row.eta, body: [row.eta.body[0] + 0.1, row.eta.body[1]] };
  const model = riskModel(spliceReply(splice, { edited }), LINE);
  assert.deepEqual(model.table.rows.map((r) => r.label), ["A, original", "A", "Current ÷ original"]);
  assert.ok(model.curves[0].original !== null);
  assert.equal(formatAmount(/** @type {any} */ (model.curves[0].original).mean, null), formatAmount(row.mean.value, null));
  assert.ok(model.curves[0].law.mean > row.mean.value);
});

test("the threshold is marked on both plots at its amount, and the layer shaded on both", () => {
  const axis = { scale: /** @type {const} */ ("log10"), min: 1, max: 6, clipped_below: false };
  const layout = riskLayout(640);
  const x = riskScales(axis, layout, 1).x;
  const places = spliceMarkPlaces({ threshold: 10_000, layer: { attachment: 20_000, end: 50_000 }, check: null, source: "" }, axis, layout);
  const threshold = places.filter((place) => place.kind === "threshold");
  assert.deepEqual(threshold.map((place) => place.plot), ["density", "chance"]);
  for (const place of threshold) {
    assert.equal(place.from, x(4));
    assert.equal(place.to, x(4));
  }
  assert.deepEqual(threshold.map((place) => [place.top, place.bottom]),
    [[layout.density.top, layout.density.bottom], [layout.chance.top, layout.chance.bottom]]);
  const layer = places.filter((place) => place.kind === "layer");
  assert.deepEqual(layer.map((place) => [place.plot, place.from, place.to]),
    [["density", x(Math.log10(20_000)), x(Math.log10(50_000))], ["chance", x(Math.log10(20_000)), x(Math.log10(50_000))]]);
  // A layer from 0 starts at the axis; a threshold off the axis is not drawn.
  const fromZero = spliceMarkPlaces({ threshold: 1e7, layer: { attachment: 0, end: 100 }, check: null, source: "" }, axis, layout);
  assert.deepEqual(fromZero.map((place) => [place.kind, place.from, place.to]),
    [["layer", layout.left, x(2)], ["layer", layout.left, x(2)]]);
  assert.deepEqual(spliceMarkPlaces({ threshold: 10_000, layer: null, check: null, source: "" }, axis, layout).map((p) => p.kind),
    ["threshold", "threshold"]);
});

test("the line under the table gives observed against expected in the layer the boxes hold, and nothing for another", () => {
  const check = { split: "validation", label: "Validation", attachment: 20000, end: 50000, observed: 978739.2, expected: 1123009.4, rows_reaching: 84 };
  const layer = { attachment: 20000, end: 50000 };
  assert.equal(layerCheckText(check, layer, null),
    "Validation: observed inside the layer 978,739, expected 1,123,009 (ratio 0.872); 84 rows reach 20,000.");
  assert.equal(layerCheckText({ ...check, rows_reaching: 1 }, layer, "€"),
    "Validation: observed inside the layer €978,739, expected €1,123,009 (ratio 0.872); 1 row reaches €20,000.");
  assert.equal(layerCheckText(check, { attachment: 20000, end: 60000 }, null), null);
  assert.equal(layerCheckText(check, null, null), null);
  assert.equal(layerCheckText(null, layer, null), null);
  const model = riskModel(spliceReply(SPLICES[0], { layer: check }), LINE, "a", layer);
  assert.equal(model.splice?.check, layerCheckText(check, layer, null));
});

test("the layer line names the rows it left out, and a split it cannot read says why in place of its figures", () => {
  const layer = { attachment: 20000, end: 50000 };
  const leftOut = "300 of these rows are left out: the tail had no rows at group body-only when fitted, so the splice cannot read them.";
  const check = { split: "validation", label: "Validation", attachment: 20000, end: 50000, observed: 978739.2, expected: 1123009.4, rows_reaching: 84, reason: null, left_out: leftOut };
  assert.equal(layerCheckText(check, layer, null),
    `Validation: observed inside the layer 978,739, expected 1,123,009 (ratio 0.872); 84 rows reach 20,000. ${leftOut}`);
  const reason = "The Validation split cannot be scored: it has no column 'group', which the body reads. Pass a split that holds it.";
  const unread = { ...check, observed: null, expected: null, rows_reaching: null, reason, left_out: null };
  assert.equal(layerCheckText(unread, layer, null), `Validation: ${reason}`);
  // The risks still draw beside it.
  const model = riskModel(spliceReply(SPLICES[0], { layer: unread }), LINE, "a", layer);
  assert.equal(model.splice?.check, `Validation: ${reason}`);
  assert.ok(model.curves.length > 0);
});

test("the layer boxes read two numbers, a start of 0 or more and an end above it, and say why anything else is not read", () => {
  assert.deepEqual(parseLayer("", " "), { ok: true, layer: null });
  assert.deepEqual(parseLayer("20,000", "50000"), { ok: true, layer: { attachment: 20000, end: 50000 } });
  assert.deepEqual(parseLayer("0", "1e5"), { ok: true, layer: { attachment: 0, end: 100000 } });
  assert.deepEqual(parseLayer("20000", ""), { ok: false, hint: "Enter where the layer ends.", incomplete: true });
  assert.deepEqual(parseLayer("", "5"), { ok: false, hint: "Enter where the layer starts.", incomplete: true });
  assert.deepEqual(parseLayer("20k", "50000"),
    { ok: false, hint: '"20k" is not a number: enter the layer\'s start as a number.', incomplete: false });
  assert.deepEqual(parseLayer("-1", "5"), { ok: false, hint: "A layer starts at 0 or above.", incomplete: false });
  // The second box is where the layer ends, not how wide it is.
  assert.deepEqual(parseLayer("20000", "10000"), { ok: false, hint: "A layer ends above where it starts.", incomplete: false });
  assert.deepEqual(parseLayer("5", "5"), { ok: false, hint: "A layer ends above where it starts.", incomplete: false });
});

test("a layer typed sends one request that names it; the same layer sends none, and clearing it asks again without", async () => {
  /** @type {Array<[unknown, unknown]>} */
  const calls = [];
  const controller = createRiskController({
    client: { risk: async (...args) => { calls.push([args[0], args[1]]); return spliceRisk({ kind: "logit" }); }, riskRow: async () => null },
    draw: () => {},
  });
  const want = { active: true, generation: 1, revision: 1, profiles: createRiskProfiles() };
  controller.sync(want);
  assert.deepEqual(calls, [[[{}], undefined]]);
  const layer = { attachment: 20000, end: 50000 };
  controller.view().onLayer(layer);
  controller.view().onLayer({ ...layer });
  assert.deepEqual(calls.slice(1), [[[{}], layer]]);
  assert.deepEqual(controller.view().layer, layer);
  // A new revision asks again, with the layer still held.
  controller.sync({ ...want, revision: 2 });
  assert.deepEqual(calls.slice(2), [[[{}], layer]]);
  controller.view().onLayer(null);
  assert.deepEqual(calls.slice(3), [[[{}], undefined]]);
  // The layer is part of the request's key; without one the key is a SuperLSS's.
  assert.equal(riskRequestKey(1, 1, want.profiles), riskRequestKey(1, 1, want.profiles, null));
  assert.notEqual(riskRequestKey(1, 1, want.profiles, layer), riskRequestKey(1, 1, want.profiles));
});

test("a splice whose chance above the page cannot form, or that the server does not draw, says why", () => {
  const notDrawn = /** @type {SpliceRiskResponse} */ (spliceRisk(/** @type {any} */ ({ kind: "other" })));
  assert.equal(riskModel(notDrawn, LINE).empty, LINK_NOT_DRAWN);
  const reason = "Explain does not draw a splice with a GeneralizedGammaLSS body yet; the rest of the editor works for it.";
  const unavailable = { ...spliceRisk({ kind: "logit" }), kind: /** @type {const} */ ("unavailable"), reason, amount_axis: null, layer_check: null };
  assert.equal(riskModel(unavailable, LINE).empty, reason);
});

test("the risk reply's chance above may come on any link the browser inverts, a negative binomial's too", () => {
  // tsc checks each descriptor against SpliceExceedanceLink, the links the route sends.
  const cases = [
    { link: { kind: /** @type {const} */ ("negative_binomial"), theta: 2 }, eta: -3 },
    { link: { kind: /** @type {const} */ ("power"), power: 0.5 }, eta: 0.5 },
  ];
  for (const { link, eta } of cases) {
    assert.equal(riskModel(spliceRisk(link, eta), LINE).empty, null, link.kind);
  }
});

test("a splice's line starts near risk A's 95th percentile", () => {
  const splice = SPLICES[0];
  const value = Number(quantileOf(splice.rows[0], 0.95).toPrecision(1));
  assert.deepEqual(defaultRiskLine(spliceReply(splice)), { mode: "amount", value, style: "percent" });
});

test("every word a splice's Explain shows is neutral", () => {
  const layer = { attachment: 20000, end: 50000 };
  const check = { split: "train", label: "Train", ...layer, observed: 10, expected: 12, rows_reaching: 3 };
  const model = riskModel(spliceReply(SPLICES[0], { two: true, layer: check }), LINE, "a", layer);
  const texts = [
    ...model.table.columns.flatMap((column) => [column.label, column.title]),
    ...model.table.rows.map((row) => row.label),
    String(model.splice?.check),
    ...["x", "-1", "20k", ""].flatMap((start) => {
      const parsed = parseLayer(start, "10");
      return parsed.ok ? [] : [parsed.hint];
    }),
  ];
  for (const text of texts) assert.deepEqual(spliceBannedWords(text), [], text);
});

// ---------------------------------------------------------------------------------------------
// A splice's Explain as drawn: the marks, the density's two sides, the layer boxes and the words.

const SPLIT = /** @type {any} */ (SPLICES.find((/** @type {any} */ s) => s.method === "split"));
const LAYER = /** @type {any} */ (SPLICES.find((/** @type {any} */ s) => s.method === "layer"));
const WIDTH = 640;
const HEIGHT = 406;

/**
 * Draws a splice's Explain into a fake DOM, taken off again when the test ends.
 * @param {import('node:test').TestContext} t @param {SpliceRiskResponse} reply
 * @param {{layer?: {attachment: number, end: number} | null}} [options]
 */
function drawSplice(t, reply, { layer = null } = {}) {
  const dom = installRiskDom();
  t.after(dom.restore);
  /** @type {Array<unknown>} */
  const asked = [];
  const nothing = () => {};
  const handlers = {
    onValue: nothing, onAdd: nothing, onCopy: nothing, onRemove: nothing, onSelect: nothing,
    onReset: nothing, onBookRow: nothing, onStart: nothing, onLine: nothing, onRetry: nothing,
  };
  /** @param {{attachment: number, end: number} | null} held */
  const draw = (held) => renderRiskPanel(/** @type {any} */ (dom.root), {
    reply, loading: false, message: null, retry: false,
    profiles: { risks: reply.risks.map((risk, i) => ({ id: risk.id ?? (i ? "b" : "a"), values: {} })), selected: "a", start: "first" },
    line: LINE, width: WIDTH, height: HEIGHT, layer: held, onLayer: (next) => asked.push(next),
  }, handlers);
  draw(layer);
  return { root: /** @type {any} */ (dom.root), asked, draw };
}

test("Explain says where each method's chance above the threshold comes from, in a line and in the column's tooltip", (t) => {
  const expected = {
    split: ["The chance of passing the threshold comes from its own model.",
      "The chance of an amount above the threshold, from its own model."],
    layer: ["The chance of passing the threshold comes from the model for values up to the threshold: its own chance of an amount above it.",
      "The chance of an amount above the threshold, from the model for values up to the threshold."],
  };
  for (const splice of [SPLIT, LAYER]) {
    const { root } = drawSplice(t, spliceReply(splice));
    const [line, tooltip] = expected[/** @type {"split" | "layer"} */ (splice.method)];
    const source = root.querySelector(".risk-splice-source");
    assert.equal(source.hidden, false, splice.method);
    assert.equal(source.textContent, line, splice.method);
    const head = root.querySelectorAll(".risk-table th").find((/** @type {any} */ th) => th.textContent === "Above the threshold");
    assert.equal(head.title, tooltip, splice.method);
  }
});

test("the threshold is drawn on both plots even where every risk's amounts end short of it", (t) => {
  // A layer splice whose body mean is cut to e^-3 of its own: the chance above u is tiny, and the
  // 99.99th percentile, where the plots' own axis ends, falls far below u.
  const row = LAYER.rows[0];
  const low = { ...row.eta, body: [row.eta.body[0] - 3, row.eta.body[1]] };
  const reply = spliceReply({ ...LAYER, rows: [{ ...row, eta: low }] });
  const u = LAYER.threshold;
  const law = /** @type {any} */ (riskModel(reply, LINE).curves[0].law);
  assert.ok(Math.log10(law.quantile(1 - 1e-4)) < Math.log10(u) - 0.25);
  assert.ok(plotAxis([{ ...riskModel(reply, LINE).curves[0] }], { scale: "log10", min: 0, max: 1, clipped_below: false }).max < Math.log10(u));
  const { root } = drawSplice(t, reply);
  const marks = root.querySelectorAll('line[data-mark="threshold"]');
  assert.deepEqual(marks.map((/** @type {any} */ mark) => mark.getAttribute("data-plot")), ["density", "chance"]);
  const layout = riskLayout(WIDTH, HEIGHT);
  for (const mark of marks) {
    const x = Number(mark.getAttribute("x1"));
    assert.ok(x > layout.left && x < layout.right, String(x));
  }
  // The axis holds u at least a quarter decade inside either end, and is left alone where it already does.
  const { withThreshold } = riskPanel;
  assert.deepEqual(withThreshold({ scale: "log10", min: 1, max: 3.75, clipped_below: false }, 1e4),
    { scale: "log10", min: 1, max: 4.25, clipped_below: false });
  assert.deepEqual(withThreshold({ scale: "log10", min: 4.5, max: 7, clipped_below: false }, 1e4),
    { scale: "log10", min: 3.75, max: 7, clipped_below: false });
  assert.deepEqual(withThreshold({ scale: "log10", min: 1, max: 6, clipped_below: false }, 1e4),
    { scale: "log10", min: 1, max: 6, clipped_below: false });
});

test("a splice's density is drawn up to the threshold from each side and never joined across it", (t) => {
  for (const splice of SPLICES) {
    const name = `${splice.body_family}/${splice.method}`;
    const row = splice.rows[0];
    const u = splice.threshold;
    // The library's density of log10 amount, ln 10 y f(y), at u and just above it.
    const at = (/** @type {number} */ y) => y * row.pdf.find((/** @type {any} */ r) => Math.abs(r.y / y - 1) < 1e-12).value;
    const jump = at(u) / at(1.001 * u);
    const { root } = drawSplice(t, spliceReply(splice));
    const [density] = root.querySelectorAll('path.risk-line.is-selected[data-risk="a"]')
      .filter((/** @type {any} */ path) => !path.hasAttribute("clip-path"));
    const pieces = density.getAttribute("d").split("M").filter(Boolean)
      .map((/** @type {string} */ piece) => piece.trim().split(/ L/).map((point) => point.split(",").map(Number)));
    assert.equal(pieces.length, 2, name);
    const [left, right] = [pieces[0][pieces[0].length - 1], pieces[1][0]];
    const mark = Number(root.querySelector('line[data-mark="threshold"][data-plot="density"]').getAttribute("x1"));
    assert.ok(Math.abs(left[0] - mark) <= 0.05 && Math.abs(right[0] - mark) <= 0.05, name);
    const bottom = riskLayout(WIDTH, HEIGHT).density.bottom;
    const [below, above] = [bottom - left[1], bottom - right[1]];
    // Pixels are written to 0.1: the heights' ratio is the library's to that rounding.
    assert.ok(Math.abs(below / above - jump) <= 0.01 * jump + 0.1 / above, `${name}: ${below / above} against ${jump}`);
    // The selected risk's fill is two shapes, one either side of u.
    assert.equal(root.querySelector("path.risk-fill").getAttribute("d").match(/Z/g).length, 2, name);
  }
});

test("a tail that falls away within a sliver of a grid step past u is sampled as it falls: the area right of u is the chance of an amount in (u, the axis end]", () => {
  // A tail scale of 12 at u = 9,500 falls away within 6e-4 of log10 amount, one of 300 within
  // 0.014; the grid's step is 0.025. Joined straight to the next grid point the first drew an
  // area of 1.45 for a chance of 0.073.
  const u = 9500;
  const axis = { scale: /** @type {const} */ ("log10"), min: 2, max: 6, clipped_below: false };
  for (const [shape, scale] of [-2, 0, 2].flatMap((s) => [[s, 12.243], [s, 300]])) {
    const law = splicedLaw({
      u,
      method: "split",
      body: { family: "gamma", eta: [Math.log(2000), Math.log(1.2)], links: [{ kind: "log" }, { kind: "log" }] },
      tail: { eta: [Math.log(scale), shape], links: [{ kind: "log" }, { kind: "bounded_logit", lower: 0, upper: 1 }] },
      q: exceedanceChance(Math.log(0.073 / 0.927), { kind: "logit" }),
    });
    const { t: l, density, cut } = sampleLaw(law, axis, 160, Math.log10(u));
    let area = 0;
    for (let i = /** @type {number} */ (cut) + 1; i < l.length; i++) area += 0.5 * (density[i] + density[i - 1]) * (l[i] - l[i - 1]);
    const chance = law.sf(u) - law.sf(10 ** axis.max);
    // A line through samples of a falling, convex density lies above it: by 2% here, unseen.
    assert.ok(Math.abs(area / chance - 1) <= 0.05, `shape eta ${shape}, scale ${scale}: ${area} against ${chance}`);
  }
});

test("the layer boxes ask for a complete layer once, and for a misgrouped, reversed or half-typed one never, saying why", (t) => {
  const { root, asked, draw } = drawSplice(t, spliceReply(SPLIT));
  const start = root.querySelector('input[data-layer="attachment"]');
  const end = root.querySelector('input[data-layer="end"]');
  const hint = root.querySelector(".risk-layerbar").nextSibling;
  /** @param {string} a @param {string} b @param {any} box */
  const type = (a, b, box = end) => {
    start.value = a;
    end.value = b;
    box.dispatch("change");
  };
  type("2,5", "100");
  assert.deepEqual(asked, []);
  assert.equal(hint.hidden, false);
  assert.equal(hint.textContent,
    '"2,5": a comma or space separates digits in groups of three, as in 25,000. Enter the layer\'s start as a number.');
  assert.equal(start.getAttribute("aria-invalid"), "true");
  type("20,000", "10,000");
  assert.equal(hint.textContent, "A layer ends above where it starts.");
  type("20,000", "", start);
  assert.equal(hint.textContent, "Enter where the layer ends.");
  assert.deepEqual(asked, []);
  type("20,000", "50 000");
  assert.deepEqual(asked, [{ attachment: 20000, end: 50000 }]);
  assert.equal(hint.hidden, true);
  // Drawn with that layer, the same entry asks nothing more.
  draw({ attachment: 20000, end: 50000 });
  type("20000", "50,000");
  assert.equal(asked.length, 1);
});

test("a comma or space in a layer's number groups its digits in threes, or the number is not read", () => {
  assert.deepEqual(parseLayer("25,000", "1,000,000.5"), { ok: true, layer: { attachment: 25000, end: 1000000.5 } });
  assert.deepEqual(parseLayer(" 2 500 ", "1e5"), { ok: true, layer: { attachment: 2500, end: 100000 } });
  for (const [text, which] of [["2,5", "start"], ["25,00", "start"], ["1,000,00", "start"], ["1,000 000", "start"], [",500", "start"]]) {
    const parsed = parseLayer(text, "1e9");
    assert.equal(parsed.ok, false, text);
    assert.match(/** @type {any} */ (parsed).hint, new RegExp(`separates digits in groups of three.*layer's ${which}`), text);
  }
  assert.equal(parseLayer("0", "100,5").ok, false);
});

test("every word a splice's Explain draws is neutral, the layer boxes, the source line and the risks' tooltips included", (t) => {
  for (const splice of [SPLIT, LAYER]) {
    const layer = { attachment: 1500, end: 6000 };
    const check = { split: "validation", label: "Validation", ...layer, observed: 10, expected: 12, rows_reaching: 3 };
    const { root } = drawSplice(t, spliceReply(splice, { two: true, layer: check }), { layer });
    const words = shownWords(root);
    for (const shown of ["Layer from", "to", "Above the threshold", "In the layer", "threshold 3,000"]) {
      assert.ok(words.includes(shown), `${splice.method}: ${shown}`);
    }
    assert.ok(words.some((word) => word.startsWith("Validation: observed inside the layer")), splice.method);
    for (const word of words) assert.deepEqual(spliceBannedWords(word), [], `${splice.method}: ${word}`);
    // A splice has no walk: selecting a risk fills its curve and marks it, and its tooltip says so.
    for (const pick of root.querySelectorAll(".risk-pick")) {
      assert.match(pick.title, /^Row [AB]: select it, to fill its curve and mark its median and mean$/);
    }
    assert.equal(root.querySelector(".risk-drivers").hidden, true);
  }
});

test("an unavailable splice answer may name no body family, as the server sends it, and Explain says why", (t) => {
  const reply = spliceRiskUnavailable();
  assert.equal(reply.splice.body_family, null);
  assert.equal(riskModel(reply, LINE).empty, reply.reason);
  const { root } = drawSplice(t, reply);
  assert.equal(root.querySelector(".risk-note p").textContent, reply.reason);
  // Its risks have no curve to fill, and their buttons promise none.
  assert.equal(root.querySelector('button.risk-pick[data-risk="a"]').getAttribute("title"),
    "Row A: select it; this splice's curves are not drawn");
});

test("a share with one mass has no word for the other, and an axis over its inside", () => {
  const u = Array.from({ length: 105 }, (_, i) => -13 + i / 4);
  const at = u.map((v) => 1 / (1 + Math.exp(-v)));
  const base = reply();
  const moments = { mean: 0.5, spread: 0.4 };
  const line = { mode: /** @type {const} */ ("amount"), value: 0.5, style: /** @type {const} */ ("percent") };
  for (const [zero, one, own, other] of /** @type {Array<[number, number, string, string]>} */ ([
    [0.9998, 0, "Exactly 0", "Exactly 1"], [0, 0.9998, "Exactly 1", "Exactly 0"],
  ])) {
    const table = { zero, one, mean: 0.5, u, t: at, slope: at.map((p) => p * (1 - p)), error: 0, unchecked: 0 };
    const model = riskModel(/** @type {any} */ ({
      ...base, family: null, atom: true, amount_unit: null,
      amount_axis: { scale: "linear", min: 0, max: 1, clipped_below: false },
      risks: [{ ...base.risks[0], id: "a", moments: { fitted: moments, edited: moments }, law: { fitted: table, edited: null } }],
    }), line);
    const cells = tableCells(model).A;
    assert.ok(own in cells && !(other in cells), JSON.stringify(cells));
    assert.deepEqual([model.axis?.min, model.axis?.max], [0, 1]);
  }
});

test("a share is drawn on 0 to 1 with a bar at each end and its chances in the table", (t) => {
  // Mass 0.2 at 0 and 0.3 at 1, with the remaining 0.5 uniform on (0, 1).
  const u = Array.from({ length: 105 }, (_, i) => -13 + i / 4);
  const at = u.map((v) => 1 / (1 + Math.exp(-v)));
  const table = { zero: 0.2, one: 0.3, mean: 0.55, u, t: at, slope: at.map((p) => p * (1 - p)), error: 0, unchecked: 0 };
  const base = reply();
  const moments = { mean: 0.55, spread: 0.4 };
  const given = /** @type {any} */ ({
    ...base, family: null, atom: true, amount_unit: null,
    amount_axis: { scale: "linear", min: 0, max: 1, clipped_below: false },
    risks: [{ ...base.risks[0], id: "a", moments: { fitted: moments, edited: moments }, law: { fitted: table, edited: null } }],
  });
  const line = { mode: /** @type {const} */ ("amount"), value: 0.5, style: /** @type {const} */ ("percent") };
  const cells = tableCells(riskModel(given, line)).A;
  assert.deepEqual([cells["Exactly 0"], cells["Exactly 1"], cells.Median], ["20.0%", "30.0%", "0.6"]);

  const dom = installRiskDom();
  t.after(dom.restore);
  const root = /** @type {any} */ (dom.document.createElement("div"));
  const nothing = () => {};
  riskPanel.renderRiskPanel(root, {
    reply: given, loading: false, message: null, retry: false,
    profiles: { risks: [{ id: "a", values: base.risks[0].values }], selected: "a", start: "first" }, line, width: 700, height: 420,
  }, {
    onValue: nothing, onAdd: nothing, onCopy: nothing, onRemove: nothing, onSelect: nothing,
    onReset: nothing, onBookRow: nothing, onStart: nothing, onLine: nothing, onRetry: nothing,
  });
  const heights = root.querySelectorAll(".risk-mass").map((/** @type {any} */ bar) => Number(bar.getAttribute("height")));
  const words = shownWords(root).join(" ");
  assert.equal(heights.length, 2);
  assert.ok(Math.abs(heights[1] / heights[0] - 1.5) < 1e-9);
  assert.match(words, /20\.0% exactly 0/);
  assert.match(words, /30\.0% exactly 1/);
  assert.ok(!words.includes("claim"));
});
