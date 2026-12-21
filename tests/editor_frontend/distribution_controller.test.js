// @ts-check
import assert from "node:assert/strict";
import test from "node:test";

import {
  DISTRIBUTION_FAILED,
  DISTRIBUTION_LOADING,
  DISTRIBUTION_SUPERSEDED,
  DISTRIBUTION_UNDRAWABLE
} from "../../src/superglm/editor/app/views/distribution_panel.js";
import {
  DISTRIBUTION_PANEL,
  createDistributionController,
  createDistributionState,
  moveDistributionState,
  sameDistributionRequest
} from "../../src/superglm/editor/app/views/distribution_controller.js";

/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').DistributionPanelResponse} DistributionPanelResponse */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_panel.js').EtaSet} EtaSet */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_panel.js').LineState} LineState */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_panel.js').PanelHandlers} PanelHandlers */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_controller.js').Curve} Curve */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_controller.js').DistributionEvent} DistributionEvent */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_controller.js').DistributionRequest} DistributionRequest */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_controller.js').DistributionState} DistributionState */
/** @typedef {import('../../src/superglm/editor/app/views/distribution_controller.js').DistributionStatus} DistributionStatus */

/**
 * Minimal log-normal panel fixture for controller tests.
 * @param {string} [feature]
 * @returns {DistributionPanelResponse}
 */
function panelFixture(feature = "age") {
  const fitted = [[7.0, -0.2], [7.2, 0.0], [7.5, 0.1]];
  const edited = [[7.0, -0.2], [7.2, 0.3], [7.5, 0.1]];
  return {
    feature,
    family: "lognormal_mean",
    kind: "numeric",
    empty_reason: null,
    rows: [
      { label: "18", x: 18, level: null },
      { label: "40", x: 40, level: null },
      { label: "60", x: 60, level: null }
    ],
    columns: [{ x: 18, level: null }, { x: 40, level: null }, { x: 60, level: null }],
    parameters: [
      { name: "mean", label: "Mean", role: "average", link: { kind: "log" } },
      { name: "scale", label: "CV", role: "spread", link: { kind: "floored_log", floor: 0.05 } }
    ],
    term_keys: { mean: `mean:${feature}`, scale: `scale:${feature}` },
    eta: { fitted: { rows: fitted, columns: fitted }, edited: { rows: edited, columns: edited } },
    amount_axis: { scale: "log10", min: 1, max: 6, clipped_below: false },
    laws: null,
    accuracy_note: null,
    amount_unit: "€",
    reference: [],
    cap_note: null
  };
}

/** @param {Partial<DistributionRequest>} [overrides] @returns {DistributionRequest} */
function req(overrides = {}) {
  return { lss: true, term: "scale:age", generation: 1, revision: 0, ...overrides };
}

/** @param {number[]} y @returns {Curve} */
function curve(y) {
  return { x: [18, 40, 60], y, levels: null, display: { kind: "relativity" } };
}

const PREVIEW = {
  rows: [[7.0, -0.1], [7.2, 0.4], [7.5, 0.2]],
  columns: [[7.0, -0.1], [7.2, 0.4], [7.5, 0.2]]
};

/** @type {Record<DistributionStatus, DistributionState>} */
const STATES = {
  idle: createDistributionState(),
  deferred: {
    status: "deferred",
    sequence: 2,
    payload: panelFixture("age"),
    payloadRequest: req(),
    preview: null,
    message: null,
    retry: false
  },
  loading: {
    status: "loading",
    sequence: 3,
    payload: panelFixture("age"),
    payloadRequest: req(),
    preview: PREVIEW,
    message: null,
    retry: false
  },
  ready: {
    status: "ready",
    sequence: 4,
    payload: panelFixture("age"),
    payloadRequest: req(),
    preview: PREVIEW,
    message: null,
    retry: false
  },
  failed: {
    status: "failed",
    sequence: 5,
    payload: null,
    payloadRequest: null,
    preview: null,
    message: DISTRIBUTION_FAILED,
    retry: true
  }
};

/** @param {DistributionStatus} status @returns {Record<DistributionEvent['type'], DistributionEvent>} */
function eventsFor(status) {
  const sequence = STATES[status].sequence;
  return {
    hide: { type: "hide" },
    defer: { type: "defer" },
    load: { type: "load" },
    cache: { type: "cache", payload: panelFixture("region"), request: req({ term: "scale:region" }) },
    answer: { type: "answer", sequence, payload: panelFixture("region"), request: req({ term: "scale:region" }) },
    fail: { type: "fail", sequence, message: DISTRIBUTION_FAILED, retry: true },
    preview: { type: "preview", preview: PREVIEW },
    endPreview: { type: "endPreview" }
  };
}

// ---------------------------------------------------------------------------------------------
// Lifecycle table walk

test("the lifecycle table names every state and event of the distribution panel", () => {
  assert.deepEqual([...DISTRIBUTION_PANEL.states].sort(), Object.keys(STATES).sort());
  assert.deepEqual([...DISTRIBUTION_PANEL.events].sort(), Object.keys(eventsFor("idle")).sort());
  assert.equal(DISTRIBUTION_PANEL.initial, "idle");
});

test("every move lands where the table says, preserves field invariants, and unlisted moves change nothing", () => {
  for (const status of DISTRIBUTION_PANEL.states) {
    const events = eventsFor(status);
    for (const type of DISTRIBUTION_PANEL.events) {
      const before = STATES[status];
      const after = moveDistributionState(before, events[type]);
      const target = DISTRIBUTION_PANEL.next(status, type);
      if (target === null) {
        assert.strictEqual(after, before, `${status} takes no ${type}`);
        continue;
      }
      assert.equal(after.status, target, `${status} --${type}--> ${target}`);
      if (type === "hide") {
        assert.equal(after.preview, null);
        assert.equal(after.message, null);
        assert.equal(after.retry, false);
        assert.equal(after.sequence, before.sequence + 1);
      } else if (type === "cache" || type === "answer") {
        assert.notEqual(after.payload, null);
        assert.equal(after.preview, null);
        assert.equal(after.message, null);
        assert.equal(after.retry, false);
      } else if (type === "fail") {
        assert.equal(after.payload, null);
        assert.equal(after.payloadRequest, null);
        assert.equal(after.preview, null);
        assert.equal(after.message, DISTRIBUTION_FAILED);
        assert.equal(after.retry, true);
      } else if (type === "endPreview") {
        assert.equal(after.preview, null);
      }
    }
  }
});

test("answer and fail ignore stale sequences and endPreview ignores absent previews", () => {
  const loading = STATES.loading;
  assert.strictEqual(
    moveDistributionState(loading, { type: "answer", sequence: loading.sequence - 1, payload: panelFixture(), request: req() }),
    loading
  );
  assert.strictEqual(
    moveDistributionState(loading, { type: "fail", sequence: loading.sequence - 1, message: "late", retry: true }),
    loading
  );
  const readyClean = { ...STATES.ready, preview: null };
  assert.strictEqual(moveDistributionState(readyClean, { type: "endPreview" }), readyClean);
});

test("sameDistributionRequest compares lss, term, generation and revision", () => {
  const base = req();
  assert.equal(sameDistributionRequest(base, { ...base }), true);
  assert.equal(sameDistributionRequest(base, req({ term: "scale:region" })), false);
  assert.equal(sameDistributionRequest(base, req({ generation: 2 })), false);
  assert.equal(sameDistributionRequest(base, req({ revision: 1 })), false);
  assert.equal(sameDistributionRequest(base, req({ lss: false })), false);
  assert.equal(sameDistributionRequest(base, null), false);
  assert.equal(sameDistributionRequest(null, null), true);
});

// ---------------------------------------------------------------------------------------------
// Controller harness

/**
 * @param {(feature: string) => Promise<unknown>} distribution
 * @param {{renderPanelThrows?: boolean, initialTheme?: string | null}} [options]
 */
function makeHarness(distribution, { renderPanelThrows = false, initialTheme = "light" } = {}) {
  /** @type {Array<{panel: unknown, line: LineState, handlers: PanelHandlers, etaSet: EtaSet, width: number}>} */
  const draws = [];
  /** @type {Array<{message: string, onRetry: (() => void) | null}>} */
  const messages = [];
  /** @type {boolean[]} */
  const visibilities = [];
  /** @type {Array<() => void>} */
  const frames = [];
  /** @type {LineState[]} */
  const lineChanges = [];
  /** @type {unknown[]} */
  const renderErrors = [];
  let theme = initialTheme;
  let shouldThrow = renderPanelThrows;

  const controller = createDistributionController({
    client: { distribution },
    setVisible: (shown) => visibilities.push(shown),
    renderPanel(panel, line, handlers, etaSet, width) {
      if (shouldThrow) throw new Error("range overflow");
      draws.push({ panel, line, handlers, etaSet, width });
    },
    renderMessage(message, onRetry) {
      messages.push({ message, onRetry });
    },
    getTheme: () => theme,
    scheduleFrame: (callback) => { frames.push(callback); },
    onLineChange: (next) => lineChanges.push(next),
    onRenderError: (error) => renderErrors.push(error)
  });

  function flushFrames() {
    while (frames.length) {
      const next = frames.shift();
      next?.();
    }
  }

  return {
    controller,
    draws,
    messages,
    visibilities,
    frames,
    lineChanges,
    renderErrors,
    flushFrames,
    /** @param {string | null} next */
    setTheme(next) { theme = next; },
    /** @param {boolean} next */
    setShouldThrow(next) { shouldThrow = next; }
  };
}

test("initial load draws immediately even below the fold, then caches by generation and revision", async () => {
  /** @type {string[]} */
  const asked = [];
  const age = panelFixture("age");
  const region = panelFixture("region");
  const h = makeHarness(async (feature) => {
    asked.push(feature);
    return feature.endsWith("age") ? age : region;
  });

  await h.controller.sync(req({ term: "scale:age" }));
  assert.deepEqual(asked, ["scale:age"]);
  assert.equal(h.messages[0]?.message, DISTRIBUTION_LOADING);
  assert.equal(h.draws.length, 1);
  assert.strictEqual(h.draws[0].panel, age);
  assert.equal(h.controller.state().status, "ready");
  assert.equal(h.controller.surface(), "panel");

  // Once drawn, scrolled into view switches to region, then back to age from cache without a request.
  h.controller.setInView(true);
  await h.controller.sync(req({ term: "scale:region" }));
  assert.deepEqual(asked, ["scale:age", "scale:region"]);
  assert.equal(h.messages.length, 1, "switching features with a prior payload does not flash loading");
  assert.strictEqual(h.draws[1].panel, region);

  await h.controller.sync(req({ term: "scale:age" }));
  assert.deepEqual(asked, ["scale:age", "scale:region"]);
  assert.strictEqual(h.draws[2].panel, age);

  // Calling render with unchanged inputs skips redundant drawing.
  h.controller.render();
  assert.equal(h.draws.length, 3);

  // A new chart generation or model revision clears the cache and asks again.
  await h.controller.sync(req({ term: "scale:age", generation: 2 }));
  assert.deepEqual(asked, ["scale:age", "scale:region", "scale:age"]);
});

test("a failed request over a drawn panel forces a redraw when returning to a cached feature", async () => {
  const age = panelFixture("age");
  const h = makeHarness(async (feature) => {
    if (feature === "scale:region") throw new TypeError("Failed to fetch");
    return age;
  });

  h.controller.setInView(true);
  await h.controller.sync(req({ term: "scale:age" }));
  assert.equal(h.draws.length, 1);

  await h.controller.sync(req({ term: "scale:region" }));
  assert.equal(h.controller.state().status, "failed");
  assert.equal(h.controller.state().payload, null);
  assert.equal(h.controller.surface(), "message");
  const lastMsg = h.messages.at(-1);
  assert.equal(lastMsg?.message, DISTRIBUTION_FAILED);
  assert.equal(typeof lastMsg?.onRetry, "function");

  // An unrelated workspace render while failed must not redraw the prior panel over the error.
  h.controller.render();
  assert.equal(h.draws.length, 1);
  assert.equal(h.controller.surface(), "message");

  // Going back to the cached age feature at the same width and theme MUST redraw over the message.
  await h.controller.sync(req({ term: "scale:age" }));
  assert.equal(h.controller.state().status, "ready");
  assert.equal(h.controller.surface(), "panel");
  assert.equal(h.draws.length, 2);
  assert.strictEqual(h.draws[1].panel, age);
});

test("refusals, superseded replies, null replies and Retry behave consistently", async () => {
  let calls = 0;
  const age = panelFixture("age");
  const refusal = Object.assign(new Error("Unsupported link."), { status: 400 });
  const h = makeHarness(async () => {
    calls += 1;
    if (calls === 1) throw refusal;
    if (calls === 2) return { status: "superseded", model_revision: 3 };
    if (calls === 3) return null;
    return age;
  });

  h.controller.setInView(true);
  await h.controller.sync(req());
  assert.equal(h.messages.at(-1)?.message, "Unsupported link.");
  assert.equal(h.messages.at(-1)?.onRetry, null, "a 4xx refusal offers no Retry");

  await h.controller.sync(req({ revision: 1 }));
  assert.equal(h.messages.at(-1)?.message, DISTRIBUTION_SUPERSEDED);
  assert.equal(typeof h.messages.at(-1)?.onRetry, "function");

  // Retry through the button callback asks again (superseded replies are never cached).
  h.messages.at(-1)?.onRetry?.();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(h.messages.at(-1)?.message, DISTRIBUTION_FAILED);
  assert.equal(typeof h.messages.at(-1)?.onRetry, "function");

  h.controller.retry();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(h.controller.state().status, "ready");
  assert.strictEqual(h.draws.at(-1)?.panel, age);
});

test("a late reply for an overtaken sequence is dropped and never pollutes the new revision cache", async () => {
  /** @type {Array<(value: unknown) => void>} */
  const resolvers = [];
  const oldAge = panelFixture("age");
  const newAge = panelFixture("age");
  const newRegion = panelFixture("region");
  const h = makeHarness(() => new Promise((resolve) => { resolvers.push(resolve); }));

  h.controller.setInView(true);
  const first = h.controller.sync(req({ term: "scale:age", revision: 0 }));
  const second = h.controller.sync(req({ term: "scale:age", revision: 1 }));
  resolvers[1](newAge);
  await second;
  resolvers[0](oldAge);
  await first;

  assert.strictEqual(h.controller.state().payload, newAge);
  assert.strictEqual(h.draws.at(-1)?.panel, newAge);

  // Switch away and back within revision 1 to confirm the cache still serves newAge, not oldAge.
  const third = h.controller.sync(req({ term: "scale:region", revision: 1 }));
  resolvers[2](newRegion);
  await third;
  await h.controller.sync(req({ term: "scale:age", revision: 1 }));
  assert.equal(resolvers.length, 3, "returning to scale:age is served from cache");
  assert.strictEqual(h.draws.at(-1)?.panel, newAge);
});

test("below-the-fold deferral waits for scroll into view for both requests and redraws", async () => {
  /** @type {string[]} */
  const asked = [];
  const age = panelFixture("age");
  const region = panelFixture("region");
  const h = makeHarness(async (feature) => {
    asked.push(feature);
    return feature.endsWith("age") ? age : region;
  });

  // First draw proceeds even while below the fold.
  await h.controller.sync(req({ term: "scale:age" }));
  assert.deepEqual(asked, ["scale:age"]);
  assert.equal(h.draws.length, 1);

  // Subsequent feature switch below the fold defers without sending a request.
  await h.controller.sync(req({ term: "scale:region" }));
  assert.equal(h.controller.state().status, "deferred");
  assert.deepEqual(asked, ["scale:age"]);

  // Scrolling into view flushes the deferred request.
  h.controller.setInView(true);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(asked, ["scale:age", "scale:region"]);
  assert.equal(h.controller.state().status, "ready");
  assert.strictEqual(h.draws.at(-1)?.panel, region);

  // Scrolling back out of view defers width/theme redraws until scrolled back in.
  h.controller.setInView(false);
  h.controller.setWidth(640);
  h.setTheme("dark");
  h.controller.render();
  assert.equal(h.draws.length, 2, "offscreen width/theme changes wait");

  h.controller.setInView(true);
  assert.equal(h.frames.length, 1);
  h.flushFrames();
  assert.equal(h.draws.length, 3);
  assert.equal(h.draws[2].width, 640);

  // Switching to a hidden tab reports clientWidth 0; setWidth(0) preserves the measured width and skips redraws.
  h.controller.setWidth(0);
  assert.equal(h.draws.length, 3);
  h.controller.setWidth(640);
  assert.equal(h.draws.length, 3);
});

test("drag preview draws on frame, cancels back to edited, and stays frozen during a refetch", async () => {
  /** @type {Array<(value: unknown) => void>} */
  const resolvers = [];
  const age0 = panelFixture("age");
  const age1 = panelFixture("age");
  const h = makeHarness(() => new Promise((resolve) => { resolvers.push(resolve); }));
  const r0 = req({ revision: 0 });
  const r1 = req({ revision: 1 });

  h.controller.setInView(true);
  const load0 = h.controller.sync(r0);
  resolvers[0](age0);
  await load0;

  const committed = curve([1, 1, 1]);
  const dragged1 = curve([1, 1.5, 1]);
  const dragged2 = curve([1, 0.5, 1]);

  h.controller.preview(r0, "scale:age", committed, dragged1);
  h.controller.preview(r0, "scale:age", committed, dragged1);
  assert.equal(h.frames.length, 1, "multiple drag frames coalesce into one animation frame");
  h.flushFrames();
  const preview1 = h.draws.at(-1)?.etaSet;
  assert.notEqual(preview1, "edited");

  // Cancelling with unchanged request restores edited predictors synchronously.
  h.controller.endPreview(r0);
  assert.equal(h.draws.at(-1)?.etaSet, "edited");

  // Out-of-view drag frames are ignored, and switching to a cached feature clears any active preview.
  h.controller.setInView(false);
  h.controller.preview(r0, "scale:age", committed, dragged1);
  assert.equal(h.controller.state().preview, null);
  assert.equal(h.frames.length, 0);
  h.controller.setInView(true);

  const region0 = panelFixture("region");
  const loadRegion = h.controller.sync(req({ term: "scale:region", revision: 0 }));
  resolvers[1](region0);
  await loadRegion;
  await h.controller.sync(r0);
  h.controller.preview(r0, "scale:age", committed, dragged1);
  h.flushFrames();
  assert.notEqual(h.controller.state().preview, null);
  await h.controller.sync(req({ term: "scale:region", revision: 0 }));
  assert.equal(h.controller.state().preview, null);
  assert.equal(h.draws.at(-1)?.etaSet, "edited");
  await h.controller.sync(r0);

  // Dragging, committing (starting refetch r1), and starting a second drag mid-refetch keeps preview1.
  h.controller.preview(r0, "scale:age", committed, dragged1);
  h.flushFrames();
  const load1 = h.controller.sync(r1);
  assert.equal(h.controller.state().status, "loading");
  h.controller.endPreview(r1);
  h.controller.preview(r1, "scale:age", committed, dragged2);
  h.flushFrames();
  assert.deepEqual(h.controller.state().preview, preview1, "second drag mid-refetch leaves preview untouched");

  resolvers[2](age1);
  await load1;
  assert.equal(h.controller.state().status, "ready");
  assert.equal(h.controller.state().preview, null);
  assert.equal(h.draws.at(-1)?.etaSet, "edited");
  assert.strictEqual(h.draws.at(-1)?.panel, age1);
});

test("a panel drawn from the server's tables does not preview a drag, and redraws once when the edit lands", async () => {
  const table = { zero: 0, mean: 1, u: [-1, 1], t: [0, 1], slope: [0.5, 0.5], error: 0, unchecked: 0 };
  const tables = { rows: [table, table, table], columns: [table, table, table] };
  /** @returns {DistributionPanelResponse} */
  const tabulated = () => ({ ...panelFixture("age"), family: null, laws: { fitted: tables, edited: null } });
  const replies = [tabulated(), tabulated()];
  let asked = 0;
  const h = makeHarness(async () => replies[asked++]);
  h.controller.setInView(true);
  await h.controller.sync(req());
  h.controller.preview(req(), "scale:age", curve([1, 1, 1]), curve([1, 1.5, 1]));
  assert.equal(h.controller.state().preview, null);
  assert.deepEqual([h.frames.length, h.draws.length, asked], [0, 1, 1]);
  await h.controller.sync(req({ revision: 1 }));
  assert.deepEqual([h.draws.length, asked], [2, 2]);
  assert.strictEqual(h.draws.at(-1)?.panel, replies[1]);
});

test("shared line state, hiding for non-LSS/interactions and undrawable errors are handled cleanly", async () => {
  const age = panelFixture("age");
  const h = makeHarness(async () => age);

  // Non-LSS or interaction hides the panel without asking the client.
  await h.controller.sync(req({ lss: false }));
  assert.equal(h.visibilities.at(-1), false);
  assert.equal(h.controller.state().status, "idle");

  // Explain tab can seed the shared line before the panel loads; once set, seedLine does not overwrite it.
  /** @type {LineState} */
  const seeded = { mode: "percentile", value: 0.9, style: "one_in" };
  /** @type {LineState} */
  const updated = { mode: "amount", value: 5000, style: "percent" };
  h.controller.seedLine(seeded);
  h.controller.seedLine(updated);
  assert.deepEqual(h.controller.line(), seeded);

  h.controller.setInView(true);
  await h.controller.sync(req());
  assert.deepEqual(h.draws[0].line, seeded);

  // Panel controls notify onLineChange and schedule a single frame.
  h.draws[0].handlers.onChange(updated);
  assert.deepEqual(h.lineChanges, [updated]);
  h.flushFrames();
  assert.deepEqual(h.draws.at(-1)?.line, updated);

  // A throw in renderPanel shows DISTRIBUTION_UNDRAWABLE once and skips identical re-throws.
  h.setShouldThrow(true);
  h.controller.setWidth(500);
  assert.equal(h.controller.surface(), "undrawable");
  assert.equal(h.renderErrors.length, 1);
  assert.equal(h.messages.at(-1)?.message, DISTRIBUTION_UNDRAWABLE);
  h.controller.render();
  assert.equal(h.renderErrors.length, 1, "identical undrawable inputs do not throw repeatedly");
});
