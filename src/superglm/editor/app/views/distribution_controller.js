// @ts-check
/**
 * The distribution panel's request, reply cache, drag preview and below-the-fold deferral
 * (SuperLSS and splice sessions). `DISTRIBUTION_PANEL` declares the panel's lifecycle;
 * `moveDistributionState` is the only writer of its state, and `createDistributionController`
 * coordinates requests and drawing against injected client and rendering hooks so node tests
 * can drive every state.
 */
import { defineMachine } from "../state/machine.js";
import { previewEta } from "../distribution/preview.js";
import {
  DISTRIBUTION_FAILED,
  DISTRIBUTION_LOADING,
  DISTRIBUTION_SUPERSEDED,
  DISTRIBUTION_UNDRAWABLE,
  defaultLineState,
  distributionFailure,
  isSplicePanel
} from "./distribution_panel.js";

/** @typedef {import('../api/contracts.js').TermPayload} TermPayload */
/** @typedef {import('./distribution_panel.js').AnyPanel} AnyPanel */
/** @typedef {import('./distribution_panel.js').EtaSet} EtaSet */
/** @typedef {import('./distribution_panel.js').LineState} LineState */
/** @typedef {import('./distribution_panel.js').PanelHandlers} PanelHandlers */
/** @typedef {Pick<TermPayload, 'x' | 'y' | 'levels' | 'display'>} Curve */
/** @typedef {ReturnType<typeof previewEta>} PreviewPredictors */

/** @typedef {'idle'|'deferred'|'loading'|'ready'|'failed'} DistributionStatus */
/** @typedef {'none'|'panel'|'undrawable'|'message'} DistributionSurface */
/**
 * The request key the panel tracks: hidden while `!lss` or `!term`, unasked while
 * `revision < 0`, otherwise one panel per feature, chart generation and model revision.
 * @typedef {{lss: boolean, term: string, generation: number, revision: number}} DistributionRequest
 */
/**
 * @typedef {object} DistributionState
 * @property {DistributionStatus} status
 * @property {number} sequence monotonic request token; replies for older tokens are dropped
 * @property {AnyPanel | null} payload last confirmed reply, kept while a newer one loads
 * @property {DistributionRequest | null} payloadRequest the request key `payload` answered
 * @property {PreviewPredictors | null} preview browser-computed drag predictors against `payload`
 * @property {string | null} message failure sentence (`failed` only)
 * @property {boolean} retry whether Retry is offered (`failed` only)
 */
/**
 * @typedef {{type: 'hide'}
 *   | {type: 'defer'}
 *   | {type: 'load'}
 *   | {type: 'cache', payload: AnyPanel, request: DistributionRequest}
 *   | {type: 'answer', sequence: number, payload: AnyPanel, request: DistributionRequest}
 *   | {type: 'fail', sequence: number, message: string, retry: boolean}
 *   | {type: 'preview', preview: PreviewPredictors}
 *   | {type: 'endPreview'}} DistributionEvent
 */
/**
 * @typedef {object} DistributionClient
 * @property {(feature: string) => Promise<unknown>} distribution
 */
/**
 * @typedef {object} DistributionControllerOptions
 * @property {DistributionClient} client
 * @property {(panel: AnyPanel, line: LineState, handlers: PanelHandlers, etaSet: EtaSet, width: number) => void} renderPanel
 * @property {(message: string, onRetry: (() => void) | null) => void} renderMessage
 * @property {(visible: boolean) => void} [setVisible]
 * @property {() => string | null} [getTheme]
 * @property {(callback: () => void) => unknown} [scheduleFrame]
 * @property {(next: LineState) => void} [onLineChange]
 * @property {(error: unknown) => void} [onRenderError]
 */

/**
 * The distribution panel's request lifecycle. `defer` holds a request below the fold after the
 * first draw; `load` sends a network request while keeping any prior payload on screen; `cache`
 * answers immediately from the generation/revision reply cache; `answer` and `fail` settle an
 * in-flight load for the matching sequence; `preview` and `endPreview` apply and clear live drag
 * predictors only while `ready`.
 */
export const DISTRIBUTION_PANEL = defineMachine({
  name: "distribution panel",
  initial: /** @type {DistributionStatus} */ ("idle"),
  moves: {
    idle: { hide: "idle", defer: "deferred", load: "loading", cache: "ready" },
    deferred: { hide: "idle", defer: "deferred", load: "loading", cache: "ready" },
    loading: {
      hide: "idle",
      defer: "deferred",
      load: "loading",
      cache: "ready",
      answer: "ready",
      fail: "failed"
    },
    ready: {
      hide: "idle",
      defer: "deferred",
      load: "loading",
      cache: "ready",
      preview: "ready",
      endPreview: "ready"
    },
    failed: { hide: "idle", defer: "deferred", load: "loading", cache: "ready" }
  }
});

/** @returns {DistributionState} */
export function createDistributionState() {
  return {
    status: "idle",
    sequence: 0,
    payload: null,
    payloadRequest: null,
    preview: null,
    message: null,
    retry: false
  };
}

/**
 * Whether two distribution request keys name the same feature, chart generation and revision.
 * @param {DistributionRequest | null} next
 * @param {DistributionRequest | null} previous
 * @returns {boolean}
 */
export function sameDistributionRequest(next, previous) {
  if (next === null || previous === null) return next === previous;
  return next.lss === previous.lss &&
    next.term === previous.term &&
    next.generation === previous.generation &&
    next.revision === previous.revision;
}

/**
 * Make one move of the distribution panel's lifecycle.
 * @param {DistributionState} state
 * @param {DistributionEvent} event
 * @returns {DistributionState} `state` itself where its status does not take the event, an answer
 *   arrives for an older sequence, or `endPreview` finds no preview active
 */
export function moveDistributionState(state, event) {
  const nextStatus = DISTRIBUTION_PANEL.next(state.status, event.type);
  if (nextStatus === null) return state;
  switch (event.type) {
    case "hide":
      return {
        ...state,
        status: nextStatus,
        sequence: state.sequence + 1,
        preview: null,
        message: null,
        retry: false
      };
    case "defer":
      return {
        ...state,
        status: nextStatus,
        sequence: state.sequence + 1,
        message: null,
        retry: false
      };
    case "load":
      return {
        ...state,
        status: nextStatus,
        sequence: state.sequence + 1,
        message: null,
        retry: false
      };
    case "cache":
      return {
        status: nextStatus,
        sequence: state.sequence + 1,
        payload: event.payload,
        payloadRequest: event.request,
        preview: null,
        message: null,
        retry: false
      };
    case "answer":
      if (event.sequence !== state.sequence) return state;
      return {
        status: nextStatus,
        sequence: state.sequence,
        payload: event.payload,
        payloadRequest: event.request,
        preview: null,
        message: null,
        retry: false
      };
    case "fail":
      if (event.sequence !== state.sequence) return state;
      return {
        status: nextStatus,
        sequence: state.sequence,
        payload: null,
        payloadRequest: null,
        preview: null,
        message: event.message,
        retry: event.retry
      };
    case "preview":
      return { ...state, status: nextStatus, preview: event.preview };
    case "endPreview":
      if (state.preview === null) return state;
      return { ...state, status: nextStatus, preview: null };
  }
}

/** @param {unknown} reply @returns {boolean} */
function isSupersededReply(reply) {
  return reply !== null && typeof reply === "object" &&
    "status" in reply && reply.status === "superseded";
}

/** @param {unknown} reply @returns {reply is AnyPanel} */
function isPanelReply(reply) {
  return reply !== null && typeof reply === "object" && !isSupersededReply(reply);
}

/**
 * Create the distribution panel controller.
 * @param {DistributionControllerOptions} options
 */
export function createDistributionController({
  client,
  renderPanel,
  renderMessage,
  setVisible = () => {},
  getTheme = () => null,
  scheduleFrame = (callback) => globalThis.requestAnimationFrame(callback),
  onLineChange = () => {},
  onRenderError = (error) => console.error(error)
}) {
  let state = createDistributionState();
  /** @type {LineState | null} shared line state (also read by the Explain tab) */
  let line = null;
  /** @type {DistributionRequest | null} */
  let currentRequest = null;
  let visible = false;
  let width = 0;
  let inView = false;
  let stale = false;
  let framePending = false;
  /** @type {readonly unknown[] | null} last inputs drawn to the panel */
  let drawn = null;
  /** @type {DistributionSurface} what currently occupies the panel DOM */
  let surface = "none";
  /** @type {Map<string, AnyPanel>} per-feature reply cache for the active generation and revision */
  const replies = new Map();
  let repliesFor = "";

  /** @param {DistributionEvent} event @returns {boolean} */
  function move(event) {
    const next = moveDistributionState(state, event);
    const moved = next !== state;
    state = next;
    return moved;
  }

  /** @param {string} message @param {(() => void) | null} [onRetry] */
  function showMessage(message, onRetry = null) {
    surface = "message";
    renderMessage(message, onRetry);
  }

  /** @type {PanelHandlers} */
  const handlers = {
    onChange(next) {
      setLine(next);
    }
  };

  /**
   * Draw the current payload if visible, in view (or first draw) and changed since the last draw.
   * Anything `renderPanel` throws is caught and shown as `DISTRIBUTION_UNDRAWABLE`.
   */
  function render() {
    if (!visible || state.payload === null || line === null) return;
    const inputs = [state.payload, line, state.preview, width, getTheme()];
    if (
      (surface === "panel" || surface === "undrawable") &&
      drawn !== null &&
      inputs.every((input, i) => input === drawn?.[i])
    ) {
      return;
    }
    // Below the fold it waits until scrolled into view. The first draw gives the column its height.
    if (drawn !== null && !inView) {
      stale = true;
      return;
    }
    drawn = inputs;
    stale = false;
    try {
      surface = "panel";
      renderPanel(state.payload, line, handlers, state.preview ?? "edited", width);
    } catch (error) {
      surface = "undrawable";
      onRenderError(error);
      renderMessage(DISTRIBUTION_UNDRAWABLE, null);
    }
  }

  /** Coalesce redraws to one per animation frame. */
  function scheduleRender() {
    if (framePending) return;
    framePending = true;
    scheduleFrame(() => {
      framePending = false;
      render();
    });
  }

  /** Update the shared line and schedule a redraw. @param {LineState} next */
  function setLine(next) {
    line = next;
    scheduleRender();
    onLineChange(next);
  }

  /** Initialise the shared line if none is set yet (for example from the Explain tab). @param {LineState} next */
  function seedLine(next) {
    if (line === null) line = next;
  }

  /** Retry the current feature's distribution request. */
  function retry() {
    if (currentRequest !== null) void sync(currentRequest);
  }

  /**
   * Synchronise the panel with `request`: toggle visibility, maintain the generation/revision
   * cache, defer below the fold after the first draw, or serve from cache / fetch from `client`.
   * @param {DistributionRequest} request
   */
  async function sync(request) {
    const shown = request.lss && Boolean(request.term);
    visible = shown;
    currentRequest = request;
    setVisible(shown);
    if (!shown || request.revision < 0) {
      move({ type: "hide" });
      return;
    }
    const cacheKey = `${request.generation}:${request.revision}`;
    if (cacheKey !== repliesFor) {
      replies.clear();
      repliesFor = cacheKey;
    }
    // The first draw gives the column its height, so it does not wait.
    if (drawn !== null && !inView) {
      move({ type: "defer" });
      return;
    }
    const cached = replies.get(request.term) ?? null;
    if (cached !== null) {
      move({ type: "cache", payload: cached, request });
      line ??= defaultLineState(cached);
      render();
      return;
    }
    move({ type: "load" });
    const sequence = state.sequence;
    if (state.payload === null) showMessage(DISTRIBUTION_LOADING, null);
    /** @type {unknown} */
    let response = null;
    /** @type {{message: string, retry: boolean} | null} */
    let failure = null;
    try {
      response = await client.distribution(request.term);
    } catch (error) {
      failure = distributionFailure(error);
    }
    if (sequence !== state.sequence) return;
    if (!failure && isSupersededReply(response)) {
      failure = { message: DISTRIBUTION_SUPERSEDED, retry: true };
    }
    if (!failure && !isPanelReply(response)) {
      failure = { message: DISTRIBUTION_FAILED, retry: true };
    }
    if (failure) {
      if (move({ type: "fail", sequence, message: failure.message, retry: failure.retry })) {
        showMessage(failure.message, failure.retry ? retry : null);
      }
      return;
    }
    const panel = /** @type {AnyPanel} */ (response);
    if (move({ type: "answer", sequence, payload: panel, request })) {
      replies.set(request.term, panel);
      line ??= defaultLineState(panel);
      render();
    }
  }

  /**
   * Apply a drag-frame preview against the confirmed term `committed` when the panel is ready,
   * visible, in view, and its payload matches `request`. A payload drawn from the server's law
   * tables is not previewed: it redraws when the edit's reply lands.
   * @param {DistributionRequest} request
   * @param {string} key
   * @param {Curve} committed
   * @param {Curve} dragged
   */
  function preview(request, key, committed, dragged) {
    if (!visible || !inView || state.status !== "ready" || state.payload === null) return;
    if (!sameDistributionRequest(request, state.payloadRequest)) return;
    if (!isSplicePanel(state.payload) && state.payload.laws) return;
    const next = previewEta(state.payload, key, committed, dragged);
    if (move({ type: "preview", preview: next })) scheduleRender();
  }

  /**
   * Clear an active drag preview when the drag ends without changing the request key.
   * @param {DistributionRequest} request
   */
  function endPreview(request) {
    if (state.status !== "ready" || state.preview === null) return;
    if (!sameDistributionRequest(request, state.payloadRequest)) return;
    if (move({ type: "endPreview" })) render();
  }

  /** Update the measured positive panel width and redraw when it changes. @param {number} nextWidth */
  function setWidth(nextWidth) {
    if (!(nextWidth > 0) || nextWidth === width) return;
    width = nextWidth;
    render();
  }

  /**
   * Track whether the panel intersects the scroll viewport; entering view flushes a deferred
   * request or a stale redraw.
   * @param {boolean} nextInView
   */
  function setInView(nextInView) {
    inView = nextInView;
    if (!inView) return;
    if (state.status === "deferred" && currentRequest !== null) void sync(currentRequest);
    else if (stale) scheduleRender();
  }

  return {
    sync,
    retry,
    render,
    scheduleRender,
    preview,
    endPreview,
    setWidth,
    setInView,
    setLine,
    seedLine,
    /** @returns {LineState | null} */
    line: () => line,
    /** @returns {DistributionState} */
    state: () => state,
    /** @returns {DistributionSurface} */
    surface: () => surface
  };
}
