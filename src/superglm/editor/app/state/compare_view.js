// @ts-check
/**
 * Edit against fit's view: which diagram its large view draws, the mean Murphy diagram, the
 * quantile one at a level, or CRPS by threshold. It is a value of this window's view, never
 * stored and never sent. The mean and quantile modes ride in the one body, so changing between
 * them asks Python for nothing; By threshold is a facet of the graph (api/contracts.js
 * `GRAPH_FACETS`), asked when the analyst chooses it, and held afterwards like any body.
 *
 * One lifecycle lives here, `COMPARE_VIEW`, moved by `moveCompareView`; `withCompareView` puts
 * its moves into the editor's state, and nothing else writes `view.compareView`. `fallback` is
 * sent from one place only, `syncCompareView`, when the body drawn has no quantile mode (a count
 * family's, or a model switched under an open view) or no By threshold mode, or the graph
 * answered with no body at all, as it does once there is no edit to compare.
 */

import { defineMachine } from "./machine.js";

/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {import('../api/contracts.js').CompareStats} CompareStats */
/** @typedef {import('../api/contracts.js').CheckPayload} CheckPayload */
/** @typedef {0.5|0.75|0.9|0.95} QuantileLevel */
/** @typedef {'mean'|'quantile'|'threshold'} CompareMode */
/**
 * The view: the mode drawn, and the quantile level the quantile mode draws, kept while the mean
 * mode is drawn.
 * @typedef {Readonly<{state: CompareMode, level: QuantileLevel}>} CompareView
 */
/**
 * How the view moves: to the mean diagram; to the quantile one, at `level` when given; to another
 * level within the quantile mode; to By threshold; or back to the mean when the body has not the
 * mode in view.
 * @typedef {{type: 'mean'} | {type: 'quantile', level?: number} | {type: 'level', level: number}
 *   | {type: 'threshold'} | {type: 'fallback'}} CompareViewEvent
 */

/** The levels the quantile mode draws, as the body carries them. */
export const COMPARE_LEVELS = Object.freeze(/** @type {const} */ ([0.5, 0.75, 0.9, 0.95]));

/** The view's modes: the mean diagram, the quantile diagram at a level, or By threshold. */
export const COMPARE_VIEW = defineMachine({
  name: "edit against fit view",
  initial: "mean",
  moves: {
    mean: { quantile: "quantile", threshold: "threshold" },
    quantile: { mean: "mean", level: "quantile", fallback: "mean", threshold: "threshold" },
    threshold: { mean: "mean", quantile: "quantile", fallback: "mean" },
  },
});

/** @type {CompareView} */
export const INITIAL_COMPARE_VIEW = Object.freeze({ state: COMPARE_VIEW.initial, level: 0.5 });

/** @param {unknown} value @returns {value is QuantileLevel} */
const isLevel = (value) => COMPARE_LEVELS.some((level) => level === value);

/**
 * Make one move of the view. A level the quantile mode does not draw is refused, and so is
 * every event the table does not take from the view's state.
 * @param {CompareView} view @param {CompareViewEvent} event
 * @returns {CompareView} `view` itself where nothing moves
 */
export function moveCompareView(view, event) {
  const to = /** @type {CompareMode|null} */ (COMPARE_VIEW.next(view.state, event.type));
  if (to === null) return view;
  const level = event.type === "level" || (event.type === "quantile" && event.level !== undefined) ? event.level : view.level;
  if (!isLevel(level)) return view;
  if (to === view.state && level === view.level) return view;
  return Object.freeze({ state: to, level });
}

/**
 * Make one move of the editor's Edit against fit view (`moveCompareView`).
 * @param {EditorState} state @param {CompareViewEvent} event
 * @returns {EditorState} `state` where nothing moves
 */
export function withCompareView(state, event) {
  const view = moveCompareView(state.view.compareView, event);
  return view === state.view.compareView ? state : { ...state, view: { ...state.view, compareView: view } };
}

/**
 * Whether a drawn compare body includes the mean mode (absent for families that predict a median).
 * @param {CompareStats|null} body
 */
export const hasMeanMode = (body) => body === null || (body.mean !== null && body.mean !== undefined);

/**
 * Whether a body drawn has the quantile mode.
 * @param {CompareStats|null} body
 */
export const hasQuantileMode = (body) => body !== null && body.quantile !== null && body.quantile !== undefined;

/**
 * Whether a body drawn has the By threshold mode: its `threshold_mode` says the model has a
 * distribution function under these rows' weights.
 * @param {CompareStats|null} body
 */
export const hasThresholdMode = (body) => body?.threshold_mode?.available === true;

/**
 * The view kept in step with Edit against fit's answer on screen: the quantile mode, or By
 * threshold, falls back to the mean where the answer's body lacks it, and where the answer is a
 * refusal, such as "the model is as fitted", whose reason the mean view then shows. When the
 * body has no mean mode, mean mode switches to quantile mode. An answer not yet given moves
 * nothing.
 * @param {EditorState} state @param {CheckPayload|null} payload the answer on screen, or null
 *   before one (state/selectors.js `selectShownCompare`)
 * @returns {EditorState}
 */
export function syncCompareView(state, payload) {
  if (payload === null) return state;
  const edited = payload.available && payload.models.edited.available ? payload.models.edited : null;
  const body = /** @type {CompareStats|null} */ (edited);
  const mode = state.view.compareView.state;
  const has = mode === "quantile" ? hasQuantileMode(body) : mode === "threshold" ? hasThresholdMode(body) : true;
  const kept = has ? state : withCompareView(state, { type: "fallback" });
  return kept.view.compareView.state === "mean" && !hasMeanMode(body) ? withCompareView(kept, { type: "quantile" }) : kept;
}

/** The view's starting field. @returns {{compareView: CompareView}} */
export const initialCompareView = () => ({ compareView: INITIAL_COMPARE_VIEW });
