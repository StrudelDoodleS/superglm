// @ts-check
/**
 * Edit against fit's view: which diagram its large view draws, the mean Murphy diagram or the
 * quantile one at a level. It is a value of this window's view, never stored and never sent:
 * every mode rides in the one body, so changing it asks Python for nothing.
 *
 * One lifecycle lives here, `COMPARE_VIEW`, moved by `moveCompareView`; `withCompareView` puts
 * its moves into the editor's state, and nothing else writes `view.compareView`. `fallback` is
 * sent from one place only, `syncCompareView`, when the body drawn has no quantile mode (a count
 * family's, or a model switched under an open view).
 */

import { defineMachine } from "./machine.js";

/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {import('../api/contracts.js').CompareStats} CompareStats */
/** @typedef {0.5|0.75|0.9|0.95} QuantileLevel */
/** @typedef {'mean'|'quantile'} CompareMode */
/**
 * The view: the mode drawn, and the quantile level the quantile mode draws, kept while the mean
 * mode is drawn.
 * @typedef {Readonly<{state: CompareMode, level: QuantileLevel}>} CompareView
 */
/**
 * How the view moves: to the mean diagram; to the quantile one, at `level` when given; to another
 * level within the quantile mode; or back to the mean when the body has no quantile mode.
 * @typedef {{type: 'mean'} | {type: 'quantile', level?: number} | {type: 'level', level: number}
 *   | {type: 'fallback'}} CompareViewEvent
 */

/** The levels the quantile mode draws, as the body carries them. */
export const COMPARE_LEVELS = Object.freeze(/** @type {const} */ ([0.5, 0.75, 0.9, 0.95]));

/** The view's modes: the mean diagram, or the quantile diagram at a level. */
export const COMPARE_VIEW = defineMachine({
  name: "edit against fit view",
  initial: "mean",
  moves: { mean: { quantile: "quantile" }, quantile: { mean: "mean", level: "quantile", fallback: "mean" } },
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
 * Whether a body drawn has the quantile mode.
 * @param {CompareStats|null} body
 */
export const hasQuantileMode = (body) => body !== null && body.quantile !== null && body.quantile !== undefined;

/**
 * The view kept in step with the body drawn: the quantile mode falls back to the mean where the
 * body has no quantile mode. A body not yet answered moves nothing.
 * @param {EditorState} state @param {CompareStats|null} body the body on screen, or null
 * @returns {EditorState}
 */
export function syncCompareView(state, body) {
  if (body === null || hasQuantileMode(body)) return state;
  return withCompareView(state, { type: "fallback" });
}

/** The view's starting field. @returns {{compareView: CompareView}} */
export const initialCompareView = () => ({ compareView: INITIAL_COMPARE_VIEW });
