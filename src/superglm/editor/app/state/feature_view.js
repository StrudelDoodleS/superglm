// @ts-check
/**
 * What the chart shows: a term, which the editor edits, or an interaction, which it draws beside
 * the terms and never edits. One tagged value in `view.feature`, moved through `FEATURE_VIEW` by
 * `showFeature` alone. Every reader of "the current term" reads it through `selectActiveTermName`,
 * which names no term while an interaction is shown.
 */

import { defineMachine } from "./machine.js";

/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {import('../api/contracts.js').FeatureView} FeatureView */

export const FEATURE_VIEW = defineMachine({
  name: "feature view",
  initial: "term",
  moves: {
    term: { term: "term", interaction: "interaction" },
    interaction: { term: "term", interaction: "interaction" }
  }
});

/**
 * The editor's state showing `feature`; the same state for a feature the snapshot does not hold,
 * or the one already shown.
 * @param {EditorState} state @param {FeatureView} feature @returns {EditorState}
 */
export function showFeature(state, feature) {
  const kind = FEATURE_VIEW.next(state.view.feature.kind, feature.kind);
  const snapshot = state.remote.snapshot;
  const held = kind === "interaction" ? snapshot?.interactions : snapshot?.terms;
  if (kind === null || !held?.[feature.name]) return state;
  if (state.view.feature.kind === kind && state.view.feature.name === feature.name) return state;
  return { ...state, view: { ...state.view, feature: { kind, name: feature.name } } };
}

/**
 * The feature a new snapshot shows: the interaction shown while the snapshot holds it, else the
 * term shown, the snapshot's selected term or its first, in that order.
 * @param {EditorState} state @returns {EditorState}
 */
export function followFeature(state) {
  const { kind, name } = state.view.feature;
  const snapshot = state.remote.snapshot;
  if (!snapshot || (kind === "interaction" && snapshot.interactions?.[name])) return state;
  return showFeature(state, { kind: "term", name: fallbackTerm(snapshot, kind === "term" ? name : "") });
}

/**
 * `name` while the snapshot holds it, else the snapshot's selected term, else its first.
 * @param {import('../api/contracts.js').EditorSnapshot} snapshot @param {string} name
 */
export function fallbackTerm(snapshot, name) {
  if (snapshot.terms[name]) return name;
  if (snapshot.terms[snapshot.selected_term]) return snapshot.selected_term;
  return Object.keys(snapshot.terms)[0] || "";
}

/** The key a feature's zoom is kept under: a term's name, an interaction's name marked as one. @param {FeatureView} feature */
export function zoomKey({ kind, name }) {
  return kind === "term" ? name : `interaction:${name}`;
}
