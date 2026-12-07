// @ts-check
// The tools that refit, for a session that offers no change that refits (a
// splice's, whose `unavailable.structural` says why). Every control that makes
// such a change carries `data-refits` in the page, and the stylesheet hides
// them all while the root carries the sentence as `data-structural-off`. The
// rail's Knots tool is also off, with the sentence as its reason, so neither
// its key nor a stored mode turns it on.

/** @typedef {{available:boolean, reason:string|null}} KnotTool */

/**
 * The Knots tool as the session offers it: off with `structural`, the session's sentence,
 * where it is set, else the term's own state.
 * @param {string|null} structural
 * @param {KnotTool} termTool
 * @returns {KnotTool}
 */
export function offeredKnotTool(structural, termTool) {
  return structural ? { available: false, reason: structural } : termTool;
}

/**
 * Mark `root` with the session's sentence while it offers no change that refits, which hides
 * every `[data-refits]` control under it; clear the mark where those changes are offered.
 * @param {{dataset: DOMStringMap}} root
 * @param {string|null} structural
 */
export function renderStructuralOff(root, structural) {
  if (structural) root.dataset.structuralOff = structural;
  else delete root.dataset.structuralOff;
}
