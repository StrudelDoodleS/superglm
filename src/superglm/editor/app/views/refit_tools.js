// @ts-check
// Controls that make structural changes requiring a refit, hidden when a
// session does not offer them (a splice, whose `unavailable.structural` says
// why). Each such control carries `data-refits` and is hidden while the root
// holds `data-structural-off`. Run CV does not carry `data-refits`: it refits
// copies on folds without changing any term. The rail's Knots tool is also
// disabled with the same sentence, so neither its shortcut nor a stored mode
// turns it on.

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
