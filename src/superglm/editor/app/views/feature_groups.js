// @ts-check

/** @typedef {import('../api/contracts.js').TermPayload} TermPayload */
/** @typedef {import('../api/contracts.js').SpliceState} SpliceState */
/** @typedef {import('../api/contracts.js').SpliceTailShape} SpliceTailShape */
/** @typedef {import('./feature_list.js').FeatureGroup} FeatureGroup */
/** @typedef {import('./feature_list.js').LockedRow} LockedRow */
/** @typedef {import('../api/contracts.js').InteractionView} InteractionView */
/** @typedef {{key:string, label:string, role:"average"|"spread", terms:string[]}} ParameterGroup */

/**
 * Whether the payload is a distributional model's: its terms carry the
 * family parameter they act in. A SuperGLM payload carries none.
 * @param {Record<string, TermPayload>} terms
 */
export function hasParameters(terms) {
  return Object.values(terms).some((term) => term.parameter_role !== undefined);
}

/**
 * The terms grouped by family parameter, in payload order with each
 * parameter's first appearance first. A feature acting in two parameters is
 * a term in each group. A term with no parameter fields belongs to no group.
 * @param {Record<string, TermPayload>} terms
 * @returns {ParameterGroup[]}
 */
export function parameterGroups(terms) {
  /** @type {Map<string, ParameterGroup>} */
  const groups = new Map();
  for (const [name, term] of Object.entries(terms)) {
    const { parameter, parameter_label: label, parameter_role: role } = term;
    if (parameter === undefined || typeof label !== "string" || (role !== "average" && role !== "spread")) {
      continue;
    }
    let group = groups.get(parameter);
    if (!group) {
      group = { key: parameter, label, role, terms: [] };
      groups.set(parameter, group);
    }
    group.terms.push(name);
  }
  return [...groups.values()];
}

/**
 * `groups` with the interactions: one Interactions group last, or for a distributional model one
 * after each parameter's terms, named for that parameter and in its colour.
 * @param {FeatureGroup[]} groups @param {Record<string, InteractionView>} interactions
 * @returns {FeatureGroup[]}
 */
export function withInteractions(groups, interactions) {
  const shown = [...groups];
  /** @type {Map<string, string[]>} */
  const made = new Map();
  for (const [key, { parameter_label: label, parameter_role: role }] of Object.entries(interactions)) {
    const heading = label ? `${label} interactions` : "Interactions";
    if (!made.has(heading)) {
      made.set(heading, []);
      const after = shown.findIndex(([title]) => title === label);
      shown.splice(after < 0 ? shown.length : after + 1, 0, role ? [heading, made.get(heading) ?? [], role] : [heading, made.get(heading) ?? []]);
    }
    made.get(heading)?.push(key);
  }
  return shown;
}

/**
 * A splice's terms grouped by piece, in the splice's piece order, then by parameter in
 * payload order with each parameter's first appearance first. Each group carries its piece's
 * heading; the chance above the threshold has one parameter and no subheading. The tail ends
 * with its shape, a locked row: shown with its band, never selected.
 * @param {Record<string, TermPayload>} terms
 * @param {SpliceState} splice
 * @returns {FeatureGroup[]}
 */
export function pieceGroups(terms, splice) {
  /** @type {Map<string, Map<string, {label:string, role:"average"|"spread"|undefined, terms:string[]}>>} */
  const byPiece = new Map();
  for (const [name, term] of Object.entries(terms)) {
    if (term.piece === undefined || term.parameter === undefined) continue;
    let parameters = byPiece.get(term.piece);
    if (!parameters) {
      parameters = new Map();
      byPiece.set(term.piece, parameters);
    }
    let group = parameters.get(term.parameter);
    if (!group) {
      const role = term.parameter_role === "average" || term.parameter_role === "spread" ? term.parameter_role : undefined;
      group = { label: term.parameter_label ?? "", role, terms: [] };
      parameters.set(term.parameter, group);
    }
    group.terms.push(name);
  }
  /** @type {FeatureGroup[]} */
  const groups = [];
  for (const { piece, label, note } of splice.pieces) {
    const heading = { key: piece, label, note };
    for (const group of byPiece.get(piece)?.values() ?? []) {
      groups.push([group.label, group.terms, group.role, heading, null]);
    }
    if (piece === "tail") groups.push(["Shape", [], undefined, heading, shapeRow(splice.tail_shape)]);
  }
  return groups;
}

/** @param {number|null|undefined} value */
function shapeNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "—";
}

/**
 * The tail shape's locked row: its value at the threshold and its band. A shape that a
 * declared term moves is named by the columns it varies with.
 * @param {SpliceTailShape} shape
 * @returns {LockedRow}
 */
export function shapeRow(shape) {
  const varies = shape.varies ?? [];
  const value = shapeNumber(shape.value);
  const percent = Math.round(100 * (shape.level ?? 0.95));
  const band = `${percent}% ${shapeNumber(shape.lower)} to ${shapeNumber(shape.upper)}`;
  const name = varies.length ? `varies with ${varies.join(", ")}` : "one value";
  return {
    name,
    kind: band,
    value,
    label: `Tail shape ${value}${varies.length ? " at the threshold" : ""}, ${band}. Locked: the shape is not edited here.`,
  };
}
