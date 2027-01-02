// @ts-check
/**
 * SuperGLM Explain view: link-scale waterfall of steps to the selected row's mean, and a table of
 * each row's mean and 95% range. Axis marks come from the server, so no link is inverted here.
 * `waterfallModel` and `meanTable` are pure; `drawWaterfall` renders the SVG.
 */

import { el, patchChildren, setAttributes } from "../chart/svg.js";
import { formatAmount } from "../distribution/line.js";
import { chosenWalk, driversModel, plus } from "./risk_drivers.js";
import { tableOf } from "./risk_table.js";

/** @typedef {import('../api/contracts.js').MeanRiskResponse} MeanRiskResponse */
/** @typedef {import('../api/contracts.js').RiskId} RiskId */
/** @typedef {import('../api/contracts.js').RiskProfiles} RiskProfiles */
/** @typedef {{mean: number, range: [number, number] | null}} MeanSide  a null mean is NaN */

/**
 * Walk figures (`driversModel`) with cumulative link-scale bar endpoints.
 * @param {MeanRiskResponse} reply @param {RiskId} [selected] @param {RiskProfiles["start"]} [start]
 */
export function waterfallModel(reply, selected, start) {
  const { walk } = chosenWalk(reply, selected, start);
  const [part] = walk.edited;
  const at = [part.start];
  for (const move of part.moves) at.push(at[at.length - 1] + (move ?? 0));
  return {
    ...driversModel(reply, selected, start),
    at,
    axis: walk.axis,
    rule: `${reply.parameters[0].label}: ${reply.parameters[0].rule}`,
    // Whether the mean rises: on an inverse link it falls as the link scale rises.
    rises: part.moves.map((_, k) => (part.amounts[k + 1] ?? 0) >= (part.amounts[k] ?? 0)),
  };
}

/**
 * Each row's mean and 95% range, with ratio (or difference when additive) for two rows.
 * @param {MeanRiskResponse} reply
 */
export function meanTable(reply) {
  /** @param {number} value */
  const amount = (value) => (Number.isFinite(value) ? formatAmount(value, null) : "—");
  /** @param {MeanSide} side */
  const ends = ({ range }) => (range ? `${amount(range[0])} to ${amount(range[1])}` : "—");
  const sides = reply.risks.map(({ id = "a", walks: { reference }, range }) => {
    /** @param {"fitted" | "edited"} which @returns {MeanSide} */
    const side = (which) => ({ mean: reference[which][0].amounts.at(-1) ?? Number.NaN, range: range[which] });
    const [inForce, original] = [side("edited"), side("fitted")];
    const same = Object.is(inForce.mean, original.mean) && ends(inForce) === ends(original);
    return { id, inForce, original: same ? null : original };
  });
  const adds = reply.parameters[0].display.kind === "additive";
  return tableOf(sides, [
    { label: "Mean", title: "The expected value.", read: ({ mean }) => mean, show: amount },
    {
      label: "95% range of the mean",
      title: "The 95% uncertainty range for the predicted mean. It is not a range for one outcome.",
      read: () => Number.NaN,
      show: (_, side) => ends(side),
    },
  ], null, adds ? { mark: "−", text: (b, a) => (Number.isFinite(b - a) ? plus(b - a) : "") } : undefined);
}

// A row's height, the distance between its lines, and the room right of the plot, in pixels.
const ROW = 42;
const LINE = 13;
const FIGURE = 112;
const SHORTEST = 3; // An ellipsis each side of one character.

/**
 * `parts` joined by `joint`, then `tail`, each part cut to the longest length that `fits`. Parts
 * that start alike are cut before the first character that differs, so they never read the same.
 * @param {string[]} parts @param {string} joint @param {string} tail @param {(text: string) => boolean} fits
 */
export function shortened(parts, joint, tail, fits) {
  const longest = Math.max(...parts.map((part) => part.length));
  let differs = 0;
  while (parts.length > 1 && differs < longest && parts.every((part) => part[differs] === parts[0][differs])) differs += 1;
  /** @param {number} most */
  const at = (most) => {
    const from = differs < most - 1 ? 0 : Math.min(differs, longest - most + 1);
    return parts.map((part) => {
      if (part.length <= most) return part;
      const [rest, room] = from > 0 ? [part.slice(from), most - 1] : [part, most];
      return `${from > 0 ? "…" : ""}${rest.length > room ? `${rest.slice(0, room - 1)}…` : rest}`;
    }).join(joint) + tail;
  };
  if (fits(at(longest))) return at(longest);
  let [low, high] = [SHORTEST, longest - 1];
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (fits(at(middle))) low = middle;
    else high = middle - 1;
  }
  return at(low);
}

/**
 * Render the waterfall SVG `width` px wide.
 * @param {SVGSVGElement} svg @param {ReturnType<typeof waterfallModel>} model @param {number} width
 */
export function drawWaterfall(svg, model, width) {
  const left = Math.min(230, Math.round(width * 0.3));
  const right = width - FIGURE;
  const { low, high, marks } = model.axis;
  /** @param {number} at */
  const x = (at) => left + ((at - low) / (high - low)) * (right - left);
  /** @param {number} row */
  const y = (row) => 34 + ROW * (row + 0.5);
  const last = model.rows.length + 1;
  const foot = y(last) + ROW / 2;
  const next = el("svg", {});
  /** @param {Element} into @param {string} tag @param {Record<string, string | number>} attrs @param {string} [content] */
  const add = (into, tag, attrs, content) => {
    const node = into.appendChild(el(tag, attrs));
    if (content !== undefined) node.textContent = content;
    return node;
  };
  /** @param {number} height @param {string} said */
  const finish = (height, said) => {
    setAttributes(svg, { viewBox: `0 0 ${width} ${height}`, width, height, "aria-label": said });
    patchChildren(svg, next);
  };
  add(next, "text", { x: 2, y: 16, class: "dist-title" }, `Steps, ${model.title}`);
  if (model.empty !== null) {
    model.empty.split(/(?<=\.) /).forEach((line, k) => add(next, "text", { x: 2, y: 42 + 18 * k, class: "risk-step is-open" }, line));
    finish(80, model.empty);
    return;
  }
  const stripes = add(add(next, "defs", {}), "pattern", {
    id: "risk-stripes", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)",
  });
  add(stripes, "rect", { width: 3, height: 7, class: "risk-stripe" });
  for (const { at, text } of marks) {
    add(next, "line", { x1: x(at), y1: 30, x2: x(at), y2: foot, class: "risk-grid" });
    add(next, "text", { x: x(at), y: foot + 16, class: "dist-muted", "text-anchor": "middle" }, text);
  }
  add(next, "text", { x: right, y: foot + 34, class: "dist-muted", "text-anchor": "end" }, model.rule);

  const probe = /** @type {SVGTextElement} */ (svg.appendChild(el("text", {})));
  /** Whether a text of class `cls` fits left of the plot. @param {string} cls */
  const fits = (cls) => (/** @type {string} */ text) => {
    probe.setAttribute("class", cls);
    probe.textContent = text;
    return probe.getComputedTextLength() <= left - 16;
  };
  /**
   * Place the left label's and the right figure's lines for `row`, the first of each in `cls`.
   * @param {number} row @param {string[]} name @param {number} at @param {string[]} figure @param {string} cls
   */
  const write = (row, name, at, figure, cls) => {
    for (const [place, anchor, lines] of /** @type {const} */ ([[left - 14, "end", name], [x(at) + 9, "start", figure]])) {
      lines.forEach((line, k) => add(next, "text", {
        x: place, y: y(row) + 4 + LINE * (k - (lines.length - 1) / 2), class: k ? "dist-muted" : cls, "text-anchor": anchor,
      }, line));
    }
  };
  // An unsettled step's words take two lines, as they do in the Python picture.
  /** @param {string} text */
  const wrapped = (text) => text.split(/(?<= by) /);
  /** @param {string | null} was */
  const before = (was) => (was === null ? [] : wrapped(`was ${was}`));

  for (const [row, end, at] of /** @type {const} */ ([[0, model.start, model.at[0]], [last, model.end, model.at[last - 1]]])) {
    add(next, "circle", { cx: x(at), cy: y(row), r: 5, class: "risk-point", "data-risk": end.swatch ?? "original" });
    write(row, [end.label], at, [end.values[0].text, ...before(end.values[0].was)], "risk-step is-end");
  }
  model.rows.forEach(({ label, ends, held, detail, pair, steps: [step] }, k) => {
    const [from, to] = [model.at[k], model.at[k + 1]].map(x);
    const row = k + 1;
    add(next, "line", { x1: from, y1: y(k) + (k ? 11 : 5), x2: from, y2: y(row) - 11, class: "risk-axis" });
    const box = { x: Math.min(from, to), y: y(row) - 11, width: Math.max(1, Math.abs(to - from)), height: 22 };
    const look = step.settled ? (model.rises[k] ? "is-rise" : "is-fall") : "is-open";
    const bar = add(next, "rect", { ...box, class: `risk-step-bar ${look}` });
    add(bar, "title", {}, `${label} (${detail}): ${step.text}`);
    if (pair && step.settled) add(next, "rect", { ...box, class: "risk-step-stripes" });
    const cls = `risk-step${step.settled ? "" : " is-open"}`;
    const name = [shortened(label.split(" × "), " × ", "", fits(cls)), shortened(ends, " → ", held, fits("dist-muted"))];
    write(row, name, Math.max(model.at[k], model.at[k + 1]), [...wrapped(step.text), ...before(step.was)], cls);
  });
  probe.remove();
  const end = x(model.at[last - 1]);
  add(next, "line", { x1: end, y1: y(last - 1) + (last > 1 ? 11 : 5), x2: end, y2: y(last) - 5, class: "risk-axis" });

  const said = [model.start, model.end].map(({ label, values }) => `${label} ${values[0].text}`);
  const steps = model.rows.map(({ label, held, steps: [step] }) => `${label} ${step.text}${held}`);
  finish(foot + 42, [said[0], ...steps, said[1]].join("; "));
}
