// @ts-check
/**
 * Explain-tab step table for a SuperLSS row, read from the server's `walks` (`model.explain()`).
 * Steps display as multipliers (`×`) on log, floored-log, logit and inverse-theta links, or added
 * link-scale amounts (`+`/`−`) otherwise; each interaction pair gets its own step after the later
 * of its two inputs. `driversModel` is pure, `renderDrivers` draws the table, and `risk_mean.js`
 * reuses `driversModel` for a SuperGLM waterfall.
 */

import { axisResolution } from "../chart/amount_axis.js";
import { formatAmount } from "../distribution/line.js";
import { fmtSignificant } from "../format.js";

/** @typedef {import('../api/contracts.js').RiskResponse} RiskResponse */
/** @typedef {import('../api/contracts.js').MeanRiskResponse} MeanRiskResponse */
/** @typedef {import('../api/contracts.js').RiskId} RiskId */
/** @typedef {import('../api/contracts.js').RiskProfiles} RiskProfiles */
/** @typedef {{text: string, was: string | null}} DriverValue */
/**
 * One step's link-scale `move`, formatted `text` (empty if unused) and `settled` flag.
 * @typedef {DriverValue & {move: number, settled: boolean}} DriverStep
 */
/** @typedef {{label: string, pair: boolean, ends: string[], held: string, detail: string, steps: DriverStep[]}} DriverRow */
/** @typedef {{label: string, swatch: RiskId | null, values: DriverValue[]}} DriverEnd */
/**
 * @typedef {object} DriversModel
 * @property {string} title
 * @property {RiskId} id
 * @property {string[]} columns  parameters moved by at least one feature
 * @property {DriverEnd} start
 * @property {DriverRow[]} rows
 * @property {DriverEnd} end
 * @property {string | null} empty  note shown when nothing differs from start
 * @property {number[]} reach  step magnitude corresponding to a full bar per parameter
 */

// A bar is full at a quarter up or down, or at the largest step drawn where that is larger:
// a factor of 1.25, or on an added amount a quarter of the parameter's own value.
const MIN_REACH = Math.log(1.25);
const MIN_SHARE = 0.25;

/**
 * A feature's value as the view writes it: a whole number in full, any other in four figures, or
 * as many more as keep its whole part and tell it from `other`.
 * @param {number | string} value @param {number | string} [other]
 */
export function shownValue(value, other = value) {
  if (typeof value !== "number" || typeof other !== "number" || Number.isInteger(value)) return String(value);
  /** @param {number} v */
  const text = (v) => String(Number(v.toPrecision(figures)));
  let figures = Math.max(4, Math.floor(Math.log10(Math.abs(value))) + 1);
  while (value !== other && text(value) === text(other)) figures += 1;
  return text(value);
}

const UNSETTLED = "not settled by the training rows";

/** Format a signed additive step. @param {number} move */
export const plus = (move) => `${move < 0 ? "−" : "+"}${fmtSignificant(Math.abs(move), 3)}`;

const BLANK = "—";

/** @typedef {(RiskResponse | MeanRiskResponse)["parameters"][number]} Parameter */
/** @param {Parameter} parameter */
const isAdditive = (parameter) => parameter.display?.kind === "additive";

/**
 * A walk column's heading: what its figures are the value of, which for a log-normal's CV is
 * sigma, the standard deviation of the log amount its steps multiply.
 * @param {Parameter} parameter
 */
const columnLabel = (parameter) => ("value_label" in parameter ? parameter.value_label : null) ?? parameter.label;

/**
 * Select the walk to `selected` from `start` (the first row always walks from Reference).
 * @template {RiskResponse | MeanRiskResponse} R
 * @param {R} reply @param {RiskId} [selected] @param {RiskProfiles["start"]} [start]
 */
export function chosenWalk(reply, selected, start = "first") {
  /** @type {R["risks"][number][]} */
  const risks = reply.risks;
  const last = risks.find((risk) => risk.id === selected) ?? risks[0];
  const first = start === "first" ? last.walks.first : null;
  const walk = /** @type {NonNullable<R["risks"][number]["walks"]["first"]>} */ (first ?? last.walks.reference);
  return { last, base: first ? risks[0] : null, walk };
}

/**
 * Build the view model for the selected row's walk.
 * @param {RiskResponse | MeanRiskResponse} reply @param {RiskId} [selected]
 * @param {RiskProfiles["start"]} [start]
 * @returns {DriversModel}
 */
export function driversModel(reply, selected, start) {
  const { last, base, walk } = chosenWalk(reply, selected, start);
  // Each parameter keeps its place in the walk's parts; `at` is where the columns read. A
  // SuperGLM's mean has its ends even where the model has no inputs.
  const at = reply.parameters.flatMap((parameter, p) =>
    reply.kind === "mean" || reply.features.some((feature) => parameter.name in feature.terms) ? [p] : []
  );
  const parameters = at.map((p) => reply.parameters[p]);
  const inForce = at.map((p) => walk.edited[p]);
  const original = at.map((p) => walk.fitted[p]);
  /** @param {{id?: RiskId}} risk */
  const letter = (risk) => (risk.id ?? "a").toUpperCase();
  // A higher theta is less overdispersion, so its steps turn over with the 1/theta shown.
  const signs = parameters.map((parameter) => (parameter.display?.kind === "inverse_theta" ? -1 : 1));
  const resolution = "amount_axis" in reply ? axisResolution(reply.amount_axis) : 0;
  /** @param {number} p @param {number | null} value the value shown */
  const figure = (p, value) => {
    if (value === null) return BLANK;
    return parameters[p].role === "average" ? formatAmount(value, reply.amount_unit, resolution) : fmtSignificant(value, 3);
  };
  /** @param {number} p @param {typeof inForce[number]} part @param {number} k */
  const stepText = (p, part, k) => {
    const effect = part.effects[k];
    if (part.moves[k] === null) return "";
    if (!part.settled[k]) return UNSETTLED;
    if (effect === null) return BLANK;
    return isAdditive(parameters[p]) ? plus(effect) : `×${fmtSignificant(effect, 3)}`;
  };
  /** @param {string} text @param {string} was @returns {DriverValue} */
  const moved = (text, was) => ({ text, was: was === text || was === "" || was === BLANK ? null : was });
  /** @param {number} end 0 for the start, -1 for the end */
  const values = (end) => parameters.map((_p, p) =>
    moved(figure(p, inForce[p].amounts.at(end) ?? null), figure(p, original[p].amounts.at(end) ?? null)));

  const rows = walk.steps.map(({ label, column }, k) => {
    const from = (base ? base.values[column ?? ""] : reply.features.find((f) => f.column === column)?.reference) ?? BLANK;
    const to = last.values[column ?? ""];
    const ends = column === null ? ["extra from both"] : [shownValue(from, to), shownValue(to, from)];
    const holding = parameters.filter((_p, p) => inForce[p].held[k] !== "").map(columnLabel);
    const why = [...new Set(inForce.map((part) => part.held[k]).filter(Boolean))].join(" and ");
    const held = holding.length ? ` · held${parameters.length > 1 ? ` in ${holding.join(", ")}` : ""}` : "";
    return {
      label,
      pair: column === null,
      ends,
      held,
      detail: ends.join(" → ") + held + (why && `: ${why}`),
      steps: parameters.map((_p, p) => ({
        move: signs[p] * (inForce[p].moves[k] ?? 0),
        settled: inForce[p].settled[k],
        ...moved(stepText(p, inForce[p], k), stepText(p, original[p], k)),
      })),
    };
  });
  const id = last.id ?? "a";
  const end = { label: letter(last), swatch: id, values: values(-1) };
  const from = base
    ? { label: letter(base), swatch: base.id ?? "a", values: values(0) }
    : { label: "Reference", swatch: null, values: values(0) };
  const edited = [...from.values, ...end.values].some((value) => value.was !== null);
  // A model with no inputs has no value to change, so its two equal ends are drawn.
  const still = !rows.length && !edited && (reply.kind !== "mean" || reply.features.length > 0);
  return {
    title: `${from.label} → ${end.label}`,
    id,
    columns: parameters.map(columnLabel),
    start: from,
    rows,
    end,
    empty: !still ? null : base
      ? `Row ${end.label} has the same values as row ${from.label}. Change a value to see what moves the prediction.`
      : `Row ${end.label} is the reference row. Change a value or add a row to see what moves the prediction.`,
    reach: parameters.map((parameter, p) => {
      const largest = Math.max(0, ...rows.map((row) => Math.abs(row.steps[p].move)));
      if (!isAdditive(parameter)) return Math.max(MIN_REACH, largest);
      const ends = [inForce[p], original[p]].flatMap(({ start: first, moves }) =>
        [first, moves.reduce((/** @type {number} */ sum, move) => sum + (move ?? 0), first)]);
      // A parameter at zero that nothing moves draws no bar; any reach will do.
      return Math.max(MIN_SHARE * Math.max(...ends.map(Math.abs)), largest) || 1;
    }),
  };
}

/**
 * Render `model` as a step table (or empty note) inside `host`.
 * @param {HTMLElement} host @param {DriversModel} model
 */
export function renderDrivers(host, model) {
  const doc = host.ownerDocument;
  /**
   * @template {keyof HTMLElementTagNameMap} K
   * @param {K} tag @param {string} cls @param {string} [text]
   * @returns {HTMLElementTagNameMap[K]}
   */
  const node = (tag, cls, text) => {
    const made = doc.createElement(tag);
    if (cls) made.className = cls;
    if (text !== undefined) made.textContent = text;
    return made;
  };
  /** @param {DriverValue} value */
  const figureCell = (value) => {
    const cell = node("td", "", value.text);
    if (value.was !== null) cell.append(node("span", "risk-drivers-was", `was ${value.was}`));
    return cell;
  };
  /** @param {DriverEnd} end */
  const endRow = (end) => {
    const row = node("tr", "risk-drivers-end");
    const head = node("th", "");
    head.scope = "row";
    if (end.swatch) {
      const swatch = node("i", "risk-swatch");
      swatch.dataset.risk = end.swatch;
      head.append(swatch);
    }
    head.append(end.label);
    row.append(head);
    for (const value of end.values) row.append(node("td", ""), figureCell(value));
    return row;
  };
  /** @param {DriverRow} step */
  const stepRow = (step) => {
    const row = node("tr", "risk-drivers-step");
    const head = node("th", "", step.label);
    head.scope = "row";
    head.append(node("span", "risk-drivers-detail", step.detail));
    row.append(head);
    step.steps.forEach((cell, p) => {
      const bars = node("td", "risk-bar-cell");
      if (cell.text !== "") {
        const track = node("span", "risk-bar-track");
        if (cell.move !== 0) {
          const share = Math.min(1, Math.abs(cell.move) / model.reach[p]) * 50;
          const bar = node("i", `risk-bar ${cell.move < 0 ? "is-down" : "is-up"}${cell.settled ? "" : " is-open"}`);
          bar.dataset.risk = model.id;
          bar.style.left = `${cell.move < 0 ? 50 - share : 50}%`;
          bar.style.width = `${share}%`;
          track.append(bar);
        }
        bars.append(track);
        row.title = `${row.title ? `${row.title}; ` : `${step.label} ${step.detail}: `}${model.columns[p]} ${cell.text}`;
      }
      const figure = figureCell(cell);
      if (!cell.settled) figure.className = "risk-open";
      row.append(bars, figure);
    });
    return row;
  };

  const title = node("h3", "risk-drivers-title", model.title);
  if (model.empty !== null) {
    host.replaceChildren(title, node("p", "risk-drivers-empty", model.empty));
    return;
  }
  const table = node("table", "risk-drivers-table");
  const headRow = node("tr", "");
  headRow.append(node("th", ""));
  for (const column of model.columns) {
    const th = node("th", "", column);
    th.scope = "col";
    th.colSpan = 2;
    headRow.append(th);
  }
  const thead = node("thead", "");
  thead.append(headRow);
  const tbody = node("tbody", "");
  tbody.append(
    endRow(model.start),
    ...model.rows.map(stepRow),
    endRow(model.end)
  );
  table.append(thead, tbody);
  host.replaceChildren(title, table);
}
