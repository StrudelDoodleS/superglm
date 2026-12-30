// @ts-check
// Compare without rule: the dialog that asks Python to refit the model with a picked rule and
// without it (Python's `rule_cost.py`), and shows what the rule changes.

import { fmtCount, fmtFigures, fmtPercent } from "../format.js";
import { defineMachine } from "../state/machine.js";

export const RULE_COST = defineMachine({
  name: "rule comparison",
  initial: "closed",
  moves: {
    closed: { ask: "loading" },
    loading: { answer: "shown", close: "closed" },
    shown: { close: "closed" }
  }
});

/** @typedef {{with_rule:number, without_rule:number, delta:number}} Change */
/**
 * One split's part of the answer; ``max_relative`` is null from a mean of 0.
 * @typedef {{deviance:Change, movement:{max_absolute:number, max_relative:number|null,
 *   affected_exposure:number, total_exposure:number, affected_fraction:number}}} Split
 */
/**
 * @typedef {{available:true, training:Split, validation:Split|null, deviance_label:string, prediction_label?:string,
 *   effective_df:Change, moved:number, note:string}} Comparison
 */
/** @typedef {Comparison|{available?:false, status?:string, error?:string}} Reply */

/**
 * Why the picked rule cannot be compared as the session stands, or null.
 * @param {{pending?:unknown[], terms:Record<string, {edited?:boolean}>}} snapshot
 */
export function costReason(snapshot) {
  if (snapshot.pending?.length) return "Refit the waiting changes before comparing a rule.";
  if (Object.values(snapshot.terms).some(({ edited }) => edited)) return "Undo the hand edits before comparing a rule.";
  return null;
}

/**
 * The dialog's lifecycle. An answer belongs to the opening that asked for it: one that comes after
 * its dialog closed is dropped, even where the same rule was asked for again.
 * @param {(request:object) => Promise<Reply>} read
 * @param {(state:string, reply?:Reply) => void} paint
 */
export function costReader(read, paint) {
  let state = RULE_COST.initial;
  let opening = 0;
  /** @param {typeof RULE_COST.events[number]} event @param {Reply} [reply] */
  function move(event, reply) {
    const next = RULE_COST.next(state, event);
    if (next === null) return false;
    state = next;
    paint(state, reply);
    return true;
  }
  return {
    close: () => { move("close"); },
    /** @param {object} request */
    async ask(request) {
      if (!move("ask")) return;
      const own = ++opening;
      const reply = await read({ ...request, request_sequence: own })
        .catch((error) => ({ error: error instanceof Error ? error.message : String(error) }));
      if (own === opening) move("answer", reply);
    }
  };
}

const figures = (/** @type {number} */ value) => fmtFigures(value, 6);

/**
 * A row of the first table: each side's value and, signed, the change.
 * @param {string} name @param {Change} change
 */
const changeRow = (name, { with_rule, without_rule, delta }) =>
  [name, figures(with_rule), figures(without_rule), `${delta > 0 ? "+" : ""}${figures(delta)}`];

/** @param {string} name @param {Split["movement"]} movement */
const movementRow = (name, movement) => [
  name, figures(movement.max_absolute),
  movement.max_relative === null ? "from 0" : fmtPercent(movement.max_relative),
  `${fmtCount(movement.affected_exposure)} of ${fmtCount(movement.total_exposure)} (${fmtPercent(movement.affected_fraction)})`
];

/** @param {HTMLElement} body @param {string[]} head @param {string[][]} rows */
function table(body, head, rows) {
  const node = document.createElement("table");
  for (const [i, row] of [head, ...rows].entries()) {
    const line = document.createElement("tr");
    line.append(...row.map((value, j) => {
      const cell = document.createElement(i && j ? "td" : "th");
      cell.textContent = value;
      return cell;
    }));
    node.append(line);
  }
  body.append(node);
}

/** Fill the dialog with an answer, or with why there is none. @param {HTMLElement} body @param {Reply} reply */
export function showCost(body, reply) {
  body.replaceChildren();
  if (!reply.available) {
    body.textContent = reply.error ?? "The model changed while the rule was compared. Pick the rule again.";
    return;
  }
  /** @type {[string, Split][]} */
  const splits = [["Training", reply.training]];
  if (reply.validation) splits.push(["Validation", reply.validation]);
  table(body, ["Fit", "With rule", "Without rule", "Change"], [
    ...splits.map(([name, { deviance }]) => changeRow(`${name} ${reply.deviance_label.toLowerCase()}`, deviance)),
    changeRow("Effective degrees of freedom", reply.effective_df)
  ]);
  table(body, [reply.prediction_label ?? "Predicted mean", "Largest move", "Largest % move", `Weight moving over ${fmtPercent(reply.moved)}`],
    splits.map(([name, { movement }]) => movementRow(name, movement)));
  const note = document.createElement("p");
  note.textContent = `${reply.validation ? "" : "No validation data was given. "}${reply.note}`;
  body.append(note);
}
