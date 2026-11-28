// @ts-nocheck

import { readFileSync } from "node:fs";

import { CHECK_REPORTS } from "../../src/superglm/editor/app/api/contracts.js";
import { graphPayload } from "./graph_payloads.js";

/**
 * Each check's /report payload for a calm fit and a wrong one, as Python wrote them; a check the
 * stored fixture does not yet hold takes the hand-made payload of its set (graph_payloads.js).
 */
export const CHECK_FIXTURE = (() => {
  const stored = JSON.parse(readFileSync(new URL("./fixtures/assess_checks.json", import.meta.url)));
  for (const [name, reports] of Object.entries(stored)) {
    for (const report of CHECK_REPORTS) reports[report] ??= graphPayload(report, name);
  }
  return stored;
})();

/** `evidence` with every check current on its payload in `reports`, the rest as it was. */
export function withCurrentChecks(evidence, reports) {
  const checks = Object.fromEntries(CHECK_REPORTS.map((name) =>
    [name, { ...evidence[name], status: "current", payload: reports[name] }]));
  return { ...evidence, ...checks };
}
