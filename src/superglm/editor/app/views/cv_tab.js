// @ts-check

import { isAdditive, noEffect } from "../chart/display.js";
import { escapeHTML, fmt, fmtAdded } from "../format.js";

/** @typedef {import('../api/contracts.js').CVReportPayload} CVReportPayload */
/** @typedef {import('../api/contracts.js').CVResultPayload} CVResultPayload */
/** @typedef {import('../api/contracts.js').CVFoldRow} CVFoldRow */
/** @typedef {import('../api/contracts.js').CVTermItem} CVTermItem */
/** @typedef {import('../api/contracts.js').CVFoldCurve} CVFoldCurve */
/** @typedef {import('../api/contracts.js').JobKind} JobKind */
/** @typedef {import('../api/contracts.js').JobStatus} JobStatus */
/**
 * @typedef {object} JobClient
 * @property {(kind:JobKind)=>Promise<unknown>} jobStart
 * @property {(jobId:string, wait?:boolean)=>Promise<unknown>} jobStatus
 * @property {(jobId:string)=>Promise<unknown>} jobCancel
 */
/**
 * @typedef {object} CVTabState
 * @property {string} term the term whose chart is shown
 * @property {string} query the term search
 * @property {Record<JobKind, JobStatus|null>} jobs the newest status of each job
 * @property {Record<JobKind, string>} errors a refused job request's message
 */

/** @type {readonly JobKind[]} */
export const JOB_KINDS = Object.freeze(["cv", "final_fit"]);
const POLL_MS = 250;
const CHART = Object.freeze({ width: 760, height: 320, left: 56, right: 18, top: 30, bottom: 66 });
const JOB_NAMES = Object.freeze({ cv: "Run CV", final_fit: "Final fit" });
const RUN_CV_HELP = "Refit the current structure on each stored fold, put your hand edits back "
  + "exactly as set, and score the held-out rows.";
const FINAL_FIT_HELP = "Refit the current structure on train and validation rows and put your "
  + "hand edits back.";
const FINAL_FIT_EXPORT = " Export offers the result as Final fit model.";

/**
 * The Final fit button's tooltip: the test split is mentioned only where there is one.
 * @param {{has_test_split?: boolean}} finalFit
 */
export function finalFitHelp(finalFit) {
  return FINAL_FIT_HELP + (finalFit.has_test_split ? " The test split stays held out." : "") + FINAL_FIT_EXPORT;
}
const ICONS = Object.freeze({
  cv: '<svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true">'
    + '<path d="m12 3 9 5-9 5-9-5z"></path><path d="m3 13 9 5 9-5"></path></svg>',
  final_fit: '<svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true">'
    + '<path d="M20 11a8 8 0 1 0-2.3 5.7"></path><path d="M20 4v7h-7"></path></svg>'
});

/** @param {unknown} value @returns {value is number} */
function isNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

// Four decimals on a score near one; two once it runs to hundreds, like a CRPS in money.
/** @param {unknown} value */
function metricText(value) {
  if (!isNumber(value)) return "--";
  return value.toFixed(Math.abs(value) >= 100 ? 2 : 4);
}

/**
 * A spread at the precision of the mean beside it, so the pair reads alike and is
 * as wide as its mean: 1011.93 ± 54.92, not 1011.93 ± 54.9171.
 * @param {unknown} mean @param {unknown} spread
 */
function spreadText(mean, spread) {
  return isNumber(spread) ? spread.toFixed(isNumber(mean) && Math.abs(mean) >= 100 ? 2 : 4) : "--";
}

/** @param {unknown} mean @param {unknown} spread */
export function meanSpreadText(mean, spread) {
  return `${metricText(mean)} ± ${spreadText(mean, spread)}`;
}

/** @param {unknown} value */
function countText(value) {
  return isNumber(value) ? value.toLocaleString("en-US") : "--";
}

/** @param {unknown} value @param {number} digits */
function fixedText(value, digits) {
  return isNumber(value) ? value.toFixed(digits) : "--";
}

/** @param {number} value */
function px(value) {
  return value.toFixed(1);
}

/** The folds with a palette of their own; later folds take the trace colours. */
const FOLD_SLOTS = 5;
/** Past this many folds the table's picture of them stops being readable. */
const MAX_HELD_CELLS = 12;

/** @param {number} fold the fold's 0-based number */
export function foldColour(fold) {
  return fold < FOLD_SLOTS ? `var(--fold-${fold})` : `var(--trace-${fold % 10})`;
}

/**
 * The fold's edge, a darker shade of its colour that keeps a pastel mark
 * readable on the chart's ground.
 * @param {number} fold the fold's 0-based number
 */
function foldEdge(fold) {
  return fold < FOLD_SLOTS ? `var(--fold-edge-${fold})` : foldColour(fold);
}

/** @param {number} fold the fold's 0-based number */
function foldMarkStyle(fold) {
  return `fill: ${foldColour(fold)}; stroke: ${foldEdge(fold)}`;
}

/** @param {number} fold the fold's 0-based number */
function foldSwatchStyle(fold) {
  return `background: ${foldColour(fold)}; box-shadow: inset 0 0 0 1px ${foldEdge(fold)}`;
}

/**
 * A fold curve's own number, 0-based. It picks the fold's colour and its
 * place within a level, so both stay fixed when another fold is missing.
 * @param {{fold?:number}} fold @param {number} index its position in the list
 */
function foldNumber(fold, index) {
  return Number.isInteger(fold.fold) ? /** @type {number} */ (fold.fold) : index;
}

/** @param {unknown} seconds */
export function clockText(seconds) {
  if (!isNumber(seconds)) return "";
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

/**
 * How far a Run CV has got: the folds finished, and how many there are.
 * @param {JobStatus|null|undefined} job
 */
export function foldProgress(job) {
  const progress = job?.progress ?? [];
  const done = progress.filter((entry) => entry.phase === "fold_done");
  const counted = progress.filter((entry) => entry.phase === "fold" || entry.phase === "fold_done");
  return { done, nFolds: /** @type {number} */ (counted[counted.length - 1]?.n_folds ?? 0) };
}

/**
 * A running Run CV as a result: the scores of the folds finished so far.
 * Null when there is no such run, or it has not reached its first fold.
 * @param {CVReportPayload} payload @param {JobStatus|null|undefined} job
 * @returns {CVResultPayload|null}
 */
export function liveRun(payload, job) {
  if (job?.kind !== "cv" || job.status !== "running") return null;
  const { done, nFolds } = foldProgress(job);
  if (!nFolds) return null;
  /** @type {Record<string, number>} */
  const mean = {};
  /** @type {Record<string, number>} */
  const std = {};
  const rows = done.map((entry) => /** @type {CVFoldRow} */ (/** @type {unknown} */ ({ ...entry, fold: Number(entry.fold) - 1 })));
  for (const { name } of payload.metrics) {
    const values = rows.map((row) => row.scores[name]).filter(isNumber);
    if (!values.length) continue;
    const centre = values.reduce((sum, value) => sum + value, 0) / values.length;
    mean[name] = centre;
    if (values.length > 1) {
      std[name] = Math.sqrt(values.reduce((sum, value) => sum + (value - centre) ** 2, 0) / values.length);
    }
  }
  return {
    label: "Current model",
    origin: "run",
    model_revision: null,
    stale: false,
    live: true,
    n_folds: nFolds,
    held_out: payload.results.some((result) => result.held_out),
    folds: rows,
    mean,
    std,
    pooled: {},
  };
}

/**
 * The results the tab draws: while Run CV runs, its folds so far take the
 * place of the last run's.
 * @param {CVReportPayload} payload @param {JobStatus|null|undefined} job
 * @returns {CVResultPayload[]}
 */
function shownResults(payload, job) {
  const live = liveRun(payload, job);
  return live ? [...payload.results.filter((result) => result.origin !== "run"), live] : payload.results;
}

/** @param {string} value @returns {JobKind} */
function jobKind(value) {
  return value === "final_fit" ? "final_fit" : "cv";
}

/**
 * The header's source line: folds, splitter, rows and where the result came from.
 * @param {CVReportPayload} payload
 */
export function cvSourceLine(payload) {
  const { header } = payload;
  if (!header.supplied) return "No cross-validation result supplied";
  const parts = [`${header.n_folds} folds`];
  if (header.splitter) parts.push(header.splitter);
  if (header.n_rows !== null) parts.push(`${countText(header.n_rows)} rows`);
  parts.push("from the result you supplied");
  return parts.join(" · ");
}

/**
 * Terms whose name contains ``query``, ignoring case, in the server's
 * order: grouped by predictor, least stable first within each.
 * @param {CVTermItem[]} terms @param {string} query
 */
export function filterTerms(terms, query) {
  // The same text the term list shows and highlights.
  const needle = query.trim().toLowerCase();
  return needle ? terms.filter((term) => termLabel(term).toLowerCase().includes(needle)) : terms;
}

/**
 * The lowest and highest fold value at each point; null where no fold has one.
 * @param {{fit:number[], folds:Array<{values:Array<number|null>}>}} term
 * @returns {{lo:Array<number|null>, hi:Array<number|null>}}
 */
export function foldEnvelope(term) {
  /** @param {number} index */
  const column = (index) => term.folds.map((fold) => fold.values[index]).filter(isNumber);
  const columns = term.fit.map((_value, index) => column(index));
  return {
    lo: columns.map((values) => (values.length ? Math.min(...values) : null)),
    hi: columns.map((values) => (values.length ? Math.max(...values) : null))
  };
}

/**
 * Round tick values covering [lo, hi], about ``target`` of them.
 * @param {number} lo @param {number} hi @param {number} [target]
 * @returns {number[]}
 */
export function niceTicks(lo, hi, target = 5) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / target;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((multiple) => multiple * power)
    .find((candidate) => candidate >= raw) ?? 10 * power;
  const first = Math.ceil(lo / step) * step;
  const count = Math.floor((hi - first) / step + 1e-9) + 1;
  return Array.from({ length: count }, (_unused, index) =>
    Number((first + index * step).toPrecision(12)));
}

/**
 * The newer of two statuses for one job kind: a later job wins, and for the
 * same job a finished status or one with more progress.
 * @param {JobStatus|null} known @param {JobStatus|null} reported
 * @returns {JobStatus|null}
 */
export function newerJob(known, reported) {
  if (!reported) return known;
  if (!known) return reported;
  const order = (/** @type {JobStatus} */ job) => Number(job.job_id.split("-").pop());
  if (order(reported) !== order(known)) return order(reported) > order(known) ? reported : known;
  if (known.status !== "running") return known;
  if (reported.status !== "running") return reported;
  return reported.progress.length >= known.progress.length ? reported : known;
}

/**
 * One line on what a job is doing, or how it ended.
 * @param {JobKind} kind @param {JobStatus|null} job
 */
export function jobLine(kind, job) {
  if (!job) return "";
  const name = JOB_NAMES[kind];
  if (job.status === "cancelled") return `${name} was cancelled. Nothing was kept.`;
  if (job.status === "failed") return `${name} failed: ${job.error || "internal editor error"}`;
  if (job.status === "done") {
    return kind === "final_fit"
      ? `Final fit finished on ${countText(job.result?.n_rows)} rows. Export offers it as Final fit model.`
      : "Run CV finished. Its folds are shown beside the supplied ones.";
  }
  if (job.cancel_requested) return `${name}: cancelling after this step…`;
  const last = job.progress[job.progress.length - 1];
  if (last?.phase === "fold") return `${name}: fold ${last.fold} of ${last.n_folds}…`;
  if (last?.phase === "fold_done") return `${name}: fold ${last.fold} of ${last.n_folds} finished…`;
  if (last?.phase === "fitting") return `${name}: fitting ${countText(last.n_rows)} rows…`;
  if (last?.phase === "carrying") return `${name}: putting the hand edits back…`;
  if (last?.phase === "curves") return `${name}: reading the fold curves…`;
  return `${name}: starting…`;
}

/** @param {string} text @param {string} tone */
function chip(text, tone) {
  return `<span class="cv-chip" data-tone="${tone}">${escapeHTML(text)}</span>`;
}

/**
 * Render a CV toolbar button; Final fit sets `data-refits` so a splice hides it and keeps Run CV.
 * @param {JobKind} kind @param {string} label @param {boolean} enabled
 * @param {string} help @param {boolean} primary
 */
function actionButton(kind, label, enabled, help, primary) {
  return `<button type="button" class="cv-action${primary ? " is-primary" : ""}"
    data-cv-start="${kind}" ${enabled ? "" : "disabled"}${kind === "final_fit" ? " data-refits" : ""}
    data-popover-title="${escapeHTML(label)}" data-popover-body="${escapeHTML(help)}">
    ${ICONS[kind]}<span>${escapeHTML(label)}</span></button>`;
}

/** @param {JobKind} kind @param {CVTabState} state */
function jobRow(kind, state) {
  const job = state.jobs[kind];
  const error = state.errors[kind];
  if (error) return `<p class="cv-job" data-cv-job="${kind}" data-status="failed">${escapeHTML(error)}</p>`;
  if (!job) return "";
  const cancel = job.status === "running" && !job.cancel_requested
    ? ` <button type="button" class="cv-cancel" data-cv-cancel="${kind}">Cancel</button>`
    : "";
  return `<p class="cv-job" data-cv-job="${kind}" data-status="${job.status}">`
    + `${escapeHTML(jobLine(kind, job))}${cancel}</p>`;
}

/**
 * The header row: what is waiting or stale, the two job buttons, why a
 * button is disabled, and each job's progress.
 * @param {CVReportPayload} payload @param {CVTabState} state
 */
export function toolbarMarkup(payload, state) {
  const chips = [];
  if (payload.pending) {
    chips.push(chip(`${payload.pending} ${payload.pending === 1 ? "change" : "changes"} waiting for refit`, "waiting"));
  }
  // Folds that describe the model in force answer for it: only when none do is the tab out of date.
  if (payload.results.length > 0 && payload.results.every((result) => result.stale)) {
    chips.push(chip("The model has changed since these folds were fitted", "stale"));
  }
  if (payload.final_fit.done && payload.final_fit.stale) {
    chips.push(chip("The final fit is from an earlier version of the model", "stale"));
  }
  if (payload.run_cv.note) chips.push(chip(payload.run_cv.note, "note"));
  const runEnabled = payload.run_cv.available && state.jobs.cv?.status !== "running";
  const finalEnabled = payload.final_fit.available && state.jobs.final_fit?.status !== "running";
  const reasons = [
    payload.header.supplied ? payload.run_cv.reason : null,
    payload.final_fit.reason,
    payload.final_fit.note
  ].filter((reason) => reason);
  return `
    <section class="cv-toolbar" data-cv-toolbar>
      <div class="cv-chips">${chips.join("")}</div>
      <div class="cv-actions">
        ${actionButton("final_fit", "Final fit on all rows", finalEnabled, payload.final_fit.reason || finalFitHelp(payload.final_fit), false)}
        ${actionButton("cv", "Run CV on current model", runEnabled, payload.run_cv.reason || RUN_CV_HELP, true)}
      </div>
      ${reasons.map((reason) => `<p class="cv-reason">${escapeHTML(reason)}</p>`).join("")}
      <div class="cv-jobs" aria-live="polite">${JOB_KINDS.map((kind) => jobRow(kind, state)).join("")}</div>
    </section>`;
}

/** @param {string} title @param {string} hint */
function sectionHead(title, hint) {
  return `<div class="cv-section-head"><h3>${escapeHTML(title)}</h3>`
    + `<span class="cv-hint">${escapeHTML(hint)}</span></div>`;
}

// Folds crowd into a few pixels of their strip when the card's common scale
// is over 1/READABLE_SHARE times wider than they spread: one supplied fold's
// deviance a million times the rest does that to every other row.
const READABLE_SHARE = 0.05;

// The unit roundoff of a float64: the relative error of one rounding.
const UNIT_ROUNDOFF = 2 ** -53;

/**
 * The strip every row of a card is drawn on: one scale, so the rows compare
 * at a glance. A far-off fold would stretch it until the others sit on one
 * pixel, so it is pinned at the strip's end instead (``off``). Each row's
 * core, the half of its folds nearest the median of all the folds, stays on
 * the strip, with the folds beside the cores while the cores keep at least
 * READABLE_SHARE of it; the folds beyond are far off, however far the other
 * far-off folds are. A steadier row beside a spread one pins nothing, which
 * shows it is steadier. Pinned marks have the strip's ends to themselves:
 * the kept folds then lie a mark's width inside them. Folds that differ by
 * rounding alone sit mid-strip, and every position is held on the strip.
 *
 * When a score is beyond 2^1021 in size, every score is first scaled by 1/4,
 * a power of two, so that no difference, sum or span below overflows. That
 * is exact for every score of at least 2^-1020 in size; smaller ones can
 * round together. With no score that large, every score, subnormal ones
 * included, is left exactly as it is.
 * @param {number[][]} rows each row's finite values
 * @returns {{pinned: boolean, x: (value:number) => number, off: (value:number) => boolean}}
 */
export function foldStrip(rows) {
  const k = Math.max(0, ...rows.flat().map(Math.abs)) > 2 ** 1021 ? 0.25 : 1;
  const scaled = rows.map((values) => values.map((value) => value * k));
  const all = scaled.flat().sort((a, b) => a - b);
  const kept = withoutFarOff(all, scaled);
  const pinned = kept.length < all.length;
  const [lo, hi] = [kept[0], kept[kept.length - 1]];
  const inner = stripScale(kept, pinned ? [22, 198] : [10, 210]);
  const off = (/** @type {number} */ value) => pinned && (value * k < lo || value * k > hi);
  return {
    pinned,
    off,
    x: (value) => (!off(value) ? inner(value * k) : value * k < lo ? 10 : 210)
  };
}

/**
 * ``sorted``, every row's folds together, without the far-off ones: the
 * cores, widened through the folds beside them, the nearer first, while the
 * cores keep READABLE_SHARE of the span.
 * @param {number[]} sorted ascending @param {number[][]} rows
 * @returns {number[]}
 */
function withoutFarOff(sorted, rows) {
  const centre = median(sorted);
  const cores = rows.flatMap((values) => core(values, centre));
  if (!cores.length || !spreads(sorted)) return sorted;
  let lo = sorted.indexOf(Math.min(...cores));
  let hi = sorted.lastIndexOf(Math.max(...cores));
  const coreSpan = sorted[hi] - sorted[lo];
  for (;;) {
    const below = lo > 0 ? sorted[hi] - sorted[lo - 1] : Number.POSITIVE_INFINITY;
    const above = hi < sorted.length - 1 ? sorted[hi + 1] - sorted[lo] : Number.POSITIVE_INFINITY;
    if (!(Math.min(below, above) * READABLE_SHARE < coreSpan)) break;
    if (below <= above) lo -= 1;
    else hi += 1;
  }
  const kept = sorted.slice(lo, hi + 1);
  return spreads(kept) ? kept : sorted;
}

/**
 * The half of ``values`` nearest ``centre`` (the larger half of an odd
 * count): what is left when up to half of them are far off. Ties go to the
 * smaller value, so the core is the same whatever the fold order.
 * @param {number[]} values @param {number} centre
 * @returns {number[]}
 */
function core(values, centre) {
  return values
    .map((value) => ({ value, distance: Math.abs(value - centre) }))
    .sort((a, b) => a.distance - b.distance || a.value - b.value)
    .slice(0, Math.ceil(values.length / 2))
    .map(({ value }) => value);
}

/** Whether ``values`` spread wider than ``n`` roundings of their largest magnitude. @param {number[]} values */
function spreads(values) {
  return range(values) > values.length * UNIT_ROUNDOFF * Math.max(0, ...values.map(Math.abs));
}

/** @param {number[]} values */
function range(values) {
  return values.length ? Math.max(...values) - Math.min(...values) : 0;
}

/**
 * ``values`` onto ``[from, to]`` of the strip, held there. Values that
 * spread no wider than their rounding sit mid-strip.
 * @param {number[]} values @param {[number, number]} ends
 * @returns {(value:number) => number}
 */
function stripScale(values, [from, to]) {
  if (!spreads(values)) return () => (from + to) / 2;
  const lo = Math.min(...values);
  const span = Math.max(...values) - lo;
  return (value) => Math.min(to, Math.max(from, from + ((value - lo) / span) * (to - from)));
}

/** @param {number[]} values */
function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length / 2;
  if (!sorted.length) return 0;
  return sorted.length % 2 ? sorted[Math.floor(middle)] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/** @param {{lower_is_better:boolean|null}} metric */
function betterDirection(metric) {
  if (metric.lower_is_better === null) return "closer to 1";
  return metric.lower_is_better ? "lower" : "higher";
}

/**
 * @param {{name:string, label:string, lower_is_better:boolean|null}} metric
 * @param {CVResultPayload[]} results
 */
function metricCard(metric, results) {
  const strip = foldStrip(results.map((result) =>
    result.folds.map((fold) => fold.scores[metric.name]).filter(isNumber)));
  const { x, off } = strip;
  const rows = results.map((result) => {
    const mean = result.mean[metric.name];
    const pooled = result.pooled[metric.name];
    // Far-off folds at one end share one ring, whose tooltip names each.
    /** @type {Map<number, {number:number, value:number}[]>} */
    const pinnedAt = new Map();
    const dots = result.folds.map((fold, index) => {
      const value = fold.scores[metric.name];
      const number = foldNumber(fold, index);
      if (!isNumber(value)) return "";
      if (off(value)) {
        const end = x(value);
        pinnedAt.set(end, [...(pinnedAt.get(end) || []), { number, value }]);
        return "";
      }
      return `<circle cx="${px(x(value))}" cy="12" r="4.5" class="cv-card-dot"`
        + ` style="${foldMarkStyle(number)}">`
        + `<title>Fold ${number + 1}: ${metricText(value)}</title></circle>`;
    }).join("") + [...pinnedAt].map(([end, folds]) => {
      const names = folds.map(({ number, value }) => `Fold ${number + 1}: ${metricText(value)}`);
      return `<circle cx="${px(end)}" cy="12" r="4.5" class="cv-card-dot is-off"`
        + ` style="${foldMarkStyle(folds[0].number)}">`
        + `<title>${names.join("; ")}, off the strip</title></circle>`;
    }).join("");
    // An equal-weight mean lies among its folds; holding it there removes only
    // its rounding, which could otherwise carry it past the kept folds.
    const values = result.folds.map((fold) => fold.scores[metric.name]).filter(isNumber);
    const held = isNumber(mean) && values.length
      ? Math.min(Math.max(...values), Math.max(Math.min(...values), mean))
      : mean;
    const meanOff = isNumber(held) && off(held);
    const meanTick = isNumber(held)
      ? `<path class="cv-mean${meanOff ? " is-off" : ""}" d="M${px(x(held))},3 V21">`
        + `<title>Mean: ${metricText(mean)}${meanOff ? ", off the strip" : ""}</title></path>`
      : "";
    const pooledText = isNumber(pooled) ? ` · pooled ${metricText(pooled)}` : "";
    const named = result.stale ? `${result.label}, earlier model` : result.label;
    // A fold whose held-out rows have no quote has no score: the mean and pooled score are
    // those of the folds scored, so the label counts them.
    const refused = result.folds.some((fold) => fold.score_refused);
    const label = result.live
      ? `${named}, ${result.folds.length} of ${result.n_folds}`
      : refused ? `${named}, ${values.length} of ${result.folds.length} folds scored` : named;
    return `<div class="cv-card-row" data-origin="${result.origin}"${result.live ? " data-live" : ""}>
      <div class="cv-card-value"><span class="cv-card-label">${escapeHTML(label)}</span>
        <strong>${metricText(mean)}</strong>
        <span class="cv-card-spread">± ${spreadText(mean, result.std[metric.name])}${pooledText}</span></div>
      <svg class="cv-strip" viewBox="0 0 220 24" role="img"
        aria-label="${escapeHTML(`${metric.label} by fold, ${result.label}`)}">
        <path class="cv-strip-axis" d="M10,12 H210"></path>${meanTick}${dots}</svg>
    </div>`;
  }).join("");
  const pinned = strip.pinned ? " · far-off folds at the strip's ends" : "";
  return `<div class="cv-card"><div class="cv-card-title">${escapeHTML(metric.label)}
    <span>· ${betterDirection(metric)} is better${pinned}</span></div>${rows}</div>`;
}

/**
 * One card per metric: mean ± sd and pooled for each run, one dot per fold.
 * @param {CVReportPayload} payload @param {JobStatus|null} [job] a Run CV, to draw its folds so far
 */
export function performanceMarkup(payload, job = null) {
  const head = sectionHead("Performance across folds", "each dot is a fold; the bar is the mean");
  const results = shownResults(payload, job);
  if (!results.length) {
    return `<section class="report-section" data-cv-performance>${head}<div class="report-note">${escapeHTML(payload.note)}</div></section>`;
  }
  const cards = payload.metrics.map((metric) => metricCard(metric, results)).join("");
  return `<section class="report-section cv-performance" data-cv-performance>${head}<div class="cv-cards">${cards}</div></section>`;
}

/**
 * A fold as the whole book in pieces: the piece it holds out in its colour,
 * the rest in grey. They pulse while the fold is fitting, since how long a
 * fit will take is not known in advance.
 * @param {number} count @param {number} fold @param {"done"|"now"|"waiting"} stage
 */
function heldOutCells(count, fold, stage) {
  const cells = Array.from({ length: count }, (_, index) => (index === fold
    ? `<i class="is-out" style="${foldSwatchStyle(fold)}"></i>`
    : "<i></i>")).join("");
  return `<span class="cv-held" data-stage="${stage}" style="grid-template-columns: repeat(${count}, var(--cv-held-cell))">${cells}</span>`;
}

/**
 * A fold's score cell: -- where it has none, saying why when its held-out
 * rows have no quote.
 * @param {CVFoldRow} fold @param {string} name
 */
function scoreCell(fold, name) {
  const value = fold.scores[name];
  if (isNumber(value) || !fold.score_refused) return `<td>${metricText(value)}</td>`;
  return `<td data-popover-title="No score" data-popover-body="${escapeHTML(fold.score_refused)}">--</td>`;
}

/**
 * The latest run's folds: rows, scores, EDF, fit time and convergence. A
 * score a fold could not compute reads as --. While Run CV runs, the folds to
 * come have a row each, and the one fitting shows its time so far.
 * @param {CVReportPayload} payload @param {JobStatus|null} [job] a Run CV, to draw its folds so far
 */
export function foldTableMarkup(payload, job = null) {
  const results = shownResults(payload, job);
  const result = results[results.length - 1];
  if (!result) return "";
  const names = payload.metrics.map((metric) => metric.name);
  const count = result.n_folds ?? result.folds.length;
  const picture = Boolean(result.held_out) && count <= MAX_HELD_CELLS;
  const rounds = results.some((run) => run.folds.some((fold) => isNumber(fold.n_reml_iter)));
  const heldCell = (/** @type {number} */ fold, /** @type {"done"|"now"|"waiting"} */ stage) =>
    (picture ? `<td class="cv-held-col">${heldOutCells(count, fold, stage)}</td>` : "");
  // Failed folds have no round count, so take the middle of the folds that have one.
  const counted = result.folds.map((fold) => fold.n_reml_iter).filter(isNumber).sort((a, b) => a - b);
  const middle = counted[Math.floor(counted.length / 2)] ?? 0;
  const roundsCell = (/** @type {unknown} */ value, /** @type {number|null} */ fold = null) => {
    if (!rounds) return "";
    const slow = fold !== null && !result.live && result.folds.length >= 3 && isNumber(value) && value >= 10 && value >= 2 * middle;
    if (!slow) return `<td>${fixedText(value, 0)}</td>`;
    return `<td><button type="button" class="cv-rounds-mark" data-diagnose-open="fold-${fold + 1}"
      data-popover-title="Slow fold" data-popover-body="This fold's search took at least ten rounds, and at least twice the rounds of the middle fold. Open it in Smoothing search.">${fixedText(value, 0)}</button></td>`;
  };
  const finished = result.folds.map((fold, index) => `<tr>
      <td><span class="cv-fold-swatch" style="${foldSwatchStyle(foldNumber(fold, index))}"></span>Fold ${fold.fold + 1}</td>
      ${heldCell(foldNumber(fold, index), "done")}
      <td>${countText(fold.n_train)}</td><td>${countText(fold.n_test)}</td>
      ${names.map((name) => scoreCell(fold, name)).join("")}
      <td>${fixedText(fold.effective_df, 1)}</td>
      ${roundsCell(fold.n_reml_iter, fold.fold)}
      <td>${isNumber(fold.fit_time_s) ? `${fold.fit_time_s.toFixed(2)} s` : "--"}</td>
      <td data-converged="${fold.converged}">${fold.converged ? "yes" : "no"}</td>
    </tr>`);
  const spent = result.folds.reduce((sum, fold) => sum + (isNumber(fold.fit_time_s) ? fold.fit_time_s : 0), 0);
  const blanks = names.map(() => "<td>--</td>").join("");
  const pending = result.live
    ? Array.from({ length: count - result.folds.length }, (_, offset) => {
      const fold = result.folds.length + offset;
      const stage = offset === 0 ? "now" : "waiting";
      const soFar = offset === 0 && isNumber(job?.elapsed_s) ? `${Math.max(0, Math.floor(job.elapsed_s - spent))} s` : "--";
      return `<tr data-stage="${stage}">
      <td><span class="cv-fold-swatch" style="${foldSwatchStyle(fold)}"></span>Fold ${fold + 1}</td>
      ${heldCell(fold, stage)}
      <td>--</td><td>--</td>${blanks}<td>--</td>${roundsCell(null)}<td>${soFar}</td><td>--</td>
    </tr>`;
    })
    : [];
  const rows = [...finished, ...pending].join("");
  const summary = names.map((name) =>
    `<td>${meanSpreadText(result.mean[name], result.std[name])}</td>`).join("");
  const hint = picture ? `${result.label}. Each fold fits on the grey pieces and scores its coloured one.` : result.label;
  return `<section class="report-section" data-cv-folds>
    ${sectionHead("Folds", hint)}
    <table class="report-table cv-fold-table" aria-label="Fold scores">
      <thead><tr><th>Fold</th>${picture ? '<th class="cv-held-col">Held out</th>' : ""}<th>Train rows</th><th>Test rows</th>
        ${payload.metrics.map((metric) => `<th>${escapeHTML(metric.short)}</th>`).join("")}
        <th>EDF</th>${rounds ? '<th data-popover-title="Rounds" data-popover-body="Rounds of smoothing search the fold took. A fold that took many more than the others took longer to settle on its smoothing.">Rounds</th>' : ""}<th>Fit time</th><th>Converged</th></tr></thead>
      <tbody>${rows}<tr class="cv-mean-row"><td>Mean ± sd</td>${picture ? "<td></td>" : ""}<td></td><td></td>${summary}<td></td>${rounds ? "<td></td>" : ""}<td></td><td></td></tr></tbody>
    </table></section>`;
}

/** @param {{name:string, label?:string}} term */
function termLabel(term) {
  return term.label ?? term.name;
}

/** @param {CVTermItem|undefined} term */
function groupIdentity(term) {
  return term?.group_key ?? term?.group ?? null;
}

/** @param {CVTermItem} term @param {CVTermItem|undefined} previous */
function groupHeading(term, previous) {
  if (!term.group || groupIdentity(term) === groupIdentity(previous)) return "";
  return `<div class="feature-group-title" data-role="${term.role ?? ""}">${escapeHTML(term.group)}</div>`;
}

/** @param {string} name @param {string} query */
function highlighted(name, query) {
  const needle = query.trim().toLowerCase();
  const at = needle ? name.toLowerCase().indexOf(needle) : -1;
  if (at < 0) return escapeHTML(name);
  const end = at + needle.length;
  return `${escapeHTML(name.slice(0, at))}<mark>${escapeHTML(name.slice(at, end))}</mark>${escapeHTML(name.slice(end))}`;
}

// A hand edit Run CV put back on every fold has no fold gap to show.
const HELD = `<span class="cv-term-held" data-popover-title="Hand-edited"
      data-popover-body="The same curve on every fold.">held</span>`;

/**
 * The term list: name, fold gap and min r, each term a button that shows its chart.
 * The server keeps a group's terms together, and a heading starts each group.
 * @param {CVTermItem[]} terms @param {string} current @param {string} query
 */
export function termListMarkup(terms, current, query) {
  if (!terms.length) return '<div class="report-note">No terms match.</div>';
  return terms.map((term, index) => `${groupHeading(term, terms[index - 1])}<button type="button" class="cv-term" data-cv-term="${escapeHTML(term.name)}"
      data-role="${term.role ?? ""}" aria-current="${term.name === current}">
      <span class="cv-term-name" title="${escapeHTML(termLabel(term))}">${highlighted(term.short ?? termLabel(term), query)}</span>
      ${term.held ? HELD : `<span>${fixedText(term.fold_gap, 3)}</span><span>${fixedText(term.min_correlation, 2)}</span>`}</button>`).join("");
}

/**
 * How a term's values print: a curve that adds an amount keeps significant figures below 0.001.
 * @param {CVTermItem} term
 */
function valueFormat(term) {
  return isAdditive(term.display) ? fmtAdded : fmt;
}

/**
 * @param {CVTermItem} term
 * @param {(value:number)=>number} y
 * @param {number[]} ticks
 */
function frameMarkup(term, y, ticks) {
  const { width, left, right } = CHART;
  return ticks.map((tick) => `<line class="cv-grid" x1="${left}" x2="${width - right}"
      y1="${px(y(tick))}" y2="${px(y(tick))}"></line>
    <text class="cv-tick" x="${left - 6}" y="${px(y(tick) + 4)}" text-anchor="end">${escapeHTML(valueFormat(term)(tick))}</text>`).join("")
    + `<line class="zero" x1="${left}" x2="${width - right}" y1="${px(y(noEffect(term.display)))}" y2="${px(y(noEffect(term.display)))}"></line>`
    + `<text class="cv-axis-title" x="${left}" y="16">${escapeHTML(termLabel(term))} · ${escapeHTML(term.value_label ?? "relativity")}</text>`;
}

/**
 * The chart's legend. Each fold has its own entry, named, in its colour:
 * hovering or focusing it picks that fold out on the chart (highlightFold),
 * the second channel for fold colours too close to tell apart.
 * @param {CVTermItem} term
 */
function legendMarkup(term) {
  const folds = term.folds.map((fold, index) => {
    const number = foldNumber(fold, index);
    return `<button type="button" class="cv-fold-key" data-fold="${number}" data-cv-fold-key="${number}">`
      + `<span class="cv-key-swatch" style="${foldSwatchStyle(number)}"></span>${escapeHTML(fold.label)}</button>`;
  }).join("");
  const kinds = [
    ["cv-legend-fit", "all-rows fit"],
    ...(term.edited ? [["cv-legend-edited", "edited"]] : []),
    ["cv-legend-range", "fold range"],
    ["cv-legend-exposure", term.weight_label ?? "exposure"]
  ].map(([kind, text]) => `<span class="cv-key"><span class="cv-key-swatch ${kind}"></span>${escapeHTML(text)}</span>`)
    .join("");
  return `<div class="cv-legend" role="group" aria-label="Legend: hover or focus a fold to pick it out">`
    + `${folds}${kinds}</div>`;
}

/** @param {CVTermItem} term */
function yScale(term) {
  const { height, top, bottom } = CHART;
  const values = [...term.folds.flatMap((fold) => fold.values), ...term.fit, ...(term.edited ?? [])]
    .filter(isNumber);
  // The no-effect line is always in view: 1 on a relativity, 0 on an added effect.
  const none = noEffect(term.display);
  const lo = Math.min(...values, none);
  const hi = Math.max(...values, none);
  const pad = (hi - lo) * 0.1 || 0.05;
  const domain = [lo - pad, hi + pad];
  const y = (/** @type {number} */ value) =>
    height - bottom - ((value - domain[0]) / (domain[1] - domain[0])) * (height - top - bottom);
  return { y, ticks: niceTicks(domain[0], domain[1], 5) };
}

/**
 * How many fold places a level holds: one per fold number, so a fold
 * missing from this term leaves its place empty.
 * @param {CVTermItem} term
 */
function foldSlots(term) {
  return Math.max(term.folds.length, ...term.folds.map((fold, index) => foldNumber(fold, index) + 1));
}

/**
 * A level term: fold dots, the fold range as a whisker and the all-rows fit
 * as a bar at each level, in the model's level order, over exposure. Each
 * fold has a fixed place within every level, fold 1 leftmost; a fold with
 * no value at a level leaves its place there empty.
 * @param {CVTermItem} term
 */
export function levelChartMarkup(term) {
  const { width, height, left, right, top, bottom } = CHART;
  const levels = term.levels ?? [];
  const band = (width - left - right) / Math.max(levels.length, 1);
  const x = (/** @type {number} */ index) => left + (index + 0.5) * band;
  const { y, ticks } = yScale(term);
  const envelope = foldEnvelope(term);
  const base = height - bottom;
  const maxWeight = Math.max(...term.weights, 0) || 1;
  const barWidth = Math.min(band * 0.7, 28);
  const slots = foldSlots(term);
  const step = Math.min(6, band / (slots + 2));
  const bars = term.weights.map((weight, index) => {
    const tall = (weight / maxWeight) * (base - top) / 3;
    return `<rect class="exposure" x="${px(x(index) - barWidth / 2)}" y="${px(base - tall)}"
      width="${px(barWidth)}" height="${px(tall)}"></rect>`;
  }).join("");
  const whiskers = levels.map((_level, index) => {
    const lo = envelope.lo[index];
    const hi = envelope.hi[index];
    return isNumber(lo) && isNumber(hi)
      ? `<line class="cv-range" x1="${px(x(index))}" x2="${px(x(index))}"
      y1="${px(y(lo))}" y2="${px(y(hi))}"></line>`
      : "";
  }).join("");
  const dots = term.folds.flatMap((fold, foldIndex) => {
    const number = foldNumber(fold, foldIndex);
    const offset = (number - (slots - 1) / 2) * step;
    return fold.values.map((value, index) => (isNumber(value)
      ? `<circle class="cv-fold-dot" data-fold="${number}" data-level="${index}"
      cx="${px(x(index) + offset)}" cy="${px(y(value))}" r="3.6" style="${foldMarkStyle(number)}">
      <title>${escapeHTML(`${fold.label} · ${levels[index]}: ${valueFormat(term)(value)}`)}</title></circle>`
      : ""));
  }).join("");
  /** @param {Array<number|null>} values @param {string} kind */
  const levelTicks = (values, kind) => values.map((value, index) => (isNumber(value)
    ? `<line class="${kind}"
      x1="${px(x(index) - 16)}" x2="${px(x(index) + 16)}" y1="${px(y(value))}" y2="${px(y(value))}"></line>`
    : "")).join("");
  // Labels turn only when the longest no longer fits its level's width.
  const longest = Math.max(0, ...levels.map((level) => Math.min(level.length, 14)));
  const rotate = longest * 6.5 > band - 4;
  const labels = levels.map((level, index) => `<text class="cv-level" x="${px(x(index))}" y="${base + 16}"
      text-anchor="${rotate ? "end" : "middle"}"${rotate ? ` transform="rotate(-40 ${px(x(index))} ${base + 16})"` : ""}>
      ${escapeHTML(level.length > 14 ? `${level.slice(0, 13)}…` : level)}<title>${escapeHTML(level)}</title></text>`).join("");
  return `${legendMarkup(term)}<svg class="cv-chart-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="${escapeHTML(`${termLabel(term)} · ${term.value_label ?? "relativity"} by fold`)}">
    ${frameMarkup(term, y, ticks)}${bars}${whiskers}${dots}${levelTicks(term.fit, "cv-fit")}
    ${term.edited ? levelTicks(term.edited, "cv-edited") : ""}${labels}</svg>`;
}

/**
 * The runs of consecutive points that have a value; a gap ends a run.
 * @param {Array<number|null>} values @returns {number[][]} indices
 */
function valueRuns(values) {
  /** @type {number[][]} */
  const runs = [];
  /** @type {number[]|null} */
  let run = null;
  values.forEach((value, index) => {
    if (!isNumber(value)) {
      run = null;
      return;
    }
    if (!run) {
      run = [];
      runs.push(run);
    }
    run.push(index);
  });
  return runs;
}

/**
 * The exposure behind a curve, smoothed along x with a Gaussian kernel a
 * thirtieth of the range wide. The grid's weights come from the rows
 * nearest each point, so a variable recorded in whole units, such as an
 * age, leaves most points empty; drawn raw, the strip is a comb.
 * @param {number[]} xs @param {Array<number|null>} weights
 * @returns {number[]}
 */
export function exposureProfile(xs, weights) {
  const width = ((xs[xs.length - 1] ?? 0) - (xs[0] ?? 0)) / 30;
  if (!(width > 0)) return weights.map((weight) => (isNumber(weight) ? weight : 0));
  return xs.map((at) => xs.reduce((total, from, index) => {
    const weight = weights[index];
    const z = (at - from) / width;
    return isNumber(weight) ? total + weight * Math.exp(-0.5 * z * z) : total;
  }, 0));
}

/** @param {Array<[number, number]>} points */
function polyline(points) {
  return points.map(([px0, py0], index) => `${index ? "L" : "M"}${px(px0)},${px(py0)}`).join("");
}

/**
 * A numeric term: one line per fold, the folds' min–max envelope and the
 * all-rows fit, over exposure. A fold's line breaks where it has no value.
 * @param {CVTermItem} term
 */
export function curveChartMarkup(term) {
  const { width, height, left, right, top, bottom } = CHART;
  const xs = term.x ?? [];
  const first = xs[0] ?? 0;
  const last = xs[xs.length - 1] ?? 1;
  const x = (/** @type {number} */ value) =>
    left + ((value - first) / (last - first || 1)) * (width - left - right);
  const { y, ticks } = yScale(term);
  const envelope = foldEnvelope(term);
  const base = height - bottom;
  const profile = exposureProfile(xs, term.weights);
  const maxWeight = Math.max(...profile, 0) || 1;
  /** @param {Array<number|null>} values @param {number} index @returns {[number, number]} */
  const point = (values, index) => [x(xs[index]), y(/** @type {number} */ (values[index]))];
  /** @param {Array<number|null>} values */
  const line = (values) => valueRuns(values)
    .map((run) => polyline(run.map((index) => point(values, index)))).join("");
  const exposure = polyline([
    [x(first), base],
    ...xs.map((value, index) => /** @type {[number, number]} */ (
      [x(value), base - (profile[index] / maxWeight) * (base - top) / 4])),
    [x(last), base]
  ]);
  const banded = envelope.lo.map((value, index) => (isNumber(envelope.hi[index]) ? value : null));
  const band = valueRuns(banded).map((run) => `${polyline([
    ...run.map((index) => point(envelope.hi, index)),
    ...[...run].reverse().map((index) => point(envelope.lo, index))
  ])}Z`).join("");
  const lines = term.folds.map((fold, index) => {
    const number = foldNumber(fold, index);
    const d = line(fold.values);
    return `<path class="cv-fold-casing" data-fold="${number}" style="stroke: ${foldEdge(number)}"
      d="${d}"></path><path class="cv-fold-line" data-fold="${number}" style="stroke: ${foldColour(number)}"
      d="${d}"><title>${escapeHTML(fold.label)}</title></path>`;
  }).join("");
  const xTicks = niceTicks(first, last, 6).map((tick) => `<text class="cv-tick" x="${px(x(tick))}"
      y="${base + 16}" text-anchor="middle">${escapeHTML(fmt(tick))}</text>`).join("");
  return `${legendMarkup(term)}<svg class="cv-chart-svg" viewBox="0 0 ${width} ${height}" role="img"
      aria-label="${escapeHTML(`${termLabel(term)} · ${term.value_label ?? "relativity"} by fold`)}">
    ${frameMarkup(term, y, ticks)}<path class="exposure-density" d="${exposure}Z"></path>
    <path class="cv-envelope" d="${band}"></path>${lines}
    <path class="cv-fit-line" d="${line(term.fit)}"></path>
    ${term.edited ? `<path class="cv-edited-line" d="${line(term.edited)}"></path>` : ""}
    ${xTicks}</svg>`;
}

/**
 * Pick out one fold on a chart: its marks and legend entry lit, the other
 * folds' dimmed. ``null`` shows every fold alike again.
 * @param {ParentNode} root @param {string|null} fold
 */
export function highlightFold(root, fold) {
  for (const node of root.querySelectorAll("[data-fold]")) {
    const lit = fold !== null && node.getAttribute("data-fold") === fold;
    node.classList.toggle("is-lit", lit);
    node.classList.toggle("is-dimmed", fold !== null && !lit);
  }
}

/** @param {CVTermItem} term */
function chartMarkup(term) {
  return term.kind === "levels" ? levelChartMarkup(term) : curveChartMarkup(term);
}

/** @param {CVTermItem[]} terms @param {string} name */
function currentTerm(terms, name) {
  return terms.find((term) => term.name === name) ?? terms[0] ?? null;
}

/**
 * The searchable term list ranked by fold gap, and the chosen term's chart.
 * @param {CVReportPayload} payload @param {CVTabState} state
 */
export function relativitiesMarkup(payload, state) {
  const relativities = payload.relativities;
  const head = sectionHead(
    "Relativities across folds",
    "levels in the model's order · each curve re-centred on its weighted mean"
  );
  if (!relativities.available) {
    return `<section class="report-section cv-relativities">${head}
      <div class="report-note">${escapeHTML(relativities.note || "")}</div></section>`;
  }
  const shown = filterTerms(relativities.terms, state.query);
  const current = currentTerm(shown, state.term);
  const origin = relativities.origin === "run"
    ? "From Run CV on the current model, with the hand edits put back on every fold."
    : "From the fold models of the result you supplied.";
  return `<section class="report-section cv-relativities">${head}
    <p class="cv-hint">${escapeHTML(origin)}${relativities.stale ? " The model has changed since." : ""}</p>
    <div class="cv-rel-layout">
      <div class="cv-term-panel">
        <input id="cvTermSearch" class="cv-search" type="search" placeholder="Search terms"
          aria-label="Search terms" value="${escapeHTML(state.query)}">
        <div class="cv-term-head" aria-hidden="true"><span>Least stable first</span><span>fold gap</span><span>min r</span></div>
        <div class="cv-term-list" data-cv-term-list>${termListMarkup(shown, current?.name ?? "", state.query)}</div>
        <p class="cv-hint">fold gap: mean distance of a fold's curve from the fold average. min r: lowest fold correlation with it, -- when a fold's curve is flat.</p>
      </div>
      <div class="cv-chart" data-cv-chart>${current ? chartMarkup(current) : ""}</div>
    </div></section>`;
}

/**
 * The whole tab below the report header.
 * @param {CVReportPayload} payload @param {CVTabState} state
 */
export function cvTabMarkup(payload, state) {
  const job = state.jobs.cv;
  return toolbarMarkup(payload, state) + performanceMarkup(payload, job) + foldTableMarkup(payload, job)
    + relativitiesMarkup(payload, state);
}

/**
 * Bind the Cross-validation tab to the report frame: render each ``cv``
 * payload, and start, poll and cancel its two jobs. The frame is shared
 * with the other reports, so a job's progress is drawn only while
 * ``isShown()`` says the Cross-validation tab is the one open.
 *
 * @param {object} options
 * @param {HTMLElement} options.frame
 * @param {JobClient} options.client
 * @param {(kind:JobKind, job:JobStatus)=>unknown} options.onJobSettled
 * @param {()=>unknown} [options.onJobChange] any job's status changed
 * @param {(fitId:string)=>unknown} [options.onDiagnose] a slow fold's mark was clicked
 * @param {(ms:number)=>Promise<void>} [options.pause]
 * @param {()=>boolean} [options.isShown]
 * @param {boolean} [options.watchOnly] a window that only watches: it shows jobs and
 *   their results, and starts or cancels none
 */
export function createCVTab({
  frame,
  client,
  onJobSettled,
  onJobChange = () => {},
  onDiagnose = () => {},
  pause = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); }),
  isShown = () => true,
  watchOnly = false
}) {
  /** @type {CVReportPayload|null} */
  let payload = null;
  /** @type {CVTabState} */
  const state = { term: "", query: "", jobs: { cv: null, final_fit: null }, errors: { cv: "", final_fit: "" } };
  /** @type {Set<string>} */
  const polling = new Set();
  /** @type {Set<JobKind>} The kinds whose start is sent but not yet answered. */
  const starting = new Set();

  function renderAll() {
    if (!payload || !isShown()) return;
    const search = frame.querySelector("#cvTermSearch");
    const caret = search === frame.ownerDocument?.activeElement && search instanceof HTMLInputElement
      ? search.selectionStart
      : null;
    frame.innerHTML = cvTabMarkup(payload, state);
    toolbarDrawn = toolbarMarkup(payload, state);
    const next = frame.querySelector("#cvTermSearch");
    if (caret !== null && next instanceof HTMLInputElement) {
      next.focus();
      next.setSelectionRange(caret, caret);
    }
  }

  let toolbarDrawn = "";
  function renderToolbar() {
    if (!payload || !isShown()) return;
    const toolbar = frame.querySelector("[data-cv-toolbar]");
    if (!toolbar) return renderAll();
    // A poll usually changes nothing here, and a replaced button loses its hover.
    const next = toolbarMarkup(payload, state);
    if (next === toolbarDrawn && toolbar.isConnected) return;
    toolbarDrawn = next;
    toolbar.outerHTML = next;
  }

  // The cards and the fold table, as a running Run CV moves on: once a second at most,
  // or when a fold finishes.
  let liveDrawn = "";
  function renderLive() {
    const job = state.jobs.cv;
    if (!payload || !isShown() || job?.status !== "running") return;
    const key = `${job.job_id}|${foldProgress(job).done.length}|${Math.floor(job.elapsed_s ?? 0)}`;
    if (key === liveDrawn) return;
    liveDrawn = key;
    const performance = frame.querySelector("[data-cv-performance]");
    const folds = frame.querySelector("[data-cv-folds]");
    if (!performance || !folds) return renderAll();
    performance.outerHTML = performanceMarkup(payload, job);
    folds.outerHTML = foldTableMarkup(payload, job);
  }

  function renderTerms() {
    const list = frame.querySelector("[data-cv-term-list]");
    const chart = frame.querySelector("[data-cv-chart]");
    if (!payload || !list || !chart) return renderAll();
    const shown = filterTerms(payload.relativities.terms, state.query);
    const current = currentTerm(shown, state.term);
    list.innerHTML = termListMarkup(shown, current?.name ?? "", state.query);
    chart.innerHTML = current ? chartMarkup(current) : "";
  }

  /** @param {JobKind} kind @param {unknown} error */
  function refuse(kind, error) {
    state.errors[kind] = error instanceof Error ? error.message : String(error);
    renderToolbar();
  }

  /** @param {JobKind} kind @param {string} jobId */
  async function poll(kind, jobId) {
    if (polling.has(jobId)) return;
    polling.add(jobId);
    try {
      let job = state.jobs[kind];
      while (job?.job_id === jobId && job.status === "running") {
        await pause(POLL_MS);
        state.jobs[kind] = newerJob(state.jobs[kind], /** @type {JobStatus} */ (await client.jobStatus(jobId)));
        job = state.jobs[kind];
        renderToolbar();
        renderLive();
        onJobChange();
      }
      if (job?.job_id === jobId) await onJobSettled(kind, job);
    } catch (error) {
      refuse(kind, error);
    } finally {
      polling.delete(jobId);
    }
  }

  /**
   * Start a job of ``kind`` unless one is running or being started: the job
   * is marked running only once the server answers, so a second click in
   * between would otherwise send a second start the server refuses.
   * @param {JobKind} kind
   */
  async function start(kind) {
    if (watchOnly || state.jobs[kind]?.status === "running" || starting.has(kind)) return;
    starting.add(kind);
    state.errors[kind] = "";
    let job;
    try {
      job = /** @type {JobStatus} */ (await client.jobStart(kind));
    } catch (error) {
      refuse(kind, error);
      return;
    } finally {
      starting.delete(kind);
    }
    state.jobs[kind] = job;
    renderToolbar();
    onJobChange();
    try {
      await poll(kind, job.job_id);
    } catch (error) {
      refuse(kind, error);
    }
  }

  /** @param {JobKind} kind */
  async function cancel(kind) {
    const job = state.jobs[kind];
    if (watchOnly || job?.status !== "running") return;
    try {
      await client.jobCancel(job.job_id);
      state.jobs[kind] = { ...job, cancel_requested: true };
      renderToolbar();
      onJobChange();
    } catch (error) {
      refuse(kind, error);
    }
  }

  /** @param {Event} event */
  function onClick(event) {
    const target = event.target instanceof Element ? event.target : null;
    const diagnose = target?.closest("[data-diagnose-open]");
    if (diagnose instanceof HTMLElement) {
      onDiagnose(diagnose.dataset.diagnoseOpen ?? "");
      return;
    }
    const starter = target?.closest("[data-cv-start]");
    const canceller = target?.closest("[data-cv-cancel]");
    const termButton = target?.closest("[data-cv-term]");
    if (starter instanceof HTMLButtonElement) void start(jobKind(starter.dataset.cvStart || ""));
    else if (canceller instanceof HTMLElement) void cancel(jobKind(canceller.dataset.cvCancel || ""));
    else if (termButton instanceof HTMLElement) {
      state.term = termButton.dataset.cvTerm || "";
      renderTerms();
    }
  }

  /** @param {Event} event */
  function onInput(event) {
    if (!(event.target instanceof HTMLInputElement) || event.target.id !== "cvTermSearch") return;
    state.query = event.target.value;
    renderTerms();
  }

  /** @param {KeyboardEvent} event */
  function onKeyDown(event) {
    const input = event.target;
    if (event.key !== "Escape" || !(input instanceof HTMLInputElement) || input.id !== "cvTermSearch") return;
    input.value = "";
    state.query = "";
    renderTerms();
  }

  /** @param {EventTarget|null} target @returns {HTMLElement|null} */
  function foldKey(target) {
    const key = target instanceof Element ? target.closest("[data-cv-fold-key]") : null;
    return key instanceof HTMLElement ? key : null;
  }

  // A legend entry picks its fold out while hovered or focused.
  /** @param {Event} event */
  function onFoldKeyEnter(event) {
    const key = foldKey(event.target);
    const chart = key?.closest("[data-cv-chart]");
    if (key && chart) highlightFold(chart, key.dataset.cvFoldKey ?? null);
  }

  /** @param {Event} event */
  function onFoldKeyLeave(event) {
    const key = foldKey(event.target);
    const chart = key?.closest("[data-cv-chart]");
    if (!key || !chart) return;
    const next = /** @type {MouseEvent|FocusEvent} */ (event).relatedTarget;
    if (next instanceof Node && key.contains(next)) return;
    // The mouse leaving gives the highlight back to a focused entry.
    const focused = event.type === "mouseout" ? foldKey(frame.ownerDocument.activeElement) : null;
    highlightFold(chart, focused && chart.contains(focused) ? focused.dataset.cvFoldKey ?? null : null);
  }

  frame.addEventListener("click", onClick);
  frame.addEventListener("input", onInput);
  frame.addEventListener("keydown", onKeyDown);
  frame.addEventListener("mouseover", onFoldKeyEnter);
  frame.addEventListener("focusin", onFoldKeyEnter);
  frame.addEventListener("mouseout", onFoldKeyLeave);
  frame.addEventListener("focusout", onFoldKeyLeave);

  return Object.freeze({
    /** @param {CVReportPayload} next */
    render(next) {
      payload = next;
      for (const kind of JOB_KINDS) {
        state.jobs[kind] = newerJob(state.jobs[kind], next.jobs[kind]);
        const job = state.jobs[kind];
        if (job?.status === "running") void poll(kind, job.job_id);
      }
      renderAll();
      onJobChange();
    },
    /** Follow a job already running, as when the page loads partway through. @param {JobStatus} job */
    watch(job) {
      state.jobs[job.kind] = newerJob(state.jobs[job.kind], job);
      if (state.jobs[job.kind]?.status === "running") void poll(job.kind, job.job_id);
      onJobChange();
    },
    jobs: () => state.jobs,
    start,
    cancel,
    destroy() {
      frame.removeEventListener("click", onClick);
      frame.removeEventListener("input", onInput);
      frame.removeEventListener("keydown", onKeyDown);
      frame.removeEventListener("mouseover", onFoldKeyEnter);
      frame.removeEventListener("focusin", onFoldKeyEnter);
      frame.removeEventListener("mouseout", onFoldKeyLeave);
      frame.removeEventListener("focusout", onFoldKeyLeave);
    }
  });
}
