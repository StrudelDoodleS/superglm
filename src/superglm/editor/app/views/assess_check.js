// @ts-check
/**
 * A check's face on the Assess overview and in its list: the count of what left the band, one
 * figure under it, the orange flag, and the thumbnail. Compare with the original lives here too, as
 * the overview and the large view share it, and so does the large view with its hover readout.
 */

import { BAND_TEXT, checkScene, drawsFit, momentBand, nearestMark, patchScene, sceneMarkup } from "../chart/check_plots.js";
import { ON_OPEN_REPORTS, parseFacetKey, parseGraphKey, reportKindOf } from "../api/contracts.js";
import { escapeHTML, fmt, fmtCount, fmtEstimate, fmtFigures } from "../format.js";
import { calibrationAxis, thresholdText } from "../chart/threshold_plots.js";
import { MODEL_NAMES } from "../chart/scene_kit.js";
import { countText } from "../reports.js";
import { CHECK_UNANSWERED, assessEntry } from "../state/assess.js";
import { CONTROL_HELP } from "./help_content.js";
import { defineMachine } from "../state/machine.js";

/** @typedef {import('../api/contracts.js').CheckReport} CheckReport */
/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('../api/contracts.js').GraphKey} GraphKey */
/** @typedef {import('../api/contracts.js').FacetKey} FacetKey */
/** @typedef {import('../api/contracts.js').FacetKind} FacetKind */
/** @typedef {import('../api/contracts.js').ThresholdCalibrationStats} ThresholdCalibrationStats */
/** @typedef {import('../api/contracts.js').ResidualsStats} ResidualsStats */
/** @typedef {import('../api/contracts.js').ResidualMapStats} ResidualMapStats */
/** @typedef {import('../api/contracts.js').WormStats} WormStats */
/** @typedef {import('../api/contracts.js').CheckPayload} CheckPayload */
/** @typedef {import('../api/contracts.js').CheckBody} CheckBody */
/** @typedef {import('../api/contracts.js').EvidenceStatus} EvidenceStatus */
/** @typedef {import('../api/contracts.js').EvidenceState} EvidenceState */
/** @typedef {import('../api/contracts.js').EditorSnapshot} EditorSnapshot */
/** @typedef {import('../chart/check_plots.js').PITStats} PITStats */
/** @typedef {import('../api/contracts.js').MeanStats} MeanStats */
/** @typedef {import('../api/contracts.js').ExceedanceStats} ExceedanceStats */
/** @typedef {import('../api/contracts.js').CompareStats} CompareStats */
/** @typedef {import('../chart/check_plots.js').CalibrationStats} CalibrationStats */
/** @typedef {import('../chart/check_plots.js').Scene} Scene */
/** @typedef {import('../chart/check_plots.js').Mark} Mark */
/** @typedef {import('../chart/check_plots.js').SceneOptions} SceneOptions */
/**
 * The large view's nodes: its heading, the Help icon beside it, the split line, the legend
 * chips, the frame the plot is drawn in, the band's chip under it, and the polite live region
 * that says the point the keys stepped to.
 * @typedef {{title:HTMLElement, help:HTMLElement, split:HTMLElement, legend:HTMLElement,
 *   frame:HTMLElement, band?:HTMLElement|null, live?:HTMLElement|null}} CheckNodes
 */
/** @typedef {{value: string, note: string, flagged: boolean}} CheckFace */
/**
 * Compare with the original's control: whether it can be turned, whether it is on, and its help.
 * @typedef {'hidden'|'asFitted'|'waitingForComparison'|'comparisonUnavailable'|'ready'} CompareState
 * @typedef {{state: CompareState, disabled: boolean, checked: boolean, body: string}} CompareSwitch
 */

const MISSING = "—";
/** A card's thumbnail box, which `.assess-card-plot` holds at this size. */
export const THUMB_BOX = Object.freeze({ width: 160, height: 62, thumb: true });
const NO_EDIT = "The current model is the original; there is nothing to compare.";
const COMPARES = "Draws the original in grey beside the current model in blue, on every check. "
  + "It changes only what is drawn.";
/**
 * Each state of Compare with the original, with whether it is disabled and its help, together: hidden
 * where no check is offered; as fitted where the model in force is the fit; waiting while the
 * edited model's checks are still being asked; unavailable where none of them has the fit to
 * draw beside the edit, failed included; and ready.
 * @type {Readonly<Record<CompareState, Readonly<{disabled: boolean, body: string}>>>}
 */
export const COMPARE_CONTROL = Object.freeze({
  hidden: Object.freeze({ disabled: true, body: COMPARES }),
  asFitted: Object.freeze({ disabled: true, body: NO_EDIT }),
  waitingForComparison: Object.freeze({
    disabled: true, body: "Waiting for the current model's answer; the comparison is ready once it has loaded.",
  }),
  comparisonUnavailable: Object.freeze({
    disabled: true, body: "No check shown has the original to draw beside the current model.",
  }),
  ready: Object.freeze({ disabled: false, body: COMPARES }),
});

/** @param {unknown} value a ratio, to 2 decimals */
const ratioText = (value) => (typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : MISSING);

/** @param {unknown} value a share, as a percentage to 1 decimal */
const shareText = (value) => (typeof value === "number" && Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : MISSING);

/**
 * The model as edited's answer, when the check has one for it.
 * @param {CheckPayload|null} payload @returns {CheckBody|null}
 */
function answered(payload) {
  return payload?.available && payload.models.edited.available ? payload.models.edited : null;
}

/**
 * Where MCB sits against its luck line, as a note: a reading, never a flag. Null where the body
 * has no luck line.
 * @param {{mcb: number|null, mcb_luck: number|null}} rel
 */
const luckText = ({ mcb, mcb_luck: luck }) => (typeof mcb !== "number" || typeof luck !== "number" ? null
  : `MCB ${mcb > luck ? "above" : "below"} its luck line`);

const SUPERSCRIPT = Object.freeze(/** @type {Record<string, string>} */ ({ "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" }));

/**
 * Two small numbers on one scale, a power of a thousand: the one that puts the larger at 1 or
 * below, lowered while a nonzero figure would read 0.00 and the larger stays under 1000:
 * "0.15 against luck 0.12 (× 10⁻³)".
 * @param {number} a @param {number} b @returns {string}
 */
function scaledPair(a, b) {
  const most = Math.max(Math.abs(a), Math.abs(b));
  const least = Math.min(...[a, b].map(Math.abs).filter((v) => v > 0));
  let power = most > 0 && Number.isFinite(most) ? Math.min(0, 3 * Math.ceil(Math.log10(most) / 3)) : 0;
  while (Number.isFinite(least) && least / 10 ** power < 0.01 && most / 10 ** (power - 3) < 1000) power -= 3;
  const unit = power === 0 ? "" : ` (× 10${String(power).split("").map((c) => SUPERSCRIPT[c]).join("")})`;
  return `${(a / 10 ** power).toFixed(2)} against luck ${(b / 10 ** power).toFixed(2)}${unit}`;
}

/**
 * Edit against fit's headline: which side these rows prefer, by how much, ± its SE, in the
 * score's own units; the edit and the fit scoring alike where the difference is zero.
 * @param {{mean_diff: number|null, se: number|null}} overall @returns {string}
 */
export function preferenceText(overall) {
  const { mean_diff: d, se } = overall;
  if (typeof d !== "number" || !Number.isFinite(d)) return MISSING;
  if (d === 0) return "These data score the current model and the original alike";
  const text = fmtEstimate(Math.abs(d), typeof se === "number" ? se : NaN);
  // The difference is the edit's score minus the fit's: above zero the fit scores better.
  return `These data prefer the ${d > 0 ? "original" : "current model"} by ${text.value}${text.se ? ` ± ${text.se}` : ""}`;
}

/** The face of a graph asked on open (`ON_OPEN_REPORTS`) that holds no answer yet. */
export const NOT_READ_FACE = Object.freeze({ value: "Not read yet · open it to compute", note: "" });

/**
 * Whether a graph of `kind` is asked only when its view is opened.
 * @param {string} kind
 */
export const asksOnOpen = (kind) => /** @type {readonly string[]} */ (ON_OPEN_REPORTS).includes(kind);

/**
 * Calibration by threshold's reading of its total, a note and never the flag: the MCB on the
 * thresholds, which the luck total reads, against that total, with its p, under the name the
 * view's corner gives that number.
 * @param {Record<string, number|string|null>} totals the model's `totals` entry
 */
function luckTotalText(totals) {
  const { mcb_on_thresholds: mcb, mcb_luck: luck, mcb_p: p } = totals;
  if (typeof mcb !== "number" || typeof luck !== "number") return "";
  return `MCB on the thresholds ${scaledPair(mcb, luck)}${typeof p === "number" ? ` · p ${fmt(p)}` : ""}`;
}

/**
 * An amount range's two ends as the card writes them: as the view's readouts name those
 * thresholds (`write`, `thresholdText`), with the figures that tell neighbouring thresholds apart;
 * two different ends that still read alike get more figures, up to 12.
 * @param {number} low @param {number} high @param {(v: number) => string} write @returns {[string, string]}
 */
function rangeEnds(low, high, write) {
  let ends = /** @type {[string, string]} */ ([write(low), write(high)]);
  for (let figures = 3; low !== high && ends[0] === ends[1] && figures <= 12; figures++) {
    ends = [fmtFigures(low, figures), fmtFigures(high, figures)];
  }
  return ends;
}

/**
 * The share of rows as the card says it: never 100% unless every row is in it.
 * @param {number} share @returns {string}
 */
const rowShareText = (share) => {
  if (share >= 1) return "every row";
  if (share <= 0) return "no row";
  const percent = 100 * share;
  return percent < 1 ? "under 1% of rows" : `${Math.min(99, Math.round(percent))}% of rows`;
};

/**
 * Calibration by threshold's card: where MCB is above its luck line, from its lowest to its
 * highest threshold there, named as the view's readouts name them, in how many stretches when
 * more than one, and the share of rows whose outcome lies in that whole range, gaps between
 * stretches included; a count body names events, from the count its lowest threshold scores.
 * Nowhere above the line, it says so, a tie with the line included.
 * @param {ThresholdCalibrationStats} stats @returns {string}
 */
export function aboveLuckText(stats) {
  const counts = stats.kind === "count";
  const above = stats.above_luck;
  if (!above) return `Not above the luck line at any ${counts ? "count" : "threshold"}`;
  const [low, high] = counts ? [fmtCount(Math.floor(above.low)), fmtCount(Math.floor(above.high))]
    : rangeEnds(above.low, above.high, thresholdText(calibrationAxis(stats.scores, stats)));
  const unit = counts ? (Math.floor(above.high) === 1 ? " event" : " events") : "";
  const share = rowShareText(above.share);
  if (low === high) {
    return `Above the luck line at ${high}${unit}, which ${share} ${above.share > 0 && above.share < 1 ? "have" : "has"}`;
  }
  const stretches = above.stretches > 1 ? ` in ${fmtCount(above.stretches)} stretches` : "";
  return `Above the luck line${stretches} from ${low} to ${high}${unit}, a range holding ${share}`;
}

/** Edit against fit's face where the model in force is the fit. */
export const NO_EDIT_FACE = Object.freeze({ value: "Nothing to compare", note: "The current model is the original." });

/** The name of each moment of Residuals by input, as its card's note gives it. */
const MOMENT_NAMES = Object.freeze({ mean: "Mean", sd: "SD", skew: "Skewness" });

/** @param {unknown} value a z @param {number} digits its decimals */
const zText = (value, digits) => (typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : MISSING);

/**
 * The number and figure of an answered check.
 * @param {GraphKind} report @param {CheckPayload} payload @param {CheckBody} body
 * @returns {{value: string, note: string}}
 */
function answeredFace(report, payload, body) {
  const outside = countText(body.outside);
  const cells = countText(body.cells);
  switch (report) {
    case "check_qq": {
      const split = payload.split;
      return {
        value: `${outside} of ${countText(body.n)} points outside the band`,
        note: split ? `${split.label}, ${countText(split.n_obs)} rows` : "",
      };
    }
    case "check_pit": {
      const { counts, band_lower, band_upper } = /** @type {CheckBody & PITStats} */ (body);
      return {
        value: `${outside} of ${cells} bins outside the band`,
        note: `Bins ${countText(Math.min(...counts))} to ${countText(Math.max(...counts))} against `
          + `${countText(band_lower)} to ${countText(band_upper)}`,
      };
    }
    case "check_ae": {
      const overall = /** @type {{ratio?: number|null}|null|undefined} */ (body.overall);
      return { value: `${outside} of ${cells} groups outside their interval`, note: `Overall ${ratioText(overall?.ratio)}` };
    }
    case "check_calibration": {
      const { p, realised_exceedance: share } = /** @type {CheckBody & CalibrationStats} */ (body).quantiles;
      const at = p.findIndex((level) => Math.abs(level - 0.99) < 1e-9);
      return {
        value: `${outside} of ${cells} quantiles outside the band`,
        note: `99th percentile exceeded by ${shareText(at < 0 ? null : share[at])}`,
      };
    }
    case "check_residuals": {
      const { panels, worst } = /** @type {CheckBody & ResidualsStats} */ (body);
      // The bins read for the worst moment: a bin too small for its SD or skewness has no band.
      const bins = worst ? panels.reduce((total, panel) => total + panel.n.filter((_, i) => momentBand(panel, worst, i) !== null).length, 0) : 0;
      const off = worst ? panels.reduce((total, panel) => total + panel.outside[worst].length, 0) : 0;
      return {
        value: `${outside} of ${cells} cells outside the band`,
        note: worst && off > 0 ? `${MOMENT_NAMES[worst]} off in ${countText(off)} of ${countText(bins)} bins` : "No bin outside its band",
      };
    }
    case "check_residual_map": {
      const { z, z_band: band } = /** @type {CheckBody & ResidualMapStats} */ (body);
      const largest = z.flat().reduce((/** @type {number} */ most, v) => (typeof v === "number" && Number.isFinite(v) ? Math.max(most, Math.abs(v)) : most), 0);
      return { value: `${outside} of ${cells} cells outside the band`, note: `Largest |z| ${zText(largest, 1)} against ${zText(band, 2)}` };
    }
    case "check_mean": {
      const { reliability: rel, response } = /** @type {CheckBody & MeanStats} */ (body);
      const parts = [typeof rel.r_star === "number" ? `R* ${(100 * rel.r_star).toFixed(2)}%` : null, luckText(rel)];
      // The Pearson dispersion reads near 1 for a count law whose spread is right; an amount's has no such mark.
      if (response?.kind === "count" && typeof rel.pearson_dispersion === "number") parts.push(`Pearson dispersion ${rel.pearson_dispersion.toFixed(2)}`);
      return { value: `${outside} of ${cells} steps outside the band`, note: parts.filter(Boolean).join(" · ") };
    }
    case "check_exceedance": {
      const { mcb, mcb_luck: luck } = /** @type {CheckBody & ExceedanceStats} */ (body).reliability;
      const note = typeof mcb === "number" && typeof luck === "number" ? `MCB ${scaledPair(mcb, luck)}` : "";
      return { value: `${outside} of ${cells} steps outside the band`, note };
    }
    case "check_compare": {
      const { overall, score_label: score, unit_label: unit } = /** @type {CheckBody & CompareStats} */ (body);
      const t = typeof overall.t === "number" && Number.isFinite(overall.t) ? ` · t ${overall.t.toFixed(1)}` : "";
      return { value: preferenceText(overall), note: `${score} ${unit}${t}` };
    }
    case "check_threshold_calibration": {
      const stats = /** @type {CheckBody & ThresholdCalibrationStats} */ (body);
      return { value: aboveLuckText(stats), note: luckTotalText(stats.scores.totals.a ?? {}) };
    }
    case "check_worm": {
      const { panels, q_statistics: rows } = /** @type {CheckBody & WormStats} */ (body);
      // The table holds a row per panel, in order, then the overall row.
      const groups = panels.length;
      const flagged = rows.slice(0, groups).filter((row) => row.flagged).length;
      return {
        value: `${outside} of ${cells} points outside the band`,
        note: `Q-statistics outside in ${countText(flagged)} of ${countText(groups)} groups`,
      };
    }
  }
}

/**
 * A check's card face: what left its band, one figure, and whether to flag it. A check with no
 * answer for this model says why, and one not yet answered that it is loading, or what its
 * request failed with, or for a graph asked on open, that it is not read yet.
 * @param {GraphKind} report @param {CheckPayload|null} payload @param {EvidenceStatus} status
 * @param {string|null} [error] @returns {CheckFace}
 */
export function checkFace(report, payload, status, error = null) {
  if (payload === null) {
    if (status === "error") return { value: MISSING, note: error || CHECK_UNANSWERED, flagged: false };
    return { ...(asksOnOpen(report) ? NOT_READ_FACE : { value: MISSING, note: "Loading check..." }), flagged: false };
  }
  // With no edit there is nothing to compare, whatever else the answer says.
  if (report === "check_compare" && !payload.compares_edit) return { ...NO_EDIT_FACE, flagged: false };
  const body = answered(payload);
  if (body === null) {
    const reason = payload.available ? payload.models.edited.reason : payload.reason;
    return { value: MISSING, note: reason ?? "", flagged: false };
  }
  // Edit against fit is a cost on these rows, never a flag.
  return { ...answeredFace(report, payload, body), flagged: report !== "check_compare" && Boolean(body.flagged) };
}

/**
 * What a large view asked on open says above its plot while it is read, and after: the moving
 * bar and the sentence while it waits its turn or computes, from the second time on with how
 * long the last finished read took; once an edit lapsed it, since nothing asks it again by
 * itself, Update with "From before your last edit" over an earlier body, or with
 * "Interrupted before it finished" where there is none; Update before it was ever read; and a
 * failure with Retry.
 * @typedef {{text: string, busy: boolean, update: boolean, retry: boolean}} OnOpenStatus
 */

/** What each body asked on open reads, as its loading line says. */
export const ON_OPEN_READING = Object.freeze({
  check_threshold_calibration: ", with 39 redraws behind the luck line",
  check_compare_threshold: " for the current model and the original",
});

/** @param {number} ms a duration, as m:ss */
export const clockText = (ms) => {
  const seconds = Math.max(0, Math.round(ms / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
};

/**
 * The status line of a large view asked on open (`OnOpenStatus`). It names the grid the body held
 * read: each count where its thresholds are counts, else 200 thresholds. Before any body it names
 * 200 thresholds for an amount (`response_kind`) and no grid for a count, which is read at each
 * count or, under weights other than 1 or past 2,048 counts, at 200 thresholds.
 * @param {keyof typeof ON_OPEN_READING} kind @param {EvidenceState} evidence
 * @param {number|undefined} lastMs how long its last read took, where one finished
 * @param {import('../api/contracts.js').ResponseKind} [responseKind] the snapshot's `response_kind`
 * @returns {OnOpenStatus}
 */
export function onOpenStatus(kind, evidence, lastMs, responseKind) {
  const { status, error } = evidence;
  if (status === "queued" || status === "updating") {
    const body = answered(checkPayload(evidence));
    const scores = /** @type {{scores?: {lattice?: boolean}}|null} */ (body)?.scores;
    const where = scores ? (scores.lattice ? " at each count" : " at 200 thresholds")
      : responseKind === "count" ? "" : " at 200 thresholds";
    const last = typeof lastMs === "number" ? ` Last time: ${clockText(lastMs)}.` : "";
    return {
      text: `Reading every row${where}${ON_OPEN_READING[kind]}. On a large split this takes several seconds.${last}`,
      busy: true, update: false, retry: false,
    };
  }
  if (status === "error" || (status === "stale" && error)) {
    return { text: error || CHECK_UNANSWERED, busy: false, update: false, retry: true };
  }
  if (status === "stale" && evidence.payload === null) {
    return { text: "Interrupted before it finished.", busy: false, update: true, retry: false };
  }
  if (status === "stale") return { text: "From before your last edit.", busy: false, update: true, retry: false };
  if (status === "idle") return { text: "Not read yet.", busy: false, update: true, retry: false };
  return { text: "", busy: false, update: false, retry: false };
}

/**
 * The payload a check's evidence holds, or null.
 * @param {EvidenceState} evidence @returns {CheckPayload|null}
 */
export function checkPayload(evidence) {
  return evidence.payload === null ? null : /** @type {CheckPayload} */ (evidence.payload);
}

/**
 * The kind of graph a key draws; a facet's key names its parent graph's.
 * @param {GraphKey|FacetKey} key @returns {GraphKind}
 */
export const kindOf = (key) => /** @type {{kind: GraphKind}} */ (parseGraphKey(parseFacetKey(key)?.parent ?? key)).kind;

/**
 * The kind a key's scene and body are: a graph's, or a facet's.
 * @param {GraphKey|FacetKey} key @returns {GraphKind|FacetKind}
 */
export const sceneKindOf = (key) => /** @type {GraphKind|FacetKind} */ (reportKindOf(key));

/**
 * A card's thumbnail: the check's scene at the card's size, an empty plot until it is answered.
 * @param {GraphKind} report @param {CheckPayload|null} payload @param {SceneOptions} options
 * @returns {string}
 */
export function checkThumbnail(report, payload, options) {
  if (payload === null) return sceneMarkup({ ...THUMB_BOX, layers: [], labels: [], marks: [] });
  return sceneMarkup(checkScene(report, payload, THUMB_BOX, options));
}

/**
 * The offered checks whose model as edited left its band, in the order given; `evidence` holds
 * each one's, by its key.
 * @template {string} Key
 * @param {Readonly<Partial<Record<Key, EvidenceState>>>} evidence @param {readonly Key[]} offered
 * @returns {Key[]}
 */
export function flaggedChecks(evidence, offered) {
  return offered.filter((name) => {
    const held = evidence[name];
    return held !== undefined && Boolean(answered(checkPayload(held))?.flagged);
  });
}

/**
 * Whether the model in force differs from the fit, as the snapshot records it: a model a step
 * replaced, or a term edited by hand (Python's `compares_edit`).
 * @param {EditorSnapshot|null} snapshot @returns {boolean}
 */
export function differsFromFit(snapshot) {
  if (!snapshot) return false;
  return !snapshot.in_force_is_original || Object.values(snapshot.terms).some((term) => term.edited === true);
}

/**
 * Whether `payload` draws the fit beside the edit: it compares an edit, and both models have an
 * answer.
 * @param {CheckPayload|null} payload
 */
const comparable = (payload) => Boolean(payload?.compares_edit && answered(payload) && payload.models.original?.available);

/** @type {Readonly<EvidenceState>} */
const NOT_ASKED = Object.freeze({ status: "idle", revision: null, inForce: null, sequence: 0, payload: null, error: null, retry: null });

/**
 * Whether a check's evidence is still to be answered: never asked, being asked, or lapsed with
 * nothing failed, which the page asks again.
 * @param {EvidenceState} evidence
 */
const stillAsked = ({ status, error }) => status === "idle" || status === "updating" || (status === "stale" && error === null);

/**
 * Whether a graph of `kind` reads Compare with the original: Edit against fit draws the fit on its
 * own, and Calibration by threshold reads the model in force only.
 * @param {string|undefined} kind
 */
const readsSwitch = (kind) => kind !== "check_compare" && kind !== "check_threshold_calibration";

/**
 * Compare with the original, derived from the snapshot and the offered checks' evidence
 * (`COMPARE_CONTROL`): ready while the model in force differs from the fit and an offered check
 * draws the fit beside it, and on when the analyst turned it on while ready. A payload kept from
 * an edit since undone draws no fit. A graph that never reads the switch (`readsSwitch`) is no
 * offered check here: its large view has the switch hidden. The on/off preference is the
 * store's alone.
 * @template {string} Key
 * @param {Readonly<Partial<Record<Key, EvidenceState>>>} evidence @param {readonly Key[]} offered
 * @param {boolean} compareOriginal @param {EditorSnapshot|null} snapshot
 * @returns {CompareSwitch}
 */
export function compareSwitch(evidence, offered, compareOriginal, snapshot) {
  /** @param {Key} name @returns {EvidenceState} an added graph not yet asked has none */
  const of = (name) => evidence[name] ?? NOT_ASKED;
  const reading = offered.filter((name) => readsSwitch(parseGraphKey(name)?.kind));
  /** @type {CompareState} */
  let state = "comparisonUnavailable";
  if (reading.length === 0) state = "hidden";
  else if (!differsFromFit(snapshot)) state = "asFitted";
  else if (reading.some((name) => comparable(checkPayload(of(name))))) state = "ready";
  else if (reading.some((name) => stillAsked(of(name)))) state = "waitingForComparison";
  return { state, ...COMPARE_CONTROL[state], checked: state === "ready" && compareOriginal };
}

/**
 * Write the switch's state onto its button: hidden, disabled, on, and its help.
 * @param {HTMLElement} button @param {CompareSwitch} control
 */
export function renderCompareSwitch(button, control) {
  button.hidden = control.state === "hidden";
  button.setAttribute("aria-checked", String(control.checked));
  button.setAttribute("aria-disabled", String(control.disabled));
  button.dataset.popoverBody = control.body;
}

// The large view's Highlight switch in each view's own words: Calibration by threshold draws a
// luck line, every other check a band.
/** @type {Readonly<Record<string, string>>} */
const HIGHLIGHT_CONTROL = Object.freeze({ check_threshold_calibration: "highlight_above_luck" });

/**
 * Write the Highlight switch's state onto its button; a model that offers no check hides it. It
 * is always live: it changes only how the plots colour what left a band or passed a luck line.
 * The large view's switch, given the `kind` it draws, takes that view's name and Help.
 * @param {HTMLElement} button @param {boolean} checked @param {boolean} shown @param {string} [kind]
 */
export function renderHighlightSwitch(button, checked, shown, kind) {
  button.hidden = !shown;
  button.setAttribute("aria-checked", String(checked));
  const label = button.querySelector("[data-switch-label]");
  if (kind === undefined || label === null) return;
  const control = HIGHLIGHT_CONTROL[kind] ?? "highlight_outside";
  button.dataset.helpControl = control;
  label.textContent = CONTROL_HELP[control].title;
}

const SVG_NS = "http://www.w3.org/2000/svg";
// Each split line's markup as last written: a redraw of the same note keeps its element, and the
// keyboard focus and the popover on it.
/** @type {WeakMap<Element, string>} */
const SPLIT_WRITTEN = new WeakMap();
// What the split line adds when a held-out split's band takes the fitted parameters as exact,
// and the model it names when only one of the two drawn fell back.
const LEVEL_TEXT = "parameters taken as exact";
const LEVEL_TITLE = "Parameters taken as exact";
// The readout's text sits this far beside its point and this far above or below it, its lines
// this far apart, and this far inside the frame's visible edge. It breaks between its values.
const READOUT_GAP = 10;
const READOUT_RISE = 8;
const READOUT_LINE = 16;
const READOUT_EDGE = 4;
const READOUT_BREAK = " · ";
// Where the page cannot measure text: a character's width and the first line's ascent, at the
// readout's 12 px.
const READOUT_CHAR = 7;
const READOUT_ASCENT = 10;
/** @type {Readonly<Record<string, number>>} */
const KEY_STEPS = Object.freeze({ ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 });

// The band chip's markup as last written, so a redraw keeps its element, its focus and its popover.
/** @type {WeakMap<Element, string>} */
const BAND_WRITTEN = new WeakMap();

/**
 * The band's chip under a plot drawn large, whose Help is the band's: "95% band", for Actual over
 * expected, whose band is one interval per group, "95% intervals", and for Calibration by
 * threshold, whose reference is a dashed line, "Luck line". Hidden with no plot.
 * @param {HTMLElement} node @param {GraphKind|FacetKind} kind @param {boolean} shown
 */
export function renderBandKey(node, kind, shown) {
  node.hidden = !shown;
  const luck = kind === "check_threshold_calibration";
  const text = kind === "check_ae" ? "95% intervals" : luck ? "Luck line" : BAND_TEXT;
  const markup = `<span class="check-chip" tabindex="0" data-help-control="band">`
    + `<span class="check-swatch check-swatch-${luck ? "luck" : "band"}" aria-hidden="true"></span>${text}</span>`;
  if (BAND_WRITTEN.get(node) === markup) return;
  node.innerHTML = markup;
  BAND_WRITTEN.set(node, markup);
}

/** @param {CheckBody|null|undefined} body @returns {string|null} its fallback sentence, if it has one */
const levelNote = (body) => (body?.available && typeof body.level_note === "string" && body.level_note ? body.level_note : null);

/**
 * A check's split line: the rows it reads, and on a held-out split whose band took the fitted
 * parameters as exact, the marker that says so and its sentence. When the scene draws a fitted
 * series beside the edit and only one of the two fell back, the marker names it, and when both
 * fell back for different reasons its sentence gives each. A fit with nothing to draw on the
 * whole plot does not count; one a zoom happens to leave out of view does.
 * @param {CheckPayload|null} payload @param {boolean} fitDrawn whether the scene draws the fit
 * @returns {{text: string, level: string|null, note: string|null}}
 */
export function splitLine(payload, fitDrawn) {
  const split = payload?.split;
  if (!payload || !split) return { text: "", level: null, note: null };
  // A splice names the counted rows it left out, which some piece of it cannot read.
  const read = `${split.label}, ${countText(split.n_obs)} rows`;
  const text = split.left_out ? `${read} · ${split.left_out}` : read;
  // Only drawn models count: nothing is drawn when the edit has no answer.
  const drawn = answered(payload);
  if (drawn === null) return { text, level: null, note: null };
  // Edit against fit on the rows the model was fitted on says so, and that Validation is the fairer test.
  const rows = drawn.fitted_rows === true ? `${text} · ${FITTED_ROWS}` : text;
  const edited = levelNote(drawn);
  const fitted = fitDrawn && payload.models.original?.available ? levelNote(payload.models.original) : undefined;
  // `fitted` is undefined when the fit is not drawn, and null when it is drawn and simulated.
  const note = edited && fitted && edited !== fitted ? `${MODEL_NAMES.edited}: ${edited} ${MODEL_NAMES.fitted}: ${fitted}` : edited ?? fitted ?? null;
  if (note === null) return { text: rows, level: null, note: null };
  // The model is named only when the fit is drawn and exactly one of the two fell back.
  const one = fitted !== undefined && (edited === null) !== (fitted === null);
  const named = !one ? "" : ` (${edited === null ? MODEL_NAMES.fitted : MODEL_NAMES.edited})`;
  return { text: rows, level: `${LEVEL_TEXT}${named}`, note };
}

/** Edit against fit's note on the split line, on the rows the model was fitted on. */
export const FITTED_ROWS = "These are the rows the model was fitted on; Validation is the fairer test.";

/**
 * What surrounds a check drawn large: its label and its Help icon, its split line, the legend when
 * the fit is drawn beside the edit, and the band's chip when a plot is. It reads the answer alone,
 * so a caller writes it before measuring the frame, and the plot is drawn once, at the size it
 * leaves. Writing it again unchanged moves nothing. A facet is headed as its parent graph.
 * @param {CheckNodes} nodes @param {GraphKey|FacetKey} report @param {CheckPayload|null} payload
 * @param {boolean} compare
 */
export function renderCheckHeading(nodes, report, payload, compare) {
  const label = assessEntry(parseFacetKey(report)?.parent ?? report)?.label ?? "";
  const kind = kindOf(report);
  const drawn = sceneKindOf(report);
  if (nodes.title.textContent !== label) nodes.title.textContent = label;
  nodes.help.dataset.helpCheck = kind;
  nodes.help.setAttribute("aria-label", `About the ${assessEntry(kind)?.label ?? label}`);
  const plotted = payload !== null && answered(payload) !== null;
  // As the legend does, the split line counts the fit when the plot has a fitted series to draw:
  // compared, available and drawable on the whole plot, so a zoom never changes either.
  const fitDrawn = plotted && drawsFit(drawn, payload, compare);
  const line = splitLine(payload, fitDrawn);
  const split = escapeHTML(line.text) + (line.level === null || line.note === null ? ""
    : ` · <span class="check-level" tabindex="0" data-popover-title="${LEVEL_TITLE}"`
      + ` data-popover-body="${escapeHTML(line.note)}">${line.level}</span>`);
  if (SPLIT_WRITTEN.get(nodes.split) !== split) {
    nodes.split.innerHTML = split;
    SPLIT_WRITTEN.set(nodes.split, split);
  }
  if (nodes.band) renderBandKey(nodes.band, drawn, plotted);
  // Edit against fit draws the edit and the fit on its own, compared or not, in every mode.
  nodes.legend.hidden = !(fitDrawn || (kind === "check_compare" && plotted));
}

/**
 * Draw a check large: what surrounds it (renderCheckHeading), and the plot at `width` by `height`
 * (a taller A/E grows past it, and the frame scrolls), at `domain` when it is zoomed. A check with
 * no answer for this model says why in the frame. The svg is written once per call.
 * @param {CheckNodes} nodes @param {GraphKey|FacetKey} report @param {CheckPayload|null} payload
 * @param {SceneOptions & {width: number, height: number}} options
 * @returns {Scene|null} the scene drawn, whose marks the hover reads; null when none is
 */
export function renderCheckView(nodes, report, payload, { compare, highlight, domain = null, mode = null, reading = null, width, height }) {
  renderCheckHeading(nodes, report, payload, compare);
  const scene = payload === null || answered(payload) === null ? null
    : checkScene(sceneKindOf(report), payload, { width, height }, { compare, highlight, domain, mode, reading });
  const { frame } = nodes;
  frame.dataset.zoomed = String(scene !== null && domain !== null);
  if (payload === null || scene === null) {
    for (const name of ["role", "aria-roledescription", "tabindex", "aria-label"]) frame.removeAttribute(name);
    const reason = payload === null ? null : (payload.available ? payload.models.edited.reason : payload.reason);
    frame.innerHTML = reason ? `<p class="check-reason">${escapeHTML(reason)}</p>` : "";
    return null;
  }
  // A plot that takes its own keys, whose readout a screen reader can reach: an img's children
  // would be presentational.
  frame.setAttribute("role", "application");
  frame.setAttribute("aria-roledescription", "chart");
  frame.setAttribute("tabindex", "0");
  frame.setAttribute("aria-label", nodes.title.textContent ?? "");
  frame.innerHTML = sceneMarkup(scene);
  return scene;
}

/**
 * Draw the plot renderCheckView drew again at another domain, and nothing else: a zoom's
 * redraw, which leaves the heading, split line, legend and switches as they are: whether the fit
 * is drawn, which they read, does not change with the domain. The svg on screen is written in
 * place; its readout is the hover's to place on the new scene. With `label` false, the band's
 * label is taken off the plot.
 * @param {HTMLElement} frame @param {GraphKey|FacetKey} report @param {CheckPayload} payload
 * @param {SceneOptions & {width: number, height: number}} options
 * @returns {Scene}
 */
export function redrawCheckPlot(frame, report, payload, { compare, highlight, domain = null, label = true, mode = null, reading = null, width, height }) {
  const scene = checkScene(sceneKindOf(report), payload, { width, height }, { compare, highlight, domain, label, mode, reading });
  frame.dataset.zoomed = String(domain !== null);
  const svg = frame.querySelector("svg");
  if (!svg) {
    frame.innerHTML = sceneMarkup(scene);
    return scene;
  }
  patchScene(svg, scene);
  return scene;
}

/**
 * The readout's ring and text, made the first time it shows.
 * @param {Element} group @returns {Element} the text
 */
function readoutText(group) {
  const found = group.querySelector("text");
  if (found) return found;
  const ring = group.ownerDocument.createElementNS(SVG_NS, "circle");
  ring.setAttribute("class", "check-readout-ring");
  ring.setAttribute("r", "6");
  const label = group.ownerDocument.createElementNS(SVG_NS, "text");
  label.setAttribute("class", "check-readout-text");
  group.append(ring, label);
  return label;
}

/**
 * `text` in lines of at most `perLine` characters, each broken after a `READOUT_BREAK`, or within
 * a value longer than a line; the lines join back to `text`.
 * @param {string} text @param {number} perLine @returns {string[]}
 */
function readoutLines(text, perLine) {
  const values = text.split(READOUT_BREAK).map((value, i, all) => (i < all.length - 1 ? value + READOUT_BREAK : value));
  const pieces = values.flatMap((value) => Array.from({ length: Math.max(1, Math.ceil(value.length / perLine)) },
    (_, j) => value.slice(j * perLine, (j + 1) * perLine)));
  /** @type {string[]} */
  const lines = [];
  for (const piece of pieces) {
    const last = lines.length - 1;
    if (last >= 0 && (lines[last] + piece).trimEnd().length <= perLine) lines[last] += piece;
    else lines.push(piece);
  }
  return lines;
}

/**
 * Write `lines` into the readout's text at its origin, and return the box they take there. One
 * line is the text's own; more are tspans.
 * @param {SVGTextElement|Element} label @param {string[]} lines @param {number} charWidth
 * @returns {{x: number, y: number, width: number, height: number}}
 */
function layoutReadout(label, lines, charWidth) {
  label.setAttribute("x", "0");
  label.setAttribute("y", "0");
  if (lines.length === 1) {
    label.textContent = lines[0];
  } else {
    label.textContent = "";
    for (const [i, line] of lines.entries()) {
      const span = label.ownerDocument.createElementNS(SVG_NS, "tspan");
      span.setAttribute("x", "0");
      span.setAttribute("dy", String(i === 0 ? 0 : READOUT_LINE));
      span.textContent = line;
      label.append(span);
    }
  }
  const box = "getBBox" in label && typeof label.getBBox === "function" ? label.getBBox() : null;
  if (box && box.width > 0) return box;
  return { x: 0, y: -READOUT_ASCENT, width: Math.max(...lines.map((line) => line.length)) * charWidth, height: lines.length * READOUT_LINE };
}

/** @param {number} value @param {number} lo @param {number} hi */
const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));

/** @typedef {{x: number, y: number}} ClientPoint the pointer, in client px */
/**
 * What the readout of a check drawn large shows: nothing; the point nearest the pointer at
 * `pointer`; mark `index` of `scene`, which the keys stepped to; or nothing while a gesture runs,
 * keeping where the pointer is over the frame, if it is, to read out there once the gesture rests.
 * @typedef {{state: 'hidden'} | {state: 'pointed', pointer: ClientPoint}
 *   | {state: 'keyboard', scene: Scene, index: number}
 *   | {state: 'suspended', pointer: ClientPoint|null}} Readout
 */
/** @typedef {'point'|'key'|'leave'|'suspend'|'rest'|'resume'|'redraw'|'scroll'|'close'} ReadoutEvent */

/**
 * The readout's lifecycle. `point` is a pointer move over the frame, `key` an arrow, Home or End
 * key, and `leave` the pointer leaving, the frame's blur or Escape. A gesture's start suspends it,
 * and its rest brings it back where the pointer is (`resume`) or hidden (`rest`). `redraw` is the
 * same check drawn again (a zoom, a resize, new evidence), `scroll` the frame's view moving, and
 * `close` the check closed or another one opened.
 */
export const CHECK_READOUT = defineMachine({
  name: "check readout",
  initial: "hidden",
  moves: {
    hidden: { point: "pointed", key: "keyboard", suspend: "suspended" },
    pointed: {
      point: "pointed", key: "keyboard", leave: "hidden", suspend: "suspended",
      redraw: "pointed", scroll: "pointed", close: "hidden",
    },
    keyboard: {
      point: "pointed", key: "keyboard", leave: "hidden", suspend: "suspended",
      redraw: "hidden", scroll: "keyboard", close: "hidden",
    },
    suspended: {
      point: "suspended", leave: "suspended", redraw: "suspended", rest: "hidden", resume: "pointed",
      close: "hidden",
    },
  },
});

/** @type {Readonly<Readout>} */
const HIDDEN = Object.freeze({ state: "hidden" });

/**
 * Read out the point nearest the pointer on the check in `frame`, and step through the points
 * with the arrow keys while the frame has focus, in the scene's reading order. A pointer move or a
 * scroll of the frame waits for the next frame, and writes only the readout group: its transform,
 * its text and whether it is hidden. A step by the keys is also said in `live`. The view tells it
 * when a gesture starts and rests (`suspend`, `rest`), when the same check is drawn again
 * (`redraw`), and when the check is closed or another opened (`close`).
 * @param {HTMLElement} frame @param {() => Scene|null} getScene the scene on screen
 * @param {{live?: HTMLElement|null}} [options]
 * @returns {{suspend(): void, rest(): void, redraw(): void, close(): void, destroy(): void}}
 */
export function bindCheckHover(frame, getScene, { live = null } = {}) {
  /** @type {Readout} */
  let readout = HIDDEN;
  let pending = 0;
  // The point drawn, the scene it belongs to, and the frame's scroll when it was placed.
  let current = -1;
  /** @type {Scene|null} */
  let shownIn = null;
  let placedAt = "";

  const group = () => frame.querySelector(".check-readout");

  /** @returns {ClientPoint|null} where the pointer is over the frame, as the readout keeps it */
  const kept = () => (readout.state === "pointed" || readout.state === "suspended" ? readout.pointer : null);

  /**
   * The one writer of the readout: `event` moves it to `value`, when the table takes `event` to
   * `value`'s state, and nothing else does. The readout group, the pending frame and the live
   * text are written here and in what this calls alone.
   * @param {ReadoutEvent} event @param {Readout} value @returns {boolean} whether it moved
   */
  function move(event, value) {
    if (CHECK_READOUT.next(readout.state, event) !== value.state) return false;
    const before = readout;
    readout = value;
    if (before.state === "keyboard" && value.state !== "keyboard") say("");
    if (value.state === "hidden" || value.state === "suspended") {
      if (pending) cancelAnimationFrame(pending);
      pending = 0;
      conceal();
    } else if (event === "redraw") {
      read();
    } else if (value.state === "keyboard" && event === "key") {
      const mark = value.scene.marks[value.index];
      // Scrolled first, so the readout is placed in the part of the frame then in view.
      reveal(value.scene, mark);
      show(value.scene, value.index);
      say(mark.aria ?? mark.text);
    } else if (!pending) {
      pending = requestAnimationFrame(onFrame);
    }
    return true;
  }

  /** @param {string} text the live region's text, written only when it changes */
  function say(text) {
    if (live && live.textContent !== text) live.textContent = text;
  }

  // The readout group hidden, and nothing drawn in it.
  function conceal() {
    current = -1;
    shownIn = null;
    const node = group();
    if (node && !node.hasAttribute("hidden")) node.setAttribute("hidden", "");
  }

  // The part of the scene the frame shows, in the scene's px, scroll included.
  /** @param {Scene} scene @returns {{left: number, top: number, right: number, bottom: number}} */
  function visible(scene) {
    const svg = frame.querySelector("svg");
    const box = svg?.getBoundingClientRect();
    if (!box || !(box.width > 0 && box.height > 0)) return { left: 0, top: 0, right: scene.width, bottom: scene.height };
    const view = frame.getBoundingClientRect();
    const kx = scene.width / box.width;
    const ky = scene.height / box.height;
    const left = (view.left - box.left) * kx;
    const top = (view.top - box.top) * ky;
    return {
      left: Math.max(0, left),
      top: Math.max(0, top),
      right: Math.min(scene.width, left + frame.clientWidth * kx),
      bottom: Math.min(scene.height, top + frame.clientHeight * ky),
    };
  }

  // The readout's text goes beside its point on the side with room, above it unless the visible
  // top is too near, and when no side has room it is centred over the point, broken into lines
  // that fit; it is clamped inside the visible part of the frame.
  /** @param {Scene} scene @param {number} index */
  function show(scene, index) {
    const node = group();
    if (!node || index < 0) return;
    const scroll = `${frame.scrollLeft} ${frame.scrollTop}`;
    if (index === current && scene === shownIn && scroll === placedAt && !node.hasAttribute("hidden")) return;
    current = index;
    shownIn = scene;
    placedAt = scroll;
    const mark = scene.marks[index];
    const label = readoutText(node);
    // Shown before it is measured: hidden text has no length.
    if (node.hasAttribute("hidden")) node.removeAttribute("hidden");
    node.setAttribute("transform", `translate(${Math.round(mark.x * 10) / 10} ${Math.round(mark.y * 10) / 10})`);
    const view = visible(scene);
    const room = view.right - view.left - 2 * READOUT_EDGE;
    label.textContent = mark.text;
    label.setAttribute("aria-label", mark.aria ?? mark.text);
    const measured = "getComputedTextLength" in label && typeof label.getComputedTextLength === "function"
      ? label.getComputedTextLength() : 0;
    const charWidth = measured > 0 ? measured / Math.max(1, mark.text.length) : READOUT_CHAR;
    let lines = [mark.text];
    let box = layoutReadout(label, lines, charWidth);
    // Two tries: the first from the mean character width, the second from the lines it drew.
    for (let tries = 0; tries < 2 && box.width > room && room > 0; tries++) {
      const longest = Math.max(...lines.map((line) => line.length));
      lines = readoutLines(mark.text, Math.max(1, Math.floor((longest * room) / box.width)));
      box = layoutReadout(label, lines, charWidth);
    }
    const lo = { x: view.left + READOUT_EDGE, y: view.top + READOUT_EDGE };
    const hi = { x: view.right - READOUT_EDGE - box.width, y: view.bottom - READOUT_EDGE - box.height };
    const right = mark.x + READOUT_GAP;
    const left = mark.x - READOUT_GAP - box.width;
    const x = right <= hi.x ? right : left >= lo.x ? left : clamp(mark.x - box.width / 2, lo.x, hi.x);
    const above = mark.y - READOUT_RISE - box.height;
    const y = clamp(above >= lo.y ? above : mark.y + READOUT_RISE, lo.y, hi.y);
    // The text's own x and y place its box's top left corner at (x, y).
    const at = { x: Math.round((x - box.x - mark.x) * 10) / 10, y: Math.round((y - box.y - mark.y) * 10) / 10 };
    label.setAttribute("x", String(at.x));
    label.setAttribute("y", String(at.y));
    for (const span of label.children) span.setAttribute("x", String(at.x));
  }

  // The point nearest the pointer read out, the pointer in the scene's px: the svg's box moves
  // with the frame's scroll. Where no point is drawn, nothing is.
  function read() {
    if (readout.state !== "pointed") return;
    const scene = getScene();
    const svg = frame.querySelector("svg");
    const box = svg?.getBoundingClientRect();
    if (!scene || !box || scene.marks.length === 0 || !(box.width > 0 && box.height > 0)) {
      conceal();
      return;
    }
    const { pointer } = readout;
    const x = ((pointer.x - box.left) * scene.width) / box.width;
    const y = ((pointer.y - box.top) * scene.height) / box.height;
    // A bar is read wherever the pointer is over its column; a point, nearest in the plane.
    show(scene, nearestMark(scene.marks, x, scene.columns ? undefined : y));
  }

  // A frame's work: the pointer's point read out, or the stepped point placed again in the view
  // the frame now shows, and let go once its point has left that view.
  function onFrame() {
    pending = 0;
    if (readout.state === "pointed") {
      read();
      return;
    }
    if (readout.state !== "keyboard") return;
    const { scene, index } = readout;
    const mark = scene.marks[index];
    const view = visible(scene);
    const inView = mark.x >= view.left && mark.x <= view.right && mark.y >= view.top && mark.y <= view.bottom;
    if (scene === getScene() && inView) show(scene, index);
    else move("leave", HIDDEN);
  }

  /** @param {PointerEvent} event */
  function onPointerMove(event) {
    const pointer = { x: event.clientX, y: event.clientY };
    move("point", readout.state === "suspended" ? { state: "suspended", pointer } : { state: "pointed", pointer });
  }

  const leave = () => move("leave", readout.state === "suspended" ? { state: "suspended", pointer: null } : HIDDEN);
  const onScroll = () => move("scroll", readout);

  // Scroll a point the keys stepped to into the frame's view.
  /** @param {Scene} scene @param {Mark} mark */
  function reveal(scene, mark) {
    const svg = frame.querySelector("svg");
    if (!svg) return;
    const box = svg.getBoundingClientRect();
    const y = box.top - frame.getBoundingClientRect().top + (mark.y * box.height) / scene.height;
    if (y < 0 || y > frame.clientHeight) frame.scrollTop += y - frame.clientHeight / 2;
  }

  /** @param {KeyboardEvent} event */
  function onKeyDown(event) {
    if (event.key === "Escape") {
      leave();
      return;
    }
    const scene = getScene();
    const step = KEY_STEPS[event.key];
    const jump = event.key === "Home" || event.key === "End";
    if (!scene || scene.marks.length === 0 || (step === undefined && !jump)) return;
    event.preventDefault();
    // Positions in the scene's reading order, where it has one, and else in the marks' own.
    const order = scene.steps ?? null;
    const last = scene.marks.length - 1;
    const from = scene === shownIn && current >= 0 ? (order ? order.indexOf(current) : current) : -1;
    const at = event.key === "Home" ? 0 : event.key === "End" ? last
      : from < 0 ? (step > 0 ? 0 : last) : Math.max(0, Math.min(last, from + step));
    move("key", { state: "keyboard", scene, index: order ? order[at] : at });
  }

  frame.addEventListener("pointermove", onPointerMove);
  frame.addEventListener("pointerleave", leave);
  frame.addEventListener("keydown", onKeyDown);
  frame.addEventListener("blur", leave);
  frame.addEventListener("scroll", onScroll, { passive: true });
  return {
    suspend: () => void move("suspend", { state: "suspended", pointer: kept() }),
    rest() {
      const pointer = kept();
      if (pointer) move("resume", { state: "pointed", pointer });
      else move("rest", HIDDEN);
    },
    redraw: () => void move("redraw", readout.state === "keyboard" ? HIDDEN : readout),
    close: () => void move("close", HIDDEN),
    destroy() {
      if (pending) cancelAnimationFrame(pending);
      pending = 0;
      frame.removeEventListener("pointermove", onPointerMove);
      frame.removeEventListener("pointerleave", leave);
      frame.removeEventListener("keydown", onKeyDown);
      frame.removeEventListener("blur", leave);
      frame.removeEventListener("scroll", onScroll);
    },
  };
}
