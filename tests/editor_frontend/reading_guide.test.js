// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { GRAPH_FACETS } from "../../src/superglm/editor/app/api/contracts.js";
import { bandLabel, checkScene, sceneMarkup } from "../../src/superglm/editor/app/chart/check_plots.js";
import { GRAPH_CATALOGUE } from "../../src/superglm/editor/app/state/graph_choice.js";
import { ANY_PARAMETER, GUIDES, guideDirection, guideParameter, hasGuide } from "../../src/superglm/editor/app/views/guide_content.js";
import {
  CLOSED_GUIDE, LINEUP_PANELS, READING_GUIDE, bindReadingGuide, guideMarkup, lineupMarkup, lineupPanels, lineupSeed,
  moveGuide, sketchMarkup,
} from "../../src/superglm/editor/app/views/reading_guide.js";
import { CHECK_FIXTURE as FIXTURE } from "./check_evidence.js";
import { graphPayload } from "./graph_payloads.js";
import { neutralCopy } from "./neutral_copy.js";

/** Every graph's kind, and every facet's a mode draws. */
const KINDS = [...GRAPH_CATALOGUE.map((entry) => entry.kind), ...Object.keys(GRAPH_FACETS)];
/** The guides whose band holds something other than a model that fits: a difference, or a luck line. */
const NOT_A_FIT_BAND = ["check_compare", "check_compare_threshold", "check_threshold_calibration"];
/** A guide's shape by its name. */
const shape = (kind, name) => GUIDES[kind].shapes.find((s) => s.name === name);
/** The text a guide's markup shows, its tags dropped. */
const shownText = (markup) => markup.replace(/<[^>]+>/g, " ").replace(/&#39;/g, "'").replace(/\s+/g, " ");

test("every graph has a guide: the band first, then at least four shapes, each with its own sketch, then sources", () => {
  assert.deepEqual(Object.keys(GUIDES).sort(), [...KINDS].sort());
  assert.deepEqual(KINDS.filter((kind) => !hasGuide(kind)), []);
  for (const kind of KINDS) {
    const guide = GUIDES[kind];
    assert.match(guide.band[0], /about 19 times in 20/, kind);
    // Edit against fit's band holds a difference, not a model that fits: outside it is a gap, not a miss. Calibration
    // by threshold's is a luck line, read above and below.
    if (!NOT_A_FIT_BAND.includes(kind)) assert.ok(guide.band.includes("Outside is evidence of a miss. Inside is no evidence either way."), kind);
    assert.ok(guide.band.some((line) => /judge how far, not only whether/.test(line)), kind);
    assert.ok(guide.shapes.length >= 4, kind);
    const sketches = guide.shapes.map((s) => {
      assert.ok(s.name && s.means && s.tryText, `${kind} ${s.name}`);
      const markup = sketchMarkup(guide.plot, s);
      assert.match(markup, /<path class="check-/, `${kind} ${s.name}`);
      assert.doesNotMatch(markup, /NaN|Infinity|undefined/, `${kind} ${s.name}`);
      return markup;
    });
    assert.equal(new Set(sketches).size, sketches.length, `${kind}: two shapes share a sketch`);
    assert.ok(guide.sources.length > 0, kind);
    const text = shownText(guideMarkup(kind, "CV", "widens"));
    const first = kind === "check_threshold_calibration" ? "The luck line" : "The band";
    const headings = [first, "Shapes", ...(guide.numbers ? ["The numbers"] : []), ...(guide.readings ? ["Readings"] : []), "Notes", "Sources"];
    const at = headings.map((heading) => text.indexOf(` ${heading} `));
    assert.ok(at.every((i, k) => i > 0 && (k === 0 || i > at[k - 1])), `${kind}: ${at}`);
  }
});

/** A sketch's path of `role`, as its points: each step's or line's [x, y], y down. */
const sketchPoints = (markup, role) => {
  const d = markup.match(new RegExp(`class="check-${role}" d="([^"]*)"`))?.[1] ?? "";
  const points = [];
  let [x, y] = [0, 0];
  for (const [, op, args] of d.matchAll(/([MLHV])([^MLHVZ]*)/g)) {
    const v = args.trim().split(/\s+/).map(Number);
    if (op === "M" || op === "L") [x, y] = v;
    else if (op === "H") x = v[0];
    else y = v[0];
    points.push([x, y, op]);
  }
  return points;
};

test("the mean guides: the band, the shapes, the numbers, then sources; six, five and seven shapes", () => {
  const counts = { check_mean: 6, check_exceedance: 5, check_compare: 7 };
  for (const [kind, count] of Object.entries(counts)) {
    const guide = GUIDES[kind];
    assert.equal(guide.shapes.length, count, kind);
    assert.ok(guide.numbers && guide.numbers.lead && guide.numbers.rows.length > 0, kind);
    const text = shownText(guideMarkup(kind, "CV", "widens"));
    const headings = ["The band", "Shapes", "The numbers", ...(kind === "check_compare" ? ["Readings"] : []), "Notes", "Sources"];
    const at = headings.map((heading) => text.indexOf(` ${heading} `));
    assert.ok(at.every((i, k) => i > 0 && (k === 0 || i > at[k - 1])), `${kind}: ${at}`);
    for (const [name] of guide.numbers.rows) assert.ok(text.includes(` ${name} `), `${kind} ${name}`);
  }
  assert.equal(GUIDES.check_exceedance.numbers.lead, "Brier score = MCB − DSC + UNC.");
  assert.match(GUIDES.check_mean.numbers.lead, /only better inputs raise discrimination/);
  assert.ok(GUIDES.check_mean.also.some((line) => line.startsWith("Calibrated is not the same as good")));
  assert.deepEqual(GUIDES.check_mean.numbers.rows.map(([name]) => name), ["MCB", "DSC", "UNC", "R*", "Pearson dispersion"]);
});

test("a staircase above the diagonal means the level is too low, and each staircase shape is drawn as it reads", () => {
  // Gneiting and Resin (2023), Definition 2.20: a step shows its rows' recalibrated value, so above the diagonal
  // its rows come in above their prediction.
  for (const kind of ["check_mean", "check_exceedance"]) {
    const above = shape(kind, "The whole staircase above the diagonal");
    assert.ok([0.1, 0.5, 0.9].every((x) => above.sketch(x) > x), kind);
    assert.match(above.means, kind === "check_mean" ? /the level is too low\. Below the diagonal, the level is too high/
      : /the chances are too low\. Below the diagonal, too high/);
    assert.match(shape(kind, "Top steps above the diagonal").means, /The highest (predictions|chances) are too low/);
    const flatter = shape(kind, "Flatter than the diagonal");
    const steeper = shape(kind, "Steeper than the diagonal");
    assert.ok(flatter.sketch(0.9) - flatter.sketch(0.1) < 0.8 && steeper.sketch(0.9) - steeper.sketch(0.1) > 0.8, kind);
    assert.match(flatter.means, /too far apart: the high ones too high, the low ones too low/);
    assert.match(steeper.means, /bunched/);
  }
  const svgY = (markup) => sketchPoints(markup, "line").map(([, y]) => y);
  // A sketch that falls is drawn flat where it would fall, as pool-adjacent-violators pools it.
  const falling = { name: "falling", means: "", tryText: "", sketch: (x) => 1 - x };
  for (const s of [...GUIDES.check_mean.shapes, falling]) {
    const markup = sketchMarkup("stair", s);
    const ys = svgY(markup);
    // Steps only rise: y falls on the page, step after step.
    const plotted = s.zero ? ys.slice(2) : ys;
    assert.ok(plotted.every((y, i) => i === 0 || y <= plotted[i - 1] + 1e-9), `${s.name}: ${ys}`);
    if (s.zero) {
      // The zero step sits in its strip below every plotted step and below the band.
      const band = sketchPoints(markup, "band").map(([, y]) => y);
      assert.ok(ys[0] > Math.max(...plotted) && ys[0] > Math.max(...band), `${ys}`);
    }
  }
  assert.ok(shape("check_mean", "A zero step").zero);
  assert.equal(GUIDES.check_mean.shapes.filter((s) => s.zero).length, 1);
});

test("Edit against fit's guide reads above zero as these rows preferring the edit, and gives readings, never keep or undo", () => {
  const guide = GUIDES.check_compare;
  const names = guide.shapes.map((s) => s.name);
  assert.deepEqual(names, ["Above zero everywhere", "Above zero in one range", "Crosses zero", "Hugs zero inside the band",
    "Below zero everywhere", "Below zero in one range", "Big swings, wide band"]);
  // The lower panel is original minus current: above zero, the current model scores lower.
  assert.match(guide.band[0], /original minus current, so above zero these rows prefer the current model/);
  for (const name of ["Above zero everywhere", "Above zero in one range"]) assert.match(shape("check_compare", name).means, /prefer the current model/);
  for (const name of ["Below zero everywhere", "Below zero in one range"]) assert.match(shape("check_compare", name).means, /prefer the original/);
  // Each shape's sketch sits on the side its name says, drawn above the zero line on the page when above zero.
  const side = (s) => {
    const markup = sketchMarkup("gain", s);
    const zero = sketchPoints(markup, "reference")[0][1];
    return sketchPoints(markup, "line").map(([, y]) => Math.sign(zero - y) * (Math.abs(zero - y) > 1 ? 1 : 0));
  };
  assert.ok(side(shape("check_compare", "Above zero everywhere")).every((v) => v === 1));
  assert.ok(side(shape("check_compare", "Below zero everywhere")).every((v) => v === -1));
  const range = side(shape("check_compare", "Below zero in one range"));
  assert.ok(range.includes(-1) && !range.includes(1));
  assert.ok(new Set(side(shape("check_compare", "Crosses zero"))).size === 3);
  // §7.13: three readings and the split, in place of advice to keep or undo the edit.
  assert.deepEqual(guide.readings.slice(0, 3).map((line) => line.split(":")[0]),
    ["Within luck", "A real gap where you edited", "A real gap where you did not edit"]);
  assert.match(guide.readings[3], /^Split the gap by/);
  const text = shownText(guideMarkup("check_compare", "CV", "widens"));
  assert.doesNotMatch(text, /\b(keep|undo)/i);
  // §7.5: a band that never clears zero is not "no difference" when t is large.
  assert.ok(guide.band.some((line) => /never clears zero is not "no difference" when the score line's t is large/.test(line)));
});

test("the threshold guides: the luck line or band first, six shapes each, the numbers, then sources", () => {
  for (const kind of ["check_threshold_calibration", "check_compare_threshold"]) {
    const guide = GUIDES[kind];
    assert.equal(guide.shapes.length, 6, kind);
    const text = shownText(guideMarkup(kind, "CV", "widens"));
    // Calibration by threshold draws a luck line, By threshold a band: each guide opens with its own.
    const first = kind === "check_threshold_calibration" ? "The luck line" : "The band";
    const headings = [first, "Shapes", "The numbers", ...(guide.readings ? ["Readings"] : []), "Notes", "Sources"];
    if (kind === "check_threshold_calibration") assert.doesNotMatch(text, /\bThe band\b/, kind);
    const at = headings.map((heading) => text.indexOf(` ${heading} `));
    assert.ok(at.every((i, k) => i > 0 && (k === 0 || i > at[k - 1])), `${kind}: ${at}`);
    for (const [name] of guide.numbers.rows) assert.ok(text.includes(` ${name} `), `${kind} ${name}`);
    assert.ok(guide.shapes.every((s) => sketchMarkup(guide.plot, s).includes('class="check-reference"')), kind);
  }
  const calibration = GUIDES.check_threshold_calibration;
  assert.match(calibration.band[0], /^Each threshold asks one question of every row: is the value at most this threshold\?/);
  assert.match(calibration.band[0], /most miscalibration a model whose distribution is right reaches by chance at each threshold, for the whole curve at once, about 19 times in 20/);
  assert.ok(calibration.band.includes("Above the luck line is evidence of a miss at those values; below is no evidence either way."));
  assert.ok(calibration.band.some((line) => /^On validation rows the luck line comes from simulating new data/.test(line)));
  assert.match(calibration.numbers.lead, /a rescale, or a better fitted \{param\}, lowers MCB\. Only better inputs raise discrimination\. CRPS on the thresholds = MCB − DSC \+ UNC\./);
  assert.deepEqual(calibration.numbers.rows.map(([name]) => name), ["MCB", "Luck", "p", "DSC", "UNC", "CRPS on the thresholds", "CRPS from the row scores"]);
  assert.ok(calibration.also.some((line) => line.startsWith("Calibrated is not the same as good") && /By threshold mode/.test(line)));
  assert.ok(calibration.also.some((line) => /far tail/.test(line) && /Exceedance reliability/.test(line)));
  // Counts are bars only where they are read at each count; the guides say so, as the views draw them.
  assert.ok(calibration.band.some((line) => /counts read at 200 thresholds a line on a log scale of 1 \+ count, from 0/.test(line)));
  assert.ok(GUIDES.check_compare_threshold.also.some((line) => /^For counts read at each count, .* both panels are bars; counts read at 200 thresholds are lines/.test(line)));
  // MCB is never negative, so it says where a chance is off and not which way: every shape's advice but the calm one's
  // ends by sending the reader to Exceedance reliability.
  for (const s of calibration.shapes.slice(1)) assert.match(s.tryText, /Exceedance reliability at that value shows which way\.$/, s.name);
  const sources = calibration.sources.join(" ");
  for (const author of ["Gneiting and Ranjan (2011)", "Arnold, Walz, Ziegel and Gneiting (2024)", "Dimitriadis, Gneiting and Jordan (2021)",
    "Gneiting and Resin (2023)", "Barnard's (1963)", "Myllymäki et al. (2017)", "Moran, Blei and Ranganath"]) assert.ok(sources.includes(author), author);
  const gain = GUIDES.check_compare_threshold.sources.join(" ");
  for (const author of ["Gneiting and Ranjan (2011)", "Gneiting and Raftery (2007)", "Arnold, Walz, Ziegel and Gneiting (2024)",
    "Montiel Olea and Plagborg-Møller (2019)", "Diebold and Mariano (1995)"]) assert.ok(gain.includes(author), author);
});

test("Calibration by threshold's shapes sit above the luck line exactly where their names say, and counts are bars", () => {
  const guide = GUIDES.check_threshold_calibration;
  assert.deepEqual(guide.shapes.map((s) => s.name), ["Below the luck line everywhere", "Above the luck line at high values",
    "Above the luck line at low values", "Above the luck line across the range", "A narrow spike at one value",
    "Counts: one bar above its luck tick"]);
  // High thresholds are the ones few rows pass: above the line there, the chances of large values are off.
  assert.match(shape("check_threshold_calibration", "Above the luck line at high values").means, /The chances of large values are off/);
  assert.match(shape("check_threshold_calibration", "Above the luck line at low values").means, /The chances of small values are off/);
  assert.match(shape("check_threshold_calibration", "Counts: one bar above its luck tick").means, /that many events, such as none/);
  // Where each amount sketch's line is above its luck line on the page (y down), along the axis from 0 to 1.
  const above = (s) => {
    const markup = sketchMarkup("luck", s);
    const [line, luck] = [sketchPoints(markup, "line"), sketchPoints(markup, "reference")];
    assert.equal(line.length, luck.length, s.name);
    return line.map(([x, y], i) => ({ at: (x - line[0][0]) / (line.at(-1)[0] - line[0][0]), above: y < luck[i][1] - 0.5 }));
  };
  const where = (s) => above(s).filter((p) => p.above).map((p) => p.at);
  assert.deepEqual(where(guide.shapes[0]), []);
  const high = where(guide.shapes[1]);
  assert.ok(high.length > 0 && Math.min(...high) > 0.6, `${high}`);
  const low = where(guide.shapes[2]);
  assert.ok(low.length > 0 && Math.max(...low) < 0.4, `${low}`);
  assert.ok(above(guide.shapes[3]).every((p) => p.above));
  const spike = where(guide.shapes[4]);
  assert.ok(spike.length > 0 && Math.max(...spike) - Math.min(...spike) < 0.12, `${spike}`);
  // Counts: a bar per count with its luck tick, and the bar at no events alone above its tick.
  const counts = guide.shapes[5];
  const markup = sketchMarkup("luck", counts);
  assert.doesNotMatch(markup, /class="check-line"/);
  const tops = sketchPoints(markup, "edited").filter(([, , op]) => op === "M").map(([, y]) => y);
  const ticks = sketchPoints(markup, "reference").filter(([, , op]) => op === "M").map(([, y]) => y);
  assert.equal(tops.length, counts.counts);
  assert.equal(ticks.length, counts.counts);
  assert.deepEqual(tops.map((y, i) => y < ticks[i]), [true, false, false, false, false, false]);
});

test("By threshold's guide reads above zero as these rows preferring the edit, its darker band apart, and never keep or undo", () => {
  const guide = GUIDES.check_compare_threshold;
  assert.deepEqual(guide.shapes.map((s) => s.name), ["Above zero in one range", "Below zero in one range", "Crosses zero",
    "Hugs zero inside the band", "The darker band clears zero, the pale one does not", "Big swings, wide band"]);
  assert.match(guide.band[0], /is the value at most this threshold\?/);
  assert.match(guide.band[0], /added up over every threshold, it is that model's CRPS\. Below is original minus current, so above zero these rows prefer the current model there/);
  assert.match(guide.band[0], /The pale band holds the difference at every threshold at once, about 19 times in 20; the darker band, each threshold alone\./);
  // §7.5: a band that never clears zero is not "no difference" when t is large.
  assert.ok(guide.band.some((line) => /never clears zero is not "no difference" when the CRPS line's t is large/.test(line)));
  assert.match(shape("check_compare_threshold", "Above zero in one range").means, /prefer the current model/);
  assert.match(shape("check_compare_threshold", "Below zero in one range").means, /prefer the original/);
  assert.match(shape("check_compare_threshold", "Crosses zero").means, /trade-off between low and high values/);
  // Each band's lower edge, as heights above the zero line: the darker one clears zero at its peak, the pale one never.
  const darker = shape("check_compare_threshold", "The darker band clears zero, the pale one does not");
  const markup = sketchMarkup("gain", darker);
  const zero = sketchPoints(markup, "reference")[0][1];
  const lowerEdge = (role) => {
    const points = sketchPoints(markup, role);
    return points.slice(Math.ceil(points.length / 2)).map(([, y]) => zero - y);
  };
  assert.ok(Math.max(...lowerEdge("band-inner")) > 1, "the darker band's lower edge rises above zero");
  assert.ok(Math.max(...lowerEdge("band")) < -1, "the pale band's lower edge stays below zero");
  // Only that shape draws a darker band, and Edit against fit's sketches draw none.
  assert.equal(guide.shapes.filter((s) => sketchMarkup("gain", s).includes('class="check-band-inner"')).length, 1);
  assert.ok(GUIDES.check_compare.shapes.every((s) => !sketchMarkup("gain", s).includes("band-inner")));
  // §7.13: Edit against fit's readings and the split, in place of advice to keep or undo the edit.
  assert.deepEqual(guide.readings, GUIDES.check_compare.readings);
  const text = shownText(guideMarkup("check_compare_threshold", "CV", "widens"));
  assert.doesNotMatch(text, /\b(keep|undo)/i);
});

test("the directions are the sources': rising PIT bars and a Q-Q or worm above its line mean the Mean is too low", () => {
  // Säilynoja, Bürkner and Vehtari (2022), section 4.1.1; Gneiting et al. (2007), section 3.1.
  const rising = shape("check_pit", "Rising to the right");
  assert.match(rising.means, /the predicted Mean is too low/);
  assert.ok(rising.sketch(0.95) > rising.sketch(0.05));
  assert.match(shape("check_pit", "Falling to the right").means, /the predicted Mean is too high/);
  assert.match(shape("check_pit", "U: both ends high").means, /too narrow, so \{param\} is \{low\}/);
  assert.match(shape("check_pit", "Hump: the middle high").means, /too wide, so \{param\} is \{high\}/);
  // van Buuren (2007), Table 1, with deviation = observed - expected.
  const above = shape("check_qq", "Shifted above the line");
  assert.match(above.means, /the predicted Mean is too low/);
  assert.ok(above.sketch(0) > 0);
  const steeper = shape("check_qq", "Steeper than the line");
  assert.match(steeper.means, /too narrow, so \{param\} is \{low\}/);
  assert.ok(steeper.sketch(2) > 2 && steeper.sketch(-2) < -2);
  assert.match(shape("check_qq", "S: low end below, high end above").means, /tails are heavier/);
  assert.match(shape("check_qq", "Bowed: both ends above, middle below").means, /Right-skewed/);
  const worm = shape("check_worm", "Above 0 throughout");
  assert.match(worm.means, /the predicted Mean is too low/);
  assert.ok(worm.sketch(0) > 0);
  assert.match(shape("check_worm", "Rising to the right").means, /too narrow, so \{param\} is \{low\}/);
  assert.match(shape("check_worm", "A U").means, /more right-skewed/);
  assert.match(shape("check_worm", "An S, low end down").means, /heavier/);
  // A residual above 0 is a value above its prediction.
  assert.match(shape("check_residuals", "Mean row above 0 in some bins").means, /the predicted Mean is too low/);
});

test("the guides use neutral words and name the model's own second parameter", () => {
  const snapshot = (labels) => ({ terms: {}, spread_parameters: labels.map((label) => ({ parameter: label, label, raising: "widens" })) });
  assert.equal(guideParameter(snapshot(["CV"])), "CV");
  assert.equal(guideParameter(snapshot(["CV", "Shape"])), "CV or Shape");
  // A SuperGLM's snapshot names none.
  assert.equal(guideParameter(snapshot([])), ANY_PARAMETER);
  assert.equal(guideParameter({ terms: {} }), ANY_PARAMETER);
  assert.equal(guideParameter(null), ANY_PARAMETER);
  for (const param of ["CV", "Overdispersion"]) {
    for (const kind of KINDS) {
      const text = shownText(guideMarkup(kind, param, "widens"));
      assert.deepEqual(neutralCopy(text), [], `${kind} ${param}`);
      assert.doesNotMatch(text, /\b(average|spread)\b/i, kind);
      assert.doesNotMatch(text, /\{param\}/, kind);
    }
    assert.match(shownText(guideMarkup("check_pit", param, "widens")), new RegExp(`too narrow, so ${param} is too low`));
    assert.match(shownText(guideMarkup("check_worm", param, "widens")), new RegExp(`${param} is too low there`));
  }
});

// What each guide says when the distributions are too narrow or too wide, written out for a parameter that widens
// them as it rises (CV), one that narrows them (LogLogistic's Shape: with scale 1 and shape 2 the residual SD is 1.72
// under a predicted shape of 4, and 2.02 under 5), and a model whose spread parameters state no one way.
const TURNED = [
  ["check_pit", [
    ["too narrow, so CV is too low.", "too narrow, so Shape is too high.", "too narrow, so Skew is off."],
    ["Raise CV, or give CV the input whose SD row is above 1.", "Lower Shape, or give Shape the input whose SD row is above 1.",
      "Change Skew, or give Skew the input whose SD row is above 1."],
    ["too wide, so CV is too high.", "too wide, so Shape is too low.", "too wide, so Skew is off."],
    ["Lower CV, or give CV the input whose SD row is below 1.", "Raise Shape, or give Shape the input whose SD row is below 1.",
      "Change Skew, or give Skew the input whose SD row is below 1."],
  ]],
  ["check_qq", [
    ["too narrow, so CV is too low.", "too narrow, so Shape is too high.", "too narrow, so Skew is off."],
    ["Raise CV, or give it the input", "Lower Shape, or give it the input", "Change Skew, or give it the input"],
    ["too wide, so CV is too high.", "too wide, so Shape is too low.", "too wide, so Skew is off."],
    ["Lower CV, or give it the input", "Raise Shape, or give it the input", "Change Skew, or give it the input"],
  ]],
  ["check_calibration", [
    ["too narrow, so CV is too low.", "too narrow, so Shape is too high.", "too narrow, so Skew is off."],
    ["too wide, so CV is too high.", "too wide, so Shape is too low.", "too wide, so Skew is off."],
  ]],
  ["check_residuals", [
    ["in those bins: CV is too low there.", "in those bins: Shape is too high there.", "in those bins: Skew is off there."],
    ["or raise its CV curve over those bins.", "or lower its Shape curve over those bins.", "or change its Skew curve over those bins."],
    ["in those bins: CV is too high there.", "in those bins: Shape is too low there.", "in those bins: Skew is off there."],
    ["Lower that input's CV curve", "Raise that input's Shape curve", "Change that input's Skew curve"],
  ]],
  ["check_worm", [
    ["so CV is too low there. Falling: too wide, CV too high.", "so Shape is too high there. Falling: too wide, Shape too low.",
      "so Skew is off there. Falling: too wide, Skew off."],
  ]],
];

test("each guide's advice turns with the way its parameter moves the spread, and names none where no one way holds", () => {
  const cases = [["CV", "widens"], ["Shape", "narrows"], ["Skew", null]];
  for (const [kind, lines] of TURNED) {
    for (const [c, [param, direction]] of cases.entries()) {
      const text = shownText(guideMarkup(kind, param, direction));
      assert.doesNotMatch(text, /\{\w+\}/, `${kind} ${direction}`);
      for (const line of lines) assert.ok(text.includes(line[c]), `${kind} ${direction}: ${line[c]}`);
    }
  }
  // Every guide that gives this advice is covered.
  const advising = KINDS.filter((kind) => GUIDES[kind].shapes.some((s) => /\{(low|high|raise|lower|Raise|Lower)\}/.test(s.means + s.tryText)));
  assert.deepEqual(advising.sort(), TURNED.map(([kind]) => kind).sort());
});

test("the way the second parameter moves the spread is the one its family's parameters state", () => {
  const snapshot = (ways) => ({ terms: {}, spread_parameters: ways.map((raising, i) => ({ parameter: `p${i}`, label: `P${i}`, raising })) });
  assert.equal(guideDirection(snapshot(["widens", "widens"])), "widens");
  assert.equal(guideDirection(snapshot(["narrows"])), "narrows");
  // Spread parameters that disagree, or state no one way, give advice with no direction.
  assert.equal(guideDirection(snapshot(["widens", "narrows"])), null);
  assert.equal(guideDirection(snapshot(["widens", "neither"])), null);
  assert.equal(guideDirection(snapshot(["neither"])), null);
  assert.equal(guideDirection(snapshot([null])), null);
  // Where the snapshot names none (a SuperGLM) the guide names CV or Overdispersion, which both widen.
  assert.equal(guideDirection(snapshot([])), "widens");
  assert.equal(guideDirection(null), "widens");
});

test("a Shape no term shows still names the advice: LogLogistic's PIT U says Shape is too high, lower it", () => {
  // A LogLogisticLSS with scale('x') and an intercept-only shape(): its one term is the Scale's.
  const snapshot = {
    terms: { "scale:x": { parameter: "scale", parameter_label: "Scale", parameter_role: "average", parameter_raising: null } },
    spread_parameters: [{ parameter: "shape", label: "Shape", raising: "narrows" }],
  };
  const text = shownText(guideMarkup("check_pit", guideParameter(snapshot), guideDirection(snapshot)));
  assert.ok(text.includes("too narrow, so Shape is too high."), text);
  assert.ok(text.includes("Lower Shape, or give Shape the input whose SD row is above 1."), text);
  assert.doesNotMatch(text, /CV or Overdispersion/);
});

test("the lineup is the same for a seed, and hides this plot at the seeded place among draws from a model that fits", () => {
  const qq = FIXTURE.wrong.check_qq.models.edited;
  const seed = lineupSeed("check_qq", 7);
  assert.equal(lineupSeed("check_qq", 7), seed);
  assert.notEqual(lineupSeed("check_qq", 8), seed);
  assert.notEqual(lineupSeed("check_pit", 7), seed);
  const first = lineupPanels("check_qq", qq, seed);
  assert.deepEqual(lineupPanels("check_qq", qq, seed), first);
  assert.equal(first.panels.length, LINEUP_PANELS);
  assert.deepEqual(first.panels[first.real], qq.observed);
  for (const [p, values] of first.panels.entries()) {
    if (p === first.real) continue;
    assert.equal(values.length, qq.observed.length);
    // Order statistics at increasing ranks, near their expected values.
    assert.ok(values.every((v, i) => Number.isFinite(v) && (i === 0 || v >= values[i - 1])), `panel ${p}`);
    const gaps = values.map((v, i) => Math.abs(v - qq.theoretical[i])).sort((a, b) => a - b);
    assert.ok(gaps[Math.floor(gaps.length / 2)] < 0.15, `panel ${p}: median gap ${gaps[Math.floor(gaps.length / 2)]}`);
  }
  // The place is the seed's, not a fixed one.
  const places = new Set(Array.from({ length: 200 }, (_, token) => lineupPanels("check_qq", qq, lineupSeed("check_qq", token)).real));
  assert.equal(places.size, LINEUP_PANELS);
  const pit = FIXTURE.wrong.check_pit.models.edited;
  const counts = lineupPanels("check_pit", pit, seed);
  assert.deepEqual(counts.panels[counts.real], pit.counts);
  const rows = pit.counts.reduce((a, b) => a + b, 0);
  for (const panel of counts.panels) assert.equal(panel.reduce((a, b) => a + b, 0), rows);
  assert.notDeepEqual(counts.panels[(counts.real + 1) % LINEUP_PANELS], pit.counts);
});

test("the lineup's slot: a button, then nine plots and Reveal, then this plot marked", () => {
  const body = FIXTURE.wrong.check_qq.models.edited;
  const seed = lineupSeed("check_qq", 1);
  const { real } = lineupPanels("check_qq", body, seed);
  const closed = lineupMarkup("check_qq", "open", body, seed);
  assert.match(closed, /data-guide-event="show"[^>]*>Show plots from a model that fits</);
  assert.doesNotMatch(closed, /<figure/);
  const shown = lineupMarkup("check_qq", "lineup", body, seed);
  assert.equal(shown.match(/<figure/g).length, LINEUP_PANELS);
  assert.match(shown, /data-guide-event="reveal"/);
  assert.match(shown, /its parameters taken as exact/);
  assert.doesNotMatch(shown, /is-revealed|this plot</);
  const revealed = lineupMarkup("check_qq", "revealed", body, seed);
  assert.equal(revealed.match(/is-revealed/g).length, 1);
  assert.match(revealed, new RegExp(`<figcaption>${real + 1} · this plot</figcaption>`));
  assert.match(revealed, new RegExp(`Plot ${real + 1} is this one.`));
  assert.match(lineupMarkup("check_qq", "open", null, seed), /disabled/);
});

test("a split of one row draws all nine lineup plots on finite coordinates", () => {
  // The Q-Q body of one residual of 0.5, as qq_from_residuals sends it: one point at 0.
  const qq = {
    n: 1, alpha: 0.05, local_level: 0.05, index: [0], theoretical: [0], observed: [0.5],
    band_lower: [-1.9599639845400545], band_upper: [1.959963984540054], available: true, reason: null, flagged: false, outside: 0, cells: 1,
  };
  const markup = lineupMarkup("check_qq", "lineup", qq, lineupSeed("check_qq", 3));
  const plots = [...markup.matchAll(/<svg[^>]*>(.*?)<\/svg>/g)].map((m) => m[1]);
  assert.equal(plots.length, LINEUP_PANELS);
  for (const plot of plots) {
    const numbers = [...plot.matchAll(/ d="([^"]*)"/g)].flatMap((m) => m[1].match(/[^MLHVZaz\s]+/g) ?? []);
    assert.ok(numbers.length > 0);
    assert.ok(numbers.every((v) => Number.isFinite(Number(v))), plot);
    // The one point is drawn inside its panel's box.
    const [x, y] = plot.match(/class="check-edited" d="M([^ ]+) ([^a]+)a/).slice(1).map(Number);
    assert.ok(x > 0 && x < 104 && y > 0 && y < 78, plot);
  }
});

test("the guide's lifecycle: each move in its table and nothing else", () => {
  assert.deepEqual(READING_GUIDE.moves, {
    closed: { open: "open" },
    open: { close: "closed", show: "lineup" },
    lineup: { close: "closed", hide: "open", reveal: "revealed" },
    revealed: { close: "closed", hide: "open", renew: "lineup" },
  });
  const at = {
    closed: CLOSED_GUIDE,
    open: moveGuide(CLOSED_GUIDE, "open", "check_qq"),
  };
  at.lineup = moveGuide(at.open, "show");
  at.revealed = moveGuide(at.lineup, "reveal", "check_qq", 7);
  for (const state of READING_GUIDE.states) {
    assert.equal(at[state].state, state);
    for (const event of READING_GUIDE.events) {
      const to = READING_GUIDE.next(state, event);
      const next = moveGuide(at[state], event, "check_qq", 7);
      if (to === null) assert.equal(next, at[state], `${state} --${event}`);
      else {
        const revision = to === "revealed" ? 7 : null;
        assert.deepEqual(next, to === "closed" ? CLOSED_GUIDE : { state: to, kind: "check_qq", revision }, `${state} --${event}`);
      }
    }
  }
  // Opening names the graph it opens on; a guide on nothing does not open.
  assert.equal(moveGuide(CLOSED_GUIDE, "open", null), CLOSED_GUIDE);
});

/** A minimal element: attributes, listeners, focus, and the queries the guide makes. */
class FakeElement {
  constructor(attrs = {}) {
    this.attrs = new Map(Object.entries(attrs));
    this.listeners = new Map();
    this.dataset = {};
    this.hidden = false;
    this.html = "";
    this.parts = {};
    this.focused = 0;
    this.ownerDocument = { activeElement: null };
  }
  get innerHTML() { return this.html; }
  set innerHTML(value) { this.html = value; }
  setAttribute(name, value) { this.attrs.set(name, String(value)); }
  getAttribute(name) { return this.attrs.get(name) ?? null; }
  addEventListener(type, listener) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]); }
  dispatch(type, event = {}) { for (const listener of this.listeners.get(type) ?? []) listener({ target: this, ...event }); }
  querySelector(selector) { return this.parts[selector] ?? null; }
  closest(selector) { return this.matches?.(selector) ? this : null; }
  contains() { return false; }
  focus() { this.focused += 1; }
}

/** The header's button and the side panel, bound to a guide that reads `model()`. */
function mountGuide(model) {
  globalThis.Element = FakeElement;
  globalThis.HTMLElement = FakeElement;
  const button = new FakeElement();
  const panel = new FakeElement();
  panel.hidden = true;
  const heading = new FakeElement();
  const slot = new FakeElement();
  panel.parts = { "#readingGuideTitle": heading, "[data-lineup-slot]": slot };
  /** A press inside the panel on a control matching `selector`, with `data`. */
  const press = (selector, data = {}) => {
    const target = new FakeElement();
    target.matches = (asked) => asked === selector;
    target.dataset = data;
    panel.dispatch("click", { target });
  };
  const guide = bindReadingGuide({ button, panel }, { read: model });
  return { button, panel, heading, slot, guide, press };
}

test("the guide opens only on its button or its Help link, never by itself, and Escape or × closes it with focus back", () => {
  let model = { kind: "check_qq", param: "CV", direction: "widens", body: FIXTURE.wrong.check_qq.models.edited, revision: 5 };
  const dom = mountGuide(() => model);
  const { button, panel, heading, slot, guide, press } = dom;
  // Nothing but a press or a key opens it: no hover, focus or pointer listener anywhere.
  assert.deepEqual([...button.listeners.keys()].sort(), ["click", "keydown"]);
  assert.deepEqual([...panel.listeners.keys()].sort(), ["click", "keydown"]);
  // Landing on a check, and every redraw of it, leaves it closed.
  guide.sync();
  guide.sync();
  assert.equal(guide.state().state, "closed");
  assert.equal(panel.hidden, true);
  assert.equal(button.hidden, false);
  button.dispatch("click");
  assert.deepEqual(guide.state(), { state: "open", kind: "check_qq", revision: null });
  assert.equal(button.getAttribute("aria-pressed"), "true");
  assert.equal(panel.hidden, false);
  assert.match(panel.innerHTML, /Reading guide.*Q-Q plot/);
  assert.equal(heading.focused, 1);
  assert.match(slot.innerHTML, /Show plots from a model that fits/);
  press("[data-guide-event]", { guideEvent: "show" });
  assert.equal(guide.state().state, "lineup");
  assert.equal(slot.innerHTML.match(/<figure/g).length, LINEUP_PANELS);
  press("[data-guide-event]", { guideEvent: "reveal" });
  assert.deepEqual(guide.state(), { state: "revealed", kind: "check_qq", revision: 5 });
  // Escape inside it closes it, and focus goes back to its button.
  panel.dispatch("keydown", { key: "Escape" });
  assert.equal(guide.state().state, "closed");
  assert.equal(panel.hidden, true);
  assert.equal(button.getAttribute("aria-pressed"), "false");
  assert.equal(button.focused, 1);
  // A press of the button again closes it; so does its ×.
  button.dispatch("click");
  button.dispatch("click");
  assert.equal(guide.state().state, "closed");
  button.dispatch("click");
  press("[data-guide-close]");
  assert.equal(guide.state().state, "closed");
  assert.equal(button.focused, 2);
  // The Help link opens it on its check; the view moving to another graph closes it.
  guide.open("check_qq");
  assert.equal(guide.state().state, "open");
  model = { ...model, kind: "check_pit" };
  guide.sync();
  assert.equal(guide.state().state, "closed");
  model = null;
  guide.sync();
  assert.equal(button.hidden, true);
});

test("the lineup is seeded by the answer it draws, and a revealed lineup is offered again unrevealed on a new model's answer", () => {
  const body = FIXTURE.wrong.check_qq.models.edited;
  let model = { kind: "check_qq", param: "CV", direction: "widens", body, revision: 7 };
  const { slot, guide, press } = mountGuide(() => model);
  guide.open("check_qq");
  press("[data-guide-event]", { guideEvent: "show" });
  press("[data-guide-event]", { guideEvent: "reveal" });
  const named = (rev) => `Plot ${lineupPanels("check_qq", body, lineupSeed("check_qq", rev)).real + 1} is this one.`;
  assert.ok(slot.innerHTML.includes(named(7)));
  // Redrawn on the same answer, it stays revealed.
  guide.sync();
  assert.equal(guide.state().state, "revealed");
  // A new model's answer: the nine plots again, at that answer's seed, with Reveal and nothing marked.
  model = { ...model, body: structuredClone(body), revision: 8 };
  guide.sync();
  assert.deepEqual(guide.state(), { state: "lineup", kind: "check_qq", revision: null });
  assert.match(slot.innerHTML, /data-guide-event="reveal"/);
  assert.doesNotMatch(slot.innerHTML, /is this one|is-revealed/);
  press("[data-guide-event]", { guideEvent: "reveal" });
  assert.ok(slot.innerHTML.includes(named(8)));
});

test("every large view but Actual over expected labels its band inside the view, beside the band where it covers fewest marks", () => {
  const box = { width: 900, height: 560 };
  const payloads = {
    check_qq: FIXTURE.wrong.check_qq, check_pit: FIXTURE.wrong.check_pit, check_calibration: FIXTURE.wrong.check_calibration,
    check_residuals: graphPayload("check_residuals", "wrong"), check_residual_map: graphPayload("check_residual_map", "wrong"),
    check_worm: graphPayload("check_worm", "wrong"),
  };
  for (const [kind, payload] of Object.entries(payloads)) {
    const scene = checkScene(kind, payload, box, { compare: false, highlight: false });
    assert.ok(scene.band, kind);
    const { x, y, width, height } = scene.band;
    assert.ok(x >= 0 && y >= 0 && x + width <= scene.width && y + height <= scene.height, `${kind} ${JSON.stringify(scene.band)}`);
    assert.ok(sceneMarkup(scene).includes(`<g class="check-band-label" tabindex="0" role="img" aria-label="${scene.band.text}"`
      + ` data-help-control="band"><rect class="check-band-label-box" x="${x}" y="${y}"`), kind);
    assert.equal(checkScene(kind, payload, { width: 160, height: 62, thumb: true }, { compare: false, highlight: false }).band, undefined);
  }
  assert.equal(checkScene("check_ae", FIXTURE.wrong.check_ae, box, { compare: false, highlight: false }).band, undefined);
  // A strip of a band across a plot: the label sits above it, unless the marks are there.
  const rect = { left: 0, top: 0, right: 300, bottom: 200 };
  const strip = [[[0, 80], [300, 80]], [[0, 120], [300, 120]]];
  const above = bandLabel(rect, ...strip, []);
  assert.ok(above.y + above.height <= 80);
  const marks = Array.from({ length: 30 }, (_, i) => ({ x: 10 * i, y: 70 }));
  const below = bandLabel(rect, ...strip, marks);
  assert.ok(below.y >= 120, JSON.stringify(below));
  // A band too short for the box has none.
  assert.equal(bandLabel(rect, [[0, 80], [40, 80]], [[0, 120], [40, 120]], []), null);
});

test("a zoomed Q-Q plot labels its band exactly when the band shows", () => {
  const box = { width: 820, height: 520 };
  const bandDrawn = (scene) => scene.layers.some((layer) => layer.role === "band" && layer.d !== "");
  // Zoomed between two of the band's points, the band fills the view's width: it has its label.
  const between = checkScene("check_qq", FIXTURE.calm.check_qq, box, { compare: false, highlight: false, domain: { x: [2.337, 2.447], y: null } });
  assert.ok(bandDrawn(between));
  assert.ok(between.band, "a band across the view is labelled");
  const { x, y, width, height } = between.band;
  assert.ok(x >= 0 && y >= 0 && x + width <= between.width && y + height <= between.height, JSON.stringify(between.band));
  // Zoomed above the band, no band shows, and no label does.
  const above = checkScene("check_qq", FIXTURE.wrong.check_qq, box, { compare: false, highlight: false, domain: { x: [-1, 1], y: [2, 3] } });
  assert.equal(bandDrawn(above), false);
  assert.equal(above.band, undefined, "no label without a band");
});
