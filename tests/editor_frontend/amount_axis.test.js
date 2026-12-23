// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import {
  amountAt,
  axisLabel,
  axisLabels,
  axisResolution,
  axisTicks,
  fromAxis,
  roundedAmount,
  toAxis,
} from "../../src/superglm/editor/app/chart/amount_axis.js";
import { decadeLabel, decadeTicks } from "../../src/superglm/editor/app/chart/ridges.js";
import { formatAmount } from "../../src/superglm/editor/app/distribution/line.js";

const LOG10 = { scale: "log10", min: -1.5, max: 6.2, clipped_below: false };
const LINEAR = { scale: "linear", min: -1200, max: 800, clipped_below: false };
const MINUS = "−";

test("axis maps invert", () => {
  for (const y of [1e-300, 0.37, 1, 42.5, 1e6, 3.3e250]) {
    const back = fromAxis(LOG10, toAxis(LOG10, y));
    const bound = 4 * Number.EPSILON * y * Math.max(1, Math.abs(Math.log(y)));
    assert.ok(Math.abs(back - y) <= bound, `${y}`);
  }
  assert.equal(toAxis(LOG10, 1000), 3);
  assert.equal(toAxis(LOG10, 0), -Infinity);
  assert.equal(toAxis(LOG10, -5), -Infinity);
  assert.equal(fromAxis(LOG10, -Infinity), 0);
  for (const y of [-1200, -0.5, 0, 17, 800]) {
    assert.equal(toAxis(LINEAR, y), y);
    assert.equal(fromAxis(LINEAR, toAxis(LINEAR, y)), y);
  }
});

test("log10 ticks and labels are the decades'", () => {
  for (const width of [120, 400, 900]) {
    assert.deepEqual(axisTicks(LOG10, width, 40), decadeTicks(LOG10, width, 40));
  }
  for (const e of [-4, -1, 0, 3, 7, 10]) {
    assert.equal(axisLabel(LOG10, e, "£"), decadeLabel(e, "£"));
  }
  assert.equal(roundedAmount(LOG10, 3000), 1000);
  assert.equal(roundedAmount(LOG10, 4e4), 1e5);
});

test("linear ticks and labels", () => {
  const ticks = axisTicks(LINEAR, 400, 60);
  assert.ok(ticks.length >= 3 && ticks.length <= 400 / 60 + 1, JSON.stringify(ticks));
  assert.ok(ticks.some((t) => t < 0) && ticks.includes(0));
  const step = (LINEAR.max - LINEAR.min) / 400;
  for (let i = 1; i < ticks.length; i++) assert.ok((ticks[i] - ticks[i - 1]) / step >= 60);
  const labels = ticks.map((t) => axisLabel(LINEAR, t, "£"));
  assert.ok(labels.filter((l) => l.startsWith(`${MINUS}£`)).length >= 1, labels.join(" "));
  assert.equal(axisLabel(LINEAR, -1200, "£"), `${MINUS}£1.2k`);
  assert.equal(axisLabel(LINEAR, -1000, "£"), `${MINUS}£1k`);
  assert.equal(axisLabel(LINEAR, 800, "£"), "£800");
  assert.equal(axisLabel(LINEAR, 0, "£"), "£0");
  assert.equal(axisLabel(LINEAR, -0, "£"), "£0");
  assert.equal(axisLabel(LINEAR, 2.5e6, null), "2.5m");
  assert.equal(axisLabel(LINEAR, -0.25, null), `${MINUS}0.25`);
  assert.equal(axisLabel(LINEAR, 15000, "$"), "$15k");
  assert.equal(roundedAmount(LINEAR, -1234), -1200);
  assert.equal(roundedAmount(LINEAR, 333), 400);
  assert.equal(roundedAmount(LINEAR, 0.0456), 0);
  assert.equal(roundedAmount(LINEAR, 0), 0);
});

/** @param {number} min @param {number} max @returns {import("../../src/superglm/editor/app/chart/amount_axis.js").AmountAxis} */
const linear = (min, max) => ({ scale: "linear", min, max, clipped_below: false });

test("a dragged amount follows the axis's span, not the size of its amounts", () => {
  // A location of 10,000 and a scale of 1: three significant figures of any amount here is 10,000.
  const narrow = linear(9996, 10004);
  assert.equal(axisResolution(narrow), 0.01);
  assert.deepEqual([9996, 9998.0012, 10000, 10002.128, 10004].map((t) => amountAt(narrow, t)), [9996, 9998, 10000, 10002.13, 10004]);
  assert.equal(roundedAmount(narrow, 10001.64), 10002);
  assert.equal(formatAmount(9998.25, "£", axisResolution(narrow)), "£9,998.25");
  assert.equal(formatAmount(-9998.25, "£", axisResolution(narrow)), `${MINUS}£9,998.25`);
  // Every pixel of a 1,000 px plot is its own amount, on spans of any size.
  for (const axis of [narrow, linear(-1200, 800), linear(-4e-30, 4e-30), linear(1e12, 1e12 + 3), linear(-7e200, 1e200)]) {
    const span = axis.max - axis.min;
    const amounts = Array.from({ length: 501 }, (_, i) => amountAt(axis, axis.min + (span * i) / 500));
    amounts.forEach((value, i) => {
      assert.ok(Math.abs(value - (axis.min + (span * i) / 500)) <= span / 500, `${axis.min}..${axis.max}`);
      if (i) assert.ok(value > amounts[i - 1], `${axis.min}..${axis.max} at ${i}`);
    });
  }
  // A log10 axis reads three significant figures wherever it lies.
  assert.equal(axisResolution(LOG10), 0);
  assert.equal(formatAmount(12345, null, 0), "12,300");
  assert.equal(amountAt(LOG10, 2), 100);
});

test("the ticks of a tiny or a vast linear axis keep their sign, size and unit", () => {
  const ticks = [-4e-30, -2e-30, 0, 2e-30, 4e-30];
  assert.deepEqual(axisLabels(linear(-4e-30, 4e-30), ticks, "£"),
    [`${MINUS}£4×10⁻³⁰`, `${MINUS}£2×10⁻³⁰`, "£0", "£2×10⁻³⁰", "£4×10⁻³⁰"]);
  for (const [min, max] of [[-4e-30, 4e-30], [1.2e-9, 1.8e-9], [-3e200, 2e200], [5e17, 9e17], [0, 5e-300]]) {
    const axis = linear(min, max);
    for (const width of [240, 400, 900]) {
      const labels = axisLabels(axis, axisTicks(axis, width, 50), "£");
      const shown = `${min}..${max}: ${labels.join(" | ")}`;
      assert.ok(labels.length >= 2, shown);
      assert.equal(new Set(labels).size, labels.length, shown);
      for (const label of labels) assert.match(label, /^(£0|−?£[\d.]+×10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)$/, shown);
    }
  }
});

/** The labels of an axis's ticks, each told the ticks' step. */
function tickLabels(axis, width = 400, gap = 60) {
  const ticks = axisTicks(axis, width, gap);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : undefined;
  return ticks.map((t) => axisLabel(axis, t, "£", step));
}

test("neighbouring linear ticks never read alike", () => {
  const spans = [
    [-1000.2, -999.8], // a GaussianLS row of location -1000 and scale 0.05
    [49990, 50010],
    [999.2, 1000.4],
    [-0.3, 0.2], // across zero
    [-1200, 800],
  ];
  for (const [min, max] of spans) {
    const axis = { scale: "linear", min, max, clipped_below: false };
    for (const width of [160, 400, 900]) {
      const labels = tickLabels(axis, width, 50);
      assert.ok(labels.length >= 2, `${min}..${max}: ${labels.join(" | ")}`);
      assert.equal(new Set(labels).size, labels.length, `${min}..${max}: ${labels.join(" | ")}`);
    }
  }
  const across = tickLabels({ scale: "linear", min: -0.3, max: 0.2, clipped_below: false });
  assert.ok(across.includes("£0"), across.join(" | "));
  assert.ok(across.some((l) => l.startsWith(`${MINUS}£0.`)), across.join(" | "));
  const narrow = { scale: "linear", min: 49990, max: 50010, clipped_below: false };
  const expected = ["£49.99k", "£49.995k", "£50k", "£50.005k", "£50.01k"];
  assert.deepEqual(tickLabels(narrow, 400, 80), expected);
  assert.equal(axisLabel(LINEAR, -1200, "£", 200), `${MINUS}£1.2k`);
  assert.equal(axisLabel(LINEAR, 999.8, "£", 0.2), "£999.8");
  assert.equal(axisLabel(LINEAR, 1000.2, "£", 0.2), "£1.0002k");
});

test("the unit is chosen after rounding", () => {
  assert.equal(axisLabel(LINEAR, 999.6, "£"), "£1k");
  assert.equal(axisLabel(LINEAR, 999999, "£"), "£1m");
  assert.equal(axisLabel(LINEAR, -999.6, "£"), `${MINUS}£1k`);
  assert.equal(axisLabel(LINEAR, 999.6, "£", 0.2), "£999.6");
});

test("a rounded amount is NaN where there is none", () => {
  for (const q of [0, -3, Number.NaN, Infinity]) {
    assert.ok(Number.isNaN(roundedAmount(LOG10, q)), `${q}`);
  }
  for (const q of [Number.NaN, Infinity, -Infinity]) {
    assert.ok(Number.isNaN(roundedAmount(LINEAR, q)), `${q}`);
  }
  assert.equal(roundedAmount(LOG10, 1e-300), 1e-300);
});

test("a linear axis writes every label in the one unit of its largest tick", () => {
  const cases = [
    [999.2, 1000.4, "k"],
    [-1000.4, -999.2, "k"],
    [-1200, 800, "k"],
    [0, 2.5e6, "m"],
    [-0.3, 0.2, ""],
  ];
  for (const [min, max, suffix] of cases) {
    const axis = { scale: "linear", min, max, clipped_below: false };
    for (const width of [160, 400, 900]) {
      const ticks = axisTicks(axis, width, 50);
      const labels = axisLabels(axis, ticks, "£");
      const shown = `${min}..${max}: ${labels.join(" | ")}`;
      assert.equal(new Set(labels).size, labels.length, shown);
      ticks.forEach((t, i) => {
        if (t === 0) assert.equal(labels[i], "£0", shown);
        else assert.match(labels[i], new RegExp(`^${MINUS}?£\\d[\\d.]*${suffix}$`), shown);
      });
    }
  }
  assert.deepEqual(axisLabels({ scale: "linear", min: 999.2, max: 1000.4 }, [999.6, 1000, 1000.4], "£"), [
    "£0.9996k",
    "£1k",
    "£1.0004k",
  ]);
  assert.deepEqual(axisLabels(LINEAR, [-1200, -800, -400, 0, 400, 800], null), [
    `${MINUS}1.2k`,
    `${MINUS}0.8k`,
    `${MINUS}0.4k`,
    "0",
    "0.4k",
    "0.8k",
  ]);
  assert.deepEqual(axisLabels(LINEAR, [5], "£"), ["£5"]);
  assert.deepEqual(axisLabels(LINEAR, [], "£"), []);
  const decades = axisTicks(LOG10, 400, 40);
  assert.deepEqual(axisLabels(LOG10, decades, "£"), decades.map((e) => decadeLabel(e, "£")));
});
