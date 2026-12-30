// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { toAxis } from "../../src/superglm/editor/app/chart/amount_axis.js";
import { meanAboveZero, medianAboveZero } from "../../src/superglm/editor/app/distribution/families.js";
import {
  COUNT_REACH,
  TABLE_PROBABILITY_MIN,
  tabulatedCountLaw,
  tabulatedLaw,
} from "../../src/superglm/editor/app/distribution/tabulated.js";

// Written by tests/test_editor_tabulated_fixtures.py: each case's law table and its family's
// quantile, cdf, survival function and log10 density at 40 probes inside the knots.
const FIXTURE = JSON.parse(
  readFileSync(new URL("./fixtures/tabulated_laws.json", import.meta.url), "utf8")
);
const EPS = Number.EPSILON;
const SMALLEST_NORMAL = 2 ** -1022;
const logit = (p) => Math.log(p) - Math.log1p(-p);
const lawOfCase = (c) => tabulatedLaw(c.table, c.scale);
const caseNamed = (name) => FIXTURE.cases.find((c) => c.name === name);

/** The largest error over every case, by the family's class name, for the report. */
function worstByFamily(errors) {
  const worst = {};
  for (const [name, error] of errors) {
    const family = name.split("[")[0];
    worst[family] = Math.max(worst[family] ?? 0, error);
  }
  return worst;
}

test("tabulated quantile, cdf and sf meet the printed precision on every family", () => {
  const quantileErrors = [];
  const chanceErrors = [];
  let quantiles = 0;
  let tails = 0;
  for (const c of FIXTURE.cases) {
    const law = lawOfCase(c);
    const { zero } = c.table;
    let worstQ = 0;
    let worstU = 0;
    for (const probe of c.probes) {
      const label = `${c.name} u=${probe.u}`;
      if (probe.p >= TABLE_PROBABILITY_MIN && probe.p <= 1 - TABLE_PROBABILITY_MIN) {
        const q = law.quantile(probe.p);
        const error =
          c.scale === "log10"
            ? Math.abs(q - probe.q) / probe.q
            : Math.abs(q - probe.q) / Math.max(Math.abs(probe.q), c.iqr);
        assert.ok(error <= FIXTURE.bound, `${label}: quantile ${q} vs ${probe.q}`);
        worstQ = Math.max(worstQ, error);
        quantiles += 1;
      }
      const below = (law.cdf(probe.q) - zero) / (1 - zero);
      const want = (probe.cdf - zero) / (1 - zero);
      const chance = Math.abs(logit(below) - logit(want));
      assert.ok(chance <= FIXTURE.bound, `${label}: cdf ${below} vs ${want}`);
      worstU = Math.max(worstU, chance);
      if (probe.u > 0) {
        const above = law.sf(probe.q) / (1 - zero);
        const tail = Math.abs(logit(above) - logit(probe.sf / (1 - zero)));
        assert.ok(tail <= FIXTURE.bound, `${label}: sf ${above} vs ${probe.sf / (1 - zero)}`);
        worstU = Math.max(worstU, tail);
        tails += 1;
      }
    }
    assert.ok(Number.isFinite(law.median) && Number.isFinite(law.mode), c.name);
    quantileErrors.push([c.name, worstQ]);
    chanceErrors.push([c.name, worstU]);
  }
  assert.ok(quantiles > 30 * FIXTURE.cases.length && tails > 15 * FIXTURE.cases.length);
  console.log("quantile", JSON.stringify(worstByFamily(quantileErrors)));
  console.log("chance", JSON.stringify(worstByFamily(chanceErrors)));
});

test("tabulated density follows the family", () => {
  const errors = [];
  for (const c of FIXTURE.cases) {
    const law = lawOfCase(c);
    const axis = { scale: c.scale };
    let worst = 0;
    for (const probe of c.probes) {
      const got = law.log10Density(toAxis(axis, probe.q));
      const error = Math.abs(10 ** (got - probe.log10_density) - 1);
      assert.ok(error <= 1e-2, `${c.name} u=${probe.u}: ${got} vs ${probe.log10_density}`);
      worst = Math.max(worst, error);
    }
    errors.push([c.name, worst]);
  }
  console.log("density", JSON.stringify(worstByFamily(errors)));
});

test("cdf inverts quantile", () => {
  for (const c of FIXTURE.cases) {
    const law = lawOfCase(c);
    const { zero } = c.table;
    for (let i = 0; i <= 56; i++) {
      const p = zero + (1 - zero) / (1 + Math.exp(-(-13.8 + (27.6 * i) / 56)));
      if (!(p > zero && p >= TABLE_PROBABILITY_MIN && p <= 1 - TABLE_PROBABILITY_MIN)) continue;
      const q = law.quantile(p);
      // Below the smallest normal number a quantile has lost its relative precision.
      if (c.scale === "log10" && !(q >= SMALLEST_NORMAL)) continue;
      const back = (law.cdf(q) - zero) / (1 - zero);
      const error = Math.abs(logit(back) - logit((p - zero) / (1 - zero)));
      assert.ok(error <= 1e-9, `${c.name} p=${p}: cdf ${back}, error ${error}`);
    }
  }
});

test("a tabulated atom reads zero inside it", () => {
  const c = caseNamed("TweedieLSS[1.0, 2.0, 1.5]");
  const law = lawOfCase(c);
  const { zero } = c.table;
  assert.ok(zero > 0.3);
  assert.equal(law.zero, zero);
  assert.equal(law.quantile(zero / 2), 0);
  assert.equal(law.quantile(zero), 0);
  assert.ok(law.quantile(zero + 1e-3) > 0);
  assert.equal(law.cdf(0), zero);
  assert.equal(law.sf(0), 1 - zero);
  assert.equal(law.cdf(-1), 0);
  assert.equal(law.sf(-1), 1);
  assert.equal(law.log10Density(-Infinity), -Infinity);
});

test("an infinite mean is Infinity and an unknown one NaN", () => {
  const { table, scale } = caseNamed("LomaxLSS[1000.0, 1.1]");
  assert.equal(tabulatedLaw(table, scale).mean, table.mean);
  assert.equal(tabulatedLaw({ ...table, mean: "infinite" }, scale).mean, Infinity);
  assert.ok(Number.isNaN(tabulatedLaw({ ...table, mean: null }, scale).mean));
});

test("extrapolation past the knots stays monotone", () => {
  for (const c of FIXTURE.cases) {
    const law = lawOfCase(c);
    const { t } = c.table;
    const axis = { scale: c.scale };
    const span = t[t.length - 1] - t[0];
    // Amounts from well below the first knot to well above the last, through both ends.
    const ts = Array.from({ length: 81 }, (_, i) => t[0] - span + (3 * span * i) / 80);
    let previous = { cdf: -Infinity, sf: Infinity };
    for (const x of ts) {
      const y = c.scale === "log10" ? 10 ** x : x;
      if (c.scale === "log10" && !(y > 0 && Number.isFinite(y))) continue;
      const cdf = law.cdf(y);
      const sf = law.sf(y);
      assert.ok(cdf >= previous.cdf && sf <= previous.sf, `${c.name} t=${x}`);
      assert.ok(Math.abs(cdf + sf - 1) <= 4 * EPS, `${c.name} t=${x}: ${cdf} + ${sf}`);
      assert.ok(Number.isFinite(law.log10Density(toAxis(axis, y))), `${c.name} t=${x}`);
      previous = { cdf, sf };
    }
    // The quantile is monotone over its whole domain, extrapolated ends included.
    let last = -Infinity;
    for (let i = 0; i <= 200; i++) {
      const step = ((1 - 2 * TABLE_PROBABILITY_MIN) * i) / 200;
      const p = Math.min(TABLE_PROBABILITY_MIN + step, 1 - TABLE_PROBABILITY_MIN);
      const q = law.quantile(p);
      assert.ok(q >= last, `${c.name} p=${p}`);
      last = q;
    }
  }
});

test("the amounts above an atom of nearly one are still read", () => {
  // The knots of a Tweedie table with a chance of 0.999999 of exactly zero: the positive part's
  // median is at p = 1 - 5e-7 of the whole law, past any percentile the line can ask for.
  const c = caseNamed("TweedieLSS[1.0, 2.0, 1.5]");
  const table = { ...c.table, zero: 0.9999990000005 };
  const law = tabulatedLaw(table, "log10");
  const positive = tabulatedLaw({ ...c.table, zero: 0 }, "log10");
  assert.equal(law.quantile(0.5), 0);
  assert.equal(law.quantile(table.zero), 0);
  for (const above of [1e-3, 0.05, 0.5, 0.95, 0.999]) {
    const amount = law.quantile(table.zero + above * (1 - table.zero));
    // 1 - zero is 1e-6, so p holds `above` to about 1e-10.
    assert.ok(Math.abs(amount / positive.quantile(above) - 1) <= 1e-6, `${above}: ${amount}`);
  }
  assert.ok(Math.abs(medianAboveZero(law) / positive.quantile(0.5) - 1) <= 1e-9);
});

test("the domain is refused as the closed-form laws refuse it", () => {
  const c = caseNamed("GaussianLS");
  const law = lawOfCase(c);
  for (const p of [NaN, -0.1, 0, 1, 1.5]) assert.throws(() => law.quantile(p), RangeError, `p=${p}`);
  // Past the knots the quantile follows the straight line the cdf and sf follow.
  for (const p of [TABLE_PROBABILITY_MIN / 1e3, 1 - TABLE_PROBABILITY_MIN / 1e3]) {
    assert.ok(Math.abs(logit(law.cdf(law.quantile(p))) - logit(p)) <= 1e-6, `p=${p}`);
  }
  for (const method of ["cdf", "sf", "log10Density"]) {
    assert.throws(() => law[method](NaN), RangeError, method);
  }
  const empty = { zero: 0, mean: null, u: [], t: [], slope: [], error: 0, unchecked: 0 };
  assert.throws(() => tabulatedLaw(empty, "linear"), RangeError);
});

test("a count table reads pmf and sf", () => {
  const pmf = Array.from({ length: COUNT_REACH + 1 }, (_, k) => 0.5 ** (k + 1));
  const sf = pmf.map((_, k) => 0.5 ** k);
  const law = tabulatedCountLaw({ pmf, sf }, 1);
  assert.equal(law.mean, 1);
  for (let k = 0; k <= COUNT_REACH; k++) {
    assert.equal(law.pmf(k), pmf[k]);
    assert.equal(law.sf(k), sf[k]);
  }
  assert.equal(law.pmf(COUNT_REACH + 1), 0);
  assert.equal(law.sf(COUNT_REACH + 1), 0);
  assert.equal(tabulatedCountLaw({ pmf, sf }, "infinite").mean, Infinity);
  assert.ok(Number.isNaN(tabulatedCountLaw({ pmf, sf }, null).mean));
  assert.throws(() => law.pmf(NaN), RangeError);
  assert.throws(() => law.sf(NaN), RangeError);
  // The server sends empty lists for a row it could not tabulate.
  assert.throws(() => tabulatedCountLaw({ pmf: [], sf: [] }, null), RangeError);
});

test("the inversion stays in its interval where Newton's step would leave it", () => {
  // T = 1 - (1 - s)^3 on one interval: its slope vanishes at the top knot, where Newton's first
  // step from the secant guess lands about 3e8 intervals away.
  const law = tabulatedLaw({ zero: 0, mean: null, u: [0, 1], t: [0, 1], slope: [3, 0] }, "linear");
  const u = logit(law.cdf(1 - 1e-9));
  assert.ok(Math.abs(u - (1 - 1e-3)) <= 1e-9, `u = ${u}`);
});

// Mass 0.2 at 0 and 0.3 at 1, with the remaining 0.5 uniform on (0, 1).
const SHARE = { zero: 0.2, one: 0.3, mean: 0.55, u: [], t: [], slope: [], error: 0, unchecked: 0 };
for (let u = -13; u <= 13; u += 0.25) {
  const p = 1 / (1 + Math.exp(-u));
  SHARE.u.push(u);
  SHARE.t.push(p);
  SHARE.slope.push(p * (1 - p));
}

test("a share with masses at both ends reads its chances, quantiles and drawn part", () => {
  const law = tabulatedLaw(SHARE, "linear");
  const close = (got, want) => assert.ok(Math.abs(got - want) < 1e-4, `${got} vs ${want}`);
  assert.deepEqual([law.zero, law.one], [0.2, 0.3]);
  assert.deepEqual([law.quantile(0.1), law.quantile(0.2), law.quantile(0.75)], [0, 0, 1]);
  assert.deepEqual([law.cdf(-0.1), law.sf(-0.1), law.cdf(1), law.sf(1)], [0, 1, 1, 0]);
  close(law.quantile(0.45), 0.5);
  close(law.cdf(0.4), 0.2 + 0.5 * 0.4);
  close(law.sf(0.4), 0.3 + 0.5 * 0.6);
  close(10 ** law.log10Density(0.5), 0.5);
  close(medianAboveZero(law), 0.5);
  close(meanAboveZero(law), 0.5);
  assert.throws(() => tabulatedLaw({ ...SHARE, one: 0.8 }, "linear"), RangeError);
});

test("the median of a share that is 1 half the time is 1", () => {
  // At one = 0.5, 0.5 sits right at the jump to 1; one ULP either side must agree.
  for (const zero of [0, 1 / 7, 0.2]) {
    for (const one of [0.5, 0.5 - 2 ** -54, 0.5 + 2 ** -53]) {
      assert.equal(tabulatedLaw({ ...SHARE, zero, one }, "linear").median, 1, `${zero} ${one}`);
    }
  }
});
