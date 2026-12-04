// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { lawOf } from "../../src/superglm/editor/app/distribution/families.js";
import {
  CHANCE_NOT_DRAWN,
  LINK_NOT_DRAWN,
  exceedanceChance,
  gpdLaw,
  splicedLaw,
} from "../../src/superglm/editor/app/distribution/splice.js";
import { neutralCopy } from "./neutral_copy.js";

// Written by tests/test_editor_distribution_fixtures.py from the library's Splice: each row's
// link-scale predictors, and the library's answers at them with their condition numbers.
const FIXTURE = JSON.parse(
  readFileSync(new URL("./fixtures/splice_laws.json", import.meta.url), "utf8")
);
const EPS = Number.EPSILON;
const ULPS = 1e4;

const bound = (r) => ULPS * EPS * Math.max(1, r.kappa) * Math.abs(r.value);
const rowsOf = (splice) => splice.rows.map((row) => ({ splice, row }));
const allRows = FIXTURE.splices.flatMap(rowsOf);
const labelOf = ({ splice, row }) =>
  `${splice.body_family} ${splice.method} x=${row.x} eta=${JSON.stringify(row.eta)}`;

function lawOfRow({ splice, row }) {
  return splicedLaw({
    u: splice.threshold,
    method: splice.method,
    body: { family: splice.body_family, eta: row.eta.body, links: splice.body_links },
    tail: { eta: row.eta.tail, links: splice.tail_links },
    q: splice.method === "split" ? exceedanceChance(row.eta.exceedance, splice.exceedance_link) : null,
  });
}

test("the fixture covers both bodies, both methods, p from 1e-12 to 1 - 1e-12, 0.01u to the 0.9999 quantile", () => {
  const cases = new Set(FIXTURE.splices.map((s) => `${s.body_family}/${s.method}`));
  assert.deepEqual([...cases].sort(), [
    "gamma/layer", "gamma/split", "lognormal_mean/layer", "lognormal_mean/split",
  ]);
  assert.equal(Math.min(...FIXTURE.probabilities), 1e-12);
  assert.equal(Math.max(...FIXTURE.probabilities), 1 - 1e-12);
  for (const entry of allRows) {
    const ys = entry.row.pdf.map((r) => r.y);
    const u = entry.splice.threshold;
    assert.equal(Math.min(...ys), 0.01 * u, labelOf(entry));
    // The last amount is the 0.9999 quantile, to ten digits.
    const top = entry.row.quantile.find((r) => r.p === 0.999999);
    assert.ok(Math.max(...ys) > u && Math.max(...ys) < top.value, labelOf(entry));
  }
});

test("density, cdf, sf, quantile, mean, chance above and layer match the library within 1e4 eps max(1, kappa)", (t) => {
  const worst = {};
  const check = (name, entry, r, got) => {
    const err = Math.abs(got - r.value);
    const limit = bound(r);
    assert.ok(err <= limit, `${name} ${labelOf(entry)} ${JSON.stringify(r)}: js ${got}`);
    worst[name] = Math.max(worst[name] ?? 0, limit > 0 ? err / limit : 0);
  };
  for (const entry of allRows) {
    const law = lawOfRow(entry);
    const { row } = entry;
    for (const r of row.pdf) check("density", entry, r, law.density(r.y));
    for (const r of row.cdf) check("cdf", entry, r, law.cdf(r.y));
    for (const r of row.sf) check("sf", entry, r, law.sf(r.y));
    for (const r of row.quantile) check("quantile", entry, r, law.quantile(r.p));
    for (const r of row.layer) check("layer", entry, r, law.layer(r.a, r.b));
    check("mean", entry, row.mean, law.mean);
    check("above", entry, row.above, law.above);
  }
  t.diagnostic(`worst error / bound: ${JSON.stringify(worst)} over ${allRows.length} rows`);
});

test("below the threshold the split body is rescaled by (1 - q) / F(u), the layer body not at all", () => {
  for (const entry of allRows) {
    const { splice, row } = entry;
    const law = lawOfRow(entry);
    const body = lawOf(splice.body_family, row.eta.body, splice.body_links);
    const u = splice.threshold;
    const weight = splice.method === "layer" ? 1 : (1 - row.above.value) / body.cdf(u);
    for (const y of [0.1 * u, 0.5 * u, 0.9 * u]) {
      const own = 10 ** body.log10Density(Math.log10(y)) / (y * Math.LN10);
      const got = law.density(y);
      assert.ok(Math.abs(got - weight * own) <= 1e3 * EPS * got, `${labelOf(entry)} y=${y}`);
    }
    if (splice.method === "layer") assert.equal(law.above, body.sf(u), labelOf(entry));
  }
});

test("log10Density is the density of log10 Y, and at log10(u) reads the body's left limit", () => {
  for (const entry of allRows) {
    const law = lawOfRow(entry);
    for (const r of entry.row.pdf) {
      const expected = Math.log10(Math.LN10 * r.y * r.value);
      const tolerance = (ULPS * EPS * (Math.max(1, r.kappa) + Math.abs(Math.log(r.y)))) / Math.LN10;
      const got = law.log10Density(Math.log10(r.y));
      assert.ok(Math.abs(got - expected) <= tolerance, `${labelOf(entry)} y=${r.y}: ${got} vs ${expected}`);
    }
  }
});

test("the median is quantile(0.5) and the mode is the density's peak", () => {
  for (const entry of allRows) {
    const law = lawOfRow(entry);
    const u = entry.splice.threshold;
    assert.equal(law.median, law.quantile(0.5), labelOf(entry));
    const peak = law.mode === u
      ? Math.max(law.density(u), law.density(u * (1 + 1e-12)))
      : law.density(law.mode);
    const top = law.quantile(1 - 1e-4);
    for (let i = 0; i <= 400; i++) {
      const y = 1e-3 * u * (top / (1e-3 * u)) ** (i / 400);
      assert.ok(law.density(y) <= peak * (1 + 1e-9), `${labelOf(entry)}: density at ${y} above the mode's`);
    }
  }
});

test("partial moments of the gamma and log-normal bodies match SciPy's gammainc and ndtr", (t) => {
  let worst = 0;
  for (const r of FIXTURE.partial_moments) {
    const got = lawOf(r.family, r.eta, r.links).partialMoment(r.lo, r.hi);
    const err = Math.abs(got - r.value);
    assert.ok(err <= bound(r), `${r.family} ${JSON.stringify(r)}: js ${got}`);
    worst = Math.max(worst, err / bound(r));
  }
  assert.ok(FIXTURE.partial_moments.some((r) => r.family === "gamma"));
  t.diagnostic(`worst error / bound = ${worst.toExponential(2)}`);
});

test("the generalized Pareto layer matches its 50-digit closed form at shapes near 0 and near 1", () => {
  const shapes = FIXTURE.tail_layers.map((r) => 1 / (1 + Math.exp(-r.eta[1])));
  assert.ok(Math.min(...shapes) < 1e-12 && Math.max(...shapes) > 1 - 1e-9);
  for (const r of FIXTURE.tail_layers) {
    const got = gpdLaw(r.eta[0], r.eta[1], r.links).layer(r.a, r.b);
    assert.ok(Math.abs(got - r.value) <= bound(r), `${JSON.stringify(r)}: js ${got}`);
  }
});

test("the chance above the threshold under every binomial link SuperGLM fits", () => {
  const kinds = new Set(FIXTURE.exceedance.map((r) => r.link.kind));
  for (const kind of [
    "logit", "probit", "cloglog", "cauchit", "log", "identity", "sqrt", "inverse",
    "inverse_squared", "power",
  ]) assert.ok(kinds.has(kind), kind);
  for (const r of FIXTURE.exceedance) {
    const got = exceedanceChance(r.eta, r.link);
    const where = `${JSON.stringify(r.link)} eta=${r.eta}`;
    if (!r.drawn) {
      assert.deepEqual(got, { kind: "not_drawn", reason: CHANCE_NOT_DRAWN }, where);
      continue;
    }
    assert.equal(got.kind, "drawn", where);
    for (const name of ["q", "mass"]) {
      const err = Math.abs(got[name] - r[name].value);
      assert.ok(err <= bound(r[name]), `${name} ${where}: js ${got[name]} vs ${r[name].value}`);
    }
  }
  for (const link of [{ kind: "other" }, { kind: "power", power: 0 }, null]) {
    assert.deepEqual(exceedanceChance(0.5, link), { kind: "not_drawn", reason: LINK_NOT_DRAWN });
  }
});

test("the not-drawn sentences are neutral", () => {
  for (const text of [LINK_NOT_DRAWN, CHANCE_NOT_DRAWN]) assert.deepEqual(neutralCopy(text), []);
});

test("refusals: the method's chance, the layer's ends and the quantile's range", () => {
  const [entry] = allRows.filter((e) => e.splice.method === "layer");
  const parts = (over) => ({
    u: entry.splice.threshold,
    method: "layer",
    body: { family: entry.splice.body_family, eta: entry.row.eta.body, links: entry.splice.body_links },
    tail: { eta: entry.row.eta.tail, links: entry.splice.tail_links },
    ...over,
  });
  assert.throws(() => splicedLaw(parts({ q: { kind: "drawn", q: 0.1, mass: 0.9 } })), RangeError);
  assert.throws(() => splicedLaw(parts({ method: "split" })), RangeError);
  assert.throws(
    () => splicedLaw(parts({ method: "split", q: { kind: "not_drawn", reason: LINK_NOT_DRAWN } })),
    RangeError
  );
  assert.throws(() => splicedLaw(parts({ u: 0 })), RangeError);
  const law = splicedLaw(parts({}));
  assert.throws(() => law.layer(2, 1), RangeError);
  assert.throws(() => law.layer(0, Infinity), RangeError);
  assert.throws(() => law.quantile(0), RangeError);
  assert.throws(() => law.cdf(Number.NaN), RangeError);
});
