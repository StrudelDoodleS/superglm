// @ts-nocheck

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { lawOf } from "../../src/superglm/editor/app/distribution/families.js";
import { TEMME_D } from "../../src/superglm/editor/app/distribution/math.js";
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
    // The last amount is the 0.9999 quantile, to ten digits, or 1.5u where that lies below u.
    const top = entry.row.quantile.find((r) => r.p === 0.999999);
    assert.ok(Math.max(...ys) > u && Math.max(...ys) <= Math.max(1.5 * u, top.value), labelOf(entry));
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

/** The spliced law of an `exact` case's parts. */
function lawOfParts(parts, over = {}) {
  const { u, method, body, tail, exceedance } = { ...parts, ...over };
  const q = exceedance ? exceedanceChance(exceedance.eta, exceedance.link) : null;
  return splicedLaw({ u, method, body, tail, q });
}

/** Each check of the `exact` cases in `group` against its 40-digit value. */
function checkExact(group) {
  const cases = FIXTURE.exact.cases.filter((c) => c.group === group);
  assert.ok(cases.length > 0, group);
  for (const c of cases) {
    const law = lawOfParts(c.parts);
    for (const r of c.checks) {
      const got = typeof law[r.call] === "function" ? law[r.call](...r.args) : law[r.call];
      const where = `${group} u=${c.parts.u} body=${JSON.stringify(c.parts.body.eta)} ${r.call}(${r.args})`;
      assert.ok(Math.abs(got - r.value) <= bound(r), `${where}: js ${got} vs ${r.value}`);
    }
  }
}

test("a threshold far in the body's lower tail, F(u) down to e^-1060, keeps a finite law: quantile, density, cdf, sf, mean and layer match the 40-digit law", () => {
  checkExact("truncated");
});

test("below the cut of a truncated body the quantile stays in (0, u] and inverts the cdf at every level from 1e-12", () => {
  for (const c of FIXTURE.exact.cases.filter((e) => e.group === "truncated")) {
    const law = lawOfParts(c.parts);
    const mass = 1 - law.above;
    for (let k = 0; k <= 60; k++) {
      const p = Math.min(1e-12 * (mass / 1e-12) ** (k / 60), mass * (1 - 1e-9));
      const y = law.quantile(p);
      const where = `u=${c.parts.u} p=${p}: ${y}`;
      assert.ok(y > 0 && y <= c.parts.u, where);
      assert.ok(Math.abs(law.cdf(y) / p - 1) <= 1e-9, `${where} cdf ${law.cdf(y)}`);
    }
  }
});

test("a quantile below the smallest float64 is 0, the float nearest it, and one Newton overshoots comes back inside its bracket", () => {
  const tail = { eta: [Math.log(25), -2], links: FIXTURE.exact.cases[0].parts.tail.links };
  const body = { family: "gamma", eta: [Math.log(1000), Math.log(20)], links: [{ kind: "log" }, { kind: "log" }] };
  for (const method of ["split", "layer"]) {
    const q = method === "split" ? exceedanceChance(0, { kind: "logit" }) : null;
    const law = splicedLaw({ u: 3000, method, body, tail, q });
    // P(Y <= 5e-324) is about 0.08 here: the 1e-12 to 1e-3 quantiles lie far below it.
    for (const p of [1e-12, 1e-6, 1e-3]) assert.equal(law.quantile(p), 0, `${method} p=${p}`);
    const y = law.quantile(0.3);
    assert.ok(y > 0 && Math.abs(law.cdf(y) / 0.3 - 1) <= 1e-9, `${method}: ${y}`);
  }
  // At a CV of 10.45 the 1e-3 quantile is two units of the smallest float64, and Newton's steps
  // toward it leave [the smallest float64, u]: the bracket brings them back. The answer is the
  // subnormal next to the root.
  const wide = splicedLaw({
    u: 21529.94086146458,
    method: "split",
    body: { ...body, eta: [Math.log(1000), 2.3469898097906507] },
    tail,
    q: exceedanceChance(-4.290822235071483, { kind: "logit" }),
  });
  const y = wide.quantile(1e-3);
  const step = Number.MIN_VALUE;
  assert.ok(y > 0 && wide.cdf(y - step) <= 1e-3 && wide.cdf(y + step) >= 1e-3, `CV 10.45: ${y}`);
});

test("bodies of CV 27,000 to 74,000, shape 1e-9 to 2e-10, where the plain gamma quantile need not converge, still give quantiles that invert the cdf below u", () => {
  const tail = { eta: [Math.log(25), -2], links: FIXTURE.exact.cases[0].parts.tail.links };
  const gaps = Array.from({ length: 41 }, (_, k) => 10 ** (-9 + k / 10));
  for (const cv of [26991.1, 37007.2, 43333.0, 74436.8]) {
    const body = { family: "gamma", eta: [Math.log(1000), Math.log(cv)], links: [{ kind: "log" }, { kind: "log" }] };
    for (const method of ["split", "layer"]) {
      const q = method === "split" ? exceedanceChance(-2, { kind: "logit" }) : null;
      const law = splicedLaw({ u: 10000, method, body, tail, q });
      const mass = 1 - law.above;
      for (const p of [0.5, 0.87 * mass, ...gaps.map((gap) => mass * (1 - gap))]) {
        const y = law.quantile(p);
        const where = `CV ${cv} ${method} p=${p}: ${y}`;
        assert.ok(y >= 0 && y <= 10000, where);
        // A root below the smallest float64 reads 0; any other inverts the cdf.
        if (y === 0) assert.ok(law.cdf(Number.MIN_VALUE) >= p, where);
        else assert.ok(Math.abs(law.cdf(y) / p - 1) <= 1e-9, `${where} cdf ${law.cdf(y)}`);
      }
    }
  }
});

test("a layer a cent or 1e-4 wide ending at u, where the body's ramp is the whole value, and P(u - 0.01 < Y <= u), alone and as a layer's flat part, match the 40-digit law", () => {
  checkExact("narrow");
});

test("gamma bodies of CV 0.009 to 1e-7 read the exact incomplete gamma: chance above, tails, layers, mean and quantiles match the 40-digit law", () => {
  checkExact("tight");
});

test("a threshold so far in the body's lower tail that ln F(u) is -5e5 to -6e11: density, cdf, sf, mean, layers and median of the body below u match the 40-digit law to their predictors' condition", () => {
  checkExact("deep");
});

test("there a quantile inverts the cdf to the spacing of float64 amounts", () => {
  for (const c of FIXTURE.exact.cases.filter((e) => e.group === "deep")) {
    const law = lawOfParts(c.parts);
    const mass = 1 - law.above;
    for (const p of [1e-12, 1e-6, 0.1, 0.5, 0.9, 1 - 1e-6].map((r) => r * mass)) {
      const y = law.quantile(p);
      // The nearest float to the root is half a spacing from it, which moves the cdf by the
      // density times that.
      const spacing = 2 ** (Math.floor(Math.log2(y)) - 52);
      const allowed = 1e-9 * p + law.density(y) * spacing;
      const where = `u=${c.parts.u} body=${JSON.stringify(c.parts.body.eta)} p=${p}: ${y}`;
      assert.ok(y > 0 && y <= c.parts.u && Math.abs(law.cdf(y) - p) <= allowed, `${where} cdf ${law.cdf(y)}`);
    }
  }
});

test("a layer-method body quantile inverts the body at ln p, never through the rounded 1 - q: 1 - 1e-12 under thresholds of 2.9e6 and 3e6", () => {
  checkExact("layer_quantile");
});

test("a layer quantile at the cut reads ln p against ln F(u): thresholds where F(u) rounds to p, with the quantile in the body and in the tail", () => {
  // An exponential body of mean 1e5 (gamma, CV 1) under a layer splice, at thresholds whose
  // chance above is (1 - p)(1 -/+ 4e-5): F(u) rounds to p on both, yet the quantile at p is
  // below u on one and above it on the other. Closed forms: the body's -mean ln(1 - p), and
  // u + sigma expm1(xi ln(q / (1 - p))) / xi in the tail.
  const layer = FIXTURE.exact.cases.find((c) => c.group === "layer_quantile").parts;
  const p = 1 - 1e-12;
  const level = 1 - p;
  const mean = 1e5;
  const [sigma, xi] = [1e8, 1 / (1 + Math.exp(2))];
  for (const side of [-1, 1]) {
    const u = mean * (-Math.log(level) - Math.log1p(side * 4e-5));
    const law = lawOfParts(layer, { u, body: { ...layer.body, eta: [Math.log(mean), 0] }, tail: { ...layer.tail, eta: [Math.log(sigma), -2] } });
    const q = Math.exp(-u / mean);
    const expected = q <= level ? -mean * Math.log(level) : u + (sigma * Math.expm1(xi * Math.log(q / level))) / xi;
    const got = law.quantile(p);
    assert.equal(1 - law.above, p, `u=${u}: F(u) rounds to p`);
    assert.ok(Math.abs(got - expected) <= 1e-9 * expected, `u=${u}: ${got} vs ${expected}`);
  }
});

test("on a deep row, log10Density at log10(u) is the log10 of ln 10 u f(u), read in the join frame without a round trip through the amount", () => {
  for (const c of FIXTURE.exact.cases.filter((e) => e.group === "deep")) {
    const law = lawOfParts(c.parts);
    const u = c.parts.u;
    const expected = Math.log10(Math.LN10 * u * law.density(u));
    const tolerance = (ULPS * EPS * (1 + Math.abs(Math.log(u)))) / Math.LN10;
    const got = law.log10Density(Math.log10(u));
    assert.ok(Math.abs(got - expected) <= tolerance, `u=${u} body=${JSON.stringify(c.parts.body.eta)}: ${got} vs ${expected}`);
  }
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
    if (splice.method === "layer") {
      assert.equal(law.above, Math.exp(body.logWindow(u, Infinity)), labelOf(entry));
    }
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

test("partial moments of the gamma and log-normal bodies match SciPy's gammainc and ndtr, and the 40-digit gamma at CV down to 1e-5", (t) => {
  let worst = 0;
  for (const r of [...FIXTURE.partial_moments, ...FIXTURE.exact.partial_moments]) {
    const got = lawOf(r.family, r.eta, r.links).partialMoment(r.lo, r.hi);
    const err = Math.abs(got - r.value);
    assert.ok(err <= bound(r), `${r.family} ${JSON.stringify(r)}: js ${got}`);
    worst = Math.max(worst, err / bound(r));
  }
  assert.ok(FIXTURE.partial_moments.some((r) => r.family === "gamma"));
  // Down to a gamma CV of 1e-5, where Wilson-Hilferty would answer the cdf and sf.
  assert.ok(FIXTURE.exact.partial_moments.some((r) => Math.exp(r.eta[1]) < 2e-5));
  // At a shape of e^704, near the largest float64, ln F(mean / 4) is still finite: its leading
  // term is -a (lambda - 1 - ln lambda) at lambda = 1/4, the rest below 1e-300 of it.
  const shape = Math.exp(704);
  const edge = lawOf("gamma", [Math.log(1000), -352], [{ kind: "log" }, { kind: "log" }]);
  const lead = -shape * (0.25 - 1 + Math.log(4));
  assert.ok(Math.abs(edge.logWindow(0, 250) / lead - 1) <= 1e-12, `${edge.logWindow(0, 250)} vs ${lead}`);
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

test("the chance above the threshold under every link the library ships, fitted by a binomial SuperGLM", () => {
  // The fixture's links are the library's shipped ones, read from their objects: a link the
  // browser does not know arrives as a kind of its own and fails the drawn check below.
  const kinds = new Set(FIXTURE.exceedance.map((r) => r.link.kind));
  assert.ok(kinds.has("negative_binomial") && kinds.has("power"), [...kinds].join());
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
  for (const link of [
    { kind: "other" }, { kind: "power", power: 0 }, { kind: "negative_binomial", theta: 0 },
    { kind: "negative_binomial" }, null,
  ]) {
    assert.deepEqual(exceedanceChance(0.5, link), { kind: "not_drawn", reason: LINK_NOT_DRAWN });
  }
});

test("the tail's shape and mean are the library's represented ones, the float next to a wall included", () => {
  assert.ok(FIXTURE.tail_means.some((r) => r.shape === 1 - 2 ** -53));
  for (const r of FIXTURE.tail_means) {
    const law = gpdLaw(r.eta[0], r.eta[1], r.links);
    assert.equal(law.shape, r.shape, `eta ${r.eta}`);
    assert.ok(Math.abs(law.mean - r.value) <= bound(r), `eta ${r.eta}: js ${law.mean} vs ${r.value}`);
  }
});

test("the uniform expansion's coefficients are the exact ones, the first six as Gil, Segura & Temme (2.37) print them", () => {
  assert.deepEqual(TEMME_D, FIXTURE.temme_d);
  assert.deepEqual(TEMME_D.slice(0, 6), [1, -1 / 3, 1 / 12, -2 / 135, 1 / 864, 1 / 2835]);
});

test("the mode is the density's peak: at u where the tail starts higher or the body has no mass, at 0 where the body starts higher", () => {
  const tail = { eta: [Math.log(25), -2], links: FIXTURE.exact.cases[0].parts.tail.links };
  const gamma = [{ kind: "log" }, { kind: "log" }];
  const law = (eta, q, u = 3000) =>
    splicedLaw({ u, method: "split", body: { family: "gamma", eta, links: gamma }, tail, q });
  const logit = (eta) => exceedanceChance(eta, { kind: "logit" });
  const cases = [
    // An exponential body starts at (1 - q) / (F(u) mean) = 5.3e-4, below the tail's q / sigma = 0.02.
    { law: law([Math.log(1000), 0], logit(0)), mode: 3000 },
    // With q = e^-40 the exponential body's start, 1.05e-3, is the peak.
    { law: law([Math.log(1000), 0], logit(-40)), mode: 0 },
    // q = 1 - exp(-e^7) rounds to 1: the body has no mass and the tail's start is the peak.
    { law: law([Math.log(1000), Math.log(2)], exceedanceChance(7, { kind: "cloglog" })), mode: 3000 },
    // A gamma CV of 2 rises without bound at 0.
    { law: law([Math.log(1000), Math.log(2)], logit(0)), mode: 0 },
    // A body whose mode, 3750, lies above u peaks at u's left limit.
    { law: law([Math.log(5000), Math.log(0.5)], logit(-3)), mode: 3000 },
    // A body whose mode, 750, stands at 8.6e-4 above the tail's start, 1e-4.
    { law: law([Math.log(1000), Math.log(0.5)], logit(-6)), mode: 750 },
  ];
  for (const { law: l, mode } of cases) {
    assert.ok(Math.abs(l.mode - mode) <= 1e-12 * mode, `mode ${l.mode}, expected ${mode}`);
    const peak = Math.max(l.density(l.mode || 1e-300), l.mode === 3000 ? l.density(3000 * (1 + 1e-12)) : 0);
    for (let i = 0; i <= 400; i++) {
      const y = 1e-300 * (1e4 / 1e-300) ** (i / 400);
      assert.ok(l.density(y) <= peak * (1 + 1e-9), `mode ${l.mode}: density at ${y} above the peak`);
    }
    assert.ok(l.density(3000 * (1 + 1e-12)) <= peak * (1 + 1e-9), `mode ${l.mode}: density just above u`);
  }
});

test("the not-drawn sentences are neutral", () => {
  for (const text of [LINK_NOT_DRAWN, CHANCE_NOT_DRAWN]) assert.deepEqual(neutralCopy(text), []);
});

test("refusals: the threshold, the method, the method's chance, the layer's ends and the quantile's range", () => {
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
  assert.throws(() => splicedLaw(parts({ u: 0 })), /the threshold must be a positive finite number/);
  assert.throws(() => splicedLaw(parts({ u: Infinity })), /the threshold must be a positive finite number/);
  assert.throws(
    () => splicedLaw(parts({ method: "unknown", q: exceedanceChance(0, { kind: "logit" }) })),
    /the method must be "split" or "layer"/
  );
  const law = splicedLaw(parts({}));
  assert.throws(() => law.layer(2, 1), RangeError);
  assert.throws(() => law.layer(0, Infinity), RangeError);
  assert.throws(() => law.quantile(0), RangeError);
  assert.throws(() => law.cdf(Number.NaN), RangeError);
});
