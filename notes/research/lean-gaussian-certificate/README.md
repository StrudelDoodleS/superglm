# A first Lean proof and the Gaussian identities

Verified on 2026-09-13. These proof sources accompany the
[Gaussian error-bound research](../2026-09-13-adaptive-gaussian-error-bounds.md).
The exact statements checked by Lean are narrower than the complete proposed
numerical certificate.

The subsequent [interaction operator proof](../2026-09-13-interaction-operator-proof.md)
checks four additional exact identities/counterexamples in
[InteractionOperator.lean](InteractionOperator.lean). It establishes that row
accumulation preserves cross-interaction contributions, including unequal group
widths. It does not establish a runtime bound or a floating-point certificate.
All three proof libraries are included in `lake build`.

The [issue 544 stage 2 proofs](../2026-11-01-issue-544-proofs.md) add five libraries,
also in the default build: `WindowCombiner`, `GGChangeOfVariables`,
`TemmeCoefficients`, `SeverityPrimitives` and `NodeMixture`. They cover the real-valued
formulas behind the bounded-row derivatives.

The [proofs for shape rules that reach interactions](../2026-12-09-shape-rules-reaching-interactions.md)
add `ShapeReach`, also in the default build: why the rows a fit builds for
`.with_interactions` hold a term's rule together with its interactions, and where they are
exact.

[ShapeSlope.lean](ShapeSlope.lean), also in the default build, takes the rows of a slope limit
(`max_step(up, down, per=)`) to the change it allows over any distance.

The [change-point note](../2026-12-09-change-point-search.md) adds `ShapeChangePoint`, also in
the default build: a level stretch held by opposite rows, and zero slope at a turn.

`InteractionRules`, also in the default build, is why the rows of a rule on an interaction
(`sg.interaction(a, b, constraint=...)`) hold it: that no main effect enters a difference
taken across both inputs, that rows on the grid an interaction reads hold the two differences
rules, a cap and a step limit everywhere between, and that along levels they are exact. It
also has the two refusals that follow (a floor of 1.0 on a table that averages 1.0, and a
differences rule on a stretch with two ends), and why rows at a spline's knots are not enough.

## Reading a proof

This example is in [ProofTour.lean](ProofTour.lean):

```lean
import Mathlib

theorem square_sum (a b : ℝ) :
    (a + b) ^ 2 = a ^ 2 + 2 * a * b + b ^ 2 := by
  ring
```

`import Mathlib` loads the mathematical library. `theorem` introduces a claim
named `square_sum`. The arguments `a b : ℝ` are arbitrary real numbers. The
expression after the colon is the claim. `:= by` starts its proof, and `ring`
constructs a proof by normalizing the polynomial expressions.

Lean checks the resulting proof term. This establishes the statement for every
real `a` and `b` in Lean's mathematical foundations; it does not test a sample
of floating-point values. Tactics help construct proofs, and Lean's kernel
checks the result. The official [tactics chapter](https://lean-lang.org/theorem_proving_in_lean4/Tactics/)
explains that distinction.

The same file includes a scalar version of the Gaussian result:

```lean
theorem scalar_quadratic_gap (h b x xStar : ℝ)
    (stationary : h * xStar = b) :
    (h * x ^ 2 / 2 - b * x) - (h * xStar ^ 2 / 2 - b * xStar) =
      h * (x - xStar) ^ 2 / 2 := by
  rw [← stationary]
  ring
```

Here `stationary` is a required assumption. `rw` rewrites the expression using
that equality, then `ring` proves the remaining algebra. Positive `h` would make
this stationary reference a minimum. The algebraic identity itself does not
need that assumption. The general matrix version appears in `Certificate.lean`.

## Seeing a rejected attempt

[ProofTourInvalid.lean.txt](ProofTourInvalid.lean.txt) deliberately removes the
`2 * a * b` term while keeping `ring` as the proposed proof. Lean exits with
status 1 and leaves this goal:

```text
a b : ℝ
⊢ a * b * 2 + a ^ 2 + b ^ 2 = a ^ 2 + b ^ 2
```

The turnstile `⊢` means "still to prove". In this example the proposed claim is
false: setting `a=b=1` gives `4=2`. In general, a failed tactic only says that
this proof attempt did not establish the claim; a true theorem can need a more
capable proof. The invalid example is stored as text so normal builds pass.

## What the research proof establishes

[Certificate.lean](Certificate.lean) proves these statements for a general
finite index type over the real numbers:

| Theorem | Required assumptions and conclusion |
| --- | --- |
| `SuperGLM.residual_identity` | If `H xStar = b`, then `H (xStar-x) = b-H x`. |
| `SuperGLM.quadratic_gap` | For symmetric `H` and stationary `xStar`, the quadratic objective gap is half the error energy. An arbitrary additive constant cancels. |
| `SuperGLM.residual_energy_of_left_inverse` | Given an exact supplied left inverse `M H = I` and stationarity, error energy equals `r.T M r`. |
| `SuperGLM.quadratic_gap_residual` | Combines symmetry, stationarity and the supplied left inverse to express the objective gap as `r.T M r / 2`. |

The inverse lemmas assume the exact left-inverse property. They do not prove
that a computed inverse has that property. The proof does not establish positive
definiteness, the penalty Schur bound, covariance claims, floating-point rounding,
REML convergence or a correct implementation of the SuperGLM solver.

The checked sources have no proof placeholders or newly declared axioms.
`#print axioms` reports the standard dependencies `propext`, `Classical.choice`
and `Quot.sound`, with no `sorryAx`. These are part of the mathematical
foundations used by these proofs, not additional solver assumptions hidden by
this project.

## Reproduce the checks

This project pins Lean `leanprover/lean4:v4.36.0` and Mathlib tag `v4.36.0`
(commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`). The manifest pins transitive
dependencies too. Lean reports commit
`611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`; Lake reports `5.0.0-src+611c117`.

From this directory on the current machine:

```sh
/home/max/.elan/bin/lake exe cache get
/home/max/.elan/bin/lake build
/home/max/.elan/bin/lake env lean Certificate.lean
/home/max/.elan/bin/lake env lean ProofTour.lean
/home/max/.elan/bin/lake env lean --stdin < ProofTourInvalid.lean.txt
```

The last command is expected to fail with exit status 1; the others should
succeed. Preserve the committed manifest when fetching dependencies. A clean
checkout needs network access and disk space for the prebuilt Mathlib cache.
Local generated `.lake`
files are ignored. This machine reuses the already downloaded cache through an
ignored local symlink; the proof sources and dependency pins do not depend on it.

Elan is installed at `/home/max/.elan`. Shell startup files were preserved.
To use short commands in a shell session, add its `bin` directory to that
session's `PATH`. On another machine use the corresponding `lake` executable
after installing [Lean through the official instructions](https://lean-lang.org/install/manual/).

The [historical validation receipt](validation.json) records the Gaussian and
beginner checks, including the deliberately rejected proof, at their original
source hashes. Its `lakefile.toml` hash predates the addition of
`InteractionOperator` to the default Lake targets.

The [interaction operator receipt](interaction-operator-validation.json) records
the subsequent `integrated_build`, including the updated `lakefile.toml` hash
used when `lake build` checked all three libraries. Both receipts preserve their
original compiler outputs and exit statuses.

## Installed live proof feedback

The [tool assessment](../2026-09-13-agent-research-tools.md) records a tested
five-tool Lean MCP setup with its startup instructions cleared. It can inspect
the current goal, report diagnostics, look up types/declarations and try tactics.
The [configuration example](codex-mcp.toml.example) now matches project-local
configurations installed in the root checkout and research worktree. Both point
at this proof project. Codex CLI resolves the enabled server from both locations;
reconnect the agent session to load its tools. The
[setup receipt](../research-tools-setup.md) records installation checks and the
separate SymPy environment. The historic [MCP receipt](mcp-validation.json) records the
successful local calls and a rejected tactic trial. Completed proof validation
remains in the separate compiler receipts above.
