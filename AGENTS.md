# Repository Guidelines

These guidelines apply whenever an agent works in this repository. The user's
instructions for the task at hand take precedence over them, and they take
precedence over any skill or harness default. When two instructions conflict,
say which one you are following and why.

## Environment and checks

Install the development environment with `uv sync --python 3.13 --extra dev`.
The package supports Python 3.12 to 3.14 and CI runs all three; 3.13 is the
development default. The ordinary checks are:

- `uv run python scripts/run_test_suite.py`, which runs the suite as CI does, in
  parallel. Add `-m "not slow and not browser and not docs"` for the quick pass.
- `uv run ruff check src/ tests/`
- `uv run ruff format --check src/ tests/`
- `uv lock --check`
- `uv pip check`
- `uv run python run_test.py`

Before every push, run `uv run python scripts/pre_push.py`, which runs the
format, lint, lock and type checks the way CI does, the changed test files
under the two OpenBLAS kernels GitHub's x86-64 runners use, and the quick
suite, and on a clean tree stamps the commit as passed; `--install` adds a
git pre-push hook that refuses a push of any commit without that stamp. Of the
quick suite it runs the test files the change reaches, by a local test map
(`scripts/test_map.py`, whose docstring gives the rules; `uv run python
scripts/test_map.py select` lists them and why), plus the contract tests, up to
a few minutes of them, the closest to the change first. It runs the whole
quick suite when no map is stored or with `--full`; such a run on a clean tree
records a new map, at little extra cost. The stamp and the hook say which ran. A
commit without a stamp of its own carries the stamp of a commit with the same
patch series over `origin/master`, so a rebase that changed no commit's diff
needs no second run; one that resolved a conflict does. GitHub's CI still runs
every test on every platform. A change to
`solvers/constrained_qp.py` also runs `benchmarks/qp_random_search.py` before
its first push, and its pull request reports the counts.

Eight suites are anchored to the real freMTPL2 book and skip without a local
copy of it, and all eight need both `freMTPL2freq.parquet` and
`freMTPL2sev.parquet`. `tests/test_screening_guide_numbers.py`,
`tests/test_mixed_interaction_screening.py`, `tests/test_fremtpl2_data.py`,
`tests/test_offset_check_fremtpl2.py` and
`tests/test_curve_check_fremtpl2.py` recount `ClaimNb` from the severity file
(`examples/fremtpl2_data.py`);
`tests/test_realdata_parity.py`,
`tests/test_distributional_fremtpl_convergence.py` and
`tests/test_penalized_standard_errors_book.py` join the two files on
`IDpol` for their severity fits. Fetch both files with
`uv run python scripts/fetch_fremtpl.py --dest data/`, and set
`SUPERGLM_REQUIRE_DATA=1` so a dataset skip fails instead of passing silently.
The `Real data` workflow does both, which is what stops those suites reporting
a green tick for tests that never ran.

Do feature work in an isolated worktree under `.worktrees/` or
`.claude/worktrees/`; both are git-ignored. Several sessions share this
checkout, its stash stack and the main working tree, so leave uncommitted
changes you did not make alone: a reset, a checkout over a dirty file or a
stash pop can discard another session's work.

## Delegation and effort

When you spawn a sub-agent, set its model and reasoning effort explicitly and
put the effort in the task name, for example `scores_low` or
`posterior_review_high`, so the transcript shows what each run was given. Low
effort suits straightforward fixes, medium suits multi-module or semantic
work, and high or above suits difficult mathematical or numerical work. Say
what the sub-agent may run in parallel and who consolidates the results; the
spawning agent keeps working while sub-agents run and owns the final answer.
Sub-agents run the focused tests for their stage; the full suite takes many
minutes and runs once at the end.

An agent's cost is mostly its context, not its reasoning. Each call re-sends
the whole context, which the provider caches only for a few minutes
(Anthropic: 5 by default). A call after the cache has expired writes the
whole context again at more than the full input price (Anthropic: 1.25×,
against 0.1× for a cached read). On one measured session those rewrites
were 44% of all sub-agent cost, against 6-8% for output tokens. So a
sub-agent never waits more than about 4 minutes on one command and never
polls on a timer. It hands a long run (the full suite, benchmarks, CI) back
to the spawning agent with a note of what it changed, the exact command and
what to decide from the result. If more work follows, a fresh agent gets
the note and the result rather than the old agent being resumed. Where the
harness gives an agent a longer cache (Claude Code: `cacheTtl: 1h` under
`experimental:` in its agent definition), an agent spawned for long runs
waits on them itself, well inside that lifetime: about 50 minutes for an
hour.

## Code and tests

Package code lives under `src/superglm/`, tests under `tests/`, and
benchmarks and exploratory work outside production paths. Public APIs are
exported through `src/superglm/__init__.py`. Follow the existing Ruff
configuration, and keep mathematical names where they make the numerical
implementation easier to read against the method it implements.

A lifecycle, meaning anything with a small set of named states such as a
request, a background job, a dialog or a fitted model, is one tagged value with
one declared table of moves, in the module that owns it. That module's function
is the only writer, and a test walks the table. Status strings compared in
several files, or flags and None-able attributes whose combinations stand for
states, are a lifecycle written implicitly. Make one explicit when a change adds
a state to it or fixes a wrong state in it, keeping every value a user or a
saved model already holds, and leave it alone otherwise. A numeric iteration is
not a lifecycle. `src/superglm/editor/app/state/machine.js` and `mutation.js`
are the pattern;
[notes/audit/2026-11-09-implicit-state-machines](notes/audit/2026-11-09-implicit-state-machines/README.md)
lists the lifecycles found and what each needs.

New solver, REML, family, input-boundary or feature behaviour needs a focused
regression test. An adversarial regression includes a mutation check or a
demonstration against the unfixed implementation; a test that also passes
against the unfixed code proves nothing. In a pull request that changes `src/`,
`scripts/check_fix_tests.py` fails on any test the pull request adds or changes
that passes on its merge base, unless the test is a deliberate control: marked
`@pytest.mark.pins_behaviour`, with a docstring that says what it pins. A test
that cannot be decided on the base (a collection error other than a missing
name) fails the check too; a test it does not run by design (a browser,
`threads` or dataset test) is listed as not run and fails nothing. Put
test-only refactors in their own pull request, which the check skips, so that a
`src/` pull request's changed tests are the ones that guard its change.

NEON: A pull request that adds or changes a family, a term, an option or a number a user
reads adds or changes its row in [what checks what](docs/development/oracles.md), and
the row says "none" where nothing outside has checked it.

A change under `src/` runs `uv run python benchmarks/books.py baseline --set smoke
--counts-only` (which reuses a baseline already stored) and `books.py check --set
smoke`, adding the case sets the change reaches (`--set smoke,lss`), and puts the
check's table in its pull request; both run untimed on one core, the smoke fit takes
about 5 s, and each command spends about 2 minutes reading benchboard's history
([benchmark baselines](docs/development/benchmark-baselines.md)).

## Vocabulary, docstrings and module headers

Use UK English in new or edited prose, docstrings, module headers and developer
docs; do not rename existing Python identifiers for spelling. Words with a fixed
meaning here live in [docs/development/glossary.md](docs/development/glossary.md).
Use them as defined: disambiguate the four overloaded technical terms (`exact`,
`weights`, `penalty`, `PIRLS`) and qualify the ordinary words (`cap`, `floor`,
`ceiling`, `bound`, `window`, `support`, `hold`, `band`) with their noun on
first use in a module where they name one of the glossary's senses.

Write a docstring for someone who can read the code but has not seen this file.
Its first sentence says what the function returns, decides or changes (for a
class, what it is). After that, say only what the body does not show:

- the idea or citation that makes the code obvious once known;
- the steps, when their order matters, one clause each;
- what a caller can get wrong: units, coordinates, mutation, preconditions,
  what `None` means, and what a certificate proves or leaves open.

Omit anything that has nothing to add — most functions need one sentence, and
none needs boilerplate headings (public API docstrings keep their NumPyDoc
sections; these rules govern the prose before them). Omit what the signature
says, how the code came to be this way, benchmark measurements and tuned
implementation constants (tile sizes, buffer caps, heuristic thresholds: explain
constants where defined, measurements in tests or pull requests). Preserve
mathematical contracts and policy thresholds where they define caller behaviour.
A private name's docstring stays within 12 physical source lines, quote lines
included (`tests/test_private_docstring_length.py`, which includes enclosing
private names, excludes standalone dunders and ratchets existing allowlist
entries — any edited allowlisted docstring updates its recorded count in the
same commit); as a writing rule, a public function's prose stays within 35 lines
before any NumPyDoc section. Anything longer belongs in the module header, or
the function does two things.

Non-trivial modules (more than one entry point, or large files) open with a
short module docstring: one sentence naming what the module is in glossary
terms, a brief prose map (up to ~10 lines naming entry points only), and — only
when there is something to say — plain paragraph leads `Not here:` (for anything
a reader would plausibly look for in this file) and `Method:` (for published
derivations and citations). Leave out any part with nothing to say.

## Performance evidence

Changes to solver logic, REML, numerical kernels, or anything else that can
change time to fit need performance evidence alongside correctness. What
counts is a complete fit on representative data, compared with the baseline on
wall time, memory including any retained caches, numerical outputs, and the
backend actually dispatched; a microbenchmark alone does not establish a fit
improvement. Use the existing diagnostics, such as `SuperLSS.diagnose()`, to
attribute the time to phases, iterations, retries and refits, and keep
profiling runs separate from the timing runs you report.
Reuse a stored benchboard baseline (`benchmarks/books.py`) for work counts,
numerical outputs and backend when the dataset, spec, master commit,
environment, machine and thread setting match; do not re-time it for those.
A wall-time claim needs the baseline timed in the same session, or a stored
case re-run as a same-session control with its drift reported beside the
result.

Before adding a cache, look for reuse the code already misses: discarded or
recomputed results, repeated factorizations or products, and matrices
materialized where a product would do. A cache you do add needs a stated
owner, lifetime and invalidation conditions, which here means weights,
parameters, basis, penalty target and numerical precision, and it must
preserve rank decisions, error bounds and validation evidence. Record the
findings and any remaining regression with the change.

## Project direction

Read [notes/ROADMAP.md](notes/ROADMAP.md) before proposing substantial new
functionality, making a major architectural or API decision, choosing what to
work on next, or doing strategic research. Narrowly scoped fixes, tests, CI
and build work, dependency maintenance, mechanical refactors and explicitly
scoped audits do not need it. The roadmap is directional project state, not
an implementation specification: if repository evidence contradicts it, report
the discrepancy and propose an update rather than conforming the
implementation to an outdated assumption.

## Fidelity and guards

superglm fits converge to a tolerance and work within float64 accuracy, as
every statistical engine does. Fits must be fast; certifying a result to the
last rounding is a separate question, answered on request. Guards are
proportional to what a user would see go wrong:

- **Always required:** correct mathematics; no crash and no silently wrong
  number in anything a user reads (fitted values, predictions, standard
  errors, EDF, prices); convergence disclosed, never refused; the same
  decision on every supported platform.
- **Standard tolerances:** decisions that sit inside floating-point noise and
  change nothing a user reads, such as near-zero curvature or a
  flat-direction freeze, use the tolerances established engines use (LAPACK,
  mgcv, statsmodels). Where a tolerance would change a user-visible number
  (numerical rank decides which coefficients get standard errors), the
  decision is certified, and the certification is made cheap rather than
  skipped. A certificate that cannot be made cheap may sit behind an explicit
  option, a fidelity dial like `tol`, and is never a cost every fit pays.
- **Not required:** error bounds tracked to the last rounding, exact or
  rational arithmetic for inputs no real model produces, or test tolerances
  counted rounding by rounding where an outcome check with a sensible
  tolerance shows the same thing.
- **Credibility** comes from documented agreement with established engines
  and from held-out performance on real books, not from certificates.

## Numerical policy

Production numerical code targets portable IEEE binary64 (`numpy.float64`) on
Linux, Windows and macOS, on x86-64 and ARM64. Do not depend on `longdouble`,
`float96`, `float128` or any platform-specific mantissa or exponent range.
`np.longdouble` is float64 on Windows and macOS ARM64, the x87 80-bit format on
Linux x86-64 and IEEE binary128 (emulated in software) on Linux ARM64, so code
that relies on it answers differently on each, and the failure surfaces only on
that platform's native runner. Derive algorithms and error bounds for the
float64 operations actually performed, using stable scaling, factorizations
and narrowly justified compensated reductions where they are needed.
Error-free transformations (TwoSum, TwoProduct), compensated dot products such
as Dot2 (Ogita, Rump and Oishi, *Accurate Sum and Dot Product*, SIAM J. Sci.
Comput. 26(6), 2005) and `math.fsum` are float64 arithmetic, and may compute
or accumulate a production value or bound. The replacement for an extended
dtype is float64 analysis, not a custom arbitrary-precision layer:

- Extended hardware dtypes (`longdouble`, `float96`, `float128`) are banned in
  production code.
- Exact rational arithmetic (`fractions.Fraction`, exact integers) is allowed
  in production only to produce a correctly rounded float64 value that float64
  arithmetic cannot evaluate, as on an exponent-range or cancellation path. Each
  exact result is rounded to float64 once, and everything after that is
  ordinary float64 analysed as such. It never computes, strengthens or
  validates an error bound. The current uses are in `solvers/rank.py`,
  `distributions.py`, `distributional/solver/derivatives.py`,
  `distributional/checks/scores.py` and
  `distributional/kernels/generalized_gamma.py`.
- Higher-precision validation (extended dtypes, exact rationals, mpmath)
  belongs in independent test oracles: `tests/_exact_reference.py`, the
  `tests/_*oracle*.py` modules and references a test computes for itself.

Loosening a check that guards a number a user sees needs evidence that the
number does not move; loosening certificate bookkeeping inside the tolerance
needs none.

Where code carries an error bound (an opt-in certificate, or a guard against
a crash or a silently wrong number), its analysis is written in the unit
roundoff.
`eps = np.finfo(np.float64).eps = 2**-52` is the spacing of float64 values at
1.0, and the unit roundoff `u = eps / 2 = 2**-53` bounds the relative error of
one rounding. Derivations are written in `u` and `gamma_n = n*u / (1 - n*u)`
(Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002,
sections 2.2 and 3.1); a formula quoted from a source written in `eps` says so.
The standard model `fl(x op y) = (x op y)(1 + d)`, `|d| <= u`, holds only when
no underflow or overflow occurs. Under gradual underflow a product or quotient
also carries an absolute error, `fl(x op y) = (x op y)(1 + d) + e` with
`|e| <= 2**-1075` (half the subnormal spacing) and `d*e = 0`, while a sum or
difference that underflows is exact (Demmel, *Underflow and the Reliability of
Numerical Software*, SIAM J. Sci. Stat. Comput. 5(4), 1984; Ogita, Rump and
Oishi, section 2). Overflow has no finite error bound. Code that can reach
either range scales its operands by powers of two, which is exact, to keep
intermediates normal, or carries the absolute term in its bound, and it checks
that the result is finite. A bound computed in float64 is itself rounded, so
it is accumulated outward to remain a true upper bound: with `np.nextafter`
toward `+inf` after every rounded operation, which is valid while each
operation is nondecreasing in its operands (sums and products of nonnegative
terms), or with a `gamma_k` inflation whose `k` counts every rounding,
including those that form and apply the factor. One `nextafter` covers one
rounding, not a chain of them. A tolerance is `u` times a magnitude and, where
relevant, a conditioning or growth factor, never a bare absolute `eps`.

A platform bug is not closed until its whole class has a check that fails
on any machine: `tests/test_extended_dtype_guard.py` (extended dtypes) and
`tests/test_platform_hazard_guard.py` (unguarded Unix- or Windows-only calls,
the `fork` start method, text files without an encoding) are the pattern.
A numerical portability fix needs native Windows, macOS and Linux ARM64
regression coverage; a simulation of the platform on another one does not
establish native compatibility. Compare complete-fit cost before accepting the
change.

Tests assert what users see: fitted values, predictions, standard errors, EDF
and decisions, against an independent reference. Boundary tests check
invariants such as rank, subspace, residual, reconstruction, prediction or
backward error, never the sign or magnitude of BLAS/LAPACK round-off, which
varies by driver and machine. Tolerances follow from the problem's scale and
conditioning, a sensible multiple of `u` times a magnitude, not from what
passed locally; they need not count every rounding. A test that needs an event
(a stop, a refusal, a freeze) forces it rather than relying on the trajectory
to reach it, because other BLAS builds round onto other paths.
Coefficient-forward accuracy is tested on well-conditioned fixtures; near-rank
and cancellation fixtures test the stable observables instead. Performance and
backend dispatch are tested separately from numerical correctness.

## Pull request reviews

Before a pull request's last push, reread its body, release declaration and timings against
`git diff master...HEAD`, and for every figure say at which head it was measured.

A review finding, from a person or a bot, is a claim to check against the
code, not an instruction.

When the problem is real:
- react to the comment with 👍;
- fix it, adding a regression test wherever *Code and tests* requires one;
- reply on its thread with what changed and in which commit;
- resolve the thread once the fix is pushed.

When it is not real, or is deferred, reply with the evidence or with where the
follow-up is recorded, and resolve the thread as well. This applies to a
person's finding too: the reply keeps the reasoning on the thread, and a
reviewer who disagrees reopens it. A reply alone leaves the thread open.
Do not merge a pull request until every review thread is resolved and every
finding without a thread has its reply.

A summary comment's findings that have no thread of their own get one reply
comment that answers each in turn. If any of them is real, put a 👍 on the
summary comment.

Findings about rounding bookkeeping inside the tolerance (an uncounted
rounding, a `gamma_k` off by one, a bound tighter than any decision needs) are
not raised; see *Fidelity and guards*.

A reviewer does not raise again a finding already answered with evidence on a
resolved thread. If it believes the evidence is wrong, it says so on that
thread and reopens it. A reviewer that cannot reply on a thread, such as the
Claude review workflow, says so in its summary comment with a link to the
thread instead of opening a new one. The author then reopens that thread and
answers there, so the dispute holds the merge like any open thread.

To resolve a thread programmatically, use the GraphQL `resolveReviewThread`
mutation. It takes the thread's node ID from `pullRequest.reviewThreads`, not
a REST comment ID. The REST API has no endpoint for it, and `gh` has no
built-in command, so call it through `gh api graphql`.

## Release impact and publishing

Every pull request declares exactly one advisory impact in its body, with a
rationale: `release:none`, `release:patch` or `release:minor`. The declaration
is advice to the next release, never a version change. Feature and fix pull
requests do not touch `pyproject.toml`'s version, `superglm.__version__` or
`uv.lock`'s own version pin, and carry no version-record commits; reviewers
flag any pull request that does. The code diff is authoritative; declarations
and labels are evidence only.

A release is one deliberate act on master after merging: a single bump commit
whose message is the consolidated changelog since the previous release, tagged
`vX.Y.Z` on that same commit, then published, so the version file, the tag and
PyPI move together and can never disagree. Tags remain release-only. A merge
never authorizes a tag or publication. Determine the release base from the
current published release and its matching tag, never from a version-record
commit on master; [docs/development/releases.md](docs/development/releases.md)
records the versions that were recorded but never published.

Only an explicit user request to assess, prepare or publish a release may
invoke the project-scoped `release_manager` specialist defined in
`.codex/agents/release_manager.toml`. Proactive delegation and ordinary words
such as "finish", "merge", "ship" or "deploy" do not authorize publication.
The three gates are separate requests, unless one instruction grants all three
(below), and each does only its own step:

1. "Use the release_manager agent to assess the unreleased changes as a
   release candidate." Assessment is read-only and bound to the exact base
   and head SHAs.
2. "Use the release_manager agent to prepare the approved 0.x.y." Preparation
   requires the exact approved version and assessment ID (under the single
   instruction below, the ID of the assessment it just produced). It writes the
   single bump commit via a bump-only pull request, rebase-merged under the
   linear-history rule so the release tag binds to the rebased commit on
   master. That pull request is merged only once it is green, origin/master is still at
   the assessed head, the Claude and Codex reviews have completed on its head
   commit (after a push, ask Codex again with "@codex review"), every review
   thread on it is resolved and every finding without a thread has its reply.
   If master has moved, the pull request is closed and the release starts again
   from a fresh assessment, which needs its own approval (under the single
   instruction below, the run restarts from the assessment under the same
   instruction).
   Preparation does not authorize publication.
3. "Use the release_manager agent to publish v0.x.y." Publication requires a
   new explicit instruction naming the exact tag, or the single instruction
   below.

One instruction can also grant all three. A user instruction that names an
exact version and says to release it, using the word "release" ("release
0.40", "release 0.40.1"), authorizes assessing, preparing and publishing
exactly that version, in that order, without asking again for the phrases
above. Asking only to assess, prepare or draft a release, or "ship", "deploy"
or "finish" with a version, does not qualify. A version given as 0.x means
0.x.0. Each step still runs its own checks and stops on any failure:
- the assessment must recommend the named version, and preparation uses its
  ID;
- the root agent, never the specialist, rebase-merges the bump-only pull
  request, and only once it is green, origin/master is still at the assessed
  head, the Claude and Codex reviews have completed on its head commit (after a
  push, the root agent asks Codex again with "@codex review"; a Codex review
  with no findings counts as completed when its summary comment records that
  commit), every review thread on it is resolved and every finding without a
  thread has its reply. If master has moved, the bump-only pull request is
  closed and the run restarts from the assessment under the same instruction;
- the tag, GitHub Release and PyPI version must not already exist.

An instruction to release that names no version ("release it", "cut a release")
authorizes nothing.

The specialist never merges feature pull requests, uploads distributions
directly, moves an existing tag, or bypasses `.github/workflows/release.yml`
and PyPI Trusted Publishing.

## Harness notes

- Codex: sub-agents default to `gpt-6-astra`, and the task name carries the
  model as well as the effort, as in `scores_astra_low`. Edit files with
  `apply_patch`. Put worktrees under `.worktrees/`.
- Claude Code: sub-agents run on the model the session is configured with,
  and the same effort ladder applies. Put worktrees under `.claude/worktrees/`.
