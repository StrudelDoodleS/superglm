# Developer glossary

Authoritative vocabulary for `superglm` prose, docstrings, module headers and
developer guides. Plain-English explanations for model users live under
[Explanation](../explanation/index.md) (see, for example,
[Words used above](../explanation/how-reml-chooses-smoothness.md#words-used-above)).

Use UK English in new or edited prose (`centred`, `penalised`, `optimiser`,
`minimise`, `normalised`, `reparametrisation`); do not rename existing Python
identifiers for spelling. Each entry states what the term means, where it lives,
and what it is not; full derivations and thresholds stay in the owning module.

---

## Overloaded words (disambiguate on first use)

### Four words with distinct technical senses

| Word | Distinct senses in `superglm` |
| --- | --- |
| **exact** | (1) **Unbinned fit** (`discrete=False`): no covariate histogram binning. (2) **Exact face** ($\lambda_j = \infty$): coefficients restricted to the penalty null space. (3) **Exact derivative**: full REML/LAML derivative including all mode-response terms (rather than a penalty-only or secant approximation; in `SuperLSS`, row-curvature directions may still use finite differences). (4) **Exact arithmetic**: distinguish *correctly rounded* float64 outputs, *error-free* floating-point expansions, and *exact rational* intermediates. (5) **Exact banding** (`bin_strategy="exact"` in `diagnostics/discretize.py`, `diagnostics/exact_banding.py`): post-fit rating-band discretisation with a bounded prediction gap. Always state which sense applies. |
| **weights** | (1) **`sample_weight`** (caller-supplied row weight, interpreted by `weight_semantics`). (2) **Working weights** $W$ (IRLS/PIRLS local curvature: Fisher expected or observed negative Hessian). (3) **Smoothing parameters** $\lambda_j$ (avoid calling these *"penalty weights"*). (4) **Exposure** (actuarial exposure, supplied either as the `sample_weight` of a rate response or, under a log link, via `offset=log(exposure)`). |
| **penalty** | (1) **Selection penalty** (`penalties/`, code `lambda1`, public `selection_penalty`): group or element regulariser including nonsmooth `GroupLasso` / `SparseGroupLasso` / `GroupElasticNet` and smooth `Ridge` (and `GroupElasticNet(alpha=0)`). (2) **Smoothing penalty** (`reml/penalty_algebra.py`, code `lambda2`, public `spline_penalty`): quadratic penalty per `PenaltyComponent` (roughness, null-space or identity), with unscaled base matrix $\Omega_j$, scaled matrix $\lambda_j \Omega_j$, and total $S_{\boldsymbol{\lambda}} = \sum_j \lambda_j \Omega_j$. Define `S_j` locally when using mathematical shorthand: `reml/efs_update.py` and the second-derivative comments in `reml/w_derivatives.py` use `S_j` unscaled, while `reml/w_derivatives.py`'s first-derivative formula uses `S_j` scaled by $\lambda_j$. |
| **PIRLS** | The outer penalised-IRLS loop on either route (as in `pirls_tol` and `max_pirls_iter` in `model/api.py`, and [How To Think About REML and the Solvers](../explanation/solvers-and-internals.md)). `solvers/pirls.py` implements the **proximal BCD** route only (unconstrained fits with selection active — `selection_penalty` neither `None` nor `0` — and at least one targeted fitted group). In new prose, name the inner route: **direct IRLS** (`solvers/irls_direct/`) or **proximal BCD** (`solvers/pirls.py`). |

### Ordinary words that carry their noun on first use in a module

When one of these names a glossary sense rather than ordinary English, qualify
it with its noun on first mention in a module:

- **cap** → *lambda cap* (`distributional/results/iteration.py`), *relativity cap* (`Constraint.fit.cap` in `features/constraint.py`), *grey-subspace cap* (`max_grey` in `solvers/rank.py`).
- **floor / ceiling** → *search box floor / ceiling* (`_lambda_box.py`), *relativity floor / ceiling* (`features/constraint.py`), *eigenvalue floor* (`NEWTON_EIGENVALUE_FLOOR` in `_roundoff.py`).
- **bound** → *box bound* (`_lambda_box.py`), *formation bound* (`solvers/rank.py`), *truncation/censoring bound* (`distributional/observation.py`).
- **window** → *truncation window* (`distributional/observation.py`), *bound window* (`bound_window` in `reml/convergence.py`), *stagnation window* (`stagnation_window` in `solvers/mode_score.py`).
- **support** → *row support* has two code senses — state which: (a) the distinct-row table of a compressed group (`detect_row_support` in `_group_matrix/_group_matrix_support.py`), or (b) the rows where a column or direction is non-zero (`solvers/rank.py`). Also qualify *cell support* (`detect_cell_support` in `_group_matrix/_group_matrix_support.py`), *penalty support* (`reml/penalty_support.py`), and *distribution / parameter support* (`distributional/family.py`).
- **hold** → *level hold* (`model/reml_level_hold.py`), *bound-held* (`reml/convergence.py`), *`clip_held`* (`solvers/pirls.py`, `solvers/irls_direct/_clip.py`), *editor hold* (`editor/app/state/actions.js`).
- **band** → *confidence band* (`stats/bands.py`), *rank-certification band* (`RankPolicy.certification_band` in `solvers/rank.py`), *rating band* (`diagnostics/discretize.py`, `diagnostics/exact_banding.py`).

---

## 1. Modelling units, design and coordinates

- **feature specification (`FeatureSpec`)** (`features/`, `types.py`): The basis or encoding rule alone (`Spline`, `Categorical`, `Numeric`, `RandomEffect`, ...), independent of any input column name.
- **term (`BoundTerm` / `BoundInteraction`)** (`terms.py`): A feature specification or interaction attached to its input column(s) (`s()`, `cat()`, `re()`, `term()`, `ti()`, `interaction()`, `FactorSmooth`).
- **group** (`types.GroupSlice`, `group_matrix.py`): One solver coefficient slice paired with one `GroupMatrix`. Groups and penalty components are independent decompositions. `Spline(select=True)` keeps one combined `GroupInfo` carrying multiple penalty components (`null` plus `wiggle`, or `null` plus one `d{order}` per order); `TensorInteraction(decompose=True)` splits into `bilinear` and `wiggly` groups; `SplineCategorical` emits one group per non-base level.
- **predictor** (`distributional/predictor.py`): One linear predictor $\eta_k = g_k(\theta_k)$ of a `SuperLSS` family (for example `location`, `scale`, `shape`).
- **margin** (`features/interaction.py`, `model/screening_ops.py`): One 1D component basis of a tensor-product interaction (`TensorInteraction`), one parent axis in interaction screening, or the linear numeric axis of `SplineNumeric` (centred and scaled in spreads from its training average — the plain average over positive-weight rows, weighted only under `weight_semantics="frequency"`).
- **cell** (`features/interaction.py`): One combined level pair, bin pair or band-by-level combination in a categorical or mixed interaction.
- **SSP reparametrisation** (`dm_builder.py:compute_R_inv`): Coordinates $R\theta$ with $R^\top R = B^\top W B / N + \lambda\Omega$ (plus a small numerical ridge), in which the sparsity–smoothness penalty of Meier, van de Geer & Bühlmann (2009, *Ann. Statist.* 37(6B), sec. 2.2) is a plain group norm. Applied after spline identifiability constraints, not in place of them.
- **profiled intercept** (`solvers/centered_system.py`, `reml/objective.py`): Analytical elimination of the intercept by $W$-weighted column centring $X_c = X - \mathbf{1}\,\bar{x}^\top$, writing the determinant term as $\log(\sum W) + \log|H_c|_+$. Equals the full log determinant at full rank; distinct from the raw augmented pseudo-determinant under truncation.
- **period** (`features/_spline_config.py`, `features/_spline_runtime.py`): Number of units of the input column in one full turn of a closed curve (for example 12 for months, 24 for hours).
- **turn / circle** (`features/_spline_runtime.py`): One period of a closed curve, from the lower end `a` (excluded) to the upper end `a + period` (included).
- **join** (`features/_spline_runtime.py`, `features/spline.py`): Point where a closed curve's circle is cut open for plotting and tables, representing both the lower end `a` and the upper end `a + period`; a value at the join is read as the upper end on the spline axis.
- **closed** (`features/spline.py`, `features/_spline_runtime.py`): A spline curve whose value, slope and curvature match across the join.
- **own block** (of the influence matrix $F$, `inference/covariance.py:own_influence`, `distributional/terms.py`): Diagonal block $F_{tt}$ of rows and columns belonging to one term; its trace is the term's EDF and its eigenvalues weight the closed-curve Wald test.
- **level of the blank rows** (`features/missing.py`, `_predictor_compiler.py`): One unpenalised indicator column, 1 on the blank rows and 0 elsewhere, appended to a non-categorical term that opts in with `missing="level"`, while the term's own columns hold its average row on those rows (or zeros for `Piecewise` and `OrderedCategorical` when they own a fitted level, so the level measures from base). Which term holds the level when several columns mark the same blank rows is decided once for a predictor, before any block is built.

### Design fidelity and storage routes

Keep design fidelity separate from physical storage (a `Spline` can also
override model-level `discrete` in either direction):

| Term | Public API / code | Meaning | Changes fitted answer? |
| --- | --- | --- | --- |
| **exact (unbinned)** | `discrete=False` | Basis evaluated on every observation's exact covariate value. | Baseline. |
| **lossless row-support compression** | `detect_row_support` (`_group_matrix/_group_matrix_support.py`), `SupportCompressedSSPGroupMatrix` (`_group_matrix/_group_matrix_discretized.py`) | Lossless deduplication of bit-identical design rows; aggregates weights per distinct row before contracting. | No (lossless; unrelated to `discrete=True`). |
| **binned** | `discrete=True`, `n_bins`, `BinnedRows` | Covariate histogram binning (discretisation) on up to `n_bins` bins; `BinnedRows` can also carry losslessly compressed groups. | Yes, with `n_bins`. Even when unique values $\le$ `n_bins` (lossless basis), `discrete=True` selects performance iteration, which can still change the REML optimum. |

---

## 2. Weights, offsets and units

- **sample weights & `weight_semantics`** (`solvers/dispersion.py`, `distributional/weights.py`, [Families and Dispersion Estimation](../explanation/families-and-weights.md)): Caller `sample_weight`, interpreted as **`prior`** (EDM precision $\mathrm{Var}(Y_i) = \phi V(\mu_i)/w_i$ on admissible families), **`frequency`** (integer replication count; scalar `SuperGLM` warns on fractional values via `FractionalFrequencyWeightWarning`, while `SuperLSS` rejects them), or **`case`** (weighted unit-row log-likelihood).
- **geometry weights** (`distributional/weights.py`): Row weights used to build basis and knot geometry (frequency counts under `"frequency"`, unit weights under `"prior"` and `"case"`).
- **offset** (`offset_input.py`, `distributional/offsets.py`): Known additive term on the linear-predictor scale $\eta_i$, held fixed with coefficient 1.
- **exposure**: Actuarial exposure; enters either as the `sample_weight` of a rate response or, under a log link, as `offset=log(exposure)` for a raw count response.
- **row counts & likelihood size** (`solvers/dispersion.py`, `distributional/weights.py`): Five distinct scalars — do not conflate them:
  - *Stored / input row count* (`dm.n`, `n_obs = len(y)`): all input rows, including zero-weight rows.
  - *Positive-weight row count* (`physical_count`, `count(w > 0)`): retained rows carrying strictly positive weight.
  - *Statistical observation count* (`observation_count`): `sum(w)` under `"frequency"`, `count(w > 0)` under `"prior"` and `"case"`.
  - *Scalar dispersion likelihood size* (`dispersion_likelihood_size`): `count(w > 0)` under `"prior"`, `sum(w)` under `"frequency"` and `"case"`.
  - *LSS `likelihood_count`*: `int(sum(w))` under `"frequency"`, `physical_count` otherwise.
- **dispersion ($\phi$)** (`solvers/dispersion.py`): Scale parameter of an exponential dispersion model — `1` for known-scale families (`Poisson`, `Binomial`, `NegativeBinomial`), estimated for `Gaussian`, `Gamma` and `Tweedie` (`superglm` ships no quasi-likelihood families). Distinguish the Pearson dispersion diagnostic `phi` from the profile-likelihood scale `phi_likelihood`.
- **objective unit ($2^K$, `weight_exponent`)** (`_weight_units.py`, [Objective units for very small fitting weights](subnormal-weight-units.md)): Conditional even power-of-two lift applied internally to both data weights and smoothing penalties on eligible direct-IRLS fits when the maximum fitting weight (including case weights) falls below the subnormal-guard threshold and exponent headroom permits.
- **information unit** (`_lambda_box.py`, `distributional/smoothing/initialization.py`): Power-of-two mean Fisher information per likelihood row (from the null fit with fallback in `SuperGLM`; per predictor at starting coefficients in `SuperLSS`) scaling the search box for weight/response equivariance. Defaults to `1.0` when expected information is unavailable or an explicit `max_lambda` fixes an absolute box.

---

## 3. Rank, identifiability and certification

- **numerical rank vs structural rank** (`solvers/rank.py`, `reml/penalty_algebra.py`): *Numerical rank* is the count of eigenvalues or singular values clearing the scale-aware **cutoff**. *Structural rank* is the algebraic rank fixed by the basis/penalty specification: active positive-$\lambda$ components contribute their joint range, with overlaps counted once, regardless of extreme $\lambda$ ratios.
- **equilibration** (`solvers/rank.py:_equilibrate_gram`): Diagonal scaling $E = D^{-1} G D^{-1}$ restricted to positive-scale columns, using $D = \mathrm{diag}(\sqrt{\mathrm{diag}\,G})$ on PSD Grams, square roots of absolute row maxima on indefinite symmetric matrices, and column norms on factors.
- **retained subspace & null space** (`solvers/rank.py`): Span of kept directions versus discarded directions ($N$) of the decomposed matrix.
- **cutoff** (`solvers/rank.py:RankPolicy`): Relative threshold separating retained from dropped directions (`factor_rcond` on factors; base Gram cutoff scaled by active width $n_a$ on equilibrated Grams, which `formation_limited` can raise).
- **aliased** (`model/estimability_ops.py`, `solvers/rank.py`): Direction not uniquely determined by the specified reference matrix. State whether the reference is the data Gram $X_c^\top W X_c$ (data alias, which a penalty may resolve) or the penalised Hessian $H = X_c^\top W X_c + S$ (fit alias), and distinguish structural aliases from numerical truncation.
- **separated** (`diagnostics/separation.py`, `model/separated_levels.py`): Presence of a feasible direction of recession along which coefficients diverge while the log-likelihood approaches an unattained supremum (often finite). Boundary-only categorical cells are the common special case; a smooth can also separate while carrying interior observations wherever its direction vanishes.
- **estimable** (`solvers/rank.py`, `model/estimability_ops.py`, `inference/_term_covariance.py`): A linear contrast or prediction whose projection onto the relevant null space is negligible in the specified coordinates. Non-estimable standard errors are withheld; where the prediction check applies, non-estimable predictions carry `NonEstimablePredictionWarning` (`model/estimability_ops.py` excludes `FactorSmooth`, older binned saves, some structured fits and unresolvable column centres).
- **weakly identified** (qualify which sense):
  - *Scalar REML pre-fit check* (`reml/identified.py`): An unpenalised slope with positive centred mass whose prior-weighted curvature comes only from rows at float64 rounding resolution relative to the largest prior weight; excluded from the Laplace determinant/inverse while retained in $\hat{\beta}$. Published `WeakIdentificationWarning` disclosures also include final-mode and factor/certificate findings.
  - *Structured border* (`solvers/_structured/border.py`): A truncated border direction that still carries resolved penalty curvature above its rounding error.
- **grey subspace** (`solvers/rank.py:decompose_gram_deflated`, `decompose_symmetric_deflated`): Trailing eigenvectors of the formed equilibrated Gram near the cutoff (each routine has its own selection and spectral-gap extension rule), resolved by a targeted row pass. Falls back to full-factor certification or a disclosed `resolution_limited` decision if capped or unresolved.
- **certified vs `resolution_limited`** (`solvers/rank.py`, `distributional/solver/certificate.py`): *Certified* means an outward-rounded error bound strictly clears the decision cutoff (name which decision). *`resolution_limited`* discloses finite-precision rank uncertainty without refusing the fit, including non-zero singular values discarded by an authoritative factor decomposition; the two flags are not global complements (for example, LSS rank certification can also be unavailable).
- **resolved sign**: A scalar quantity (such as a gradient or curvature entry) whose error interval strictly excludes zero. Prefer this over generic *"sign-checked"*.
- **formation error & backward error** (`solvers/rank.py`, `distributional/solver/_formation.py`): *Formation error* is $\|D^{-1}(G - H)D^{-1}\|_2$, the rounding incurred while assembling the Gram/Hessian $G$ from the exact sum $H$ of computed rows, channels and stored penalty (bounded spectrally by `formation_bound`; projection bounds are entrywise). *Backward error* is the smallest perturbation to the inputs for which a computed solve is exact.
- **unit roundoff ($u$) & $\gamma_n$** (`_roundoff.py`, `AGENTS.md`): $u = \varepsilon/2 = 2^{-53}$ (relative rounding error of one float64 operation away from underflow and overflow) and $\gamma_n = n u / (1 - n u)$ for $n u < 1$, $\infty$ otherwise (Higham 2002, sec. 3.1).

---

## 4. Smoothing search, curvature and boundaries

- **REML / LAML** (`reml/objective.py`, `distributional/smoothing/objective.py`): *Restricted Maximum Likelihood* (exact for a linear Gaussian model with identity link) and *Laplace Approximate Marginal Likelihood* (non-Gaussian GLMs, non-identity Gaussian links and `SuperLSS`). Optimisers minimise the **negative** criterion $V(\boldsymbol{\rho})$ in $\boldsymbol{\rho} = \log \boldsymbol{\lambda}$.
- **score, Fisher information & observed curvature** (`reml/observed_geometry.py`, `solvers/working_rows.py`): Always state which objective is differentiated and its sign (coefficient log-likelihood vs negative REML/LAML in $\boldsymbol{\rho}$). Distinguish the coefficient step's working curvature from the Laplace determinant's curvature: *Fisher* uses expected information, *observed* uses the exact negative Hessian of the log-likelihood.
- **EFS (Generalised Fellner–Schall)** (`reml/efs_update.py`, `distributional/smoothing/loop.py`): Safeguarded multiplicative smoothing update derived from the residual penalty effective degrees of freedom over the quadratic form $\beta^\top \Omega_j \beta / \phi$ (Wood & Fasiolo 2017; `SuperLSS` uses the terminal generalised inverse and `inverse_scale = 1`).
- **performance iteration** (`reml/discrete.py`): The cached-$W$ REML optimiser (`discrete=True`; Wood 2011, sec. 6.2), interleaving one direct-IRLS step (`fit_irls_direct(max_iter=1)`) with one working-model Newton step line-searched on cached weighted summaries. Direct exact-$W(\boldsymbol{\rho})$ REML (`reml/direct.py`, `discrete=False`) can also run performance iteration on the same design as its pre-solve.
- **Newton endgame** (`distributional/smoothing/newton.py`): Optional box-constrained damped Newton refinement on exact LAML gradients after EFS warm-up, using penalty-only Hessian $B$, damped BFGS memory or exact Hessian passes.
- **search box, lambda cap, conditioning limit & exact face** (`_lambda_box.py`, `distributional/results/iteration.py`, `distributional/smoothing/faces.py`): One smoothing-boundary ladder:
  1. **search box** (`LambdaBox` fit-wide in `SuperGLM`; `DistributionalEFSConfig` per component in `SuperLSS`): Feasible interval `relative_bounds(LAMBDA_FLOOR, LAMBDA_CEILING, unit)` $= [\text{lower}\cdot\text{unit},\; \max(\text{upper},\; \text{upper}\cdot\text{unit})]$. `SuperGLM` calls its upper end the box's **ceiling**; `SuperLSS` calls the same default bound the **lambda cap** (a finite **working infinity**).
  2. **conditioning limit** (`distributional/results/iteration.py:conditioning_limit`): Raised finite ceiling $L \max(1, \text{unit})$ that a `SuperLSS` component released beyond its lambda cap may reach (threshold $L$ configured via `maximum_lambda_conditioning`).
  3. **exact face** (`exact_face_components_`, `distributional/smoothing/penalty_face.py`): Coefficient subspace enforcing zero quadratic penalty ($\lambda_j = \infty$) on assigned non-overlapping components.
- **projected gradient** (`reml/convergence.py:project_reml_gradient`): Zeroes fixed coordinates and **bound-held** coordinates (within the log-lambda margin of a box bound with outward descent).
- **wall** (`reml/mean_space_wall.py`, `distributional/walls.py`): Boundary of a bounded predictor or family parameter (for example Tweedie power walls configured strictly inside $(1, 2)$). Its `binomial/log` instance is the **mean-space wall** ($\eta = 0$, $\mu = 1$ mathematically, enforced at the implementation's predictor cap).
- **working clip & `clip_held`** (`distributions.clip_mu`, `links.stabilize_eta`, `solvers/clip_rows.py`, `solvers/pirls.py`, `solvers/irls_direct/_clip.py`): Declared numerical guard range clamping $\eta$ and $\mu$ during IRLS (for example binomial $\eta$ and $\mu$ clips); a logit fit reads the rows the clip holds from the likelihood itself. `clip_held` is an unconverged solver termination where a binomial row remains held against its outcome at that clip.
- **flat direction** (`reml/convergence.py:freeze_flat_directions`): Smoothing direction whose projected score and curvature both sit within the flatness tolerance and which is held (frozen) for the current Newton step (Wood, Pya & Säfken 2016, step 4(b)), exempting concave shoulders with resolvable descent.
- **penalty support, penalty nullity ($M_p$) & pseudo-determinant** (`reml/penalty_support.py`, `reml/penalty_algebra.py`): *Active penalty support* is the span of the active positive components' ranges (equivalently the orthogonal complement of their common null space). *Penalty nullity* $M_p = \mathrm{rank}(H_{\text{full}}) - \mathrm{rank}(S)$ is counted in the identifiable coefficient space including the intercept. The *pseudo-determinant* $|S_{\boldsymbol{\lambda}}|_+$ is the product of positive eigenvalues on the active penalty support.
- **EDF & `edf1`** (`solvers/irls_direct/_finalise.py`): Per-coefficient slope effective degrees of freedom $\operatorname{diag}(F)$ where $F = (D + S)^+ D$ (with $D$ the centred data Gram; on a constrained face $Z$, $F = Z[Z^\top(D + S)Z]^+ Z^\top D$), and `edf1` $= 2\,\mathrm{edf} - \operatorname{diag}(F^2)$ (Wood 2013, sec. 2.4). Total model EDF adds the intercept; distinguish active-face EDF from published covariance.
- **`aic_df`** (`inference/information.py`, `reml/smoothing_cost.py`): Parameter count used by AIC and AICc: `effective_df`, plus *the smoothing's part* (what choosing each smoothing parameter on the same data cost, keyed by the names in `reml_diagnostics()["lambdas"]`), plus 1 for each family parameter the fit estimated (and the `effective_df` of any terms an editor refit holds in its offset). BIC and EBIC omit the smoothing's part. Distinct from `effective_df`, which keeps its meaning.
- **penalty target & fixed vs estimated lambda** (`types.LambdaPolicy`, `penalties/`): *Penalty target* is the subset of groups or components a selection or smoothing penalty acts on; *fixed* components keep their configured $\lambda$ while *estimated* components move in REML/LAML.

---

## 5. Solvers, shape rules, distributions and state

- **direct IRLS vs proximal BCD** (`solvers/irls_direct/`, `solvers/pirls.py`): *Direct IRLS* handles fits with selection off (`selection_penalty` is `None` or `0`), fits with no targeted group, and fit-time constrained QP fits. *Proximal BCD* (`solvers/pirls.py`) handles unconstrained fits with active selection and at least one targeted group (including targeted `Ridge`).
- **coefficient mode** (`solvers/`): Maximiser $\hat{\boldsymbol{\beta}}(\boldsymbol{\lambda})$ of the penalised log-likelihood at fixed smoothing parameters.
- **active constraint face, working set, binding row & KKT certificate** (`solvers/constrained_qp.py`): In constrained QP steps, the *working set* is the active linear inequality rows currently held as equalities (warm working sets may include non-binding rows); *binding rows* have zero primal slack within tolerance and define the **active constraint face** (distinct from a smoothing *exact face*). Dual-multiplier feasibility and optimality are verified by the *KKT certificate*.
- **NCV (Neighbourhood Cross-Validation)** (`ncv/`): Leave-out smoothing selection over user-defined observation neighbourhoods.
- **PSST (Penalised Smooth Score Test)** (`model/screening_ops.py`, `screening/`): One-pass interaction screening score ranking candidate pairs at fixed complexity — a ranking score, not a calibrated p-value.
- **fit-time rule vs post-fit repair** (`features/constraint.py`, `constraints.py`, `model/shape_ops.py`, `distributional/shape_repair.py`): *Fit-time rules* (`Constraint.fit.*`, including **relativity cap** `Constraint.fit.cap`) are enforced during fitting via active-set QP (flat stretches may be enforced directly in the basis; `fit_path()` and unsupported `SuperLSS` rules can warn and fit unconstrained). *Post-fit repair* (`Constraint.postfit.*`) projects a single whole-curve monotonicity or curvature rule onto the shape cone after an unconstrained fit.
- **stretch & reach** (`features/_stretch.py`, `features/_reach.py`): A *stretch* is a sub-range `(lo, hi)` (open, labelled or estimated: `below`, `above`, `within`) on which a shape rule or interaction acts. *Reach* (`.with_interactions`) extends a main-effect shape rule across interaction slices (sufficient and potentially conservative for spline partners).
- **level hold** (`model/reml_level_hold.py`): Affine restriction of a REML design that holds separated directions (categorical levels, crossed cells, numeric values, per-level numeric slopes, and joint sets) through the offset while smoothing the remaining freely fitted terms. Rows moved by those directions carry weight 0 in the search (`PIRLSResult.separated_rows`) and keep a prediction at or below the search's first fit (or at or above it on an all-1 binomial boundary).
- **splice** (`distributional/splice.py`): Piecewise severity law joining a **body** distribution on $y \le u$ to a generalised Pareto **tail** on excesses $y - u \mid y > u$ above **threshold** $u$, with exceedance probability $q$ fitted separately (`split`) or supplied by the body (`layer`).
- **in force & waiting changes** (`editor/session.py`, `editor/staging.py`, `editor/cv.py`): The *in-force* model is the editor session's active fitted model plus its current curve edits; *waiting changes* are queued structural edits awaiting a single Refit.

---

## 6. Subsystem vocabularies (defined at their owners)

Terms scoped to one subsystem or one file live with their owner rather than
here:

- **Structured elimination** (*arrow*, *nested Schur*, *border*, *block leaves*, *balance tree*): `src/superglm/solvers/_structured/`.
- **Distributional family plumbing** (*channel*, *carrier*, *jet*, *declared family*): [Adding a distributional family](internals/distributional-family-development.md).
- **Editor frontend & backend lifecycles** (*revision*, *fit token*, *superseded*, *timeline*, *editor evidence*): [SuperGLM Editor Frontend for Python Developers](internals/editor-frontend.md) and `notes/audit/2026-11-09-implicit-state-machines/README.md`.
- **Single-module mechanics**: *shoulder* (`reml/convergence.py`), *stencil* (`distributional/smoothing/derivatives.py`), *endpoint authority* (`distributional/smoothing/authority.py`), *presolve* (`reml/direct.py`), *pass table* (`_group_matrix/_group_matrix_algebra.py`), *lookup plan* (`_group_matrix/_lookup_tables.py`), *rung* (`solvers/centered_system.py`), *row-block panel* (`distributional/solver/_ordinary_packing.py`), *representative columns* (`solvers/rank.py`).
