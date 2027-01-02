# What checks superglm from outside

## The rule

Every pull request that adds or changes a family, term, option or user-facing number adds or updates its row here. Where nothing outside checks a part of the library, its row says "none". Copyleft libraries are run as black boxes and their answers kept; their source code is never opened.

*Outside* means another library, or an independent reference that shares no code with superglm: high-precision arithmetic, a published series, or SciPy's optimiser on a likelihood written out by hand. Those independent references are marked "own reference". Comparing superglm with its own earlier output, a refit of itself or another of its classes is not an outside check and does not count here.

The *Runs* column uses five words, alone or paired (for example, `PR, real data` when checks span both).

| Word | What it means |
|---|---|
| PR | Every pull request, on all five GitHub machines. Answers from R and some Python references were computed once and kept in the test or its fixture; other Python libraries run live |
| Windows PR | Every pull request, on the Windows machine only (the only GitHub machine with R installed) |
| real data | The `Real data` workflow, which fetches the French motor book (freMTPL2). It runs on pull requests that change code, tests or dependencies, and is not a required check |
| sweep | Once, on 27 December 2026, on master `ac4df0918`: 319 simulated books, one random seed per design, against mgcv 1.9-5 and glmmTMB. The runner is not in the repository, so nothing repeats it |
| by hand | Run once on the date given, with nothing repeating it |

In the sweep, "agree" means that with each library choosing its own smoothing, the worst row stays within 0.2 of the outside standard error or 0.2% of the mean. Each sweep count combines `SuperGLM` and `SuperLSS` across all terms and books for that distribution.

Test file names are in `tests/` unless another folder is given. Where a script in `tests/oracles/` produced the kept answers, the row names it.

## Where nobody checks

- **Surfaces and factor smooths in the workbook:** none; compared only with our own `predict` (other workbook tables are checked on pull requests against mgcv, glmmTMB and R).
- **Simpler and less-used terms:** none for `"bs"` and `"ns"` splines, steps between ordered levels, polynomials, change points, joined levels of a plain factor, number-by-factor, number-by-number or polynomial pairs, the value shown for claimless levels, or `Piecewise` beyond one rising line against SciPy.
- **Tweedie power with REML:** no pull request checks Tweedie power beside curves or random effects; by hand on 27 December 2026 it is 0.11 to 0.12 too low beside a thin random effect (an open fault). Negative binomial size is checked to 0.001 against mgcv beside two curves and beside two curves with a random effect on one synthetic dataset; on the French motor dataset it must only exceed 100 (where mgcv gives 17,541).
- **Some curve p-values in `SuperLSS` and robust standard errors:** in `SuperLSS`, `"fs"` factor smooths have no outside p-value check, and negative binomial and Tweedie curves are checked against mgcv by hand only (Gaussian and gamma curves, `OrderedCategorical` splines and tensors are checked on pull requests in `test_outside_answers.py`); robust and cluster standard errors have no outside-package check with curves or in `SuperLSS` (`SuperLSS` is checked against numerical scores of SciPy densities in `test_lss_sandwich_covariance.py`).
- **Binned fits (`discrete=True`):** checked against mgcv only for Poisson with a random effect, `"fs"` and `"sz"` factor smooths, the AIC count and `curve_check`; everything else is checked only against our unbinned fit.
- **Large-loss laws and splices as whole fits:** none for `TwoPieceLogNormalLSS`, `ZIT` or whole `Splice` fits; `LomaxLSS`, curve-free censored or truncated fits and `Splice` pieces use SciPy on written-out likelihoods, with none for censored or truncated amounts with a curve.
- **Intervals of a chance or a layer:** none (quantile intervals and `portfolio` are checked for a hurdle gamma against R's simulation).
- **Hold-out smoothing (`fit_ncv`) and post-fit criteria:** `fit_ncv` is checked against mgcv only for Gaussian with the identity link and Poisson with the log link (including offsets); every other family and link is checked only internally against our own leave-block-out refits and finite differences, and none for AIC and BIC after `fit_ncv` or under a shape rule.
- **Hurdles, Dirichlet, tied zeros and extra links:** none for generalised gamma or log-logistic hurdles, curves in the default form of a hurdle, or cauchit, inverse squared, square root and power links (Dirichlet and tied zeros use only SciPy on our written-out likelihood).
- **Remaining modelling and evaluation tools:** none for lasso and group-lasso penalties (`fit_path`), lift, Lorenz curve and Gini, `cross_validate` scores of complete rows, `term_importance`, `term_drop_diagnostics` or interaction ranking (`screen_interactions`).

## The libraries

Versions are those used to produce the kept or hand-run answers (R and `mssm`) or pinned in `uv.lock` (the other Python libraries). R is 4.5.0.

| Library | Language, version | Licence | Read its source? | What it can judge | What to watch for |
|---|---|---|---|---|---|
| mgcv | R, 1.9-5 (one test uses the runner's own) | GPL (>= 2) | Never | Curves, tensors, random effects, REML, smoothing by hold-out, standard errors, multinomial, Gaussian, gamma and Tweedie with two parameters | Give it our knots, our centring and the smoothing penalty's own scale; see the last section |
| scam | R, 1.2-23 | GPL (>= 2) | Never | Rising, falling, convex and concave curves | It states each shape on the coefficients, which is stricter than on the curve |
| glmmTMB | R, 1.1.15.2 | AGPL-3 | Never | Random effects, negative binomial with a modelled size, zero-inflated counts, AIC | Its prediction standard errors include the uncertainty of the spread |
| gamlss, gamlss.dist | R, 5.5-5 and 6.1-11 | GPL-2 or GPL-3 | Never | Generalised gamma, generalised Pareto, log-normal, two-piece laws; AIC | Different parameters from ours; the tests hold the maps |
| pscl | R, 1.5.9 | GPL-2 | Never | Count hurdles | No curves |
| flexsurv | R, 2.4.0 | GPL (>= 2) | Never | Generalised gamma and log-logistic laws | No curves |
| tweedie, statmod | R, 3.3.2 and 1.5.3 | GPL (>= 2); GPL-2 or GPL-3 | Never | The Tweedie density and the power's profile | No curves |
| quadprog, numDeriv | R, 1.5-8 and 2016.8-1.1 | GPL (>= 2); GPL-2 | Never | Best curve under a shape rule; standard errors from R's densities | They fit nothing by themselves |
| MASS | R, 7.3-65 | GPL-2 or GPL-3 | Never | Negative binomial, AIC | No curves |
| sandwich | R, 3.1-3 | GPL-2 or GPL-3 | Never | Standard errors by cluster | Say which small-sample factor is meant |
| R itself (`glm`, `ppois`, `binom.test`, `pnbinom`) | R, 4.5.0 | GPL | Never | Plain GLMs, exact confidence limits, probabilities | |
| jsonlite | R, 2.1.0 | MIT | Yes | Nothing: it carries the answers | |
| statsmodels | Python, 0.15.0 | BSD-3-Clause | Yes | Plain GLMs, robust standard errors, multinomial, zero-inflated counts, score tests | Two weight arguments: `freq_weights` and `var_weights` |
| mssm | Python, 1.2.5 | GPL-3 | Never | Curves by group | Its REML is an approximation: compare at fixed smoothing |
| glum | Python, 3.5.0 | BSD-3-Clause | Yes | Plain GLMs | Its covariance carries n / (n − p) |
| scikit-learn | Python, 1.9.0 | BSD-3-Clause | Yes | Multinomial | Turn its regularisation penalty off |
| patsy | Python, 1.0.2 | BSD-2-Clause | Yes | The basis of a closed curve | |
| SciPy | Python, 1.18.0 | BSD-3-Clause | Yes | Densities and quantiles; its optimisers fit a likelihood written by hand | It fits nothing by itself: the likelihood is ours to state |
| mpmath | Python, 1.3.0 | BSD | Yes | Densities, chances and derivatives to 50 digits and more | |
| SymPy | Python, 1.14.0 | BSD | Yes | Derivatives of each density | |

Libraries and uses not covered yet, and the gap each could close:

| Library | Gap |
|---|---|
| gamlss2, bamlss | Curves in every parameter of the generalised gamma, log-logistic and two-piece laws |
| evgam | Generalised Pareto with curves |
| VGAM | Dirichlet, Lomax, generalised Pareto |
| DirichletReg | Dirichlet |
| flexsurv (with censoring), survival | Generalised gamma, log-logistic and log-normal with censored or truncated amounts |
| ReIns | A body and a Pareto tail joined |
| lme4 | Random effects with gamma amounts |
| GPBoost, INLA | Several random effects at once, on larger books |
| brms | Intervals that include the uncertainty of the smoothing |
| glmnet, grpreg | Lasso and group-lasso paths |
| marginaleffects | Differences between quotes |

## What checks what

### Families of `SuperGLM`

| Family | Outside check | Compared, and how closely | Where | Runs |
|---|---|---|---|---|
| `Poisson` | statsmodels, glum | Plain model: coefficients, deviance, standard errors to 3e-6 | `test_audit_cross_oracles.py` | PR |
| | mgcv | Two P-splines by REML: smoothing 0.3%, degrees of freedom 0.002, deviance 1e-5 | `test_reml_mgcv_parity.py`; `reml_parity_reference.R` | PR |
| | mgcv | All terms: 32 of 36 agree, 4 are off | | sweep |
| `Gaussian` | statsmodels, glum | Plain model: coefficients, deviance, dispersion, standard errors to 3e-6 | `test_audit_statsmodels_glum.py`, `test_audit_cross_oracles.py` | PR |
| | mgcv | All terms: 24 of 24 agree | | sweep |
| `Gamma` | statsmodels, glum | As `Gaussian` | the same two | PR |
| | mgcv | Two P-splines by REML, as `Poisson`; dispersion 3e-6 | `test_reml_mgcv_parity.py` | PR |
| | mgcv | French claim amounts: deviance 0.1%, average prediction 5%, dispersion 10%, degrees of freedom within 2 | `test_realdata_parity.py`; `realdata_parity_reference.R` | real data |
| | mgcv | All terms: 22 of 24 agree | | sweep |
| `Binomial` | statsmodels | Plain model: log-odds, probabilities, standard errors and log-likelihood, 1e-5 of a standard error | `test_outside_answers.py`; `outside_answers_statsmodels.py` (`outside_answers_books.py` writes the datasets, `outside_answers_keep.R` stores R answers) | PR |
| | mgcv | One curve by REML: 0.001 of a standard error | the same; `outside_answers_mgcv.R` | PR |
| | statsmodels, mgcv | Conversion by channel, and with a curve at a given smoothing: predictions and standard errors 1e-7 | | by hand, 24 December 2026 |
| | R's `glm` | Multi-trial proportions, plain model, logit: coefficients (1e-8), deviance, null deviance, log-likelihood, AIC and BIC (1e-9), and deviance residuals (1e-7) | `test_binomial_trials.py` | PR |
| | own reference | Multi-trial proportions against expanded one-trial-per-row fits (curve by REML, four links: 1e-5 of a standard error) and against SciPy's binomial law (quantile residuals, log score, CRPS to 1e-9) | the same | PR |
| | pscl | The yes/no half of a two-model hurdle, complementary log-log link, no curves: 1e-6 | `test_outside_pins.py` | PR |
| | mgcv | All terms: 14 of 18 agree, 3 are close, 1 is off | | sweep |
| `NegativeBinomial` | mgcv | Size found with REML: 10% and 5% on two books | `test_nb_theta_estimation_correctness.py`; `dispersion_mgcv_reference.R` | PR |
| | mgcv | 1,200-row dataset, two curves, and two curves with a random effect: size 0.001, linear predictors 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| | glmmTMB, MASS, gamlss | AIC and BIC with the size found, no curves: 0.001 | `test_information_criteria.py`; `aic_engines_reference.R` | PR |
| | mgcv | French counts with the size *given* as 1000: degrees of freedom within 2, average 5% | `test_realdata_parity.py` | real data |
| | mgcv, glmmTMB | All terms: 25 of 27 agree | | sweep |
| `Tweedie` | statsmodels | Plain model, power given: 1e-10 where both have converged | `test_statsmodels_coef_consistency.py` | PR |
| | mgcv | One curve by REML, power 1.5: deviance 0.1%, average 0.2%, dispersion 2% | `test_tweedie_reml_reference.py`; `dispersion_mgcv_reference.R` | PR |
| | mgcv | The density, its slope and curvature | `test_tweedie_lss_kernel.py`; `tweedie_density_mgcv_reference.R` | PR |
| | mgcv | All terms, power 1.5: 30 of 34 agree | | sweep |
| `SuperGLMRegressor` | none of its own | It hands the fit to `SuperGLM` | | |
| `SuperGLMClassifier` | none of its own | It hands the fit to `SuperGLM` with `Binomial`, or to `SuperLSS` with `MultinomialLSS` for three or more classes | | |

### Families of `SuperLSS`

Every density below, together with its derivatives, is checked on every pull request against mpmath, SymPy or SciPy (own reference: `test_all_scalar_observations.py`, `test_zero_laws.py`, `test_family_derivatives_symbolic.py`, `test_multinomial_lss.py`, `test_dirichlet_lss_family.py`). The table below covers whole fits: what comes out when each distribution is fitted to data.

| Family | Outside check | Compared, and how closely | Where | Runs |
|---|---|---|---|---|
| `GaussianLS` | mgcv | A varying slope in the mean and in the spread: 0.1% | `test_outside_pins.py`; `outside_pins_reference.R` | PR |
| | mgcv | A model with a repeated column: 1e-7 | `test_lss_terminal_rank_certificate.py`; `lss_alias_mgcv_reference.R` | PR |
| | mgcv | Curves in both parameters | counted under `Gaussian` | sweep |
| `StudentTLSS` | mpmath | Row law and windows, every derivative to order 4 along random directions | `test_student_t_lss_family.py` | PR |
| | SciPy | Coefficients and standard errors on complete, right-censored and left-truncated rows: 1e-3 and 2e-3 standard errors | `test_student_t_lss_family.py` | PR |
| | own reference | Ten simulated datasets (terms, offset, counts, censoring): log-likelihood 1.3e-9, coefficients 4e-5 standard errors; 39 of 40 awkward datasets at default steps (the fortieth reaches the optimum with `max_inner_iter=1000`) | | by hand, 30 December 2026 |
| | gamlss 5.5-5 (`TF`), hett 0.3-3 | Through the same reference: nine finite datasets, log-likelihood 2.4e-8 | | by hand, 30 December 2026 |
| `BoxCoxTLSS` | mpmath | Row law and windows for both forms, all derivatives to order 4 along random directions | `test_box_cox_t_lss_family.py` | PR |
| | SciPy | Coefficients and standard errors on complete, right-censored, left-censored and left-truncated rows, both forms: within 5e-3 standard errors | `test_box_cox_t_lss_family.py` | PR |
| | own reference | Ten simulated datasets in both forms (terms, counts, censoring) and 40 awkward datasets: log-likelihood within 6e-7, coefficients within 1.3e-5 standard errors; 40 of 40 awkward datasets reach the best optimum | | by hand, 30 December 2026 |
| | gamlss 5.5-5 (`BCTo`, `BCCGo`) | Centile curves of BMI by age (NHANES 2017–2018, ages 2 to 19), each choosing its own smoothing: median gap at most 0.3% (boys) and 1.1% (girls) | | by hand, 30 December 2026 |
| `GammaLS` | own reference | An intercept in each parameter, solved with SciPy | `test_gamma_ls_vertical_slice.py` | PR |
| | mgcv 1.9-3 | French claim amounts, curves in both: mean 0.16% and CV 0.28% on average, one CV 27.5% away | `benchmarks/lss_repair_mgcv.R` | by hand, 14 September 2026 |
| | mgcv | Curves in both parameters | counted under `Gamma` | sweep |
| `BetaLSS` | mpmath, SciPy | Row law and derivatives to order 2, distribution functions, tail means, mean excess and CRPS; steep slopes against SciPy's optimiser on a written-out likelihood | `test_beta_lss_family.py` | PR |
| | own reference | 64 rows to order 4 (1.6e-9 at precision 1e6); ten simulated datasets (log-likelihood 7e-14 relative, coefficients 3e-7, standard errors 8e-8); 40 awkward datasets at the reference optimum from the family's own start | | by hand, 30 December 2026 |
| | mgcv 1.9-5 (`betar`, REML) | One smooth in the mean: precision 2e-10 relative, fitted curve 3e-9 against the same criterion worked by hand | | by hand, 30 December 2026 |
| `GammaMixtureLSS` | mpmath | Row law, every derivative to order 4 along random directions | `test_gamma_mixture_lss_family.py` | PR |
| | own reference | Seven simulated books with terms, an offset, case weights and separate CVs (32 starts each): log-likelihood 1e-11, coefficients 3.4e-8, standard errors 4.3e-8 | | by hand, 30 December 2026 |
| | own reference | One smooth and 12 random-effect groups by REML against the dense criterion: log smoothing parameters 1.8e-6, fitted mean 7e-8 | | by hand, 30 December 2026 |
| `PoissonLS` | mgcv | All terms | counted under `Poisson` | sweep |
| `NegativeBinomialLS` | glmmTMB | Terms and offset in the size, no curves: chances, 99% point, counts to 1e-6 | `test_outside_pins.py` | PR |
| | glmmTMB | Size with a curve | counted under `NegativeBinomial` | sweep |
| `TweedieLSS` | mgcv | The density, as `Tweedie` | `test_tweedie_lss_kernel.py` | PR |
| | mgcv | Whole fits | counted under `Tweedie` | sweep |
| `LogNormalLS` | gamlss | A slope in each parameter: predictors, standard errors and log-likelihood, 1e-5 of a standard error | `test_outside_answers.py`; `outside_answers_gamlss.R` | PR |
| | own reference | Censored and truncated amounts against SciPy's best fit: 1e-5 | `test_lss_response_bounds.py` | PR |
| | mgcv on the logarithm | All terms: 15 of 16 agree; the other is a tie | | sweep |
| `GeneralizedGammaLSS` | gamlss, flexsurv | A slope in each parameter, as `LogNormalLS` | `test_outside_answers.py`; `outside_answers_gamlss.R` | PR |
| `GB2LSS` | mpmath, SciPy's beta-prime | Row law and censored or truncated windows to order 4 along random directions (50-digit arithmetic); distribution functions, moments, expected shortfall, CRPS and Burr XII / Dagum / log-logistic MLEs | `test_gb2_lss_family.py` | PR |
| | own reference | 56 positive-tail rows to order 4 (235-digit arithmetic); 19 fits across 10 simulated datasets in both forms (log-likelihood 4e-15 relative, 2.5e-10 at tail 0; coefficients 1.1e-6, standard errors 9.3e-7); 40 of 40 awkward designs at the optimum (3e-11); REML smooth and random effect | | by hand, 30 December 2026 |
| | flexsurv 2.4.0, gamlss.dist 6.1-11, VGAM 1.1-15, GB2 2.1.2 | Independent reference densities (5.5e-12; 3.3e-8 for GB2) and 23 matched refits (5.9e-8 in log-likelihood), used as black boxes | | by hand, 30 December 2026 |
| `GeneralizedParetoLSS` | own reference | One covariate in the scale, against SciPy's best fit, and a fit with a deductible and with a limit: 1e-4 | `test_generalized_pareto_lss_vertical_slice.py`, `test_lss_response_bounds.py` | PR |
| | gamlss, gamlss.dist density | A slope in each parameter, as `LogNormalLS` | `test_outside_answers.py`; `outside_answers_gamlss.R` | PR |
| `LomaxLSS` | own reference | A small fit against SciPy's optimiser on the textbook density | `test_declared_scalar_vertical_slice.py` | PR |
| `LogLogisticLSS` | own reference | As `LomaxLSS` | the same | PR |
| | flexsurv | A slope in each parameter, as `LogNormalLS` | `test_outside_answers.py`; `outside_answers_gamlss.R` | PR |
| `SHASHLSS` | mpmath | Row law to order 4 and censored, truncated or narrow windows to order 3 (40–50 digits); moments, quantiles and expected shortfall | `test_shash_lss_family.py` | PR |
| | mgcv 1.9-3 (`shash`, `phiPen = 0`), gamlss 5.5-5 (`SHASHo2`) | A line and a factor in `location` alone, where the median form is the same model: slopes (`1e-7` mgcv, `1e-5` gamlss), standard errors (`1e-6`), log-likelihood (`1e-6`) and mapped constants (`1e-6`), recorded from black-box runs | `test_shash_lss_family.py` | PR |
| | own reference | 75 rows to order 4 (210-digit arithmetic: derivatives `9e-13`, windows `3e-13`, mean `4e-14`, CRPS `2e-9`); regressions without `skew` terms within `4e-12` in log-likelihood and `1e-6` relative SEs; all 40 awkward designs converge (36 within `1e-6`, four within `1.6e-5`); REML smooth within `7e-4` | | by hand, 30 December 2026 |
| | none | Terms in `scale`, `skew` or `tail` define a different regression model from mgcv's `shash` and gamlss's `SHASHo2`, so no outside package checks them | | |
| `TwoPieceNormalLSS` | gamlss, gamlss.dist density | A slope in each parameter, as `LogNormalLS` | `test_outside_answers.py`; `outside_answers_gamlss.R` | PR |
| | own reference | Variance against quadrature over the density: 1e-9 | `test_two_piece_lss_family.py` | PR |
| `TwoPieceLogNormalLSS` | own reference | Variance in both forms against quadrature over the density: 1e-9 | `test_two_piece_lss_family.py` | PR |
| | none | Whole fits: without skew it is `LogNormalLS`, which is our own code | | |
| `MultinomialLSS` | statsmodels, scikit-learn | Plain model: log-odds 1e-8, standard errors 1e-6 | `test_multinomial_engines.py` | PR |
| | mgcv | One curve by REML: standard errors 0.1% | the same; `multinomial_mgcv_reference.R` | PR |
| | mgcv | All terms: 12 of 14 agree | | sweep |
| `DirichletLSS` | own reference | Small fits, standard errors and smoothing against SciPy on the density written out: 3e-6 | `test_dirichlet_lss_vertical_slice.py` | PR |
| `ZIP` | statsmodels | Its `"base"` form, no curves: 1e-4 of a standard error | `test_zero_laws.py`; `zero_laws_reference.py` | PR |
| | glmmTMB | Curves and random effects: 4 of 8 agree, 2 are close, 2 are off because glmmTMB stopped at the worse answer | | sweep |
| `ZINB` | statsmodels | As `ZIP` | the same two | PR |
| | glmmTMB | 4 of 7 agree, 3 are close | | sweep |
| `ZIT` | none | Whole fits: only against our own simpler law | | |
| `TiedZeroInflated` (`ZIP`, `ZINB` or `ZIT` with `tied=True`) | own reference | The published density (So, 2024) in one setting; one small fit against SciPy on the likelihood written out | `test_tied_zeros.py` | PR |
| `Hurdle` | mgcv | Poisson, `"base"` form, curves by REML: 0.2% | `test_zero_laws.py`; `zero_laws_reference.py` | PR |
| | pscl | Negative binomial, no curves: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_r.R` | PR |
| | own reference | Gamma and log-normal in the default form, offsets in both parts, no curves, against R's densities and optimiser: 1e-5 of a standard error | the same | PR |
| | mpmath | Count distribution function (2e-10), integer quantiles and draws at base means from 1e-300 to 10 against 60-digit sums | `test_zero_laws.py` | PR |
| | own reference | Level without a zero in base-form Poisson and gamma fits, other levels' linear predictors and standard errors against the fit without that level: 1e-5 | `test_lss_separated_levels.py` | PR |
| | none | Generalised gamma, GB2 and log-logistic amounts; curves in the default form | | |
| `Splice` | own reference | Chances, quantiles, mean, variance and layers of a gamma body with a Pareto tail: 1e-10. One fit against SciPy's best fit of each piece | `test_splice_law.py`, `test_splice.py` | PR |
| | none | No other program has fitted a splice of ours | | |

### Terms

| Term | Outside check | Compared, and how closely | Where | Runs |
|---|---|---|---|---|
| `Numeric`, `Categorical` | statsmodels, glum | Coefficients and standard errors to 3e-6 | `test_audit_cross_oracles.py`, `test_statsmodels_coef_consistency.py` | PR |
| Levels with no claims | mgcv | Other rows' predictions and standard errors: 1e-6 | `test_claimless_values.py`; `claimless_mgcv_reference.R` | PR |
| | none | The value shown for such a level itself | | |
| `Spline`, `"ps"` | mgcv | By REML, as the `Poisson` row | `test_reml_mgcv_parity.py` | PR |
| `Spline`, `"cr"` (the default) | mgcv | Smoothing given: predictions, differences, standard errors, degrees of freedom to 1e-6 | `test_outside_pins.py` | PR |
| | mgcv | By REML, all families above | | sweep |
| `Spline`, `"bs"` and `"ns"` | none | | | |
| `Spline`, `"cc"` (closed) | mgcv | By REML: predictions 2e-4, standard errors 0.1% | `test_periodic_spline.py`, `test_outside_pins.py` | PR |
| | patsy with statsmodels | No smoothing: 1e-6 | `test_outside_pins.py`; `outside_pins_reference.py` | PR |
| `OrderedCategorical` | mgcv | Curve over the levels by REML: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| | statsmodels | On straight lines without smoothing: standard errors to 1e-7 for joined levels under any names, and effects and standard errors to 1e-6 when blank rows have claims only beside a level of another term | `test_ordered_categorical_basis_reporting.py`, `test_separated_level_disclosure.py` | PR |
| | none | Steps between the levels | | |
| `Piecewise` | own reference | One rising line against SciPy's bounded least squares | `test_piecewise_rules.py` | PR |
| `Polynomial`, `PolynomialRange` | none | | | |
| `ChangePoint` | none | | | |
| `RandomEffect` | mgcv | Gaussian and Poisson: spread, effects, predictions 2e-5; standard errors of other terms, gamma included, 1e-4 | `test_random_effect_mgcv_parity.py`; `random_effect_mgcv_reference.R`, `group_errors_mgcv_reference.R`, `level_effects_mgcv_reference.py` | PR |
| | mgcv | Tweedie: spread 0.5% and 5% on two books | `test_tweedie_reml_exact_scale.py`; `dispersion_mgcv_reference.R` | PR |
| | glmmTMB | Quote for a dealer never seen: 0.1% | `test_outside_pins.py` | PR |
| | mgcv | Two crossed or nested, Poisson and gamma: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| | glmmTMB | Spread of each of the two (Poisson, Gaussian and gamma): 0.1% | the same; `outside_answers_glmmtmb.R` | PR |
| `FactorSmooth`, `"fs"` | mgcv, given our smoothing penalties | Gaussian and Poisson: predictions 0.07% to 0.9% | `test_factor_smooth_mgcv_parity.py`; `factor_smooth_mgcv_reference.py`, `factor_smooth_mgcv_reference.R` | PR |
| | mgcv, mssm | `m=1`, Poisson by REML, two books: log predictions 1e-4 | | by hand, 24 December 2026 |
| `FactorSmooth`, `"sz"` | mgcv | Gaussian and Poisson by REML: 0.1% to 1.2% | `test_factor_smooth_sz_mgcv_parity.py`; `factor_smooth_sz_mgcv_reference.R` | PR |
| | mgcv | Thin groups, smoothing given, Poisson and Tweedie: 1e-8 | `test_sz_thin_groups.py`; `sz_thin_groups_mgcv_reference.R` | PR |
| | mgcv | Gaussian `SuperLSS` by REML: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| Curve by group | mgcv | Gamma, smoothing given: standard errors 1e-6 | `test_penalized_standard_errors.py`; `penalized_standard_errors_mgcv_reference.py`, `penalized_standard_errors_mgcv_reference.R` | PR |
| | mgcv | By REML, Poisson and Gaussian `SuperLSS`: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| Varying slope (curve times number) | mgcv, statsmodels | By REML 0.1%; no smoothing 1e-6 | `test_outside_pins.py` | PR |
| Tensor of two curves | mgcv | One: month by age, Poisson: predictions 5e-4 | `test_periodic_interactions.py` | PR |
| | mgcv | With both main curves by REML, Poisson and Gaussian `SuperLSS`: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| Factor by factor | mgcv | Its joint test in `summary()`: 1e-6 | `test_outside_pins.py` | PR |
| Number by factor, number by number, polynomial pairs | none | | | |
| Levels joined (`LevelGrouping`, `collapse_levels`) | none | Plain factors (`OrderedCategorical` is checked above) | | |

### Ways of fitting

| Way | Outside check | Compared, and how closely | Where | Runs |
|---|---|---|---|---|
| `fit`, unpenalised | statsmodels, glum | See the families | | PR |
| `fit`, smoothing given | mgcv | See `"cr"`, `"sz"` and curve by group | | PR |
| `fit_reml`, `SuperGLM` | mgcv | Poisson, gamma, Gaussian, binomial and Tweedie above | | PR |
| `fit_reml`, `SuperLSS` | mgcv | Gaussian, gamma, multinomial and Poisson hurdle above | | PR |
| | mgcv, glmmTMB | Other families above | | sweep |
| Mean and spread curves on a skewed column by `fit_reml`, `SuperLSS` | own reference | Simulated amounts under `Hurdle(GammaLS())`, `TweedieLSS` and `LogLogisticLSS` with constant true spread (two tables of each, 300 to 1,500 rows): fits converge and the fitted spread stays within a factor of 10 of the truth in every row, including the lone last row | `test_lss_skewed_start.py` | PR |
| A scale by `fit_reml`, `SuperLSS` | glmmTMB (`REML = TRUE`) | Gaussian sigma by group or numeric covariate, and gamma CV by group, beside a random effect: scale 1e-4, random-effect SD 1e-3 | `test_lss_scale_reml.py`; `scale_reml_reference.R` | PR |
| | mgcv | Single Gaussian sigma beside three curves against `gaussian()`: sigma squared 1e-5. Negative binomial `nb()` size, and Tweedie `tw()` dispersion and power, beside a 40-level factor with nothing to smooth: 5e-4 | `test_outside_answers.py`, `test_lss_scale_reml.py` | PR |
| | own reference | Closed forms (RSS / (n - p), balanced groups, one sigma per group, log-normal, Grubbs 1948 two-instrument model) and location-parametrised generalised gamma with groups (criterion minimised over scale and shape): 1e-3 | `test_lss_scale_reml.py` | PR |
| | own reference | Errors of the dispersions of two Tweedie groups, both with the power at its limit, against fits of their own rows: 1% | `test_lss_scale_reml.py` | PR |
| | none | Variance of a random effect inside a scale beside a mean random effect with few rows per level: half to a fifth of the truth, as in mgcv's `gaulss` (open fault) | | |
| `fit_ncv` | mgcv | Gaussian and Poisson, five ways of holding out: score, fit, standard errors | `test_fit_ncv_mgcv.py`; `ncv_mgcv_reference.py`, `ncv_mgcv_reference.R` | PR |
| | mgcv | Poisson with an offset, leaving out rows or groups: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| | own reference | Gaussian/log, Poisson/sqrt, Gamma, Tweedie, negative binomial and binomial: analytical gradient against finite differences to 1e-5, and one-step held-out predictions against our own leave-block-out refits (error decaying quadratically with block influence) | `test_ncv_engine.py` | PR |
| | own reference | Event-free reference level (single rows, 12 and 50 folds, and beside a constant or duplicated column): criterion within 1e-8 and smoothing within 1e-2 of the same model with another reference; row-factor coordinates within 1e-10 (criterion) and 1e-8 (gradient). Left-out rows: criterion matches the remaining rows' sum to 1e-12, gradient matches finite differences to 1e-6, and a Poisson log-link fit with one `x` of 1,000 recovers the true log curve within 0.25 RMSE | `test_fit_ncv.py`, `test_ncv_engine.py` | PR |
| Size of a negative binomial | mgcv | 0.001 on one dataset, 10% and 5% on two others, see `NegativeBinomial` | | PR |
| | mgcv | French counts: ours need only pass 100, where mgcv has 17,541 | `test_realdata_parity.py` | real data |
| | own reference | Interval of the size, against SciPy: 2e-6 | `test_profile_ci.py` | PR |
| | MASS, R | Without curves: size 1e-5; 95% interval 0.1% (ours holds the mean fixed) | `test_outside_answers.py`; `outside_answers_r.R` | PR |
| `estimate_p` (Tweedie power) | glmmTMB | Only through the AIC of one model without curves: 0.001 | `test_information_criteria.py`; `aic_count_reference.py` | PR |
| | tweedie | Without curves: power and 95% interval 1e-5 | `test_outside_answers.py`; `outside_answers_r.R` | PR |
| | mgcv | Beside curves 0.003 apart (a fifth of a standard error). Beside a random effect of 300 levels with three rows each, ours is 0.11 to 0.12 too low: a fault, open | `outside_answers_mgcv.R` | by hand, 27 December 2026 |
| Lasso and group-lasso penalties (`GroupLasso`, `SparseGroupLasso`, `GroupElasticNet`, `Adaptive`), `fit_path` | none | | | |
| `Ridge` | mgcv | One small model: coefficients and robust standard errors 1e-6 | `test_sandwich_covariance.py` | Windows PR |

### Options that move a number

| Option | Outside check | Compared, and how closely | Where | Runs |
|---|---|---|---|---|
| Frequency weights | statsmodels, glum | 3e-6 | `test_audit_cross_oracles.py` | PR |
| Prior weights | statsmodels | Poisson curves and standard errors; Tweedie | `test_plot_api.py`, `test_statsmodels_coef_consistency.py` | PR |
| | own reference | The likelihood of weighted rows against SciPy: 1e-10 | `test_weight_semantics.py` | PR |
| | mgcv | A smoothed fit with sample weights | | sweep |
| Offset | statsmodels, glmmTMB | Tweedie; the size of a negative binomial | `test_statsmodels_coef_consistency.py`, `test_outside_pins.py` | PR |
| Shape rules, smoothing given | own reference | SciPy's general optimiser: 1e-6 | `test_shape_rules_reference.py` | PR |
| | scam | Four shapes, Poisson, no smoothing: 2% | the same; `scam_shape_rules_data.py`, `scam_shape_rules.R` | PR |
| Caps, step limits and anchors on non-log links (logit, identity, probit, square root) | own reference | Capped levels against the same model with those bounds supplied as an offset (`SuperGLM` and `SuperLSS`), and capped piecewise lines against SciPy L-BFGS-B on the negative log-likelihood: 1e-6 on the linear predictor | `test_rules_on_every_link.py` | PR |
| Shape rules with `fit_reml`, and their standard errors | mgcv with quadprog | mgcv's unconstrained smoothing, then best falling or convex curve under the rule: 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| `select=True` | mgcv, given our penalties | Three curves: smoothing given 1e-5, chosen by REML 0.001 of a standard error | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| `missing=` | mgcv, glmmTMB, R's `glm` | Poisson and negative binomial: 1e-6 | `test_missing_level_lss.py`; `missing_values_reference.R` | PR |
| | own reference | Blank-row prediction beside a claimless stretch against the simulated rate of the other rows: within 8% on Poisson (6% on negative binomial mean, 10% on binomial, 12% under NCV) | `test_missing_level_claimless.py` | PR |
| | own reference | Blank in a categorical interaction parent against the share-weighted average of its levels' predictions: 1e-9. Two factors with missing or zero-response pairs against a direct Poisson fit of the full design, and per-level numeric slopes against explicit share columns (predictions and standard errors): 1e-4 to 1e-3 | `test_missing_level_interactions.py`, `test_missing_level_tables.py` | PR |
| Binned fits (`discrete=True`) | mgcv | Poisson with a random effect, `"fs"` and `"sz"`; the AIC count; `curve_check` | the tests of those | PR |
| | none | Everything else: compared only with our unbinned fit | | |
| Links other than log, logit and identity | statsmodels | Robust standard errors with probit, complementary log-log and inverse | `test_sandwich_covariance.py` | PR |
| | none | Cauchit, inverse squared, square root and power links | | |
| Censored and truncated amounts | own reference | Gaussian, log-normal, generalised Pareto, no curves: 1e-4 to 1e-6 | `test_lss_response_bounds.py` | PR |
| | none | Any of them with a curve | | |

### What a user reads after the fit

| Number | Outside check | Compared, and how closely | Where | Runs |
|---|---|---|---|---|
| Standard errors, no curves | statsmodels, glum | 3e-6 | `test_audit_cross_oracles.py` | PR |
| Standard errors, with curves | mgcv | Gamma at a given smoothing, and the default curve: 1e-6 | `test_penalized_standard_errors.py`, `test_outside_pins.py` | PR |
| | mgcv | French claim amounts, 614 coefficients | `test_penalized_standard_errors_book.py` | real data |
| | mgcv | Median ratio 1.00 across all families | | sweep |
| | mgcv, own reference | Predictions and standard errors for about 15 models with curves, French counts with four curves by REML among them: inside 0.1% | | by hand, 24 December 2026 |
| Robust and cluster standard errors | statsmodels, sandwich | No curves: 1e-6 | `test_sandwich_covariance.py`, `test_outside_pins.py` | PR |
| | mgcv | Robust standard errors beside a random effect, Poisson: 1e-6 | `test_random_effect_mgcv_parity.py` | PR |
| | own reference | `SuperLSS`, every parameter jointly, with a curve: numerical scores of SciPy densities (Gaussian, gamma, hurdle Poisson) 2e-5; the mean's against `SuperGLM` 1e-4 | `test_lss_sandwich_covariance.py` | PR |
| | none | With curves, against another package | | |
| `cluster=` and `horizon=` | sandwich | Standard errors without curves: 2e-4 | `test_outside_pins.py` | PR |
| | own reference | Noise factors, equal clusters and the covariance written out with dense matrices: 2e-4 or closer; errors of levels inside one cluster against dense matrices: 2e-3; the allowance for estimated smoothing against refits on a grid: 2e-4; beside a near-copy (`x + gap * u`), standard errors (including `update()`, beside a random effect or a constant curve), the allowance and a curve's p-value against the same model on `u` or a wider gap: 5e-2 or closer; a mean's degrees of freedom far from zero or beside an uncentred near-copy against equal clusters less one: 1e-3; intervals of a mean beside a latitude and its copy rounded to 6 digits (also in `SuperLSS`) against the same model about zero: 1% | `test_cluster_noise.py`, `test_cluster_inside.py`, `test_cluster_levels.py`, `test_cluster_fit.py` | PR |
| | none | With curves, against another package | | |
| `cluster=` and `horizon=` in `SuperLSS` | own reference | Noise factors, equal clusters and joint leave-one-cluster-out covariance against dense label sums across seven families (including `horizon=` overlap): 1e-9; fitted joint covariance: 1e-8 (Gaussian), 1e-7 (zero-inflated Poisson, truncated gamma and censored gamma). Standard errors beside a near-copy (`x + gap * u`) against the same model on `u`, for Gaussian, zero-inflated Poisson, hurdle gamma and gamma mixture (the last two also with `horizon=`): 1e-2 or closer; a curve's p-value against a wider gap: 5e-2, and 1e-2 where clusters share the gap; the smoothing and p-value of a curve that starts straight: 1e-2. Standard errors against leave-one-label-out refits for zero-inflated Poisson, tied zero-inflated Poisson, log-logistic, gamma mixture, and censored, truncated or doubly bounded gamma: within 15%. Integer weights against expanded rows: 1e-8; shuffled rows: 1e-6; rescaled responses: 1e-7 (Tweedie: 1e-3). Band coverage and false-positive rates: simulated by hand, 31 December 2026 and 1 January 2027 | `test_stacked_rows.py`, `test_lss_cluster.py`, `test_cluster_levels.py` | PR |
| | none | Against another package | | |
| `SuperGLM.update` | own reference | Every number a reader gives, against one `fit_reml` on the rows kept with the first fit's knots stated: 1e-6 of a standard error, after several updates in which levels, blanks, offsets and still columns come and go | `test_update.py`, `test_update_windows.py` | PR |
| `WalkForward` | scikit-learn | Identical folds to `TimeSeriesSplit` when each label is one row | `test_walk_forward.py` | PR |
| | own reference | Identical folds to a label-by-label set reference on shuffled long tables. Under `fit_mode="update"`, each of 32 folds agrees with one `fit_reml` on its rows using the first fold's knots and range to 1e-6 of a standard error | `test_walk_forward.py` | PR |
| p-value of a curve | mgcv | Two: a Poisson P-spline (1e-6) and a closed curve (0.1%) | `test_wood_pvalue.py`, `test_outside_pins.py`; `wood_pvalue_mgcv_reference.R` | PR |
| | mgcv | `SuperGLM` Gaussian curves and tensor: 0.5%. `SuperLSS` Gaussian and gamma (curves in both parameters, varying spread along the tested column, `OrderedCategorical` spline, tensor, curves by group and `"sz"`): 0.1%; an idle curve, a random effect and a curve with p near 0.0001: 0.5%, and one varying-spread curve with p near 0.0001: 2% | `test_outside_answers.py`; `outside_answers_mgcv.R` | PR |
| | mgcv 1.9-5 | `SuperLSS` curves in Gaussian, gamma and Tweedie at mgcv's smoothing (three datasets each): 0.000005; negative binomial with one size: 0.0073 (mgcv uses expected information and REML for the size, superglm uses observed information and maximum likelihood; matched on both, 0.000002) | | by hand, 28 December 2026 |
| | own reference | An unpenalised curve beside a copy of its column 1.5e-8 apart, against the partial F test: 0.1% | `test_wood_pvalue.py` | PR |
| | none | `SuperLSS` p-values for `"fs"` factor smooths | | |
| p-value of a factor | mgcv, statsmodels | Joint tests and `drop1`: 1e-6 | `test_outside_pins.py`, `test_audit_cross_oracles.py` | PR |
| Degrees of freedom | mgcv | 0.001 to 0.02 in most rows above | | PR |
| | own reference | A column beside twelve times itself over 50,000 rows, against the exact rank | `test_edf_diagonal.py` | PR |
| Leverage under a ridge or elastic net penalty | own reference | Closed form on the training rows, other rows and other weights: 1e-9 | `test_metrics.py` | PR |
| Steps of `explain()`, `reference_row()` | none | Compared only with our own `predict_link`, `predict` and `predict_parameters` (and a hand-worked two-way table for one pair) in `test_explain.py`; the editor's Explain tab is compared only with `explain()` and `mean_interval()` in `test_editor_explain.py` and `test_editor_explain_browser.py` | | |
| Ranges and sizes of `report()`, and the editor's Model report | none | No outside engine gives these ranges; `test_report.py` pins our own earlier prototype's numbers (1e-9) and compares weighted rows with the same rows written out, `benchmarks/report_ranges.py` checks empirical coverage on draws from known SciPy laws by hand, and `test_editor_report.py` checks that the editor saves the same page as `report().save()` | | |
| AIC and BIC | glmmTMB, gamlss, MASS | Gamma, negative binomial, Tweedie, no curves: 0.001 | `test_information_criteria.py` | PR |
| | mgcv | What smoothing adds, six families: 0.02 | the same; `aic_count_reference.R` | PR |
| | none | After `fit_ncv`, and for curves with a shape rule | | |
| `curve_check` (is `k` large enough, or left straight in `SuperLSS`) | mgcv | The saving in AIC | `test_curve_check.py`, `test_curve_check_fremtpl2.py` | PR, real data |
| | none | Straight-curve refits in `SuperLSS`: checked only against our own `fit_reml` refit in `test_curve_check.py` | | |
| Interval of a mean, difference of two quotes | mgcv, sandwich | 1e-6 | `test_outside_pins.py` | PR |
| Actual against expected, and its limits | R | 1e-6 | `test_outside_pins.py` | PR |
| Relativities and their confidence bands | statsmodels | Each term's effect and standard error, Poisson | `test_plot_api.py` | PR |
| | none | Additive plot scales and `scale=`: compared only with our own `term_inference`, `factor_smooth` and `plot_data` in `test_plot_added_amounts.py` | | |
| Rating tables on non-log links (logit, probit, identity, inverse) | statsmodels | Categorical, numeric and offset blocks applied from the payload and its rule sentence against `GLM` predictions: 1e-6; other block kinds and links are compared only with our own `predict` | `test_rating_tables_on_every_link.py` | PR |
| Rating tables and the workbook | mgcv, glmmTMB, R | 300 policies rated from the file by its notes: Poisson (main effects, interactions, random effect) 5e-4; gamma, negative binomial and log-normal 1e-5; banded sheet within its stated prediction change | `test_outside_answers.py`; `outside_answers_mgcv.R`, `outside_answers_glmmtmb.R`, `outside_answers_r.R` | PR |
| | none | Surfaces and factor smooths in the workbook: compared only with our own `predict` | | |
| The C header (`to_c`) | none | Compiled with the host C/C++ compiler and compared only against our own `predict()` (within `1e-12`, or within the header's stated maximum gap under `within=`) in `test_c_header.py` | | |
| The C header per parameter (`SuperLSS.to_c`) | none | Compiled with the host C/C++ compiler and compared only against our own `predict_parameters()` (within `1e-12`, or within each parameter's stated maximum gap under `within=`) in `test_c_header_lss.py` | | |
| Quantiles, chances, layers, expected shortfall | own reference | SciPy and mpmath, parameters given | `test_distribution_function_protocol.py`, `test_lss_expected_shortfall.py`, `test_splice_law.py` | PR |
| Interval of a quantile; `portfolio` | own reference | Hurdle gamma: 100,000 simulated books and 200,000 quantile draws from R's fit, within four standard errors of 4,000 draws | `test_outside_answers.py`; `outside_answers_r.R` | PR |
| Interval of a chance or a layer | none | | | |
| Tests for extra zeros and extra spread | statsmodels | 1e-6 | `test_model_tests.py` | PR |
| Vuong test | own reference | The formula written out with SciPy | `test_model_tests.py` | PR |
| Offset check | statsmodels | 1e-8 | `test_offset_check.py` | PR |
| `compare` and `refit_undo` | statsmodels | 1e-10 | `test_evaluation_compare.py` | PR |
| Residual plots, tail checks, scores (CRPS) | own reference | SciPy and mpmath | `test_stats_bands.py`, `test_tail_checks.py`, `test_lss_scores.py` | PR |
| Lift, Lorenz curve and Gini; `cross_validate` scores of complete rows | none | | | |
| `cross_validate` of truncated or censored rows | own reference | Held-out `"nll"` of a gamma model with frequency weights and an offset (right-censored, left-censored, truncated and both) against SciPy's density and probabilities at each fold's parameters: `1e-9` | `test_cross_validate_bounds.py` | PR |
| `term_importance`, `term_drop_diagnostics` | none | | | |
| Ranking of interactions (`screen_interactions`) | none | | | |

## Differences that are not faults

These known differences between libraries can look like faults when comparing fits.

**mgcv**

- It divides each smoothing penalty by a scale of its own. Divide its smoothing parameter by `S.scale` before comparing.
- It spaces P-spline knots evenly over a widened range; superglm spaces them over the data range and widens each end by 0.1%. Pass the same knots explicitly, or the smoothing parameter shifts by 0.35%.
- Our interactions, tensors and varying slopes place knots at quantiles, and a varying slope centres its numeric term at the average. Give mgcv the same knots and the same centre.
- Its `bs="fs"` depends on row order, so we pass it our smoothing penalties through `paraPen`.
- Where one group of a curve by group has a range with no claims, superglm holds the curve and warns; mgcv lets it run towards zero. Predictions there have differed by up to 11 times, and ours were usually nearer the truth.
- `gaussian()` reads sample weights as precisions and `multinom()` ignores them. Repeat a row k times for a frequency weight of k.
- From 1.9-5 onwards, its hold-out score includes the offset (1.9-3 left it out). Its default standard errors after a hold-out search carry a correction for neighbours: set `jackknife=FALSE`.
- `gam()` adds a second-order term to its AIC; `bam()` counts as we do.
- `gam()` reports Fletcher's dispersion; ours is Pearson's. They are the same for gamma with a log link.
- The log-likelihood it prints for a multinomial is higher than ours by one for each row of the reference class.
- With a repeated column it drops one and shows zero; we say which are not determined.
- `gammals()` curves the logarithm of the dispersion, which is twice our logarithm of the CV, and has a lower limit on it.
- `gaulss()` and `gammals()` estimate the scale at the fitted means. `fit_reml()` estimates unpenalised scale terms (intercept, factors and linear terms) on the REML criterion, as mgcv's `gaussian()` and `Gamma()` do for a single scale, so ours is larger by about `edf / (2n)` (0.23 to 0.44 of a standard error on 1,200 rows). Comparison tests against `gaulss()` and `gammals()` match their scale convention explicitly.

**glmmTMB**

- Its standard errors for zero-inflated and negative binomial models sit 4% to 12% above ours. The likely reason, not yet tested, is that it includes the uncertainty of the smoothing.
- To compare prediction standard errors, refit glmmTMB with the spread fixed.

**gamlss**

- Its `GP` is the Lomax form: `mu` is our scale over our shape, `sigma` is one over our shape. `GG` and `SN2` need maps too; they are in the tests.

**glum**

- It multiplies the covariance by n / (n − p). Divide that out.

**Any of them**

- On small books two answers can score almost the same. mgcv stopped at the worse one on one book of the sweep and glmmTMB on two; superglm has done it too, and that is a known fault.
- `SuperLSS` estimates gamma spread from the likelihood; `SuperGLM` and mgcv estimate it from the residuals. On claims much heavier than gamma, standard errors can differ by 27%.
- A richer family on data of a simpler one can be 22% away at one row of a 300-row book: it has more to estimate.
