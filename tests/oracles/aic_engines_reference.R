# Print the R reference numbers stored in tests/test_information_criteria.py for its made-up book
# of 240 rows (_made_book()): 24 driver ages across 10 regions, built by formula so this script
# makes the same rows itself without a fixture file.
#
# Three blocks are printed:
# 1. Unsmoothed AIC and BIC for a linear age term and ten region levels (Gamma size in glmmTMB
#    and gamlss; negative binomial spread_claims in glmmTMB, MASS and gamlss; Tweedie cost in
#    glmmTMB), read by test_other_engines_give_the_same_aic_and_bic_with_nothing_smoothed.
# 2. Poisson sum(edf) and per-row perturbation parameter counts for a spline in age and a region
#    random effect, refitting gam() at fixed smoothing and with smoothing chosen again (480
#    refits each, about a minute), read by
#    test_the_whole_count_is_what_refits_of_another_engine_say.
# 3. Poisson sum(edf) for a spline in age and ten region levels where two regions have no claims,
#    read by test_levels_without_a_claim_are_counted_as_another_engine_counts_them.
#
# Programs and versions: R 4.5.0, mgcv 1.9-5, glmmTMB 1.1.15.2, MASS 7.3-65 and gamlss 5.5-5.
# The last line prints the installed versions.
#
# mgcv, glmmTMB, MASS and gamlss are copyleft (GPL or AGPL). This script runs them as black boxes
# without reading their source and prints only what they report.
#
#   Rscript -e 'install.packages(c("mgcv", "glmmTMB", "MASS", "gamlss"))'
#   Rscript tests/oracles/aic_engines_reference.R
suppressMessages({library(mgcv); library(glmmTMB); library(MASS); library(gamlss)})

row <- 0:239
age <- 20 + 58 * (row %/% 10) / 23
region <- row %% 10
one <- sqrt(2) * sin(2.3 * row^2 + row)
two <- sqrt(2) * sin(1.7 * row^2 + 3 * row)
exposure <- 6 + (7 * row) %% 11
effect <- 0.35 * sin(2.1 * region + 0.4)
curve <- 0.9 * exp(-(age - 20) / 9) + 0.25 * cos(age / 9)
mean_claims <- exposure * exp(-1.1 + curve + effect)
claims <- pmax(round(mean_claims + sqrt(mean_claims) * one), 0)
size <- exp(7 + 0.4 * curve + 0.5 * effect + 0.55 * two)
d <- data.frame(age, region = factor(paste0("r", region)), off = log(exposure), claims,
                claims_free = ifelse(region >= 8, 0, claims),
                spread_claims = round(mean_claims * exp(0.7 * two - 0.2)),
                size = round(size, 4),
                cost = round(ifelse(claims > 1, (claims - 1) * size / 1000, 0), 4))

say <- function(name, engine, m) {
  l <- logLik(m)
  bic <- -2 * as.numeric(l) + log(nrow(d)) * attr(l, "df")
  cat(sprintf("%-14s %-8s AIC %.6f  BIC %.6f\n", name, engine, AIC(m), bic))
}
search <- glmmTMBControl(optCtrl = list(rel.tol = 1e-15, x.tol = 1e-13, iter.max = 3000, eval.max = 6000))
cycles <- gamlss.control(c.crit = 1e-11, n.cyc = 500, trace = FALSE)
cat("1. nothing smoothed\n")
say("size", "glmmTMB", glmmTMB(size ~ age + region, d, Gamma(link = "log"), control = search))
say("size", "gamlss", gamlss(size ~ age + region, family = GA, data = d, control = cycles))
counts <- spread_claims ~ age + region + offset(off)
say("spread_claims", "glmmTMB", glmmTMB(counts, d, nbinom2, control = search))
say("spread_claims", "MASS", glm.nb(counts, d, control = glm.control(1e-14, 200)))
say("spread_claims", "gamlss", gamlss(counts, family = NBI, data = d, control = cycles))
say("cost", "glmmTMB", glmmTMB(cost ~ age + region + offset(off), d, tweedie(link = "log"), control = search))

knots <- list(age = c(20, 27, 33, 40, 48, 57, 66, 78))
tight <- gam.control(epsilon = 1e-13, maxit = 500,
                     newton = list(conv.tol = 1e-11, maxNstep = 5, maxSstep = 2, maxHalf = 60, use.svd = FALSE))
# Perturbed counts are not whole numbers, where poisson()'s own saturated log-likelihood is
# infinite. Replacing it with a constant leaves the fitted values and smoothing unchanged.
law <- poisson()
law$ls <- function(y, w, n, scale) c(0, 0, 0)
fit <- function(y, sp = NULL, family = law)
  gam(y ~ s(age, bs = "cr", k = 8) + s(region, bs = "re") + offset(off), family = family,
      data = transform(d, y = y), knots = knots, method = "REML", sp = sp, control = tight)
m <- fit(d$claims, family = poisson())
mu <- as.numeric(fitted(m))
count <- function(sp) sum(sapply(seq_len(nrow(d)), function(i) {
  h <- 0.02 * sqrt(mu[i])
  up <- replace(d$claims, i, d$claims[i] + h)
  down <- replace(d$claims, i, max(d$claims[i] - h, 0))
  if (d$claims[i] < h) down <- d$claims
  moved <- fit(up, sp)$linear.predictors[i] - fit(down, sp)$linear.predictors[i]
  mu[i] * moved / (up[i] - down[i])
}))
cat(sprintf("2. sum(edf) %.6f, refits with the smoothing held %.4f, chosen again %.4f\n",
            sum(m$edf), count(m$sp), count(NULL)))

free <- gam(claims_free ~ s(age, bs = "cr", k = 8) + region + offset(off), family = poisson, data = d,
            knots = knots, method = "REML", control = tight)
cat(sprintf("3. two regions without a claim: sum(edf) %.6f\n", sum(free$edf)))
for (p in c("mgcv", "glmmTMB", "MASS", "gamlss")) cat(p, as.character(packageVersion(p)), "")
cat("on", R.version.string, "\n")
