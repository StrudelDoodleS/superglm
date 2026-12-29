# Prints reference values for tests/test_lss_scale_reml.py: varying Gaussian and gamma scales
# under REML (OUTSIDE), constant negative binomial size and Tweedie dispersion/power beside a
# factor, and negative binomial size beside thin random-effect groups. glmmTMB (AGPL), nlme and
# mgcv (GPL) are invoked as black boxes; their sources were not opened.
#
#   PYTHONPATH=src:. python -c "import tests.test_lss_scale_reml as t; [t._book(k).to_csv(f'DIR/{k}.csv', index=False) for k in t.OUTSIDE]; t._counts().to_csv('DIR/counts.csv', index=False); t._thin().to_csv('DIR/thin.csv', index=False)"
#   Rscript tests/oracles/scale_reml_reference.R DIR
suppressMessages({library(glmmTMB); library(mgcv)})  # mgcv brings nlme
options(digits = 9)
dir <- commandArgs(trailingOnly = TRUE)[1]
for (name in c("site", "number", "gamma")) {
    d <- read.csv(file.path(dir, paste0(name, ".csv")), stringsAsFactors = TRUE)
    fit <- glmmTMB(y ~ 1 + (1 | g), dispformula = ~ z, data = d, REML = TRUE,
                   family = if (name == "gamma") Gamma("log") else gaussian())
    scale <- predict(fit, type = "disp")
    cat(name, "glmmTMB", if (name == "number") scale[1:3] else tapply(scale, d$z, function(v) v[1]),
        "sd of g", sqrt(VarCorr(fit)$cond$g[1, 1]), "\n")
    if (name != "gamma") {
        weights <- if (name == "number") varExp(form = ~ z) else varIdent(form = ~ 1 | z)
        fit <- lme(y ~ 1, random = ~ 1 | g, weights = weights, data = d, method = "REML",
                   control = lmeControl(msTol = 1e-12, tolerance = 1e-10, returnObject = TRUE))
        cat(name, "nlme", fit$sigma, coef(fit$modelStruct$varStruct, unconstrained = FALSE),
            "sd of g", as.numeric(VarCorr(fit)[1, 2]), "\n")
    }
}
d <- read.csv(file.path(dir, "counts.csv"), stringsAsFactors = TRUE)
counts <- gam(counts ~ g, family = nb(), method = "REML", data = d)
totals <- gam(totals ~ g, family = tw(), method = "REML", data = d)
cat("counts mgcv", counts$family$getTheta(TRUE), "totals mgcv", totals$sig2, totals$family$getTheta(TRUE), "\n")
d <- read.csv(file.path(dir, "thin.csv"), stringsAsFactors = TRUE)
thin <- gam(y ~ s(g, bs = "re"), family = nb(), method = "REML", data = d)
cat("thin mgcv", thin$family$getTheta(TRUE), "sd of g", sqrt(thin$smooth[[1]]$S.scale / thin$sp), "\n")
cat(R.version.string, "glmmTMB", as.character(packageVersion("glmmTMB")), "nlme", as.character(packageVersion("nlme")), "mgcv", as.character(packageVersion("mgcv")), "\n")
