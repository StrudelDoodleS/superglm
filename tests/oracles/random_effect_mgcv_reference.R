# Pin mgcv's random-intercept smooth, s(level, bs = "re"), for
# tests/test_random_effect_mgcv_parity.py.
#
# Input rows are exported from the committed fixture by
# tests/oracles/level_effects_mgcv_reference.py. The gaussian and poisson cases
# use gam(method = "REML") and poisson_discrete uses bam(method = "fREML",
# discrete = TRUE). mgcv scales each penalty by 1 / S.scale before reporting sp,
# so lambda is sp / S.scale. The variance component and standard deviation come
# from gam.vcomp(), and population_prediction excludes the random-effect term.
#
# mgcv is GPL: this script runs it as a black box using base R only (no
# jsonlite) and records only what the fitted object reports.
#
# Regenerate the fixture (R >= 4.5 with mgcv):
#   uv run python tests/oracles/level_effects_mgcv_reference.py export re DIR
#   Rscript tests/oracles/random_effect_mgcv_reference.R DIR
#   uv run python tests/oracles/level_effects_mgcv_reference.py merge re DIR

suppressMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1) stop("Usage: Rscript tests/oracles/random_effect_mgcv_reference.R DIR")
dir <- normalizePath(args[1], mustWork=TRUE)
num <- function(v) paste0("[", paste(sprintf("%.17g", v), collapse=", "), "]")
one <- function(v) sprintf("%.17g", v)
object <- function(fields) paste0("{", paste(sprintf('"%s": %s', names(fields), fields), collapse=", "), "}")

for (name in c("gaussian", "poisson", "poisson_discrete")) {
    rows <- read.csv(file.path(dir, sprintf("%s_data.csv", name)))
    rows$level <- factor(rows$level)
    formula <- as.formula(paste0(
        'y ~ x + s(level, bs="re")', if (is.null(rows$exposure)) "" else " + offset(log(exposure))"
    ))
    family <- if (name == "gaussian") gaussian() else poisson()
    fit <- if (grepl("discrete", name)) {
        bam(formula, data=rows, family=family, method="fREML", discrete=TRUE)
    } else {
        gam(formula, data=rows, family=family, method="REML")
    }
    if (!isTRUE(fit$converged)) stop(sprintf("%s: mgcv did not converge", name))
    re <- fit$smooth[[1]]
    columns <- re$first.para:re$last.para
    sd <- gam.vcomp(fit)$vc[[1]]
    writeLines(object(list(
        lambda=one(fit$sp[[1]] / re$S.scale), scale=one(fit$sig2), variance_component=one(sd^2),
        standard_deviation=one(sd), smooth_edf=one(sum(fit$edf[columns])),
        total_edf=one(sum(fit$edf)), deviance=one(fit$deviance), intercept=one(coef(fit)[[1]]),
        slope=one(coef(fit)[["x"]]), random_effects=num(coef(fit)[columns]),
        conditional_prediction=num(predict(fit, rows, type="response")),
        population_prediction=num(predict(fit, rows, type="response", exclude=re$label))
    )), file.path(dir, sprintf("%s_reference.json", name)))
}
writeLines(
    sprintf('{"r_version": "%s", "mgcv_version": "%s"}', R.version.string, packageVersion("mgcv")),
    file.path(dir, "versions.json")
)
