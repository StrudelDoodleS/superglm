# Pin mgcv's standard errors beside a random effect, s(broker, bs = "re"), for
# tests/test_random_effect_mgcv_parity.py.
#
# Input rows are exported from the committed fixture by
# tests/oracles/level_effects_mgcv_reference.py. Both cases use gam(method = "REML").
# amount (Gamma): row noise on Pearson's dispersion and the group pull on REML's,
# Ve + (reml.scale / sig2) * (Vp - Ve). claims (Poisson): by-row robust covariance,
# vcov(sandwich = TRUE, freq = TRUE) without its n / (n - edf) factor, plus Vp - Ve.
#
# mgcv is GPL: this script invokes it strictly as a black box using base R only
# (no jsonlite) and records only the fitted object's reported quantities.
#
# Regenerate the fixture (R >= 4.5 with mgcv):
#   uv run python tests/oracles/level_effects_mgcv_reference.py export errors DIR
#   Rscript tests/oracles/group_errors_mgcv_reference.R DIR
#   uv run python tests/oracles/level_effects_mgcv_reference.py merge errors DIR

suppressMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1) stop("Usage: Rscript tests/oracles/group_errors_mgcv_reference.R DIR")
dir <- normalizePath(args[1], mustWork=TRUE)
num <- function(v) paste0("[", paste(sprintf("%.17g", v), collapse=", "), "]")
object <- function(fields) paste0("{", paste(sprintf('"%s": %s', names(fields), fields), collapse=", "), "}")
control <- gam.control(epsilon=1e-14, maxit=400, newton=list(conv.tol=1e-12))

for (name in c("amount", "claims")) {
    rows <- read.csv(file.path(dir, sprintf("%s_data.csv", name)))
    new <- read.csv(file.path(dir, sprintf("%s_prediction_data.csv", name)))
    brokers <- sort(unique(c(rows$broker, new$broker)))
    regions <- sort(unique(rows$region))
    for (which in c("rows", "new")) {
        frame <- get(which)
        frame$broker <- factor(frame$broker, levels=brokers)
        frame$region <- factor(frame$region, levels=regions)
        assign(which, frame)
    }
    fit <- gam(
        y ~ region + s(broker, bs="re"), data=rows, method="REML", drop.unused.levels=FALSE,
        family=if (name == "amount") Gamma("log") else poisson(), control=control
    )
    if (!isTRUE(fit$converged)) stop(sprintf("%s: mgcv did not converge", name))
    pull <- fit$Vp - fit$Ve
    n <- nrow(rows)
    V <- if (name == "amount") {
        fit$Ve + fit$reml.scale / fit$sig2 * pull
    } else {
        vcov(fit, sandwich=TRUE, freq=TRUE) * (n - sum(fit$edf)) / n + pull
    }
    error <- function(L) sqrt(pmax(0, rowSums((L %*% V) * L)))
    L <- predict(fit, new, type="lpmatrix")
    re <- fit$smooth[[1]]
    writeLines(object(list(
        prediction=num(error(L)), difference=num(error(sweep(L, 2, L[1, ]))),
        broker=num(sqrt(diag(V))[re$first.para:re$last.para]), region=num(sqrt(diag(V))[2:length(regions)])
    )), file.path(dir, sprintf("%s_reference.json", name)))
}
writeLines(
    sprintf('{"r_version": "%s", "mgcv_version": "%s"}', R.version.string, packageVersion("mgcv")),
    file.path(dir, "versions.json")
)
