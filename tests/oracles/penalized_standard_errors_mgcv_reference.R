# Pin mgcv's Bayesian (Vp) and frequentist (Ve) standard errors, coefficients
# and EDF for tests/test_penalized_standard_errors.py and
# tests/test_penalized_standard_errors_book.py.
#
# Reads superglm's design matrix (intercept first), penalty components, fixed
# smoothing parameters and dispersion scale from DIR, exported by
# tests/oracles/penalized_standard_errors_mgcv_reference.py, so both engines
# solve the same penalised Gamma log-link problem via
# paraPen = list(X = c(S, list(sp = ...))). Also records default_scale_se_vp at
# mgcv's own scale estimate (?gam.scale) using method = "GCV.Cp", which runs no
# outer smoothing search because all smoothing parameters are fixed. The book
# case has 21,070 rows and 614 coefficients and needs roughly 2.5 GB of RAM.
#
# mgcv is GPL: this script runs it as a black box using base R only (no
# jsonlite) and records only what the fitted object reports.
#
# Regenerate a fixture (R >= 4.5 with mgcv):
#   uv run python tests/oracles/penalized_standard_errors_mgcv_reference.py export {thin,book} DIR
#   Rscript tests/oracles/penalized_standard_errors_mgcv_reference.R DIR
#   uv run python tests/oracles/penalized_standard_errors_mgcv_reference.py merge {thin,book} DIR

suppressMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1) stop("Usage: Rscript tests/oracles/penalized_standard_errors_mgcv_reference.R DIR")
dir <- normalizePath(args[1], mustWork=TRUE)
num <- function(v) paste0("[", paste(sprintf("%.17g", v), collapse=", "), "]")
size <- scan(file.path(dir, "size.txt"), quiet=TRUE)  # rows, coefficients, penalties
n <- size[1]; p <- size[2]; m <- size[3]
doubles <- function(name, count) readBin(file.path(dir, name), "double", count, endian="little")
given <- scan(file.path(dir, "phi_lambda.txt"), quiet=TRUE)
rows <- list(y=doubles("y.f64", n), X=matrix(doubles("X.f64", n * p), n, p))
S <- array(doubles("S.f64", m * p * p), c(p, p, m))
penalties <- c(lapply(seq_len(m), function(j) S[, , j]), list(sp=given[-1]))
fit <- function(...) {
    fitted <- gam(y ~ X - 1, data=rows, family=Gamma(link="log"), paraPen=list(X=penalties),
                  control=gam.control(epsilon=1e-10), ...)
    if (!isTRUE(fitted$converged)) stop("mgcv did not converge")
    fitted
}
known <- fit(method="REML", scale=given[1])
own <- fit(method="GCV.Cp")
cat("scale", known$sig2, "own scale", own$sig2, "rank", known$rank, "edf", sum(known$edf), "\n")
writeLines(sprintf(
    '{"mgcv_version": "%s", "rank": %d, "coef": %s, "se_vp": %s, "se_ve": %s, "edf": %s, "default_scale_se_vp": %s}',
    sub("[.]([0-9]+)$", "-\\1", as.character(packageVersion("mgcv"))), as.integer(known$rank), num(coef(known)),
    num(sqrt(diag(known$Vp))), num(sqrt(diag(known$Ve))), num(known$edf), num(sqrt(diag(own$Vp)))
), file.path(dir, "reference.json"))
