# Pin mgcv's sum-to-zero factor smooth, s(x, f, bs = "sz"), for
# tests/test_factor_smooth_sz_mgcv_parity.py.
#
# Input rows are exported from the committed fixture by
# tests/oracles/level_effects_mgcv_reference.py. The construction case records
# the term's design, penalty and one-row prediction matrices from smoothCon and
# PredictMat; the gaussian and poisson cases use gam(method = "REML") and
# poisson_discrete uses bam(method = "fREML", discrete = TRUE), with id = 1
# sharing one smoothing parameter across levels (?smooth.construct.sz). mgcv
# scales each penalty by 1 / S.scale before reporting sp, so unscaled_lambdas
# are sp / S.scale.
#
# mgcv is GPL: this script runs it as a black box using base R only (no
# jsonlite) and records only what the fitted object reports.
#
# Regenerate the fixture (R >= 4.5 with mgcv):
#   uv run python tests/oracles/level_effects_mgcv_reference.py export sz DIR
#   Rscript tests/oracles/factor_smooth_sz_mgcv_reference.R DIR
#   uv run python tests/oracles/level_effects_mgcv_reference.py merge sz DIR

suppressMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1) stop("Usage: Rscript tests/oracles/factor_smooth_sz_mgcv_reference.R DIR")
dir <- normalizePath(args[1], mustWork=TRUE)
num <- function(v) paste0("[", paste(sprintf("%.17g", v), collapse=", "), "]")
one <- function(v) sprintf("%.17g", v)
pair <- function(v) sprintf('{"global": %.17g, "sz_wiggle": %.17g}', v[[1]], v[[2]])
object <- function(fields) paste0("{", paste(sprintf('"%s": %s', names(fields), fields), collapse=", "), "}")
read <- function(name, part) read.csv(file.path(dir, sprintf("%s_%s.csv", name, part)))
write <- function(name, fields) writeLines(object(fields), file.path(dir, sprintf("%s_reference.json", name)))
SZ <- 's(x, f, bs="sz", k=6, xt=list(bs="ps"), m=2, id=1)'

construction <- function() {
    rows <- read("construction", "data")
    rows$f <- factor(rows$f)
    at <- read("construction", "prediction_data")
    at$f <- factor(at$f, levels=levels(rows$f))
    smooths <- function(term) smoothCon(eval(parse(text=term)), data=rows, absorb.cons=TRUE)
    sz <- smooths(SZ)[[1]]
    row <- PredictMat(sz, at)
    write("construction", list(
        design_dim=num(dim(sz$X)), design_flat=num(sz$X), penalty_count=length(sz$S),
        penalty_dim=num(dim(sz$S[[1]])), penalty_flat=num(sz$S[[1]]), penalty_scale=one(sz$S.scale),
        penalty_rank=sz$rank, nullity=sz$null.space.dim,
        no_id_smoothing_parameter_count=length(smooths(sub(", id=1", "", SZ))[[1]]$S),
        prediction_dim=num(dim(row)), prediction_flat=num(row)
    ))
}

reference <- function(name) {
    rows <- read(name, "data")
    rows$f <- factor(rows$f)
    at <- read(name, "prediction_data")
    unseen <- read(name, "unseen_data")
    unseen$f <- rows$f[1]  # any seen level: the sz term is excluded there
    formula <- as.formula(paste0(
        'y ~ s(x, bs="ps", k=7, m=2) + ', SZ, if (is.null(rows$exposure)) "" else " + offset(log(exposure))"
    ))
    family <- if (name == "gaussian") gaussian() else poisson()
    fit <- if (grepl("discrete", name)) {
        bam(formula, data=rows, family=family, method="fREML", discrete=TRUE)
    } else {
        gam(formula, data=rows, family=family, method="REML")
    }
    if (!isTRUE(fit$converged)) stop(sprintf("%s: mgcv did not converge", name))
    labels <- sapply(fit$smooth, `[[`, "label")
    edf <- sapply(fit$smooth, function(s) sum(fit$edf[s$first.para:s$last.para]))
    scales <- sapply(fit$smooth, `[[`, "S.scale")
    terms <- predict(fit, at, type="terms")
    write(name, list(
        raw_mgcv_sp=pair(fit$sp), penalty_scale=pair(scales), unscaled_lambdas=pair(fit$sp / scales),
        scale=one(fit$sig2), total_edf=one(sum(fit$edf)), global_edf=one(edf[1]), sz_edf=one(edf[2]),
        deviance=one(fit$deviance), intercept=one(coef(fit)[[1]]),
        conditional_prediction=num(predict(fit, at, type="response")),
        global_only_prediction=num(predict(fit, at, type="response", exclude=labels[2])),
        sz_deviation_link=num(terms[, labels[2]]), global_link=num(terms[, labels[1]]),
        unseen_population_prediction=num(predict(fit, unseen, type="response", exclude=labels[2]))
    ))
}

construction()
for (name in c("gaussian", "poisson", "poisson_discrete")) reference(name)
writeLines(
    sprintf('{"r_version": "%s", "mgcv_version": "%s"}', R.version.string, packageVersion("mgcv")),
    file.path(dir, "versions.json")
)
