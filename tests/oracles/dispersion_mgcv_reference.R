# Print the mgcv REML references for three dispersion and Tweedie test modules:
# - tests/test_nb_theta_estimation_correctness.py: theta from family = nb(),
#   estimated jointly with the smoothing parameter on the committed CSVs.
# - tests/test_tweedie_reml_exact_scale.py: tau2 (squared gam.vcomp standard
#   deviation) and EDF for s(r, bs = "re") at fixed Tweedie power, on the
#   committed CSVs.
# - tests/test_tweedie_reml_reference.py: scale, deviance, EDF and mean fitted
#   value at fixed Tweedie power 1.5, on the test's synthetic data.
#
# mgcv is GPL: this script runs it as a black box and prints only what the
# fitted object reports.
#
#   Rscript tests/oracles/dispersion_mgcv_reference.R
suppressMessages(library(mgcv))
rows <- function(name) read.csv(file.path("tests", "fixtures", paste0(name, ".csv")))
for (case in list(list("nb_clamp005", 10), list("nb_worst", 20))) {
    fit <- gam(y ~ s(x, bs="cr", k=case[[2]]), family=nb(), data=rows(case[[1]]), method="REML")
    cat(sprintf("%s: theta %.7g\n", case[[1]], fit$family$getTheta(TRUE)))
}
for (case in list(list("re_ident_p15", 1.5), list("re_flat_p15_lowzero", 1.5), list("re_flat_p18", 1.8))) {
    d <- rows(case[[1]])
    d$u <- factor(d$u)
    d$r <- factor(d$r)
    fit <- gam(y ~ u + s(r, bs="re"), family=Tweedie(case[[2]], link="log"), data=d, method="REML")
    r <- fit$smooth[[1]]$first.para:fit$smooth[[1]]$last.para
    cat(sprintf("%s: tau2 %.7g edf_re %.7g\n", case[[1]], gam.vcomp(fit)$vc[[1]]^2, sum(fit$edf[r])))
}
x <- seq(0, 1, length.out=300)
row <- seq_along(x)
y <- exp(0.4 + sin(2 * pi * x)) * (0.65 + 0.7 * ((row %% 11) / 10))
y[row %% 5 == 0] <- 0
fit <- gam(y ~ s(x, bs="bs", k=10), family=Tweedie(1.5, link="log"), method="REML")
cat(sprintf("fixed power: scale %.7g deviance %.7g edf %.7g mean %.7g\n", fit$sig2, fit$deviance, sum(fit$edf), mean(fitted(fit))))
cat(R.version.string, "mgcv", as.character(packageVersion("mgcv")), "\n")
