# Pin what mgcv's bam() adds to degrees of freedom for estimated smoothing,
# for tests/test_information_criteria.py: sum(edf2) - sum(edf) (?gamObject)
# on a linear term plus a 40-level random effect.
# Pinned against mgcv 1.9-5 on R 4.5.0.
#
#   uv run python tests/oracles/aic_count_reference.py DIR
#   Rscript tests/oracles/aic_count_reference.R DIR
#
# mgcv is GPL: invoke as a black box and record only fitted outputs.
suppressMessages(library(mgcv))
rows <- read.csv(file.path(commandArgs(trailingOnly = TRUE)[1], "six.csv"))
rows$g <- factor(rows$g)
families <- list(gaussian = gaussian(), poisson = poisson(), nb = negbin(1),
                 gamma = Gamma(link = "log"), tweedie = Tweedie(p = 1.5, link = "log"),
                 binomial = binomial())
cat("mgcv", as.character(packageVersion("mgcv")), "on", R.version.string, "\n")
for (name in names(families)) {
  rows$y <- rows[[name]]
  fit <- bam(y ~ x + s(g, bs = "re"), family = families[[name]], data = rows, method = "fREML")
  cat(sprintf("%-9s %.4f\n", name, sum(fit$edf2) - sum(fit$edf)))
}
