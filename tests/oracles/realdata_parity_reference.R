# Print the mgcv REML references (MGCV_GAMMA and MGCV_NB2) for
# tests/test_realdata_parity.py.
#
# Both books come from the local freMTPL2 parquet files (scripts/fetch_fremtpl.py)
# via the test module's loaders and are exported to CSV first: _load_gamma_data
# joins summed claim amounts per policy to the clipped policy features, and
# _load_nb2_data takes the first 50,000 policies ordered by IDpol. Both models
# fit cubic regression splines (bs = "cr") of DrivAge (k = 15), VehAge (k = 10)
# and BonusMalus (k = 10) plus Area by REML:
# - gamma: Gamma(link = "log") on ClaimAmount; scale is mgcv's Pearson estimate.
# - nb2: nb() on ClaimNb with offset(log(Exposure)), estimating theta jointly
#   with the smoothing parameters; pred_mean and pred_cor_y divide out Exposure
#   to evaluate predictions at unit exposure (no offset), matching predict(df).
#
# mgcv is GPL: this script runs it as a black box and prints only what the
# fitted object reports.
#
#   uv run python -c "from tests import test_realdata_parity as t; \
#     t._load_gamma_data()[0].to_csv('severity_book.csv', index=False); \
#     t._load_nb2_data()[0].to_csv('frequency_book.csv', index=False)"
#   Rscript tests/oracles/realdata_parity_reference.R severity_book.csv frequency_book.csv
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript tests/oracles/realdata_parity_reference.R SEVERITY.csv FREQUENCY.csv")
suppressMessages(library(mgcv))
model <- y ~ s(DrivAge, bs = "cr", k = 15) + s(VehAge, bs = "cr", k = 10) + s(BonusMalus, bs = "cr", k = 10) + Area
for (book in c("gamma", "nb2")) {
  d <- read.csv(args[if (book == "gamma") 1 else 2])
  d$Area <- factor(d$Area)
  d$y <- if (book == "gamma") d$ClaimAmount else d$ClaimNb
  g <- if (book == "gamma") {
    gam(model, family = Gamma(link = "log"), data = d, method = "REML")
  } else {
    gam(update(model, . ~ . + offset(log(Exposure))), family = nb(), data = d, method = "REML")
  }
  edf <- sapply(g$smooth, function(s) sum(g$edf[s$first.para:s$last.para]))
  prediction <- if (book == "gamma") fitted(g) else fitted(g) / d$Exposure
  cat(sprintf(
    "%s: rows %d | deviance %.2f | %s %.7g | edf %s total %.2f | intercept %.4f | pred_mean %.5g | pred_cor_y %.5f\n",
    book, nrow(d), g$deviance, if (book == "gamma") "scale" else "theta",
    if (book == "gamma") g$scale else g$family$getTheta(TRUE), paste(sprintf("%.2f", edf), collapse = " "),
    sum(g$edf), coef(g)[["(Intercept)"]], mean(prediction), cor(d$y, prediction)
  ))
}
cat(R.version.string, "mgcv", as.character(packageVersion("mgcv")), "\n")
