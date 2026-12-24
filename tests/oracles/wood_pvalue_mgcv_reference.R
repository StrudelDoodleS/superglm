# Print the mgcv smooth-term test statistic pinned in tests/test_wood_pvalue.py
# (Wood 2013, Biometrika 100(1), 221-228): summary.gam()'s Ref.df, Chi.sq and
# p-value (?summary.gam).
#
# The model matches the test: a Poisson log-link cubic P-spline with five
# interior knots at SuperGLM's knot positions (see reml_parity_reference.R) and
# fixed smoothing parameter 0.1 (SuperGLM's default for fit()). Because mgcv
# scales the penalty by 1 / S.scale, it is passed sp = 0.1 * S.scale.
#
# summary.gam() reads the weighted model matrix from the fit's R factor
# (?gamObject). The first printed line is summary.gam() as fitted; the second
# replaces g$R with the QR R factor after centring the smooth's columns by the
# IRLS working weights, matching SuperGLM's test, and is the pinned value. At a
# fractional reference rank the statistic takes two values depending on the
# trailing eigenvectors' sign; column order selects the reported sign (matching
# SuperGLM here), while the p-value averages both.
#
# mgcv is GPL: this script runs it as a black box and prints only what
# summary() reports.
#
#   uv run python -c "import numpy as np, pandas as pd; rng = np.random.default_rng(42); \
#     x = rng.uniform(0, 1, 160); y = rng.poisson(np.exp(0.2 * np.sin(7 * x))); \
#     pd.DataFrame({'x': x, 'y': y}).to_csv('rows.csv', index=False)"
#   Rscript tests/oracles/wood_pvalue_mgcv_reference.R rows.csv
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1) stop("Usage: Rscript tests/oracles/wood_pvalue_mgcv_reference.R ROWS.csv")
suppressMessages(library(mgcv))
d <- read.csv(args[1])
r <- range(d$x)
pad <- diff(r) * 0.001
inner <- c(r[1] - pad, seq(r[1], r[2], length.out=7)[2:6], r[2] + pad)
knots <- list(x=c(inner[1] - (3:1) * (inner[2] - inner[1]), inner, inner[7] + (1:3) * (inner[7] - inner[6])))
fit <- function(...) gam(y ~ s(x, bs="ps", k=9, m=c(2, 2)), family=poisson(), data=d, knots=knots, ...)
S.scale <- fit(fit=FALSE)$smooth[[1]]$S.scale
g <- fit(sp=0.1 * S.scale, control=gam.control(epsilon=1e-12))
report <- function(name) cat(sprintf("%s: Ref.df %.16g Chi.sq %.16g p %.16g\n", name, summary(g)$s.table[2],
                                    summary(g)$s.table[3], summary(g)$s.table[4]))
report("as printed")
X <- predict(g, type="lpmatrix")
w <- g$weights
X[, -1] <- sweep(X[, -1], 2, colSums(w * X[, -1]) / sum(w))
g$R <- qr.R(qr(sqrt(w) * X))
report("centred by the weights")
cat(R.version.string, "mgcv", as.character(packageVersion("mgcv")), "\n")
