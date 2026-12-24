# Print the mgcv Tweedie log-density, score and Hessian references for
# tests/_tweedie_lss_oracles.py using ldTweedie (?ldTweedie; Dunn and Smyth
# series evaluation).
#
# For each case this prints the log-density value, the score in (mu, phi, p)
# and the Hessian entries (mu mu, mu phi, mu p, phi phi, phi p, p p).
# ldTweedie returns phi and p derivatives directly, and mu derivatives only in
# rho = log(phi / prior) and theta = logit((p - a) / (b - a)), so the mixed mu
# Hessian terms are converted by d/dphi = (d/drho) / phi and
# d/dp = (d/dtheta) / (dp/dtheta). A prior weight w divides phi (scaling each
# direct phi derivative by 1 / w), and a frequency weight multiplies the row.
#
# mgcv is GPL: this script runs it as a black box and prints only what
# ldTweedie returns.
#
#   Rscript tests/oracles/tweedie_density_mgcv_reference.R
suppressMessages(library(mgcv))
cases <- read.csv(text="
id,y,mu,phi,p,prior,frequency
lower-positive-light-prior,1.8,1.3,0.6,1.05,0.4,1
quarter-power-zero-frequency,0,2.5,1.4,1.25,1,4
mid-left-unit-frequency,1.1,0.9,0.3,1.49,1,1
mid-right-large-positive-prior,8,2,2.2,1.51,3.25,1
upper-power-boundary-positive-unit-prior,1.7,1.4,3,1.95,1,1
")
a <- 1.001
b <- 1.999
show <- function(v) paste(sprintf("%.17g", v), collapse=", ")
with(cases, {
    theta <- log((p - a) / (b - p))
    slope <- (b - a) * exp(theta) / (1 + exp(theta))^2
    d <- ldTweedie(y, mu, p=p, phi=phi / prior)
    m <- ldTweedie(y, mu, rho=log(phi / prior), theta=theta, a=a, b=b, all.derivs=TRUE)
    score <- cbind(m[, 7], d[, 2] / prior, d[, 4])
    hessian <- cbind(m[, 8], m[, 10] / phi, m[, 9] / slope, d[, 3] / prior^2, d[, 6] / prior, d[, 5])
    for (i in seq_along(id)) {
        cat(id[i], "\n  value  ", show(frequency[i] * d[i, 1]), "\n  score  ", show(frequency[i] * score[i, ]),
            "\n  hessian", show(frequency[i] * hessian[i, ]), "\n")
    }
})
cat(R.version.string, "mgcv", as.character(packageVersion("mgcv")), "\n")
