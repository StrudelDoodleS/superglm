# Prints the reference values pinned in tests/test_claimless_values.py::test_the_others_have_mgcvs_predictions_and_errors.
# Runs mgcv 1.9-5 (GPL) as a black-box CLI oracle (source never read) on the retained rows
# (outside region C and excluding every eighth row) of tests/fixtures/outside_pins/policies.csv.
#
#   Rscript tests/oracles/claimless_mgcv_reference.R
suppressMessages(library(mgcv))
show <- function(what, v) cat(sprintf("  %-10s %s\n", what, paste(sprintf("%.10g", v), collapse=", ")))
d <- read.csv(file.path("tests", "fixtures", "outside_pins", "policies.csv"))
others <- d[d$region != "C" & seq_len(nrow(d)) %% 8 != 0, ]
fit <- gam(claims ~ s(age, bs="cr", k=6) + region + offset(log(months / 12)), family=poisson, data=others,
           knots=list(age=c(18, 26, 36, 50, 65, 80)), method="REML",
           control=gam.control(epsilon=1e-12, maxit=500, newton=list(conv.tol=1e-11, maxNstep=5, maxSstep=2, maxHalf=30, use.svd=FALSE)))
quoted <- predict(fit, data.frame(region=c("A", "B", "A"), age=c(30, 45, 72), months=12), type="link", se.fit=TRUE)
show("predictor", quoted$fit)
show("error", quoted$se.fit)
show("edf", sum(fit$edf))
cat(R.version.string, "mgcv", as.character(packageVersion("mgcv")), "\n")
