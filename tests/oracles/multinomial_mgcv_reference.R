# Reproduce the mgcv 1.9-5 reference figures pinned in tests/test_multinomial_engines.py:
# a REML-smoothed multinomial logit on tests/fixtures/outside_pins/covers.csv with one
# spline and one factor per non-reference log-odds predictor (Basic as reference).
#
# mgcv is GPL. This script treats it strictly as a black box (source unread) and runs
# well past the default stopping tolerance.
#
#   Rscript tests/oracles/multinomial_mgcv_reference.R
suppressMessages(library(mgcv))
show <- function(what, v) cat(sprintf("  %-28s %s\n", what, paste(sprintf("%.10g", v), collapse=", ")))
tight <- gam.control(epsilon=1e-11, maxit=500, newton=list(conv.tol=1e-10, maxNstep=5, maxSstep=2, maxHalf=30, use.svd=FALSE))
d <- read.csv(file.path("tests", "fixtures", "outside_pins", "covers.csv"))
d$code <- match(d$cover, c("Basic", "Plus", "Top")) - 1
at <- data.frame(age=c(20, 35, 50, 65, 78), channel=c("broker", "web", "broker", "web", "broker"))
knots <- list(age=c(18, 26, 36, 50, 65, 80))
fit <- gam(list(code ~ s(age, bs="cr", k=6) + channel, ~ s(age, bs="cr", k=6) + channel),
           family=multinom(K=2), data=d, knots=knots, method="REML", control=tight)
link <- predict(fit, at, se.fit=TRUE)
chance <- predict(fit, at, type="response", se.fit=TRUE)
for (j in 1:2) { show(paste("log odds", j), link$fit[, j]); show(paste("error", j), link$se.fit[, j]) }
for (j in 1:3) { show(paste("probability", j), chance$fit[, j]); show(paste("error", j), chance$se.fit[, j]) }
show("edf by curve", summary(fit)$s.table[, "edf"])
own <- predict(fit, type="response")[cbind(seq_len(nrow(d)), d$code + 1)]
show("log likelihood", sum(log(own)))
show("its logLik less that", as.numeric(logLik(fit)) - sum(log(own)))
show("rows of the reference", sum(d$code == 0))
show("edf in all", sum(fit$edf))
cat(paste(R.version.string, "mgcv", as.character(packageVersion("mgcv"))), "\n")
