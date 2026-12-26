# Generate the mgcv reference fixture for tests/test_sz_thin_groups.py: a shared
# main spline s(x, bs = "ps"), an sz factor smooth s(g, x, bs = "sz") restricted to
# the qualifying groups via smoothCon/paraPen, and one random-effect level column per
# sparse group s(thin, bs = "re", by = level) under a fixed ten-claims ridge.
# Covers Poisson counts (offset log(w), ridge 10) and Tweedie p = 1.5 (weights w,
# ridge 10 * sum(w * mean^(2 - p)) / positive rows). Simulated data and link-scale
# predictions/SEs (for all training rows and an unseen group) are emitted as JSON.
#
# mgcv is GPL: this script runs it as a black box using base R only (no
# jsonlite) and records only what the fitted object reports.
#
# Regenerate the fixture (R >= 4.5 with mgcv):
#   Rscript tests/oracles/sz_thin_groups_mgcv_reference.R > tests/fixtures/sz_thin_groups_mgcv_reference.json

suppressMessages(library(mgcv))
num <- function(v) paste0("[", paste(sprintf("%.10g", v), collapse=", "), "]")
text <- function(v) paste0("[", paste0('"', v, '"', collapse=", "), "]")
object <- function(fields) paste0("{", paste(sprintf('"%s": %s', names(fields), fields), collapse=", "), "}")

set.seed(20261225)
ORDINARY <- c("a", "b", "c", "d")
SIZE <- c(a=70, b=70, c=70, d=70, none=40, one=15, row=1, two=25)
d <- data.frame(g=rep(names(SIZE), SIZE))
d$x <- sample(18:79, nrow(d), replace=TRUE)
for (g in ORDINARY) d$x[which(d$g == g)[1:2]] <- c(18, 79)
d$w <- round(runif(nrow(d), 0.2, 1), 2)
slope <- c(a=0.4, b=-0.3, c=0.2, d=-0.5)[d$g]
d$n <- rpois(nrow(d), d$w * exp(-0.9 + 0.5 * cos((d$x - 18) / 12) + ifelse(is.na(slope), 0, slope) * (d$x - 48) / 30))
thin <- !(d$g %in% ORDINARY)
d$n[thin] <- 0
d$n[which(d$g == "one")[3]] <- 1
i <- which(d$g == "two")
d$x[i] <- pmin(d$x[i], 70)
d$x[i[1:4]] <- c(75, 75, 75, 79)
d$n[i[1:4]] <- c(2, 1, 1, 2)
d$cost <- 0
d$cost[d$n > 0] <- round(rgamma(sum(d$n > 0), 2 * d$n[d$n > 0], 1 / 500), 1)
d$thin <- factor(ifelse(thin, d$g, "none"), levels=names(SIZE)[5:8])
d$level <- as.numeric(thin)

# Match superglm's knots: main-curve interior knots split [lo, hi] with 0.1% end padding; group knots are evenly spaced across the padded range.
lo <- 18; hi <- 79; pad <- (hi - lo) * 0.001
core <- c(lo - pad, lo + (hi - lo) * 1:4 / 5, hi + pad)
first <- core[2] - core[1]; last <- core[6] - core[5]
step <- (hi - lo + 2 * pad) / 3
knots <- list(x=c(core[1] - 3:1 * first, core, core[6] + 1:3 * last), x2=lo - pad + (-3:6) * step)
control <- gam.control(epsilon=1e-14, maxit=400, scalePenalty=FALSE, scale.est="pearson")
smoothing <- c(5, 0.8)
own <- data.frame(x2=d$x, curve=factor(d$g, levels=ORDINARY))[!thin, ]
sz <- smoothCon(
    s(curve, x2, bs="sz", k=6, m=c(2, 2), xt=list(bs="ps"), id=1),
    data=own, knots=knots, absorb.cons=TRUE, scale.penalty=FALSE
)[[1]]
d$curves <- matrix(0, nrow(d), ncol(sz$X))
d$curves[!thin, ] <- sz$X

fit_one <- function(family, ridge) {
    gam(y ~ s(x, bs="ps", k=8, m=c(2, 2), sp=smoothing[1]) + curves +
            s(thin, bs="re", by=level, sp=ridge) + offset(off),
        data=d, family=family, weights=weight, knots=knots,
        paraPen=list(curves=list(Reduce("+", sz$S), sp=smoothing[2])),
        control=control, drop.unused.levels=FALSE)
}
figures <- function(fit) {
    at <- function(rows) {
        rows$off <- 0
        p <- predict(fit, rows, se.fit=TRUE, type="link", newdata.guaranteed=TRUE)
        list(eta=num(p$fit), error=num(p$se.fit))
    }
    grid <- data.frame(x=c(18, 33, 48, 63, 79), level=0, thin="none")
    grid$curves <- matrix(0, 5, ncol(sz$X))
    average <- at(grid)
    object(c(at(d), list(average=average$eta, average_error=average$error, edf=sprintf("%.12g", sum(fit$edf)))))
}
d$off <- log(d$w); d$y <- d$n; d$weight <- 1
claims <- fit_one(poisson(), 10)
d$off <- 0; d$y <- d$cost / d$w; d$weight <- d$w
rate <- sum(d$cost) / sum(d$w)
ten <- 10 * sum(d$w * sqrt(rate)) / sum(d$cost > 0)
cost <- fit_one(Tweedie(p=1.5, link="log"), ten)
stopifnot(claims$converged, cost$converged)
cat(object(list(
    metadata=object(list(r_version=sprintf('"%s"', R.version.string), mgcv_version=sprintf('"%s"', packageVersion("mgcv")), seed="20261225")),
    smoothing=num(smoothing), ten_claims=sprintf("%.12g", ten),
    rows=object(list(x=num(d$x), g=text(d$g), w=num(d$w), n=num(d$n), cost=num(d$cost))),
    claims=figures(claims), cost=figures(cost)
)), "\n", sep="")
