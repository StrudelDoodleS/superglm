# Print the R reference numbers stored in tests/test_outside_pins.py, one block per pin headed by
# the test's name. The input rows live in the made-up tables under tests/fixtures/outside_pins/;
# the four quotes for each book are typed both here and in the test file.
#
# Programs and versions: R 4.5.0 (glm, ppois, binom.test), mgcv 1.9-5, glmmTMB 1.1.15.2,
# sandwich 3.1-3 and pscl 1.5.9. The last line prints the installed versions.
#
# mgcv, sandwich and pscl are GPL, and glmmTMB is AGPL. This script runs them as black boxes
# without reading their source and prints only what they report. Each search runs far past its
# default stopping tolerance so its residual error stays below every test tolerance.
#
#   Rscript -e 'install.packages(c("mgcv", "glmmTMB", "sandwich", "pscl"))'
#   Rscript tests/oracles/outside_pins_reference.R
suppressMessages({library(mgcv); library(glmmTMB); library(pscl)})
book <- function(name) read.csv(file.path("tests", "fixtures", "outside_pins", paste0(name, ".csv")))
show <- function(what, v) cat(sprintf("  %-28s %s\n", what, paste(sprintf("%.10g", v), collapse=", ")))
error <- function(X, V) sqrt(rowSums((X %*% V) * X))
tight <- gam.control(epsilon=1e-11, maxit=500, newton=list(conv.tol=1e-10, maxNstep=5, maxSstep=2, maxHalf=30, use.svd=FALSE))
close <- glmmTMBControl(optCtrl=list(rel.tol=1e-14, x.tol=1e-12, sing.tol=1e-30, iter.max=3000, eval.max=3000))

d <- book("months")
season <- function(y) gam(y ~ s(month, bs="cc", k=13) + offset(log(exposure)), family=poisson, data=cbind(d, y),
                          knots=list(month=0:12), method="REML", control=tight)
cat("test_a_closed_seasons_errors_and_p_value_are_mgcvs\n")
show("error, January to December", predict(season(d$clear), d[1:12, ], type="terms", se.fit=TRUE)$se.fit)
weak <- season(d$weak)
show("p of the weak season", summary(weak)$s.table[1, "p-value"])
show("edf of the weak season", sum(weak$edf))

d <- book("trends")
d$since <- d$year - mean(d$year)
at <- data.frame(value=2 + 58 * c(0, 40, 80, 120, 160, 199) / 199, exposure=1)
# Change in each coefficient's design column when the year increases by one.
year_on <- function(fit) predict(fit, cbind(at, since=1), type="lpmatrix") - predict(fit, cbind(at, since=0), type="lpmatrix")
trend <- function(formula, ...) gam(formula, data=d, knots=list(value=c(2, 6, 10, 15, 21, 28, 38, 60)), method="REML", control=tight, ...)
pair <- ~ s(value, bs="cr", k=8) + s(value, by=since, bs="cr", k=8)
fit <- trend(update(pair, claims ~ . + offset(log(exposure))), family=poisson)
cat("test_a_trend_along_a_curve_and_its_error_are_mgcvs\n")
show("slope", year_on(fit) %*% coef(fit))
show("error", error(year_on(fit), vcov(fit)))
show("edf", sum(fit$edf))

fit <- trend(list(update(pair, loss ~ .), pair), family=gaulss(b=0))
second <- seq_along(coef(fit)) %in% attr(predict(fit, d[1, ], type="lpmatrix"), "lpi")[[2]]
cat("test_a_trend_in_the_mean_and_in_the_spread_is_mgcvs\n")
for (part in c("mean", "log spread")) {
    X <- year_on(fit)
    X[, second == (part == "mean")] <- 0
    show(paste(part, "slope"), X %*% coef(fit))
    show(paste(part, "error"), error(X, vcov(fit)))
}

d <- book("dealers")
d$dealer <- factor(d$dealer)
quotes <- data.frame(dealer=c("d00", "d11", "new", "d05"), area=c("A", "B", "A", "C"), age=c(30, 45, 30, 72), exposure=c(1, 0.5, 1, 0.25))
dealers <- function(...) glmmTMB(claims ~ age + offset(log(exposure)) + (1 | dealer), family=poisson, data=d, REML=TRUE, ...)
spread <- sqrt(VarCorr(dealers(control=close))$cond$dealer[1])
# glmmTMB's default standard errors add uncertainty in the between-dealer spread. superglm takes
# that spread as known, so refit with the spread fixed at its REML estimate.
held <- dealers(map=list(theta=factor(NA)), start=list(theta=log(spread)), control=close)
quoted <- predict(held, quotes, type="link", se.fit=TRUE, allow.new.levels=TRUE)
cat("test_a_dealer_never_seen_has_glmmtmbs_error\n")
show("spread between dealers", spread)
show("predictor", quoted$fit)
show("error", quoted$se.fit)

fit <- glm(claims ~ area + age + offset(log(exposure)), family=poisson, data=d, epsilon=1e-14)
V <- sandwich::vcovCL(fit, cluster=d$dealer, type="HC0", cadjust=FALSE)
X <- model.matrix(~ area + age, quotes)
eta <- drop(X %*% coef(fit)) + log(quotes$exposure)
apart <- X[c(1, 2), ] - X[c(2, 4), ]
cat("test_errors_when_a_dealers_rows_move_together_are_sandwichs\n")
show("error", error(X, V))
show("quotes 1 - 2, 2 - 4", eta[c(1, 2)] - eta[c(2, 4)])
show("error of the difference", error(apart, V))
show("lower end of the mean", exp(eta - qnorm(0.975) * error(X, V)))
show("upper end of the mean", exp(eta + qnorm(0.975) * error(X, V)))

V <- sandwich::vcovCL(lm(claims ~ area + age, data=d), cluster=d$dealer, type="HC3", cadjust=FALSE)
cat("test_errors_with_each_dealer_left_out_in_turn_are_sandwichs\n")
show("coefficients", sqrt(diag(V)))

knots <- c(18, 26, 36, 50, 65, 80)
curve <- function(...) gam(claims ~ s(age, bs="cr", k=6) + area + offset(log(exposure)), family=poisson, data=d,
                           knots=list(age=knots), control=tight, ...)
# superglm uses the mean knot gap as the unit of age, which multiplies its smoothing penalty by
# that gap cubed. mgcv divides its smoothing penalty by S.scale, so sp matches spline_penalty=2.0.
fit <- curve(sp=2 * mean(diff(knots))^3 * curve(fit=FALSE)$smooth[[1]]$S.scale)
X <- predict(fit, quotes, type="lpmatrix")
quoted <- predict(fit, quotes, type="link", se.fit=TRUE)
own <- predict(fit, quotes, type="terms", terms="s(age)", se.fit=TRUE)
cat("test_a_curves_part_and_a_difference_at_a_stated_smoothing_are_mgcvs\n")
show("predictor", quoted$fit)
show("error", quoted$se.fit)
show("quotes 1 - 2, 2 - 4", quoted$fit[c(1, 2)] - quoted$fit[c(2, 4)])
show("error of the difference", error(X[c(1, 2), ] - X[c(2, 4), ], vcov(fit)))
show("the curve's part", own$fit)
show("error of the part", own$se.fit)
show("edf", sum(fit$edf))

d <- book("policies")
quotes <- data.frame(region=c("A", "B", "C", "A"), age=c(30, 45, 72, 60), months=c(12, 6, 3, 24))
above <- function(k, mean, size) pnbinom(k, size, mu=mean, lower.tail=FALSE)
fit <- glmmTMB(claims ~ age + region + offset(log(months / 12)), dispformula=~ region + offset(log(months / 12)), family=nbinom2,
               data=d, control=close)
mean_of <- function(rows) predict(fit, rows, type="response")
size_of <- function(rows) predict(fit, rows, type="disp")
cat("test_chances_where_the_size_has_terms_and_exposure_are_glmmtmbs\n")
for (k in 0:1) show(sprintf("chance of more than %d", k), above(k, mean_of(quotes), size_of(quotes)))
show("99% point", qnbinom(0.99, size_of(quotes), mu=mean_of(quotes)))
for (k in 0:1) show(sprintf("policies above %d by region", k), tapply(above(k, mean_of(d), size_of(d)), d$region, sum))

fit <- hurdle(claims ~ age + region + offset(log(months / 12)) | age + region + offset(log(months / 12)), data=d, dist="negbin",
              zero.dist="binomial", link="cloglog", control=hurdle.control(reltol=1e-15, maxit=20000))
chance <- predict(fit, quotes, type="prob", at=0:1)
cat("test_the_two_models_for_claims_are_pscls_hurdle\n")
show("chance of a claim", 1 - chance[, 1])
show("chance of two or more", 1 - chance[, 1] - chance[, 2])
show("claims", predict(fit, quotes, type="response"))

d$region <- factor(d$region)
d$span <- factor(ifelse(d$months < 12, "short", "year"), levels=c("year", "short"))
crossed <- function(formula, ...) anova(gam(formula, data=d, control=gam.control(epsilon=1e-14, maxit=500), ...))$pTerms.table[-1, 2]
cat("test_the_tests_of_two_factors_and_their_cells_are_mgcvs\n")
show("poisson, chi-square", crossed(claims ~ age + region * span + offset(log(months / 12)), family=poisson))
show("gaussian, F", crossed(claims ~ age + region * span))
show("gamma, F", crossed(claims + 1 ~ age + region * span, family=Gamma(link="log")))

fit <- glm(claims ~ age + region + offset(log(months / 12)), family=poisson, data=d, epsilon=1e-14)
seen <- tapply(d$claims > 1, d$region, sum)
policies <- table(d$region)
expected <- tapply(ppois(1, fitted(fit), lower.tail=FALSE), d$region, sum)
limits <- mapply(function(seen, n) n * binom.test(seen, n, conf.level=1 - 0.05 / 3)$conf.int, seen, policies)
cat("test_limits_for_policies_with_two_or_more_claims_are_rs_binom_test\n")
show("seen", seen)
show("expected", expected)
show("lower", limits[1, ] / expected)
show("upper", limits[2, ] / expected)

versions <- sapply(c("mgcv", "glmmTMB", "sandwich", "pscl"), function(name) as.character(packageVersion(name)))
cat(paste(c(R.version.string, paste(names(versions), versions)), collapse=", "), "\n")
