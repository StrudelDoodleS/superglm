# Generates the external engine reference values asserted in tests/test_missing_level_lss.py.
# Recorded with R 4.5.0, mgcv 1.9-5, and glmmTMB 1.1.15.2 on
# tests/fixtures/missing_values_book.csv (300 rows, total count 341; age blank on 52 rows,
# region blank on 28 rows, both blank on 5 rows) and evaluated on six prediction rows:
# - mgcv::gam (Poisson): cubic regression spline on age switched off on blank rows by an ordered
#   factor, alongside a blank indicator, region, and log-duration offset; fitted both at fixed
#   smoothing (sp = p * h^3 * S.scale with knot spacing h = 4, matching superglm's
#   spline_penalty = p) and by REML.
# - glmmTMB::glmmTMB (nbinom2): linear age and blank indicator in both mean and dispersion
#   predictors, with region in the mean and log-duration offset in both.
# - stats::glm (Poisson): linear age with blanks replaced by the non-blank mean, region, and
#   log-duration offset.
#
# mgcv is GPL and glmmTMB is AGPL: this script invokes them strictly as black boxes and prints
# only their fitted predictions, standard errors, EDF, and log-likelihood.
#
# To regenerate:
#   Rscript tests/oracles/missing_values_reference.R
suppressMessages({library(mgcv); library(glmmTMB)})
show <- function(name, x) cat(name, sprintf("%.10f", x), "\n")
ready <- function(d) {
    d$blank <- as.numeric(is.na(d$age))
    d$known <- ordered(d$blank == 0, levels=c(FALSE, TRUE))
    d$mean_age <- ifelse(is.na(d$age), centre, d$age)
    d$region <- factor(ifelse(is.na(d$region), "blank", d$region), levels=c("North", "South", "East", "blank"))
    d$le <- log(d$months / 12)
    d
}
book <- read.csv(file.path("tests", "fixtures", "missing_values_book.csv"), na.strings="")
centre <- mean(book$age, na.rm=TRUE)
book <- ready(book)
quotes <- ready(data.frame(age=c(5, 0, 16, NA, 5, NA), region=c("North", "South", "East", "North", NA, NA), months=c(12, 6, 24, 12, 12, 3)))

curve <- claims ~ blank + s(mean_age, by=known, bs="cr", k=6) + region + offset(le)
knots <- list(mean_age=c(0, 4, 8, 12, 16, 20))
tight <- gam.control(epsilon=1e-13, mgcv.tol=1e-13, maxit=300)
scale <- gam(curve, poisson(), book, knots=knots, fit=FALSE)$smooth[[1]]$S.scale
stated <- gam(curve, poisson(), book, knots=knots, sp=40 * scale, control=tight)
reml <- gam(curve, poisson(), book, knots=knots, method="REML", control=tight)
for (name in c("stated", "reml")) {
    fit <- get(name)
    # Blank level as superglm reports it: blank-row contrast minus the mean over non-blank rows.
    valued <- transform(book[book$blank == 0, ], region=factor("North", levels=levels(book$region)))
    level <- predict(fit, quotes[4, ], type="lpmatrix")[1, ] - colMeans(predict(fit, valued, type="lpmatrix"))
    show(paste(name, "eta"), predict(fit, quotes))
    show(paste(name, "level, error, edf"), c(sum(level * coef(fit)), sqrt(sum(level * (fit$Vp %*% level))), sum(fit$edf)))
}
size <- glmmTMB(claims ~ age0 + blank + region + offset(le), dispformula=~age0 + blank + offset(le), family=nbinom2,
    data=transform(book, age0=ifelse(blank == 1, 0, mean_age / 10)),
    control=glmmTMBControl(optCtrl=list(rel.tol=1e-14, x.tol=1e-12, sing.tol=1e-30, iter.max=3000, eval.max=3000)))
asked <- transform(quotes, age0=ifelse(blank == 1, 0, mean_age / 10))
link <- predict(size, asked, type="link", se.fit=TRUE)
show("nbinom2 mean", exp(link$fit))
show("nbinom2 size", predict(size, asked, type="disp"))
show("nbinom2 error of the log mean", link$se.fit)
show("nbinom2 log-likelihood", logLik(size))
line <- glm(claims ~ mean_age + region + offset(le), poisson(), book, control=glm.control(epsilon=1e-14, maxit=100))
show("average eta", predict(line, quotes))
cat(R.version.string, "mgcv", as.character(packageVersion("mgcv")), "glmmTMB", as.character(packageVersion("glmmTMB")), "\n")
