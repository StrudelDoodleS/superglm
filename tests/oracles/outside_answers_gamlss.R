# Generate reference fits for continuous distributional families using gamlss 5.5-5
# (gamlss.dist 6.1-11) and flexsurv 2.4.0, writing the "gamlss" block of
# tests/fixtures/outside_answers.json: each parameter's linear predictor and standard error
# at four evaluation rows in superglm's parametrisation, plus the log-likelihood.
# gamlss, gamlss.dist, flexsurv and numDeriv are GPL: run them as black boxes without reading
# their source. Where a library uses another parametrisation, map() converts its coefficients
# to superglm's scale and numDeriv propagates standard errors by the delta method.
#
# The "*_all" cases place a covariate in every parameter: flexsurv fits gengamma_all and
# loglogistic_all; for pareto_all and two_piece_all, nlminb maximises gamlss.dist's densities
# over superglm's predictors with standard errors from numDeriv's Hessian.
# Run from the repository root after outside_answers_books.py:
#   Rscript tests/oracles/outside_answers_gamlss.R
source("tests/oracles/outside_answers_keep.R")
suppressMessages({library(gamlss); library(flexsurv); library(numDeriv)})
d <- book("losses"); x <- d$x; z <- d$z
at <- data.frame(x=c(-0.9, -0.2, 0.3, 0.8), z=c(0.5, -0.7, 0.9, 0))
X <- cbind(1, at$x); Z <- cbind(1, at$z); one <- matrix(1, 4, 2) * rep(1:0, each=4)
told <- function(call, b, V, map, loglik) {
  J <- jacobian(function(b) unlist(map(b)), b); value <- map(b)
  list(call=call, link=value, error=split(sqrt(rowSums((J %*% V) * J)), rep(names(value), each=4))[names(value)], loglik=loglik)
}
fit <- function(name, family, mu, sigma, nu=~1, map) {
  now <<- data.frame(y=d[[name]], x, z)  # gamlss::vcov() evaluates the data argument in the global scope.
  m <- eval(bquote(gamlss(.(mu), sigma.formula=.(sigma), nu.formula=.(nu), family=.(family), data=now, control=gamlss.control(c.crit=1e-12, n.cyc=2000, trace=FALSE))))
  call <- sprintf("gamlss(%s, sigma.formula=%s, nu.formula=%s, family=%s)", deparse(mu), deparse(sigma), deparse(nu), family)
  told(call, unlist(lapply(m$parameters, function(p) coef(m, p))), vcov(m), map, as.numeric(logLik(m)))
}
best <- function(name, density, start, call, step=0.1) {
  y <- d[[name]]; minus <- function(b) -sum(density(y, b)); hessian <- function(f, b) numDeriv::hessian(f, b, method.args=list(d=step))
  for (i in 1:5) { got <- nlminb(start, minus, control=list(rel.tol=1e-15, x.tol=1e-12, eval.max=4000, iter.max=4000)); start <- got$par }
  polish <- got$par; for (i in 1:4) polish <- polish - solve(hessian(minus, polish), grad(minus, polish))
  list(b=polish, V=solve(hessian(minus, polish)), loglik=-minus(polish), call=call)
}
a <- function(b, i, M) drop(M %*% b[c(2 * i - 1, 2 * i)])  # Linear predictor i when each predictor has intercept and slope.
cases <- list()
cases$lognormal <- fit("lognormal", "LOGNO", y ~ x, ~ z, map=function(b) list(location=drop(X %*% b[1:2]), scale=drop(Z %*% b[3:4])))
cases$gengamma <- fit("gengamma", "GG", y ~ x, ~ 1, ~ x,
  map=function(b) list(location=drop(X %*% b[1:2]), scale=rep(b[3], 4), shape=exp(b[3]) * drop(X %*% b[4:5])))
cases$pareto <- fit("pareto", "GP", y ~ x, ~ 1, map=function(b) list(scale=drop(X %*% b[1:2]) - b[3], shape=rep(qlogis(exp(-b[3])), 4)))
bound <- function(eps) qlogis((eps + 0.9) / 1.8)  # superglm maps skew into (-0.9, 0.9) with a scaled logit link.
cases$two_piece <- fit("two_piece", "SN2", y ~ x, ~ z,
  map=function(b) { e <- (exp(2 * b[5]) - 1) / (exp(2 * b[5]) + 1); list(location=drop(X %*% b[1:2]), scale=drop(Z %*% b[3:4]) - log(1 - e^2) / 2, skew=rep(bound(e), 4)) })

s <- flexsurvreg(Surv(y) ~ x, anc=list(sigma=~ z, Q=~ x), data=transform(d, y=gengamma), dist="gengamma", method="BFGS", control=list(reltol=1e-15, maxit=5000, ndeps=rep(1e-5, 6)))
cases$gengamma_all <- told('flexsurvreg(Surv(y) ~ x, anc=list(sigma=~ z, Q=~ x), dist="gengamma")', s$res.t[, "est"], s$cov,
  function(b) list(location=X[, 1] * b["mu"] + at$x * b["x"], scale=b["sigma"] + at$z * b["sigma(z)"], shape=b["Q"] + at$x * b["Q(x)"]), s$loglik)
s <- flexsurvreg(Surv(y) ~ x, anc=list(shape=~ z), data=transform(d, y=loglogistic), dist="llogis", method="BFGS", control=list(reltol=1e-15, maxit=5000))
cases$loglogistic_all <- told('flexsurvreg(Surv(y) ~ x, anc=list(shape=~ z), dist="llogis")', s$res.t[, "est"], s$cov,
  function(b) list(scale=b["scale"] + at$x * b["x"], shape=b["shape"] + at$z * b["shape(z)"]), s$loglik)

g <- best("pareto", function(y, b) { xi <- plogis(b[3] + b[4] * z); dGP(y, mu=exp(b[1] + b[2] * x) / xi, sigma=1 / xi, log=TRUE) }, c(0.4, 0.7, -0.6, 0.5),
  "nlminb over gamlss.dist::dGP, log scale ~ x, logit shape ~ z")
cases$pareto_all <- told(g$call, g$b, g$V, function(b) list(scale=a(b, 1, X), shape=a(b, 2, Z)), g$loglik)
g <- best("two_piece", function(y, b) { e <- 1.8 * plogis(b[5] + b[6] * x) - 0.9; dSN2(y, mu=b[1] + b[2] * x, sigma=exp(b[3] + b[4] * z) * sqrt(1 - e^2), nu=sqrt((1 + e) / (1 - e)), log=TRUE) },
  c(0.4, 0.9, -0.3, 0.3, 0.8, 0.4), "nlminb over gamlss.dist::dSN2, location ~ x, log scale ~ z, bounded logit skew ~ x", step=1e-3)  # Small Hessian step: the second derivative jumps at y = location.
cases$two_piece_all <- told(g$call, g$b, g$V, function(b) list(location=a(b, 1, X), scale=a(b, 2, Z), skew=a(b, 3, X)), g$loglik)
keep("gamlss", c("gamlss", "gamlss.dist", "flexsurv", "numDeriv"), cases)
for (n in names(cases)) { cat(n, cases[[n]]$loglik, "\n"); print(rbind(unlist(cases[[n]]$link), unlist(cases[[n]]$error)), digits=7) }
