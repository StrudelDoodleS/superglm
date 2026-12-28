# Generate reference numbers from R's smaller packages and direct density optimisation for
# tests/test_outside_answers.py, writing the "R" block of tests/fixtures/outside_answers.json.
# Run from the repository root after outside_answers_books.py:
#   Rscript tests/oracles/outside_answers_r.R
#
# Needs MASS, pscl, tweedie, statmod, numDeriv and jsonlite. R and these statistical packages
# are GPL: run them as black boxes without reading their source and keep only what they report.
source("tests/oracles/outside_answers_keep.R")
suppressMessages({library(MASS); library(pscl); library(tweedie); library(numDeriv)})
d <- book("policies"); le <- log(d$months / 12); set.seed(1)
at <- data.frame(age=c(19, 33, 47, 58, 71, 80), value=c(5, 12, 20, 9, 33, 60), region=factor(c("A", "B", "C", "D", "E", "B"), levels(d$region)), months=c(12, 6, 12, 3, 12, 1))
X <- model.matrix(~ region + age, d); Z <- model.matrix(~ region + value, d); S <- cbind(1, d$age / 50); Xa <- model.matrix(~ region + age, at); Za <- model.matrix(~ region + value, at); Sa <- cbind(1, at$age / 50)
se <- function(M, V, i) sqrt(rowSums((M %*% V[i, i]) * M)); cases <- list()

# Negative binomial size and Tweedie power without smooth terms, plus 95% profile-likelihood intervals.
interval <- function(profile, low, high) {
  top <- optimize(profile, c(low, high), maximum=TRUE, tol=1e-9); cut <- function(q) 2 * (top$objective - profile(q)) - qchisq(0.95, 1)
  c(uniroot(cut, c(low, top$maximum), tol=1e-9)$root, uniroot(cut, c(top$maximum, high), tol=1e-9)$root)
}
m <- glm.nb(many ~ age + region, data=d, control=glm.control(epsilon=1e-14, maxit=200))
size <- function(t) sum(dnbinom(d$many, size=t, mu=fitted(glm(many ~ age + region, data=d, family=negative.binomial(t), epsilon=1e-13)), log=TRUE))
cases$size <- list(call="MASS::glm.nb(many ~ age + region); interval: dnbinom at glm(negative.binomial(t))", value=m$theta, interval=interval(size, 0.2, 10))
y <- d$cost
power <- function(q) { mu <- fitted(glm(cost ~ age + region, data=d, family=statmod::tweedie(var.power=q, link.power=0), epsilon=1e-13, maxit=100, mustart=rep(mean(y), nrow(d)))); optimize(function(p) sum(log(dtweedie(y, xi=q, mu=mu, phi=exp(p)))), c(1, 8), maximum=TRUE, tol=1e-10)$objective }
cases$power <- list(call="tweedie::dtweedie at glm(cost ~ age + region, statmod::tweedie(q))", value=optimize(power, c(1.2, 1.8), maximum=TRUE, tol=1e-9)$maximum, interval=interval(power, 1.1, 1.9))

# Hurdle models: pscl for negative binomial counts, and direct likelihood optimisation with
# dgamma and dlnorm for the default overall-mean parametrisation of positive amounts.
h <- hurdle(many ~ region + age | region + value, data=d, dist="negbin", zero.dist="binomial", link="logit", control=hurdle.control(reltol=1e-14, maxit=5000)); V <- vcov(h); b <- coef(h)
cases$hurdle_counts <- list(call='pscl::hurdle(many ~ region + age | region + value, dist="negbin", zero.dist="binomial")', link=list(mean=drop(Xa %*% b[1:6]), theta=rep(log(h$theta), 6), zero=-drop(Za %*% b[7:12])),
  error=list(mean=se(Xa, V, 1:6), theta=rep(as.numeric(h$SE.logtheta), 6), zero=se(Za, V, 7:12)), loglik=h$loglik)
part <- function(b) { on <- -expm1(-exp(drop(Z %*% b[7:12]) + le)); list(on=on, mu=exp(drop(X %*% b[1:6]) + le) / on, s=exp(drop(S %*% b[13:14]))) }
best <- function(f, b, n=4) {
  for (i in 1:6) b <- nlminb(b, f, control=list(rel.tol=1e-15, x.tol=1e-12, eval.max=9000, iter.max=9000), scale=c(rep(1, 5), 50, rep(1, 5), 20, 1, 1)[seq_along(b)])$par
  for (i in seq_len(n)) b <- b - solve(hessian(f, b), grad(f, b)); list(b=b, V=solve(hessian(f, b)), loglik=-f(b))
}
up <- y > 0; at0 <- pmax(y, 1e-9)
law <- list(hurdle_gamma=function(p) dgamma(at0, shape=p$s^-2, scale=p$mu * p$s^2, log=TRUE), hurdle_lognormal=function(p) dlnorm(at0, log(p$mu) - p$s^2 / 2, p$s, log=TRUE))
for (n in names(law)) {
  g <- best(function(b) { p <- part(b); -sum(ifelse(up, log(p$on) + law[[n]](p), log1p(-p$on))) }, c(log(mean(y)), rep(0, 13))); b <- g$b; V <- g$V
  cases[[n]] <- list(call=sprintf("nlminb over %s: E[Y] = months/12 exp(region + age), P(Y > 0) = 1 - exp(-months/12 exp(region + value)), log spread ~ age", if (n == "hurdle_gamma") "dgamma" else "dlnorm"),
    link=list(mean=drop(Xa %*% b[1:6]) + log(at$months / 12), scale=drop(Sa %*% b[13:14]), zero=drop(Za %*% b[7:12]) + log(at$months / 12)), error=list(mean=se(Xa, V, 1:6), scale=se(Sa, V, 13:14), zero=se(Za, V, 7:12)), loglik=g$loglik)
  if (n == "hurdle_gamma") {  # Portfolio total and 95% quantile interval simulated from the fitted parameters and covariance.
    draw <- function(k) matrix(rnorm(14 * k), k) %*% chol(V) + rep(b, each=k)
    rate <- function(X, Z, S, le, B) { on <- -expm1(-exp(tcrossprod(Z, B[, 7:12]) + le)); list(on=on, mu=exp(tcrossprod(X, B[, 1:6]) + le) / on, k=exp(-2 * tcrossprod(S, B[, 13:14]))) }
    less <- exp(-se(X, V, 1:6)^2 / 2)  # Remove the exp(v / 2) log-link draw inflation to match portfolio().
    total <- unlist(lapply(1:200, function(i) { p <- rate(X, Z, S, le, draw(500)); colSums(matrix(ifelse(runif(length(p$on)) < p$on, rgamma(length(p$on), shape=p$k, scale=less * p$mu / p$k), 0), nrow(d))) }))
    p <- rate(Xa, Za, Sa, log(at$months / 12), draw(2e5)); q <- matrix(qgamma(pmax(0, 1 - 0.05 / p$on), shape=p$k, scale=p$mu / p$k), 6)
    cases$total <- list(call="100,000 books drawn from hurdle_gamma's numbers and covariance, each mean over exp(half its log variance)", mean=mean(total), sd=sd(total), quantiles=as.numeric(quantile(total, c(0.5, 0.9, 0.99))))
    cases$quantile <- list(call="95% point of a policy at 200,000 draws of hurdle_gamma's numbers", sd=apply(q, 1, sd), lower=apply(q, 1, quantile, 0.05), upper=apply(q, 1, quantile, 0.95))
  }
}
# Log-normal workbook reference: mean and sigma for the first 300 policies (superglm floors sigma at 0.01).
X <- model.matrix(~ age + region, d); W <- model.matrix(~ region, d)
g <- best(function(b) { s <- 0.01 + exp(drop(W %*% b[7:11])); -sum(dlnorm(d$amount, drop(X %*% b[1:6]) - s^2 / 2, s, log=TRUE)) }, c(6, 0, 0, 0, 0, 0, -0.5, 0, 0, 0, 0), 4)
cases$book_lognormal <- list(call="nlminb over dlnorm: log mean ~ age + region, sigma = 0.01 + exp(region)", Mean=signif(exp(drop(X %*% g$b[1:6]))[1:300], 9), Sigma=signif((0.01 + exp(drop(W %*% g$b[7:11])))[1:300], 9))
keep("R", c("MASS", "pscl", "tweedie", "statmod", "numDeriv"), cases); str(cases[c("size", "power", "total", "quantile", "hurdle_gamma")])
