# Generate mgcv reference numbers for tests/test_outside_answers.py and write the "mgcv"
# block of tests/fixtures/outside_answers.json. Run from the repository root:
#   python tests/oracles/outside_answers_books.py && Rscript tests/oracles/outside_answers_mgcv.R
#
# Needs mgcv 1.9-5, quadprog and jsonlite. mgcv and quadprog are GPL: run them as black boxes
# without reading their source and keep only what they report. Both libraries fit the same
# model: knots are evenly spaced for main curves and at distinct-value quantiles inside
# interactions, and mgcv's sp is divided by S.scale to match superglm's smoothing parameters.
source("tests/oracles/outside_answers_keep.R")
suppressMessages({library(mgcv); library(quadprog); library(splines)})
d <- book("policies"); d$le <- log(d$months / 12); d$group <- d$band; d$band <- factor(d$band); d$la <- log(d$amount)
d$own <- factor(d$region, ordered=TRUE)
at <- data.frame(age=c(19, 33, 47, 58, 71, 80), value=c(5, 12, 20, 9, 33, 60), idle=c(0.05, 0.4, 0.9, 0.6, 0.2, 0.77), region=factor(c("A", "B", "C", "D", "E", "B"), levels(d$region)),
  group=c(1, 8, 3, 5, 6, 2), broker=factor(c("b0", "b3", "b7", "b1", "b5", "b2"), levels(d$broker)), dealer=factor(c("d01", "d17", "d38", "d09", "d27", "d12"), levels(d$dealer)), months=c(12, 6, 12, 3, 12, 1))
at$le <- log(at$months / 12); at$band <- factor(at$group, levels(d$band)); at$own <- factor(at$region, levels(d$own), ordered=TRUE)
even <- function(x, k) seq(min(x), max(x), length.out=k)
own <- function(x, k) as.numeric(quantile(unique(x), seq(0, 1, length.out=k)))
d$age2 <- d$age; at$age2 <- at$age; d$value2 <- d$value; at$value2 <- at$value
tight <- gam.control(epsilon=1e-12, maxit=500, newton=list(conv.tol=1e-9, maxNstep=5, maxSstep=2, maxHalf=30, use.svd=FALSE))
curve <- function(x, k=8) sprintf('s(%s, bs="cr", k=%d)', x, k)
knots <- list(age=even(d$age, 8), value=even(d$value, 8), idle=even(d$idle, 8), group=seq(1, 8, length.out=6), age2=own(d$age, 8))
six <- list(age=even(d$age, 6), value=even(d$value, 6), age2=own(d$age, 6), value2=own(d$value, 6))
surface <- 's(age, bs="cr", k=6) + s(value, bs="cr", k=6) + ti(age2, value2, bs="cr", k=6)'
A <- curve("age"); V <- curve("value"); I <- curve("idle"); O <- " + offset(le)"

strength <- function(f) as.numeric(f$sp / unlist(lapply(f$smooth, function(s) s$S.scale)))
wide <- function(f) {  # Match superglm's covariance: random-effect penalties use REML dispersion, other terms Pearson dispersion.
  pull <- 0 * f$Vp; for (i in seq_along(f$smooth)) { s <- f$smooth[[i]]; if (inherits(s, "random.effect")) { j <- s$first.para:s$last.para; pull[j, j] <- f$sp[s$first.sp] * s$S[[1]] } }
  f$Vp + (f$reml.scale / f$sig2 - 1) * f$Vp %*% pull %*% f$Vp / f$sig2
}
told <- function(f, call) {
  X <- predict(f, at, type="lpmatrix"); s <- summary(f)$s.table
  out <- list(call=call, link=as.numeric(predict(f, at, type="link")), error=sqrt(rowSums((X %*% wide(f)) * X)), edf=sum(f$edf), sp=strength(f), scale=f$sig2)
  if (length(s)) out$p <- as.list(setNames(as.numeric(s[, "p-value"]), rownames(s))); out
}
fit <- function(formula, family, knots.=knots, ...) told(gam(as.formula(formula), family=eval(parse(text=family)), data=d, method="REML", knots=knots., control=tight, ...), sprintf('gam(%s, %s, method="REML")', formula, family))
cases <- list(
  sale=fit(paste("sale ~", A, "+ region"), "binomial"),
  by=fit(paste("claims ~", A, "+ region + s(age2, by=own, bs=\"cr\", k=8)", O), "poisson"),
  tensor=fit(paste("claims ~", surface, O), "poisson", six),
  ordered=fit(paste("claims ~", curve("group", 6), "+", A, O), "poisson"),
  crossed=fit(paste("claims ~", A, '+ s(dealer, bs="re") + s(band, bs="re")', O), "poisson"),
  nested=fit(paste("claims ~", A, '+ s(broker, bs="re") + s(dealer, bs="re")', O), "poisson"),
  crossed_gamma=fit(paste("amount ~", A, '+ s(dealer, bs="re") + s(band, bs="re")'), 'Gamma("log")'),
  nested_gamma=fit(paste("amount ~", A, '+ s(broker, bs="re") + s(dealer, bs="re")'), 'Gamma("log")'),
  curves_gaussian=fit(paste("la ~", A, "+", V, "+", I, "+ region"), "gaussian"))

# select=True: state superglm's double-penalty natural cubic B-spline basis (linear null-space
# and second-derivative roughness penalties) via paraPen; mgcv's select=TRUE uses a different penalty.
line_and_bends <- function(x, new, k) {
  t <- even(x, k); ends <- c(rep(t[1], 3), t, rep(t[k], 3)); B <- function(v, m=0) splineDesign(ends, v, 4, rep(m, length(v)))
  Z <- qr.Q(qr(t(B(range(t), 2))), complete=TRUE)[, -(1:2)]; h <- t[2] - t[1]; g <- c(-1, 1) / sqrt(3); S <- 0
  for (i in seq_len(k - 1)) { b <- B((t[i] + t[i + 1]) / 2 + g * h / 2, 2); S <- S + crossprod(b) * h / 2 }  # f'' is linear on each knot interval, so 2-point Gauss quadrature integrates f''^2 without error.
  e <- eigen(t(Z) %*% S %*% Z * h^3, symmetric=TRUE); flat <- Z %*% e$vectors[, k - 1:0]; a <- crossprod(flat, rep(1, k + 2))
  U <- cbind(flat %*% c(-a[2], a[1]) / sqrt(sum(a^2)), Z %*% e$vectors[, 1:(k - 2)]); X <- B(x) %*% U; m <- colMeans(X)
  list(X=sweep(X, 2, m), new=sweep(B(new) %*% U, 2, m), S=list(diag(c(1, rep(0, k - 2))), diag(c(0, e$values[1:(k - 2)]))))
}
parts <- list(); for (v in c("age", "value", "idle")) { q <- line_and_bends(d[[v]], at[[v]], 8); n <- paste0(v, "X"); d[[n]] <- q$X; at[[n]] <- q$new; parts[[n]] <- q$S }
given <- parts; for (n in names(given)) given[[n]]$sp <- c(5, 2)
whole <- function(f) as.list(sapply(c(age="ageX", value="valueX", idle="idleX"), function(n) sum(f$edf[startsWith(names(f$edf), n)])))
for (n in c("select", "select_gamma", "select_given")) {
  form <- if (n == "select_gamma") amount ~ ageX + valueX + idleX + region else claims ~ ageX + valueX + idleX + region + offset(le)
  f <- gam(form, family=if (n == "select_gamma") Gamma("log") else poisson(), data=d, method="REML", paraPen=if (n == "select_given") given else parts, control=tight)
  p <- predict(f, at, se.fit=TRUE); cases[[n]] <- list(call=sprintf('gam(%s, paraPen=superglm\'s select=True%s, method="REML")', deparse1(form), if (n == "select_given") " at strengths 5 (line) and 2 (bends)" else ""), link=as.numeric(p$fit), error=as.numeric(p$se.fit), edf=sum(f$edf), of=whole(f), scale=f$sig2)
}

# Shape-constrained curves: take mgcv's unconstrained REML smoothing parameters, then minimise the
# same penalised likelihood under the constraint with quadprog (monotone decreasing on B-spline
# coefficients as in superglm and scam; convex on the curve itself).
ruled <- function(formula, family, rule) {
  f <- gam(as.formula(formula), family=eval(parse(text=family)), data=d, method="REML", knots=knots, control=tight); X <- predict(f, d, type="lpmatrix"); y <- f$y; fam <- f$family
  off <- if (is.null(f$offset)) 0 else f$offset; S <- 0 * f$Vp; for (i in seq_along(f$smooth)) { s <- f$smooth[[i]]; j <- s$first.para:s$last.para; S[j, j] <- f$sp[i] * s$S[[1]] }
  g <- seq(18, 80, by=0.1); base <- d[rep(1, length(g)), ]; L <- function(v) { base$age <- v; predict(f, base, type="lpmatrix") }; m <- pmin(pmax(g, 18.01), 79.99); u <- knots$age
  W <- if (rule == "falling") -diff(qr.solve(splineDesign(c(rep(18, 3), u, rep(80, 3)), g), L(g))) else L(m + 0.01) - 2 * L(m) + L(m - 0.01); W <- W / max(abs(W)); b <- coef(f)
  for (i in 1:500) { eta <- drop(X %*% b) + off; mu <- fam$linkinv(eta); w <- fam$mu.eta(eta)^2 / fam$variance(mu); H <- crossprod(X * sqrt(w)) + S
    q <- solve.QP(H, crossprod(X, w * (eta - off + (y - mu) / fam$mu.eta(eta))), t(W), rep(0, nrow(W)))$solution; if (max(abs(q - b)) < 1e-12) break; b <- q }
  Q <- predict(f, at, type="lpmatrix"); o <- if (is.null(f$offset)) 0 else at$le
  list(call=sprintf('gam(%s, %s, method="REML"), then quadprog::solve.QP, %s in age', formula, family, rule), link=drop(Q %*% b) + o, error=sqrt(rowSums((Q %*% solve(H)) * Q)), free=sqrt(rowSums((Q %*% f$Vp) * Q)))
}
cases$falling <- ruled(paste("claims ~", A, "+", V, "+ region", O), "poisson", "falling")
cases$convex <- ruled(paste("claims ~", A, "+", V, "+ region", O), "poisson", "convex")

# Neighbourhood cross-validation (NCV) with an offset; jackknife=FALSE requests ordinary Bayesian standard errors.
order_ <- order(d$broker); ends <- cumsum(tabulate(d$broker)); left <- list(rows=NULL, brokers=list(a=order_, ma=ends, d=order_, md=ends, jackknife=FALSE))
for (n in names(left)) {
  form <- as.formula(paste("claims ~", A, "+", V, "+ region", O)); a <- list(form, family=quote(poisson()), data=d, method="NCV", knots=knots, control=tight); a$nei <- left[[n]]; f <- do.call(gam, a)
  if (n == "rows") { a$sp <- f$sp; a$nei <- list(jackknife=FALSE); f <- do.call(gam, a) }
  p <- predict(f, at, se.fit=TRUE); cases[[paste0("ncv_", n)]] <- list(call=sprintf('gam(%s, poisson, method="NCV"), leaving out %s', deparse1(form), n), link=as.numeric(p$fit), error=as.numeric(p$se.fit), edf=sum(f$edf))
}

# Negative binomial size and Tweedie power estimated by REML alongside smooth terms and a random effect.
C <- paste(A, "+", V, "+ region")
for (n in c("size", "size_dealers", "power")) {
  form <- paste(if (n == "power") "cost ~" else "many ~", C, if (n == "size_dealers") '+ s(dealer, bs="re")' else ""); family <- if (n == "power") "tw(a=1.05, b=1.95)" else "nb()"
  f <- gam(as.formula(form), family=eval(parse(text=family)), data=d, method="REML", knots=knots, control=tight); p <- predict(f, at, se.fit=TRUE)
  cases[[n]] <- list(call=sprintf('gam(%s, %s, method="REML")', form, family), value=f$family$getTheta(TRUE), link=as.numeric(p$fit), error=as.numeric(p$se.fit), edf=sum(f$edf))
}

# SuperLSS cases: gaulss(b=0) matches GaussianLS(scale_floor=0); gammals(b=-30) matches GammaLS.
# Parametric p-values in pTerms.table give the joint factor test for region.
# mgcv's gammals models log dispersion, which is twice superglm's log CV.
two <- function(formula, spread="~ 1", kn=knots, family="gaulss(b=0)") {
  gamma <- startsWith(family, "gammals"); half <- if (gamma) 0.5 else 1; both <- function(m) setNames(list(m[, 1], half * m[, 2]), c(if (gamma) "mean" else "location", "scale"))
  f <- gam(list(as.formula(formula), as.formula(spread)), family=eval(parse(text=family)), data=d, method="REML", knots=kn, control=tight); p <- predict(f, at, se.fit=TRUE); s <- summary(f)
  list(call=sprintf('gam(list(%s, %s), %s, method="REML")', formula, spread, family), link=both(p$fit), error=both(p$se.fit), edf=sum(f$edf),
    p=as.list(c(setNames(as.numeric(s$s.table[, "p-value"]), rownames(s$s.table)), if (length(s$pTerms.table)) setNames(as.numeric(s$pTerms.table[, "p-value"]), rownames(s$pTerms.table)))))
}
cases$lss_curves <- two(paste("la ~", A, "+", V, "+", I, "+ region"), paste("~", V, "+", A))
cases$lss_effects <- two(paste("la ~", A, '+ s(dealer, bs="re") + s(band, bs="re")'), '~ s(broker, bs="re")')
cases$lss_tensor <- two(paste("la ~", surface), kn=six)
cases$lss_by <- two(paste("la ~", A, '+ region + s(age2, by=own, bs="cr", k=8)'))
r <- range(d$age) + c(-1, 1) * 0.001 * diff(range(d$age)); wide_knots <- knots; wide_knots$age2 <- r[1] + diff(r) / 3 * (-3:6)  # Match superglm's widened P-spline knot grid.
cases$lss_groups <- two(paste("idle ~", A, '+ s(age2, region, bs="sz", k=6, m=2, xt=list(bs="ps"), id=1)'), kn=wide_knots)  # Idle is independent of age, keeping the p-value away from 0.
cases$lss_ordered <- two(paste("la ~", curve("group", 6), "+", A))
cases$lss_gamma <- two(paste("amount ~", A, "+", V), paste("~", A, "+", V), family="gammals(b=-30)")
# Synthetic responses whose spread grows along the tested column, giving rows unequal information.
d$fan <- (d$la - 5.6) * exp(d$value / 15); d$wave <- sin(40 * d$idle) * exp(d$group / 3)
cases$lss_fan <- two(paste("fan ~", A, "+", V, "+", I), paste("~", V, "+", A))
cases$lss_wave <- two(paste("wave ~", curve("group", 6)), paste("~", curve("group", 6)))

# Workbook references: fitted values for the first 300 policies, rounded to 7 significant digits.
f <- gam(claims ~ s(age, bs="cr", k=8) + s(value, bs="cr", k=8) + region + s(group, bs="cr", k=6) + idle + region:idle + s(age2, by=own, bs="cr", k=8) + s(dealer, bs="re") + offset(le), family=poisson, data=d, method="REML", knots=knots, control=tight)
cases$book <- list(call=sprintf('gam(%s, poisson, method="REML")', deparse1(formula(f))), rows=signif(as.numeric(fitted(f))[1:300], 7))
g <- gam(list(amount ~ s(age, bs="cr", k=8) + region + s(dealer, bs="re"), ~ s(value, bs="cr", k=8)), family=gammals(b=-30), data=d, method="REML", knots=knots, control=tight); p <- fitted(g)
cases$book_lss <- list(call='gam(list(amount ~ s(age, bs="cr", k=8) + region + s(dealer, bs="re"), ~ s(value, bs="cr", k=8)), gammals(b=-30), method="REML")', Mean=signif(p[1:300, 1], 7), CV=signif(exp(p[1:300, 2] / 2), 7))
keep("mgcv", c("mgcv", "quadprog"), cases)
