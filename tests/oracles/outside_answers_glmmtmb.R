# Generate glmmTMB reference numbers for tests/test_outside_answers.py and write the
# "glmmTMB" block of tests/fixtures/outside_answers.json. Run from the repository root
# after outside_answers_books.py:
#   Rscript tests/oracles/outside_answers_glmmtmb.R
#
# Needs glmmTMB 1.1.15.2, TMB and jsonlite. glmmTMB is AGPL-3: run it as a black box
# without reading its source and keep only what the fitted object reports. Random-effect
# models pass REML=TRUE to match superglm's REML estimation rather than glmmTMB's ML default.
source("tests/oracles/outside_answers_keep.R")
suppressMessages(library(glmmTMB))
d <- book("policies"); d$le <- log(d$months / 12); d$band <- factor(d$band)
at <- data.frame(age=c(19, 33, 47, 58, 71, 80), region=factor(c("A", "B", "C", "D", "E", "B"), levels(d$region)), band=factor(c(1, 8, 3, 5, 6, 2), levels(d$band)),
  broker=factor(c("b0", "b3", "b7", "b1", "b5", "b2"), levels(d$broker)), dealer=factor(c("d01", "d17", "d38", "d09", "d27", "d12"), levels(d$dealer)), months=c(12, 6, 12, 3, 12, 1)); at$le <- log(at$months / 12)
tight <- glmmTMBControl(optCtrl=list(iter.max=5000, eval.max=5000, rel.tol=1e-14, x.tol=1e-12))
effects <- function(formula, family) {
  f <- glmmTMB(as.formula(formula), family=eval(parse(text=family)), data=d, REML=TRUE, control=tight)
  list(call=sprintf("glmmTMB(%s, %s, REML=TRUE)", formula, family), link=as.numeric(predict(f, at, type="link")), spread=as.list(sapply(VarCorr(f)$cond, function(v) sqrt(v[1, 1]))))
}
cases <- list(
  crossed=effects("claims ~ age + region + (1 | dealer) + (1 | band) + offset(le)", "poisson"),
  nested=effects("claims ~ age + region + (1 | broker) + (1 | dealer) + offset(le)", "poisson"),
  crossed_gaussian=effects("log(amount) ~ age + region + (1 | dealer) + (1 | band)", "gaussian"),
  crossed_gamma=effects("amount ~ age + region + (1 | dealer) + (1 | band)", 'Gamma("log")'))
f <- glmmTMB(many ~ age + region, dispformula=~ region + idle, family=nbinom2, data=d, control=tight)
cases$book_counts <- list(call="glmmTMB(many ~ age + region, dispformula=~ region + idle, nbinom2)", Mean=signif(as.numeric(predict(f, type="response"))[1:300], 9), Overdispersion=signif(1 / as.numeric(predict(f, type="disp"))[1:300], 9))
keep("glmmTMB", c("glmmTMB", "TMB"), cases); str(cases[1:4])
