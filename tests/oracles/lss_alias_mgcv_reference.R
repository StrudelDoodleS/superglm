# Print the mgcv gaulss() references (_MGCV_ALIAS_PARITY and _MGCV_NEAR_ALIAS)
# for tests/test_lss_terminal_rank_certificate.py.
#
# Fits gam(list(location, ~ 1), family = gaulss()) on the test module's two
# rank-deficient location designs (one structural alias, one near alias),
# printing each location coefficient and its Vp diagonal. mgcv drops the
# aliased column and reports zero for its coefficient and variance. mgcv is
# GPL: this script runs it as a black box and prints only what the fitted object
# reports.
#
#   uv run python -c "from tests import test_lss_terminal_rank_certificate as t; \
#     x, y = t._alias_parity_frame(); x.assign(y=y).to_csv('alias.csv', index=False); \
#     _, x, y = t._near_alias(False); x.assign(y=y).to_csv('near_alias.csv', index=False)"
#   Rscript tests/oracles/lss_alias_mgcv_reference.R alias.csv near_alias.csv
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 2) stop("Usage: Rscript tests/oracles/lss_alias_mgcv_reference.R ALIAS.csv NEAR_ALIAS.csv")
suppressMessages(library(mgcv))
for (case in 1:2) {
    location <- list(y ~ u + x + g, y ~ x + z)[[case]]
    fit <- gam(list(location, ~ 1), family=gaulss(), data=read.csv(args[case]))
    columns <- grep("[.]1$", names(coef(fit)), invert=TRUE)
    cat(sprintf("%s: rank %d of %d\n", basename(args[case]), fit$rank, length(coef(fit))))
    cat(sprintf("  %-12s %.17g %.17g\n", names(coef(fit))[columns], coef(fit)[columns], diag(fit$Vp)[columns]), sep="")
}
cat(R.version.string, "mgcv", as.character(packageVersion("mgcv")), "\n")
