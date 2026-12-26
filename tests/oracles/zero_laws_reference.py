"""Print the reference numbers stored in ``tests/test_zero_laws.py``.

Runs statsmodels' unpenalised zero-inflated count models and mgcv's ``ziplss()``
hurdle Poisson smooth model as black boxes on the test module's synthetic datasets.

Generated with statsmodels 0.15.0, and R 4.5.0 with mgcv 1.9-5. From the repository root:

    uv run --extra bench python -m tests.oracles.zero_laws_reference
"""

from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.tools.numdiff import approx_hess3
from tests.test_zero_laws import COUNT, POINTS, _book

HURDLE = """
suppressMessages(library(mgcv))
d <- read.csv(file("stdin"), stringsAsFactors = TRUE)
part <- ~ group + s(x, bs = "cr", k = 7)
m <- gam(list(update(part, y ~ .), part), family = ziplss(), data = d, method = "REML",
         knots = list(x = seq(-1, 1, length.out = 7)),
         control = gam.control(epsilon = 1e-10, newton = list(conv.tol = 1e-9)))
p <- predict(m, data.frame(x = c(0, 0.9, -0.5), group = c("a", "b", "c")), se.fit = TRUE)
show <- function(what, x) cat("  ", what, ": ", paste(format(x, digits = 10), collapse = ", "), "\\n", sep = "")
cat("mgcv", as.character(packageVersion("mgcv")), "\\n")
show("log likelihood", as.numeric(logLik(m)))
show("effective degrees of freedom", sum(m$edf))
for (i in 1:2) { show(c("mean", "zero")[i], p$fit[, i]); show("  errors", p$se.fit[, i]) }
"""


def show(what: str, values) -> None:
    print(f"  {what}: {', '.join(f'{value:.10g}' for value in np.atleast_1d(values))}")


def design(frame: pd.DataFrame) -> np.ndarray:
    groups = [frame["group"] == level for level in "bc"]
    return np.column_stack([np.ones(len(frame)), *groups, frame["x"]]).astype(float)


print("statsmodels", statsmodels.__version__)
G = design(POINTS)
for name, kind in (("poisson", ZeroInflatedPoisson), ("nb", ZeroInflatedNegativeBinomialP)):
    frame, y = _book(COUNT[name])
    X = design(frame)
    model = kind(y, X, exog_infl=X)
    start = [-0.4, 0.6, 0.2, -0.7, 0.5, 0.5, -0.4, 0.8, *([0.5] if name == "nb" else [])]
    fit = model.fit(start_params=start, method="bfgs", gtol=1e-9, maxiter=2000, disp=0)
    b = np.asarray(fit.params)
    for _ in range(3):  # Newton steps to the last digit
        b = b - np.linalg.solve(model.hessian(b), model.score(b))
    # statsmodels 0.15.0's analytic cross-part Hessian for ZeroInflatedPoisson is wrong,
    # so compute standard errors from numerical second derivatives of its log-likelihood.
    V = np.linalg.inv(-approx_hess3(b, model.loglike))
    print(f" {name}, largest score {np.abs(model.score(b)).max():.1e}")
    show("log likelihood", model.loglike(b))
    for part, at in (("mean", slice(4, 8)), ("extra_zero", slice(0, 4))):
        show(part, G @ b[at])
        show("  errors", np.sqrt(np.einsum("ij,jk,ik->i", G, V[at, at], G)))
    if name == "nb":  # statsmodels gives 1 / theta
        show("log theta, error", [-np.log(b[8]), np.sqrt(V[8, 8]) / b[8]])

frame, y = _book(COUNT["poisson"], n=1500)
table = frame.assign(y=y).to_csv(index=False, float_format="%.17g")
subprocess.run(["Rscript", "-e", HURDLE], input=table, text=True, check=True)
