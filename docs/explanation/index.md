# Explanation

Why the package works the way it does: the estimators behind `fit_reml`,
what sample weights mean, why families that nest in richer ones keep their own
class, how random effects and factor smooths borrow strength across groups
(including actuarial credibility), and what interaction screening can and cannot
detect.

```{toctree}
:maxdepth: 1

which-chart-answers-which-question
how-reml-chooses-smoothness
families-and-weights
nested-distributional-families
credibility-as-smoothing
what-screening-does
solvers-and-internals
```
