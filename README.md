<p align="center">
  <img src="https://raw.githubusercontent.com/StrudelDoodleS/superglm/master/docs/images/logo.png" alt="SuperGLM" width="300">
</p>

[![CI](https://github.com/StrudelDoodleS/superglm/actions/workflows/ci.yml/badge.svg)](https://github.com/StrudelDoodleS/superglm/actions/workflows/ci.yml)
[![codecov](https://codecov.io/github/StrudelDoodleS/superglm/graph/badge.svg?token=2HO71TA2ZY)](https://codecov.io/github/StrudelDoodleS/superglm)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](https://github.com/StrudelDoodleS/superglm/actions/workflows/ci.yml)

Generalised additive models (`SuperGLM`) and distributional models
(`SuperLSS`) in Python, where every parameter of a response distribution gets
its own additive formula.

- **Smoothness selection:** unbinned REML, binned REML for large datasets,
  REML for rows that share noise (`cluster="week"`) and overlapping responses
  (`horizon=21`), held-out neighbourhood cross-validation (`fit_ncv`), and
  fixed-penalty sparse selection (`fit`, `fit_path`).
- **Terms and shape constraints:** cubic, P-, natural and periodic splines,
  tensor and varying-slope interactions, random effects, factor smooths, and
  fit-time shape constraints (monotonicity, curvature, flat stretches, caps on
  term effects, point anchors and slope limits).
- **Families:** Gaussian, Poisson, negative binomial, Gamma, Tweedie and
  binomial in `SuperGLM`; location–scale–shape, heavy-tailed (generalised
  Pareto, Lomax, log-logistic), zero-inflated (`ZIP`, `ZINB`, `ZIT`), `Hurdle`,
  spliced body-and-tail (`Splice`), multinomial and Dirichlet in `SuperLSS`,
  with censoring and truncation on supported laws.
- **Review and production:** a built-in browser editor, prediction intervals
  and term contributions, pandas and Polars input support, scikit-learn
  wrappers, and self-contained fitted estimators.

Built for general statistical modelling, with dedicated support for insurance
pricing (exposure offsets, credibility summaries, tail diagnostics and
rating-table export).

## Install

```bash
pip install superglm
```

Interactive Plotly charts are optional: `pip install "superglm[plotting]"`.
The browser model editor is included.
Agent skills for Claude Code, Codex and Cursor ship inside the package — see [Work with a coding agent](https://strudeldoodles.github.io/superglm/how-to/work-with-a-coding-agent.html).

## Fit a model

```python
import superglm as sg

model = sg.SuperGLM(
    family="gaussian",
    terms=[
        sg.s("temperature", k=12),
        sg.s("hour", k=12, period=24),
        sg.cat("day_type"),
        sg.re("region"),
    ],
)
model.fit_reml(df, y)
print(model.summary())
```

Here `df` is a pandas or Polars DataFrame of hourly electricity readings with
columns `temperature`, `hour` (0 to 24), `day_type` and `region`, and `y` is
demand in megawatts; `model.predict(df)` returns expected demand per row.

REML chooses the smoothness of each spline and the random-effect variance
automatically. Shape constraints such as monotonicity, curvature and slope
limits are enforced inside the fit. `SuperLSS` extends the same syntax to every
parameter of a distribution — location, scale, shape, zero mass or class
probabilities.

## Documentation

- [Get started](https://strudeldoodles.github.io/superglm/get-started/index.html)
- [Tutorials](https://strudeldoodles.github.io/superglm/tutorials/index.html)
- [How-to guides](https://strudeldoodles.github.io/superglm/how-to/index.html)
- [Explanation](https://strudeldoodles.github.io/superglm/explanation/index.html)
- [API reference](https://strudeldoodles.github.io/superglm/api/index.html)
- [Governance](https://strudeldoodles.github.io/superglm/governance/index.html)

## Licence

MIT. Free for everyone, commercial use included.
