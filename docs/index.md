---
html_theme.sidebar_secondary.remove: true
---

```{rst-class} sg-visually-hidden
```

# superglm

```{raw} html
<div class="sg-hero">
  <div class="sg-hero__logo"><img src="_static/logo.png" alt="superglm"></div>
  <div class="sg-hero__copy">
    <div class="sg-hero__title">Super GLM</div>
    <p>Generalised additive and distributional models in Python, with smoothness chosen by REML, fit-time shape constraints, random effects, an interactive editor, and built-in support for insurance pricing.</p>
    <a class="sg-btn" href="get-started/index.html">Get started</a>
    <a class="sg-btn sg-btn--ghost" href="tutorials/index.html">Tutorials</a>
    <span class="sg-hero__meta">MIT licensed · free for everyone · built on NumPy, SciPy and pandas</span>
  </div>
</div>
```

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} Get started
:link: get-started/index
:link-type: doc

Install, then the quick start: which fit to call, and how to read the summary it prints.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

Executed notebooks you can open in Colab: start with a distributional model, edit a fit in the browser, or work through full examples including French motor insurance.
:::

:::{grid-item-card} How-to guides
:link: how-to/index
:link-type: doc

One goal per page: choosing a fit path, features and levels, constraints, screening, validation, deployment.
:::

:::{grid-item-card} Explanation
:link: explanation/index
:link-type: doc

Why REML chooses smoothness, what sample weights mean, random effects and factor smooths, and what interaction screening can and cannot detect.
:::

::::

```{rst-class} sg-section-title
```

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

Why the fitted curves look the way they do: [How REML chooses smoothness](explanation/how-reml-chooses-smoothness.md).

The [API reference](api/index.md) documents every public name. The
[governance section](governance/index.md) is for model-risk reviewers.

```{toctree}
:hidden:

get-started/index
tutorials/index
how-to/index
explanation/index
api/index
governance/index
development/index
```
