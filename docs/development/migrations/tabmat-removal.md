# Migration: removal of the `tabmat` dependency

*Ships after 0.45.0.*

`superglm` no longer depends on `tabmat` at runtime and has retired its
internal `tabmat` execution paths. All ordinary, spline, categorical and
interaction designs now assemble weighted Gram matrices and matrix-vector
products through `superglm`'s own grouped block algebra and compiled kernels.

## 1. Runtime dependency and solver routes

### What changed

- `tabmat` is removed from `[project.dependencies]` in `pyproject.toml`. It
  remains only as a transitive dependency of `glum` in the optional `bench`
  extra.
- Exact non-discretised spline-only designs (`discrete=False` with only
  `Spline` or `Numeric` terms) and `Piecewise` (`SparseGroupMatrix`) paired
  with a high-cardinality `Categorical` or `RandomEffect` (>100 retained
  levels) now use grouped block assembly instead of the retired `tabmat`
  routes. The benchmark book workloads and pure dense + high-cardinality
  categorical designs were already handled by `superglm`'s own kernels with
  zero `tabmat` kernel calls.
- `SuperGLM.design_summary()` no longer includes the
  `ordinary_tabmat_partition` column and reports `"grouped-block-assembly"` in
  `route_reason` for ordinary dense, categorical and sparse blocks.

## 2. Saved models from 0.45 and earlier

### Who is affected

- **Not affected**: models saved with `retain_fit_state=False`, all `SuperLSS`
  models, models containing a spline term saved on `0.45.0` (whose holders were
  cleared before save), and models whose `Categorical` and `RandomEffect`
  features each had at most 100 retained levels. These keep loading with plain
  `pickle.load` and `joblib.load` without `tabmat` installed;
  `DesignMatrix.__setstate__` drops the retired attributes on load.
- **Affected**: `SuperGLM` models pickled on `0.45.0` or earlier that contained
  a `Categorical` or `RandomEffect` term with more than 100 retained levels
  alongside another non-categorical term and no spline (for `RandomEffect`,
  when fitted on the `direct_solve="gram"` path), and any bare `DesignMatrix`
  pickled with a built `tabmat` holder. Those fits eagerly built a
  `tabmat.split_matrix.SplitMatrix` inside `DesignMatrix._tabmat_holder`, which
  Python's `pickle` resolves before `DesignMatrix.__setstate__` runs. Loading
  such a file in an environment without `tabmat` raises
  `ModuleNotFoundError: No module named 'tabmat'`.

### Migrating an affected saved model

Choose either path once, then re-save the loaded model. `DesignMatrix.__setstate__`
discards every legacy `tabmat` field on load, so the re-saved file loads
without `tabmat`.

**Option 1 — works for both `pickle` and `joblib`:** install `tabmat` once
(`pip install tabmat` or `uv pip install tabmat`), load the model normally, and
re-save it:

```python
import joblib

model = joblib.load("old_model.joblib")
joblib.dump(model, "migrated_model.joblib")
```

**Option 2 — standard `pickle` files without installing `tabmat`:** load once
with a custom `pickle.Unpickler` that maps retired `tabmat` classes to an inert
placeholder, which `DesignMatrix.__setstate__` immediately discards, then
re-save:

```python
import pickle
from pathlib import Path


class _RetiredTabmatPlaceholder:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        pass


class _Pre046Unpickler(pickle.Unpickler):
    _RETIRED = (
        "tabmat",
        "superglm._group_matrix._group_matrix_tabmat",
        "superglm._group_matrix._group_matrix_bin_space",
    )

    def find_class(self, module, name):
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in self._RETIRED):
            return _RetiredTabmatPlaceholder
        return super().find_class(module, name)


with Path("old_model.pkl").open("rb") as handle:
    model = _Pre046Unpickler(handle).load()

with Path("migrated_model.pkl").open("wb") as handle:
    pickle.dump(model, handle)
```
