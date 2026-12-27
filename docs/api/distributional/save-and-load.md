# Save and load

Save a fitted {py:class}`~superglm.SuperLSS` with joblib and load it back with
joblib:

```python
import joblib

joblib.dump(model, "severity.joblib")
restored = joblib.load("severity.joblib")
```

A restored model predicts exactly what the saved one predicted. It carries no
training frame, so the reading methods need `X_train=`.

The file holds row-level fit state, one entry per training row. With the
default `retain_rows=True`, that includes the response, the likelihood weights,
the offsets, and the fitted and null linear predictors and parameters (including
those kept for the smoothing history's plateau checks). Under every setting, the
file keeps each predictor's offsets and compiled design — each row's level code
or bin index, plus the basis values of any curve fitted without
`discrete=True` — which `summary()` reads.
Treat the file as you treat the training data. Fitting with `retain_rows=False`
omits the first group; no option omits the second.

Load files only from sources you trust: joblib files are pickles, and a hostile
pickle can run code.

`SuperLSS.to_bytes()` and `SuperLSS.from_bytes()` were removed; both raise an
`AttributeError` that says so. To convert a file that `to_bytes()` wrote, open
it with superglm 0.41 (`SuperLSS.from_bytes(...)`) and save the model again
with `joblib.dump`.
