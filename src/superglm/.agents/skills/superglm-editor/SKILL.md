---
name: superglm-editor
description: "Open a fitted superglm model in the browser editor (`superglm.editor`), apply requested relativity, curve or grouping edits from Python, record audit notes and hand back the saved model. Open when asked to inspect or edit curves, group levels, apply underwriting adjustments or launch the model editor."
---

# superglm-editor

In the examples below, `df`, `y`, `exposure` and `test`, `y_test`, `exposure_test` are training and held-out policy counts and exposures. Take filenames, column names, levels and factors from the task, not the examples. Before the first call to an unfamiliar method, print its signature with `inspect.signature` (the API documentation files list names only).

## Two jobs and boundaries

- *User wants to inspect or edit in the browser*: launch the editor as a detached process, verify its address from a separate process, and return the full local URL with its token plus the script and start command.
- *User asks for a stated adjustment*: apply it from Python using public `EditorSession` methods, verify the saved file's predictions by value, and return the saved file with its completed audit record.
- Never alter a term nobody asked to touch; never invent a commercial adjustment; never reach into private functions or attributes to work round a limit; never bind the editor beyond `127.0.0.1`; never strip the token or post the URL where others can read it.

## Open the editor

```python
import numpy as np
import superglm as sg
from superglm.editor import edit

terms = [sg.s("DrivAge", k=10), sg.cat("VehBrand"), sg.cat("VehGas"), "LogDensity"]
model = sg.SuperGLM(family="poisson", terms=terms).fit_reml(df, y, offset=np.log(exposure))
train = (df, y, None, np.log(exposure))
valid = (test, y_test, None, np.log(exposure_test))
session = edit(model, train_data=train, validation_data=valid)
widget = session.widget()
address = widget.app_url  # http://127.0.0.1:PORT?token=...
widget.close()
address.split("?")[0].rsplit(":", 1)[0], "token=" in address
```

- Opens any fitted `SuperGLM`, `SuperLSS` (except `DirichletLSS` and `MultinomialLSS`) or `Splice` whose terms do not opt in to `missing=`. Pass data as `(X, y)`, `(X, y, weight)` or `(X, y, weight, offset)` using `None` for omitted slots; models fitted with an offset need that offset here too.
- Give the complete URL including `token=`: without it, the page loads but data calls return 403. Call `widget()` once per session (a second call starts a second server). On a remote notebook such as Databricks, use `session.widget(mode="notebook")` after `pip install "superglm[notebook]"`.
- *The editor lives only as long as its Python process*: an in-turn call dies as soon as your command ends. Save a script that loads the saved model and data, calls `edit(...)` and `widget()`, writes `widget.app_url` to a file, stays alive until a stop marker (`finished`) appears, then calls `session.save_model(...)` and `widget.close()`. Start it as a process of its own — either with the self-detaching `open_editor.py` below (`python open_editor.py`) or on Linux with `setsid nohup python open_editor.py serve </dev/null >editor.log 2>&1 &`.
- *Before handing over the URL*: from a separate process after the launcher exits, verify HTTP 200 on `/state` with the token, and leave both the saved script and the start command with the user so they can reopen it. Browser edits live only in that process until the user clicks **Export** or you create `finished` (which writes `edited.joblib` and shuts down cleanly); killing the process loses edits. Run one editor per folder and check `edited.joblib` timestamps.
- *Mixing Python edits with a browser session*: apply scripted Python edits to the same `session` that serves the page (inside `serve()` before `session.widget()`, or while the session is live, after which the user clicks **Refresh from Python**). Reopening a saved model with `edit(saved, ...)` starts a new session with an empty history.

```python
# open_editor.py
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from superglm.editor import edit

ADDRESS, FINISHED, LOG = Path("address.txt"), Path("finished"), Path("editor.log")


def serve():
    model = joblib.load("frequency.joblib")
    book = pd.read_parquet("book.parquet")
    data = (book, book["ClaimNb"].to_numpy(), None, np.log(book["Exposure"]))
    session = edit(model, train_data=data)
    # Apply scripted Python edits on `session` here so the browser and saved file keep their history.
    widget = session.widget()
    ADDRESS.write_text(widget.app_url, encoding="utf-8")
    while not FINISHED.exists():  # Create this file once the user finishes editing.
        time.sleep(1)
    session.save_model("edited.joblib")  # Persists browser edits and their audit record.
    widget.close()


if sys.argv[1:] == ["serve"]:
    serve()
else:
    for left_over in (ADDRESS, FINISHED):
        left_over.unlink(missing_ok=True)
    with LOG.open("w", encoding="utf-8") as log:
        cmd = [sys.executable, __file__, "serve"]
        editor = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True
        )
    while editor.poll() is None and not (ADDRESS.exists() and ADDRESS.stat().st_size):
        time.sleep(0.2)
    out = ADDRESS if ADDRESS.exists() else LOG
    print(out.read_text(encoding="utf-8"))  # URL, or startup error log.
```

## Edit from Python

Select first, then edit on the log-relativity scale (+10% is `np.log(1.10)`). Editing with nothing selected raises an error rather than changing the whole term. Use the public `EditorSession` methods — `select_levels(term, [...])`, `select_x(term, lo, hi)`, `select_indices(term, [0])`, `shift`, `set_value`, `set_values`, `stage_structural`, `undo`, `redo` and `reset` (see [references/controls.md](references/controls.md)) — rather than private functions or attributes, which can change without notice. For a linear term's single slope, call `select_indices(term, [0]).set_value(term, slope)`. The opened model is never mutated.

```python
session = edit(model, train_data=train)
session.select_levels("VehBrand", ["B3", "B4"]).shift("VehBrand", np.log(1.10))
edited = session.to_model()
row = df.head(1)
for b in ("B2", "B3", "B4"):
    r = edited.predict(row.assign(VehBrand=b))[0] / model.predict(row.assign(VehBrand=b))[0]
    print(b, round(r, 4))
```

- *Saved models hold curves as drawn*: `to_model()`, `save_model()`, **Export**, rating tables, Validation and CV predict with the drawn curves across `SuperGLM`, `SuperLSS`, `Splice` and every curve kind (`cr`, `ps`, `bs`, `ns`, `Polynomial`, `Piecewise`, `OrderedCategorical`, closed curves, jumps and kinks). Untouched values stay identical to the fit, boundary shifts hold past the training range, closed-curve ends and collapsed groups move and reset together, and hand-editing a separated term clears its notice and clamping. Fitted `coef_`, standard errors and EDF stay on the original fit, so score via `predict()`, `predict_parameters()` or exported rating tables; refitting in Python drops hand edits.
- *Part of a smooth curve*: tools act on the chart's grid points (`n_points=200` by default) and run linearly on the link scale between adjacent points (within 0.1%). On integer inputs, start or end `select_x` halfway between two whole numbers — e.g. `select_x("DrivAge", 59.5, 200)` for 60 and over, or `select_x("DrivAge", 18, 24.5)` for 18 to 24 — so the step falls between them with no refit and no shift on other terms (raise `n_points=` in `edit(...)` on wider ranges, or see [references/controls.md](references/controls.md) for a sharp `.jump(...)` at an exact threshold).
- *Grouping levels and structural changes*: queue every `stage_structural(...)` change (grouping levels, reference, knots, shapes, rules) first, then call `refit_pending()` *once* — each refit refits the whole model and moves every other factor again (applying non-default fit arguments, carrying over hand edits on unchanged terms as drawn, and dropping them on restructured terms). Snapshot `session.terms` before refitting, apply structure and refit once before hand edits, then compare every other factor before and after — put unchanged factors back with `set_values` or report the shift.
- *Audit record*: before saving, read `session.editor_history_records()` and give every step a note with `set_step_note`. Restoring other factors with `set_values` adds a step for each — mark those as helper steps that change nothing apart from restoring unchanged terms (separate from the agreed changes), and say so in the report.

```python
session = edit(model, train_data=train)
before = {name: t.copy() for name, t in session.terms.items()}
session.stage_structural("collapse", "VehBrand", {"levels": ["B7", "B8"], "group_label": "B7+B8"})
session.refit_pending()
session.select_levels("VehBrand", ["B3"]).shift("VehBrand", np.log(1.05))
gas_diff = session.terms["VehGas"].edited_log_effect - before["VehGas"].edited_log_effect
for step in session.editor_history_records():
    session.set_step_note(step["id"], "Agreed with underwriting")
session.save_model("edited.joblib")
round(float(np.abs(gas_diff).max()), 4), len(session.editor_history_records())
```

## Check and hand back

Before calling `save_model`, confirm every step in `session.editor_history_records()` (helper steps too) carries a note. After saving, always verify `edited.joblib` by value rather than trusting the editor chart: reload it and compare predictions against the original inside and outside the edited range, across every other factor and on the full book.

```python
import joblib

saved = joblib.load("edited.joblib")
ratio = saved.predict(df) / model.predict(df)
by_brand = df.assign(ratio=ratio).groupby("VehBrand")["ratio"].agg(["min", "max"]).round(3)
print(by_brand.loc[["B1", "B3", "B7"]])
log_exp = np.log(exposure)
total = saved.predict(df, offset=log_exp).sum() / model.predict(df, offset=log_exp).sum()
round(float(total), 4), all(s["note"] for s in session.editor_history_records())
```

| Call | Keeps | Leaves out |
|---|---|---|
| `save_model(path)` | edited model and audit record (use for handover) | - |
| `to_model()` | edited model | audit record |
| `export_structure(path)`, `sg.read_structure(path).apply(new_model, X=)` | groups, references, shapes, unseen-level policies (must be refitted) | hand edits |
| `export_python(path)` | model declaration as Python code | hand edits (noted in file comment) |
| `save(path)`, `EditorSession.load(path, model=)` | curve edits from this session | structural changes |

Prefix terms with their parameter on `SuperLSS` (`"mean:DrivAge"`, `"scale:VehGas"`) and part on `Splice` (`"body.mean:DrivAge"`, `"exceedance:..."`, `"tail.scale:..."`). After editing from Python while a browser is open, the user clicks **Refresh from Python**.

## References

- [references/controls.md](references/controls.md) — open for partial-curve steps, what every editor control does and how to run it from Python.
- [Edit a model in the browser](https://strudeldoodles.github.io/superglm/tutorials/edit-a-model-in-the-browser.html) — full editor walkthrough.
