"""What the editor's Assess tab shows, read from the page, for each kind of model.

Run ``uv run python -m tests.editor.assess_table`` to print one Markdown row per
model: the top bar, the Assess list, the overview cards, the check groups and the
check cards with their value, note and flag, the graphs "+" offers, the cards of
the graphs "+" adds with no input (Exceedance reliability at its middle suggested
threshold, Edit against fit and Calibration by threshold), the two views asked only
when opened (Calibration by threshold, and Edit against fit's By threshold mode),
each report's heading, and where Open in new window is offered. It reads whatever page the head
serves, so on a page without Assess the Assess columns read "—".

The session builders and the ``open_report`` / ``wait_for_report`` /
``assert_report_open`` helpers are shared with the browser suites.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from sklearn.model_selection import KFold

from superglm import Categorical, Spline, SuperGLM, cross_validate
from superglm.editor import EditorSession

MISSING = "—"
REPORTS = ("validation", "cv", "final", "diagnose")
COLUMNS = (
    "top bar",
    "list",
    "cards",
    "check groups",
    "check cards",
    "add",
    "added",
    "threshold views",
    "reports",
    "new window",
)
REPORTS_GROUP = "Reports"
CHECK_PREFIX = "check_"
_STATUS_CHARS = 60
# The evidence states a report settles in; "idle", "loading" and "updating" are on the way.
_SETTLED = ", ".join(
    f'#reportFrame[aria-busy="false"][data-freshness="{status}"]'
    for status in ("current", "stale", "error")
)
_N_TRAIN = 800


@functools.cache
def _poisson_rows() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """1,000 rows of ``age`` and a four-level ``region``, with a count and a 0/1 response."""
    rng = np.random.default_rng(20261127)
    n = 1000
    X = pd.DataFrame(
        {"age": rng.uniform(18.0, 80.0, n), "region": rng.choice(["A", "B", "C", "D"], n)}
    )
    eta = (
        -0.5
        + 0.3 * np.sin(X["age"].to_numpy() / 12.0)
        + 0.25 * (X["region"] == "B").to_numpy()
        - 0.2 * (X["region"] == "D").to_numpy()
    )
    counts = rng.poisson(np.exp(eta)).astype(np.float64)
    claims = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
    return X, counts, claims


def _glm(family: str) -> SuperGLM:
    return SuperGLM(
        family=family,
        selection_penalty=0.0,
        features={"age": Spline(n_knots=6), "region": Categorical(base="first")},
    )


def _glm_cv_session(family: str) -> EditorSession:
    X, counts, claims = _poisson_rows()
    y = counts if family == "poisson" else claims
    X_train, y_train = X.iloc[:_N_TRAIN], y[:_N_TRAIN]
    cv = cross_validate(
        _glm(family),
        X_train,
        y_train,
        cv=KFold(3, shuffle=True, random_state=0),
        fit_mode="fit_reml",
        scoring=("deviance", "gini", "nll"),
        return_estimators=True,
    )
    return EditorSession.from_model(
        _glm(family).fit_reml(X_train, y_train),
        train_data=(X_train, y_train),
        validation_data=(X.iloc[_N_TRAIN:], y[_N_TRAIN:]),
        cv=cv,
    )


def poisson_cv_session() -> EditorSession:
    """A Poisson GLM on 800 rows, its last 200 as validation, and a 3-fold ``cv=``."""
    return _glm_cv_session("poisson")


def binomial_cv_session() -> EditorSession:
    """The same rows and split as ``poisson_cv_session``, fitted as a binomial."""
    return _glm_cv_session("binomial")


def pareto_lss_session() -> EditorSession:
    """A generalized Pareto SuperLSS on its 400 rows, its last 100 as validation, a 3-fold ``cv=``.

    The editor needs the rows the shared fixture's model was fitted on, which are all
    400, so the validation rows are among them: they show the page, not a holdout.
    """
    from tests._lss_editor_fixtures import scalar_family_case

    case = scalar_family_case("GeneralizedParetoLSS")
    X, y = case.X, np.asarray(case.y)
    cv = cross_validate(
        case.model,
        X,
        y,
        cv=KFold(3, shuffle=True, random_state=0),
        fit_mode="fit_reml",
        return_estimators=True,
    )
    return EditorSession.from_model(
        case.model, train_data=(X, y), validation_data=(X.iloc[-100:], y[-100:]), cv=cv
    )


def bare_glm_session() -> EditorSession:
    """The Poisson model opened with no data and no ``cv=``."""
    X, counts, _claims = _poisson_rows()
    return EditorSession.from_model(_glm("poisson").fit_reml(X.iloc[:_N_TRAIN], counts[:_N_TRAIN]))


def mean_cards_session() -> EditorSession:
    """A Gamma SuperLSS on 600 rows read on 1,000 validation rows, its Mean's curve in ``x``
    halved about its mean: the mean cards, Edit against fit included, all have something to
    draw."""
    from superglm import GammaLS, SuperLSS, cat, s

    rng = np.random.default_rng(20261203)
    n = 1600
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), "g": rng.choice(["a", "b", "c"], n)})
    mean = np.exp(1.0 + 0.5 * np.sin(2.0 * np.pi * X["x"].to_numpy()) + 0.2 * (X["g"] == "b"))
    y = rng.gamma(4.0, mean / 4.0)
    family = GammaLS()
    spec = SuperLSS(family, family.mean(s("x", k=6), cat("g")), family.scale(cat("g")))
    lss = spec.fit(X.iloc[:600], y[:600], lambdas={"mean:x#wiggle": 1.0})
    session = EditorSession.from_model(
        lss,
        train_data=(X.iloc[:600], y[:600]),
        validation_data=(X.iloc[600:].reset_index(drop=True), y[600:]),
    )
    curve = session.terms["mean:x"].edited_log_effect
    session.set_values("mean:x", np.arange(curve.size), curve.mean() + 0.5 * (curve - curve.mean()))
    return session


SPLICE_TRAIN = 24_000
SPLICE_VALIDATION = 6_000


@functools.cache
def _splice_rows() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The stage-5 mock-up's generator (``tests._splice_editor_cases.book``) at 30,000 rows: the
    first 24,000 train, the last 6,000 are held out."""
    from tests._splice_editor_cases import book

    return book(SPLICE_TRAIN + SPLICE_VALIDATION)


def splice_splits():
    """The splice session's training rows and its held-out rows, each ``(X, y, counts)``."""
    X, y, counts = _splice_rows()
    held = slice(SPLICE_TRAIN, None)
    train = (X.iloc[:SPLICE_TRAIN], y[:SPLICE_TRAIN], counts[:SPLICE_TRAIN])
    validation = (X.iloc[held].reset_index(drop=True), y[held], counts[held])
    return train, validation


def fit_splice(method: str):
    """A new gamma-body, generalized Pareto tail splice of ``method`` ("split" or "layer") at a
    threshold of 10,000, fitted on the mock-up's 24,000 training rows."""
    from tests._splice_editor_cases import _fit, _splice

    return _fit(_splice(method), *splice_splits()[0])


_fitted_splice = functools.cache(fit_splice)


def splice_session(method: str = "layer", splice=None) -> EditorSession:
    """``splice``, by default ``fit_splice(method)`` fitted once and shared, opened with its 6,000
    held-out rows as validation. A session never changes the splice it opens."""
    from superglm.editor import edit

    train, validation = splice_splits()
    splice = _fitted_splice(method) if splice is None else splice
    return edit(splice, train_data=train, validation_data=validation)


@functools.cache
def fit_gamma_lss():
    """A gamma SuperLSS on the splice session's training rows (every amount, each row weighted
    by its count): the mean on a spline of ``age`` and ``group``, the CV on ``group``."""
    from superglm import GammaLS, SuperLSS, cat, s

    X, y, counts = splice_splits()[0]
    family = GammaLS()
    spec = SuperLSS(
        family, family.mean(s("age", kind="cr", k=8), cat("group")), family.scale(cat("group"))
    )
    return spec.fit_reml(X, y, sample_weight=counts)


def gamma_lss_session() -> EditorSession:
    """``fit_gamma_lss()``, fitted once and shared, opened as ``splice_session`` opens a splice:
    the splice's measurements are read against it."""
    train, validation = splice_splits()
    return EditorSession.from_model(fit_gamma_lss(), train_data=train, validation_data=validation)


def bundle_session(path: str | Path) -> EditorSession:
    """A saved demo bundle ``{model, train, validation, cv}``, opened as the demo server does."""
    import joblib

    saved = joblib.load(path)
    return EditorSession.from_model(
        saved["model"],
        train_data=saved.get("train"),
        validation_data=saved.get("validation"),
        cv=saved.get("cv"),
    )


def _present(root, selector: str) -> bool:
    return root.locator(selector).count() > 0


def open_report(page, name: str) -> None:
    """Open report ``name`` as an analyst would: from the Assess list, else from its tab."""
    if _present(page, "#assessTab"):
        if page.locator("#assessView").is_hidden():
            page.locator("#assessTab").click()
        page.locator(f'#assessList [data-assess-entry="{name}"]').click()
    else:
        page.locator(f'.app-tab[data-view="{name}"]').click()


def wait_for_report(page, name: str) -> None:
    """Wait until report ``name`` is shown and its evidence has settled."""
    page.locator(f'#reportPanel[data-report="{name}"]').wait_for(state="visible")
    page.locator(_SETTLED).wait_for(state="attached")


def assert_report_open(page, name: str) -> None:
    """Assert the Assess tab is selected with ``name`` as its current entry."""
    assert page.locator('#assessTab[aria-selected="true"]').count() == 1
    assert page.locator(f'[data-assess-entry="{name}"][aria-current="true"]').count() == 1


# The text a reader sees: text nodes whose element and ancestors up to ``root`` render a
# box larger than a pixel, unclipped and not hidden. ``innerText`` cannot say this: it keeps
# text that is clipped away (a screen-reader label), and under a hidden ancestor it returns
# text CSS would suppress.
_SHOWN_TEXT = """(root) => {
  const shown = (element) => {
    for (let node = element; node; node = node === root ? null : node.parentElement) {
      const style = getComputedStyle(node);
      const box = node.getBoundingClientRect();
      if (style.display === "none" || style.visibility === "hidden") return false;
      if (box.width <= 1 || box.height <= 1) return false;
      if ((style.clip && style.clip !== "auto") || style.clipPath !== "none") return false;
    }
    return true;
  };
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const parts = [];
  for (let text = walker.nextNode(); text; text = walker.nextNode()) {
    if (text.data.trim() && shown(text.parentElement)) parts.push(text.data);
  }
  return parts.join(" ");
}"""


def _text(locator) -> str:
    """The text ``locator``'s first match shows, or "—" when there is no such element."""
    if locator.count() == 0:
        return MISSING
    return " ".join(locator.first.evaluate(_SHOWN_TEXT).split())


def _label(locator) -> str:
    """The visible name, or the accessible one marked "(icon)" where only an icon shows."""
    shown = _text(locator)
    if shown not in ("", MISSING):
        return shown
    return f"{locator.get_attribute('aria-label') or '?'} (icon)"


def _list_groups(root) -> list[tuple[str, list[str]]] | None:
    """The list as shown: (heading, entries) per group, the Overview under ""; None without a list."""
    if not _present(root, "#assessList"):
        return None
    # A shown heading starts a group, and so does the untitled one that holds Add a graph.
    # Entries and headings the page does not show (display, visibility, ``hidden``, a hidden
    # ancestor: no box) are skipped, and so is a heading that shows no text.
    groups: list[tuple[str, list[str]]] = [("", [])]
    for item in root.locator(
        "#assessList .assess-group-title, #assessList .assess-add, #assessList [data-assess-entry]"
    ).all():
        if not item.is_visible():
            continue
        if "assess-add" in (item.get_attribute("class") or "").split():
            groups.append(("", []))
        elif item.get_attribute("data-assess-entry") is not None:
            groups[-1][1].append(_label(item))
        elif heading := _text(item):
            groups.append((heading, []))
    return [(heading, entries) for heading, entries in groups if heading or entries]


def _join_groups(groups: list[tuple[str, list[str]]]) -> str:
    """ "Overview; **Reports**: Validation, Cross-validation"."""
    return "; ".join(
        ((f"**{heading}**: " if heading else "") + ", ".join(entries)).strip()
        for heading, entries in groups
    )


def _read_list(groups: list[tuple[str, list[str]]] | None) -> str:
    return MISSING if groups is None else _join_groups(groups)


def _read_check_groups(groups: list[tuple[str, list[str]]] | None) -> str:
    """The shown groups after Reports, "None" when the list shows no check."""
    if groups is None:
        return MISSING
    checks = [
        (heading, entries) for heading, entries in groups if heading not in ("", REPORTS_GROUP)
    ]
    return _join_groups(checks) if checks else "None"


_CARDS_TIMEOUT_MS = 5000


def _show_overview(root) -> None:
    if root.locator("#assessView").is_hidden():
        root.locator("#assessTab").click()
    if _present(root, '[data-assess-entry="assess"]'):
        root.locator('[data-assess-entry="assess"]').click()
    # Shown, not "visible": an overview with nothing in it yet has no box.
    root.locator("#assessView:not([hidden]) #assessOverview:not([hidden])").wait_for(
        state="attached"
    )


def _settled_cards(root):
    """The overview's cards once none is still loading, or None when it shows none."""
    if not _present(root, "#assessCards"):
        return None
    cards = root.locator("#assessCards [data-card]")
    try:
        cards.first.wait_for(state="visible", timeout=_CARDS_TIMEOUT_MS)
    except PlaywrightTimeoutError:
        return None
    # Cards carry their evidence state once they have one; wait out the loading ones. A card
    # asked only when its view is opened stays idle here by design.
    root.locator(
        ", ".join(
            f'#assessCards [data-card]:not([data-asked="on-open"])[data-freshness="{status}"]'
            for status in ("idle", "loading", "updating")
        )
    ).first.wait_for(state="detached")
    return cards.all()


def _is_check(card) -> bool:
    return (card.get_attribute("data-card") or "").startswith(CHECK_PREFIX)


def _read_cards(cards) -> str:
    """The report cards: "**title**: value / note"."""
    if cards is None:
        return MISSING
    read = []
    for card in cards:
        if _is_check(card):
            continue
        title = _text(card.locator(".assess-card-title"))
        value = _text(card.locator(".assess-card-value"))
        note = _text(card.locator(".assess-card-note"))
        read.append(f"**{title}**: {value} / {note}")
    return "; ".join(read)


def _read_check_cards(cards) -> str:
    """The check cards: "**title**: value / note / flagged or calm", "None" when there are none."""
    if cards is None:
        return MISSING
    read = []
    for card in cards:
        if not _is_check(card):
            continue
        title = _text(card.locator(".assess-card-title"))
        value = _text(card.locator(".assess-card-value"))
        note = _text(card.locator(".assess-card-note"))
        flag = "flagged" if card.get_attribute("data-flagged") == "true" else "calm"
        read.append(f"**{title}**: {value} / {note} / {flag}")
    return "; ".join(read) or "None"


def _read_add(root) -> str:
    """The choice "+" opens: each graph and its status, "None" with no "+", closed again."""
    if not _present(root, "#assessOverview"):
        return MISSING
    plus = root.locator("#assessCards [data-plus]")
    if plus.count() == 0:
        return "None"
    plus.click()
    picker = root.locator("#graphPicker")
    picker.wait_for(state="visible")
    rows = [
        f"{_text(row.locator('.graph-name'))}: {_text(row.locator('.graph-status'))}"
        for row in picker.locator(".graph-row").all()
    ]
    picker.locator('[data-picker="close"]').click()
    picker.wait_for(state="hidden")
    return "; ".join(rows)


#: The graphs "+" adds with no input of the model's, in the order they are added.
ADDED_KINDS = ("check_exceedance", "check_compare", "check_threshold_calibration")
#: The card asked only when its view is opened, and the graph whose By threshold mode is.
THRESHOLD_CARD = "check_threshold_calibration:"
COMPARE_CARD = "check_compare:"
# A large view done reading: its answer, an earlier one, or a failure.
_VIEW_SETTLED = ", ".join(
    f'#checkFrame[aria-busy="false"][data-freshness="{status}"]'
    for status in ("current", "stale", "error")
)


def _add_without_inputs(picker, kind: str) -> bool:
    """Add ``kind`` from the open choice: Exceedance reliability at its middle suggestion, Edit
    against fit as it is. False when the choice does not offer it or suggests no threshold."""
    row = picker.locator(f'[data-pick-kind="{kind}"]')
    if row.count() == 0 or row.get_attribute("aria-disabled") == "true":
        return False
    row.click()
    if kind != "check_exceedance":
        return True
    chips = picker.locator(".graph-suggestion")
    if chips.count() == 0:
        picker.locator('[data-picker="back"]').click()
        return False
    chips.nth(chips.count() // 2).click()
    picker.locator('[data-picker="add"]').click()
    return True


def _read_added(root) -> str:
    """The cards of the graphs "+" adds with no input, added and read once they settle, as
    "**title**: value / note / flagged or calm"; "None" with no "+" or nothing added."""
    if not _present(root, "#assessOverview"):
        return MISSING
    plus = root.locator("#assessCards [data-plus]")
    if plus.count() == 0:
        return "None"
    plus.click()
    picker = root.locator("#graphPicker")
    picker.wait_for(state="visible")
    added = [kind for kind in ADDED_KINDS if _add_without_inputs(picker, kind)]
    picker.locator('[data-picker="close"]').click()
    picker.wait_for(state="hidden")
    cards = _settled_cards(root) or []
    read = [
        card for card in cards if (card.get_attribute("data-card") or "").split(":", 1)[0] in added
    ]
    return _read_check_cards(read) if read else "None"


def _open_entry(root, key: str) -> None:
    root.locator(f'#assessRows [data-assess-entry="{key}"]').click()
    root.locator(f'#checkPanel[data-report="{key}"]').wait_for(state="visible")
    root.locator(_VIEW_SETTLED).wait_for(state="attached")


def _read_threshold_views(root) -> str:
    """The two views asked only when opened, as their reader sees them once read: Calibration
    by threshold's card after its view is opened, "**title**: value / note / flagged or calm",
    then Edit against fit's By threshold line, or the line saying why it has none. "None" when
    neither graph was added; the overview is shown again afterwards."""
    if not _present(root, "#assessOverview"):
        return MISSING
    read = []
    if _present(root, f'#assessRows [data-assess-entry="{THRESHOLD_CARD}"]'):
        _open_entry(root, THRESHOLD_CARD)
        _show_overview(root)
        cards = root.locator(f'#assessCards [data-card="{THRESHOLD_CARD}"]').all()
        read.append(_read_check_cards(cards))
    if _present(root, f'#assessRows [data-assess-entry="{COMPARE_CARD}"]'):
        _open_entry(root, COMPARE_CARD)
        mode = root.locator('#checkMeanControls button[data-mode="threshold"]')
        if mode.count():
            mode.click()
            root.locator(
                '#checkMeanControls button[data-mode="threshold"][aria-pressed="true"]'
            ).wait_for()
            root.locator(_VIEW_SETTLED).wait_for(state="attached")
            line = _text(root.locator("#checkNotes .check-score"))
            if line == MISSING:
                line = _text(root.locator("#checkFrame"))
            root.locator('#checkMeanControls button[data-mode="mean"]').click()
        else:
            # No mode to choose: the line saying why, or the view's own refusal.
            line = _text(root.locator("#checkMeanControls .check-mode-note"))
            if line == MISSING:
                line = _text(root.locator("#checkFrame"))
        read.append(f"**By threshold**: {line}")
        _show_overview(root)
    return "; ".join(read) or "None"


def _window_button_shown(root) -> bool:
    return root.locator("[data-assess-window]:visible").count() > 0


def read_page(page_or_frame) -> dict[str, str]:
    """What the page shows, column by column, read from its DOM alone.

    Works on a Playwright page or a frame locator (the notebook cell). It opens
    each report through ``open_report``; a missing element reads "—".
    """
    root = page_or_frame
    tabs = root.locator(".app-tabs .app-tab:visible").all()
    top_bar = " · ".join(_label(tab) for tab in tabs) or MISSING
    if _present(root, "#assessTab"):
        # The list and cards are read as shown, so open the overview first.
        _show_overview(root)
    groups = _list_groups(root)
    shown_cards = _settled_cards(root)
    read = {
        "list": _read_list(groups),
        "cards": _read_cards(shown_cards),
        "check groups": _read_check_groups(groups),
        "check cards": _read_check_cards(shown_cards),
        "add": _read_add(root),
    }
    read["added"] = _read_added(root)
    read["threshold views"] = _read_threshold_views(root)
    has_window_button = _present(root, "[data-assess-window]")
    window_shown = []
    if has_window_button and _present(root, "#assessOverview"):
        window_shown.append(("overview", _window_button_shown(root)))
    reports = []
    for name in REPORTS:
        open_report(root, name)
        wait_for_report(root, name)
        title = _text(root.locator("#reportTitle"))
        status = _text(root.locator("#reportStatus"))[:_STATUS_CHARS]
        reports.append(f"{title}: {status}" if status else title)
        if has_window_button:
            window_shown.append((name, _window_button_shown(root)))
    return {
        "top bar": top_bar,
        **read,
        "reports": " | ".join(reports),
        "new window": _window_column(has_window_button, window_shown),
    }


def _window_column(has_button: bool, shown: list[tuple[str, bool]]) -> str:
    if not has_button:
        return MISSING
    where = [name for name, visible in shown if visible]
    if not where:
        return "Not offered"
    if len(where) == len(shown):
        return "Shown on " + ", ".join(where)
    return (
        "Shown on "
        + ", ".join(where)
        + "; not on "
        + ", ".join(name for name, visible in shown if not visible)
    )


def _read_served(browser, session: EditorSession, viewport: dict[str, int]) -> dict[str, str]:
    with ExitStack() as resources:
        widget = session.widget()
        resources.callback(widget.close)
        page = browser.new_page(viewport=viewport)
        resources.callback(page.close)
        page.goto(f"{widget.app_url}&test=1", wait_until="domcontentloaded")
        page.locator("#chart path.edited").first.wait_for()
        return read_page(page)


def _read_notebook(browser) -> dict[str, str] | str:
    if importlib.util.find_spec("anywidget") is None:
        return "anywidget is not installed, so notebook mode was not read"
    import pytest
    from tests.editor.test_editor_notebook_browser import _notebook_editor

    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        _notebook_editor(browser, poisson_cv_session(), monkeypatch) as (_page, frame, _w, _v),
    ):
        return read_page(frame)


_WIDE = {"width": 1278, "height": 860}


def _rows(bundles: list[str]):
    """(model, how to read it) for every row of the table, in order."""
    for builder, book in (
        (poisson_cv_session, "Poisson GLM, validation, 3-fold `cv=` (fit_reml)"),
        (binomial_cv_session, "Binomial GLM, validation, 3-fold `cv=` (fit_reml)"),
        (pareto_lss_session, "Generalized Pareto SuperLSS, validation, 3-fold `cv=`"),
        (bare_glm_session, "Poisson GLM opened with no data and no `cv=`"),
    ):
        yield book, functools.partial(_read_served, session=builder(), viewport=_WIDE)
    yield "Notebook mode, the Poisson model", _read_notebook
    for width in (1180, 1000):
        yield (
            f"Poisson model, window {width} × 720",
            functools.partial(
                _read_served,
                session=poisson_cv_session(),
                viewport={"width": width, "height": 720},
            ),
        )
    for path in bundles:
        yield (
            f"Bundle `{Path(path).name}`",
            functools.partial(_read_served, session=bundle_session(path), viewport=_WIDE),
        )


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _table(rows: list[tuple[str, dict[str, str] | str]]) -> str:
    header = [
        "Model",
        "Top bar",
        "Assess list",
        "Overview cards",
        "Check groups",
        "Check cards: value / note / flag",
        "Add a graph",
        "Added cards: value / note / flag",
        "Threshold views, once opened",
        "Each report",
        "New window",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for book, read in rows:
        if isinstance(read, str):
            cells = [read] + [MISSING] * (len(COLUMNS) - 1)
        else:
            cells = [read[column] for column in COLUMNS]
        lines.append("| " + " | ".join(_cell(cell) for cell in [book, *cells]) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bundle",
        action="append",
        default=[],
        metavar="PATH",
        help="a saved {model, train, validation, cv} joblib bundle; adds a row (repeatable)",
    )
    parser.add_argument("--out", metavar="PATH", help="also write the table here as Markdown")
    args = parser.parse_args(argv)

    from playwright.sync_api import sync_playwright

    rows = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            for book, read in _rows(args.bundle):
                rows.append((book, read(browser)))
        finally:
            browser.close()
    table = _table(rows)
    print(table, end="")
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
