"""The Explain tab of a model with a pair, driven from the browser and read against Python."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import cache

import numpy as np
import pandas as pd
import pytest
from tests.editor.conftest import _open_session_page

import superglm as sg
from superglm.editor import edit
from superglm.editor.explain import risk_row

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

# The waterfall as [name, detail, figure] rows, read from its texts from top to bottom.
_BARS = """() => [...document.querySelectorAll('#riskPanel .risk-step-bar title')].map(t => t.textContent)"""
_ENDS = """() => [...document.querySelectorAll('#riskPanel .risk-step.is-end')].map(t => t.textContent)"""
_TABLE = """() => Object.fromEntries([...document.querySelectorAll('#riskPanel .risk-table tbody tr')]
    .map(row => [row.querySelector('th').textContent, [...row.querySelectorAll('td')].map(c => c.textContent)]))"""
_LAID_OUT = """() => {
    const view = document.querySelector('#riskView'), svg = document.querySelector('#riskPanel .risk-plots');
    const frame = svg.getBoundingClientRect(), host = svg.parentElement.getBoundingClientRect();
    const texts = [...svg.querySelectorAll('text')].map(node => [node.textContent, node.getBoundingClientRect()]);
    const apart = (a, b) => a.right <= b.left + 0.5 || b.right <= a.left + 0.5 || a.bottom <= b.top + 3 || b.bottom <= a.top + 3;
    return {
        wider: [document.documentElement.scrollWidth - innerWidth, view.scrollWidth - view.clientWidth],
        cut: texts.filter(([, r]) => r.left < frame.left - 1 || r.right > frame.right + 1 || r.bottom > host.bottom + 1).map(([t]) => t),
        over: texts.flatMap(([t, a], i) => texts.slice(i + 1).filter(([, b]) => !apart(a, b)).map(([u]) => [t, u])),
    };
}"""


@cache
def _model(kind):
    rng = np.random.default_rng(20270102)
    X = pd.DataFrame(
        {
            "hour": rng.integers(0, 24, 500).astype(float),
            "kind_of_day": rng.choice(["working day", "day off"], 500, p=[0.7, 0.3]),
            "wind": rng.uniform(0.0, 40.0, 500).round(1),
        }
    )
    sign = np.where(X.kind_of_day == "day off", -0.8, 0.8)
    mean = np.exp(4.0 + np.sin(X.hour / 4.0) * sign - 0.01 * X.wind)
    hour, day = sg.s("hour", k=6), sg.cat("kind_of_day")
    terms = [hour, day, sg.term("wind", sg.Numeric()), sg.interaction(hour, day)]
    if kind == "lss":
        y = rng.gamma(8.0, mean / 8.0)
        model = sg.SuperLSS(sg.GammaLS(), mean=terms, scale=[hour]).fit(X, y, lambdas=1.0)
    else:
        y = rng.poisson(mean).astype(float)
        model = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0)
        model.fit(X, y)
    return model, X, y


LONG = "MEASUREMENTS_WITH_LONG_NAMES_FOR_EACH_WORKING_WEEK"
AREA = "Municipal division of the greater urban area "


@cache
def _wide():
    """Eight inputs, one with a long name in capitals and one with long levels that start alike."""
    rng = np.random.default_rng(20270103)
    X = pd.DataFrame({name: rng.uniform(0.0, 100.0, 500) for name in (LONG, *"bcdefg")})
    X["district"] = rng.choice([f"{AREA}{j}" for j in range(12)], 500)
    y = rng.poisson(np.exp(1.0 + X.iloc[:, :7].sum(axis=1) / 350.0)).astype(float)
    numbers = [sg.term(name, sg.Numeric()) for name in "bcdefg"]
    terms = [sg.s(LONG, k=5), *numbers, sg.cat("district")]
    return sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0).fit(X, y), X, y


@cache
def _codes():
    """Three five-digit codes read as levels, which four figures do not tell apart."""
    rng = np.random.default_rng(20270104)
    X = pd.DataFrame({"code": np.resize([10001, 10002, 10003, 10001], 400)})
    y = rng.poisson(1.0 + 10.0 * (X.code == 10002)).astype(float)
    model = sg.SuperGLM(family="poisson", terms=[sg.cat("code")], selection_penalty=0.0)
    return model.fit(X, y), X, y


@contextmanager
def _explain(browser, kind="glm", viewport=None, **open_with):
    model, X, y = {"wide": _wide, "codes": _codes}.get(kind, lambda: _model(kind))()
    session = edit(model, train_data=(X, y))
    if level := open_with.get("raised"):
        session.select_levels("district", [level])
        session.shift("district", 0.3)
    first = next(iter(session.terms))
    with ExitStack() as resources:
        page = _open_session_page(
            resources,
            browser,
            session,
            viewport=viewport or {"width": 1440, "height": 900},
            prepare=open_with.get("prepare"),
            first_term=first,
            selected_term=first,
        )
        page.get_by_role("tab", name="Explain", exact=True).click()
        page.locator("#riskPanel .risk-table tbody tr").first.wait_for()
        yield page, session, model, model.reference_row(X)


def _box(page, risk, column):
    return page.locator(f'#riskPanel [data-risk="{risk}"][data-column="{column}"]')


def _set(page, risk, column, value):
    """Give a risk a value and wait for the answer that holds it."""
    with page.expect_response(lambda reply: reply.url.endswith("/risk")):
        box = _box(page, risk, column)
        if isinstance(value, str):
            box.select_option(value)
        else:
            box.fill(str(value))
            box.press("Enter")
    page.wait_for_function("() => document.querySelector('#riskPanel').ariaBusy === 'false'")
    page.evaluate(
        "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )


def _copy(page):
    page.locator('#riskPanel [data-risk="a"][data-risk-action="copy"]').click()
    page.locator('#riskPanel tr[data-risk-row="b"].is-selected').wait_for()


def _figure(value):
    """A figure to three digits, as the page writes one under a thousand."""
    return f"{float(f'{value:.3g}'):g}"


def _numbers(bars):
    return {bar.split(" (")[0]: float(bar.rsplit("×", 1)[1]) for bar in bars}


def _effects(model, row, start):
    table = model.explain(row, reference=start).table()
    table = table[(table["move"] != 0.0) | (table["from"] != table["to"])]
    return list(table["input"]), list(table["effect"])


def test_a_superglm_explains_a_row_the_user_picks_with_python_s_own_figures(chromium_browser):
    with _explain(chromium_browser) as (page, _session, model, reference):
        assert page.evaluate(_BARS) == []
        assert page.locator("#riskPanel .risk-startbar").is_hidden()
        _set(page, "a", "hour", 17)
        _copy(page)
        _set(page, "b", "hour", 5)
        _set(page, "b", "kind_of_day", "day off")
        _set(page, "b", "wind", 7)
        a = reference.assign(hour=17.0)
        b = reference.assign(hour=5.0, kind_of_day="day off", wind=7.0)

        # Started from the first row, as it opens.
        names, effects = _effects(model, b, a)
        drawn = _numbers(page.evaluate(_BARS))
        assert list(drawn) == names and "hour × kind_of_day" in names
        assert list(drawn.values()) == pytest.approx(effects, rel=6e-3)
        means = [_figure(mean) for mean in (model.predict(a)[0], model.predict(b)[0])]
        assert page.evaluate(_ENDS) == ["A", means[0], "B", means[1]]
        table = page.evaluate(_TABLE)
        for label, row in (("A", a), ("B", b)):
            mean, low, high = model.mean_interval(row).iloc[0]
            assert table[label] == [_figure(mean), f"{_figure(low)} to {_figure(high)}"]

        # The switch starts from the reference row, and asks the server for nothing.
        asked = []
        page.on("request", lambda request: asked.append(request.url))
        page.locator('#riskPanel button[data-start="reference"]').click()
        page.wait_for_function(f"() => ({_ENDS})()[0] === 'Reference'")
        names, effects = _effects(model, b, reference)
        drawn = _numbers(page.evaluate(_BARS))
        assert list(drawn) == names
        assert list(drawn.values()) == pytest.approx(effects, rel=6e-3)
        assert [url for url in asked if url.endswith("/risk")] == []


def test_typing_keeps_the_focus_while_an_answer_is_awaited_and_a_late_one_is_dropped(
    chromium_browser,
):
    with _explain(chromium_browser) as (page, _session, model, reference):
        held = []
        page.route("**/risk", lambda route: held.append(route))
        box = _box(page, "a", "hour")
        box.fill("3")
        box.dispatch_event("change")
        box.fill("9")
        box.dispatch_event("change")
        page.wait_for_timeout(100)
        assert len(held) == 2
        assert box.evaluate("node => node === document.activeElement") and box.input_value() == "9"
        # The newer answer comes first, and the older one changes nothing after it.
        mean = _figure(model.predict(reference.assign(hour=9.0))[0])
        for route in reversed(held):
            with page.expect_response(lambda reply: reply.url.endswith("/risk")):
                route.continue_()
            page.wait_for_function(f"mean => ({_ENDS})()[3] === mean", arg=mean)
        page.wait_for_timeout(100)
        assert page.evaluate(_ENDS)[3] == mean
        assert box.evaluate("node => node === document.activeElement")


def test_a_random_training_row_never_replaces_a_newer_edit(chromium_browser):
    with _explain(chromium_browser) as (page, session, model, reference):
        rows = (risk_row(session, index) for index in range(50))
        drawn = next(row for row in rows if row["values"]["hour"] == 3.0)
        held = []
        page.route("**/risk_row", lambda route: held.append(route))
        with page.expect_request("**/risk_row"):
            page.locator('#riskPanel [data-risk="a"][data-risk-action="book"]').click()
        _set(page, "a", "hour", 17)
        mean = _figure(model.predict(reference.assign(hour=17.0))[0])
        assert page.evaluate(_TABLE)["A"][0] == mean
        with page.expect_response("**/risk_row"):
            held[0].fulfill(json=drawn)
        page.wait_for_timeout(300)
        assert page.evaluate(_TABLE)["A"][0] == mean


@pytest.mark.parametrize("width", [639, 900, 1278, 1440])
def test_long_names_keep_a_superlss_s_steps_inside_the_page(chromium_browser, width):
    rng = np.random.default_rng(20270106)
    X = pd.DataFrame({LONG: rng.uniform(0.0, 100.0, 300)})
    terms = [sg.term(LONG, sg.Numeric())]
    y = rng.gamma(4.0, np.exp(1.0 + X[LONG] / 80.0) / 4.0)
    model = sg.SuperLSS(sg.GammaLS(), mean=terms, scale=terms).fit(X, y)
    with ExitStack() as resources:
        session, key = edit(model, train_data=(X, y)), f"mean:{LONG}"
        page = _open_session_page(
            resources,
            chromium_browser,
            session,
            viewport={"width": width, "height": 900},
            prepare=None,
            first_term=key,
            selected_term=key,
        )
        page.get_by_role("tab", name="Explain", exact=True).click()
        page.locator("#riskPanel .risk-table tbody tr").first.wait_for()
        _set(page, "a", LONG, 80)
        beyond = page.locator("#riskPanel .risk-drivers-table").evaluate(
            "t => t.getBoundingClientRect().right - t.parentElement.getBoundingClientRect().right"
        )
        assert beyond <= 1


def test_a_curve_edited_by_hand_reads_as_held_beside_what_it_was(chromium_browser):
    with _explain(chromium_browser) as (page, session, model, reference):
        size = session.terms["hour"].size
        session.select_indices("hour", list(range(size // 2, size)))
        session.shift("hour", 0.5)
        _set(page, "a", "hour", 17)
        (bar,) = [bar for bar in page.evaluate(_BARS) if bar.startswith("hour (")]
        assert "· held: edited by hand)" in bar
        edited = session.to_model()
        row = reference.assign(hour=17.0)
        assert _numbers([bar])["hour"] == pytest.approx(
            edited.explain(row, reference=reference).table().set_index("input")["effect"]["hour"],
            rel=6e-3,
        )
        texts = page.locator("#riskPanel .risk-plots text").all_text_contents()
        was = model.explain(row, reference=reference).table().set_index("input")["effect"]["hour"]
        assert any(text == f"was ×{was:.3g}" or text == f"was ×{was:.2f}" for text in texts), texts


@pytest.mark.parametrize(
    "viewport",
    [{"width": 1440, "height": 900}, {"width": 1278, "height": 800}, {"width": 639, "height": 400}],
    ids=["full", "smallest", "smallest at 200%"],
)
def test_nothing_overlaps_or_widens_the_page(chromium_browser, viewport):
    with _explain(chromium_browser, viewport=viewport) as (page, *_):
        _set(page, "a", "hour", 17)
        _copy(page)
        _set(page, "b", "hour", 5)
        _set(page, "b", "kind_of_day", "day off")
        assert page.evaluate(_LAID_OUT) == {"wider": [0, 0], "cut": [], "over": []}


@pytest.mark.parametrize("width", [1278, 639], ids=["smallest", "smallest at 200%"])
def test_a_long_walk_is_drawn_whole_with_its_long_labels_told_apart(chromium_browser, width):
    viewport = {"width": width, "height": width * 800 // 1278}
    raised = f"{AREA}11"
    with _explain(chromium_browser, "wide", viewport, raised=raised) as (page, *_):
        # Nothing moves yet, and the tab says so in place of a waterfall.
        words = page.locator("#riskPanel .risk-plots text").all_text_contents()
        assert words[1] == "Row A is the reference row."
        for name in (LONG, *"bcdefg"):
            _set(page, "a", name, 90)
        _set(page, "a", "district", raised)
        assert len(page.evaluate(_BARS)) == 8
        assert page.evaluate(_LAID_OUT) == {"wider": [0, 0], "cut": [], "over": []}
        words = page.locator("#riskPanel .risk-plots text").all_text_contents()
        (held,) = [text for text in words if text.endswith(" · held")]
        before, after = held.removesuffix(" · held").split(" → ")
        assert before != after and after.endswith("11")
        assert any(text.startswith("MEASUREMENTS") for text in words)


def test_a_column_of_codes_is_a_list_and_its_step_names_both_codes(chromium_browser):
    with _explain(chromium_browser, "codes") as (page, _session, model, reference):
        box = _box(page, "a", "code")
        assert box.evaluate("node => node.tagName") == "SELECT"
        assert box.locator("option").all_text_contents() == ["10001", "10002", "10003"]
        assert reference["code"].iloc[0] == 10001
        _set(page, "a", "code", "10002")
        (bar,) = page.evaluate(_BARS)
        assert "(10001 → 10002)" in bar
        assert page.evaluate(_ENDS)[3] == _figure(model.predict(reference.assign(code=10002))[0])


def test_a_superlss_has_a_row_for_its_pair_and_the_same_switch(chromium_browser):
    with _explain(chromium_browser, "lss") as (page, _session, model, reference):
        _set(page, "a", "hour", 17)
        _copy(page)
        _set(page, "b", "hour", 5)
        _set(page, "b", "kind_of_day", "day off")
        rows = {
            "a": reference.assign(hour=17.0),
            "b": reference.assign(hour=5.0, kind_of_day="day off"),
        }
        steps = """() => [...document.querySelectorAll('#riskPanel .risk-drivers-step')].map(row =>
            [row.querySelector('th').firstChild.textContent, row.querySelector('.risk-drivers-detail').textContent,
             row.querySelector('td:not(.risk-bar-cell)').textContent])"""
        for start, base in (("first", rows["a"]), ("reference", reference)):
            page.locator(f'#riskPanel button[data-start="{start}"]').click()
            title = "A → B" if start == "first" else "Reference → B"
            page.wait_for_function(
                "title => document.querySelector('#riskPanel .risk-drivers-title').textContent === title",
                arg=title,
            )
            names, effects = _effects(model, rows["b"], base)
            drawn = page.evaluate(steps)
            assert [label for label, _detail, _figure in drawn] == names
            assert [float(figure[1:]) for *_, figure in drawn] == pytest.approx(effects, rel=6e-3)
            at = names.index("hour × kind_of_day")
            assert drawn[at][1] == "extra from both"
            assert at == max(names.index("hour"), names.index("kind_of_day")) + 1
