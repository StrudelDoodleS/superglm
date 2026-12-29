"""Verify that the bundled agent skills in ``src/superglm/.agents/skills`` match the package.

Checks Agent Skills front matter and length, resolves relative and documentation links,
verifies every inline code name and editor UI label against the package and editor frontend,
executes every Python snippet against synthetic data, and tests the standalone editor launcher.

Not here: wheel and sdist packaging checks live in ``scripts/verify_release_artifacts.py``.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import inspect
import json
import pkgutil
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn import model_selection

import superglm as sg
from superglm.editor import EditorSession, edit
from tests._agent_skill_book import snippet_names

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(sg.__file__).parent
SKILLS = PACKAGE / ".agents" / "skills"
SITE = "https://strudeldoodles.github.io/superglm/"
FILES = (
    "superglm/SKILL.md",
    "superglm/references/terms.md",
    "superglm/references/fits.md",
    "superglm/references/checks.md",
    "superglm-editor/SKILL.md",
    "superglm-editor/references/controls.md",
)
MAX_LINES = 160  # Agents load the whole SKILL.md on every activation, so keep it compact.
EDITOR_SCRIPT = "# open_editor.py\n"
# Receiver names used in skill prose; attributes on other variables are checked by name alone.
RECEIVERS = {
    "sg": sg,
    "superglm": sg,
    "np": np,
    "pd": pd,
    "model": sg.SuperGLM,
    "lss": sg.SuperLSS,
    "S": EditorSession,
    "session": EditorSession,
}


def _read(file: str) -> str:
    return (SKILLS / file).read_text(encoding="utf-8")


def _fences(text: str, language: str = "python") -> list[tuple[int, str]]:
    """Return each fenced block's preceding line count and source text for ``language``."""
    pattern = rf"^```{language}[ ]*\n(.*?)^```[ ]*$"
    found = re.finditer(pattern, text, re.MULTILINE | re.DOTALL)
    return [(text.count("\n", 0, m.start(1)), m[1]) for m in found]


def _editor_fence(words: str) -> str:
    """Return the single Python fence in the editor skill that contains ``words``."""
    files = [file for file in FILES if file.startswith("superglm-editor/")]
    (code,) = (c for file in files for _, c in _fences(_read(file)) if words in c)
    return code


def _prose(text: str) -> str:
    return re.sub(r"^```.*?^```[ ]*$", "", text, flags=re.MULTILINE | re.DOTALL)


# --- names -------------------------------------------------------------------------------------


@cache
def _source() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(PACKAGE.rglob("*.py")))


@cache
def _page() -> str:
    app = PACKAGE / "editor" / "app"
    files = sorted(p for p in app.rglob("*") if p.suffix in {".html", ".js"})
    return "\n".join(p.read_text(encoding="utf-8") for p in files)


@cache
def _package_names() -> tuple[set[str], dict[str, list[Any]]]:
    """Return every attribute name defined in ``superglm`` together with callable signatures."""
    names: set[str] = set(re.findall(r"\.(\w+)\s*(?::[^=\n]+)?=[^=]", _source()))
    parameters: dict[str, list[Any]] = defaultdict(list)
    seen: set[tuple[int, str]] = set()
    modules = [sg]
    for found_module in pkgutil.walk_packages(sg.__path__, "superglm."):
        if "__main__" in found_module.name:
            continue
        # Skip modules whose optional dependency (for example plotly) is not installed.
        with contextlib.suppress(ImportError):
            modules.append(importlib.import_module(found_module.name))
    for module in modules:
        for name, thing in vars(module).items():
            inside = str(getattr(thing, "__module__", "")).startswith("superglm")
            if not inside or (id(thing), name) in seen:
                continue
            seen.add((id(thing), name))
            members = {name: thing}
            if inspect.isclass(thing):
                names.update(getattr(thing, "__annotations__", {}))
                members |= {n: inspect.getattr_static(thing, n) for n in dir(thing)}
            for member, function in members.items():
                names.add(member)
                function = getattr(function, "__func__", function)
                if callable(function) and not inspect.isbuiltin(function):
                    try:
                        found = inspect.signature(function).parameters
                    except (TypeError, ValueError):
                        continue
                    parameters[member].append(found)
                    names.update(found)
    names.update(
        n for t in (pd.DataFrame, pd.Series, np.ndarray, sg.Constraint.fit) for n in dir(t)
    )
    return names, parameters


def _owner(node: ast.expr) -> Any:
    """Resolve an AST expression to its package object or class, or ``None`` if runtime-only."""
    if isinstance(node, ast.Name):
        return RECEIVERS.get(node.id, getattr(sg, node.id, None))
    if isinstance(node, ast.Attribute):
        found = getattr(_owner(node.value), node.attr, None)
        return None if isinstance(found, (property, cached_property)) else found
    return None


@cache
def _module_source(module_name: str) -> str:
    return inspect.getsource(sys.modules[module_name])


@cache
def _has(owner: Any, name: str) -> bool:
    if hasattr(owner, name) or not inspect.isclass(owner):
        return hasattr(owner, name)
    modules = {base.__module__ for base in owner.__mro__ if base.__module__.startswith("superglm")}
    set_on_self = rf"\bself\.{name}\b\s*(:[^=\n]+)?=[^=]"
    return any(re.search(set_on_self, _module_source(m)) for m in modules)


def _accepts(function: ast.expr, keyword: str) -> bool:
    names, parameters = _package_names()
    exact = _owner(function)
    called = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
    choices = [inspect.signature(exact).parameters] if callable(exact) else parameters.get(called)
    return not choices or any(
        keyword in p or (keyword in names and any(q.kind is q.VAR_KEYWORD for q in p.values()))
        for p in choices
    )


@cache
def _cached_book(n: int = 9_000, n_claims: int = 5_000) -> dict[str, Any]:
    return snippet_names(n, n_claims)


def _fresh_names(n: int, n_claims: int) -> dict[str, Any]:
    return {
        k: v.copy() if isinstance(v, (pd.DataFrame, pd.Series, np.ndarray)) else v
        for k, v in _cached_book(n, n_claims).items()
    }


@cache
def _base_options() -> tuple[frozenset[str], frozenset[str]]:
    names, _ = _package_names()
    book = _cached_book(600, 200)
    columns = set(book["book"]) | set(book["claims"])
    levels = {str(v) for c in ("Region", "VehBrand", "VehGas") for v in book["df"][c].unique()}
    words = frozenset(
        columns
        | levels
        | set(book)
        | set(RECEIVERS)
        | set(dir(builtins))
        | names
        | set(dir(model_selection))
    )
    options = words | frozenset(re.findall(r"""["'](\w+)["']""", _source()))
    return words, options


def _unknown_names(text: str) -> list[str]:
    """Return inline code spans naming symbols, keywords or options absent from the package.

    Checks attributes against their receiver class when known, keyword arguments against
    callable signatures, string options against package literals and fixture names, and bare
    identifiers standing alone. Positional placeholders inside call arguments are unchecked.
    """
    names, _ = _package_names()
    base_words, base_options = _base_options()
    own = set(re.findall(r"\w+", "\n".join(code for _, code in _fences(text))))
    words = own | base_words
    options = own | base_options
    unknown = []
    for span in dict.fromkeys(re.findall(r"`([^`\n]+)`", _prose(text))):
        if re.fullmatch(r"[\w./*-]+\.(md|py|txt|log|json|joblib|parquet|xlsx)", span):
            continue
        code = re.sub(r"=(?=\s*([,)]|$))", "=None", span.strip())
        try:
            tree = ast.parse("anything" + code if code.startswith(".") else code)
        except SyntaxError:  # Non-Python spans such as values, prose formulas or shell commands.
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                owner = _owner(node.value)
                known = node.attr in names if owner is None else _has(owner, node.attr)
            elif isinstance(node, ast.Call):
                known = all(k.arg is None or _accepts(node.func, k.arg) for k in node.keywords)
                known &= not isinstance(node.func, ast.Name) or node.func.id in words
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                known = not node.value.isidentifier() or node.value in options
            elif isinstance(node, (ast.Expr, ast.Assign)):
                alone = node.value if isinstance(node, ast.Expr) else node.targets[0]
                known = not isinstance(alone, ast.Name) or alone.id in options
            else:
                continue
            if not known:
                unknown.append(f"`{span}`: {ast.unparse(node)}")
    return unknown


def _unknown_controls(text: str) -> list[str]:
    """Return bold labels in the editor skill that do not appear in the editor frontend."""

    def on_page(label: str) -> bool:
        return bool(re.search(rf"""[>"'`]\s*{re.escape(label)}(?!\w)""", _page(), re.IGNORECASE))

    bold = dict.fromkeys(re.findall(r"\*\*([^*]+)\*\*", _prose(text)))
    parts = [p.strip() for b in bold if not on_page(b) for p in re.split(r", | / |: ", b)]
    return [part for part in parts if not on_page(part)]


# --- links -------------------------------------------------------------------------------------


def _broken_links(file: str) -> list[str]:
    """Return relative or documentation links whose target file, page or heading is missing."""
    text = _read(file)
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if "://" not in target and not (SKILLS / file).parent.joinpath(target).is_file():
            broken.append(target)
    for url in re.findall(r"https?://[^\s)>\"'`\]]+", text):
        if url.startswith("http://127.0.0.1"):
            continue
        page, _, anchor = url.removeprefix(SITE).partition("#")
        source = ROOT / "docs" / re.sub(r"(\.html|^|/)$", ".md", page or "index.html")
        if not url.startswith(SITE) or not source.is_file():
            broken.append(url)
        elif anchor:
            headings = re.findall(r"^#+ +(.+)$", _prose(source.read_text(encoding="utf-8")), re.M)
            if anchor not in {re.sub(r"[^a-z0-9]+", "-", h.lower()).strip("-") for h in headings}:
                broken.append(url)
    return broken


# --- tests -------------------------------------------------------------------------------------


def test_the_skill_folder_holds_these_files_and_no_two_alike() -> None:
    """An unlisted or missing skill file would ship untested guidance, and duplicate files fail the wheel check (W002)."""
    found = {p.relative_to(SKILLS).as_posix() for p in SKILLS.rglob("*") if p.is_file()}
    assert found == set(FILES)
    assert len({_read(file) for file in FILES}) == len(FILES)


@pytest.mark.parametrize("skill", ["superglm", "superglm-editor"])
def test_skill_form(skill: str) -> None:
    """Invalid front matter, an oversized SKILL.md, unlinked references or pre-authorised tools would stop agents loading or trusting the skill."""
    text = _read(f"{skill}/SKILL.md")
    head = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    assert head, "SKILL.md must open with YAML front matter delimited by --- lines"
    fields = yaml.safe_load(head[1])
    assert set(fields) <= {"name", "description", "license", "compatibility", "metadata"}
    assert fields["name"] == skill
    assert 0 < len(fields["description"]) <= 1024
    assert text.count("\n") <= MAX_LINES
    linked = set(re.findall(r"\]\((references/[^)#]+)\)", text))
    assert linked == {f.removeprefix(f"{skill}/") for f in FILES if f.startswith(f"{skill}/ref")}


@pytest.mark.parametrize("file", FILES)
def test_skill_links_lead_somewhere(file: str) -> None:
    """Broken reference paths or documentation anchors would send an agent to a missing file or heading."""
    assert _broken_links(file) == []


def test_a_skill_names_only_what_exists() -> None:
    """Renamed or removed APIs, options or editor controls would leave an agent emitting failing code or naming controls absent from the page."""
    texts = {file: _read(file) for file in FILES}
    assert {file: _unknown_names(text) for file, text in texts.items()} == {f: [] for f in FILES}
    for file in FILES:
        if file.startswith("superglm-editor/"):
            assert _unknown_controls(texts[file]) == [], file


MADE_UP = (
    "`sg.CollapsedLevels`",
    "`model.predict_quantile(X, 0.9)`",  # Exists on SuperLSS, not SuperGLM.
    "`lss.prediction_interval(X)`",
    "`sg.compare(new, old, X, y, cluster=)`",
    '`sg.s("DrivAge", kind="thinplate")`',
    '`S.stage_structural("amalgamate", term, {})`',
    "`fit_remll`",
    "`.predict_tail(X)`",
)


@pytest.mark.pins_behaviour
def test_the_name_check_finds_a_made_up_name() -> None:
    """Pins the name and control checkers so a made-up API name or editor label cannot slip past silently."""
    right = '`sg.s("DrivAge", k=10)`, `lss.predict_quantile(X, 0.9)`, `offset=`, `.jump(at=70)`'
    assert _unknown_names(right) == []
    found = {wrong: len(_unknown_names(f"{right}, {wrong}")) for wrong in MADE_UP}
    assert found == dict.fromkeys(MADE_UP, 1)
    assert _unknown_controls("**Refit**, **Melt**") == ["Melt"]


_SNIPPET_SIZES = {
    "superglm/SKILL.md": (1_500, 250),
    "superglm/references/terms.md": (1_500, 250),
    "superglm/references/fits.md": (1_500, 1_500),
    "superglm/references/checks.md": (1_500, 400),
    "superglm-editor/SKILL.md": (600, 100),
}


@pytest.mark.parametrize("file", FILES)
def test_skill_snippets_run(file: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken Python snippet would mislead an agent into generating failing code; runs every fence in order per file against the synthetic book."""
    monkeypatch.chdir(tmp_path)
    fences = [
        (line, code) for line, code in _fences(_read(file)) if not code.startswith(EDITOR_SCRIPT)
    ]
    assert fences or file.endswith("controls.md")
    if not fences:
        return
    names = _fresh_names(*_SNIPPET_SIZES.get(file, (1_500, 400)))
    for line, code in fences:
        program = compile("\n" * line + code, str(SKILLS / file), "exec")
        wanted = re.match(r"# raises (\w+): (.+)", code)
        if wanted is None:
            exec(program, names)
            continue
        with pytest.raises(Exception, match=re.escape(wanted[2].strip())) as raised:
            exec(program, names)
        assert raised.type.__name__ == wanted[1]


@pytest.mark.parametrize("kind", ["cr", "ps", "bs", "ns"])
def test_the_step_recipe_gives_the_factor_asked_for(kind: str) -> None:
    """Verifies that the documented ``select_x`` half-step shift applies cleanly on top of prior edits across every spline kind, without spilling across the edge or moving other terms."""
    assert 'select_x("DrivAge", 59.5, 200)' in _editor_fence('select_x("DrivAge", 59.5, 200)')
    names = _cached_book(800, 100)
    df, y, exposure = names["df"], names["y"], names["exposure"]
    terms = [
        sg.s("DrivAge", k=10, kind=kind),
        sg.s("BonusMalus", k=10, kind=kind),
        sg.cat("VehGas"),
    ]
    model = sg.SuperGLM(family="poisson", terms=terms).fit_reml(df, y, offset=np.log(exposure))
    gas_rows = df.head(1).loc[[0, 0]].assign(VehGas=["Diesel", "Regular"])
    for term, edge in (("DrivAge", 60), ("BonusMalus", 75)):
        values = np.unique(df[term])
        grid = df.head(1).loc[[0] * values.size].assign(**{term: values})
        for above in (True, False):
            session = edit(model, train_data=(df, y, None, np.log(exposure)))
            session.select_x(term, 0, 200).shift(term, np.log(1.05))
            lo, hi = (edge - 0.5, 200.0) if above else (0.0, edge - 0.5)
            session.select_x(term, lo, hi).shift(term, np.log(1.10))
            edited = session.to_model()
            ratio = edited.predict(grid) / model.predict(grid)
            asked = np.where((values >= edge) == above, 1.05 * 1.10, 1.05)
            np.testing.assert_allclose(ratio, asked, rtol=1e-6)
            gas_ratio = edited.predict(gas_rows) / model.predict(gas_rows)
            np.testing.assert_allclose(gas_ratio[0], gas_ratio[1], rtol=1e-12)


def _ask(address: str, path: str, body: dict[str, Any] | None = None) -> int:
    """Return the HTTP status code from the running editor server, or 0 if it is unreachable."""
    base, _, query = address.partition("?")
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"{base.rstrip('/')}{path}?{query}", data, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            return answer.status
    except urllib.error.HTTPError as refused:
        return refused.code
    except OSError:
        return 0


def test_the_script_that_leaves_an_editor_open(tmp_path: Path) -> None:
    """A broken launcher would shut down the editor before the user opens it, drop token protection, or lose browser edits on exit."""
    (tmp_path / "open_editor.py").write_text(_editor_fence(EDITOR_SCRIPT), encoding="utf-8")
    names = _cached_book(400, 50)
    df, y, exposure = names["df"], names["y"], names["exposure"]
    model = sg.SuperGLM(family="poisson", terms=[sg.s("DrivAge", k=8), sg.cat("VehBrand")])
    model.fit_reml(df, y, offset=np.log(exposure))
    joblib.dump(model, tmp_path / "frequency.joblib")
    df.to_parquet(tmp_path / "book.parquet")
    started = subprocess.run(
        [sys.executable, "open_editor.py"],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
    )
    address = started.stdout.strip()  # The launcher has exited; the background editor stays alive.
    try:
        assert re.fullmatch(r"http://127\.0\.0\.1:\d+/?\?token=\S+", address), started
        assert _ask(address, "/state") == 200
        assert _ask(address.split("token=")[0], "/state") == 403
        level = list(model.relativities()["VehBrand"]["level"]).index("B3")
        assert _ask(address, "/select", {"term": "VehBrand", "indices": [level]}) == 200
        assert _ask(address, "/op", {"operation": "shift_up", "term": "VehBrand"}) == 200
    finally:
        (tmp_path / "finished").touch()
    last = time.monotonic() + 300
    while _ask(address, "/state"):
        assert time.monotonic() < last, (
            "Editor server kept responding after the finished marker appeared"
        )
        time.sleep(0.05)
    edited = joblib.load(tmp_path / "edited.joblib")
    ratio = edited.predict(df) / model.predict(df)
    assert (np.abs(ratio - 1) > 0.01).tolist() == (df["VehBrand"] == "B3").tolist()
    assert [record["term"] for record in edited._editor_history] == ["VehBrand"]
