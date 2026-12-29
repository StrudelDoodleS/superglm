"""Static and runtime guards against GIL-holding calls in parallel solver paths.

In NumPy 2.x, ``@`` (``np.matmul``) holds the GIL whenever its output has at
most ~500 entries, whereas ``np.dot`` releases the GIL at all sizes (note that
``np.dot`` copies strided inputs into BLAS, so its floating-point reduction
order can differ from strided ``@``).  SciPy's f2py LAPACK wrappers and
``np.bincount`` also hold the GIL, and Numba ``@njit`` kernels hold the GIL
unless ``nogil=True`` is declared.
"""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "src" / "superglm"

_SCIPY_LAPACK_ATTRS = frozenset(
    {
        "cholesky",
        "cho_factor",
        "cho_solve",
        "eigh",
        "eigvalsh",
        "lstsq",
        "lu_factor",
        "lu_solve",
        "qr",
        "solve",
        "solve_triangular",
        "svd",
        "svdvals",
    }
)


# The functions of ``_parallel`` whose first argument runs on pool threads.
_POOLED_SECTIONS = frozenset({"pooled_for", "pooled_row_blocks", "pooled_passes"})


def _is_njit_call(node: ast.Call) -> bool:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id == "njit"
    if isinstance(fn, ast.Attribute):
        return fn.attr == "njit"
    return False


def _has_nogil_true(call: ast.Call) -> bool:
    return any(
        kw.arg == "nogil" and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in call.keywords
    )


def _njit_without_nogil(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if "njit" not in text:  # the parse is what costs
        return []
    tree = ast.parse(text, filename=str(path))
    rel = path.relative_to(SOURCE)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Name) and dec.id == "njit") or (
                    isinstance(dec, ast.Attribute) and dec.attr == "njit"
                ):
                    hits.append(f"{rel}:{dec.lineno} @{ast.unparse(dec)} on {node.name}")
        if isinstance(node, ast.Call) and _is_njit_call(node) and not _has_nogil_true(node):
            hits.append(f"{rel}:{node.lineno} {ast.unparse(node)}")
    return hits


def _is_scipy_linalg_call(node: ast.Call) -> bool:
    fn = node.func
    if not isinstance(fn, ast.Attribute) or fn.attr not in _SCIPY_LAPACK_ATTRS:
        return False
    val = fn.value
    if isinstance(val, ast.Name) and val.id in {"linalg", "sl", "scipy_linalg"}:
        return True
    if isinstance(val, ast.Attribute) and val.attr == "linalg":
        base = val.value
        if isinstance(base, ast.Name) and base.id in {"scipy", "sp"}:
            return True
    return False


def _nested_defs(func: ast.FunctionDef) -> dict[str, ast.FunctionDef]:
    """Direct nested ``def``s inside ``func`` (including inside ``if``/``for``/``try``/``with``)."""
    found: dict[str, ast.FunctionDef] = {}

    def _walk_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.FunctionDef):
                found[stmt.name] = stmt
            elif isinstance(stmt, ast.ClassDef):
                continue
            else:
                for field in ("body", "orelse", "finalbody"):
                    branch = getattr(stmt, field, None)
                    if isinstance(branch, list):
                        _walk_stmts(branch)
                for handler in getattr(stmt, "handlers", ()):
                    _walk_stmts(handler.body)

    _walk_stmts(func.body)
    return found


def _pooled_task_gil_hazards(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    if not any(name in src for name in _POOLED_SECTIONS):
        return []
    tree = ast.parse(src, filename=str(path))
    rel = path.relative_to(SOURCE)
    hits: list[str] = []
    seen_hits: set[tuple[int, str]] = set()
    top_defs = {item.name: item for item in tree.body if isinstance(item, ast.FunctionDef)}
    all_methods: dict[str, list[ast.FunctionDef]] = {}
    for item in tree.body:
        if isinstance(item, ast.ClassDef):
            for member in item.body:
                if isinstance(member, ast.FunctionDef):
                    all_methods.setdefault(member.name, []).append(member)

    def _visit(
        node: ast.AST,
        nested_defs: dict[str, ast.FunctionDef],
        class_methods: dict[str, ast.FunctionDef],
    ) -> None:
        if isinstance(node, ast.ClassDef):
            methods = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
            for item in node.body:
                _visit(item, nested_defs, methods)
            return
        if isinstance(node, ast.FunctionDef):
            nested = {**nested_defs, **_nested_defs(node)}
            for item in node.body:
                _visit(item, nested, class_methods)
            return
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if fn_name in _POOLED_SECTIONS and node.args:
                target = node.args[0]
                # (ast node, check_bincount): same-class/nested helpers check all hazards;
                # cross-class method calls (e.g. products.fill) check `@` and SciPy LAPACK.
                queue: list[tuple[ast.AST, bool]] = []
                if isinstance(target, ast.Name) and target.id in nested_defs:
                    queue.append((nested_defs[target.id], True))
                elif isinstance(target, ast.Name) and target.id in top_defs:
                    queue.append((top_defs[target.id], True))
                elif (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and target.attr in class_methods
                ):
                    queue.append((class_methods[target.attr], True))
                else:
                    queue.append((target, True))
                visited: set[tuple[int, bool]] = set()
                while queue:
                    body, check_bincount = queue.pop()
                    state = (id(body), check_bincount)
                    if state in visited:
                        continue
                    visited.add(state)
                    for sub in ast.walk(body):
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                            key = (sub.lineno, "@")
                            if key not in seen_hits:
                                seen_hits.add(key)
                                hits.append(f"{rel}:{sub.lineno} uses `@` inside {fn_name} target")
                        elif (
                            check_bincount
                            and isinstance(sub, ast.Attribute)
                            and sub.attr == "bincount"
                        ):
                            key = (sub.lineno, "bincount")
                            if key not in seen_hits:
                                seen_hits.add(key)
                                hits.append(
                                    f"{rel}:{sub.lineno} uses `bincount` inside {fn_name} target"
                                )
                        elif isinstance(sub, ast.Call) and _is_scipy_linalg_call(sub):
                            label = ast.unparse(sub.func)
                            key = (sub.lineno, label)
                            if key not in seen_hits:
                                seen_hits.add(key)
                                hits.append(
                                    f"{rel}:{sub.lineno} uses SciPy LAPACK `{label}` inside {fn_name} target"
                                )
                        if isinstance(sub, ast.Call):
                            callee = sub.func
                            if isinstance(callee, ast.Name) and callee.id in nested_defs:
                                queue.append((nested_defs[callee.id], check_bincount))
                            elif isinstance(callee, ast.Attribute):
                                if (
                                    isinstance(callee.value, ast.Name)
                                    and callee.value.id == "self"
                                    and callee.attr in class_methods
                                ):
                                    queue.append((class_methods[callee.attr], check_bincount))
                                elif callee.attr in all_methods:
                                    for method in all_methods[callee.attr]:
                                        queue.append((method, False))
        for child in ast.iter_child_nodes(node):
            _visit(child, nested_defs, class_methods)

    for item in tree.body:
        _visit(item, {}, {})
    return hits


def test_all_production_njit_kernels_declare_nogil() -> None:
    """Every production ``@njit`` / ``njit(...)`` kernel releases the GIL."""
    hits = [hit for path in sorted(SOURCE.rglob("*.py")) for hit in _njit_without_nogil(path)]
    assert hits == []


def test_pooled_for_targets_avoid_gil_holding_ops() -> None:
    """Pooled task bodies avoid ``@`` (small-output GIL hold), ``bincount`` and SciPy LAPACK."""
    hits = [hit for path in sorted(SOURCE.rglob("*.py")) for hit in _pooled_task_gil_hazards(path)]
    assert hits == []


def test_lss_dense_assembly_uses_dot_not_matmul() -> None:
    """Hot SuperLSS dense assembly uses ``np.dot`` so predictor/score products free the GIL."""
    path = SOURCE / "distributional" / "solver" / "assembly.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    checked = {
        "_evaluate_predictors_from_matrices",
        "_gram_rows",
        "_gram_channel_tasks",
        "_assemble_dense_geometry_from_matrices",
    }
    found: set[str] = set()
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in checked:
            found.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                    hits.append(f"assembly.py:{sub.lineno} in {node.name}")
    assert found == checked
    assert hits == []


def test_gamma_polygamma_kernel_is_nogil() -> None:
    """Python-called row polygamma kernel compiles with ``nogil=True``."""
    from superglm.distributional.kernels.gamma import _polygamma_123

    assert _polygamma_123.targetoptions.get("nogil") is True
