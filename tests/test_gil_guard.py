"""Static and runtime guards against GIL-holding calls in parallel solver paths.

In NumPy 2.x, ``@`` (``np.matmul``) holds the GIL whenever its output has at
most ~500 entries, whereas ``np.dot`` releases the GIL at all sizes with
identical floating-point results.  SciPy's f2py LAPACK wrappers and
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
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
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


def _pooled_task_gil_hazards(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    if "pooled_for" not in src and "pooled_row_blocks" not in src:
        return []
    tree = ast.parse(src, filename=str(path))
    rel = path.relative_to(SOURCE)
    fdefs: dict[str, list[ast.FunctionDef]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            fdefs.setdefault(node.name, []).append(node)

    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        fn_name = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        if fn_name not in {"pooled_for", "pooled_row_blocks"} or not node.args:
            continue
        target = node.args[0]
        targets = fdefs.get(target.id, []) if isinstance(target, ast.Name) else [target]
        for body in targets:
            for sub in ast.walk(body):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                    hits.append(f"{rel}:{sub.lineno} uses `@` inside {fn_name} target")
                elif isinstance(sub, ast.Attribute) and sub.attr == "bincount":
                    hits.append(f"{rel}:{sub.lineno} uses `bincount` inside {fn_name} target")
                elif isinstance(sub, ast.Call) and _is_scipy_linalg_call(sub):
                    hits.append(
                        f"{rel}:{sub.lineno} uses SciPy LAPACK `{ast.unparse(sub.func)}` inside {fn_name} target"
                    )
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
