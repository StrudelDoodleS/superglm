from __future__ import annotations

import ast
from collections.abc import Iterator
from functools import cache
from graphlib import TopologicalSorter
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1] / "src/superglm/distributional"
KERNELS = ROOT / "kernels"
ADAPTERS = ROOT / "families"


def _modules() -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in ROOT.rglob("*.py"):
        parts = path.relative_to(ROOT).with_suffix("").parts
        module_parts = parts[:-1] if parts[-1] == "__init__" else parts
        result[".".join(module_parts)] = path
    return result


@cache
def _distributional_imports(path: Path) -> frozenset[str]:
    return frozenset(_imports(path))


def _imports(path: Path) -> Iterator[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    current = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    package = current.rsplit(".", 1)[0] if "." in current else ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                prefix = "superglm.distributional."
                if alias.name.startswith(prefix):
                    yield alias.name[len(prefix) :]
                elif alias.name == "superglm.distributional":
                    yield ""
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                base = parts[: len(parts) - node.level + 1]
                if node.module:
                    base.extend(node.module.split("."))
                yield ".".join(base)
            elif node.module == "superglm.distributional":
                yield ""
            elif node.module and node.module.startswith("superglm.distributional."):
                yield node.module.removeprefix("superglm.distributional.")


def test_distributional_internal_imports_are_acyclic_and_never_use_aggregates() -> None:
    modules = _modules()
    graph = {
        module: {
            imported
            for imported in _distributional_imports(path)
            if imported in modules and imported != module
        }
        for module, path in modules.items()
    }
    TopologicalSorter(graph).prepare()

    forbidden = {"", "families", "kernels"}
    offenders = {
        str(path.relative_to(ROOT)): sorted(hits)
        for path in ROOT.rglob("*.py")
        if path.name != "__init__.py" and (hits := forbidden & _distributional_imports(path))
    }
    assert offenders == {}


@pytest.mark.pins_behaviour
def test_kernels_import_no_distributional_module_or_contract() -> None:
    """Pins the sibling kernels each kernel may import; a new edge is listed here."""
    expected = {"_tweedie_numba.py", "negative_binomial.py", "tweedie.py"}
    assert KERNELS.is_dir()
    assert expected <= {path.name for path in KERNELS.glob("*.py")}

    # ``_curvature_direction`` (the shared chain rule) and ``_fourth_generated``
    # (the generated fourth-derivative closed forms) are primitives like
    # ``_common``: they import no distributional module themselves.
    chain = {"kernels._curvature_direction", "kernels._fourth_generated"}
    allowed = {
        "_declared_adapter.py": {
            "kernels._declared",
            "kernels._declared_bounds",
            "kernels._response_tails",
            "kernels._common",
        },
        "lomax.py": {"kernels._declared", "kernels._declared_adapter", "kernels._common"},
        "_predictor_rows.py": {
            "kernels._declared",
            "kernels.beta",
            "kernels._dirichlet_numba",
            "kernels._gb2_rows",
            "kernels._generalized_gamma_numba",
            "kernels.multinomial",
        },
        "_weighted.py": {"kernels.gamma"},
        "_mean_excess.py": {"kernels._common"},
        "_body_functionals.py": {
            "kernels._common",
            "kernels._gamma_windows",
            "kernels._gg_log_tail",
            "kernels._severity_primitives",
            "kernels.gamma",
            "kernels.generalized_gamma",
        },
        "_response_tails.py": {"kernels._common", "kernels._curvature_direction"},
        "_declared_bounds.py": {
            "kernels._common",
            "kernels._curvature_direction",
            "kernels._declared",
            "kernels._gg_log_tail",
            "kernels._gg_uniform_tail",
            "kernels._response_tails",
            "kernels.gamma",
            "kernels.generalized_gamma",
        },
        "_generalized_gamma_numba.py": {"kernels._tweedie_numba"},
        "_gb2_rows.py": {"kernels._severity_primitives", "kernels._taylor"},
        "gb2.py": {
            "kernels._common",
            "kernels._declared_adapter",
            "kernels._declared_bounds",
            "kernels._gb2_rows",
            "kernels._mean_excess",
            "kernels._response_tails",
        },
        "_gg_log_tail.py": {"kernels._gg_uniform_tail", "kernels._incomplete_gamma"},
        "_incomplete_gamma.py": {"kernels._severity_primitives"},
        "_incomplete_beta.py": {"kernels._response_tails", "kernels._severity_primitives"},
        "_negative_binomial_windows.py": {
            "kernels._incomplete_beta",
            "kernels._negative_binomial_numba",
            "kernels._response_tails",
            "kernels._severity_primitives",
        },
        "_gamma_windows.py": {
            "kernels._incomplete_gamma",
            "kernels._response_tails",
            "kernels._severity_primitives",
        },
        "_tweedie_windows.py": {
            "kernels._gamma_windows",
            "kernels._response_tails",
            "kernels._severity_primitives",
        },
        "beta.py": {
            "kernels._common",
            "kernels._curvature_direction",
            "kernels._dirichlet_numba",
            "kernels._incomplete_beta",
            "kernels._severity_primitives",
            "kernels.multinomial",
        },
        "dirichlet.py": {
            "kernels._common",
            "kernels._curvature_direction",
            "kernels._dirichlet_numba",
        },
        "_dirichlet_numba.py": {"kernels._severity_primitives"},
        "multinomial.py": {"kernels._common", "kernels._curvature_direction"},
        "_tweedie_numba.py": {"kernels._fourth_generated", "kernels._severity_primitives"},
        "gaussian.py": {"kernels._common", "kernels._weighted", *chain},
        "gamma.py": {
            "kernels._common",
            "kernels._declared",
            "kernels._severity_primitives",
            *chain,
        },
        "generalized_gamma.py": {
            "kernels._common",
            "kernels._generalized_gamma_numba",
            "kernels._gg_log_tail",
            "kernels._gg_uniform_tail",
            "kernels.gamma",
            "kernels.log_normal",
            *chain,
        },
        "generalized_pareto.py": {
            "kernels._common",
            "kernels._declared",
            "kernels._weighted",
            *chain,
        },
        "log_normal.py": {"kernels._common", "kernels._declared", "kernels.gaussian", *chain},
        "log_logistic.py": {"kernels._common", "kernels._declared", "kernels._declared_adapter"},
        "gamma_mixture.py": {"kernels._declared", "kernels._declared_adapter"},
        "poisson.py": {"kernels._common", "kernels._declared", "kernels._declared_adapter"},
        "_box_cox_engines.py": {"kernels._severity_primitives", "kernels._student_t_engines"},
        "box_cox_t.py": {
            "kernels._box_cox_engines",
            "kernels._common",
            "kernels._declared",
            "kernels._declared_adapter",
            "kernels._declared_bounds",
            "kernels._response_tails",
            "kernels.student_t",
        },
        "_student_t_engines.py": {"kernels._severity_primitives"},
        "student_t.py": {
            "kernels._common",
            "kernels._declared",
            "kernels._declared_adapter",
            "kernels._declared_bounds",
            "kernels._response_tails",
        },
        "shash.py": {
            "kernels._common",
            "kernels._declared",
            "kernels._declared_adapter",
            "kernels._declared_bounds",
            "kernels._response_tails",
        },
        "zeros.py": {"kernels._curvature_direction"},
        "negative_binomial.py": {"kernels._common", "kernels._negative_binomial_numba", *chain},
        "two_piece.py": {"kernels._common", "kernels._declared", "kernels._weighted", *chain},
        "_two_piece_windows.py": {
            "kernels._common",
            "kernels._declared_bounds",
            "kernels._response_tails",
            "kernels.two_piece",
        },
        "tweedie.py": {"kernels._tweedie_numba", "kernels._common"},
    }
    offenders = {
        str(path.relative_to(ROOT)): sorted(hits)
        for path in KERNELS.glob("*.py")
        if (hits := _distributional_imports(path) - allowed.get(path.name, set()))
    }
    assert offenders == {}


def test_kernels_share_their_primitive_helpers() -> None:
    duplicated = (
        "WeightSemantics",
        "_readonly",
        "_readonly_bool",
        "_semantics",
        "_weights",
        "_derivative_order",
        "_order",
    )
    offenders = {}
    for path in sorted(KERNELS.glob("*.py")):
        if path.name in {"__init__.py", "_common.py", "_tweedie_numba.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)} | {
            target.id
            for node in tree.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        hits = sorted(names & set(duplicated))
        if hits:
            offenders[path.name] = hits
    assert offenders == {}


@pytest.mark.pins_behaviour
def test_contracts_and_family_adapters_follow_the_one_way_edge_table() -> None:
    """Pins the import edges family adapters and contracts may use; a new edge is listed here."""
    allowed = {
        ROOT / "family.py": {"weights", "observation", "response"},
        ROOT / "response.py": set(),
        ADAPTERS / "_declared.py": {
            "families._base",
            "families._response_bounds",
            "family",
            "weights",
            "likelihood_identity",
        },
        ADAPTERS / "lomax.py": {
            "families._compiled_rows",
            "families._declared",
            "families._predictors",
            "family",
            "kernels._mean_excess",
        },
        ADAPTERS / "log_logistic.py": {
            "families._compiled_rows",
            "families._declared",
            "families._predictors",
            "family",
            "likelihood_identity",
            "kernels._mean_excess",
        },
        ADAPTERS / "poisson.py": {
            "families._compiled_rows",
            "families._declared",
            "families._predictors",
            "family",
            "likelihood_identity",
        },
        # Per-group distribution functions delegate to GammaLS.
        ADAPTERS / "gamma_mixture.py": {
            "families._base",
            "families._compiled_rows",
            "families._declared",
            "families._links",
            "families._predictors",
            "families.gamma",
            "families.gaussian",
            "family",
            "kernels._declared_adapter",
            "kernels._mean_excess",
            "kernels.gamma_mixture",
            "likelihood_identity",
            "response",
            "weights",
        },
        # Its start reads the Student-t's rule for a repeated value.
        ADAPTERS / "box_cox_t.py": {
            "families._base",
            "families._compiled_rows",
            "families._declared",
            "families._predictors",
            "families.gaussian",
            "families.student_t",
            "family",
            "kernels._declared_adapter",
            "kernels._mean_excess",
            "kernels.box_cox_t",
            "likelihood_identity",
        },
        ADAPTERS / "student_t.py": {
            "families._base",
            "families._compiled_rows",
            "families._declared",
            "families._predictors",
            "families.gaussian",
            "family",
            "kernels._mean_excess",
            "kernels.student_t",
            "likelihood_identity",
        },
        # Its first three parameters are the generalised gamma's.
        ADAPTERS / "gb2.py": {
            "families._base",
            "families._compiled_rows",
            "families._declared",
            "families._predictors",
            "families._response_bounds",
            "families.gaussian",
            "families.generalized_gamma",
            "family",
            "kernels._declared_adapter",
            "kernels.gb2",
            "likelihood_identity",
        },
        ADAPTERS / "shash.py": {
            "families._compiled_rows",
            "families._declared",
            "families._links",
            "families._predictors",
            "families.gaussian",
            "family",
            "kernels._mean_excess",
            "kernels.shash",
            "likelihood_identity",
        },
        # A law with a zero part holds a base law: the one adapter that imports the others.
        ADAPTERS / "zeros.py": {
            "families._base",
            "families._declared",
            "families._links",
            "families._predictors",
            "families.beta",
            "families.gamma",
            "families.gamma_mixture",
            "families.gaussian",
            "families.gb2",
            "families.generalized_gamma",
            "families.log_logistic",
            "families.log_normal",
            "families.negative_binomial",
            "families.poisson",
            "families.tweedie",
            "family",
            "kernels._curvature_direction",
            "kernels._declared_adapter",
            "kernels.zeros",
            "likelihood_identity",
            "weights",
        },
        ROOT / "observation.py": set(),
        ROOT / "weights.py": set(),
        ROOT / "likelihood_identity.py": set(),
        ADAPTERS / "_base.py": {"weights", "kernels._curvature_direction"},
        ADAPTERS / "_response_bounds.py": {
            "family",
            "observation",
            "weights",
            "kernels._curvature_direction",
            "kernels._response_tails",
        },
        ADAPTERS / "_predictors.py": {"binding", "family", "families._links"},
        ROOT / "binding.py": {"family", "predictor"},
        ADAPTERS / "gaussian.py": {
            "families._compiled_rows",
            "families._links",
            "family",
            "families._response_bounds",
            "kernels._declared_bounds",
            "weights",
            "likelihood_identity",
            "kernels.gaussian",
            "families._base",
            "families._predictors",
            "families._variance",
            "kernels._mean_excess",
        },
        ADAPTERS / "gamma.py": {
            "families._compiled_rows",
            "family",
            "kernels._body_functionals",
            "families._response_bounds",
            "kernels._declared_bounds",
            "weights",
            "likelihood_identity",
            "kernels.gamma",
            "families._base",
            "families._predictors",
            "families._variance",
            "kernels._mean_excess",
        },
        ADAPTERS / "_variance.py": {"kernels._common", "kernels.gamma"},
        ADAPTERS / "generalized_gamma.py": {
            "families._compiled_rows",
            "family",
            "kernels._body_functionals",
            "families._response_bounds",
            "kernels._curvature_direction",
            "kernels._declared_bounds",
            "weights",
            "likelihood_identity",
            "kernels.generalized_gamma",
            "families._base",
            "families._predictors",
            "families.gaussian",
            "kernels._mean_excess",
        },
        ADAPTERS / "negative_binomial.py": {
            "family",
            "weights",
            "likelihood_identity",
            "kernels.negative_binomial",
            "families._base",
            "families._predictors",
            "families._response_bounds",
            "kernels._negative_binomial_windows",
        },
        ADAPTERS / "tweedie.py": {
            "family",
            "weights",
            "kernels._common",
            "kernels.tweedie",
            "families._base",
            "families._predictors",
            "families._response_bounds",
            "kernels._tweedie_windows",
        },
        ADAPTERS / "beta.py": {
            "families._base",
            "families._compiled_rows",
            "families._declared",
            "families._links",
            "families._predictors",
            "family",
            "kernels._common",
            "kernels._declared_adapter",
            "kernels._mean_excess",
            "kernels.beta",
            "kernels.multinomial",
            "likelihood_identity",
            "weights",
        },
        ADAPTERS / "dirichlet.py": {
            "response",
            "binding",
            "family",
            "weights",
            "families._base",
            "families._compiled_rows",
            "kernels.dirichlet",
        },
        ADAPTERS / "multinomial.py": {
            "response",
            "binding",
            "family",
            "weights",
            "families._base",
            "families._compiled_rows",
            "kernels.multinomial",
        },
        ADAPTERS / "generalized_pareto.py": {
            "families._compiled_rows",
            "family",
            "families._response_bounds",
            "kernels._declared_bounds",
            "weights",
            "kernels.generalized_pareto",
            "families._base",
            "families._predictors",
            "families._links",
            "kernels._mean_excess",
        },
        ADAPTERS / "two_piece.py": {
            "families._compiled_rows",
            "family",
            "weights",
            "likelihood_identity",
            "kernels.two_piece",
            "kernels._two_piece_windows",
            "families._base",
            "families._response_bounds",
            "families._predictors",
            "families._links",
            "families.gaussian",
            "kernels._mean_excess",
        },
        ADAPTERS / "log_normal.py": {
            "families._compiled_rows",
            "family",
            "kernels._body_functionals",
            "families._response_bounds",
            "kernels._declared_bounds",
            "weights",
            "likelihood_identity",
            "kernels.log_normal",
            "families._base",
            "families._predictors",
            "families._variance",
            "families.gaussian",
            "kernels._mean_excess",
        },
        ADAPTERS / "_links.py": set(),
        ADAPTERS / "_compiled_rows.py": {
            "families._base",
            "families._links",
            "families._response_bounds",
            "family",
            "kernels._predictor_rows",
        },
    }
    offenders = {
        str(path.relative_to(ROOT)): sorted(hits)
        for path, admitted in allowed.items()
        if (hits := _distributional_imports(path) - admitted)
    }
    assert offenders == {}

    for relative in ("api.py", "model.py", "solver/chunks.py", "solver/solver.py"):
        family_edges = {
            imported
            for imported in _distributional_imports(ROOT / relative)
            if imported == "families" or imported.startswith("families.")
        }
        assert family_edges == set(), (relative, sorted(family_edges))


def test_adapters_share_their_plumbing() -> None:
    duplicated = ("_immutable", "_readonly", "_array_digest", "_response_row_count")
    offenders = {}
    for path in sorted(ADAPTERS.glob("*.py")):
        if path.name in {"__init__.py", "_base.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        hits = sorted(names & set(duplicated))
        if hits:
            offenders[path.name] = hits
    assert offenders == {}


def test_validators_are_public() -> None:
    from superglm.distributional import validated_derivative_order, validated_parameter_matrix

    assert callable(validated_derivative_order) and callable(validated_parameter_matrix)


def test_package_initializers_do_not_eagerly_import_implementations() -> None:
    for relative in ("__init__.py", "families/__init__.py", "kernels/__init__.py"):
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"), filename=relative)
        assert not any(isinstance(node, ast.Import | ast.ImportFrom) for node in tree.body), (
            relative
        )
