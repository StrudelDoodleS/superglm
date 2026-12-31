"""What a fresh process loads when it imports ``superglm``, reads a saved model or scores with it.

A scoring service pays for every module on its first request, so importing the package loads no
third-party library, a saved model predicts without fitting, plotting or prediction-error code,
and fitting or unpickling never imports ``tabmat``. Any import change in ``src/`` can add a
module to the import graph, so ``scripts/pre_push.py`` always runs this file (``ALWAYS`` in
``scripts/test_map.py``).

Not here: public import paths, lazy re-exports, import-order checks and numba warm-up coverage
(``test_import_compat.py``).
"""

import ast
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

_LIBRARIES = (
    "numpy",
    "pandas",
    "scipy",
    "numba",
    "matplotlib",
    "sklearn",
    "polars",
    "tabmat",
    "pyarrow",
    "plotly",
)


def _loaded_after(statement: str, watched: tuple[str, ...]) -> list[str]:
    """The ``watched`` modules a fresh interpreter has imported once ``statement`` has run."""
    code = f"import sys\n{statement}\nprint([m for m in {watched!r} if m in sys.modules])"
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return ast.literal_eval(completed.stdout.strip())


def test_importing_superglm_imports_no_third_party_library():
    """A name costs its import when it is read, not when the package is imported."""
    assert _loaded_after("import superglm", _LIBRARIES) == []


def test_a_population_level_warning_loads_no_fitting_code():
    """A quote at a held ``sz`` level warns on a request thread of a scoring service.

    Mutation check: taking ``warn_caller`` from ``superglm.profiling`` loads ``superglm.model``.
    """
    code = (
        "import warnings; warnings.simplefilter('ignore');"
        "from superglm.distributional.prediction_design import warn_population_levels;"
        "warn_population_levels(['a term'])"
    )
    assert _loaded_after(code, ("superglm.profiling", "superglm.model")) == []


def test_the_module_a_fitted_model_loads_through_needs_no_plotting_or_fitting_code():
    """Unpickling a ``SuperLSS`` imports ``superglm.distributional.api`` and what it imports.

    Plotting, scikit-learn, the normal and chi-squared distributions of ``scipy.stats``,
    and the classic model, summary, diagnostic and profiling code are read when a plot,
    a summary or a fit asks for them. Mutation checks: restoring ``from scipy import stats``
    at the top of ``distributional/posterior.py`` or the eager imports in
    ``diagnostics/__init__.py`` puts one of them back and fails this.
    """
    libraries = ("matplotlib", "sklearn", "scipy.stats", "tabmat", "polars", "plotly")
    code = tuple(
        f"superglm.{name}"
        for name in (
            "plotting",
            "sklearn",
            "model",
            "inference",
            "profiling",
            "diagnostics.term_diagnostics",
        )
    )
    assert _loaded_after("import superglm.distributional.api", libraries + code) == []


def test_tabmat_is_not_a_runtime_dependency_and_never_imported_on_fit_or_unpickle() -> None:
    """superglm declares no tabmat dependency and fits/unpickles without importing tabmat."""
    import tomllib

    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert not any(dep.lower().startswith("tabmat") for dep in deps)

    script = (
        "import lzma, pathlib, pickle, sys\n"
        "class _BlockTabmat:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'tabmat' or fullname.startswith('tabmat.'):\n"
        "            raise ModuleNotFoundError('tabmat blocked by test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTabmat())\n"
        "import numpy as np, pandas as pd\n"
        "from superglm import Categorical, Numeric, Spline, SuperGLM\n"
        "rng = np.random.default_rng(7)\n"
        "n = 9000\n"
        "X_cat = pd.DataFrame({\n"
        "    'x0': rng.normal(size=n), 'x1': rng.normal(size=n), 'x2': rng.normal(size=n),\n"
        "    'c0': pd.Categorical.from_codes(rng.integers(0, 140, size=n), [f'L{i}' for i in range(140)]),\n"
        "})\n"
        "y_cat = rng.poisson(1.0, size=n).astype(float)\n"
        "SuperGLM(family='poisson', features={'x0': Numeric(), 'x1': Numeric(), 'x2': Numeric(), 'c0': Categorical()}, separation='ignore').fit(X_cat, y_cat, max_iter=3)\n"
        "X_spl = pd.DataFrame({'s0': rng.uniform(0, 1, size=n), 's1': rng.uniform(0, 1, size=n)})\n"
        "SuperGLM(family='poisson', features={'s0': Spline(n_knots=8), 's1': Spline(n_knots=8)}, discrete=False).fit(X_spl, y_cat, max_iter=3)\n"
        "loaded = 0\n"
        "for path in sorted(pathlib.Path('tests/fixtures').rglob('*.pkl')):\n"
        "    with path.open('rb') as handle:\n"
        "        pickle.load(handle)\n"
        "    loaded += 1\n"
        "with lzma.open('tests/fixtures/saved_v0_45_0/held_level.pkl.xz', 'rb') as handle:\n"
        "    pickle.load(handle)\n"
        "assert loaded >= 35, loaded\n"
        "assert 'tabmat' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout


@pytest.mark.pins_behaviour
def test_scoring_a_saved_healthy_lss_needs_no_scalar_model_code(tmp_path):
    """Pin the cold scoring boundary when neither prediction API has a separation to disclose.

    Also pins that finite numeric columns are checked without importing scalar
    model code.
    """
    import numpy as np
    import pandas as pd

    from superglm import Numeric, SuperLSS, cat, term
    from superglm.distributional import NegativeBinomialLS

    rng = np.random.default_rng(1)
    X = pd.DataFrame({"lev": rng.choice(["A", "B", "C"], 400), "age": rng.integers(18, 90, 400)})
    y = rng.poisson(0.5 + 0.5 * (X["lev"] == "B"))
    family = NegativeBinomialLS()
    mean = family.mean(cat("lev"), term("age", Numeric()))
    model = SuperLSS(family, mean, family.theta()).fit(X, y)
    path = tmp_path / "healthy.pkl"
    path.write_bytes(pickle.dumps(model))
    watched = ("superglm.model", "superglm.model.separated_levels")
    for method in ("predict", "predict_parameters"):
        code = (
            "import pickle, pandas as pd\n"
            "from pathlib import Path\n"
            f"model = pickle.loads(Path({str(path)!r}).read_bytes())\n"
            f"model.{method}(pd.DataFrame({{'lev': ['A', 'B'], 'age': [30, 41]}}))"
        )
        assert _loaded_after(code, watched) == [], method


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("kind", ["SuperGLM", "SuperLSS"])
def test_predicting_with_a_saved_model_loads_nothing_that_works_out_errors(tmp_path, kind):
    """Pin lazy imports: calling ``predict`` on a saved model must not import prediction-error modules."""
    import numpy as np
    import pandas as pd

    from superglm import Categorical, GammaLS, SuperGLM, SuperLSS, cat

    X = pd.DataFrame({"level": ["A", "B", "C"] * 40})
    y = np.random.default_rng(1).gamma(3.0, 1.0 + (X["level"] == "B"))
    family = GammaLS()
    model = (
        SuperGLM(family="gamma", selection_penalty=0.0, features={"level": Categorical()})
        if kind == "SuperGLM"
        else SuperLSS(family, family.mean(cat("level")), family.scale())
    ).fit(X, y)
    path = tmp_path / "saved.pkl"
    path.write_bytes(pickle.dumps(model))
    code = (
        "import pickle, pandas as pd\n"
        "from pathlib import Path\n"
        f"model = pickle.loads(Path({str(path)!r}).read_bytes())\n"
        "model.predict(pd.DataFrame({'level': ['A', 'B']}))"
    )
    watched = (
        "superglm.inference.prediction_errors",
        "superglm.inference.undetermined",
        "superglm.distributional.link_predictors",
    )
    assert _loaded_after(code, watched) == []
