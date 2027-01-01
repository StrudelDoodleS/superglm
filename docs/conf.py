"""Sphinx configuration for the superglm documentation.

Environment switches used by CI and the spike:

- ``SUPERGLM_DOCS_EXECUTE``: MyST-NB execution mode, default ``cache``.
  Pull-request builds set ``off``.
- ``SUPERGLM_DOCS_THEME``: theme name, default ``pydata_sphinx_theme``.
"""

from __future__ import annotations

import os
from importlib.metadata import version as _dist_version
from pathlib import Path

HERE = Path(__file__).resolve().parent

project = "superglm"
author = "Max Hicks"
copyright = "2026, Max Hicks"  # noqa: A001
release = _dist_version("superglm")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "numpydoc",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxext.rediraffe",
]

templates_path = ["_templates"]

exclude_patterns = [
    "_build",
    "_templates",
    "superpowers/**",
    "tutorials/*.ipynb",
    "**/.ipynb_checkpoints",
    "Thumbs.db",
    ".DS_Store",
]

# MyST Markdown
myst_enable_extensions = [
    "amsmath",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "substitution",
]
myst_heading_anchors = 3

# MyST-NB execution
nb_execution_mode = os.environ.get("SUPERGLM_DOCS_EXECUTE", "cache")
nb_execution_cache_path = str(HERE / "_build" / ".jupyter_cache")
nb_execution_timeout = 900
nb_execution_raise_on_error = True
nb_execution_excludepatterns = ["examples/*.ipynb", "*/examples/*.ipynb", "**/examples/*.ipynb"]
nb_merge_streams = True

# docs/examples/mtpl2_frequency_walkthrough.ipynb carries two stored figures in
# ``application/vnd.plotly.v1+json``, a MIME type MyST-NB has no renderer for.
# The pages are excluded from execution, so the stored outputs are what they are;
# suppress the per-output notice rather than rewriting the committed notebook.
suppress_warnings = ["mystnb.unknown_mime_type"]
# Glue data exists only once a page has executed. The pull-request build runs
# with execution off (module docstring), so every ``glue:figure`` paste on an
# executed page finds nothing there by design; executed builds still fail on a
# missing key, and tests/docs/test_conventions.py pins each paste to a glue
# call on its own page.
if nb_execution_mode == "off":
    suppress_warnings.append("mystnb.glue")

# API reference
autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
# SuperGLM documents its constructor parameters on __init__, in numpydoc form;
# the default "class" content would drop that block from the class page.
autoclass_content = "both"
# Wrap long signatures one parameter per line; SuperGLM has 25 constructor
# arguments and a single-line signature is unreadable.
maximum_signature_line_length = 88
autodoc_default_options = {"show-inheritance": True}
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
numpydoc_xref_param_type = False

# Inventories are read from the copies in docs/_intersphinx, never fetched, so a site
# that does not answer cannot fail a -W build; links still point at each site.
# Refresh the copies with `docs/_intersphinx/refresh.sh`.
_INTERSPHINX = {
    "python": "https://docs.python.org/3",
    "numpy": "https://numpy.org/doc/stable",
    "scipy": "https://docs.scipy.org/doc/scipy",
    "pandas": "https://pandas.pydata.org/docs",
    "sklearn": "https://scikit-learn.org/stable",
    "matplotlib": "https://matplotlib.org/stable",
}
intersphinx_mapping = {
    name: (url, f"_intersphinx/{name}-objects.inv") for name, url in _INTERSPHINX.items()
}

nitpicky = True
# Docstring type shorthands that are prose, not importable objects, followed
# by the types that are real but have no reference page. Extend only with
# entries the build reports, and name every dotted path you add.
nitpick_ignore_regex = [
    ("py:class", r"array[-_]like"),
    ("py:class", r"ArrayLike"),
    ("py:class", r"callable"),
    ("py:class", r"optional"),
    ("py:class", r"default .*"),
    ("py:class", r"(list|dict|tuple|sequence|iterable|mapping) of .*"),
    ("py:class", r"DataFrame|Series|ndarray"),
    ("py:class", r"(numpy\._typing\._array_like\.)?NDArray"),
    ("py:class", r"FrameLike"),
    # Real classes that ``superglm.__all__`` does not export, so autosummary
    # never makes a page for them and a reference can never bind. Base classes
    # and internal record/alias types, each referenced from a public
    # docstring's annotations: ``Distribution`` (family base), ``Point`` (base of
    # ``TermPoint``), ``Link`` (link-function base), ``Penalty`` (penalty base),
    # ``PIRLSResult`` (solver return record), ``FeatureSpec`` (typing alias),
    # ``DiagnosticFinding`` / ``FitWorkProfile`` / ``JsonValue``
    # (fit-report records and their JSON alias), ``ResponseBounds`` (the
    # bounded-row record read by a family's ``censored_recession``),
    # ``ShapeConstraintCertificate`` (the span-wise certificate taken and
    # returned by a shape repair), ``RuledTerm`` (base of ``Categorical`` and
    # ``Piecewise``), and ``CovarianceChoice`` (the type alias for
    # ``SuperLSS`` covariance choices).
    (
        "py:class",
        r"superglm\.(diagnostics\.fit_report\.(DiagnosticFinding|FitWorkProfile"
        r"|JsonValue)|distributional\.observation\.ResponseBounds"
        r"|constraints\.ShapeConstraintCertificate|features\.constraint\.RuledTerm"
        r"|distributional\.posterior\.CovarianceChoice"
        r"|distributions\.Distribution|features\.points\.Point|links\.Link"
        r"|penalties\.base\.Penalty|solvers\.pirls\.PIRLSResult"
        r"|types\.FeatureSpec)",
    ),
    # The records a ``SandwichCovariance`` carries: the fit it is bound to, its
    # coefficient blocks, the directions the fit does not determine, and its
    # work counts. Internal by design, so no page.
    (
        "py:class",
        r"superglm\.inference\._sandwich_core\.(FitBinding|CoefficientBlock"
        r"|UndeterminedDirections|SandwichTelemetry)",
    ),
    # One parameter's moves inside an ``Explanation``, read through its ``table()``.
    # Internal by design, so no page.
    ("py:class", r"superglm\.inference\.explanation\.ParameterMoves"),
    # What ends a rule's stretch: a number, a level or a change point. The alias of
    # ``ConstraintSpec``'s annotations, not exported, so no page.
    ("py:class", r"superglm\.features\.constraint\.End"),
    # Private row records behind ``ModelSummary``; private by design, so they
    # get no page and no cross-reference target.
    ("py:class", r"_(CoefRow|BasisDetailRow)"),
    # The repairers' annotations name the certificate unqualified as well.
    ("py:class", r"ShapeConstraintCertificate"),
    # Display helper for summary levels; not exported, so no page.
    ("py:class", r"SummaryLevelDisplay"),
    # ``Splice.summary``'s return record. Like ``SuperLSS.summary``'s table it
    # is not exported, so it has no page.
    ("py:class", r"superglm\.distributional\.splice\.SpliceSummary"),
    # Private declared-family bases shown by inheritance on LomaxLSS, LogLogisticLSS, GB2LSS,
    # SHASHLSS and GammaMixtureLSS. These implementation classes have no reference pages.
    (
        "py:class",
        r"superglm\.distributional\.families\._declared\.Declared"
        r"(ScalarFamily|DistributionMixin|PredictionMixin|InformationMixin"
        r"|ShortfallMixin|WindowMixin|DirectionsMixin)",
    ),
    # The private bases that give a ``SuperLSS`` family its compiled rows and natural derivatives.
    (
        "py:class",
        r"superglm\.distributional\.families\._compiled_rows\.(Compiled(Third)?Rows|NaturalDerivatives)",
    ),
    # NumPy scalar types and the private array-like alias: numpy's inventory
    # carries no page for them, so an annotation can never bind.
    ("py:class", r"numpy\.(float64|int64)"),
    ("py:class", r"numpy\._typing\._array_like\.ArrayLike"),
    # Abbreviated module alias used in hand-written docstring type lines.
    ("py:class", r"pd\.(DataFrame|Series)"),
    # numpydoc splits a type line at the first comma, so a subscripted generic
    # arrives truncated (``dict[str``) and is not a name at all.
    ("py:class", r"(dict|tuple|list|set|frozenset|collections\.abc\.Mapping)\[.*"),
    ("py:obj", r"typing\.Literal\[.*"),
    # Third-party objects named without their module in a type line:
    # matplotlib's ``Figure`` and ``Axes``, and ``pathlib``'s ``Path``.
    ("py:class", r"^(Figure|Axes|Path)$"),
    # Bare spellings of the internal types dispositioned just below, as they
    # appear in hand-written type lines: ``Link`` (link base), ``TermInput``
    # (term alias), ``GroupSlice`` (design-matrix record), ``_SplineBase``,
    # and the bounded-observation aliases ``BoundPair`` and ``CensoredRows``.
    ("py:class", r"^(Link|TermInput|GroupSlice|_SplineBase|BoundPair|CensoredRows)$"),
    # Internal implementation types that ``superglm.__all__`` does not export,
    # so autosummary makes no page and a reference can never bind: the
    # distributional engine's family plans, parameter predictors, fit results
    # and check records under ``superglm.distributional`` (including
    # ``SuperLSSTrainingTelemetry``, and ``kernels.gamma.GammaCurvatureState``,
    # the row state ``GammaLS``'s curvature methods pass between a fit's
    # derivative passes); the design-matrix records
    # ``DiscreteTensorBuildResult`` / ``GroupInfo`` / ``GroupSlice`` /
    # ``TensorMarginalInfo`` under ``superglm.types``; ``EagerFrame``;
    # ``InteractionSpec`` and the ``TermInput`` alias under ``superglm.terms``;
    # the spline base classes and ``StructuralContrastRow`` under
    # ``superglm.features``; ``Flavor`` under ``superglm.penalties.base``; the
    # profile ``Interval`` record under ``superglm.profiling._scalar``;
    # ``BregmanScore`` under ``superglm.evaluation._bregman`` and the
    # ``LadderRung`` / ``NamedLawLine`` element records under
    # ``superglm.evaluation.ladder``; and the
    # editor's records under ``superglm.editor``: ``EditMaterializationRequest``
    # (``evaluation_cache``), ``EvaluationDataset`` (``evaluation``),
    # ``OrderedSplineGeometry`` (``controls``), and the timeline's
    # ``PendingStep`` and ``StructuralStep`` (``_types``), which
    # ``EditorSession``'s signatures name.
    (
        "py:class",
        r"superglm\.("
        + "distributional\\.(api\\.SuperLSSTrainingTelemetry|binding\\.ParameterInput|checks\\.(binned\\.BinnedCheck(2D)?|calibration\\.(ActualExpected|CalibrationPayload)|compare\\.Comparison)|families\\.(box_cox_t\\._LogNormalStart|_predictors\\.(BetaPredictors|DfPredictor|ExtraZeroPredictor|LocationPredictor|MeanPredictor|MixturePredictors|PowerPredictor|ScalePredictor|ShapePredictor|SkewPredictor|TailPredictor|ThetaPredictor|TweediePredictors|ZeroPredictor)|gamma_mixture\\._MeanAlone|student_t\\._NormalStart|zeros\\._Zero(Family|Inflated))|family\\.(DistributionalFamily|FamilyLikelihoodPlan|InitialParameterState|ParameterSupport)|model\\.DenseDistributionalModel|posterior\\.PosteriorDraws|residuals\\.ResidualSet|results\\.fit\\.DistributionalFitResult|surfaces\\.(DensityFan|Portfolio|RiskCurves|Spread)|row_law\\.DistributionCurve|thresholds\\.(MeanExcessFigure|TailLine)|terms\\.(ParameterTermEffect|TermTest)|timing\\.FitPhaseRecorder|kernels\\.(_declared_adapter\\.ScalarJetResult|gamma\\.GammaCurvatureState))"
        r"|types\.(DiscreteTensorBuildResult|GroupInfo|GroupSlice"
        r"|TensorMarginalInfo)"
        r"|_frame\.EagerFrame"
        r"|terms\.(InteractionSpec|TermInput)"
        r"|features\.(piecewise\.StructuralContrastRow|spline\._(B?SplineBase|IntegratedPenaltySpline))"
        r"|penalties\.base\.Flavor"
        r"|profiling\._scalar\.Interval"
        r"|evaluation\.(_bregman\.BregmanScore|ladder\.(LadderRung|NamedLawLine))"
        r"|editor\.(evaluation_cache\.EditMaterializationRequest"
        r"|evaluation\.EvaluationDataset|controls\.OrderedSplineGeometry"
        r"|_types\.(PendingStep|StructuralStep)))",
    ),
    # The ``superglm.families`` module page summarises its factory functions;
    # they are module members rather than exported names, so they get no page.
    ("py:obj", r"superglm\.families\.(binomial|gamma|gaussian|nb2|poisson|tweedie)"),
]

# Redirects from the MkDocs site's URLs
rediraffe_redirects = "redirects.txt"

# HTML
html_theme = os.environ.get("SUPERGLM_DOCS_THEME", "pydata_sphinx_theme")
html_title = "superglm"
html_static_path = ["_static", "images"]
html_favicon = "images/logo.png"
html_css_files = [
    "https://fonts.googleapis.com/css2?family=Bangers&family=Source+Sans+3:wght@400;600&family=IBM+Plex+Mono:wght@400;500&display=swap",
    "custom.css",
]
html_js_files = [
    "marked-chart.js",
]
html_sidebars = {"index": []}
# The sources are on GitHub; this drops 27 MB from the published site.
html_copy_source = False
html_show_sourcelink = False
html_context = {
    "github_user": "StrudelDoodleS",
    "github_repo": "superglm",
    "github_version": "master",
    "doc_path": "docs",
}

if html_theme == "pydata_sphinx_theme":
    html_theme_options = {
        "logo": {
            "image_light": "_static/logo.png",
            "image_dark": "_static/logo.png",
            "text": "superglm",
        },
        "icon_links": [
            {
                "name": "GitHub",
                "url": "https://github.com/StrudelDoodleS/superglm",
                "icon": "fa-brands fa-github",
            },
            {
                "name": "PyPI",
                "url": "https://pypi.org/project/superglm/",
                "icon": "fa-brands fa-python",
            },
        ],
        "navbar_align": "left",
        "header_links_before_dropdown": 8,
        "show_toc_level": 2,
        # Depth 3 renders the reference sidebar as section page, task group,
        # member: SuperGLM > Fit > fit_reml. The generated member pages are
        # children of the group pages, so they show only when their group is
        # open; the smaller reference pages show their classes as one collapsed
        # level. Depth 1 was tried first and hid the second level site-wide.
        "navigation_depth": 3,
        "use_edit_page_button": False,
        "footer_start": ["copyright"],
        "footer_end": [],
    }

copybutton_exclude = ".linenos, .gp, .go"


def _resolve_lazy_data_docstring(app, what, name, obj, options, lines) -> None:
    """Use the defining module's ``#:`` comment for lazily re-exported data constants."""
    if what != "data" or "." not in name:
        return
    mod_name, attr_name = name.rsplit(".", 1)
    if mod_name != "superglm":
        return
    from sphinx.pycode import ModuleAnalyzer

    import superglm

    for origin_mod, exported in superglm._LAZY_EXPORTS.items():
        if attr_name in exported:
            analyzer = ModuleAnalyzer.for_module(origin_mod)
            analyzer.analyze()
            doc = analyzer.attr_docs.get(("", attr_name))
            if doc:
                lines[:] = doc
            return


def setup(app) -> None:
    app.connect("autodoc-process-docstring", _resolve_lazy_data_docstring)
