"""Built-in distributional families."""

_EXPORTS = {
    "BoxCoxTLSS": ("superglm.distributional.families.box_cox_t", "BoxCoxTLSS"),
    "DirichletLSS": ("superglm.distributional.families.dirichlet", "DirichletLSS"),
    "BoundedLogitLink": ("superglm.distributional.families._links", "BoundedLogitLink"),
    "ZeroCloglogLink": ("superglm.distributional.families._links", "ZeroCloglogLink"),
    "BetaLSS": ("superglm.distributional.families.beta", "BetaLSS"),
    "GammaLS": ("superglm.distributional.families.gamma", "GammaLS"),
    "GammaMixtureLSS": ("superglm.distributional.families.gamma_mixture", "GammaMixtureLSS"),
    "GaussianLS": ("superglm.distributional.families.gaussian", "GaussianLS"),
    "GB2LSS": ("superglm.distributional.families.gb2", "GB2LSS"),
    "GeneralizedGammaLSS": (
        "superglm.distributional.families.generalized_gamma",
        "GeneralizedGammaLSS",
    ),
    "GeneralizedParetoLSS": (
        "superglm.distributional.families.generalized_pareto",
        "GeneralizedParetoLSS",
    ),
    "LogNormalLS": ("superglm.distributional.families.log_normal", "LogNormalLS"),
    "LomaxLSS": ("superglm.distributional.families.lomax", "LomaxLSS"),
    "LogLogisticLSS": ("superglm.distributional.families.log_logistic", "LogLogisticLSS"),
    "MultinomialLSS": ("superglm.distributional.families.multinomial", "MultinomialLSS"),
    "LowerBoundedLogLink": (
        "superglm.distributional.families.gaussian",
        "LowerBoundedLogLink",
    ),
    "NegativeBinomialLS": (
        "superglm.distributional.families.negative_binomial",
        "NegativeBinomialLS",
    ),
    "NegativeBinomialPoissonBoundaryError": (
        "superglm.distributional.families.negative_binomial",
        "NegativeBinomialPoissonBoundaryError",
    ),
    "PoissonLS": ("superglm.distributional.families.poisson", "PoissonLS"),
    "StudentTLSS": ("superglm.distributional.families.student_t", "StudentTLSS"),
    "SHASHLSS": ("superglm.distributional.families.shash", "SHASHLSS"),
    "TweedieLSS": ("superglm.distributional.families.tweedie", "TweedieLSS"),
    "TwoPieceLogNormalLSS": (
        "superglm.distributional.families.two_piece",
        "TwoPieceLogNormalLSS",
    ),
    "TwoPieceNormalLSS": (
        "superglm.distributional.families.two_piece",
        "TwoPieceNormalLSS",
    ),
    "Hurdle": ("superglm.distributional.families.zeros", "Hurdle"),
    "ZINB": ("superglm.distributional.families.zeros", "ZINB"),
    "ZIP": ("superglm.distributional.families.zeros", "ZIP"),
    "ZIT": ("superglm.distributional.families.zeros", "ZIT"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    import importlib

    module_name, attribute_name = _EXPORTS[name]
    value = getattr(importlib.import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
