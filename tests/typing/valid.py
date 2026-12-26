from typing import assert_type

from superglm import (
    BoundOffset,
    BoundPredictor,
    BoundTerm,
    GaussianLS,
    SuperLSS,
    TweedieLSS,
    bind_predictor,
    cat,
    offset,
    s,
)

tweedie = TweedieLSS()
assert_type(s("age"), BoundTerm)
assert_type(tweedie.mu("age", cat("region")), BoundPredictor)
assert_type(bind_predictor(tweedie, "power"), BoundPredictor)
assert_type(SuperLSS(tweedie, tweedie.mu(s("age")), tweedie.phi(), tweedie.p()), SuperLSS)
gaussian = GaussianLS()
assert_type(gaussian.location("age"), BoundPredictor)
assert_type(SuperLSS(gaussian, gaussian.location("age"), gaussian.scale()), SuperLSS)
assert_type(offset("log_cover"), BoundOffset)
assert_type(SuperLSS(gaussian, location=s("age")), SuperLSS)
assert_type(
    SuperLSS(gaussian, location=[s("age"), cat("region"), offset("log_cover")], scale=[]),
    SuperLSS,
)
assert_type(
    SuperLSS(gaussian, gaussian.scale(), location=gaussian.location(link="log"), n_bins=64),
    SuperLSS,
)
