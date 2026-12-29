import copy
import functools


def fitted_once(build):
    """Cache ``build`` once per arguments and return a deep copy to each caller."""
    built = functools.cache(build)
    return functools.wraps(build)(lambda *args, **kwargs: copy.deepcopy(built(*args, **kwargs)))
