from .bridge import importr
from .bridge import ensure_r_input

# These lme4 and reformulas functions are kept importable from here
from .lme4 import (  # noqa: F401
    glmer,
    fixef,
    ranef,
    lmer_control,
    glmer_control,
    bootMer,
    bootMer_ranef,
    is_singular,
    findbars,
    formula_variables,
    varcorr,
    ngrps,
)

__all__ = ["lmer"]

lib_lmerTest = importr("lmerTest")


@ensure_r_input
def lmer(*args, **kwargs):
    """Fit a linear-mixed-model using `lmer <https://www.rdocumentation.org/packages/lme4/topics/lmer>`_ and get inferential stats using `lmerTest <https://www.rdocumentation.org/packages/lmerTest/topics/lmerTest-package>`_

    Args:
        *args: passed to ``lmerTest::lmer()``: the model formula (str) and data (pl.DataFrame)
        **kwargs: passed to ``lmerTest::lmer()``, e.g. ``REML`` or ``control``

    Returns:
        model (R RS4): R model object
    """
    return lib_lmerTest.lmer(*args, **kwargs)
