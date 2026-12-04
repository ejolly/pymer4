"""
Pymer4 model types.
"""

import numpy as np
from polars import col, when
from polars import selectors as cs
from rpy2.robjects.packages import importr

from ..tidystats.stats import anova
from ..tidystats.tables import compare_anova_table
from .glm import glm
from .glmer import glmer
from .lm import lm
from .lmer import lmer
from .skmer import skmer

lib_base = importr("base")
lib_stats = importr("stats")

__all__ = ["lm", "glm", "lmer", "glmer", "skmer", "compare"]


def _n_params(m):
    """Number of parameters R counts for a model's log-likelihood"""
    return lib_base.attr(lib_stats.logLik(m.r_model), "df")[0]


def compare(*models, as_dataframe=False, test="auto"):
    """Compare 2 or more models using an F-test or Likelihood-Ratio-Test. Uses the `anova <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/anova>`_ function in R.

    Args:
        *models (pymer4.models): models to compare; unfitted or bootstrapped models are refit first
        as_dataframe (bool, optional): Return a dataframe instead of a table. Defaults to False.
        test (str, optional): Test to use for comparing lm/glm models, e.g. 'F' or 'LRT'. Defaults to 'auto', which is 'F' unless any model is an lmer/glmer model, in which case lme4 performs the comparison using a likelihood-ratio test, refits REML models with ML and reports AIC, BIC and log-likelihood from those refits, and orders models by their number of parameters

    Returns:
        result (polars.DataFrame or GreatTables): A dataframe with the model comparison results
    """

    # Refit if any models are not fit or were fit via different methods
    if not all(m.fitted for m in models) or any(
        m.result_boots is not None for m in models
    ):
        for m in models:
            # Drop augmented columns
            m.data = m.data.select(m._data_cols)
            m.fit()
    is_mixed = [isinstance(m, (lmer, glmer)) for m in models]
    if test == "auto":
        test = "LRT" if any(is_mixed) else "F"

    if any(is_mixed):
        # lme4's anova() only runs when a mixed model is the first argument. It
        # calculates AIC, BIC and logLik itself (refitting REML models with ML) and
        # sorts rows by number of parameters, keeping ties in argument order
        first_mixed = is_mixed.index(True)
        models = [
            models[first_mixed],
            *models[:first_mixed],
            *models[first_mixed + 1 :],
        ]
        out = anova(*models, test=test)
        models = sorted(models, key=_n_params)
    else:
        out = anova(*models, test=test)
        out = out.with_columns(
            AIC=np.array([m.result_fit_stats["AIC"].item() for m in models]),
            BIC=np.array([m.result_fit_stats["BIC"].item() for m in models]),
            logLik=np.array([m.result_fit_stats["logLik"].item() for m in models]),
        )
    out = out.select(col("AIC", "BIC", "logLik"), cs.exclude(["AIC", "BIC", "logLik"]))

    # Handle non-numeric p-vals when we can't perform a test due to same number of
    # parameters
    pcol = out.columns[-1]
    out = out.with_columns(
        when(col(pcol).lt(0.0)).then(None).otherwise(col(pcol)).alias(pcol).cast(float)
    )

    return out if as_dataframe else compare_anova_table(out, *models)
