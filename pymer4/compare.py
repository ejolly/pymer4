"""
Comparing models with R's ``anova()``.
"""

from polars import Float64, Series, col, when
from polars import selectors as cs
from .tidystats.bridge import importr

from .models import glmer, lmer
from .models.rconsole import print_r_output
from .tidystats.stats import anova, model_matrix
from .tidystats.tables import compare_anova_table

lib_base = importr("base")
lib_stats = importr("stats")
lib_lme4 = importr("lme4")

REML_NOTE = (
    "pymer4: compared the REML fits (anova(refit = FALSE)): every model is a "
    "REML fit with the same fixed effects\n"
)

__all__ = ["compare"]


def _n_params(m):
    """Number of parameters R counts for a model's log-likelihood"""
    return lib_base.attr(lib_stats.logLik(m.r_model), "df")[0]


def _is_mixed(m):
    """Whether a model has random effects"""
    return isinstance(m, (lmer, glmer))


def _reml_fits_of_same_fixed_effects(models):
    """Whether every model is a mixed model fit by REML with the same fixed-effects
    design matrix (``model.matrix()``: same columns, coding and rows)"""
    if not all(_is_mixed(m) for m in models):
        return False
    if not all(lib_lme4.isREML(m.r_model)[0] for m in models):
        return False
    first = model_matrix(models[0].r_model, unique=False)
    return all(model_matrix(m.r_model, unique=False).equals(first) for m in models[1:])


def compare(*models, pretty=False, test="auto", refit="auto"):
    """Compare 2 or more nested models with an F test or likelihood-ratio test. Uses the `anova <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/anova>`_ function in R, `lme4::anova.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/anova.merMod>`_ for mixed models.

    Mixed models must have the same levels and contrasts set with ``.set_factors()`` and ``.set_contrasts()``: lme4 compares models only if they were fit to the same data, and raises an error otherwise.

    R's messages and warnings from the comparison are printed, e.g. lme4's "refitting model(s) with ML (instead of REML)". They are kept in the first model's ``r_console`` after the messages of its last fit, replacing those of an earlier ``mediate()`` or ``compare()`` call. A model fit here prints its fit's messages itself.

    Args:
        *models (pymer4.models): models to compare; unfitted or bootstrapped models are refit first
        pretty (bool, optional): Return a great_tables table instead of a polars DataFrame. Defaults to False.
        test (str, optional): Test to use for comparing lm/glm models, e.g. 'F' or 'LRT'. Defaults to 'auto', which lets R choose: F tests for ``lm`` and for ``glm`` families with an estimated dispersion (gaussian, Gamma, quasi), likelihood-ratio tests for the others (e.g. binomial, poisson). When any model is an lmer/glmer model, lme4 performs the comparison using a likelihood-ratio test, reports AIC, BIC and log-likelihood itself, and orders models by their number of parameters
        refit (str | bool, optional): Whether lme4 refits REML fits of mixed models with ML before comparing them, passed to ``anova(refit=)``. ``"auto"`` (default) compares the REML fits when every model is a mixed model fit by REML and all share the same ``model.matrix()``, as when comparing random-effect structures. Otherwise it refits with ML. When ``"auto"`` compares the REML fits, a note says so with R's messages and in the table's subtitle. ``True`` or ``False`` overrides ``"auto"`` and adds no note. Ignored when no model is mixed

    Returns:
        result (polars.DataFrame or GreatTables): the model-comparison table, one row per model in R's order; the DataFrame starts with ``model``, each model's number in that order (as the pretty table numbers them), and ``formula``

    Raises:
        ValueError: if ``refit`` is not ``"auto"``, ``True`` or ``False``
    """
    if refit not in ("auto", True, False):
        raise ValueError(f"refit must be 'auto', True or False, not {refit!r}")

    # Refit if any models are not fit or were fit via different methods
    if not all(m.fitted for m in models) or any(
        m.result_boots is not None for m in models
    ):
        for m in models:
            m.fit()
    is_mixed = [_is_mixed(m) for m in models]
    # "auto" passes no test, so R chooses: F for lm and for glm families with an
    # estimated dispersion, likelihood-ratio for the others; lme4 always uses LRT
    test_arg = {} if test == "auto" else {"test": test}

    note = None
    # R's messages from anova(), e.g. lme4 refitting with ML, go to the first
    # model's log and are printed
    first_model = models[0]
    with print_r_output(first_model):
        if any(is_mixed):
            if refit == "auto":
                refit = not _reml_fits_of_same_fixed_effects(models)
                if not refit:
                    note = REML_NOTE
                    first_model.r_console.append(note)
            # lme4's anova() only runs when a mixed model is the first argument. It
            # calculates AIC, BIC and logLik itself (from ML refits of REML models
            # unless refit=False) and sorts rows by number of parameters, keeping
            # ties in argument order
            first_mixed = is_mixed.index(True)
            models = [
                models[first_mixed],
                *models[:first_mixed],
                *models[first_mixed + 1 :],
            ]
            # Names for R's table; without them lme4 warns that it can't find any
            names = [f"model{i}" for i in range(1, len(models) + 1)]
            out = anova(*models, refit=refit, **{"model.names": names}, **test_arg)
            models = sorted(models, key=_n_params)
        else:
            out = anova(*models, **test_arg)
            out = out.with_columns(
                # Float64 keeps these numeric for quasi families, which have none of them
                Series(stat, [m.diagnostics[stat].item() for m in models], Float64)
                for stat in ("AIC", "BIC", "logLik")
            )
    out = out.select(col("AIC", "BIC", "logLik"), cs.exclude(["AIC", "BIC", "logLik"]))

    # Handle non-numeric p-vals when we can't perform a test due to same number of
    # parameters
    pcol = out.columns[-1]
    out = out.with_columns(
        when(col(pcol).lt(0.0)).then(None).otherwise(col(pcol)).alias(pcol).cast(float)
    )

    if pretty:
        return compare_anova_table(out, *models, note=note)
    # models is in R's row order, which lme4 sorts by number of parameters;
    # numbered as the pretty table numbers them
    return out.insert_column(
        0, Series("formula", [m.formula for m in models])
    ).insert_column(0, Series("model", range(1, len(models) + 1)))
