"""
Comparing models with R's ``anova()``.
"""

from polars import Float64, Series, col
from polars import selectors as cs
from .tidystats.bridge import importr

from .models import glmer, lmer
from .models.rconsole import print_r_output
from .tidystats.broom import tidy_anova
from .tidystats.stats import model_matrix
from .tidystats.tables import compare_anova_table

lib_lme4 = importr("lme4")

REML_NOTE = (
    "pymer4: compared the REML fits (anova(refit = FALSE)): every model is a "
    "REML fit with the same fixed effects\n"
)

__all__ = ["compare"]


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
    first = model_matrix(models[0].r_model)
    return all(model_matrix(m.r_model).equals(first) for m in models[1:])


def compare(*models, pretty=False, test="auto", refit="auto", decimals=3, verbose=True):
    """Compare 2 or more nested models with an F test or likelihood-ratio test. Uses the `anova <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/anova>`_ function in R, `lme4::anova.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/anova.merMod>`_ for mixed models, and tidies its table with `broom::tidy() <https://broom.tidymodels.org/reference/tidy.anova.html>`_.

    Mixed models must have the same levels and contrasts set with ``.set_factors()`` and ``.set_contrasts()``: lme4 compares models only if they were fit to the same data, and raises an error otherwise.

    R's messages and warnings from the comparison, e.g. lme4's "refitting model(s) with ML (instead of REML)", and pymer4's notes are printed unless ``verbose=False``. They are kept in the first model's ``r_console`` after the messages of its last fit, replacing those of an earlier ``mediate()`` or ``compare()`` call. A model that is not fitted is fitted here with ``.fit(verbose=verbose)``, which prints its fit's messages itself; a fitted model is compared as it is, keeping its fit options and bootstrap results.

    Args:
        *models (pymer4.models): models to compare; a model that is not fitted is fitted with default arguments first
        pretty (bool, optional): Return a great_tables table instead of a polars DataFrame. Defaults to False.
        test (str, optional): Test to use for comparing lm/glm models, e.g. 'F' or 'LRT'. Defaults to 'auto', which lets R choose: F tests for ``lm`` and for ``glm`` families with an estimated dispersion (gaussian, Gamma, quasi), likelihood-ratio tests for the others (e.g. binomial, poisson). When any model is an lmer/glmer model, lme4 performs the comparison using a likelihood-ratio test, reports AIC, BIC and log-likelihood itself, and orders models by their number of parameters
        refit (str | bool, optional): Whether lme4 refits REML fits of mixed models with ML before comparing them, passed to ``anova(refit=)``. ``"auto"`` (default) compares the REML fits when every model is a mixed model fit by REML and all share the same ``model.matrix()``, as when comparing random-effect structures. Otherwise it refits with ML. When ``"auto"`` compares the REML fits, a note says so with R's messages and in the table's subtitle. ``True`` or ``False`` overrides ``"auto"`` and adds no note. Ignored when no model is mixed
        decimals (int, optional): number of decimal places in the pretty table. Defaults to 3.
        verbose (bool, optional): whether to print R's messages and pymer4's notes; they go to the first model's ``r_console`` either way. Defaults to True

    Returns:
        result (polars.DataFrame or GreatTables): the model-comparison table, one row per model in R's order. The DataFrame starts with ``model``, each model's number in that order (as the pretty table numbers them), ``formula``, ``AIC``, ``BIC`` and ``logLik``, followed by broom's columns for R's table: ``df_residual``, ``rss``, ``df``, ``sumsq``, ``statistic`` and ``p_value`` for ``lm``; ``df_residual``, ``residual_deviance``, ``df``, ``deviance``, ``statistic`` and ``p_value`` for ``glm``, where ``statistic`` is the F statistic; ``npar``, ``minus2logL``, ``statistic`` (chi-square), ``df`` and ``p_value`` when a model is mixed. For ``lm`` and ``glm``, R's chi-square tests have no ``statistic`` column, and other tests keep R's name for theirs, e.g. ``Rao`` or ``Cp``. Cells R leaves empty, e.g. the first model's test, are null. The pretty table has the headers R prints, e.g. ``Pr(>F)``

    Raises:
        ValueError: if ``refit`` is not ``"auto"``, ``True`` or ``False``
    """
    if refit not in ("auto", True, False):
        raise ValueError(f"refit must be 'auto', True or False, not {refit!r}")

    # R's anova() reads the fitted R models, so fitted models are used as they are
    for m in models:
        if not m.fitted:
            m.fit(verbose=verbose)
    is_mixed = [_is_mixed(m) for m in models]
    # "auto" passes no test, so R chooses: F for lm and for glm families with an
    # estimated dispersion, likelihood-ratio for the others; lme4 always uses LRT
    test_arg = {} if test == "auto" else {"test": test}

    # Each model's fit statistics, read here so that R's messages from computing
    # them go to that model's log
    fit_stats = [] if any(is_mixed) else [m.diagnostics for m in models]

    note = None
    # R's messages from anova(), e.g. lme4 refitting with ML, go to the first
    # model's log and are printed if verbose
    first_model = models[0]
    with print_r_output(first_model, verbose=verbose):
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
            out = tidy_anova(*models, refit=refit, **{"model.names": names}, **test_arg)
            # broom's term column holds each row's model name, in lme4's order
            models = [models[names.index(name)] for name in out["term"]]
        else:
            out = tidy_anova(*models, **test_arg)
            out = out.with_columns(
                # Float64 keeps these numeric for quasi families, which have none of them
                Series(stat, [stats[stat].item() for stats in fit_stats], Float64)
                for stat in ("AIC", "BIC", "logLik")
            )
    # term is lme4's model name or R's formula; model and formula replace it
    out = out.drop("term")
    out = out.select(col("AIC", "BIC", "logLik"), cs.exclude(["AIC", "BIC", "logLik"]))

    if pretty:
        return compare_anova_table(out, *models, decimals=decimals, note=note)
    # models is in R's row order, which lme4 sorts by number of parameters;
    # numbered as the pretty table numbers them
    return out.insert_column(
        0, Series("formula", [m.formula for m in models])
    ).insert_column(0, Series("model", range(1, len(models) + 1)))
