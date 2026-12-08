from numpy import ndarray
from rpy2.robjects.packages import importr
from .bridge import ensure_py_output, ensure_r_input
from rpy2.robjects import RS4, Formula, r
from .bridge import R2polars, R2numpy
import polars as pl

__all__ = [
    "lmer",
    "glmer",
    "fixef",
    "ranef",
    "lmer_control",
    "glmer_control",
    "bootMer",
    "bootMer_ranef",
    "is_singular",
    "findbars",
    "varcorr",
    "ngrps",
]

lib_lmerTest = importr("lmerTest")
lib_lmer = importr("lme4")
# lme4 2.0 moved findbars() to reformulas and deprecated its own copy
lib_reformulas = importr("reformulas")
lib_broom = importr("broom")
lib_base = importr("base")


@ensure_r_input
def lmer(*args, **kwargs):
    """Fit a linear-mixed-model using `lmer <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/lmer>`_ and get inferential stats using `lmerTest <https://www.rdocumentation.org/packages/lmerTest/versions/3.1-3/topics/lmerTest-package>`_

    Args:
        *args: passed to ``lmerTest::lmer()``: the model formula (str) and data (pl.DataFrame)
        **kwargs: passed to ``lmerTest::lmer()``, e.g. ``REML`` or ``control``

    Returns:
        model (R RS4): R model object
    """
    return lib_lmerTest.lmer(*args, **kwargs)


@ensure_r_input
def glmer(*args, **kwargs):
    """Fit a generalized linear-mixed-model using `glmer <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/glmer>`_

    Args:
        *args: passed to ``lme4::glmer()``: the model formula (str) and data (pl.DataFrame)
        **kwargs: passed to ``lme4::glmer()``, e.g. ``family``, an R glm `family <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/family>`_ object

    Returns:
        model (R RS4): R model object
    """
    return lib_lmer.glmer(*args, **kwargs)


@ensure_py_output
@ensure_r_input
def fixef(model, *args, **kwargs) -> ndarray:
    """Extract model fixed-effects using `fixef <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/fixef>`_

    Args:
        model (R model): `lmer` or `glmer` model
        *args: passed to ``lme4::fixef()``
        **kwargs: passed to ``lme4::fixef()``

    Returns:
        ndarray: fixed-effect estimates
    """
    return lib_lmer.fixef_merMod(model, *args, **kwargs)


@ensure_py_output
@ensure_r_input
def ranef(model, *args, **kwargs) -> ndarray:
    """Extract model random-effects/conditional-modes using `ranef <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/ranef>`_

    Args:
        model (R model): `lmer` or `glmer` model
        *args: passed to ``lme4::ranef()``
        **kwargs: passed to ``lme4::ranef()``

    Returns:
        DataFrame | list[DataFrame]: random effects per group level, with a ``level`` column; a list with one DataFrame per grouping factor when there are several
    """
    return lib_lmer.ranef_merMod(model, *args, **kwargs)


@ensure_r_input
def lmer_control(*args, **kwargs):
    """Build optimizer settings for ``lmer(..., control=...)`` with `lmerControl <https://www.rdocumentation.org/packages/lme4/topics/lmerControl>`_, e.g. ``lmer_control(optimizer="Nelder_Mead", optCtrl={"FtolAbs": 1e-8})``

    Args:
        *args: passed to ``lme4::lmerControl()``
        **kwargs: passed to ``lme4::lmerControl()``

    Returns:
        R lmerControl object
    """
    return lib_lmer.lmerControl(*args, **kwargs)


@ensure_r_input
def glmer_control(*args, **kwargs):
    """Build optimizer settings for ``glmer(..., control=...)`` with `glmerControl <https://www.rdocumentation.org/packages/lme4/topics/lmerControl>`_, e.g. ``glmer_control(optimizer="bobyqa", optCtrl={"maxfun": 1e5})``

    Args:
        *args: passed to ``lme4::glmerControl()``
        **kwargs: passed to ``lme4::glmerControl()``

    Returns:
        R glmerControl object
    """
    return lib_lmer.glmerControl(*args, **kwargs)


# TODO: Add support for returning coef(model) for BLUPs CIs
@ensure_r_input
def bootMer(
    model,
    nsim=1000,
    parallel="multicore",
    ncpus=4,
    conf_level=0.95,
    conf_method="perc",
    exponentiate=False,
    save_boots=True,
    **kwargs,
):
    """Bootstrap model parameters using `bootMer <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/bootMer>`_ Extracts fixed effects using ``fixef()`` and random-effects using ``broom.mixed::tidy()``

    Args:
        model (R model): `lmer` or `glmer` model
        nsim (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method. Defaults to "multicore".
        ncpus (int, optional): Number of cores to use. Defaults to 4.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_method (str, optional): Confidence interval method. Defaults to "perc".
        exponentiate (bool, optional): Whether to exponentiate the results. Defaults to False.
        save_boots (bool, optional): Whether to return the bootstrap samples as a DataFrame instead of the R ``boot`` object. Defaults to True.
        **kwargs: passed to ``lme4::bootMer()``, e.g. ``type`` or ``use_u``

    Returns:
        tuple: (cis, boots): confidence intervals per parameter as a DataFrame, and the bootstrap samples (DataFrame, one column per parameter) if ``save_boots=True``, otherwise the R ``boot`` object

    Raises:
        TypeError: if ``model`` is not an `lmer` or `glmer` model
    """
    if not isinstance(model, RS4):
        raise TypeError(
            "To perform bootstrapping on lm/glm models, use the boot() function"
        )
    r_string = """
            function(model){{
            # Get fixed effects
            fe <- fixef(model)
            re <- broom.mixed::tidy(model, effects="ran_pars")
            vc <- re$estimate
            names(vc) <- paste(re$term, re$group, sep="___")
            # lme4 >= 2.0 leaves the residual SD of GLMMs with a dispersion
            # parameter (e.g. Gamma) out of VarCorr(), so broom.mixed <= 0.2.9.7
            # drops it
            has_dispersion <- lme4::isGLMM(model) &&
                !(stats::family(model)$family %in% c("binomial", "poisson"))
            if (has_dispersion && !("Residual" %in% re$group)) {{
                vc <- c(vc, "sd__Observation___Residual" = stats::sigma(model))
            }}
            return(c(fe, vc))
            }}
            """
    extract_func = r(r_string)
    out = lib_lmer.bootMer(
        model, extract_func, nsim=nsim, parallel=parallel, ncpus=ncpus, **kwargs
    )
    cis = R2polars(
        lib_broom.tidy_boot(
            out,
            conf_int=True,
            conf_level=conf_level,
            conf_method=conf_method,
            exponentiate=exponentiate,
        )
    )

    if save_boots:
        boots = R2numpy(out.rx2("t"))
        boots = pl.DataFrame(boots, schema=cis["term"].to_list())
        return cis, boots

    return cis, out


@ensure_r_input
def bootMer_ranef(
    model,
    nsim=1000,
    parallel="multicore",
    ncpus=4,
    conf_level=0.95,
    conf_method="perc",
    **kwargs,
):
    """Bootstrap each group's random effects with `lme4::bootMer() <https://www.rdocumentation.org/packages/lme4/topics/bootMer>`_, summarized with `broom::tidy() <https://broom.tidymodels.org/reference/tidy.boot.html>`_.

    Each replicate returns the conditional modes,
    ``as.data.frame(lme4::ranef(x))$condval``, from `lme4::ranef() <https://www.rdocumentation.org/packages/lme4/topics/ranef>`_.
    Pass ``use_u=True`` to keep the fitted random effects in every replicate,
    so the intervals describe each group's offset. Use R's ``set.seed()`` for
    reproducible results.

    Args:
        model (R model): `lmer` or `glmer` model
        nsim (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method: "no", "multicore", or "snow". Defaults to "multicore".
        ncpus (int, optional): Number of cores to use. Defaults to 4.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_method (str, optional): Interval type: "perc", "basic", "norm", or "bca". Defaults to "perc".
        **kwargs: passed to ``lme4::bootMer()``, e.g. ``use_u`` or ``type``

    Returns:
        DataFrame: ``grpvar``, ``term``, ``grp``, ``std_error``, ``conf_low``,
        ``conf_high``, one row per row of ``as.data.frame(lme4::ranef(model))``,
        in that order
    """
    if not isinstance(model, RS4):
        raise TypeError("bootMer_ranef() needs an lmer or glmer model")
    # Written in R because bootMer() may run it on forked workers
    condval = r("function(x) as.data.frame(lme4::ranef(x))$condval")
    out = lib_lmer.bootMer(
        model, condval, nsim=nsim, parallel=parallel, ncpus=ncpus, **kwargs
    )
    cis = R2polars(
        lib_broom.tidy_boot(
            out, conf_int=True, conf_level=conf_level, conf_method=conf_method
        )
    )
    groups = R2polars(r["as.data.frame"](lib_lmer.ranef_merMod(model))).select(
        "grpvar", "term", "grp"
    )
    # tidy() keeps the statistic's order, which is ranef()'s row order
    return groups.with_columns(cis.select("std_error", "conf_low", "conf_high")).cast(
        {"grpvar": pl.String, "term": pl.String, "grp": pl.String}
    )


@ensure_r_input
def is_singular(model):
    """Check if a model is singular using the implementation in `lmerTest <https://www.rdocumentation.org/packages/lmerTest/versions/3.1-3/topics/isSingular>`_

    Args:
        model (R model): `lmer` or `glmer` model

    Returns:
        bool: whether the fit is singular
    """
    return R2numpy(lib_lmer.isSingular(model))[0] == 1


@ensure_r_input
def ngrps(model):
    """Number of levels of each grouping factor in the rows a mixed model used, from `lme4::ngrps() <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/ngrps>`_.

    Args:
        model (R model): `lmer` or `glmer` model

    Returns:
        dict: grouping factor to number of levels
    """
    counts = lib_lmer.ngrps(model)
    return {name: int(n) for name, n in zip(counts.names, counts)}


def findbars(formula):
    """Whether a formula has random-effect terms, from `reformulas::findbars() <https://www.rdocumentation.org/packages/reformulas/topics/findbars>`_.

    Args:
        formula (str): model formula

    Returns:
        bool: True if ``findbars()`` finds a term like ``(1 | group)``
    """
    return not lib_base.is_null(lib_reformulas.findbars(Formula(formula)))[0]


@ensure_r_input
def varcorr(model):
    """Variance components as a table: `as.data.frame(lme4::VarCorr()) <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/VarCorr>`_,
    with each row's grouping factor from `lme4::getME(model, "cnms") <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/getME>`_.

    Args:
        model (R model): `lmer` or `glmer` model

    Returns:
        DataFrame: ``grp``, ``group``, ``var1``, ``var2``, ``vcov``, ``sdcor``.
        ``grp`` is VarCorr()'s name, which repeats a grouping factor once per
        term (``Subject``, ``Subject.1``); ``group`` is the factor itself
        (``Subject`` for both) and ``Residual`` for the residual. Rows with a
        null ``var2`` are variances (``vcov``) and standard deviations
        (``sdcor``); the others are covariances and correlations.
    """
    components = lib_lmer.VarCorr_merMod(model)
    # names(VarCorr()) and names(cnms) list the terms in the same order
    factors = dict(
        zip(
            lib_base.names(components),
            lib_base.names(lib_lmer.getME(model, "cnms")),
        )
    )
    table = R2polars(lib_base.as_data_frame(components))
    return table.insert_column(1, table["grp"].replace(factors).alias("group"))
