from .bridge import importr
from .bridge import ensure_py_output, ensure_r_input
from .tibble import as_tibble
from .lmerTest import bootMer
from .stats import boot_lm
from rpy2.robjects import RS4, ListVector

lib_stats = importr("stats")
lib_lmer = importr("lme4")
lib_boot = importr("boot")
lib_broom = importr("broom")
lib_broom_mixed = importr("broom.mixed")

__all__ = ["coef", "predict", "simulate", "confint", "boot"]


def _is_glm(model):
    """Whether an R model from ``lm()``/``glm()`` has R's ``glm`` class"""
    return "glm" in model.rclass


def _unsupported_model_error(model):
    """TypeError for input that is not an R or pymer4 model"""
    return TypeError(
        f"Expected an lm, glm, lmer or glmer model, got {type(model).__name__}"
    )


@ensure_py_output
@ensure_r_input
def coef(model, *args, **kwargs):
    """Extract coefficients from ``lm``, ``glm``, ``lmer`` or ``glmer`` models. Uses `lme4::coef.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/coef.merMod>`_ for linear-mixed-models and `stats::coef.lm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/coef.lm>`_ for linear models.

    Args:
        model (R ListVector or RS4): R model
        *args: passed to the R ``coef`` method
        **kwargs: passed to the R ``coef`` method

    Returns:
        coefficients (ndarray or DataFrame): numpy array of coefficients (`lm` and `glm`) or polars DataFrame of BLUPs (`lmer` and `glmer`)

    Raises:
        TypeError: if ``model`` is not an R or pymer4 model
    """

    if isinstance(model, RS4):
        func = lib_lmer.coef_merMod
    elif isinstance(model, ListVector):
        func = lib_stats.coef
    else:
        raise _unsupported_model_error(model)

    return func(model, *args, **kwargs)


@ensure_py_output
@ensure_r_input
def predict(model, *args, **kwargs):
    """Generate predictions from a model given existing or new data. Uses `lme4::predict.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/predict.merMod>`_ for linear-mixed-models, `stats::predict.lm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/predict.lm>`_ for linear models, and `stats::predict.glm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/predict.glm>`_ for generalized linear models.

    Args:
        model (R ListVector or RS4): R model
        *args: passed to the R ``predict`` method
        **kwargs: passed to the R ``predict`` method, e.g. ``newdata``, ``type``, ``se_fit``, ``interval``, or ``re_form``

    Returns:
        predictions (ndarray | ListVector): numpy array of predictions same length as the model's data or input data; a 2d numpy array whose columns are R's ``fit``, ``lwr``, ``upr``, without their names, when ``interval`` is given; R's named list (``fit``, ``se.fit``, ...) as an rpy2 ``ListVector`` when ``se_fit=True``

    Raises:
        TypeError: if ``model`` is not an R or pymer4 model
    """
    if isinstance(model, RS4):
        func = lib_lmer.predict_merMod
    elif isinstance(model, ListVector):
        # Calling the method rather than the generic predict(object, ...) lets
        # rpy2 translate underscore names of its formals, e.g. se_fit to se.fit
        func = lib_stats.predict_glm if _is_glm(model) else lib_stats.predict_lm
    else:
        raise _unsupported_model_error(model)
    return func(model, *args, **kwargs)


@ensure_py_output
@ensure_r_input
def simulate(model, *args, **kwargs):
    """Simulate a new dataset from a model. Uses `lme4::simulate.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/simulate.merMod>`_ for linear-mixed-models, `stats::simulate.lm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/simulate.lm>`_ for linear and generalized linear models.

    Args:
        model (R ListVector or RS4): R model
        *args: passed to the R ``simulate`` method, e.g. ``nsim``
        **kwargs: passed to the R ``simulate`` method, e.g. ``seed`` or ``re_form``

    Returns:
        dataset (DataFrame): polars DataFrame with number of columns = `nsim` (1 by default)

    Raises:
        TypeError: if ``model`` is not an R or pymer4 model
    """
    if isinstance(model, RS4):
        func = lib_lmer.simulate_merMod
    elif isinstance(model, ListVector):
        # stats has no simulate.glm(); simulate.lm() handles glm models too
        func = lib_stats.simulate
    else:
        raise _unsupported_model_error(model)
    return func(model, *args, **kwargs)


@ensure_r_input
def confint(model, *args, as_df=True, **kwargs):
    """Confidence intervals including via bootstrapping using `stats::confint <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/confint>`_ or `lme4::confint.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/confint.merMod>`_

    Args:
        model (R ListVector or RS4): R model
        *args: passed to the R ``confint`` method
        as_df (bool, optional): return a polars DataFrame instead of the R matrix. Defaults to True.
        **kwargs: passed to the R ``confint`` method, e.g. ``level`` or ``method``

    Returns:
        DataFrame | R matrix: lower and upper limits per parameter

    Raises:
        TypeError: if ``model`` is not an R or pymer4 model
    """

    if isinstance(model, RS4):
        func = lib_lmer.confint_merMod
    elif isinstance(model, ListVector):
        func = lib_stats.confint_glm if _is_glm(model) else lib_stats.confint_lm
    else:
        raise _unsupported_model_error(model)
    result = func(model, *args, **kwargs)
    if as_df:
        return as_tibble(result)
    return result


@ensure_r_input
def boot(
    model,
    nboot=1000,
    parallel="multicore",
    ncpus=4,
    conf_level=0.95,
    conf_method="perc",
    **kwargs,
):
    """Bootstrap confidence intervals for a model: :func:`boot_lm` for `lm` and `glm` models (case resampling with ``boot::boot()``) and :func:`bootMer` for `lmer` and `glmer` models (parametric bootstrap with ``lme4::bootMer()``). Use R's ``set.seed()`` for reproducible results.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model
        nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method: "no", "multicore", or "snow". Defaults to "multicore".
        ncpus (int, optional): Number of cores to use. Defaults to 4.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_method (str, optional): Interval type: "perc", "basic", "norm", or "bca". Defaults to "perc".
        **kwargs: passed to :func:`bootMer` for `lmer` and `glmer` models

    Returns:
        tuple: (cis, boots): confidence intervals per parameter and the bootstrap samples, as returned by :func:`boot_lm` or :func:`bootMer`

    Raises:
        TypeError: if ``model`` is not an `lm`, `glm`, `lmer`, or `glmer` model
    """
    if isinstance(model, RS4):
        return bootMer(
            model,
            nsim=nboot,
            parallel=parallel,
            ncpus=ncpus,
            conf_level=conf_level,
            conf_method=conf_method,
            **kwargs,
        )
    elif isinstance(model, ListVector):
        return boot_lm(
            model,
            nboot=nboot,
            parallel=parallel,
            ncpus=ncpus,
            conf_level=conf_level,
            conf_method=conf_method,
        )
    raise _unsupported_model_error(model)
