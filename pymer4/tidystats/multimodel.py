from .bridge import importr
from .bridge import ensure_py_output, ensure_r_input
from .tibble import as_tibble
from .lmerTest import bootMer
from .stats import boot_lm
from rpy2.robjects import RS4, ListVector
import polars as pl

lib_stats = importr("stats")
lib_lmer = importr("lme4")
lib_base = importr("base")

__all__ = ["coef", "predict", "simulate", "confint", "boot"]


def _is_glm(r_model):
    """Whether an R model from ``lm()``/``glm()`` has R's ``glm`` class"""
    return "glm" in r_model.rclass


def _unsupported_model_error(model):
    """TypeError for input that is not an R or pymer4 model"""
    return TypeError(
        f"Expected an lm, glm, lmer or glmer model, got {type(model).__name__}"
    )


@ensure_py_output
@ensure_r_input
def coef(r_model, *args, **kwargs):
    """Extract coefficients from ``lm``, ``glm``, ``lmer`` or ``glmer`` models. Uses `lme4::coef.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/coef.merMod>`_ for linear-mixed-models and `stats::coef.lm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/coef.lm>`_ for linear models.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        *args: passed to the R ``coef`` method
        **kwargs: passed to the R ``coef`` method

    Returns:
        coefficients (ndarray or DataFrame): numpy array of coefficients (`lm` and `glm`) or polars DataFrame of BLUPs (`lmer` and `glmer`)

    Raises:
        TypeError: if ``r_model`` is not an R or pymer4 model
    """

    if isinstance(r_model, RS4):
        func = lib_lmer.coef_merMod
    elif isinstance(r_model, ListVector):
        func = lib_stats.coef
    else:
        raise _unsupported_model_error(r_model)

    return func(r_model, *args, **kwargs)


@ensure_py_output
@ensure_r_input
def predict(r_model, *args, **kwargs):
    """Generate predictions from a model given existing or new data. Uses `lme4::predict.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/predict.merMod>`_ for linear-mixed-models, `stats::predict.lm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/predict.lm>`_ for linear models, and `stats::predict.glm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/predict.glm>`_ for generalized linear models.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        *args: passed to the R ``predict`` method
        **kwargs: passed to the R ``predict`` method, e.g. ``newdata``, ``type``, ``se_fit``, ``interval``, or ``re_form``

    Returns:
        predictions (ndarray | DataFrame): numpy array of predictions, one per row of the model's data or ``newdata``, when R returns a vector. When R returns a list or a matrix, R's ``as.data.frame()`` of it, one row per prediction, with R's names and ``.`` as ``_``. With ``se_fit=True``: ``fit``, ``se_fit``, and ``df`` and ``residual_scale`` for `lm` or ``residual_scale`` for `glm`. With ``interval`` (`lm`): ``fit``, ``lwr``, ``upr``, or ``fit_fit``, ``fit_lwr``, ``fit_upr``, ``se_fit``, ... together with ``se_fit=True``. With ``type="terms"`` (`lm`, `glm`): one column per term

    Raises:
        TypeError: if ``r_model`` is not an R or pymer4 model
    """
    if isinstance(r_model, RS4):
        func = lib_lmer.predict_merMod
    elif isinstance(r_model, ListVector):
        # Calling the method rather than the generic predict(object, ...) lets
        # rpy2 translate underscore names of its formals, e.g. se_fit to se.fit
        func = lib_stats.predict_glm if _is_glm(r_model) else lib_stats.predict_lm
    else:
        raise _unsupported_model_error(r_model)
    predictions = func(r_model, *args, **kwargs)
    if lib_base.is_list(predictions)[0] or lib_base.is_matrix(predictions)[0]:
        return lib_base.as_data_frame(predictions)
    return predictions


@ensure_py_output
@ensure_r_input
def simulate(r_model, *args, **kwargs):
    """Simulate a new dataset from a model. Uses `lme4::simulate.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/simulate.merMod>`_ for linear-mixed-models, `stats::simulate.lm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/simulate.lm>`_ for linear and generalized linear models.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        *args: passed to the R ``simulate`` method, e.g. ``nsim``
        **kwargs: passed to the R ``simulate`` method, e.g. ``seed`` or ``re_form``

    Returns:
        dataset (DataFrame): polars DataFrame with number of columns = `nsim` (1 by default)

    Raises:
        TypeError: if ``r_model`` is not an R or pymer4 model
    """
    if isinstance(r_model, RS4):
        func = lib_lmer.simulate_merMod
    elif isinstance(r_model, ListVector):
        # stats has no simulate.glm(); simulate.lm() handles glm models too
        func = lib_stats.simulate
    else:
        raise _unsupported_model_error(r_model)
    return func(r_model, *args, **kwargs)


@ensure_r_input
def confint(r_model, *args, as_df=True, **kwargs):
    """Confidence intervals including via bootstrapping using `stats::confint <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/confint>`_ or `lme4::confint.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-37/topics/confint.merMod>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        *args: passed to the R ``confint`` method
        as_df (bool, optional): return a polars DataFrame instead of the R matrix. Defaults to True.
        **kwargs: passed to the R ``confint`` method, e.g. ``level`` or ``method``

    Returns:
        DataFrame | R matrix: lower and upper limits per parameter; the DataFrame's ``term`` column holds R's row names, e.g. ``.sig01`` and ``.sigma`` for the random-effect and residual SDs of a mixed model

    Raises:
        TypeError: if ``r_model`` is not an R or pymer4 model
    """

    if isinstance(r_model, RS4):
        func = lib_lmer.confint_merMod
    elif isinstance(r_model, ListVector):
        func = lib_stats.confint_glm if _is_glm(r_model) else lib_stats.confint_lm
    else:
        raise _unsupported_model_error(r_model)
    result = func(r_model, *args, **kwargs)
    if as_df:
        out = as_tibble(result)
        return out.insert_column(0, pl.Series("term", list(lib_base.rownames(result))))
    return result


@ensure_r_input
def boot(
    r_model,
    nboot=1000,
    parallel="multicore",
    ncpus=4,
    conf_level=0.95,
    conf_type="perc",
    **kwargs,
):
    """Bootstrap confidence intervals for a model: :func:`boot_lm` for `lm` and `glm` models (case resampling with `boot::boot() <https://www.rdocumentation.org/packages/boot/topics/boot>`_) and :func:`bootMer` for `lmer` and `glmer` models (parametric bootstrap with `lme4::bootMer() <https://www.rdocumentation.org/packages/lme4/topics/bootMer>`_). Use R's ``set.seed()`` for reproducible results.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method: "no", "multicore", or "snow". Defaults to "multicore".
        ncpus (int, optional): Number of cores to use. Defaults to 4.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_type (str, optional): Interval type: "perc", "basic" or "norm", and "bca" for `lm` and `glm` models only. Defaults to "perc".
        **kwargs: passed to :func:`bootMer` for `lmer` and `glmer` models; `lm` and `glm` models take none

    Returns:
        tuple: (cis, boots): confidence intervals per parameter and the bootstrap samples, as returned by :func:`boot_lm` or :func:`bootMer`

    Raises:
        TypeError: if ``r_model`` is not an `lm`, `glm`, `lmer`, or `glmer` model, or if ``kwargs`` are given for an `lm` or `glm` model
    """
    if isinstance(r_model, RS4):
        return bootMer(
            r_model,
            nboot=nboot,
            parallel=parallel,
            ncpus=ncpus,
            conf_level=conf_level,
            conf_type=conf_type,
            **kwargs,
        )
    elif isinstance(r_model, ListVector):
        if kwargs:
            raise TypeError(
                f"boot() takes no extra arguments for lm and glm models, got {list(kwargs)}"
            )
        return boot_lm(
            r_model,
            nboot=nboot,
            parallel=parallel,
            ncpus=ncpus,
            conf_level=conf_level,
            conf_type=conf_type,
        )
    raise _unsupported_model_error(r_model)
