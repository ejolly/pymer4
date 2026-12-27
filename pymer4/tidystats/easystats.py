import rpy2.robjects as ro

from .bridge import importr

from .bridge import R2numpy, ensure_py_output, ensure_r_input, to_dict
from .broom import _is_lmer_test

__all__ = [
    "report",
    "bootstrap_model",
    "model_performance",
    "model_performance_cv",
    "model_icc",
    "get_fixed_params",
    "get_param_names",
    "model_params",
    "coefficient_name",
    "is_mixed_model",
    "is_converged",
    "check_collinearity",
    "get_predicted",
]
# importr() attaches the package, so formulas can use its center(), standardize(),
# normalize() and rescale(). R applies them to new data with the training values
importr("datawizard")
report_lib = importr("report")
params = importr("parameters")
performance = importr("performance")
insight = importr("insight")
lib_base = importr("base")


@ensure_r_input
def report(r_model, **kwargs):
    """Generate a report for a model using the implementation in `easystats <https://easystats.github.io/report/reference/report.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        **kwargs: passed to ``report::report()``

    Returns:
        R report object; ``str()`` gives the text
    """
    return report_lib.report(r_model, **kwargs)


@ensure_py_output
@ensure_r_input
def bootstrap_model(r_model, nboot=1000, parallel="multicore", ncpus=4, **kwargs):
    """Generate bootstrap samples for model fixed effects coefficients using the implementation in `parameters::bootstrap_model <https://easystats.github.io/parameters/reference/bootstrap_model.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method. Defaults to "multicore".
        ncpus (int, optional): Number of CPUs to use, R's ``n_cpus``. Defaults to 4.
        **kwargs: passed to ``parameters::bootstrap_model()``

    Returns:
        DataFrame: bootstrapped coefficients, one row per bootstrap sample
    """
    out = params.bootstrap_model(
        r_model, parallel=parallel, n_cpus=ncpus, iterations=nboot, **kwargs
    )
    return out


@ensure_py_output
@ensure_r_input
def bootstrap_params(
    r_model,
    centrality="median",
    nboot=1000,
    parallel="snow",
    ncpus=4,
    **kwargs,
):
    """Generate bootstrapped summary statistics for model fixed effects coefficients using the implementation in `parameters::bootstrap_parameters <https://easystats.github.io/parameters/reference/bootstrap_parameters.html>`_. Does not return bootstrap samples.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        centrality (str, optional): Centrality measure, e.g. "median" or "mean". Defaults to "median".
        nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method. Defaults to "snow".
        ncpus (int, optional): Number of CPUs to use, R's ``n_cpus``. Defaults to 4.
        **kwargs: passed to ``parameters::bootstrap_parameters()``

    Returns:
        DataFrame: bootstrapped summary statistics, one row per parameter
    """
    out = params.bootstrap_parameters(
        r_model,
        centrality=centrality,
        parallel=parallel,
        n_cpus=ncpus,
        iterations=nboot,
        **kwargs,
    )
    return out


@ensure_py_output
@ensure_r_input
def check_collinearity(r_model, **kwargs):
    """Variance inflation factors using the implementation in `performance <https://easystats.github.io/performance/reference/check_collinearity.html>`_. A factor or other multi-column term gets one generalized VIF, as in ``car::vif``

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        **kwargs: passed to ``performance::check_collinearity()``

    Returns:
        DataFrame: one row per model term; R's NULL when the model has fewer than two terms
    """
    return performance.check_collinearity(r_model, **kwargs)


@ensure_py_output
@ensure_r_input
def model_performance(r_model, **kwargs):
    """Calculate model performance using the implementation in `performance::model_performance <https://easystats.github.io/performance/reference/model_performance.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        **kwargs: passed to ``performance::model_performance()``

    Returns:
        DataFrame: single-row table of performance indices
    """
    return performance.model_performance(r_model, **kwargs)


@ensure_py_output
@ensure_r_input
def model_performance_cv(r_model, method="holdout", stack=True, **kwargs):
    """Calculate cross-validated model performance using the implementation in `performance::performance_cv <https://easystats.github.io/performance/reference/performance_cv.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        method (str, optional): Method for cross-validation: "holdout", "k_fold" or "loo". Defaults to "holdout".
        stack (bool, optional): Whether to compute the indices once over the stacked held-out predictions (True) or per fold and then average (False). Defaults to True.
        **kwargs: passed to ``performance::performance_cv()``

    Returns:
        DataFrame: cross-validated performance indices
    """
    return performance.performance_cv(r_model, method=method, stack=stack, **kwargs)


@ensure_py_output
@ensure_r_input
def model_icc(r_model, by_group=False, **kwargs):
    """Calculate the intraclass correlation coefficient (ICC) for a model using the implementation in `performance::icc <https://easystats.github.io/performance/reference/icc.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        by_group (bool, optional): Whether to calculate the ICC for each grouping factor instead of the adjusted and unadjusted ICC of the model. Defaults to False.
        **kwargs: passed to ``performance::icc()``

    Returns:
        DataFrame: Table of ICCs
    """
    return performance.icc(r_model, by_group=by_group, **kwargs)


@ensure_py_output
@ensure_r_input
def get_fixed_params(r_model):
    """Get the fixed-effects parameters for a model using the implementation in `insight::get_parameters <https://easystats.github.io/insight/reference/get_parameters.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        DataFrame: fixed-effects parameter names and estimates
    """
    return insight.get_parameters(r_model, effects="fixed")


@ensure_r_input
def get_param_names(r_model):
    """Get the parameter names for a model using the implementation in `insight::find_parameters <https://easystats.github.io/insight/reference/find_parameters.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        tuple: Fixed and random parameter names
    """
    params_obj = insight.find_parameters(r_model)
    fixed_params = params_obj.rx2("conditional")
    fixed_params = list(fixed_params) if fixed_params else None
    random_params = params_obj.rx2("random")
    random_params = to_dict(random_params) if random_params else None
    return fixed_params, random_params


@ensure_py_output
@ensure_r_input
def model_params(r_model, **kwargs):
    """Get model parameters using the implementation in `parameters::model_parameters <https://easystats.github.io/parameters/reference/model_parameters.html>`_ and standardize names using the implementation in `insight::standardize_names <https://easystats.github.io/insight/reference/standardize_names.html>`_

    For ``lmer`` fits (lmerTest), ``ci_method`` defaults to ``"satterthwaite"``: Satterthwaite df, t tests and intervals, as everywhere in pymer4, whose mixed-model df are always Satterthwaite. ``parameters``' own default for these fits uses the residual df; pass ``ci_method="residual"`` for it. ``glmer`` fits keep ``parameters``' Wald z tests, and ``lm`` and ``glm`` fits its defaults.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        **kwargs: passed to ``parameters::model_parameters()``, e.g. ``effects`` ("fixed", "random" or "all"), ``exponentiate`` (bool) or ``ci_method``

    Returns:
        DataFrame: parameter estimates and inference statistics with broom-style column names
    """
    if _is_lmer_test(r_model) and "ci_method" not in kwargs:
        kwargs["ci_method"] = "satterthwaite"
    out = params.model_parameters(r_model, **kwargs)
    out = insight.standardize_names(out, style="broom")
    return out


@ensure_r_input
def coefficient_name(r_model, exponentiate=False):
    """The name R's `parameters::model_parameters() <https://easystats.github.io/parameters/reference/model_parameters.html>`_ gives a model's coefficients (its ``coefficient_name`` attribute), e.g. "Odds Ratio" for an exponentiated logistic model, "IRR" for an exponentiated poisson model, "Log-Odds" for a logistic model, and "Coefficient" when R has no special name, e.g. for ``lm`` or a probit model.

    Calls ``model_parameters(effects = "fixed", ci = NULL)``, which skips intervals and random effects: the name does not depend on them.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        exponentiate (bool, optional): the name of exponentiated coefficients. Defaults to False

    Returns:
        str: the coefficients' name
    """
    out = params.model_parameters(
        r_model, exponentiate=exponentiate, effects="fixed", ci=ro.NULL
    )
    return lib_base.attr(out, "coefficient_name")[0]


@ensure_py_output
@ensure_r_input
def get_predicted(r_model, data=None, conf_level=None, **kwargs):
    """Predictions with standard errors and confidence intervals using the implementation in `insight::get_predicted <https://easystats.github.io/insight/reference/get_predicted.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        data (DataFrame | None): rows to predict; None predicts the rows used in the fit
        conf_level (float | None): confidence level of the intervals, R's ``ci``, e.g. 0.95. Defaults to None, for predictions without standard errors and intervals
        **kwargs: passed to ``insight::get_predicted()``, e.g. ``predict`` ("expectation" or "link") or ``include_random`` (bool); arguments for R's ``predict`` method are passed on with their R names, e.g. ``**{"allow.new.levels": True}``

    Returns:
        DataFrame: ``Predicted``, and with ``conf_level`` also ``SE``, ``CI_low`` and ``CI_high``, one row per predicted row
    """
    if data is not None:  # R's own default (the rows used in the fit) otherwise
        kwargs["data"] = data
    if conf_level is not None:  # R's own default (no intervals) otherwise
        kwargs["ci"] = conf_level
    out = insight.get_predicted(r_model, **kwargs)
    # R returns the predictions as a vector, with SE and CI in an attribute;
    # as.data.frame() method puts them in one table
    return lib_base.as_data_frame(out)


@ensure_r_input
def is_mixed_model(r_model):
    """Check if a model is a mixed model using the implementation in `insight::is_mixed_model <https://easystats.github.io/insight/reference/is_mixed_model.html>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        bool: whether the model is a mixed model
    """
    return R2numpy(insight.is_mixed_model(r_model)).astype(bool)[0]


@ensure_r_input
def is_converged(r_model):
    """Check if a mixed model converged using the implementation in `insight::is_converged <https://easystats.github.io/insight/reference/is_converged.html>`_. insight checks only mixed models: it returns nothing usable for ``lm`` and no gradient for ``glm``.

    Args:
        r_model (R model | pymer4 model): `lmer` or `glmer` model

    Returns:
        tuple: Whether the model converged, and a message with that answer and the gradient R checked, e.g. ``Convergence status: FALSE (gradient: NA)``
    """
    convergence = insight.is_converged(r_model)
    did_converge = R2numpy(convergence).astype(bool)[0]
    status = "TRUE" if did_converge else "FALSE"
    gradient = lib_base.format(lib_base.attr(convergence, "gradient"), digits=3)[0]
    message = f"Convergence status: {status} (gradient: {gradient})"
    return did_converge, message
