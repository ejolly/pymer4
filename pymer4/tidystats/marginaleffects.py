import rpy2.robjects as ro
from .bridge import importr
from .tibble import as_tibble
from .bridge import ensure_r_input, ensure_py_output

__all__ = ["avg_predictions", "avg_slopes"]

lib_base = importr("base")
lib_stats = importr("stats")
lib_marginaleffects = importr("marginaleffects")

# avg_predictions(hypothesis=) takes an R function of its own table of averages,
# whose argument has to be named x
_averages_on_link_scale = ro.r(
    """
    function(linkfun) {
        function(x) data.frame(term = seq_len(nrow(x)), estimate = linkfun(x$estimate))
    }
    """
)


def _with_used_columns(r_model):
    """The model with only its formula's columns as its data, set with `marginaleffects::set_modeldata() <https://www.rdocumentation.org/packages/marginaleffects/topics/get_modeldata>`_. marginaleffects refuses data with columns named like those of its results, e.g. ``group``, even if the model does not use them."""
    data = lib_marginaleffects.get_modeldata(r_model)
    # terms() replaces the . in y ~ . with the columns it stands for
    formula = lib_stats.terms(lib_stats.formula(r_model), data=data)
    used = lib_base.intersect(lib_base.names(data), lib_base.all_vars(formula))
    return lib_marginaleffects.set_modeldata(r_model, data.rx(True, used, drop=False))


def _rows_used(r_model):
    """The rows of the data the model was fit on. marginaleffects finds them itself unless the weights are a vector instead of a column, as pymer4 passes them; then it also averages over rows without a weight."""
    data = lib_marginaleffects.get_modeldata(r_model)
    used = lib_base.match(
        lib_base.rownames(lib_stats.model_frame(r_model)), lib_base.rownames(data)
    )
    return data.rx(used, True)


@ensure_py_output
@ensure_r_input
def avg_predictions(r_model, variables: dict, link_intervals: bool = False, **kwargs):
    """Average predictions over the rows the model was fit on with `marginaleffects::avg_predictions() <https://marginaleffects.com/man/r/predictions.html>`_. R predicts every row once for each combination of values in ``variables``, keeping the row's own values of the other predictors. marginaleffects refuses some column names, and returns wrong results or unclear errors for others, when the formula uses them: ``RESERVED_NAMES`` in ``pymer4/explore.py`` lists them and says why. This function does not check for them; ``model.explore(how="ame")`` does.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        variables (dict): predictor names and the values to set them to
        link_intervals (bool): compute intervals on the link scale and convert them to the response scale, as emmeans does, so that intervals of probabilities stay between 0 and 1. Only for a `glm` or `glmer`, with ``type="response"``. The averages and their standard errors and tests do not change. Default False gives R's default intervals, the average plus or minus 1.96 standard errors
        **kwargs: passed to ``avg_predictions()``, e.g. ``by`` (str/list) predictors to average within, ``type`` ("response" or "link"), or ``hypothesis`` (ndarray) contrasts between the averages, with one row per average and one column per contrast

    Returns:
        DataFrame: averages or contrasts, with tests and intervals
    """
    r_model = _with_used_columns(r_model)
    kwargs.setdefault("newdata", _rows_used(r_model))
    averages = as_tibble(
        lib_marginaleffects.avg_predictions(r_model, variables=variables, **kwargs)
    )
    if link_intervals:
        family = lib_stats.family(r_model)
        converted = lib_marginaleffects.avg_predictions(
            r_model,
            variables=variables,
            hypothesis=_averages_on_link_scale(family.rx2("linkfun")),
            transform=family.rx2("linkinv"),
            **kwargs,
        )
        averages = averages.with_columns(
            as_tibble(converted).select("conf_low", "conf_high")
        )
    return averages


@ensure_py_output
@ensure_r_input
def avg_slopes(r_model, variables: str, counterfactual: dict | None = None, **kwargs):
    """Average slopes over the rows the model was fit on with `marginaleffects::avg_slopes() <https://marginaleffects.com/man/r/slopes.html>`_. marginaleffects refuses some column names, and returns wrong results or unclear errors for others, when the formula uses them: ``RESERVED_NAMES`` in ``pymer4/explore.py`` lists them and says why. This function does not check for them; ``model.explore(how="ame")`` does.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        variables (str): continuous predictor whose slope is estimated
        counterfactual (dict | None, optional): predictor names and the values to set them to. `marginaleffects::datagrid() <https://marginaleffects.com/man/r/datagrid.html>`_ makes one copy of the data for each combination of values. Defaults to None, which uses the data as it is
        **kwargs: passed to ``avg_slopes()``, e.g. ``by`` (str/list) predictors to average within, ``type`` ("response" or "link"), or ``hypothesis`` (ndarray) contrasts between the averages, with one row per average and one column per contrast

    Returns:
        DataFrame: averages or contrasts, with tests and intervals
    """
    r_model = _with_used_columns(r_model)
    kwargs.setdefault("newdata", _rows_used(r_model))
    if counterfactual:
        # ensure_r_input made the dict an R list; datagrid() takes one argument per predictor
        values = dict(zip(counterfactual.names, counterfactual))
        kwargs["newdata"] = lib_marginaleffects.datagrid(
            model=r_model,
            newdata=kwargs["newdata"],
            grid_type="counterfactual",
            **values,
        )
    return as_tibble(
        lib_marginaleffects.avg_slopes(r_model, variables=variables, **kwargs)
    )
