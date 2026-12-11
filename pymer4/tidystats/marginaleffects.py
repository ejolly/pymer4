from rpy2.robjects.packages import importr
from .tibble import as_tibble
from .bridge import ensure_r_input, ensure_py_output

__all__ = ["avg_predictions", "avg_slopes"]

lib_marginaleffects = importr("marginaleffects")


@ensure_py_output
@ensure_r_input
def avg_predictions(model, variables: dict, **kwargs):
    """Average predictions over the rows of the data with `marginaleffects::avg_predictions() <https://marginaleffects.com/man/r/predictions.html>`_. Every row is predicted once for each combination of values in ``variables``, keeping its own values of the other predictors.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model
        variables (dict): predictor names and the values to set them to
        **kwargs: passed to ``avg_predictions()``, e.g. ``by`` (str/list) predictors to average within, ``type`` ("response" or "link"), or ``hypothesis`` (ndarray) contrasts between the averages, with one row per average and one column per contrast

    Returns:
        DataFrame: averages or contrasts, with tests and intervals
    """
    return as_tibble(
        lib_marginaleffects.avg_predictions(model, variables=variables, **kwargs)
    )


@ensure_py_output
@ensure_r_input
def avg_slopes(model, variables: str, counterfactual: dict | None = None, **kwargs):
    """Average slopes over the rows of the data with `marginaleffects::avg_slopes() <https://marginaleffects.com/man/r/slopes.html>`_.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model
        variables (str): continuous predictor whose slope is estimated
        counterfactual (dict | None, optional): predictor names and the values to set every row to, one copy of the data per combination, made by `marginaleffects::datagrid() <https://marginaleffects.com/man/r/datagrid.html>`_. Defaults to None, which leaves the data as it is
        **kwargs: passed to ``avg_slopes()``, e.g. ``by`` (str/list) predictors to average within, ``type`` ("response" or "link"), or ``hypothesis`` (ndarray) contrasts between the averages, with one row per average and one column per contrast

    Returns:
        DataFrame: averages or contrasts, with tests and intervals
    """
    if counterfactual:
        # ensure_r_input made the dict an R list; datagrid() takes one argument per predictor
        values = dict(zip(counterfactual.names, counterfactual))
        kwargs["newdata"] = lib_marginaleffects.datagrid(
            model=model, grid_type="counterfactual", **values
        )
    return as_tibble(
        lib_marginaleffects.avg_slopes(model, variables=variables, **kwargs)
    )
