"""
Mediation analysis with R's ``mediation`` package.
"""

from .tidystats import mediation as ts_mediation

__all__ = ["mediate"]


def mediate(
    model_m,
    model_y,
    treat,
    mediator,
    boot="auto",
    nboot=1000,
    conf_level=0.95,
    conf_method="perc",
    **kwargs,
):
    """Test whether the effect of a treatment on an outcome goes through a mediator. Uses `mediation::mediate() <https://www.rdocumentation.org/packages/mediation/topics/mediate>`_ and returns the table R prints for `summary.mediate() <https://www.rdocumentation.org/packages/mediation/topics/summary.mediate>`_.

    Fit two models to the same data: a mediator model (``m ~ x``) and an outcome model that includes the mediator and the treatment (``y ~ m + x``). The table has:

    - ``ACME``: the average causal mediation effect, i.e. the indirect effect of the treatment through the mediator
    - ``ADE``: the average direct effect of the treatment, holding the mediator fixed
    - ``Total Effect``: ACME + ADE
    - ``Prop. Mediated``: ACME / Total Effect

    R returns these four rows when the outcome model is linear and has no treatment-by-mediator interaction. Otherwise, e.g. for a binomial outcome, the effects depend on the treatment level and R returns ten rows: the ACME, ADE and proportion mediated under control, under treatment and averaged over the two, and the total effect.

    Effects compare two values of the treatment, R's ``control.value = 0`` and ``treat.value = 1`` by default, so for a continuous treatment they are the effects of going from 0 to 1. Pass other values with ``**{"control.value": ..., "treat.value": ...}``.

    ``treat`` and ``mediator`` must name data columns that the formulas use as they are, without a transform such as ``center(x)``. Use R's ``set.seed()`` for reproducible results.

    Args:
        model_m (pymer4.models): the mediator model; fit first if it is not fitted
        model_y (pymer4.models): the outcome model; fit first if it is not fitted
        treat (str): name of the treatment column, used in both models
        mediator (str): name of the mediator column: the response of ``model_m`` and a predictor in ``model_y``
        boot (str | bool, optional): ``"auto"`` (default) or ``True`` for nonparametric bootstrap intervals, ``False`` for R's quasi-Bayesian intervals, which simulate the model coefficients from their sampling distribution
        nboot (int, optional): Number of bootstrap samples or simulations, R's ``sims``. Defaults to 1000.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_method (str, optional): Bootstrap interval type, R's ``boot.ci.type``: "perc" or "bca". Defaults to "perc".
        **kwargs: passed to ``mediation::mediate()`` with R's names, e.g. ``covariates``, ``robustSE`` or ``**{"control.value": 0, "treat.value": 1}``

    Returns:
        polars.DataFrame: one row per effect, with R's labels, in ``effect``, ``estimate``, ``conf_low``, ``conf_high`` and ``p_value``

    Raises:
        ValueError: if ``boot`` is not ``"auto"``, ``True`` or ``False``
    """
    if boot not in ("auto", True, False):
        raise ValueError(f"boot must be 'auto', True or False, not {boot!r}")

    for model in (model_m, model_y):
        if not model.fitted:
            model.fit()
    # R's messages from mediate(), e.g. "Running nonparametric bootstrap", go
    # to the outcome model
    model_y._route_r_output()

    if boot == "auto":
        boot = True

    result = ts_mediation.mediate(
        model_m,
        model_y,
        treat,
        mediator,
        boot=boot,
        sims=nboot,
        **{"conf.level": conf_level, "boot.ci.type": conf_method},
        **kwargs,
    )
    return ts_mediation.mediate_summary(result)
