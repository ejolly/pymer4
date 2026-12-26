"""
Mediation analysis with R's ``mediation`` package.
"""

from .models import glmer, lmer
from .models.rconsole import print_r_output
from .tidystats import mediation as ts_mediation
from .tidystats.base import set_seed

QUASI_BAYES_NOTE = (
    "pymer4: boot='auto' used quasi-Bayesian intervals (boot = FALSE): R's "
    "mediation package cannot bootstrap lmer or glmer models\n"
)

__all__ = ["mediate"]


def mediate(
    model_m,
    model_y,
    treat,
    mediator,
    boot="auto",
    nboot=1000,
    conf_level=0.95,
    conf_type="perc",
    control_value=0,
    treat_value=1,
    seed=None,
    verbose=True,
    **kwargs,
):
    """Test whether the effect of a treatment on an outcome goes through a mediator. Uses `mediation::mediate() <https://www.rdocumentation.org/packages/mediation/topics/mediate>`_ and returns the table R prints for `summary.mediate() <https://www.rdocumentation.org/packages/mediation/topics/summary.mediate>`_.

    Fit two models to the same data: a mediator model (``m ~ x``) and an outcome model that includes the mediator and the treatment (``y ~ m + x``). The table has:

    - ``ACME``: the average causal mediation effect, i.e. the indirect effect of the treatment through the mediator
    - ``ADE``: the average direct effect of the treatment, holding the mediator fixed
    - ``Total Effect``: ACME + ADE
    - ``Prop. Mediated``: the proportion of the total effect that is mediated: ACME / Total Effect when bootstrapping, the median of the simulated ratios otherwise

    R returns these four rows when the outcome model is linear and has no treatment-by-mediator interaction. Otherwise, e.g. for a binomial outcome, the effects depend on the treatment level and R returns ten rows: the ACME, ADE and proportion mediated under control, under treatment and averaged over the two, and the total effect.

    Effects compare two values of the treatment, ``control_value`` and ``treat_value``. R's defaults are 0 and 1, so for a continuous treatment they are the effects of going from 0 to 1. For a factor treatment the values are level names; pass them, because R otherwise compares the first two levels.

    Models can be ``lm``, ``glm``, ``lmer`` or ``glmer``. For mixed models R supports one grouping factor per model and quasi-Bayesian intervals only. With a mixed outcome model the mediator model is either a mixed model with the same grouping factor or an ``lm`` or ``glm`` model fitted to one row per group, whose data has the grouping column with the same group IDs. The table gives the effects averaged over groups; the effects for each group are in the R object that :func:`pymer4.tidystats.mediate` returns.

    ``treat`` and ``mediator`` must name data columns that the formulas use as they are, without a transform such as ``center(x)``. R's bootstrap needs the same of every variable: with a call anywhere in either formula, e.g. ``center(z)``, ``I(z^2)`` or ``log(y)``, it fails with ``object 'z' not found``. Make the column first with ``pymer4.expressions``, or use ``boot=False``. For reproducible results pass ``seed``, which seeds R's random number generator with :func:`pymer4.tidystats.set_seed` (R's ``set.seed()``) just before the simulation or bootstrap.

    R's messages and warnings from the call, e.g. that ``control_value`` and ``treat_value`` are not levels of a factor treatment and R compared its first two levels instead, and pymer4's notes are printed unless ``verbose=False``. They are kept in the outcome model's ``r_console`` after the messages of its last fit, replacing those of an earlier ``mediate()`` or ``compare()`` call. A model that is not fitted is fitted here with ``.fit(verbose=verbose)``, which prints its fit's messages itself; a fitted model is used as it is, keeping its fit options and bootstrap results.

    Args:
        model_m (pymer4.models): the mediator model; fitted with default arguments if it is not fitted
        model_y (pymer4.models): the outcome model; fitted with default arguments if it is not fitted
        treat (str): name of the treatment column, used in both models
        mediator (str): name of the mediator column: the response of ``model_m`` and a predictor in ``model_y``
        boot (str | bool, optional): ``True`` for nonparametric bootstrap intervals, ``False`` for R's quasi-Bayesian intervals, which simulate the model coefficients from their sampling distribution. ``"auto"`` (default) bootstraps when both models are ``lm`` or ``glm`` and uses quasi-Bayesian intervals when either is ``lmer`` or ``glmer``, which R cannot bootstrap, and then adds a note saying so to R's messages. R's own default is ``False``
        nboot (int, optional): Number of bootstrap samples or simulations, R's ``sims``. Defaults to 1000.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_type (str, optional): the type of bootstrap interval R computes, R's ``boot.ci.type``: ``"perc"`` (percentile) or ``"bca"`` (bias-corrected and accelerated). Used only when bootstrapping: quasi-Bayesian intervals are always the percentiles of the simulations, whichever type is given. Defaults to "perc".
        control_value (float | str, optional): the treatment value effects are compared from, R's ``control.value``: a number, or a level name for a factor treatment. Defaults to 0.
        treat_value (float | str, optional): the treatment value effects are compared to, R's ``treat.value``. Defaults to 1.
        seed (int, optional): seed for R's random number generator, set just before the simulation or bootstrap, for reproducible results. R's generator stays seeded afterwards, so later random draws in R follow from it, as after ``set.seed()``. Defaults to None, which leaves R's generator as it is
        verbose (bool, optional): whether to print R's messages and pymer4's notes; they go to ``r_console`` either way. Defaults to True
        **kwargs: passed to ``mediation::mediate()`` with R's names, e.g. ``covariates`` or ``robustSE``. R's ``sims``, ``conf.level`` and ``boot.ci.type`` are set by ``nboot``, ``conf_level`` and ``conf_type``

    Returns:
        polars.DataFrame: one row per effect, with R's labels, in ``effect``, ``estimate``, ``conf_low``, ``conf_high`` and ``p_value``

    Raises:
        ValueError: if ``boot`` is not ``"auto"``, ``True`` or ``False``
        ValueError: when R refuses the models or arguments, with R's error as the cause: ``boot=True`` with an ``lmer`` or ``glmer`` model; more than one grouping factor in a model; a mixed outcome model whose groups the mediator model does not match (it must be a mixed model with the same grouping factor, or an ``lm`` or ``glm`` model fitted to one row per group with the same group IDs); ``treat`` or ``mediator`` not found in a model's data, e.g. because the formula transforms it
    """
    if boot not in ("auto", True, False):
        raise ValueError(f"boot must be 'auto', True or False, not {boot!r}")

    for model in (model_m, model_y):
        if not model.fitted:
            model.fit(verbose=verbose)
    # R's messages from mediate(), e.g. "Running nonparametric bootstrap", go
    # to the outcome model's log and are printed if verbose
    with print_r_output(model_y, verbose=verbose):
        if boot == "auto":
            boot = not any(
                isinstance(model, (lmer, glmer)) for model in (model_m, model_y)
            )
            if not boot:
                model_y.r_console.append(QUASI_BAYES_NOTE)

        if seed is not None:
            set_seed(seed)
        result = ts_mediation.mediate(
            model_m,
            model_y,
            treat,
            mediator,
            boot=boot,
            sims=nboot,
            **{
                "conf.level": conf_level,
                "boot.ci.type": conf_type,
                "control.value": control_value,
                "treat.value": treat_value,
            },
            **kwargs,
        )
        return ts_mediation.mediate_summary(result)
