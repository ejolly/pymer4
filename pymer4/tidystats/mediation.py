"""Causal mediation analysis with R's `mediation <https://www.rdocumentation.org/packages/mediation>`_ package"""

import rpy2.robjects as ro
from rpy2.rinterface_lib.embedded import RRuntimeError

from .bridge import ensure_py_output, ensure_r_input

__all__ = ["mediate", "mediate_summary"]

# mediation::mediate() is called from the package's namespace, not through
# importr(). importr() attaches the package, and with it the packages mediation
# depends on (MASS, mvtnorm, sandwich); mvtnorm::standardize() then masks
# datawizard::standardize() in model formulas
_mediate_r = ro.r("mediation::mediate")

NOT_A_DATA_COLUMN = (
    "R did not find the column '{0}' in a model's data: check its spelling, and "
    "that the formulas use the column as it is, without a transform, e.g. x and "
    "not center(x). Make a transformed column with pymer4.expressions first"
)

# Messages of R errors with which mediate() refuses models or arguments, and
# what the user should change. mediate() raises these as ValueErrors, filling
# in {treat} and {mediator} with the columns the user passed
R_REFUSALS = {
    "'boot' must be 'FALSE' for models used": (
        "R's mediation package cannot bootstrap lmer or glmer models; use "
        "boot=False or boot='auto' for quasi-Bayesian intervals"
    ),
    "mediate does not support more than two levels per model": (
        "R's mediation package supports one grouping factor per model, "
        "e.g. (1 | g) but not (1 | g) + (1 | h)"
    ),
    # R raises this for an lm or glm mediator model with a mixed outcome model
    "groups do not match between mediator and outcome models": (
        "with a mixed outcome model R needs the mediator model to be an lmer or "
        "glmer model with the outcome model's grouping factor, or an lm or glm "
        "model fitted to one row per group whose data has the grouping column "
        "with the same group IDs"
    ),
    # R's error names the argument it looked up: `[.data.frame`(m.data, , treat)
    ", treat) : undefined columns selected": NOT_A_DATA_COLUMN.format("{treat}"),
    ", mediator) : undefined columns selected": NOT_A_DATA_COLUMN.format("{mediator}"),
}

# The R function below returns the table that summary() of a mediate() result
# prints. No R function returns it: print.summary.mediate() and
# print.summary.mediate.mer() build it only to print it, and broom::tidy()
# leaves out the total effect and the proportion mediated. So the expressions
# are copied from those two print methods (mediation 4.5.1); the comments name
# what each block copies.
_mediate_summary_r = ro.r(
    r"""
function(x) {
    # isLinear.y of print.summary.mediate.mer(): print.summary.mediate()'s
    # test plus its last clause, for lmer outcomes
    isLinear.y <- ((class(x$model.y)[1] %in% c("lm", "rq")) ||
        (inherits(x$model.y, "glm") && x$model.y$family$family == "gaussian" &&
            x$model.y$family$link == "identity") ||
        (inherits(x$model.y, "survreg") && x$model.y$dist == "gaussian") ||
        (inherits(x$model.y, "merMod") && x$model.y@call[[1]] == "lmer"))
    printone <- !x$INT && isLinear.y
    # smat and its row names, as in both print methods
    if (printone) {
        smat <- c(x$d1, x$d1.ci, x$d1.p)
        smat <- rbind(smat, c(x$z0, x$z0.ci, x$z0.p))
        smat <- rbind(smat, c(x$tau.coef, x$tau.ci, x$tau.p))
        smat <- rbind(smat, c(x$n0, x$n0.ci, x$n0.p))
        effect <- c("ACME", "ADE", "Total Effect", "Prop. Mediated")
    } else {
        smat <- c(x$d0, x$d0.ci, x$d0.p)
        smat <- rbind(smat, c(x$d1, x$d1.ci, x$d1.p))
        smat <- rbind(smat, c(x$z0, x$z0.ci, x$z0.p))
        smat <- rbind(smat, c(x$z1, x$z1.ci, x$z1.p))
        smat <- rbind(smat, c(x$tau.coef, x$tau.ci, x$tau.p))
        smat <- rbind(smat, c(x$n0, x$n0.ci, x$n0.p))
        smat <- rbind(smat, c(x$n1, x$n1.ci, x$n1.p))
        smat <- rbind(smat, c(x$d.avg, x$d.avg.ci, x$d.avg.p))
        smat <- rbind(smat, c(x$z.avg, x$z.avg.ci, x$z.avg.p))
        smat <- rbind(smat, c(x$n.avg, x$n.avg.ci, x$n.avg.p))
        effect <- c("ACME (control)", "ACME (treated)",
                    "ADE (control)", "ADE (treated)", "Total Effect",
                    "Prop. Mediated (control)", "Prop. Mediated (treated)",
                    "ACME (average)", "ADE (average)", "Prop. Mediated (average)")
    }
    data.frame(effect = effect, estimate = smat[, 1], conf.low = smat[, 2],
               conf.high = smat[, 3], p.value = smat[, 4], row.names = NULL)
}
"""
)

# pymer4's mixed fits differ from R's own in two ways that the mediation package
# trips on. lmer fits have lmerTest's class, and mediate() identifies models by
# class: it rejects lmerModLmerTest ("mediator model is not yet implemented").
# And fits made through rpy2 hold the fitting function itself, not its name, as
# the head of their call; print.summary.mediate.mer(), whose table
# _mediate_summary_r copies, compares that head with "lmer" and fails on a
# function. The R function below returns a copy that R's own lmer() or glmer()
# call would have made: the same fit as class lmerMod (without lmerTest's df
# slots) with the call's head set to the function's name. Other models are
# returned as they are.
_as_lme4_fit_r = ro.r(
    """
function(model) {
    if (!methods::is(model, "merMod")) return(model)
    if (methods::is(model, "lmerModLmerTest")) model <- methods::as(model, "lmerMod")
    model@call[[1]] <- as.name(if (methods::is(model, "glmerMod")) "glmer" else "lmer")
    model
}
"""
)


@ensure_r_input
def mediate(model_m, model_y, treat, mediator, **kwargs):
    """Estimate causal mediation effects from a mediator model and an outcome model using `mediation::mediate() <https://www.rdocumentation.org/packages/mediation/topics/mediate>`_. Arguments keep R's defaults, so intervals are quasi-Bayesian unless ``boot=True``. For reproducible results seed R's random number generator with :func:`pymer4.tidystats.set_seed` (R's ``set.seed()``) just before the call.

    Models can be `lm`, `glm`, `lmer` or `glmer`. R bootstraps only `lm` and `glm` models, and for mixed models supports one grouping factor per model. With a mixed outcome model the mediator model is either a mixed model with the same grouping factor or an `lm` or `glm` model fitted to one row per group, whose data has the grouping column with the same group IDs. ``mediate()`` identifies a model by its class and does not recognise lmerTest's class, and :func:`mediate_summary` reads the function a mixed model's call names. So R gets a copy of each `lmer` or `glmer` model with lme4's class and a call that names ``lmer`` or ``glmer``; the model passed in is unchanged. For mixed models the result also holds the effects for each group (``d0.group``, ...).

    Args:
        model_m (R model | pymer4 model): the mediator model, e.g. ``m ~ x``
        model_y (R model | pymer4 model): the outcome model, which includes the mediator and the treatment, e.g. ``y ~ m + x``
        treat (str): name of the treatment column, used in both models
        mediator (str): name of the mediator column: the response of ``model_m`` and a predictor in ``model_y``
        **kwargs: passed to ``mediation::mediate()`` with R's names, e.g. ``boot``, ``sims``, ``covariates`` or ``**{"boot.ci.type": "bca", "control.value": 0, "treat.value": 1}``

    Returns:
        R ListVector: R's ``mediate`` object, which holds each effect, its interval and p-value, and its simulated or bootstrapped values (``d0``, ``d0.ci``, ``d0.p``, ``d0.sims``, ...). Pass it to :func:`mediate_summary` for a table

    Raises:
        ValueError: when R refuses the models or arguments, with R's error as the cause: ``boot=True`` with an `lmer` or `glmer` model; more than one grouping factor in a model; a mixed outcome model whose groups an `lm` or `glm` mediator model does not match; ``treat`` or ``mediator`` not found in a model's data, e.g. because the formula transforms it. Other R errors are raised as they are
    """
    try:
        return _mediate_r(
            _as_lme4_fit_r(model_m),
            _as_lme4_fit_r(model_y),
            treat=treat,
            mediator=mediator,
            **kwargs,
        )
    except RRuntimeError as error:
        r_message = str(error).strip()
        for refusal, what_to_change in R_REFUSALS.items():
            if refusal in r_message:
                what_to_change = what_to_change.format(treat=treat, mediator=mediator)
                raise ValueError(f"{what_to_change} (R: {r_message})") from error
        raise


@ensure_py_output
def mediate_summary(result):
    """The table R prints for `summary.mediate() <https://www.rdocumentation.org/packages/mediation/topics/summary.mediate>`_ and `summary.mediate.mer() <https://www.rdocumentation.org/packages/mediation/topics/summary.mediate.mer>`_, with R's rows and labels.

    For mixed models the table is R's default, the effects averaged over groups. R prints four rows (``ACME``, ``ADE``, ``Total Effect``, ``Prop. Mediated``) when the outcome model is linear and has no treatment-by-mediator interaction. Otherwise the effects depend on the treatment level and R prints ten: the ACME, ADE and proportion mediated under control, under treatment and averaged over the two, and the total effect.

    Args:
        result (R ListVector): result of :func:`mediate`

    Returns:
        DataFrame: one row per effect with ``effect``, ``estimate``, ``conf_low``, ``conf_high`` and ``p_value``
    """
    return _mediate_summary_r(result)
