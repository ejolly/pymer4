"""Causal mediation analysis with R's `mediation <https://www.rdocumentation.org/packages/mediation>`_ package"""

import rpy2.robjects as ro

from .bridge import ensure_py_output, ensure_r_input, importr

__all__ = ["mediate", "mediate_summary"]

lib_mediation = importr("mediation")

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


@ensure_r_input
def mediate(model_m, model_y, treat, mediator, **kwargs):
    """Estimate causal mediation effects from a mediator model and an outcome model using `mediation::mediate() <https://www.rdocumentation.org/packages/mediation/topics/mediate>`_. Arguments keep R's defaults, so intervals are quasi-Bayesian unless ``boot=True``. Use R's ``set.seed()`` for reproducible results.

    Args:
        model_m (R model | pymer4 model): the mediator model, e.g. ``m ~ x``
        model_y (R model | pymer4 model): the outcome model, which includes the mediator and the treatment, e.g. ``y ~ m + x``
        treat (str): name of the treatment column, used in both models
        mediator (str): name of the mediator column: the response of ``model_m`` and a predictor in ``model_y``
        **kwargs: passed to ``mediation::mediate()`` with R's names, e.g. ``boot``, ``sims``, ``covariates`` or ``**{"boot.ci.type": "bca", "control.value": 0, "treat.value": 1}``

    Returns:
        R ListVector: R's ``mediate`` object, which holds each effect, its interval and p-value, and its simulated or bootstrapped values (``d0``, ``d0.ci``, ``d0.p``, ``d0.sims``, ...). Pass it to :func:`mediate_summary` for a table
    """
    return lib_mediation.mediate(
        model_m, model_y, treat=treat, mediator=mediator, **kwargs
    )


@ensure_py_output
def mediate_summary(result):
    """The table R prints for `summary.mediate() <https://www.rdocumentation.org/packages/mediation/topics/summary.mediate>`_ and `summary.mediate.mer() <https://www.rdocumentation.org/packages/mediation/topics/summary.mediate.mer>`_, with R's rows and labels.

    R prints four rows (``ACME``, ``ADE``, ``Total Effect``, ``Prop. Mediated``) when the outcome model is linear and has no treatment-by-mediator interaction. Otherwise the effects depend on the treatment level and R prints ten: the ACME, ADE and proportion mediated under control, under treatment and averaged over the two, and the total effect.

    Args:
        result (R ListVector): result of :func:`mediate`

    Returns:
        DataFrame: one row per effect with ``effect``, ``estimate``, ``conf_low``, ``conf_high`` and ``p_value``
    """
    return _mediate_summary_r(result)
