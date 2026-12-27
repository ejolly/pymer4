import numpy as np
import polars as pl
import rpy2.robjects as ro
from .bridge import importr
from .bridge import R2numpy, R2polars, ensure_r_input

__all__ = ["boot_lm"]

lib_boot = importr("boot")
lib_insight = importr("insight")
lib_broom = importr("broom")


@ensure_r_input
def boot_lm(
    r_model,
    nboot=1000,
    parallel="multicore",
    ncpus=4,
    conf_level=0.95,
    conf_type="perc",
):
    """Case-resampling bootstrap of an `lm` or `glm` model with `boot::boot <https://www.rdocumentation.org/packages/boot/topics/boot>`_, summarized with `boot::boot.ci <https://www.rdocumentation.org/packages/boot/topics/boot.ci>`_ and `broom::tidy() <https://broom.tidymodels.org/reference/tidy.boot.html>`_. Resamples the rows R used in the fit, recovered with `insight::get_data <https://easystats.github.io/insight/reference/get_data.html>`_. Each resample is refit with the model's `terms() <https://www.rdocumentation.org/packages/stats/topics/terms>`_, so formula transforms that depend on the data, such as ``scale(x)`` and ``poly(x, 2)``, keep the values they took on the original data, as in ``predict()``. Use R's ``set.seed()`` for reproducible results.

    Args:
        r_model (R model | pymer4 model): `lm` or `glm` model
        nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method: "no", "multicore", or "snow". Defaults to "multicore".
        ncpus (int, optional): Number of cores to use. Defaults to 4.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_type (str, optional): Interval type: "perc", "basic", "norm", or "bca". Defaults to "perc".

    Returns:
        tuple: (cis, boots): ``term``, ``statistic`` (the estimate), ``bias``, ``std_error``, ``conf_low`` and ``conf_high`` per coefficient, the first four from `broom::tidy() <https://broom.tidymodels.org/reference/tidy.boot.html>`_ of the bootstrap, and the bootstrap samples with one column per coefficient and one row per successful replicate. A replicate fails, and is left out of the intervals, the summary and the samples, when its refit raises an error or leaves a different set of coefficients aliased (``NA``) than the original fit, e.g. when a factor level is missing from the resample. A coefficient aliased in the original fit has no interval and null statistics

    Raises:
        ValueError: if ``conf_type`` is not one of the supported interval types
    """

    # Statistic for boot::boot(): given a fitted lm or glm, returns function(d, i) that
    # refits the model to rows i of d with update() and returns the coefficients. The
    # refit's formula is terms(model), whose predvars hold the values data-dependent
    # transforms took on the original data (scale(x), poly(x, 2)),
    # as predict() uses them; the formula itself would recompute them on each
    # resample. The model's weights (one per fitted row)
    # are resampled with their rows. d holds only the rows the model used, so the
    # refit drops the model's subset, which indexes the rows of the original data.
    # A refit that fails, or that cannot estimate the
    # same coefficients as the original (e.g. a factor level missing from the
    # resample), gives NA for every coefficient. Written in R because boot::boot()
    # may run it on forked workers, which cannot call back into Python.
    refit_coefficients = ro.r(
        """
        function(model) {
            original <- stats::coef(model)
            weights <- stats::model.weights(stats::model.frame(model))
            function(d, i) {
                refit <- stats::update(model, data = d[i, , drop = FALSE], evaluate = FALSE)
                refit$formula <- stats::terms(model)
                refit$weights <- weights[i]
                refit$subset <- NULL
                coefs <- tryCatch(stats::coef(eval(refit)), error = function(e) NULL)
                if (length(coefs) != length(original) ||
                    !identical(unname(is.na(coefs)), unname(is.na(original)))) {
                    return(rep(NA_real_, length(original)))
                }
                coefs
            }
        }
        """
    )

    # Component of a boot::boot.ci() result that holds each interval type
    BOOT_CI_COMPONENTS = {
        "perc": "percent",
        "basic": "basic",
        "norm": "normal",
        "bca": "bca",
    }

    if conf_type not in BOOT_CI_COMPONENTS:
        raise ValueError(
            f"conf_type must be one of {list(BOOT_CI_COMPONENTS)}, not {conf_type!r}"
        )

    # The rows and variables R fitted, without rows dropped for missing values
    data = lib_insight.get_data(r_model)
    out = lib_boot.boot(
        data, refit_coefficients(r_model), R=nboot, parallel=parallel, ncpus=ncpus
    )
    terms = list(out.rx2("t0").names)
    estimated = ~np.isnan(R2numpy(out.rx2("t0")))
    replicates = R2numpy(out.rx2("t"))
    succeeded = np.isfinite(replicates[:, estimated]).all(axis=1)

    # boot.ci() leaves out failed (NA) replicates itself
    component = BOOT_CI_COMPONENTS[conf_type]
    limits = np.full((len(terms), 2), np.nan)
    for k in np.flatnonzero(estimated):
        ci = lib_boot.boot_ci(out, conf=conf_level, type=conf_type, index=int(k) + 1)
        limits[k] = R2numpy(ci.rx2(component))[0, -2:]
    cis = pl.DataFrame(
        {"term": terms, "conf_low": limits[:, 0], "conf_high": limits[:, 1]}
    )
    # broom::tidy() also leaves out failed (NA) replicates, and drops the rows of
    # coefficients that are NA in every replicate (aliased), which get null
    summary = R2polars(lib_broom.tidy_boot(out))
    cis = cis.join(summary, on="term", how="left", maintain_order="left").select(
        "term", "statistic", "bias", "std_error", "conf_low", "conf_high"
    )
    boots = pl.DataFrame(replicates[succeeded], schema=terms, orient="row")
    return cis, boots
