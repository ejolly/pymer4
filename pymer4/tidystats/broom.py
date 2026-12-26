import numpy as np
import polars as pl
from .bridge import importr
from .bridge import convert_argkwarg_model, ensure_py_output, ensure_r_input
from .multimodel import _is_glm, _unsupported_model_error
import rpy2.robjects as ro

__all__ = [
    "tidy",
    "fixed_effects",
    "random_effects",
    "tidy_anova",
    "glance",
    "augment",
]

lib_broom = importr("broom")
lib_broom_mixed = importr("broom.mixed")
lib_stats = importr("stats")
lib_base = importr("base")

# broom.mixed 0.2.9.7's augment.merMod() lines up the columns it copies from the
# model's response (.mu, .eta, .wtres, ...) by skipping rows with a missing value
# in the table, so a NaN elsewhere, e.g. in .std.resid for a glmer fit with .hat
# above 1, puts them in the wrong rows (broom.mixed issue #15). The table has the
# rows R fitted, in order, so this copies them back. broom.mixed 0.2.10 fixes it:
# delete this once pymer4 requires that version
_restore_response_columns = ro.r(
    """
    function(model, augmented) {
        # the names augment.merMod() takes from model@resp
        for (name in c("mu", "offset", "sqrtXwt", "sqrtrwt", "weights", "wtres", "gam", "eta")) {
            column <- paste0(".", name)
            values <- model@resp[[name]]
            if (column %in% names(augmented) && length(values) == nrow(augmented)) {
                augmented[[column]] <- values
            }
        }
        augmented
    }
    """
)


@ensure_py_output
@ensure_r_input
def tidy(r_model, **kwargs):
    """Summarize information about model components. Uses `broom.mixed::tidy.merMod <https://www.rdocumentation.org/packages/broom.mixed/versions/0.2.9.6/topics/lme4_tidiers>`_ for linear-mixed-models, `broom::tidy.lm <https://www.rdocumentation.org/packages/broom/versions/0.7.0/topics/tidy.lm>`_ for linear models, and `broom::tidy.glm <https://www.rdocumentation.org/packages/broom/versions/0.7.0/topics/tidy.glm>`_ for generalized linear models.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        **kwargs: passed to the ``tidy`` method

    Returns:
        DataFrame: one row per model term

    Raises:
        TypeError: if ``r_model`` is not an R or pymer4 model
    """
    if isinstance(r_model, ro.methods.RS4):
        func = lib_broom_mixed.tidy_merMod
    elif isinstance(r_model, ro.vectors.ListVector):
        func = lib_broom.tidy_glm if _is_glm(r_model) else lib_broom.tidy_lm
    else:
        raise _unsupported_model_error(r_model)

    return func(r_model, **kwargs)


def _tested_with_t(r_model):
    """Whether R's ``summary()`` tests the coefficients of an ``lm()``/``glm()`` model with t (column ``t value``) rather than z"""
    coefficients = lib_stats.coef(lib_base.summary(r_model))
    return "t value" in list(lib_base.colnames(coefficients))


def _mixed_fixed_effects(r_model, conf_method, conf_level, exponentiate):
    """``fixed_effects()`` for ``lmer()``/``glmer()`` models: ``broom.mixed::tidy(effects = "fixed")``"""
    r_conf_method = "Wald" if conf_method == "wald" else "profile"
    if not _is_lmer_test(r_model):
        return tidy(
            r_model,
            effects="fixed",
            conf_int=True,
            conf_level=conf_level,
            conf_method=r_conf_method,
            exponentiate=exponentiate,
        )
    table = tidy(
        r_model,
        effects="fixed",
        conf_int=True,
        conf_level=conf_level,
        exponentiate=exponentiate,
    )
    if conf_method == "satterthwaite":
        return table
    # lmerTest's tidy() always gives Satterthwaite intervals; lme4's confint()
    # gives Wald or profile intervals for the same fit
    intervals = tidy(
        ro.r("methods::as")(r_model, "lmerMod"),
        effects="fixed",
        conf_int=True,
        conf_level=conf_level,
        conf_method=r_conf_method,
        exponentiate=exponentiate,
    )
    return table.with_columns(
        conf_low=intervals["conf_low"], conf_high=intervals["conf_high"]
    )


def _conf_methods(r_model):
    """``conf_method`` values ``fixed_effects()`` takes for an R model; the first is the default"""
    if isinstance(r_model, ro.methods.RS4):
        if _is_lmer_test(r_model):
            return ("satterthwaite", "wald", "profile")
        return ("wald", "profile")
    if _is_glm(r_model):
        return ("wald", "profile")
    return ("wald",)


def _is_lmer_test(r_model):
    """Whether an R mixed model was fit by ``lmerTest::lmer()``"""
    return "lmerModLmerTest" in list(ro.r["class"](r_model))


def fixed_effects(r_model, conf_method=None, conf_level=0.95, exponentiate=False):
    """Fixed-effects table with confidence intervals, from `broom::tidy() <https://broom.tidymodels.org/reference/tidy.lm.html>`_ for ``lm()`` and ``glm()`` models and `broom.mixed::tidy(effects = "fixed") <https://www.rdocumentation.org/packages/broom.mixed/topics/lme4_tidiers>`_ for ``lmer()`` and ``glmer()`` models.

    Intervals by ``conf_method``:

    - ``lm()``: ``"wald"``, R's `confint() <https://www.rdocumentation.org/packages/stats/topics/confint>`_ (t intervals)
    - ``glm()``: ``"wald"``, R's `confint.default() <https://www.rdocumentation.org/packages/stats/topics/confint>`_ (normal intervals); ``"profile"``, R's ``confint()`` (profile likelihood)
    - ``lmer()`` (lmerTest): ``"satterthwaite"``, Satterthwaite t intervals; ``"wald"`` or ``"profile"``, lme4's `confint.merMod() <https://www.rdocumentation.org/packages/lme4/topics/confint.merMod>`_, with Satterthwaite tests
    - ``glmer()``: ``"wald"``, lme4's Wald intervals; ``"profile"``, lme4's profile intervals

    Mixed models keep lmerTest's Satterthwaite ``df`` for ``lmer()``; lme4 tests ``glmer()`` coefficients with the normal distribution, without ``df``.

    Models whose coefficients R tests with t also get a ``df`` column, R's `df.residual() <https://www.rdocumentation.org/packages/stats/topics/df.residual>`_. Coefficients R cannot estimate (aliased terms) are rows of missing values, as in R's ``coef()``.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        conf_method (str, optional): one of the values above for the model type. Defaults to None, the first value listed for it
        conf_level (float, optional): confidence level of the intervals, R's ``level`` or ``conf.level``. Defaults to 0.95
        exponentiate (bool, optional): whether R exponentiates estimates and intervals; ``std_error`` stays on the link scale. Defaults to False

    Returns:
        DataFrame: one row per coefficient, columns named as R's with ``.`` as ``_``

    Raises:
        ValueError: if ``conf_method`` is not one of the values for the model type
    """
    r_model = convert_argkwarg_model(r_model)
    valid = _conf_methods(r_model)
    conf_method = valid[0] if conf_method is None else conf_method
    if conf_method not in valid:
        raise ValueError(
            f"conf_method must be one of {valid} for this model, not {conf_method!r}"
        )
    if isinstance(r_model, ro.methods.RS4):
        return _mixed_fixed_effects(r_model, conf_method, conf_level, exponentiate)
    if _is_glm(r_model) and conf_method == "wald":
        table = tidy(r_model, exponentiate=exponentiate)
        intervals = lib_stats.confint_default(r_model, level=conf_level)
        if exponentiate:
            intervals = lib_base.exp(intervals)
        # copy: np.asarray() would point at R memory that R frees later
        intervals = np.array(intervals, copy=True)
        table = table.with_columns(
            conf_low=pl.Series(intervals[:, 0]), conf_high=pl.Series(intervals[:, 1])
        )
    else:
        table = tidy(
            r_model, conf_int=True, conf_level=conf_level, exponentiate=exponentiate
        )
    if _tested_with_t(r_model):
        table = table.with_columns(
            df=pl.lit(lib_stats.df_residual(r_model)[0], dtype=pl.Float64)
        )
    # Coefficients R cannot estimate (aliased terms) are NA in every column;
    # numpy turns R's NA in the intervals into NaN
    aliased = pl.col("estimate").is_null()
    return table.with_columns(
        pl.col("conf_low", "conf_high").fill_nan(None),
        *([pl.when(~aliased).then(pl.col("df"))] if "df" in table.columns else []),
    )


@ensure_py_output
@ensure_r_input
def random_effects(r_model, effects="ran_vals"):
    """Each level's random effects, from `broom.mixed::tidy() <https://www.rdocumentation.org/packages/broom.mixed/topics/lme4_tidiers>`_.

    Args:
        r_model (R model | pymer4 model): `lmer` or `glmer` model
        effects (str, optional): ``"ran_vals"`` for each level's deviation from the fixed effects (``ranef()``, ``.varying_offsets``), with confidence intervals (``conf.int = TRUE``); ``"ran_coefs"`` for each level's coefficients, fixed effect plus deviation (``coef()``, ``.varying_params``), for which R gives no intervals. Defaults to "ran_vals"

    Returns:
        DataFrame: one row per level and term, columns ``effect``, ``group``, ``level``, ``term``, ``estimate``, and for ``"ran_vals"`` ``std_error``, ``conf_low``, ``conf_high``
    """
    if effects == "ran_vals":
        return lib_broom_mixed.tidy_merMod(r_model, effects="ran_vals", conf_int=True)
    return lib_broom_mixed.tidy_merMod(r_model, effects=effects)


@ensure_py_output
@ensure_r_input
def tidy_anova(*models, **kwargs):
    """ANOVA table of one model, or the comparison of several, from R's `anova() <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/anova>`_, tidied by `broom::tidy.anova() <https://broom.tidymodels.org/reference/tidy.anova.html>`_.

    Args:
        *models (R model | pymer4 model): one `lm`, `glm`, `lmer`, or `glmer` model for its ANOVA table, or several for R's model-comparison table
        **kwargs: passed to ``anova()``, e.g. ``test``

    Returns:
        DataFrame: one row per row of R's table, named in a ``term`` column. For one model the rows are its terms, including ``Residuals`` for `lm` and ``NULL`` for `glm`; for several, one row per model (its formula for `lm` and `glm`, its name for `lmer` and `glmer`). Has a ``p_value`` column if R reports p-values, which it does not for the terms of a `glmer`
    """
    return lib_broom.tidy_anova(lib_stats.anova(*models, **kwargs))


@ensure_py_output
@ensure_r_input
def glance(r_model, /, **kwargs):
    """Report information about the entire model. Uses `broom.mixed:::glance.merMod <https://www.rdocumentation.org/packages/broom.mixed/versions/0.2.9.6/topics/lme4_tidiers>`_ for linear-mixed-models, `broom::glance.lm <https://www.rdocumentation.org/packages/broom/versions/0.7.0/topics/glance.lm>`_ for linear models, and `broom::glance.glm <https://www.rdocumentation.org/packages/broom/versions/0.7.0/topics/glance.glm>`_ for generalized linear models.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        **kwargs: passed to the ``glance`` method

    Returns:
        DataFrame: single-row table of model fit statistics

    Raises:
        TypeError: if ``r_model`` is not an R or pymer4 model
    """
    if isinstance(r_model, ro.methods.RS4):
        func = lib_broom_mixed.glance_merMod
    elif isinstance(r_model, ro.vectors.ListVector):
        func = lib_broom.glance_glm if _is_glm(r_model) else lib_broom.glance_lm
    else:
        raise _unsupported_model_error(r_model)

    return func(r_model, **kwargs)


@ensure_py_output
@ensure_r_input
def augment(r_model, /, **kwargs):
    """Add information as observations to dataset. Uses `broom.mixed:::augment.merMod <https://www.rdocumentation.org/packages/broom.mixed/versions/0.2.9.6/topics/lme4_tidiers>`_ for linear-mixed-models, `broom::augment.lm <https://www.rdocumentation.org/packages/broom/versions/0.7.0/topics/augment.lm>`_ for linear models, and `broom::augment.glm <https://www.rdocumentation.org/packages/broom/versions/0.7.0/topics/augment.glm>`_ for generalized linear models.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        **kwargs: passed to the ``augment`` method, e.g. ``newdata`` (DataFrame)

    Returns:
        DataFrame: the model's data, or ``newdata``, with fitted values, residuals and related columns added

    Raises:
        TypeError: if ``r_model`` is not an R or pymer4 model
    """
    if isinstance(r_model, ro.methods.RS4):
        augmented = lib_broom_mixed.augment_merMod(r_model, **kwargs)
        if "newdata" in kwargs:
            return augmented
        return _restore_response_columns(r_model, augmented)
    if isinstance(r_model, ro.vectors.ListVector):
        func = lib_broom.augment_glm if _is_glm(r_model) else lib_broom.augment_lm
    else:
        raise _unsupported_model_error(r_model)

    return func(r_model, **kwargs)
