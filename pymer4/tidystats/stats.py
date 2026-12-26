import numpy as np
import polars as pl
import rpy2.robjects as ro
from .bridge import importr

from .bridge import (
    R2numpy,
    R2polars,
    convert_argkwarg_model,
    ensure_py_output,
    ensure_r_input,
    numpy2R,
)
from .tibble import as_tibble

__all__ = [
    "lm",
    "glm",
    "anova",
    "resid",
    "model_matrix",
    "design_matrix",
    "design_terms",
    "design_rows",
    "cor",
    "used_rows",
    "augmented_rows",
    "sigma",
    "boot_lm",
    "set_codings",
    "matrix_rank",
    "p_adjust",
]

lib_stats = importr("stats")
lib_boot = importr("boot")
lib_insight = importr("insight")
lib_base = importr("base")
lib_lme4 = importr("lme4")
lib_broom = importr("broom")


@ensure_r_input
def lm(*args, **kwargs):
    """Fit a linear-model using `stats::lm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/lm>`_

    Args:
        *args: passed to ``stats::lm()``: the model formula (str) and data (pl.DataFrame)
        **kwargs: passed to ``stats::lm()``, e.g. ``weights``

    Returns:
        model (R ListVector): R model object
    """
    return lib_stats.lm(*args, **kwargs)


@ensure_r_input
def glm(*args, **kwargs):
    """Fit a generalized linear model using `stats::glm <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/glm>`_

    Args:
        *args: passed to ``stats::glm()``: the model formula (str) and data (pl.DataFrame)
        **kwargs: passed to ``stats::glm()``, e.g. ``family``, an R glm `family <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/family>`_ object

    Returns:
        model (R ListVector): R model object
    """
    return lib_stats.glm(*args, **kwargs)


@ensure_py_output
@ensure_r_input
def anova(*args, **kwargs):
    """
    ANOVA table of a model, or comparison of several models, from R's generic `stats::anova() <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/anova>`_, which dispatches to the model's method, e.g. ``anova.lm``, ``anova.glm``, lmerTest's ``anova.lmerModLmerTest`` or lme4's ``anova.merMod``. Prefer ``ts.joint_tests`` from `emmeans` for balanced Type III tests

    Args:
        *args: models to compare, passed to ``stats::anova()``
        **kwargs: passed to ``stats::anova()``, e.g. ``test``

    Returns:
        DataFrame: ANOVA or model-comparison table
    """
    return lib_stats.anova(*args, **kwargs)


@ensure_py_output
@ensure_r_input
def resid(r_model, *args, **kwargs):
    """Extract model `residuals <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/residuals>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        *args: passed to ``stats::residuals()``
        **kwargs: passed to ``stats::residuals()``, e.g. ``type``

    Returns:
        ndarray: residuals
    """
    return lib_stats.residuals(r_model, *args, **kwargs)


@ensure_r_input
def model_matrix(r_model):
    """
    Extract model `design matrix <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/model.matrix>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        DataFrame: design matrix, one row per observation used in the fit; its columns are named as in R, e.g. ``hand.L``
    """
    return _matrix_to_polars(lib_stats.model_matrix(r_model))


def _matrix_to_polars(r_matrix):
    """An R design matrix as a polars DataFrame with R's column names"""
    out = as_tibble(r_matrix)
    if out.width:  # R has no column names for a model without fixed effects
        out.columns = list(lib_base.colnames(r_matrix))
    return out


@ensure_r_input
def design_matrix(formula, data, weights=None, subset=None):
    """Design matrix of a model formula and data without fitting the model: R's `model.matrix() <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/model.matrix>`_ of the fixed-effects part of the formula (`lme4::nobars() <https://www.rdocumentation.org/packages/lme4/topics/nobars>`_) over `model.frame() <https://www.rdocumentation.org/packages/stats/topics/model.frame>`_ of all its variables (``lme4::subbars()``), so rows with missing values in any of them, grouping columns included, are dropped as fitting drops them.

    Args:
        formula (str): model formula, random-effect terms allowed
        data (DataFrame): data with the formula's columns
        weights (array, optional): observation weights; rows with a missing weight are dropped, as fitting drops them. Defaults to None
        subset (array, optional): the rows to use, as R's ``subset`` argument takes them, e.g. one True or False per row. Defaults to None

    Returns:
        DataFrame: one row per observation a fit would use; columns named as in R, e.g. ``hand.L``
    """
    matrix, _ = _r_design_matrix(formula, data, weights, subset)
    return _matrix_to_polars(matrix)


def _r_design_matrix(formula, data, weights=None, subset=None):
    """R's design matrix behind ``design_matrix()``, ``design_terms()`` and ``design_rows()``, with its attributes and row names"""
    r_formula = ro.Formula(formula)
    # model.frame() takes weights and subset only when they are given
    row_arguments = {"weights": weights, "subset": subset}
    row_arguments = {
        name: value
        for name, value in row_arguments.items()
        if value is not None and value is not ro.NULL
    }
    frame = lib_stats.model_frame(
        lib_lme4.subbars(r_formula), data=data, **row_arguments
    )
    fixed = lib_lme4.nobars(r_formula)
    matrix = lib_stats.model_matrix(fixed, data=frame)
    return matrix, lib_stats.terms(fixed, data=frame)


@ensure_r_input
def design_terms(formula, data):
    """The term each design-matrix column belongs to, from the ``assign`` attribute of R's `model.matrix() <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/model.matrix>`_ and the term labels of `terms() <https://www.rdocumentation.org/packages/stats/topics/terms>`__, e.g. ``factor(cyl)6`` and ``factor(cyl)8`` to ``factor(cyl)``. Columns and formula are as in ``design_matrix()``.

    Args:
        formula (str): model formula, random-effect terms allowed
        data (DataFrame): data with the formula's columns

    Returns:
        DataFrame: one row per design-matrix column, with columns ``column`` and ``term``; the intercept's term is ``(Intercept)``
    """
    matrix, terms = _r_design_matrix(formula, data)
    labels = ["(Intercept)", *lib_base.attr(terms, "term.labels")]
    assign = lib_base.attr(matrix, "assign")
    return pl.DataFrame(
        {
            "column": list(lib_base.colnames(matrix)),
            "term": [labels[i] for i in assign],
        }
    )


@ensure_r_input
def design_rows(formula, data, weights=None, subset=None):
    """Rows of the data the design matrix of ``design_matrix()`` uses: the positions in ``data`` of the row names of R's `model.matrix() <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/model.matrix>`_, which keeps every row except those with a missing value in a formula variable or weight.

    Args:
        formula (str): model formula, random-effect terms allowed
        data (DataFrame): data with the formula's columns
        weights (array, optional): observation weights. Defaults to None
        subset (array, optional): the rows to use, as R's ``subset`` argument takes them. Defaults to None

    Returns:
        ndarray: 0-based row numbers, one per design-matrix row
    """
    matrix, _ = _r_design_matrix(formula, data, weights, subset)
    positions = lib_base.match(lib_base.rownames(matrix), lib_base.rownames(data))
    return np.array(positions, dtype=int) - 1


@ensure_r_input
def cor(data):
    """Correlation matrix of a table's columns with R's `stats::cor() <https://www.rdocumentation.org/packages/stats/topics/cor>`_ (Pearson).

    Args:
        data (DataFrame): numeric columns, e.g. a design matrix

    Returns:
        DataFrame: column ``term`` naming each row, then one column per input column; names as in R, e.g. ``Income:StudentYes``
    """
    r_matrix = lib_stats.cor(data)
    out = _matrix_to_polars(r_matrix)
    return out.insert_column(0, pl.Series("term", list(lib_base.rownames(r_matrix))))


def used_rows(r_model, data):
    """Rows of the data that R used to fit a model: the positions in ``data`` of the row names of the model's `model.frame() <https://www.rdocumentation.org/packages/stats/topics/model.frame>`_, which keeps the row names of the data. R leaves out rows that ``subset`` excludes and rows with a missing value in a formula variable or weight.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        data (DataFrame): the data the model was fit to

    Returns:
        ndarray: 0-based row numbers, one per row of ``model.frame()``, in its order
    """
    frame = lib_stats.model_frame(convert_argkwarg_model(r_model))
    row_names = lib_base.rownames(frame)
    if isinstance(data, pl.DataFrame):
        # polars2R() names the rows of a polars table 0, 1, ..., so each name is
        # a position; reading it saves converting the whole table to look it up
        return np.array(row_names).astype(int)
    return np.array(lib_base.match(row_names, lib_base.rownames(data)), dtype=int) - 1


def augmented_rows(r_model):
    """Rows of the data that a model's fitted values and residuals describe: the row names of R's `fitted() <https://www.rdocumentation.org/packages/stats/topics/fitted.values>`_.

    These are the rows R used, as :func:`used_rows` gives. A model fitted with ``na.action = na.exclude`` also has the rows it dropped for missing values, where R returns NA.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model fitted to a polars DataFrame, whose rows R names 0, 1, ...

    Returns:
        ndarray: 0-based row numbers, one per fitted value, in R's order
    """
    fitted = lib_stats.fitted(convert_argkwarg_model(r_model))
    return np.array(lib_base.names(fitted)).astype(int)


@ensure_r_input
def sigma(r_model):
    """Residual standard deviation of a model using `stats::sigma <https://www.rdocumentation.org/packages/stats/topics/sigma>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        float: residual standard deviation; for GLMs the square root of the dispersion parameter
    """
    return lib_stats.sigma(r_model)[0]


@ensure_r_input
def boot_lm(
    r_model,
    nboot=1000,
    parallel="multicore",
    ncpus=4,
    conf_level=0.95,
    conf_type="perc",
):
    """Case-resampling bootstrap of an `lm` or `glm` model with `boot::boot <https://www.rdocumentation.org/packages/boot/topics/boot>`_, summarized with `boot::boot.ci <https://www.rdocumentation.org/packages/boot/topics/boot.ci>`_ and `broom::tidy() <https://broom.tidymodels.org/reference/tidy.boot.html>`_. Resamples the rows R used in the fit, recovered with `insight::get_data <https://easystats.github.io/insight/reference/get_data.html>`_. Each resample is refit with the model's `terms() <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/terms>`_, so formula transforms that depend on the data, such as ``scale(x)`` and ``poly(x, 2)``, keep the values they took on the original data, as in ``predict()``. Use R's ``set.seed()`` for reproducible results.

    Args:
        r_model (R model | pymer4 model): `lm` or `glm` model
        nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
        parallel (str, optional): Parallelization method: "no", "multicore", or "snow". Defaults to "multicore".
        ncpus (int, optional): Number of cores to use. Defaults to 4.
        conf_level (float, optional): Confidence level. Defaults to 0.95.
        conf_type (str, optional): Interval type: "perc", "basic", "norm", or "bca". Defaults to "perc".

    Returns:
        tuple: (cis, boots): ``term``, ``statistic`` (the estimate), ``bias``, ``std_error``, ``conf_low`` and ``conf_high`` per coefficient, the first four from `broom::tidy() <https://broom.tidymodels.org/reference/tidy.boot.html>`_ of the bootstrap, and the bootstrap samples with one column per coefficient and one row per successful replicate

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


def set_codings(r_data, codings):
    """Set contrast codings on columns of an R data.frame, as ``contrasts(d$g) <- contr.sum(levels(d$g))``.

    Each column becomes a factor with `base::factor() <https://www.rdocumentation.org/packages/base/versions/3.6.2/topics/factor>`_
    unless it already is one, then gets its coding with
    `stats::contrasts<- <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/contrasts>`_.
    The coding is set on the column, so every term of a model that uses the
    column, random-effect terms included, uses it.

    Args:
        r_data (R data.frame): the data
        codings (dict): column name to either the name of an R ``stats`` coding
            function (``"contr.treatment"``, ``"contr.sum"``, ``"contr.helmert"``
            or ``"contr.poly"``) or a coding matrix (ndarray, one row per level),
            set as it is

    Returns:
        R data.frame: the data with the coded columns
    """
    set_contrasts = getattr(lib_stats, "contrasts<-")
    set_column = getattr(lib_base, "[[<-")
    for column, coding in codings.items():
        values = r_data.rx2(column)
        if not lib_base.is_factor(values)[0]:
            values = lib_base.factor(values)
        levels = lib_base.levels(values)
        if isinstance(coding, np.ndarray):
            matrix = numpy2R(coding)
        else:
            coding_function = getattr(lib_stats, coding.replace(".", "_"))
            matrix = coding_function(levels)
        values = set_contrasts(values, value=matrix)
        r_data = set_column(r_data, column, value=values)
    return r_data


@ensure_r_input
def matrix_rank(X):
    """Rank of a matrix from `base::qr() <https://www.rdocumentation.org/packages/base/versions/3.6.2/topics/qr>`_.

    Args:
        X (DataFrame | R matrix): the matrix

    Returns:
        int: ``qr(X)$rank``
    """
    return int(lib_base.qr(lib_base.as_matrix(X)).rx2("rank")[0])


@ensure_py_output
@ensure_r_input
def p_adjust(p, method: str):
    """Adjust p-values for multiple comparisons with `stats::p.adjust() <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/p.adjust>`_.

    Args:
        p (list | ndarray): p-values of one set of comparisons
        method (str): 'holm', 'bonf', 'fdr', or another method ``p.adjust()`` accepts

    Returns:
        ndarray: adjusted p-values
    """
    return lib_stats.p_adjust(p, method=method)
