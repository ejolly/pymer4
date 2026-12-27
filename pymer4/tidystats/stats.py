import numpy as np
import polars as pl
import rpy2.robjects as ro
from .bridge import importr

from .bridge import (
    convert_argkwarg_model,
    ensure_py_output,
    ensure_r_input,
    numpy2R,
    R2polars,
)
from .tibble import as_tibble

# boot_lm is kept importable from here
from .boot_lib import boot_lm  # noqa: F401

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
    "model_response",
    "sigma",
    "set_codings",
    "contrast_codings",
    "family",
    "matrix_rank",
    "p_adjust",
]

lib_stats = importr("stats")
lib_base = importr("base")
lib_reformulas = importr("reformulas")
stats_namespace = lib_base.asNamespace("stats")


@ensure_r_input
def lm(*args, **kwargs):
    """Fit a linear-model using `stats::lm <https://www.rdocumentation.org/packages/stats/topics/lm>`_

    Args:
        *args: passed to ``stats::lm()``: the model formula (str) and data (pl.DataFrame)
        **kwargs: passed to ``stats::lm()``, e.g. ``weights``

    Returns:
        model (R ListVector): R model object
    """
    return lib_stats.lm(*args, **kwargs)


@ensure_r_input
def glm(*args, **kwargs):
    """Fit a generalized linear model using `stats::glm <https://www.rdocumentation.org/packages/stats/topics/glm>`_

    Args:
        *args: passed to ``stats::glm()``: the model formula (str) and data (pl.DataFrame)
        **kwargs: passed to ``stats::glm()``, e.g. ``family``, an R glm `family <https://www.rdocumentation.org/packages/stats/topics/family>`_ object

    Returns:
        model (R ListVector): R model object
    """
    return lib_stats.glm(*args, **kwargs)


@ensure_py_output
@ensure_r_input
def anova(*args, **kwargs):
    """
    ANOVA table of a model, or comparison of several models, from R's generic `stats::anova() <https://www.rdocumentation.org/packages/stats/topics/anova>`_, which dispatches to the model's method, e.g. ``anova.lm``, ``anova.glm``, lmerTest's ``anova.lmerModLmerTest`` or lme4's ``anova.merMod``. Prefer ``ts.joint_tests`` from `emmeans` for balanced Type III tests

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
    """Extract model `residuals <https://www.rdocumentation.org/packages/stats/topics/residuals>`_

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
    Extract model `design matrix <https://www.rdocumentation.org/packages/stats/topics/model.matrix>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        DataFrame: design matrix, one row per observation used in the fit; its columns are named as in R, e.g. ``hand.L``
    """
    return _matrix_to_polars(lib_stats.model_matrix(r_model))


def _matrix_to_polars(r_matrix):
    """An R design matrix as a polars DataFrame with R's column names"""
    # Converted without its column names, which then go on as R has them: the
    # bridge would change '.' to '_', and level names such as a.b and a_b collide
    out = as_tibble(lib_base.unname(r_matrix), **{".name_repair": "unique_quiet"})
    if out.width:  # R has no column names for a model without fixed effects
        out.columns = list(lib_base.colnames(r_matrix))
    return out


@ensure_r_input
def design_matrix(formula, data, weights=None, subset=None):
    """Design matrix of a model formula and data without fitting the model: R's `model.matrix() <https://www.rdocumentation.org/packages/stats/topics/model.matrix>`_ of the fixed-effects part of the formula (`reformulas::nobars() <https://www.rdocumentation.org/packages/reformulas/topics/nobars>`_) over `model.frame() <https://www.rdocumentation.org/packages/stats/topics/model.frame>`_ of all its variables (`reformulas::subbars() <https://www.rdocumentation.org/packages/reformulas/topics/subbars>`_), so rows with missing values in any of them, grouping columns included, are dropped as fitting drops them.

    Args:
        formula (str): model formula, random-effect terms allowed
        data (DataFrame): data with the formula's columns
        weights (array, optional): observation weights; rows with a missing weight are dropped, as fitting drops them. Defaults to None
        subset (list | array, optional): the rows to use: one True or False per row, passed to R's ``subset``, which would read integers as its own 1-based row numbers. Defaults to None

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
    # As lm() and lme4 call it: a factor level with no rows left has no column
    frame = lib_stats.model_frame(
        lib_reformulas.subbars(r_formula),
        data=data,
        **{"drop.unused.levels": True},
        **row_arguments,
    )
    fixed = lib_reformulas.nobars(r_formula)
    matrix = lib_stats.model_matrix(fixed, data=frame)
    return matrix, lib_stats.terms(fixed, data=frame)


def design_terms(formula, data):
    """The term each design-matrix column belongs to, from the ``assign`` attribute of R's `model.matrix() <https://www.rdocumentation.org/packages/stats/topics/model.matrix>`_ and the term labels of `terms() <https://www.rdocumentation.org/packages/stats/topics/terms>`__, e.g. ``factor(cyl)6`` and ``factor(cyl)8`` to ``factor(cyl)``. Columns and formula are as in ``design_matrix()``.

    Args:
        formula (str): model formula, random-effect terms allowed
        data (DataFrame): data with the formula's columns

    Returns:
        DataFrame: one row per design-matrix column, with columns ``column`` and ``term``; the intercept's term is ``(Intercept)``
    """
    return _design_terms(formula, data)


@ensure_r_input
def _design_terms(formula, data, weights=None, subset=None):
    """``design_terms()`` of the rows a fit with these ``weights`` and ``subset`` uses, as ``design_matrix()`` takes them: a factor that loses a level there has other columns, e.g. ``gb`` instead of ``g1`` and ``g2`` under ``contr.sum``, because R drops the coding of such a factor"""
    matrix, terms = _r_design_matrix(formula, data, weights, subset)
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
    """Rows of the data the design matrix of ``design_matrix()`` uses: the positions in ``data`` of the row names of R's `model.matrix() <https://www.rdocumentation.org/packages/stats/topics/model.matrix>`_, which keeps every row except those with a missing value in a formula variable or weight.

    Args:
        formula (str): model formula, random-effect terms allowed
        data (DataFrame): data with the formula's columns
        weights (array, optional): observation weights. Defaults to None
        subset (list | array, optional): the rows to use: one True or False per row, passed to R's ``subset``, which would read integers as its own 1-based row numbers. Defaults to None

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
    """Rows of the data that a model's fitted values and residuals describe: the row names of R's `fitted() <https://www.rdocumentation.org/packages/stats/topics/fitted>`_.

    These are the rows R used, as :func:`used_rows` gives. A model fitted with ``na.action = na.exclude`` also has the rows it dropped for missing values, where R returns NA.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model fitted to a polars DataFrame, whose rows R names 0, 1, ...

    Returns:
        ndarray: 0-based row numbers, one per fitted value, in R's order
    """
    fitted = lib_stats.fitted(convert_argkwarg_model(r_model))
    return np.array(lib_base.names(fitted)).astype(int)


@ensure_r_input
def model_response(r_model):
    """The response a model was fitted to, after any call in the formula such as ``factor(y)``: `model.response() <https://www.rdocumentation.org/packages/stats/topics/model.extract>`_ of the model's `model.frame() <https://www.rdocumentation.org/packages/stats/topics/model.frame>`_.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        DataFrame: one row per row R used, in the order of :func:`used_rows`, with one column, ``response``: an ``Enum`` with R's levels in R's order for a factor, ``Boolean`` for a logical, otherwise numbers. A matrix response, e.g. ``cbind(successes, failures)``, has one column per matrix column, e.g. ``response_successes``
    """
    response = lib_stats.model_response(lib_stats.model_frame(r_model))
    return R2polars(lib_base.data_frame(response=response))


@ensure_r_input
def sigma(r_model):
    """Residual standard deviation of a model using `stats::sigma <https://www.rdocumentation.org/packages/stats/topics/sigma>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        float: residual standard deviation; for GLMs the square root of the dispersion parameter
    """
    return lib_stats.sigma(r_model)[0]


def _stats_function_name(name):
    """R's name for a function of the ``stats`` package written with underscores for dots, e.g. ``inverse.gaussian`` for ``inverse_gaussian``; a name ``stats`` has, or one whose dotted form it does not have, is returned as it is.

    Args:
        name (str): function name, e.g. ``"contr_sum"`` or ``"contr.sum"``

    Returns:
        str: the name in ``stats``, e.g. ``"contr.sum"``
    """
    dotted = name.replace("_", ".")
    in_stats = lambda n: lib_base.exists(n, envir=stats_namespace, inherits=False)[0]
    if not in_stats(name) and in_stats(dotted):
        return dotted
    return name


def set_codings(r_data, codings):
    """Set contrast codings on columns of an R data.frame, as ``contrasts(d$g) <- contr.sum(levels(d$g))``.

    Each column becomes a factor with `base::factor() <https://www.rdocumentation.org/packages/base/topics/factor>`_
    unless it already is one, then gets its coding with
    `stats::contrasts<- <https://www.rdocumentation.org/packages/stats/topics/contrasts>`_.
    The coding is set on the column, so every term of a model that uses the
    column, random-effect terms included, uses it.

    Args:
        r_data (R data.frame): the data
        codings (dict): column name to either the name of an R ``stats`` coding
            function, one of :func:`contrast_codings`, e.g. ``"contr.sum"``, also
            with an underscore for the dot, e.g. ``"contr_sum"``, or a coding
            matrix (ndarray, one row per level), set as it is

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
            coding_function = lib_base.get(
                _stats_function_name(coding), envir=stats_namespace
            )
            matrix = coding_function(levels)
        values = set_contrasts(values, value=matrix)
        r_data = set_column(r_data, column, value=values)
    return r_data


def contrast_codings():
    """Names of R's contrast-coding functions: the functions ``stats`` exports whose names start with ``contr.``, from `base::getNamespaceExports() <https://www.rdocumentation.org/packages/base/topics/ns-reflect>`_. Each makes a coding matrix, e.g. `stats::contr.sum() <https://www.rdocumentation.org/packages/stats/topics/contrast>`_.

    Returns:
        list[str]: the names in alphabetical order, e.g. ``["contr.SAS", "contr.helmert", "contr.poly", "contr.sum", "contr.treatment"]``
    """
    exports = lib_base.getNamespaceExports("stats")
    return sorted(name for name in exports if name.startswith("contr."))


def family(name, link="default"):
    """An R family object from `stats::family() <https://www.rdocumentation.org/packages/stats/topics/family>`_ functions, e.g. ``stats::binomial()``, and the name of the link it uses.

    Args:
        name (str): name of the family function, e.g. "binomial", "poisson", "Gamma" or "inverse_gaussian"; R's names with dots, e.g. "inverse.gaussian", are accepted too
        link (str, optional): name of the link, passed as ``link``; "default" calls the family function without it, which gives the family's canonical link. Defaults to "default"

    Returns:
        tuple: (r_family, link_name): the R family object, to pass as ``family`` to ``glm()`` or ``glmer()``, and its ``$link``, e.g. "logit" for ``binomial()``
    """
    family_function = lib_base.get(
        _stats_function_name(name), envir=stats_namespace, inherits=False
    )
    r_family = family_function() if link == "default" else family_function(link=link)
    return r_family, r_family.rx2("link")[0]


@ensure_r_input
def matrix_rank(X):
    """Rank of a matrix from `base::qr() <https://www.rdocumentation.org/packages/base/topics/qr>`_.

    Args:
        X (DataFrame | R matrix): the matrix

    Returns:
        int: ``qr(X)$rank``
    """
    return int(lib_base.qr(lib_base.as_matrix(X)).rx2("rank")[0])


@ensure_py_output
@ensure_r_input
def p_adjust(p, method: str):
    """Adjust p-values for multiple comparisons with `stats::p.adjust() <https://www.rdocumentation.org/packages/stats/topics/p.adjust>`_.

    Args:
        p (list | ndarray): p-values of one set of comparisons
        method (str): 'holm', 'bonf', 'fdr', or another method ``p.adjust()`` accepts

    Returns:
        ndarray: adjusted p-values
    """
    return lib_stats.p_adjust(p, method=method)
