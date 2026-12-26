"""Factor levels and contrast codings declared with ``model.set_factors()`` and
``model.set_contrasts()``, applied by R to its own copy of the data.

``factors`` maps a column to its levels (list of str) and ``contrasts`` maps a
column to a coding: the name of an R coding function, or a human-readable
contrast matrix. Either can be None or empty.
"""

import numpy as np
import polars as pl
import polars.selectors as cs
import rpy2.robjects as ro
from .bridge import importr

from .bridge import (
    R2numpy,
    _r_number_type,
    con2R,
    convert_argkwarg_dict,
    convert_argkwarg_model,
    polars2R,
)
from .stats import set_codings

__all__ = [
    "factor_levels",
    "declare_columns",
    "check_declarations_kept",
    "prepare_new_data",
    "factors_in_use",
    "factor_columns",
]

lib_base = importr("base")
lib_stats = importr("stats")
lib_reformulas = importr("reformulas")

# In R because rpy2 evaluates an unevaluated call when it is passed to an R function
_r_variables = ro.r(
    """
    function(terms) {
        variables <- as.list(attr(terms, "variables"))[-1]
        vapply(variables, deparse1, "", backtick = TRUE)
    }
    """
)


def _formula_terms(formula, r_data, is_mixed):
    """R's `terms() <https://www.rdocumentation.org/packages/stats/topics/terms.formula>`_ of a formula, for all its variables and for the ones that get a coding.

    In a mixed model, `reformulas::noSpecials() <https://www.rdocumentation.org/packages/reformulas/topics/splitForm>`_
    turns covariance structures like ``cs(1 | g)`` into ``(1 | g)``, then
    `subbars() <https://www.rdocumentation.org/packages/reformulas/topics/subbars>`_ turns the bars into ``+``.
    `sub_specials() <https://www.rdocumentation.org/packages/reformulas/topics/sub_specials>`_ does too but
    drops what is right of them: lme4 gives variables used only for grouping no coding.

    Args:
        formula (str): model formula
        r_data (R data.frame): the data, which ``.`` in the formula refers to
        is_mixed (bool): whether the formula is for ``lmer`` or ``glmer``; in other models ``|`` is R's "or"

    Returns:
        tuple: R terms of the whole formula, and of the formula without grouping variables
    """
    whole = coded = ro.Formula(formula)
    if is_mixed:
        plain = lib_reformulas.noSpecials(whole, delete=False)
        whole = lib_reformulas.subbars(plain)
        # keep_args=1 keeps only the left side of each bar: (g | Subject) becomes (+g)
        coded = lib_reformulas.sub_specials(
            plain, specials=ro.StrVector(["|", "||"]), keep_args=ro.IntVector([1, 1])
        )
    return lib_stats.terms(whole, data=r_data), lib_stats.terms(coded, data=r_data)


def _formula_variables(terms):
    """The variables of R terms as R code, e.g. ``["mpg", "wt", "factor(cyl)"]``"""
    return list(_r_variables(terms))


def _cast_levels(levels, column, dtype):
    """Cast level values to a column's polars type, so ``"1.0"`` matches a float 1.0.

    Raises ``ValueError`` if a level cannot be cast or the cast would change its value.
    """
    # strict=False: levels can mix types, e.g. [1, 1.5]
    given = pl.Series(levels, strict=False)
    is_text = given.dtype == pl.String
    try:
        if dtype in (pl.Enum, pl.Categorical):
            return given.cast(pl.String)
        # polars does not cast strings to booleans or dates
        if is_text and dtype == pl.Boolean:
            return given.str.to_lowercase().replace_strict(
                {"true": True, "false": False}
            )
        if is_text and dtype.is_temporal():
            return given.str.strptime(dtype)
        if is_text and dtype.is_integer():
            given = given.str.replace(r"\.0*$", "")  # "4.0" is the integer 4
        cast = given.cast(dtype)
        # 4.5 would become the integer 4, and 2 the boolean True
        is_changed = (dtype.is_integer() or dtype == pl.Boolean) and (
            cast.cast(pl.Float64) != given.cast(pl.Float64)
        ).any()
    except (pl.exceptions.PolarsError, ValueError) as error:
        raise ValueError(
            f"levels {levels} of '{column}' cannot be converted to its type, {dtype}"
        ) from error
    if is_changed:
        raise ValueError(
            f"levels {levels} of '{column}' would change when converted to its "
            f"type, {dtype}"
        )
    return cast


def factor_levels(data, column, levels=None):
    """Levels of a column as R's `base::factor() <https://www.rdocumentation.org/packages/base/topics/factor>`_ gives them.

    Args:
        data (DataFrame): polars DataFrame
        column (str): column name
        levels (list, optional): the levels in order, as strings or values of the column's type. Defaults to None, which uses R's order

    Returns:
        list[str]: ``levels(factor(x, levels = levels))``

    Raises:
        ValueError: if the column has values that are not in ``levels``, or ``levels`` are not values of its type
    """
    values = polars2R(data.select(column)).rx2(column)
    observed = list(lib_base.levels(lib_base.factor(values)))
    if levels is None:
        return observed

    wanted = pl.DataFrame({column: _cast_levels(levels, column, data.schema[column])})
    wanted = polars2R(wanted).rx2(column)
    declared = list(lib_base.levels(lib_base.factor(values, levels=wanted)))
    missing = [value for value in observed if value not in declared]
    if missing:
        raise ValueError(
            f"'{column}' has values that are not in its levels {declared}: {missing}"
        )
    return declared


def _level_labels(values):
    """Values as the text R uses for factor levels, e.g. 4.0 as ``"4"``, from `base::as.character() <https://www.rdocumentation.org/packages/base/topics/character>`_.

    Args:
        values (Any): a single value, list, numpy array or polars Series

    Returns:
        R StrVector: one string per value
    """
    # strict=False: values can mix types, e.g. [4, 6.0]
    values = pl.DataFrame({"values": values}, strict=False)
    return lib_base.as_character(polars2R(values).rx2("values"))


def declare_columns(data, factors, contrasts):
    """Convert data to R and set the declared levels, then the declared codings, on its columns.

    Uses `base::factor() <https://www.rdocumentation.org/packages/base/topics/factor>`_
    and `stats::contrasts<- <https://www.rdocumentation.org/packages/stats/topics/contrasts>`_.
    A column with a coding but no levels gets R's ``factor(x)``.

    Args:
        data (DataFrame): polars DataFrame; not changed
        factors (dict | None): column name to levels
        contrasts (dict | None): column name to the name of an R coding function or a human-readable contrast matrix (ndarray)

    Returns:
        R data.frame: the data with the declared columns as factors
    """
    factors, contrasts = factors or {}, contrasts or {}
    set_column = getattr(lib_base, "[[<-")
    r_data = polars2R(data)
    for column in {**factors, **contrasts}:
        values = r_data.rx2(column)
        if column in factors:
            values = lib_base.factor(
                lib_base.as_character(values), levels=ro.StrVector(factors[column])
            )
        else:
            values = lib_base.factor(values)
        r_data = set_column(r_data, column, value=values)

    codings = {
        column: con2R(coding) if isinstance(coding, np.ndarray) else coding
        for column, coding in contrasts.items()
    }
    return set_codings(r_data, codings)


def check_declarations_kept(formula, r_data, factors, contrasts, is_mixed):
    """Raise if a call in the formula discards the levels or coding declared for a column, as ``factor(g)`` discards the coding of ``g``.

    R evaluates each call that uses a single declared column. If the result is a
    factor with the same set of levels as the column, in any order, its `levels() <https://www.rdocumentation.org/packages/base/topics/levels>`_
    and `contrasts() <https://www.rdocumentation.org/packages/stats/topics/contrasts>`_
    are compared with the column's by `identical() <https://www.rdocumentation.org/packages/base/topics/identical>`_.
    A call that gives other levels, like ``factor(g == "a")`` or ``factor(g, labels = ...)``,
    makes a new variable and is left to R. Codings are compared only for variables
    that get one: fixed effects and the left of random-effect bars. lme4 gives
    variables used only for grouping, like ``factor(g)`` in ``y ~ g + (1 | s/factor(g))``, no coding.

    Args:
        formula (str): model formula
        r_data (R data.frame): the data from :func:`declare_columns`
        factors (dict | None): column name to levels
        contrasts (dict | None): column name to coding
        is_mixed (bool): whether the formula is for ``lmer`` or ``glmer``, where ``|`` marks random effects

    Returns:
        None: it only raises

    Raises:
        ValueError: naming the call, what it discards and the column
    """
    factors, contrasts = factors or {}, contrasts or {}
    if not factors and not contrasts:
        return

    def same_levels(x, y):
        return lib_base.identical(lib_base.levels(x), lib_base.levels(y))[0]

    def same_coding(x, y):
        # Column names differ between equal codings
        codings = [lib_base.unname(lib_stats.contrasts(values)) for values in (x, y)]
        return lib_base.identical(*codings)[0]

    whole, coded = _formula_terms(formula, r_data, is_mixed)
    coded_variables = _formula_variables(coded)
    for variable in _formula_variables(whole):
        expression = lib_base.parse(text=variable)
        # all.vars() also lists names that are not columns, e.g. contr.sum
        columns = [c for c in lib_base.all_vars(expression) if c in r_data.names]
        if len(columns) != 1 or columns[0] not in {**factors, **contrasts}:
            continue
        column = columns[0]
        declared = r_data.rx2(column)
        used = lib_base.eval(expression, r_data)
        if not lib_base.is_factor(used)[0]:
            continue
        if not lib_base.setequal(lib_base.levels(used), lib_base.levels(declared))[0]:
            continue

        lost = []
        if column in factors and not same_levels(used, declared):
            lost.append("levels set with set_factors()")
        is_coded = variable in coded_variables
        if column in contrasts and is_coded and not same_coding(used, declared):
            lost.append("coding set with set_contrasts()")
        if lost:
            raise ValueError(
                f"{variable} in the formula discards the {' and the '.join(lost)} "
                f"for '{column}'. Use {column} in the formula instead, or call "
                f"unset_factors('{column}') to leave it to the formula"
            )


def _cast_if_unchanged(values, dtype):
    """Cast a polars Series to a type, or return it as it is if the cast would change a value"""
    cast = values.cast(dtype, strict=False)
    is_unchanged = cast.cast(values.dtype, strict=False).equals(values)
    return cast if is_unchanged else values


def _keep_training_types(data, training_data, declared):
    """Cast the integer columns of new data to the type their training columns have in R.

    ``polars2R()`` picks the R type of an integer column from its values, and R
    labels the integer 100000 ``"100000"`` but the double ``"1e+05"``, so the same
    ID could be a different group in new data. A column stays as it is if the cast
    would change a value. Float columns stay floats: as integers, ``x * x`` in a
    formula could overflow. Only in declared columns, which are used just for their
    labels, are whole floats treated as integers.

    Args:
        data (DataFrame): new data; not changed
        training_data (DataFrame): the data the model was fit to
        declared (Iterable[str]): columns given to ``set_factors()`` or ``set_contrasts()``

    Returns:
        DataFrame: the new data, with integer columns that ``polars2R()`` gives the training type
    """
    is_number = cs.integer() | cs.float()
    in_training = training_data.select(is_number).columns

    new_columns = []
    for values in data.select(is_number):
        if values.name not in in_training:
            continue
        if values.name in declared:
            values = _cast_if_unchanged(values, pl.Int64)
        if values.dtype.is_integer():
            training_type = _r_number_type(training_data[values.name])
            values = _cast_if_unchanged(values, training_type)
        new_columns.append(values)
    return data.with_columns(new_columns)


def prepare_new_data(data, training_data, levels):
    """Convert new data to R, giving integer columns the type and declared columns the levels they had in training.

    A value that is not a training level is kept as an extra level, so R raises
    its own error for it. Uses `base::factor() <https://www.rdocumentation.org/packages/base/topics/factor>`_.

    A float column that was an integer column in training, and is not declared,
    reaches R as a double, as it would in R itself. R labels groups by their text,
    so a float ID such as 100000.0 (``"1e+05"``) is not the integer training ID
    100000 (``"100000"``), and lme4 reports it as a new level.

    Args:
        data (DataFrame): polars DataFrame; not changed. Anything else, e.g. None or an R data.frame, is returned as it is
        training_data (DataFrame): the data the model was fit to; integer columns of ``data`` reach R as the type they have there, unless that would change a value, and float columns stay floats
        levels (dict): declared column name to its training levels, which whole floats match as integers do; columns that ``data`` does not have are skipped

    Returns:
        R data.frame: the new data
    """
    if not isinstance(data, pl.DataFrame):
        return data
    set_column = getattr(lib_base, "[[<-")
    r_data = polars2R(_keep_training_types(data, training_data, levels))
    for column, training_levels in levels.items():
        if column not in data.columns:
            continue
        values = lib_base.as_character(r_data.rx2(column))
        all_levels = lib_base.union(ro.StrVector(training_levels), values)
        values = lib_base.factor(values, levels=all_levels)
        r_data = set_column(r_data, column, value=values)
    return r_data


def factors_in_use(formula, r_data, contrasts, is_mixed, weights=None, subset=None):
    """The factors a model uses, with the levels and codings R uses for them.

    These are the factor, character and logical predictors in the fixed effects
    or on the left of a random-effect bar, declared or not. Variables used only
    for grouping, on the right of a bar, are not included because lme4 gives them
    no coding, and neither is the response.

    Levels and codings come from the `model.frame() <https://www.rdocumentation.org/packages/stats/topics/model.frame>`_
    that R's model functions build, without rows that have missing values or weights
    and without unused levels. R drops the coding of a factor that loses a level.

    Args:
        formula (str): model formula
        r_data (R data.frame): the data from :func:`declare_columns`
        contrasts (dict | None): column name to coding
        is_mixed (bool): whether the formula is for ``lmer`` or ``glmer``, where ``|`` marks random effects
        weights (ndarray, optional): observation weights. Defaults to None
        subset (list | ndarray, optional): the rows to use: one True or False per row, passed to R's ``subset``, which would read integers as its own 1-based row numbers. Defaults to None

    Returns:
        tuple[dict, dict]: each variable, under R's name for it (``"Student"``, ``"factor(cyl)"``), mapped to its levels, and to its coding: the declared one if R uses it, the matrix from `contrasts() <https://www.rdocumentation.org/packages/stats/topics/contrasts>`_ (ndarray, one row per level) if the formula sets one, otherwise the name of R's default in ``getOption("contrasts")``
    """
    contrasts = contrasts or {}
    whole, coded = _formula_terms(formula, r_data, is_mixed)
    coded_predictors = _formula_variables(lib_stats.delete_response(coded))
    row_values = {"weights": weights}
    if subset is not None:
        row_values["subset"] = subset
    row_values = convert_argkwarg_dict(row_values)
    frame = lib_stats.model_frame_default(
        whole, r_data, drop_unused_levels=True, **row_values
    )
    unordered_default, ordered_default = lib_base.getOption("contrasts")

    levels, codings = {}, {}
    # The frame has one column per variable, in the same order, then the weights,
    # which zip() leaves out. Its names have no backticks, so they match column names
    for variable, name, values in zip(_formula_variables(whole), frame.names, frame):
        is_categorical = (
            lib_base.is_factor(values)[0]
            or lib_base.is_character(values)[0]
            or lib_base.is_logical(values)[0]
        )
        if variable not in coded_predictors or not is_categorical:
            continue

        levels[name] = list(lib_base.levels(lib_base.factor(values)))
        if lib_base.is_null(lib_base.attr(values, "contrasts"))[0]:
            is_ordered = lib_base.is_ordered(values)[0]
            codings[name] = ordered_default if is_ordered else unordered_default
        elif name in contrasts:
            codings[name] = contrasts[name]
        else:
            codings[name] = R2numpy(lib_stats.contrasts(values))
    return levels, codings


def factor_columns(r_model, declared=None):
    """The names a fitted model uses as factors in its fixed effects: data columns, e.g. string predictors and ``cyl`` in ``factor(cyl)``, and logical model-frame variables, which are a column or a term such as ``I(wt > 3)``.

    Reads the predictors from `terms(model, fixed.only = TRUE) <https://www.rdocumentation.org/packages/stats/topics/terms>`_ and their values from `model.frame() <https://www.rdocumentation.org/packages/stats/topics/model.frame>`_. A variable that is a factor or character there contributes the columns that `all.vars() <https://www.rdocumentation.org/packages/base/topics/all.names>`_ finds in it. A logical variable contributes its own model-frame name: a boolean column's name, or a term's, e.g. ``I(wt > 3)``, so, as in emmeans, ``wt`` stays continuous.

    Args:
        r_model (R model | pymer4 model): fitted `lm`, `glm`, `lmer`, or `glmer` model
        declared (dict | list, optional): columns set as factors with ``.set_factors()``, which stay factors in a numeric term such as ``as.integer(cyl)``; a dict's keys are the column names. Defaults to None

    Returns:
        set: column names
    """
    r_model = convert_argkwarg_model(r_model)
    fixed_terms = lib_stats.terms(r_model, **{"fixed.only": True})
    response, *predictors = _formula_variables(fixed_terms)
    # The data R fitted: one column per variable in the formula
    frame = lib_stats.model_frame(r_model)
    variables = _formula_variables(lib_stats.terms(frame))

    columns = set(declared or {})
    for variable, name, values in zip(variables, frame.names, frame):
        if variable not in predictors:
            continue
        if lib_base.is_factor(values)[0] or lib_base.is_character(values)[0]:
            columns.update(lib_base.all_vars(lib_base.parse(text=variable)))
        elif lib_base.is_logical(values)[0]:
            columns.add(name)
    return columns
