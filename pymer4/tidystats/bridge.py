import numpy as np
import pandas as pd
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr as rpy2_importr
from rpy2.robjects import pandas2ri, numpy2ri
import rpy2.robjects as ro
import polars as pl
from polars import selectors as cs
from functools import cache, wraps


@cache
def importr(name):
    """Import an R package with rpy2's ``importr()`` once; later calls return the same object.

    ``importr()`` attaches the package and wraps every function it exports, which is
    slow, and pymer4's modules import the same packages.
    """
    return rpy2_importr(name)


lib_base = importr("base")
# R's `names<-`, which returns a copy of an object with new names
set_names = getattr(lib_base, "names<-")

__all__ = [
    "polars2R",
    "R2polars",
    "R2numpy",
    "numpy2R",
    "to_dict",
    "ensure_r_input",
    "ensure_py_output",
    "sanitize_polars_columns",
    "con2R",
    "convert_argkwarg_model",
    "convert_argkwarg_dataframe",
    "convert_argkwarg_list",
    "convert_argkwarg_numpy",
    "convert_argkwarg_none",
    "convert_argkwarg_dict",
]


def to_dict(listVector):
    """Recursively convert a named R list into a Python dict. Useful for seeing an ``lm()`` model object or the output of ``summary()`` as a Python dict.

    Elements named ``call`` or ``terms``, and elements of types it doesn't handle (functions, formulas, calls, ``NULL``, ...), are left out. Elements are keyed by their R names, so of two elements with the same name only the last is kept.

    Args:
        listVector (ListVector): named R list to convert

    Returns:
        dict: numeric and logical vectors and matrices as numpy arrays (logicals as 0/1 integers, factors as their integer codes), character vectors as lists, and nested lists, data frames and tibbles included, as dicts of their columns; a nested list that cannot be converted, e.g. one without names, is kept as an R ListVector

    Raises:
        TypeError: if ``listVector`` is not an R ListVector, or it has no names
    """

    if not isinstance(listVector, ro.vectors.ListVector):
        raise TypeError("Input must be an R ListVector")

    temp = dict(zip(listVector.names, listVector))

    out = dict()
    for key, orig_value in temp.items():
        # Ignore formula and call
        if key in ["call", "terms"]:
            continue
        # Numerics
        elif isinstance(
            orig_value,
            (ro.vectors.FloatVector, ro.vectors.IntVector, ro.vectors.BoolVector),
        ):
            new_value = R2numpy(orig_value)

        # Nested ListVectors
        elif isinstance(orig_value, ro.vectors.ListVector):
            try:
                new_value = to_dict(orig_value)
            except Exception:
                new_value = orig_value

        # StrVectors
        elif isinstance(orig_value, ro.vectors.StrVector):
            new_value = list(orig_value)

        # Data frames
        elif isinstance(orig_value, ro.vectors.DataFrame) or (
            hasattr(orig_value, "rclass") and "tbl_df" in list(orig_value.rclass)
        ):
            new_value = R2polars(orig_value)

        else:
            continue

        out[key] = new_value
    return out


def convert_argkwarg_dataframe(arg):
    """Convert args/kwargs that are Python DataFrames to proper R type(s)

    Args:
        arg (Any): value to convert

    Returns:
        R data.frame if ``arg`` is a polars DataFrame, otherwise ``arg`` unchanged
    """
    if isinstance(arg, pl.DataFrame):
        return polars2R(arg)
    return arg


def convert_argkwarg_list(arg):
    """Convert args/kwargs that are Python lists to proper R type(s)

    Args:
        arg (Any): value to convert

    Returns:
        R StrVector, BoolVector, FloatVector or IntVector if ``arg`` is a list, otherwise ``arg`` unchanged; None among booleans or numbers becomes ``NA``
    """
    if isinstance(arg, list):
        arg = [elem.item() if isinstance(elem, np.generic) else elem for elem in arg]
        # Check bools before numbers: Python bools are also ints
        if any(isinstance(elem, str) for elem in arg):
            arg = ro.StrVector(arg)
        # None among booleans is a logical NA, e.g. a null in a subset= mask
        elif any(isinstance(elem, bool) for elem in arg) and all(
            isinstance(elem, bool) or elem is None for elem in arg
        ):
            arg = ro.BoolVector(arg)
        # None among numbers is R's NA, e.g. a missing weight
        elif any(isinstance(elem, float) for elem in arg):
            arg = ro.FloatVector([ro.NA_Real if elem is None else elem for elem in arg])
        elif any(isinstance(elem, int) for elem in arg):
            arg = ro.IntVector(
                [ro.NA_Integer if elem is None else elem for elem in arg]
            )
    return arg


def convert_argkwarg_numpy(arg):
    """Convert args/kwargs that are numpy arrays or numbers to proper R type(s)

    Args:
        arg (Any): value to convert

    Returns:
        R vector or matrix if ``arg`` is a numpy array, a Python number if it is a numpy number, otherwise ``arg`` unchanged
    """
    if isinstance(arg, np.ndarray):
        return numpy2R(arg)
    if isinstance(arg, np.generic):
        return arg.item()
    return arg


def convert_argkwarg_none(arg):
    """Convert args/kwargs that are Python None to proper R type(s)

    Args:
        arg (Any): value to convert

    Returns:
        R ``NULL`` if ``arg`` is None, otherwise ``arg`` unchanged
    """
    if arg is None:
        arg = ro.NULL
    return arg


def convert_argkwarg_dict(arg):
    """Convert args/kwargs that are Python dicts to proper R type(s)

    Converts each value that is a DataFrame, list, numpy array, numpy number, None or pymer4 model; nested dicts become R ListVectors.

    Args:
        arg (Any): value to convert

    Returns:
        dict with converted values if ``arg`` is a dict, otherwise ``arg`` unchanged
    """
    if isinstance(arg, dict):
        return {key: _convert_value(value) for key, value in arg.items()}
    return arg


def _convert_value(value):
    """The R value ``ensure_r_input`` passes for one argument, positional or keyword"""
    if isinstance(value, dict):
        return ro.ListVector(convert_argkwarg_dict(value))
    value = convert_argkwarg_dataframe(value)
    value = convert_argkwarg_list(value)
    value = convert_argkwarg_numpy(value)
    value = convert_argkwarg_none(value)
    return convert_argkwarg_model(value)


def convert_argkwarg_model(arg):
    """Convert arg/kwargs that are pymer4 model objects to access their r_model attribute

    Args:
        arg (Any): value to convert

    Returns:
        the model's ``r_model`` if ``arg`` is a pymer4 model, otherwise ``arg`` unchanged
    """
    from ..models.base import model

    if isinstance(arg, model):
        return arg.r_model
    return arg


LARGEST_R_INTEGER = ro.r(".Machine$integer.max")[0]
# Doubles represent every integer exactly up to this size
LARGEST_EXACT_INTEGER = 2**53


def _r_number_type(column):
    """The polars type that matches the R type ``polars2R()`` gives a number column.

    Args:
        column (Series): integer or float column

    Returns:
        DataType: ``Float64`` (R double) for floats; for integers ``Int32`` (R integer), ``Float64`` if a value is beyond the range of R's integers, or ``String`` (R character) if a value is beyond ±2**53
    """
    if column.dtype.is_float():
        return pl.Float64
    # min() and max() are None if the column has no values
    largest_size = max(abs(column.min() or 0), abs(column.max() or 0))
    if largest_size > LARGEST_EXACT_INTEGER:
        return pl.String
    if largest_size > LARGEST_R_INTEGER:
        return pl.Float64
    return pl.Int32


def polars2R(df):
    """Local conversion of polars dataframe to R dataframe as recommended by rpy2

    Args:
        df (DataFrame): polars DataFrame; Enum columns become unordered R factors with the Enum's levels in its order; Categorical columns become character columns, so R sorts their levels when it makes them factors; Decimal columns become doubles; integer columns become R integers, or doubles if a value is beyond the range of R's integers, or text if a value is beyond ±2**53, where doubles cannot tell neighbouring integers apart; Date columns become R ``Date`` columns (days since 1970-01-01); Datetime columns become R ``POSIXct`` columns in their time zone, with naive date-times read as UTC, so R sees the same instants on every machine; nulls become ``NA``

    Returns:
        R data.frame, or ``df`` unchanged if it is not a polars DataFrame
    """
    if isinstance(df, pl.DataFrame):
        # A Categorical has no level order of its own, so it goes over as text and
        # R sorts its levels; an Enum keeps its declared order. rpy2 would turn
        # Decimals into text
        df = df.with_columns(
            cs.categorical().cast(pl.String), cs.decimal().cast(pl.Float64)
        )
        df = df.with_columns(
            column.cast(_r_number_type(column)) for column in df.select(cs.integer())
        )
        # rpy2 reads a naive date-time as the machine's local time
        df = df.with_columns(cs.datetime(time_zone=None).dt.replace_time_zone("UTC"))
        # Integers go over as floats: rpy2 turns the integer types and values
        # that R does not have into text. _restore_numbers() makes them integers again.
        # Dates go over as days since 1970-01-01, which _restore_dates() makes R Dates
        pandas_df = df.with_columns(
            cs.integer().cast(pl.Float64),
            cs.date().cast(pl.Int32).cast(pl.Float64),
        ).to_pandas()
        # polars converts Enums to *ordered* pandas categoricals, which would become
        # ordered R factors with polynomial contrasts. pymer4 factors are unordered.
        for name in pandas_df.select_dtypes("category").columns:
            pandas_df[name] = pandas_df[name].cat.as_unordered()
        with localconverter(ro.default_converter + pandas2ri.converter):
            data = ro.conversion.get_conversion().py2rpy(pandas_df)
        data = _restore_numbers(df, data)
        return _restore_dates(df, data)
    return df


def _restore_dates(df, r_data):
    """Make the Date columns of ``df``, which reach R as days since 1970-01-01, R ``Date`` columns.

    Nulls, which pandas holds as ``NaN``, become ``NA``.
    Uses `base::as.Date() <https://www.rdocumentation.org/packages/base/topics/as.Date>`_
    and `base::is.na<- <https://www.rdocumentation.org/packages/base/topics/NA>`_.
    """
    set_na = getattr(lib_base, "is_na<-")
    set_column = getattr(lib_base, "[[<-")
    for column in df.select(cs.date()):
        days = r_data.rx2(column.name)
        if column.null_count() > 0:
            null_rows = column.is_null().arg_true() + 1  # R counts rows from 1
            days = set_na(days, value=ro.IntVector(null_rows.to_list()))
        r_data = set_column(r_data, column.name, value=lib_base.as_Date(days))
    return r_data


def _restore_numbers(df, r_data):
    """Give R the integers and nulls of the number columns of ``df``, which reach it as floats.

    Integer columns of ``df``, which ``polars2R()`` leaves only where the values fit
    R's integers, become R integers. Nulls, which pandas holds as ``NaN``, become ``NA``:
    R's ``factor()`` would make ``NaN`` a level. A ``NaN`` in ``df`` stays ``NaN``.
    Uses `base::as.integer() <https://www.rdocumentation.org/packages/base/topics/integer>`_
    and `base::is.na<- <https://www.rdocumentation.org/packages/base/topics/NA>`_.
    """
    set_na = getattr(lib_base, "is_na<-")
    set_column = getattr(lib_base, "[[<-")
    for column in df.select(cs.integer() | cs.float()):
        is_integer = column.dtype.is_integer()
        if not is_integer and column.null_count() == 0:
            continue
        values = r_data.rx2(column.name)
        if column.null_count() > 0:
            null_rows = column.is_null().arg_true() + 1  # R counts rows from 1
            values = set_na(values, value=ro.IntVector(null_rows.to_list()))
        if is_integer:
            values = lib_base.as_integer(values)
        r_data = set_column(r_data, column.name, value=values)
    return r_data


def _restore_missing(rdf, pandas_df):
    """Mark R's NA in integer and logical columns of ``pandas_df`` as missing.

    rpy2 hands them over as the integer -2147483648; columns holding them become
    pandas nullable ``Int64`` or ``boolean`` columns, which polars reads as null.
    """
    for position, column in enumerate(rdf):
        if isinstance(column, ro.vectors.FactorVector) or not isinstance(
            column, (ro.vectors.IntVector, ro.vectors.BoolVector)
        ):
            continue
        missing = np.asarray(lib_base.is_na(column), dtype=bool)
        if not missing.any():
            continue
        values = np.where(missing, 0, np.asarray(lib_base.as_integer(column)))
        if isinstance(column, ro.vectors.BoolVector):
            array = pd.arrays.BooleanArray(values.astype(bool), missing)
        else:
            array = pd.arrays.IntegerArray(values.astype("int64"), missing)
        pandas_df.isetitem(position, array)


def _r_column_types(rdf, names):
    """The polars types of an R data.frame's character, logical and integer columns.

    pandas infers a column's type from its values, so a column with no values, or
    with only ``NA``, would arrive as a float column whatever its type in R.
    """
    types = {}
    for name, column in zip(names, rdf):
        if isinstance(column, ro.vectors.FactorVector) or "Date" in column.rclass:
            continue
        if isinstance(column, ro.vectors.StrVector):
            types[name] = pl.String
        elif isinstance(column, ro.vectors.BoolVector):
            types[name] = pl.Boolean
        elif isinstance(column, ro.vectors.IntVector):
            types[name] = pl.Int64
    return types


def _restore_nan(rdf, pl_df):
    """Make R's ``NaN`` a polars ``NaN``: pandas holds ``NaN`` and ``NA`` alike, and polars reads both as null.

    Uses `base::is.nan() <https://www.rdocumentation.org/packages/base/topics/is.finite>`_, which is False for ``NA``.
    """
    for position, column in enumerate(rdf):
        name = pl_df.columns[position]
        # Dates and date-times are numbers in R but not in polars
        if (
            not isinstance(column, ro.vectors.FloatVector)
            or not pl_df[name].dtype.is_float()
        ):
            continue
        is_nan = np.asarray(lib_base.is_nan(column), dtype=bool)
        if is_nan.any():
            pl_df = pl_df.with_columns(
                pl.when(pl.Series(is_nan))
                .then(float("nan"))
                .otherwise(pl.col(name))
                .alias(name)
            )
    return pl_df


def R2polars(rdf):
    """Local conversion of R dataframe to polars as recommended by rpy2

    A column holding a matrix (e.g. ``broom::augment()``'s column for a formula term like ``poly(x, 2)``) is split into one column per matrix column by R's ``data.frame()``, named ``<name>_1`` ... ``<name>_k``.

    Args:
        rdf (R data.frame): R data.frame or tibble

    Returns:
        DataFrame: polars DataFrame with ``.`` in column names replaced by ``_`` (a leading ``.`` is kept) and any ``.rownames`` column dropped; character, logical and integer columns are ``String``, ``Boolean`` and ``Int64`` columns, also when they have no rows or only ``NA``; factors, ordered or not, become ``pl.Enum`` columns with R's levels in R's order, unused levels included, and ``NA`` as null; in number columns ``NA`` is null and ``NaN`` stays ``NaN``; ``rdf`` unchanged if already a polars DataFrame
    """
    if not isinstance(rdf, pl.DataFrame):
        if any(lib_base.is_matrix(column)[0] for column in rdf):
            rdf = lib_base.do_call(
                "data.frame",
                lib_base.c(lib_base.as_list(rdf), **{"check.names": False}),
            )
        with localconverter(ro.default_converter + pandas2ri.converter):
            pandas_df = ro.conversion.get_conversion().rpy2py(rdf)
            pandas_df = pandas_df.map(
                lambda elem: np.nan if elem is ro.NA_Character else elem
            )
        _restore_missing(rdf, pandas_df)
        dates = [
            pandas_df.columns[position]
            for position, column in enumerate(rdf)
            if "Date" in column.rclass
        ]
        factor_levels = {
            # NA can be a level, e.g. from addNA(); its rows arrive as null
            pandas_df.columns[position]: [
                level for level in column.levels if level is not ro.NA_Character
            ]
            for position, column in enumerate(rdf)
            if isinstance(column, ro.vectors.FactorVector)
        }
        pl_df = pl.from_pandas(pandas_df).cast(_r_column_types(rdf, pandas_df.columns))
        pl_df = _restore_nan(rdf, pl_df)
        if dates:
            # rpy2 hands R's Date columns over as days since 1970-01-01
            pl_df = pl_df.with_columns(pl.col(dates).cast(pl.Int32).cast(pl.Date))
        # pandas categoricals become polars Categoricals, which sort as text
        # and drop unused levels; an Enum keeps R's levels in R's order
        pl_df = pl_df.with_columns(
            pl.col(name).cast(pl.String).cast(pl.Enum(levels))
            for name, levels in factor_levels.items()
        )
        pl_df = sanitize_polars_columns(pl_df)
        return pl_df
    return rdf


def numpy2R(arr):
    """Local conversion of numpy array to R array as recommended by rpy2

    Args:
        arr (ndarray): numpy array

    Returns:
        R vector or matrix, or ``arr`` unchanged if it is not a numpy array
    """
    if isinstance(arr, np.ndarray):
        with localconverter(ro.default_converter + numpy2ri.converter):
            data = ro.conversion.get_conversion().py2rpy(arr)
        return data
    return arr


def R2numpy(rarr):
    """Local conversion of R array to numpy as recommended by rpy2.

    Copies the values: ``np.asarray()`` would return a view of memory that R owns,
    which R can free once the R object is no longer referenced.

    Args:
        rarr (R vector): R vector or matrix

    Returns:
        ndarray: copy of the values; ``rarr`` unchanged if already a numpy array
    """
    if not isinstance(rarr, np.ndarray):
        return np.array(rarr)
    return rarr


def _python_column_name(name):
    """The polars name of R's column ``name``: '.' becomes '_', except a leading '.' (R's ``.std.resid`` is ``.std_resid``), so R's added columns never clash with data columns"""
    prefix = "." if name.startswith(".") else ""
    return prefix + name.removeprefix(".").replace(".", "_")


def _Rdot_to_Pyunder(df):
    """Rename the columns of ``df`` with ``_python_column_name()``; raises if two columns would get the same name"""
    new_cols = [_python_column_name(c) for c in df.columns]
    for new_name in new_cols:
        sources = [old for old, new in zip(df.columns, new_cols) if new == new_name]
        if len(sources) > 1:
            raise ValueError(
                f"R's columns {sources[0]!r} and {sources[1]!r} would both be named "
                f"{new_name!r}, because '.' in a column name becomes '_'. Rename one of them in the data"
            )
    df.columns = new_cols
    return df


def ensure_py_output(func):
    """
    Decorator that converts R outputs to Python equivalents. Currently this includes:

    - R FloatVector -> numpy array
    - R StrVector -> list
    - R dataframe/tibble -> polars dataframe
    - R ListVector of Dataframes -> list of polars dataframes, each with a ``level`` column from the R row names and its other columns named as in R

    A list with a single element is returned as that element.

    Args:
        func (Callable): function returning R objects

    Returns:
        Callable: the wrapped function
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)

        # Check if result is an R FloatVector
        if isinstance(result, ro.vectors.FloatVector):
            result = R2numpy(result)

        # Check if result is an R StrVector
        elif isinstance(result, ro.vectors.StrVector):
            result = list(result)

        # Check if result is an R dataframe
        elif isinstance(result, ro.vectors.DataFrame):
            result = R2polars(result)

        # Check if result is a tibble
        elif hasattr(result, "rclass") and "tbl_df" in list(result.rclass):
            result = R2polars(result)

        # Check if result is an R ListVector
        # typically a list of DataFrames
        elif isinstance(result, ro.vectors.ListVector):
            if len(result) == 0:
                return []
            if isinstance(result[0], ro.vectors.DataFrame):
                out = []
                for df in result:
                    row_names = list(lib_base.row_names(df))
                    # The columns are model terms: keep R's names, as in .result_fit.
                    # They are converted under numbered names, because R2polars()
                    # changes '.' to '_', so terms such as ga.b and ga_b would collide
                    names = list(df.names)
                    numbered = set_names(
                        df, value=ro.StrVector([f"V{i}" for i in range(len(names))])
                    )
                    table = R2polars(numbered)
                    table.columns = names
                    table = table.with_columns(level=np.array(row_names)).select(
                        "level", cs.exclude("level")
                    )
                    out.append(table)
                result = out
            if len(result) == 1:
                result = result[0]

        return result

    return wrapper


def _drop_rownames(result):
    """
    Drops the `.rownames` column some R funcs add
    """

    return result.drop(".rownames", strict=False)


def sanitize_polars_columns(result):
    """
    Clean up polars columns using auxiliary functions

    Replaces ``.`` in column names with ``_`` except a leading ``.``, and drops any ``.rownames`` column.

    Args:
        result (DataFrame): polars DataFrame converted from R

    Returns:
        DataFrame: the cleaned DataFrame
    """

    result = _Rdot_to_Pyunder(result)
    result = _drop_rownames(result)

    return result


def ensure_r_input(func):
    """Decorator that converts function arguments that are Python types into corresponding R types. Currently this includes:

    - polars DataFrames
    - python lists
    - numpy arrays
    - python dictionaries, which become R lists
    - python None types
    - pymer4 model objects

    Positional and keyword arguments get the same conversions.

    Args:
        func (Callable): function that takes R objects

    Returns:
        Callable: the wrapped function
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        converted_args = [_convert_value(arg) for arg in args]
        converted_kwargs = convert_argkwarg_dict(kwargs)
        return func(*converted_args, **converted_kwargs)

    return wrapper


def con2R(arr):
    """
    Convert human-readable contrasts into a form that R requires. Works like the `make.contrasts() <https://www.rdocumentation.org/packages/gmodels/topics/make.contrasts>`_ function from the `gmodels <https://cran.r-project.org/web/packages/gmodels/index.html>`_ package, in that it will auto-solve for the remaining orthogonal k-1 contrasts if fewer than k-1 contrasts are specified.

    Args:
        arr (np.ndarray | list): 1d or 2d numpy array with each row reflecting a unique contrast and each column a factor level

    Returns:
        A 2d numpy array useable with the contrasts argument of R models

    Raises:
        ValueError: if ``arr`` has more than 2 dimensions, has k or more contrasts for k levels, or its contrasts are co-linear
    """

    if isinstance(arr, list):
        arr = np.array(arr)
    if arr.ndim < 2:
        arr = np.atleast_2d(arr)
    elif arr.ndim > 2:
        raise ValueError(
            f"input array should be 1d or 2d but a {arr.ndim}d array was passed"
        )

    nrow, ncol = arr.shape[0], arr.shape[1]

    # At most k-1 contrasts are possible
    if nrow >= ncol:
        raise ValueError(
            f"Too many contrasts requested ({nrow}). Must be less than the number of factor levels ({ncol})."
        )

    # Pseudo-invert request contrasts
    value = np.linalg.pinv(arr)
    v_nrow, v_ncol = value.shape[0], value.shape[1]

    # Upper triangle of R is the same as result from qr() in R
    Q, R = np.linalg.qr(np.column_stack([np.ones((v_nrow, 1)), value]), mode="complete")
    if np.linalg.matrix_rank(R) != v_ncol + 1:
        raise ValueError(
            "Singular contrast matrix. Some of the requested contrasts are perfectly co-linear."
        )
    cm = Q[:, 1:ncol]
    cm[:, :v_ncol] = value

    return cm


def R2con(arr):
    """
    Convert R-flavored contrast matrix to interpretable contrasts as would be specified by user. `Reference <https://rstudio-pubs-static.s3.amazonaws.com/65059_586f394d8eb84f84b1baaf56ffb6b47f.html>`_

    Args:
        arr (np.ndarray): 2d contrast matrix output from R's contrasts() function.

    Returns:
        np.ndarray: 2d array organized as contrasts X factor levels
    """

    intercept = np.ones((arr.shape[0], 1))
    mat = np.column_stack([intercept, arr])
    inv = np.linalg.inv(mat)
    return inv
