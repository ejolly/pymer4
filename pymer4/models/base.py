from ..tidystats.broom import glance, augment, tidy_anova, fixed_effects
from ..tidystats.stats import (
    cor,
    design_matrix,
    design_rows,
    _design_terms,
    model_matrix,
    used_rows,
    augmented_rows,
    contrast_codings,
    family as r_family,
    _stats_function_name,
)
from ..tidystats.multimodel import predict, simulate
from ..tidystats.emmeans_lib import (
    emmeans,
    emtrends,
    grid_levels,
    has_transformation,
    joint_tests,
    ref_grid,
)
from ..tidystats.easystats import (
    coefficient_name,
    model_performance,
    check_collinearity,
)
from ..tidystats.plutils import join_on_common_cols
from ..tidystats.lme4 import ngrps
from ..tidystats.residuals import residual_panels
from ..tidystats.tables import anova_table
from ..tidystats.declarations import (
    _level_labels,
    check_declarations_kept,
    declare_columns,
    factor_columns,
    factor_levels,
    factors_in_use,
    prepare_new_data,
)
from ..tidystats.bridge import con2R
from ..explore import explore_ame, explore_mem, parse_explore
from ..rfuncs import get_summary
import polars as pl
from polars import DataFrame, Series, col
from .rconsole import RConsole, print_r_messages
from .. import plots
import inspect
import numpy as np
import pandas as pd
from functools import wraps


def _check_column_names(data):
    """Raise if data has columns starting with ``.``, which ``fit()`` reserves for the columns it adds from R (``.fitted``, ``.resid``, ...)"""
    reserved = [c for c in data.columns if c.startswith(".")]
    if reserved:
        raise ValueError(
            "Column names starting with '.' are reserved for the columns fit() "
            "adds from R (.fitted, .resid, ...); rename "
            + ", ".join(repr(c) for c in reserved)
        )


def _subset_mask(subset, n_rows):
    """``subset=`` as R takes it: a list of one True or False per row of the data, with None for each missing value (a polars null, or ``None``, ``NaN`` or ``pd.NA`` in pandas), which reaches R as ``NA``. R leaves out rows whose ``subset`` value is ``NA``, as it does rows marked False.

    Args:
        subset (list | tuple | ndarray | Series): the mask given as ``subset=``
        n_rows (int): number of rows of the data

    Returns:
        list: the mask, Python booleans and None

    Raises:
        ValueError: if ``subset`` is text, holds a value that is neither a boolean nor missing, e.g. a number, which R would read as its own 1-based row number, or does not have one value per row, which R would recycle or pad without an error
    """
    example = "e.g. subset=data['cyl'] > 4"
    if isinstance(subset, str):
        raise ValueError(
            "subset= takes one True or False per row of the data, not an "
            f"expression as text, {example}"
        )
    if isinstance(subset, Series):
        values = subset.to_list()
    elif isinstance(subset, pd.Series):
        values = [None if pd.isna(v) else v for v in subset.to_list()]
    else:
        values = np.atleast_1d(np.asarray(subset, dtype=object)).ravel().tolist()
    for value in values:
        if not (value is None or value is pd.NA or isinstance(value, (bool, np.bool_))):
            raise ValueError(
                "subset= takes one True or False (or None, for missing) per row of "
                f"the data, not {type(value).__name__} values such as {value!r}; R "
                f"would read numbers as its own 1-based row numbers, {example}"
            )
    if len(values) != n_rows:
        raise ValueError(
            f"subset= takes one True or False per row of the data, which has "
            f"{n_rows} rows, not {len(values)} values, {example}"
        )
    return [
        None if value is None or value is pd.NA else bool(value) for value in values
    ]


def _align_rows(table, used_rows, n_rows):
    """Spread the rows of ``table``, one per row R used in a fit, over all ``n_rows`` rows of the data; rows R dropped get nulls"""
    # "_row" cannot clash: the columns of table are R's, which start with "."
    numbered = table.with_columns(_row=Series(used_rows, dtype=pl.Int64))
    all_rows = DataFrame({"_row": np.arange(n_rows, dtype=np.int64)})
    aligned = all_rows.join(numbered, on="_row", how="left", maintain_order="left")
    return aligned.drop("_row")


def requires_fit(func):
    """Decorator for methods that require the model to be fitted.

    This decorator checks if the model has been fitted before executing the method.
    If not fitted, raises a ValueError.

    Args:
        func (Callable): model method to wrap

    Returns:
        Callable: the wrapped method

    Example:
        @requires_fit
        def summary(self):
            # This will raise an error if the model is not fitted
            return self._summary_func(self)
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if not self.fitted:
            self._check_version()
            raise ValueError(
                f"You must .fit() the model before calling .{func.__name__}()"
            )
        return func(self, *args, **kwargs)

    return wrapper


def enable_logging(func):
    """Handles the verbose argument for model methods that print to the R console.

    Sends R's console output to this model (the rpy2 callbacks are global, so another model may hold them) and clears captured R messages, runs the method, then prints the captured messages, except those in ``UNPRINTED_R_MESSAGES``, unless the method was called with ``verbose=False``. ``verbose`` is passed on only to methods that name it as a parameter; for the others it is removed, so it never reaches R through ``**kwargs``.

    Args:
        func (Callable): model method to wrap

    Returns:
        Callable: the wrapped method
    """
    names_verbose = "verbose" in inspect.signature(func).parameters

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if names_verbose:
            verbose = kwargs.get("verbose", True)
        else:
            verbose = kwargs.pop("verbose", True)
        # A decorated method called by another, e.g. lmer.fit() calling
        # model.fit(), leaves capturing and printing to the outer call
        if getattr(self, "_logging_active", False):
            return func(self, *args, **kwargs)
        self._capture_r_output()
        self._logging_active = True
        try:
            result = func(self, *args, **kwargs)
        finally:
            self._logging_active = False
        if verbose:
            print_r_messages(self.r_console)
        return result

    return wrapper


def requires_result(attr_name):
    """Decorator for methods that require a specific result attribute to exist.

    This decorator checks if the specified attribute exists before executing the method.
    If the attribute doesn't exist, raises a ValueError.

    Args:
        attr_name (str): Name of the attribute to check for

    Returns:
        Callable: decorator that wraps a model method

    Example:
        @requires_result('result_jointtest')
        def summary_jointtest(self):
            # This will raise an error if result_jointtest doesn't exist
            return anova_table(self)
    """

    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if getattr(self, attr_name, None) is None:
                raise ValueError(
                    f"First use .{attr_name.split('_')[-1]}() before calling .{func.__name__}()"
                )
            return func(self, *args, **kwargs)

        return wrapper

    return decorator


class model(RConsole):
    """Base model class

    The formula can transform continuous predictors: `center(x) <https://easystats.github.io/datawizard/reference/center.html>`_ subtracts the mean, `standardize(x) <https://easystats.github.io/datawizard/reference/standardize.html>`_ z-scores, `normalize(x) <https://easystats.github.io/datawizard/reference/normalize.html>`_ maps to 0-1 and `rescale(x, to = c(0, 10)) <https://easystats.github.io/datawizard/reference/rescale.html>`_ maps to a given range. R applies the mean, SD or range of the training data to new data, so ``.predict()``, ``.empredict()`` and ``.emmeans(at=...)`` take raw values.

    After ``.fit()``, ``.params`` holds only each term's estimate. Its standard error, confidence interval, test statistic, degrees of freedom and p-value are in ``.result_fit``.

    Do not use `ranktransform() <https://easystats.github.io/datawizard/reference/ranktransform.html>`_ or center within groups in the formula: R recomputes both from the new data, so predictions are wrong but no error is raised. Add a column with ``pymer4.expressions`` instead, e.g. ``rank("x")`` or ``center("x").over("g")``, and pass new values on that column's scale.

    Do not put ``center()``, ``standardize()``, ``normalize()`` or ``rescale()`` inside another call either, e.g. ``I(center(x)^2)``: R then recomputes the mean, SD or range from the new data, so predictions are wrong but no error is raised. Use ``poly(x, 2)`` for a quadratic. Another call inside them works, e.g. ``center(log(x))``.

    Args:
        formula (str): R-style model formula
        data (DataFrame): polars DataFrame; column names may not start with '.', which marks the columns ``fit()`` adds from R
        family (str, optional): name of an R family function (e.g. "binomial"); None for gaussian models. Defaults to None
        link (str, optional): link function for ``family``; "default" uses the family's default link. Defaults to "default"
        weights (str | list | ndarray, optional): column name, list or array of observation weights; None in a list is missing. Defaults to None
        **kwargs: passed to the R model-fitting function when the model is fit, e.g. ``subset``: one True or False per row of the data, as a list, tuple, array or Series, e.g. ``subset=data["cyl"] > 4``; a missing value (a null, or None in a list) leaves the row out, as ``NA`` does in R

    Raises:
        TypeError: if ``data`` is not a polars DataFrame; convert a pandas DataFrame with ``polars.from_pandas(df)``
        ValueError: if ``subset`` is text, holds a value that is neither a boolean nor missing, e.g. a number, which R would read as its own 1-based row number, or does not have one value per row
        ValueError: if ``contrasts`` is given; use ``.set_contrasts()`` or ``C()`` in the formula
        ValueError: if ``offset`` is given; use `offset() <https://www.rdocumentation.org/packages/stats/topics/offset>`_ in the formula, which ``.predict()`` applies to new data
    """

    # The formula as the user wrote it, which is what R fits. None for models
    # saved by versions before 0.10.0, which can be read but not fitted.
    _user_formula = None

    # What set_factors() and set_contrasts() declared: column name to levels, and
    # column name to a coding name or contrast matrix. None if nothing is declared,
    # which is also the default for models saved before these existed.
    _factors = None
    _contrasts = None

    # The column name weights were given as, read again when .data is assigned;
    # None for weights given as a list or array, and for models saved without it
    _weights_column = None

    # Whether ``|`` in the formula marks random effects; True for lmer and glmer
    _is_mixed = False

    # Arguments passed to every emmeans call; lmer and glmer set degrees of freedom
    _emmeans_options = {}

    def __init__(
        self,
        formula,
        data,
        family=None,
        link="default",
        weights=None,
        **kwargs,
    ):
        if kwargs.get("subset") is not None:
            kwargs["subset"] = _subset_mask(kwargs["subset"], len(data))
        if "contrasts" in kwargs:
            raise ValueError(
                "contrasts= is not an argument for creating a model; use "
                ".set_contrasts() or C() in the formula, e.g. C(g, contr.sum)"
            )
        if "offset" in kwargs:
            raise ValueError(
                "offset= is not an argument for creating a model; use offset() "
                "in the formula with a column of the data, e.g. y ~ x + offset(o)"
            )
        self._r_func: callable = lambda _: None
        self._summary_func: callable = lambda _: None
        self._augmented_cols = None
        self._user_formula = formula
        self._weights = None
        self._weights_column = weights if isinstance(weights, str) else None
        self._factors = None
        self._contrasts = None
        self.data = data
        self._family = family.capitalize() if family == "gamma" else family
        self._link = link
        self._result_fit = None
        self._fit_stats = None
        self._result_anova = None
        self._result_boots = None
        self._result_boots_summary = None
        self._result_emmeans = None
        self._result_vif = None
        self._r_model = None
        self._design_matrix = None
        self._params = None
        self._fitted = False
        self._init_kwargs = kwargs
        self._capture_r_output()
        self._configure_family_link()
        self._handle_weights(weights)

    def __repr__(self):
        """Return a string representation of the model.

        Returns:
            str: String representation including class name, fitted status, and formula
        """
        if self.family is None:
            out = "{}(fitted={}, formula={})".format(
                self.__class__.__module__,
                self.fitted,
                self.formula,
            )
        else:
            out = "{}(fitted={}, formula={}, family={}, link={})".format(
                self.__class__.__module__,
                self.fitted,
                self.formula,
                self.family,
                self.link,
            )
        return out

    @property
    def formula(self):
        """The model formula as written, which is what R fits; read-only"""
        if self._user_formula is None:
            # Models saved by 0.9 stored the formula as an attribute
            return self.__dict__.get("formula")
        return self._user_formula

    @property
    def data(self):
        """Your data; ``.fit()`` appends R's columns, which start with a dot: ``.fitted``, ``.resid``, ``.hat``, ...

        Assigning new data marks the model as unfitted and clears the results of the last fit, as ``.set_factors()`` does, and reads weights given as a column name from the new data. The columns the last fit added can stay in the new data until the next ``.fit()`` replaces them.

        Weights given as a list or array are kept as they are, so new data needs the same number of rows. So does a ``subset`` mask, which cannot be changed after the model is created.

        Raises:
            TypeError: if the data is not a polars DataFrame; convert a pandas DataFrame with ``polars.from_pandas(df)``
            ValueError: if a column of new data starts with '.' and is not one the last fit added, if the new data lacks the column the weights were read from, or if the model has a ``subset`` with a different number of values than the new data has rows
        """
        return self._data

    @data.setter
    def data(self, data):
        if not isinstance(data, DataFrame):
            raise TypeError(
                f"data must be a polars DataFrame, not {type(data).__module__}.{type(data).__name__}; "
                "convert a pandas DataFrame with polars.from_pandas(df)"
            )
        _check_column_names(data.drop(self._augmented_cols or [], strict=False))
        if (
            self._weights_column is not None
            and self._weights_column not in data.columns
        ):
            raise ValueError(
                f"The model's weights are the column {self._weights_column!r}, which the data does not have"
            )
        subset = getattr(self, "_init_kwargs", {}).get("subset")
        if subset is not None and len(subset) != data.height:
            raise ValueError(
                f"The model's subset= has {len(subset)} values and the new data has "
                f"{data.height} rows; a model's subset cannot be changed, so create a "
                "new model with a subset for the new data"
            )
        self._data = data
        self._clear_results()
        self._handle_weights(self._weights_column)

    @property
    def fitted(self):
        """Whether ``.fit()`` has finished since the model was created or last changed by ``.set_factors()``, ``.unset_factors()``, ``.set_contrasts()`` or assigning ``.data``; False while ``.fit()`` runs, bootstrap included. The fitted values are in ``.data[".fitted"]``"""
        return self._fitted

    @property
    def r_model(self):
        """The fitted R model object; pass it to ``tidystats`` functions for anything pymer4 has no method for. ``None`` before the first ``.fit()``; it stays until the next fit replaces it"""
        return self._r_model

    @property
    def family(self):
        """The error distribution, e.g. ``"binomial"``; ``None`` for ``lm`` and ``lmer``"""
        return self._family

    @property
    def link(self):
        """The link function R uses, e.g. ``"logit"``, the family's default unless the model was created with another; ``"default"`` for ``lm`` and ``lmer``"""
        return self._link

    @property
    def weights(self):
        """The observation weights R fits with, as a numpy array, from the column, list or array the model was created with; ``None`` without weights"""
        return self._weights

    @property
    def params(self):
        """The estimates: the ``term`` and ``estimate`` columns of ``.result_fit``; ``None`` until ``.fit()``"""
        return self._params

    @property
    def result_fit(self):
        """Estimates with standard errors, intervals and tests, from ``broom::tidy()`` (``lm``, ``glm``) or ``broom.mixed::tidy()`` (``lmer``, ``glmer``); ``None`` until ``.fit()``"""
        return self._result_fit

    @property
    def result_boots(self):
        """Bootstrap draws, one column per statistic, from ``.fit(conf_method="boot")`` with ``save_boots=True``; otherwise ``None``"""
        return self._result_boots

    @property
    def result_boots_summary(self):
        """R's summary of the bootstrap, one row per statistic: ``term``, ``statistic`` (the estimate), ``bias``, ``std_error``, ``conf_low`` and ``conf_high``, from ``broom::tidy()`` of the bootstrap; ``None`` unless the model was fit with ``conf_method="boot"``"""
        return self._result_boots_summary

    @property
    def result_anova(self):
        """Alias for ``.result_jointtest``"""
        return self._result_anova

    @property
    def result_emmeans(self):
        """Alias for ``.effects``"""
        return self._result_emmeans

    @property
    def result_vif(self):
        """The table of the last ``.vif()`` call, one row per term: ``term``, ``vif`` and ``ci_increase_factor``; ``None`` until it is called"""
        return self._result_vif

    # Models saved by 0.9 and by earlier 0.10 commits stored these as plain
    # attributes, which the read-only properties of the same names now hide;
    # __setstate__ moves each to the private attribute its property reads
    _SAVED_NAMES = {
        "data": "_data",
        "design_matrix": "_design_matrix",
        "result_fit_stats": "_fit_stats",
        "fitted": "_fitted",
        "r_model": "_r_model",
        "family": "_family",
        "link": "_link",
        "weights": "_weights",
        "params": "_params",
        "result_fit": "_result_fit",
        "result_boots": "_result_boots",
        "result_boots_summary": "_result_boots_summary",
        "result_anova": "_result_anova",
        "result_emmeans": "_result_emmeans",
        "result_vif": "_result_vif",
        "varying_params": "_varying_params",
        "ranef": "_ranef",
        "ranef_var": "_ranef_var",
        "convergence_status": "_convergence_status",
    }

    def __setstate__(self, state):
        """Restore a pickled model, moving values saved under the names in ``_SAVED_NAMES`` to their private attributes"""
        for saved, private in self._SAVED_NAMES.items():
            if saved in state:
                state[private] = state.pop(saved)
        self.__dict__.update(state)

    def _configure_family_link(self):
        """Configure the R family and link function objects for the model."""

        if self.family is not None:
            # The link R uses, e.g. "logit" for binomial() when none is named
            self._r_family_link, self._link = r_family(self.family, self.link)

    def _handle_weights(self, weights):
        """Set ``.weights`` from a column name, list or array. A None in a list is missing, like a null in a column."""
        if weights is None:
            return

        if isinstance(weights, str):
            self._weights = self.data[weights].to_numpy()
        elif isinstance(weights, list):
            self._weights = np.array([np.nan if w is None else w for w in weights])
        elif isinstance(weights, np.ndarray):
            self._weights = weights
        else:
            raise ValueError(
                "weights must be a string (column name), list, or numpy array"
            )

    def _initialize(self):
        """Set up the R model with the declared factor levels and codings, weights, family and link, passing the keyword arguments the model was created with to the R model function."""
        formula, data = self._r_formula_and_data()
        if self.weights is not None:
            self._init_kwargs["weights"] = self.weights
        if self.family is not None:
            self._init_kwargs["family"] = self._r_family_link

        check_declarations_kept(
            formula, data, self._factors, self._contrasts, self._is_mixed
        )
        self._r_model = self._r_func(formula, data, **self._init_kwargs)

    def _r_formula_and_data(self):
        """The formula and R data.frame that ``fit()`` passes to R.

        Levels and codings are set on the columns of R's data, so every term that uses a column, random-effect terms included, uses them.

        Raises:
            ValueError: if the model was saved by a version before 0.10.0
        """
        self._check_version()
        # Columns added by a previous fit are not predictors, e.g. in mpg ~ .
        data = self.data.drop(self._augmented_cols or [], strict=False)
        data = declare_columns(data, self._factors, self._contrasts)
        return self._user_formula, data

    def _check_version(self):
        """Raise if the model was saved by a version before 0.10.0, which did not store ``_user_formula``"""
        if self._user_formula is None:
            raise ValueError(
                "This model was saved by a version of pymer4 before 0.10.0. To fit it or use methods such as .summary() and .predict(), create the model again from the original data."
            )

    def _training_levels(self):
        """Levels of the columns given to ``set_factors()`` or ``set_contrasts()``, as a dict of column name to levels"""
        levels = {c: factor_levels(self.data, c) for c in self._contrasts or {}}
        return {**levels, **(self._factors or {})}

    def _is_declared(self, column):
        """Whether a column was given to ``set_factors()`` or ``set_contrasts()``"""
        return column in (self._factors or {}) or column in (self._contrasts or {})

    def _require_column(self, column):
        """Raise ``ValueError`` if the data has no such column"""
        if column not in self.data.columns:
            raise ValueError(f"'{column}' is not a column of the data")

    def _get_params(self, conf_method):
        """Sets `.result_fit` and `.params` from `tidystats.fixed_effects()` (broom's ``tidy()``)."""
        # Subclasses bootstrap after this and replace the intervals
        self._params_conf_method = None if conf_method == "boot" else conf_method
        self._result_fit = self._param_table()
        self._params = self.result_fit[:, :2]

    def _param_table(self, exponentiate=False):
        """Fixed-effects table from `tidystats.fixed_effects()` with the interval method and level of the last fit, in pymer4's column order.

        Args:
            exponentiate (bool, optional): whether R exponentiates the estimates and intervals. Defaults to False

        Returns:
            DataFrame: one row per coefficient
        """
        table = fixed_effects(
            self.r_model,
            conf_method=self._params_conf_method,
            conf_level=self._fit_kwargs["conf_level"],
            exponentiate=exponentiate,
        )
        order = [
            "term",
            "estimate",
            "std_error",
            "conf_low",
            "conf_high",
            "statistic",
            "df",
            "p_value",
        ]
        return table.select([name for name in order if name in table.columns])

    def _result_fit_odds(self):
        """``.result_fit`` with estimates and intervals exponentiated by R, e.g. odds ratios for logistic models.

        R's ``tidy(exponentiate = TRUE)`` leaves standard errors on the link scale, so the ``std_error`` column is left out. A bootstrap fit keeps its bootstrap interval, exponentiated.

        Returns:
            DataFrame: ``.result_fit`` on the exponentiated scale
        """
        odds = self._param_table(exponentiate=True).drop("std_error")
        if self._fit_kwargs["conf_method"] == "boot":
            # R's bootstrap object is not kept after the fit, so R cannot be asked
            # for exponentiated bootstrap limits here. exp() of the stored limits is
            # what broom::tidy(boot, exponentiate = TRUE) returns for every conf_type
            odds = odds.with_columns(
                conf_low=self.result_fit["conf_low"].exp(),
                conf_high=self.result_fit["conf_high"].exp(),
            )
        return odds

    def _get_fit_stats(self):
        """Fit statistics for `.result_fit_stats` (also available as `.diagnostics`): broom's `glance` and performance's `model_performance` side by side. Where both give a statistic, `performance`'s name is kept (`R2`, `R2_adjusted`, `Sigma`); for AIC and BIC, `glance`'s value."""
        # performance takes "REML" or "ML"; it reads any other value as "ML". Only
        # lmer has REML; performance ignores the estimator for the other classes
        performance = model_performance(
            self.r_model,
            estimator="REML" if getattr(self, "REML", False) else "ML",
        )
        # glance's names for statistics performance also gives
        duplicates = {
            "r_squared": "R2",
            "adj_r_squared": "R2_adjusted",
            "sigma": "Sigma",
        }
        stats = glance(self.r_model).drop(
            [name for name, kept in duplicates.items() if kept in performance.columns],
            strict=False,
        )
        fit_stats = join_on_common_cols(stats, performance)
        return fit_stats.select(sorted(fit_stats.columns))

    def _get_fits_resids(self):
        """Updates `.data` with model predictions and residuals using broom's `augment` function. Only the columns R names with a leading dot (``.fitted``, ``.resid``, ...) are added, so they never overwrite data columns; the rest of what ``augment`` returns is the data R fitted, e.g. ``scale(wt)``. ``.fitted`` is on the link scale for ``glm`` and ``glmer``, as ``augment`` gives it. Rows R did not use, because ``subset`` excludes them or they have missing values, get nulls."""
        # Writes _data, not .data, whose setter would clear this fit's results.
        # Remove columns added by a previous fit so they're replaced, not kept
        data = self._data.drop(self._augmented_cols or [], strict=False)
        # augment() returns one row per fitted value; match them to rows of .data
        # by row number, and give the rows R did not use nulls
        rows = augmented_rows(self.r_model)
        if len(rows) == len(used_rows(self.r_model, data)):
            augmented = augment(self.r_model)
        else:
            # Fitted with na.action = na.exclude, which keeps the rows it dropped
            # for missing values: broom needs those rows to return them
            augmented = augment(self.r_model, data=data[rows])
        self._augmented_cols = [c for c in augmented.columns if c.startswith(".")]
        augmented = augmented.select(self._augmented_cols)
        self._data = data.hstack(_align_rows(augmented, rows, data.height))

    def _clear_results(self):
        """Mark the model as unfitted and set everything computed from the last fit to None: the fixed-effects table and estimates, fit statistics, design matrix, bootstrap draws and their summary, and the results of ``.emmeans()``, ``.emtrends()``, ``.explore()``, ``.empredict()``, ``.jointtest()`` and ``.vif()``. ``.r_model`` and the columns ``.fit()`` added to ``.data`` stay until the next fit replaces them."""
        self._fitted = False
        self._result_fit = None
        self._params = None
        self._fit_stats = None
        self._design_matrix = None
        self._result_boots = None
        self._result_boots_summary = None
        self._result_emmeans = None
        self._result_anova = None
        self._result_vif = None

    @enable_logging
    def fit(
        self,
        conf_method="wald",
        nboot=1000,
        save_boots=True,
        conf_level=0.95,
        verbose=True,
    ):
        """Fit a model: build R's model object, then its fixed-effects table (``tidystats.fixed_effects()``) and augmented columns.

        Args:
            conf_method (str, optional): method for confidence intervals, passed to ``tidystats.fixed_effects()``; "boot" is handled by subclasses that support bootstrapping. Defaults to "wald"
            conf_level (float, optional): confidence level of the intervals, passed to ``tidystats.fixed_effects()``. Defaults to 0.95
            nboot (int, optional): number of bootstrap samples; used only by subclasses that bootstrap. Defaults to 1000
            save_boots (bool, optional): whether to save bootstrap samples; used only by subclasses that bootstrap. Defaults to True
            verbose (bool, optional): whether to print R's messages and warnings from fitting. Defaults to True

        Returns:
            model: the fitted model itself, so calls can be chained

        Raises:
            ValueError: if the model was saved by a version before 0.10.0, or if a call in the formula discards levels or contrasts set with ``.set_factors()`` or ``.set_contrasts()``
        """

        self._clear_results()  # fitted stays False until every step below finishes
        self._fit_kwargs = dict(
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            conf_level=conf_level,
        )
        # Initialize model which handles weights, contrasts, and family
        # attributes if they exist
        self._initialize()

        # Get parameter estimates and inference statistics
        self._get_params(conf_method)

        # Add fits and residuals
        self._get_fits_resids()

        self._fitted = True
        return self

    def set_factors(self, factors_and_levels: str | dict | list):
        """Declare 1 or more variables as factors, or change the order of their levels. Provide either a list of column names or a dictionary where keys are column names and values are lists of levels in the requested order. ``.fit()`` sets the levels with R's `factor() <https://www.rdocumentation.org/packages/base/topics/factor>`_ on the data it passes to R, so every term that uses the column has them, random effects included; ``.data`` is not changed. Call ``.fit()`` again after changing them.

        Columns given without levels get R's default order. Factors use R's default coding unless ``.set_contrasts()`` sets another, which is kept when levels are set again. Other factors already set are left as they are and can be seen with ``.show_factors()``.

        R evaluates calls in the formula as written. ``.fit()`` raises a ``ValueError`` if a call changes the order of the levels set here, e.g. ``relevel(g, ref = "b")``. Calls that make a new variable do not raise: ``as.character(g)`` loses the levels and coding without a warning, and ``factor(g, labels = ...)`` puts its labels on the levels in the order set here and loses the coding. ``center(g)`` does nothing to a column set here, which stays a factor.

        Args:
            factors_and_levels (str | dict | list): factors and their levels; levels can be strings or values of the column's type

        Returns:
            model: the model itself, so calls can be chained

        Raises:
            ValueError: if a column is not in the data, has values missing from the levels given for it, or is given levels that are not values of its type

        Examples:
            >>> lm("mpg ~ cyl", data).set_factors("cyl").fit().params
        """
        self._route_r_output()
        if isinstance(factors_and_levels, str):
            factors_and_levels = [factors_and_levels]
        if not isinstance(factors_and_levels, dict):
            factors_and_levels = {column: None for column in factors_and_levels}

        new_factors = {}
        for column, levels in factors_and_levels.items():
            self._require_column(column)
            new_factors[column] = factor_levels(self.data, column, levels)
        self._factors = {**(self._factors or {}), **new_factors}
        self._clear_results()
        return self

    def unset_factors(self, factors: str | list | None = None):
        """Remove the levels set with ``.set_factors()`` and the codings set with ``.set_contrasts()``. The columns go back to what R does by default: numbers are continuous, and strings are factors with R's default order and coding. Call ``.fit()`` again afterwards.

        Args:
            factors (str | list | None, optional): column(s) to remove them for; if None, all columns. Defaults to None

        Returns:
            model: the model itself, so calls can be chained

        Raises:
            ValueError: if a column is not in the data
        """
        if factors is None:
            self._factors = None
            self._contrasts = None
        else:
            factors = [factors] if isinstance(factors, str) else factors
            for column in factors:
                self._require_column(column)
            for declared in (self._factors or {}, self._contrasts or {}):
                for column in factors:
                    declared.pop(column, None)
        self._clear_results()
        return self

    def _factors_in_use(self):
        """Levels and codings of the factors the model uses, from ``factors_in_use()``"""
        formula, data = self._r_formula_and_data()
        return factors_in_use(
            formula,
            data,
            self._contrasts,
            self._is_mixed,
            weights=self.weights,
            subset=self._init_kwargs.get("subset"),
        )

    def _factor_columns(self):
        """Columns set with ``.set_factors()``, plus those the fitted model uses as factors in its fixed effects, from ``factor_columns()``"""
        return factor_columns(self.r_model, declared=self._factors)

    def show_factors(self):
        """Print the factors the model uses and the `levels() <https://www.rdocumentation.org/packages/base/topics/levels>`_ R uses for them, in order. Works before fitting. It lists every factor in the fixed effects or on the left of a random-effect bar, whether or not it was set with ``.set_factors()``, e.g. string columns and ``factor(cyl)`` in the formula. Variables used only for grouping, e.g. ``Subject`` in ``(1 | Subject)``, are not listed because lme4 gives them no coding. The response is not listed, and neither are levels that are not in the rows R fits. A factor removed with ``-``, as in ``y ~ . - a``, is still listed, as in the ``xlevels`` of R's ``lm``. The order of factor levels determines what parameter estimates represent and how post-hoc contrasts are specified.

        Returns:
            None: the levels are printed, not returned

        Raises:
            ValueError: if the model was saved by a version before 0.10.0
        """
        self._route_r_output()
        levels, _ = self._factors_in_use()
        print(levels if levels else "No factors set")

    def set_contrasts(self, contrasts: dict, normalize=False):
        """
        Change the `default contrast coding scheme used by R <https://www.rdocumentation.org/packages/stats/topics/contrast>`_ for factors or specify a set of custom contrasts between factor levels. Unlike base R, custom contrasts should be provided in terms of a human-readable *contrast matrix* representing differences across factor levels. This is similar to the `make.contrasts <https://www.rdocumentation.org/packages/gmodels/topics/make.contrasts>`_ function from the ``gmodels`` package. Custom contrasts are *automatically* converted to a *coding matrix* which is what R expects. This allows you to specify fewer than *k-1* contrasts for a factor with *k* levels and we will solve for the remaining orthogonal contrasts just like R.

        ``.fit()`` sets each coding on its column of the data it passes to R, as R's `contrasts(d$g) <- contr.sum(3) <https://www.rdocumentation.org/packages/stats/topics/contrasts>`_ does, so random-effect terms use it too; ``.data`` is not changed. Call ``.fit()`` again after changing contrasts. Contrasts already set for other columns are left as they are.

        ``.fit()`` raises a ``ValueError`` if a call in the formula discards a coding set here, e.g. ``factor(g)`` or ``C(g, contr.helmert)``; use ``g`` in the formula instead.

        Note: setting contrasts will not affect the results of ``anova()`` when used with the default ``auto_ss_3=True``

        Args:
            contrasts (dict): a dictionary where keys are variables that are factors and value is a string specifying the contrast type, e.g. ``"contr.treatment"``, ``"contr.poly"``, or ``"contr.sum"``, also written with an underscore, e.g. ``"contr_sum"``, and kept under R's name, or numeric contrast codes to compare across factor levels. Numeric columns have to be set with ``.set_factors()`` first; other columns, e.g. strings, do not
            normalize (bool): whether to divide each custom contrast by its own vector norm, so each has length 1 as in ``contr.poly``; only applies for custom contrasts

        Returns:
            model: the model itself, so calls can be chained

        Raises:
            ValueError: if a column is not in the data, is numeric and not a factor, or is given an unknown coding name or invalid custom contrasts
        """
        self._route_r_output()
        new_contrasts = {}
        for column, coding in contrasts.items():
            self._require_column(column)
            is_factor = column in (self._factors or {})
            if self.data.schema[column].is_numeric() and not is_factor:
                raise ValueError(
                    f"'{column}' is numeric; use set_factors('{column}') before "
                    "setting its contrasts"
                )
            if isinstance(coding, str):
                names = contrast_codings()
                # R's name, e.g. contr.sum for contr_sum
                coding = _stats_function_name(coding)
                if coding not in names:
                    raise ValueError(
                        f"'{coding}' for '{column}' is not one of R's codings: {names}"
                    )
            else:
                coding = np.array(coding)
                if normalize:
                    coding = coding / np.linalg.norm(coding, axis=-1, keepdims=True)
                # Raises now, not at fit(), if these are not valid contrasts
                con2R(coding)
            new_contrasts[column] = coding
        self._contrasts = {**(self._contrasts or {}), **new_contrasts}
        self._clear_results()
        return self

    def show_contrasts(self):
        """Print the `coding <https://www.rdocumentation.org/packages/stats/topics/contrasts>`_ R uses for each factor the model uses, the same factors as ``.show_factors()``. Works before fitting. Variables used only for grouping are not listed because lme4 gives them no coding, and neither is the response. A coding set with ``.set_contrasts()`` is printed as it was given, a name under R's spelling, e.g. ``contr.sum`` for ``contr_sum``, one set in the formula, e.g. with ``C(g, contr.sum)``, as R's coding matrix, and any other as the name of R's default. R goes back to its default, with a warning, if a level of the factor is not in the rows it fits.

        Returns:
            None: the codings are printed, not returned

        Raises:
            ValueError: if the model was saved by a version before 0.10.0
        """
        self._route_r_output()
        _, codings = self._factors_in_use()
        print(codings if codings else "No contrasts set")

    def set_transforms(self, *args, **kwargs):
        """Removed in 0.10.0. To center or z-score a predictor, use `center(x) <https://easystats.github.io/datawizard/reference/center.html>`_ or `standardize(x) <https://easystats.github.io/datawizard/reference/standardize.html>`_ in the formula. R then converts new data for ``predict()``, ``empredict()`` and ``emmeans()`` using the values from the training data. For ranks or transforms within groups, add a column to the data first, e.g. ``data.with_columns(x_rank=rank("x"))`` with ``pymer4.expressions``.

        Raises:
            ValueError: always
        """
        raise ValueError(
            'set_transforms() was removed in 0.10.0. To center or z-score a predictor, use center(x) or standardize(x) in the formula; R then converts new data for you. For ranks or transforms within groups, add a column to your data first, e.g. data.with_columns(x_rank=rank("x")) with pymer4.expressions.'
        )

    @requires_fit
    @enable_logging
    def jointtest(
        self, summary=False, auto_ss_3=True, jointtest_kwargs=None, anova_kwargs=None
    ):
        """ANOVA table of the model's terms: Type III tests from `emmeans::joint_tests() <https://rvlenth.github.io/emmeans/reference/joint_tests.html>`_ with ``auto_ss_3=True``, or R's `stats::anova() <https://www.rdocumentation.org/packages/stats/topics/anova>`_ with ``auto_ss_3=False``.

        Args:
            summary (bool): whether to return the ANOVA summary. Defaults to False
            auto_ss_3 (bool): whether to test each term with ``joint_tests()``, which gives Type III tests whatever contrasts the factors have. When False, R's ``anova()`` tests the terms with the contrasts set with ``set_contrasts()`` (``"contr.treatment"`` by default): those of ``lm``, ``glm`` and ``glmer`` models in the order they are written (Type I), and those of ``lmer`` models with Type III tests. It gives no p-values for ``glmer``. Defaults to True
            jointtest_kwargs (dict, optional): additional arguments to pass to ``joint_tests()``. Defaults to None
            anova_kwargs (dict, optional): additional arguments to pass to ``anova()``. Defaults to None
            verbose (bool, optional): whether to print R's messages and warnings. Defaults to True

        Returns:
            DataFrame | GT: the ANOVA table, one row per term with the term's name in column ``term`` (R's ``model term``), also stored in ``.result_anova`` and ``.result_jointtest``, or the formatted summary table if ``summary=True``

        Raises:
            ValueError: if the model is not fitted, or its factors or contrasts changed since the last ``.fit()``
        """
        if auto_ss_3:
            table = joint_tests(self.r_model, **(jointtest_kwargs or {}))
            # R calls the column "model term"; every other pymer4 table says "term"
            self._result_anova = table.rename({"model term": "term"})
        else:
            self._result_anova = tidy_anova(self.r_model, **(anova_kwargs or {}))
        if summary:
            return self.summary_jointtest()
        return self.result_anova

    def anova(self, *args, **kwargs):
        """Alias for ``.jointtest()``; takes the same arguments"""
        return self.jointtest(*args, **kwargs)

    @property
    def result_jointtest(self):
        """The ANOVA table from the last ``.jointtest()`` call, one row per term"""
        return self.result_anova

    @property
    def effects(self):
        """Result of the last ``.emmeans()``, ``.emtrends()``, ``.explore()`` or ``.empredict()`` call"""
        return self.result_emmeans

    @property
    def design_matrix(self):
        """The model's design matrix: R's ``model.matrix()`` of the formula and data, one row per observation a fit uses, with the levels and codings set by ``.set_factors()`` and ``.set_contrasts()`` (``tidystats.design_matrix()``). Available before ``.fit()``; after a fit, the fitted R model's ``model.matrix()``."""
        if self._design_matrix is None:
            self._route_r_output()
            if self.fitted:
                self._design_matrix = model_matrix(self.r_model)
            else:
                formula, data = self._r_formula_and_data()
                self._design_matrix = design_matrix(
                    formula,
                    data,
                    weights=self.weights,
                    subset=self._init_kwargs.get("subset"),
                )
        return self._design_matrix

    @property
    def result_fit_stats(self):
        """Alias for ``.diagnostics``"""
        if self._fit_stats is None:
            if not self.fitted:
                raise ValueError(
                    "Fit statistics describe a fitted model; call .fit() first"
                )
            self._route_r_output()
            self._fit_stats = self._get_fit_stats()
        return self._fit_stats

    @property
    def diagnostics(self):
        """Model fit statistics from ``broom::glance()`` and ``performance::model_performance()``, computed when first read after a fit. Where both give a statistic, it appears once, under ``performance``'s name: ``R2``, ``R2_adjusted``, ``Sigma``. A model with no residual degrees of freedom has ``glance``'s ``adj_r_squared`` and ``sigma`` instead, since ``performance`` gives neither

        Raises:
            ValueError: before the model is fit, and after ``.set_factors()``, ``.unset_factors()`` or ``.set_contrasts()`` until it is fit again
        """
        return self.result_fit_stats

    def _with_emmeans_options(self, kwargs):
        """``kwargs`` for an emmeans call, with ``_emmeans_options`` (Satterthwaite degrees of freedom for mixed models) added where ``kwargs`` does not set them. ``mode`` is emmeans' other name for ``lmer.df``, and R uses ``lmer.df`` when it gets both, so a ``mode`` in ``kwargs`` drops the default ``lmer.df``."""
        options = dict(self._emmeans_options)
        if "mode" in kwargs:
            options.pop("lmer.df", None)
        return {**options, **kwargs}

    def _emmeans_arguments(self, kwargs, p_adjust, normalize, infer):
        """Arguments shared by ``.emmeans()`` and ``.emtrends()``, in the form R's emmeans takes them, with ``_emmeans_options`` as defaults"""
        arguments = self._with_emmeans_options(kwargs)
        contrasts = arguments.get("contrasts")
        if contrasts and normalize:
            arguments["contrasts"] = {
                name: np.array(weights) / np.linalg.norm(weights)
                for name, weights in contrasts.items()
            }
        if arguments.get("at"):
            arguments["at"] = {
                name: _level_labels(values) if self._is_declared(name) else values
                for name, values in arguments["at"].items()
            }
        # "auto" passes no adjustment, so emmeans picks its default
        if p_adjust != "auto":
            arguments["adjust"] = p_adjust
        if infer is None:
            infer = [True, False] if contrasts is None else [True, True]
        arguments["infer"] = np.atleast_1d(infer)
        return arguments

    @requires_fit
    @enable_logging
    def emmeans(
        self,
        marginal_var: str | list,
        by: str | list | None = None,
        p_adjust="auto",
        type="response",
        normalize=False,
        infer: bool | list | None = None,
        weights="equal",
        **kwargs,
    ):
        """Estimate the mean of the outcome at each level of a factor, and optionally contrasts between those means, with `emmeans::emmeans() <https://rvlenth.github.io/emmeans/reference/emmeans.html>`_. Other factors are averaged over, as ``weights`` sets, and other continuous predictors are held at their plain means, whatever the weights. A numeric predictor with only two values, such as 0 and 1, is averaged over like a factor.

        A continuous predictor also gets a mean, not a slope: the estimated outcome at that predictor's mean (or at both of its values, if it has only two), or at the values given in ``at``. Use ``.emtrends()`` for slopes, or ``.explore()`` to ask for either with a formula, e.g. ``"x ~ group"``.

        Use the column name, ``x``, for a term such as ``center(x)`` or ``factor(x)``.

        Args:
            marginal_var (str | list): name of predictor(s) to compute means for
            by (str | list | None, optional): predictor(s) to compute separate means for
            p_adjust (str): p-value and confidence interval adjustment for multiple comparisons, passed to emmeans as ``adjust``. One of: auto, none, tukey, bonf, sidak, fdr, holm, dunnet, mvt (monte-carlo multi-variate T, aka exact tukey/dunnet). Default 'auto' uses emmeans' default for the request: no adjustment for means, Tukey for one set of pairwise comparisons, and each contrast method's own default otherwise
            type (str): compute means and contrasts on the 'response' or 'link' scale; Default 'response' (e.g. probabilities for logistic regression)
            normalize (bool): normalize numerical contrasts to generate orthogonal polynomial similar to R; preferable for contrasts across more than 2 factor levels; Default False
            infer (bool | list | None, optional): ``infer`` in `emmeans::summary.emmGrid() <https://rvlenth.github.io/emmeans/reference/summary.emmGrid.html>`_: whether to show intervals and tests (t or z statistics and p-values). ``True`` shows both, ``False`` neither, and a pair sets each, e.g. ``[False, True]`` for tests only. Default None shows intervals for means, and both for contrasts
            weights (str): how levels of the factors that are averaged over count. 'equal' counts every level the same; 'proportional' counts each by how common it is in the data; 'cells' by how common it is within each group, so differences in the groups' makeup become part of the comparison. A model's own ``weights`` count toward how common a level is. When the formula keeps only some levels of a factor, e.g. ``g[A, B]``, R counts only the rows at those levels. Default 'equal'. See the `Weights section of emmeans::emmeans() <https://rvlenth.github.io/emmeans/reference/emmeans.html#weights>`_ for other options
            verbose (bool, optional): whether to print R's messages and warnings. Defaults to True
            **kwargs: passed to ``emmeans()`` in R. Common ones: ``contrasts`` (str | 'pairwise' | 'poly' | dict) how to compare the levels of ``marginal_var``; ``interaction`` (str | dict) how to compare each of those contrasts across the levels of ``by``, all combinations of them when ``by`` lists several predictors; ``at`` (dict) predictor values to compute means at, as they are in the data: raw values of ``x`` for ``center(x)`` in the formula. For a factor made in the formula, e.g. ``factor(cyl)``, ``at`` keeps those rows of R's full grid, so R does not find factors that are nested within the kept levels, as it does for a declared factor; with nesting, the means can differ. ``lmer`` models get Satterthwaite degrees of freedom at any number of rows (``lmer.df="satterthwaite"``, ``lmerTest.limit=Inf``) unless ``lmer.df`` or ``mode`` is given. R ignores a name in ``at`` that is not a predictor, and a misspelled argument, without an error.

        Returns:
            DataFrame: Table of means or contrasts; also stored in ``.effects``, replacing any earlier ``.emmeans()``, ``.emtrends()``, ``.explore()`` or ``.empredict()`` result

        Raises:
            ValueError: if the model is not fitted, or its factors or contrasts changed since the last ``.fit()``

        Examples:
            >>> # Model is y ~ x * group
            >>> model.emmeans("group")  # mean of each group
            >>> model.emmeans("group", contrasts="pairwise")  # differences between them
            >>> model.emmeans("x", at={"x": [10, 20]})  # means at two values of x
        """
        self._result_emmeans = emmeans(
            self.r_model,
            specs=[marginal_var] if isinstance(marginal_var, str) else marginal_var,
            by=by,
            type=type,
            weights=weights,
            **self._emmeans_arguments(kwargs, p_adjust, normalize, infer),
        )
        return self.result_emmeans

    @requires_fit
    @enable_logging
    def emtrends(
        self,
        var: str,
        by: str | list | None = None,
        p_adjust="auto",
        type="response",
        normalize=False,
        infer: bool | list | None = None,
        weights="equal",
        **kwargs,
    ):
        """Estimate the slope of a continuous predictor, overall or at each level of a factor, and optionally contrasts between those slopes, with `emmeans::emtrends() <https://rvlenth.github.io/emmeans/reference/emtrends.html>`_. Use ``.emmeans()`` for means, or ``.explore()`` to ask for either with a formula, e.g. ``"x ~ group"``.

        Use the column name, ``x``, for a term such as ``center(x)`` or ``standardize(x)``; slopes are per raw unit of ``x``.

        Slopes are in the units of ``y`` by default, e.g. change in probability for a logistic model, or change in ``y`` when the formula has ``log(y)``. With ``type="link"`` they are on the scale the model was fit on, e.g. change in log-odds or in ``log(y)``. The two are the same for other models. R's own default is the link scale, and it ignores ``type``; pymer4 passes ``regrid="response"`` for you. To test slopes of an ``lmer`` with ``log(y)``, use ``type="link"``: in the units of ``y``, R gives each slope the lowest degrees of freedom among the predictions it is computed from, which can be far fewer.

        When the two scales differ, a slope in the units of ``y`` changes along the curve, so it describes one point: the mean of ``x``, or the value given in ``at``.

        Other factors are averaged over, as ``weights`` sets, and other continuous predictors are held at their plain means, whatever the weights.

        Args:
            var (str): name of the continuous predictor
            by (str | list | None, optional): predictor(s) to compute separate slopes for, which ``contrasts`` then compares: R's ``specs``, not its ``by``, unlike ``.emmeans()``, whose ``by`` keeps groups apart. Defaults to None, which gives one slope averaged over the levels of every factor. To compare slope differences across a second factor, use ``.explore()``, e.g. ``.explore("x ~ g + h[1 - 0]")`` for how each group's slope changes from ``h`` = 0 to 1
            p_adjust (str): p-value and confidence interval adjustment for multiple comparisons, passed to emmeans as ``adjust``. One of: auto, none, tukey, bonf, sidak, fdr, holm, dunnet, mvt (monte-carlo multi-variate T, aka exact tukey/dunnet). Default 'auto' uses emmeans' default for the request: no adjustment for slopes, Tukey for one set of pairwise comparisons, and each contrast method's own default otherwise
            type (str): 'response' for slopes in the units of ``y`` or 'link' for the scale the model was fit on; Default 'response'
            normalize (bool): normalize numerical contrasts to generate orthogonal polynomial similar to R; preferable for contrasts across more than 2 factor levels; Default False
            infer (bool | list | None, optional): ``infer`` in `emmeans::summary.emmGrid() <https://rvlenth.github.io/emmeans/reference/summary.emmGrid.html>`_: whether to show intervals and tests (t or z statistics and p-values). ``True`` shows both, ``False`` neither, and a pair sets each, e.g. ``[False, True]`` for tests only. Default None shows intervals for slopes, and both for contrasts
            weights (str): how levels of the factors that are averaged over count. 'equal' counts every level the same; 'proportional' counts each by how common it is in the data; 'cells' by how common it is within each group, so differences in the groups' makeup become part of the comparison. A model's own ``weights`` count toward how common a level is. When the formula keeps only some levels of a factor, e.g. ``g[A, B]``, R counts only the rows at those levels. Default 'equal'. See the `Weights section of emmeans::emmeans() <https://rvlenth.github.io/emmeans/reference/emmeans.html#weights>`_ for other options
            verbose (bool, optional): whether to print R's messages and warnings. Defaults to True
            **kwargs: passed to ``emtrends()`` in R. Common ones: ``contrasts`` (str | 'pairwise' | 'poly' | dict) how to compare slopes between the levels of ``by``; without ``by``, R compares the slopes at every point of the reference grid, one per combination of factor levels; ``at`` (dict) predictor values to compute slopes at, as they are in the data: raw values of ``x`` for ``center(x)`` in the formula. ``lmer`` models get Satterthwaite degrees of freedom at any number of rows (``lmer.df="satterthwaite"``, ``lmerTest.limit=Inf``) unless ``lmer.df`` or ``mode`` is given. R ignores a name in ``at`` that is not a predictor, and a misspelled argument, without an error.

        Returns:
            DataFrame: Table of slopes or contrasts; also stored in ``.effects``, replacing any earlier ``.emmeans()``, ``.emtrends()``, ``.explore()`` or ``.empredict()`` result

        Raises:
            ValueError: if ``type`` is not 'response' or 'link', the model is not fitted, or its factors or contrasts changed since the last ``.fit()``

        Examples:
            >>> # Model is y ~ x * group
            >>> model.emtrends("x")  # slope of x, averaged over groups
            >>> model.emtrends("x", by="group")  # slope of x in each group
            >>> model.emtrends("x", by="group", contrasts="pairwise")  # differences between them
        """
        if type not in ("response", "link"):
            raise ValueError(f"type must be 'response' or 'link', not {type!r}")
        # Regridding also changes an lmer's degrees of freedom, so do it only
        # when there is something to convert
        if type == "response" and has_transformation(self.r_model):
            kwargs.setdefault("regrid", "response")

        # "1" is R's ~1: one row, with a constant column named 1
        overall = by is None and kwargs.get("contrasts") is None
        slopes = emtrends(
            self.r_model,
            var=var,
            specs="1" if overall else by,
            weights=weights,
            **self._emmeans_arguments(kwargs, p_adjust, normalize, infer),
        )
        self._result_emmeans = slopes.drop("1") if overall else slopes
        return self.result_emmeans

    @requires_fit
    @enable_logging
    def empredict(self, at: dict, type="response", **kwargs):
        """Compute marginal predictions at arbitrary levels of predictors by passing in a dictionary of predictor names and values, with `emmeans::ref_grid() <https://rvlenth.github.io/emmeans/reference/ref_grid.html>`_. If the string 'data' is used for predictor, then all observed values for that predictor will be used. If a factor is omitted, the result has one row for each of its levels. If a continuous predictor is omitted, its plain mean is used, even if the model has ``weights``, or both of its values if it has only two.

        Pass values as they are in the data: raw values of ``x`` for ``center(x)`` in the formula, under the column name ``x``, not ``center(x)``. Columns given to ``.set_factors()`` or ``.set_contrasts()`` can have plain values, e.g. ``4`` or ``"4"``.

        Args:
            at (dict): Dictionary mapping predictor names to values at which to compute predictions. Use "data" as the value to use all observed values for that predictor. R ignores a name in ``at`` that is not a predictor, and a misspelled argument, without an error.
            type (str, optional): compute predictions on the 'response' or 'link' scale. Defaults to "response".
            verbose (bool, optional): whether to print R's messages and warnings. Defaults to True
            **kwargs: passed to ``ref_grid()`` in R. ``lmer`` models get Satterthwaite degrees of freedom at any number of rows (``lmer.df="satterthwaite"``, ``lmerTest.limit=Inf``) unless ``lmer.df`` or ``mode`` is given

        Returns:
            predictions (DataFrame): A DataFrame containing the predicted values and their uncertainty; also stored in ``.effects``, replacing any earlier ``.emmeans()``, ``.emtrends()``, ``.explore()`` or ``.empredict()`` result

        Raises:
            ValueError: if the model is not fitted, or its factors or contrasts changed since the last ``.fit()``

        Examples:
            >>> # Assuming model is y ~ center(x) * group; at values are on the original scale of x
            >>> model.empredict({'x': [1, 2, 3]})  # Predictions at x=1,2,3 for each level of group
            >>> model.empredict({'x': [1, 2, 3], 'group': 'data'})  # Predictions at x=1,2,3 using all group level assignment of each observation
        """
        _at = dict()
        for k, v in at.items():
            is_data = isinstance(v, str) and v == "data"
            if self._is_declared(k):
                _at[k] = _level_labels(self.data[k] if is_data else v)
            elif is_data:
                _at[k] = self.data[k].to_numpy()
            else:
                _at[k] = v
        self._result_emmeans = ref_grid(
            self.r_model,
            at=_at,
            type=type,
            infer=np.array([True, False]),
            **self._with_emmeans_options(kwargs),
        )
        return self.result_emmeans

    @requires_fit
    @enable_logging
    def explore(
        self,
        formula: str,
        how="auto",
        type="response",
        p_adjust="auto",
        weights="auto",
    ):
        """Ask the model a question with a short formula. Gives means, slopes and differences between them, from R's `emmeans <https://rvlenth.github.io/emmeans/>`_ or `marginaleffects <https://marginaleffects.com>`_.

        Write what to estimate left of ``~`` and conditions right of it, joined with ``+``. Here ``x`` and ``z`` are continuous predictors, and ``g`` and ``h`` are factors:

        ================================  ==============================================
        Formula                           Gives
        ================================  ==============================================
        ``"x"``                           slope of ``x``
        ``"x[20, 50]"``                   means at those values of ``x``
        ``"x ~ x[20, 50]"``               slope of ``x`` at those values of ``x``, for models where it changes, e.g. logistic or ``poly(x, 2)``
        ``"g"``                           mean of each group
        ``"g[A, B]"``                     means of those groups
        ``"g[A - B]"``                    difference between two groups
        ``"g[A - (B + C)/2]"``            difference between one group and two others
        ``"pairwise(g)"``                 every difference between two groups, or another of emmeans' `contrast methods <https://rvlenth.github.io/emmeans/reference/emmc-functions.html>`_, e.g. ``consec(g)`` or ``poly(g)``
        ``"... ~ h"``                     any of these within each level of ``h``
        ``"... ~ z[20, 50]"``             any of these at those values of ``z``
        ``"... ~ h[C - D]"``              how any of these, except ``pairwise(g)``, differ between ``C`` and ``D``
        ================================  ==============================================

        Use column names, ``x``, for terms such as ``center(x)`` or ``factor(x)``, and values as they are in the data. Put quotes around levels that are not a single word, e.g. ``Ethnicity["African American" - Asian]``. Levels that are numbers need no quotes when they are added or subtracted, e.g. ``cyl[6 - 4]`` or ``cyl[(4 + 6)/2 - 8]``, because a bare number there is a level; a number that multiplies or divides is a weight, so quote a level there, e.g. ``cyl[2*"4" - 6]``. Column names can contain dots, e.g. ``Sepal.Length``, and be Python keywords, e.g. ``class``; a column whose name contains a space has to be renamed first. ``"ame"`` raises an error if the formula uses a column whose name R's marginaleffects reserves or mistakes for its own, such as ``group``, ``type``, ``model``, ``df``, ``rowid`` or a name starting with ``contrast``; ``RESERVED_NAMES`` in ``pymer4/explore.py`` lists them all. marginaleffects refuses some of these names, returns wrong numbers for others, and for the rest fails with an error that does not name the column. Rename the column, or use ``"mem"``.

        ``how`` chooses whom the estimates describe:

        - ``"mem"``, marginal effects at the mean: **one typical case**. Average the predictors, then predict: other continuous predictors are held at their means, and levels of other factors count equally unless ``weights`` says otherwise, as do the two values of a numeric predictor that has only two, such as 0 and 1. This is what ``.emmeans()`` and ``.emtrends()`` do.
        - ``"ame"``, average marginal effects: **everyone in the data**. Predict for every row, with its own values of the other predictors, then average. Uses `marginaleffects::avg_predictions() <https://marginaleffects.com/man/r/predictions.html>`_ and `marginaleffects::avg_slopes() <https://marginaleffects.com/man/r/slopes.html>`_.

        The default, ``"auto"``, is ``"mem"`` for ``lm`` and ``lmer``, and ``"ame"`` for ``glm`` and ``glmer``, where an effect differs from person to person. Adding 1 to the log-odds changes a probability of 0.5 by much more than a probability of 0.95, so no single case stands for everyone. This means ``.explore()`` and ``.emmeans()`` give different numbers for ``glm`` and ``glmer`` unless you pass ``how="mem"``.

        **Differences and ratios.** For a logistic model, ``"sex[male - female]"`` is a difference in probability with ``"ame"`` and an odds ratio, in a row R names ``male / female``, with ``"mem"``. Differences can be averaged over people, because the average difference is the difference between the averages. Odds ratios cannot, because the odds ratio of the averages is not the average odds ratio. With ``"mem"``, contrasts between means are ratios for models with a logit or log link, or with ``log(y)`` in the formula. R has no such ratio for other links or outcomes, e.g. probit or ``sqrt(y)``, and leaves those contrasts on the model's scale. ``type="link"`` always gives differences on the model's scale, e.g. log-odds. For a typical case's difference in probability, use ``.emmeans("sex", contrasts={"male - female": [-1, 1]}, regrid="response")``, with one weight per level in the order ``.show_factors()`` lists them.

        **Labels and columns.** Columns have emmeans' names with both ``how`` values. Means are ``emmean`` on the link scale and for models without a link, and on the response scale ``prob`` for a binomial model, ``rate`` for a poisson one and ``response`` for other families. Intervals and tests follow the test: t tests give ``lower_CL``, ``upper_CL`` and ``t_ratio`` (``"mem"`` for ``lm``, ``lmer`` and ``glm`` families with a dispersion parameter, e.g. Gamma); z tests give ``asymp_LCL``, ``asymp_UCL`` and ``z_ratio``, with ``df`` infinite (``"mem"`` for other families, and every ``"ame"`` table). A contrast written in the formula keeps its label, e.g. ``8 - 4`` for ``cyl[8 - 4]``. For a contrast method such as ``pairwise(cyl)``, ``"mem"`` has emmeans' labels, e.g. ``cyl4 - cyl6``, and ``"ame"`` labels made by pymer4 from the levels, e.g. ``4 - 6``.

        **Inference with** ``"ame"``. Tests are z tests. Intervals of means are computed on the link scale, e.g. in log-odds, and then converted, as emmeans does, so intervals of probabilities stay between 0 and 1. R's ``avg_predictions()`` gives the same means, but its default intervals are the mean plus or minus 1.96 standard errors, which can go below 0 or above 1. ``"ame"`` leaves a ``log(y)`` outcome in log units.

        **Model weights.** A model's own ``weights`` affect its fit, but with ``"ame"`` every row still counts equally in the averages. With survey weights, the estimates describe the people in the data, not the population.

        **Mixed models.** For a ``glmer``, ``"mem"`` and ``"ame"`` treat both people and clusters differently. ``"mem"`` describes a typical person in a typical cluster, with random effects at zero. ``"ame"`` predicts each row in its own cluster and averages, so it describes the clusters in the data, not new ones. Its standard errors leave out uncertainty in the random effects, and R warns about this. For example, these are probabilities for the two levels of ``c`` in a simulated ``y ~ x + c + (1 | g)``:

        ==============================  =======================  ============================
        Other predictors                Random effects at zero   Averaged over the clusters
        ==============================  =======================  ============================
        ``x`` at its mean               0.656, 0.787 (``mem``)   0.604, 0.716
        each row's own ``x``            0.642, 0.767             0.599, 0.706 (``ame``)
        ==============================  =======================  ============================

        Args:
            formula (str): what to estimate, e.g. ``"x ~ g"``
            how (str): 'mem' for one typical case or 'ame' for the average over everyone in the data. Default 'auto' uses 'mem' for ``lm`` and ``lmer``, and 'ame' for ``glm`` and ``glmer``
            type (str): 'response' for the units of ``y``, e.g. probabilities, or 'link' for the scale the model was fit on, e.g. log-odds; Default 'response'
            p_adjust (str): adjustment for multiple comparisons. With 'mem' it works as in ``.emmeans()``, and the default 'auto' is emmeans' own, e.g. Tukey for ``pairwise(g)`` and none for ``g[A - B]``. With 'ame', 'auto' is **no adjustment**, even for ``pairwise(g)``; any method of `stats::p.adjust() <https://www.rdocumentation.org/packages/stats/topics/p.adjust>`_ ('holm', 'hochberg', 'hommel', 'bonferroni', 'BH', 'BY', 'fdr' or 'none'), or 'bonf' for 'bonferroni', adjusts the p-values, but not the intervals. Contrasts are adjusted separately for each combination of conditions; slopes in several groups, ``"x ~ g"``, are adjusted together
            weights (str): only with 'mem': how levels of the factors that are averaged over count. 'equal' counts every level the same; 'proportional' counts each by how common it is in the data; 'cells' by how common it is within each group, so differences in the groups' makeup become part of the comparison. A model's own ``weights`` count toward how common a level is. When the formula keeps only some levels of a factor, e.g. ``g[A, B]``, R counts only the rows at those levels. Default 'auto' uses 'equal'. With 'ame' each row keeps its own values, so there are no levels to average
            verbose (bool, optional): whether to print R's messages and warnings. Defaults to True

        Returns:
            DataFrame: Table with intervals, and tests for slopes and contrasts; also stored in ``.effects``, replacing any earlier result

        Raises:
            ValueError: if the formula cannot be read or names a predictor or level the model does not have, an argument has an unknown value, ``weights`` is given with 'ame', the model is not fitted, or its factors or contrasts changed since the last ``.fit()``
            RRuntimeError: with 'mem', R's error for a ``p_adjust`` method emmeans does not know

        Examples:
            >>> # Model is Balance ~ Income * Student + Ethnicity
            >>> model.explore("Income")  # slope of Income
            >>> model.explore("Income ~ Student")  # slope of Income for each group
            >>> model.explore("Income[20, 50, 80]")  # mean Balance at three incomes
            >>> model.explore("Student[Yes - No] ~ Income[20, 80]")  # difference at two incomes
            >>> model.explore('Ethnicity["African American" - Asian]')  # quoted level
            >>> # Model is mass ~ sex * species, fit to the penguins data without missing sex,
            >>> # which it holds as the text "NA": penguins.filter(col("sex") != "NA")
            >>> model.explore("sex[male - female]")  # you choose the direction
            >>> model.explore("pairwise(sex)")  # R's order: female - male
            >>> # Does the sex difference differ between species? (difference of differences)
            >>> model.explore("sex[male - female] ~ species[Gentoo - Adelie]")
            >>> # Model is a logistic glm, survived ~ age * sex + pclass
            >>> model.explore("sex[male - female]")  # average difference in probability
            >>> model.explore("sex[male - female]", how="mem")  # odds ratio for a typical person
            >>> model.explore("age")  # average change in probability per year of age
            >>> model.explore("pairwise(pclass) ~ sex", p_adjust="holm")  # adjusted within each sex
        """
        if how not in ("auto", "mem", "ame"):
            raise ValueError(f"how must be 'auto', 'mem' or 'ame', not {how!r}")
        if type not in ("response", "link"):
            raise ValueError(f"type must be 'response' or 'link', not {type!r}")
        if weights not in ("auto", "equal", "proportional", "cells"):
            raise ValueError(
                "weights must be 'auto', 'equal', 'proportional' or 'cells', not "
                f"{weights!r}"
            )
        has_link = self.family is not None
        if how == "auto":
            how = "ame" if has_link else "mem"
        if how == "ame" and weights != "auto":
            raise ValueError(
                f"weights={weights!r} is not available with average marginal effects, "
                "where each row keeps its own values of the other predictors. Use "
                'how="mem"'
            )

        levels = grid_levels(self.r_model)
        factors = self._factor_columns()
        target, conditions = parse_explore(formula, levels, factors)
        request = (self.r_model, target, conditions, levels, factors, type, p_adjust)
        if how == "mem":
            self._result_emmeans = explore_mem(
                *request,
                weights="equal" if weights == "auto" else weights,
                **self._emmeans_options,
            )
        else:
            self._result_emmeans = explore_ame(*request, has_link=has_link)
        return self.result_emmeans

    @requires_fit
    def predict(self, data: DataFrame, **kwargs):
        """Make predictions using new data, with R's `stats::predict() <https://www.rdocumentation.org/packages/stats/topics/predict>`_ (``tidystats.predict()``)

        Args:
            data (DataFrame): polars DataFrame; columns given to ``set_factors()`` or ``set_contrasts()`` can hold plain values. Integer columns reach R as the type they had in training, unless that would change a value; float columns stay floats
            **kwargs: passed to ``pymer4.tidystats.multimodel.predict()``, e.g. ``se_fit=True`` or ``interval="confidence"``

        Returns:
            predictions (ndarray | DataFrame): predicted values; with ``se_fit=True`` or ``interval``, a table of R's ``as.data.frame()`` of the result, e.g. columns ``fit``, ``se_fit``, ``df`` and ``residual_scale``, or ``fit``, ``lwr`` and ``upr`` (``fit_fit``, ``fit_lwr``, ... with both)

        Raises:
            ValueError: if the model is not fitted
        """
        self._route_r_output()
        data = prepare_new_data(data, self.data, self._training_levels())
        return predict(self.r_model, newdata=data, **kwargs)

    @requires_fit
    def simulate(self, nsim: int = 1, **kwargs):
        """Simulate values of the response from the model with R's `stats::simulate() <https://www.rdocumentation.org/packages/stats/topics/simulate>`_ (``tidystats.simulate()``)

        Args:
            nsim (int): number of simulations to run
            **kwargs: passed to ``pymer4.tidystats.multimodel.simulate()``, e.g. ``seed``, or ``newdata`` (DataFrame) for mixed models

        Returns:
            simulations (DataFrame): one column per simulation and one row per row R fitted, or per row of ``newdata``

        Raises:
            ValueError: if the model is not fitted
        """
        self._route_r_output()
        if kwargs.get("newdata") is not None:
            kwargs["newdata"] = prepare_new_data(
                kwargs["newdata"], self.data, self._training_levels()
            )
        return simulate(self.r_model, nsim, **kwargs)

    @requires_fit
    def summary(self, pretty=True, decimals=3):
        """A formatted summary table of ``.result_fit`` and the model's fit statistics, made with the ``great_tables`` package, which can be `exported in a variety of formats <https://posit-dev.github.io/great-tables/reference/#export>`_

        Args:
            pretty (bool): if True return a ``great_tables`` table; if False print what R prints for `summary() <https://www.rdocumentation.org/packages/base/topics/summary>`_ instead. Defaults to True
            decimals (int): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 3

        Returns:
            GT | None: summary table if ``pretty=True``

        Raises:
            ValueError: if the model is not fitted
        """
        self._route_r_output()
        if pretty:
            return self._summary_func(self, decimals=decimals)
        print(get_summary(self.r_model))

    @requires_result("result_jointtest")
    def summary_jointtest(self, decimals=3):
        """A formatted table of ``.result_jointtest``, made with the ``great_tables`` package, which can be `exported in a variety of formats <https://posit-dev.github.io/great-tables/reference/#export>`_

        Args:
            decimals (int): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 3

        Returns:
            GT: ANOVA summary table

        Raises:
            ValueError: if ``.jointtest()`` has not been called
        """
        return anova_table(self, decimals=decimals)

    def summary_anova(self, *args, **kwargs):
        """Alias for ``.summary_jointtest()``; takes the same arguments"""
        return self.summary_jointtest(*args, **kwargs)

    @requires_fit
    def vif(self):
        """Calculate the variance inflation factor (VIF) of each term in the model with R's `performance::check_collinearity() <https://easystats.github.io/performance/reference/check_collinearity.html>`_.

        A factor, or any other term with several coefficients, gets one row holding its generalized VIF, as ``car::vif()`` reports; its ``ci_increase_factor`` is adjusted for the term's degrees of freedom so it is comparable across terms. Mixed models report the VIFs of their fixed effects.

        Returns:
            DataFrame: one row per term with columns ``term``, ``vif`` and ``ci_increase_factor`` (how much wider the term's confidence interval is than it would be without collinearity)

        Raises:
            ValueError: if the model is not fitted, or has fewer than two terms
        """
        self._route_r_output()
        table = check_collinearity(self.r_model)
        if not isinstance(table, DataFrame):
            # R returns NULL, with a message, when there is nothing to compare
            raise ValueError(
                "vif() needs a model with at least two terms; collinearity is not defined for one"
            )
        out = table.select(term="Term", vif="VIF", ci_increase_factor="SE_factor")
        self._result_vif = out
        return out

    @requires_fit
    def plot_fit(self, scatter_kws=None, interval_kws=None, ref_kws=None, **kwargs):
        """Forest plot of ``.result_fit``: each term's estimate and confidence interval, with a line at 0 (``plots.fit()``).

        Args:
            scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``color``, ``marker``, ``s``, ...); a ``color`` here also colours the intervals
            interval_kws (dict, optional): style of the intervals (``ax.hlines``)
            ref_kws (dict, optional): style of the line at 0
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if the model is not fitted
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``color=``, which goes in ``scatter_kws``; also for ``data`` and ``hue_kws``
        """
        return plots.fit(
            self.result_fit,
            scatter_kws=scatter_kws,
            interval_kws=interval_kws,
            ref_kws=ref_kws,
            **kwargs,
        )

    @requires_fit
    def plot_resid(self, scatter_kws=None, ref_kws=None, **kwargs):
        """R's residual plots (``plots.resid()`` of ``tidystats.residual_panels()``): for ``lm`` and ``glm`` the four panels of R's `plot.lm() <https://www.rdocumentation.org/packages/stats/topics/plot.lm>`_, for ``lmer`` and ``glmer`` residuals against fitted values and the Q-Q plot of lme4's `plot() and qqmath() <https://www.rdocumentation.org/packages/lme4/topics/plot.merMod>`_.

        Args:
            scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``color``, ``marker``, ``s``, ...)
            ref_kws (dict, optional): style of the zero line, Q-Q line and Cook's distance contours
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``col_wrap``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if the model is not fitted
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``s=``, which goes in ``scatter_kws``; also for ``data`` and ``hue_kws``, and ``col`` and ``col_order``, which are set to one panel per plot
        """
        self._route_r_output()
        return plots.resid(
            residual_panels(self), scatter_kws=scatter_kws, ref_kws=ref_kws, **kwargs
        )

    def plot_explore(
        self,
        formula=None,
        how="auto",
        type="response",
        p_adjust="auto",
        weights="auto",
        x=None,
        hue=None,
        col=None,
        scatter_kws=None,
        line_kws=None,
        interval_kws=None,
        ref_kws=None,
        verbose=True,
        **kwargs,
    ):
        """Plot a ``.explore()`` table (``plots.explore()``): each row's estimate and interval, numeric ``x`` as a line with a band, categories and contrasts as points with error bars.

        With a ``formula``, runs ``.explore(formula, how, type, p_adjust, weights, verbose)`` first, which stores its table as usual; without one, plots the table of the last ``.explore()``, ``.emmeans()``, ``.emtrends()`` or ``.empredict()`` call as it is. Columns whose values vary become ``x``, ``hue`` and ``col`` in the table's order (the explore formula's order), unless set by name; constant ones go in the title. Columns the model uses as factors (``factor(cyl)``, ``.set_factors()``) are drawn as categories.

        Args:
            formula (str, optional): a ``.explore()`` formula, e.g. ``"x ~ group"``
            how (str): ``.explore()``'s ``how``, used with ``formula``. Default 'auto'
            type (str): ``.explore()``'s ``type``, used with ``formula``. Default 'response'
            p_adjust (str): ``.explore()``'s ``p_adjust``, used with ``formula``. Default 'auto'
            weights (str): ``.explore()``'s ``weights``, used with ``formula``. Default 'auto'
            x (str, optional): column on the x axis
            hue (str, optional): column drawn in colours
            col (str, optional): column drawn in panels
            scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``s``, ``marker``, ``color``, ...); ignored when ``x`` is drawn as a line. A ``color`` here colours the points and their error bars in every panel and hue; use ``palette=`` for one colour per hue level
            line_kws (dict, optional): style of the line (`ax.plot() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html>`_: ``linewidth``, ``marker``, ``markersize``, ``color``, ...); ignored when the rows are drawn as points. A ``color`` here colours the line and its band in every panel and hue; use ``palette=`` for one colour per hue level
            interval_kws (dict, optional): style of the bands (``ax.fill_between``) or error bars (``ax.vlines``)
            ref_kws (dict, optional): style of the reference line
            verbose (bool, optional): with a ``formula``, whether to print R's messages and warnings from ``.explore()``, which keeps them in ``.r_console`` either way. Defaults to True
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ``col_wrap``, ``sharey``, ``palette``, ``hue_order``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``s=``, or is ``hue_kws``; point and line styles go in ``scatter_kws`` and ``line_kws``. Also for ``data``, which pymer4 sets itself
            ValueError: if there is no formula and no earlier ``.explore()`` result, if ``how``, ``type``, ``p_adjust`` or ``weights`` is set without a formula, if more than three columns vary, or if a varying column is not one of ``x``, ``hue`` or ``col``
        """
        explore_kws = {
            "how": how,
            "type": type,
            "p_adjust": p_adjust,
            "weights": weights,
        }
        # Before R runs, so a keyword the plot does not take costs no R call
        plots._check_keywords("explore", plots.EXPLORE_STYLES, kwargs)
        if formula is not None:
            self.explore(formula, **explore_kws, verbose=verbose)
        else:
            explore_defaults = {
                "how": "auto",
                "type": "response",
                "p_adjust": "auto",
                "weights": "auto",
            }
            changed = [k for k, v in explore_kws.items() if v != explore_defaults[k]]
            if changed:
                raise ValueError(
                    f"plot_explore() passes {', '.join(changed)} to .explore(formula); "
                    "without a formula it plots the last result as it is. Pass a formula, "
                    "e.g. .plot_explore('x ~ group', how='mem')"
                )
        if self.result_emmeans is None:
            raise ValueError(
                "Pass a formula, e.g. .plot_explore('x ~ group'), or call .explore() first"
            )
        self._route_r_output()
        return plots.explore(
            self.result_emmeans,
            x=x,
            hue=hue,
            col=col,
            factors=self._factor_columns(),
            scatter_kws=scatter_kws,
            line_kws=line_kws,
            interval_kws=interval_kws,
            ref_kws=ref_kws,
            **kwargs,
        )

    @requires_fit
    def plot_vif(self, bar_kws=None, heatmap_kws=None, ref_kws=None, **kwargs):
        """Each term's variance inflation factor from ``.vif()`` as bars with lines at 5 and 10, beside a heatmap of the correlations between ``.design_matrix`` columns, intercept excluded, from R's `cor() <https://www.rdocumentation.org/packages/stats/topics/cor>`_ (``plots.vif()`` of ``tidystats.cor()``).

        A model with one term has no VIF in R, so only the correlations are drawn. A factor term has one VIF but one design-matrix column per coefficient, so the heatmap shows which coefficients overlap.

        Args:
            bar_kws (dict, optional): style of the bars (`ax.barh() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.barh.html>`_: ``color``, ``height``, ...)
            heatmap_kws (dict, optional): style of the heatmap (`sns.heatmap() <https://seaborn.pydata.org/generated/seaborn.heatmap.html>`_: ``cmap``, ``annot``, ...)
            ref_kws (dict, optional): style of the lines at 5 and 10; a ``color`` here colours both
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if the model is not fitted, or has no terms besides the intercept, as ``.vif()`` does
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``color=``, which goes in ``bar_kws``; also for ``data`` and ``hue_kws``, and ``col`` and ``col_order``, which are set to one panel per table
        """
        self._route_r_output()
        columns = self.design_matrix.drop("(Intercept)", strict=False)
        try:
            table = self.vif()
        except ValueError:
            # with no columns besides the intercept there are no correlations either
            if columns.width == 0:
                raise
            table = None
        return plots.vif(
            table,
            correlations=cor(columns),
            bar_kws=bar_kws,
            heatmap_kws=heatmap_kws,
            ref_kws=ref_kws,
            **kwargs,
        )

    def plot_design(self, max_rows=20, heatmap_kws=None, **kwargs):
        """Heatmap of ``.design_matrix`` (``plots.design()``): each column coloured by its values divided by its largest absolute value, so dummies and contrast codes keep their values; each term's name over its columns (``tidystats.design_terms()``), with the coding R uses for a factor, as ``.show_contrasts()`` prints it; rows labelled with their row in ``.data``; the formula and number of rows in the title, with lme4's group counts (`ngrps() <https://www.rdocumentation.org/packages/lme4/topics/ngrps>`_) for a fitted mixed model. Available before ``.fit()``.

        Args:
            max_rows (int | None, optional): draw this many evenly spaced rows; None draws every row. Evenly spaced rows can line up with a pattern that repeats in the data, e.g. every 10th row of 10 days per subject is the same day, so a column can look constant when it is not; draw every row to check. Defaults to 20
            heatmap_kws (dict, optional): style of the heatmap (`sns.heatmap() <https://seaborn.pydata.org/generated/seaborn.heatmap.html>`_: ``cmap``, ``linewidths``, ...)
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if the model was saved by a version before 0.10.0
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``cmap=``, which goes in ``heatmap_kws``; also for ``data`` and ``hue_kws``
        """
        self._route_r_output()
        table = self.design_matrix
        formula, data = self._r_formula_and_data()
        _, codings = self._factors_in_use()
        # the rows a fit uses, whose factors can have lost levels; a fit can also
        # drop columns of a rank-deficient design, so label the ones it kept
        terms = _design_terms(
            formula,
            data,
            weights=self.weights,
            subset=self._init_kwargs.get("subset"),
        ).filter(col("column").is_in(table.columns))
        terms = terms.with_columns(
            coding=pl.col("term").replace_strict(
                {
                    name: coding if isinstance(coding, str) else "custom"
                    for name, coding in codings.items()
                },
                default=None,
                return_dtype=pl.String,
            )
        )
        # a fit's design matrix leaves out the rows subset= excludes
        if self.fitted:
            rows = used_rows(self.r_model, data)
        else:
            rows = design_rows(
                formula,
                data,
                weights=self.weights,
                subset=self._init_kwargs.get("subset"),
            )
        title = f"{self.formula}\nN = {table.height}"
        if self.fitted and self._is_mixed:
            groups = ngrps(self.r_model)
            title += "".join(f" · {name}: {n}" for name, n in groups.items())
        return plots.design(
            table,
            terms=terms,
            rows=rows,
            max_rows=max_rows,
            title=title,
            heatmap_kws=heatmap_kws,
            **kwargs,
        )

    def plot_boots(self, hist_kws=None, **kwargs):
        """Histograms of the bootstrap draws in ``.result_boots``, one panel per statistic (``plots.boots()``).

        Args:
            hist_kws (dict, optional): style of the histograms (`sns.histplot() <https://seaborn.pydata.org/generated/seaborn.histplot.html>`_: ``bins``, ``color``, ...)
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``col_wrap``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if the model was not fit with ``conf_method="boot"``
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``bins=``, which goes in ``hist_kws``; also for ``data`` and ``hue_kws``, and ``col``, which is set to one panel per statistic
        """
        if self.result_boots is None:
            raise ValueError(
                "Fit the model with conf_method='boot' before calling .plot_boots()"
            )
        return plots.boots(self.result_boots, hist_kws=hist_kws, **kwargs)


class _ExponentiableMixin:
    """Methods shared by ``glm`` and ``glmer``, whose estimates R can exponentiate, e.g. into odds ratios. List it before the model class it extends, e.g. ``class glm(_ExponentiableMixin, lm)``, so its methods come first."""

    def _summary_exponentiable(self, pretty, decimals, exponentiate):
        """What ``glm.summary()`` and ``glmer.summary()`` do; each keeps its own docstring"""
        if exponentiate and not pretty:
            raise ValueError(
                "exponentiate applies to the summary table; use pretty=True"
            )
        if pretty:
            self._route_r_output()
            return self._summary_func(
                self, exponentiate=exponentiate, decimals=decimals
            )
        return super().summary(pretty=False)

    @requires_fit
    def plot_fit(
        self,
        exponentiate=False,
        scatter_kws=None,
        interval_kws=None,
        ref_kws=None,
        **kwargs,
    ):
        """Forest plot of ``.result_fit``: each term's estimate and confidence interval, with a line at 0 (``plots.fit()``).

        Args:
            exponentiate (bool): plot the estimates and intervals ``.summary(exponentiate=True)`` shows, e.g. odds ratios for logistic models, on a log axis with a line at 1, with the x axis named as R's ``parameters`` package names them (``tidystats.coefficient_name()``), e.g. "Odds Ratio" or "IRR". Defaults to False
            scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``color``, ``marker``, ``s``, ...); a ``color`` here also colours the intervals
            interval_kws (dict, optional): style of the intervals (``ax.hlines``)
            ref_kws (dict, optional): style of the line at 0, or at 1 with ``exponentiate``
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if the model is not fitted
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``color=``, which goes in ``scatter_kws``; also for ``data`` and ``hue_kws``
        """
        styles = {
            "scatter_kws": scatter_kws,
            "interval_kws": interval_kws,
            "ref_kws": ref_kws,
        }
        if not exponentiate:
            return plots.fit(self.result_fit, **styles, **kwargs)
        self._route_r_output()
        grid = plots.fit(
            self._result_fit_odds(), null=1, log_scale=True, **styles, **kwargs
        )
        grid.set_axis_labels(coefficient_name(self, exponentiate=True), "")
        return grid
