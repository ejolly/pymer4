from ..tidystats.broom import glance, augment
from ..tidystats.stats import model_matrix, anova, dropped_rows
from ..tidystats.multimodel import predict, simulate
from ..tidystats.emmeans_lib import emmeans, emtrends, joint_tests, ref_grid
from ..tidystats.easystats import (
    report as report_,
    model_params,
    model_performance,
    check_collinearity,
)
from ..tidystats.tables import anova_table
from ..tidystats.plutils import make_factors, unmake_factors
from ..tidystats.bridge import con2R
from ..rfuncs import get_summary
from polars import DataFrame, Series, UInt32, col
from rpy2.rinterface_lib import callbacks
from rpy2.robjects.packages import importr
from ..expressions import center, scale, zscore, rank
import inspect
import numpy as np
from functools import wraps

lib_stats = importr("stats")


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
            raise ValueError(
                f"You must .fit() the model before calling .{func.__name__}()"
            )
        return func(self, *args, **kwargs)

    return wrapper


def enable_logging(func):
    """Handles the verbose argument for model methods that print to the R console.

    Sends R's console output to this model (the rpy2 callbacks are global, so another model may hold them) and clears captured R messages, runs the method, then prints the newly captured messages unless the method was called with ``verbose=False``. ``verbose`` is passed on only to methods that accept it.

    Args:
        func (Callable): model method to wrap

    Returns:
        Callable: the wrapped method
    """
    parameters = inspect.signature(func).parameters.values()
    accepts_verbose = any(
        parameter.name == "verbose" or parameter.kind is parameter.VAR_KEYWORD
        for parameter in parameters
    )

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        self._capture_r_output()
        verbose = kwargs.get("verbose", True)
        if not accepts_verbose:
            kwargs.pop("verbose", None)
        result = func(self, *args, **kwargs)
        if verbose:
            self.show_logs()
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
        @requires_result('result_anova')
        def summary_anova(self):
            # This will raise an error if result_anova doesn't exist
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


class model(object):
    """Base model class

    Args:
        formula (str): R-style model formula
        data (DataFrame): polars DataFrame
        family (str, optional): name of an R family function (e.g. "binomial"); None for gaussian models. Defaults to None
        link (str, optional): link function for ``family``; "default" uses the family's default link. Defaults to "default"
        weights (str | list | ndarray, optional): column name or array of observation weights. Defaults to None
        **kwargs: passed to the R model-fitting function when the model is fit
    """

    def __init__(
        self, formula, data, family=None, link="default", weights=None, **kwargs
    ):
        self._r_func: callable = lambda _: None
        self._r_contrasts = None
        self._summary_func: callable = lambda _: None
        self._augmented_cols = None
        self.formula = formula.replace(" ", "")
        self.weights = None
        self.factors = None
        self.transformed = None
        self.data = data
        self._data_cols = data.columns
        self.family = family.capitalize() if family == "gamma" else family
        self.link = link
        self.result_fit = None
        self.result_fit_stats = None
        self.result_anova = None
        self.result_boots = None
        self.result_emmeans = None
        self.result_vif = None
        self.r_model = None
        self.design_matrix = None
        self.contrasts = None
        self.params = None
        self.data_augmented = None
        self.fitted = False
        self.nboot = None
        self.conf_method = None
        self.conf_level = None
        self._init_kwargs = kwargs
        self._capture_r_output()
        self._configure_family_link()
        self._handle_weights(weights)

    def _capture_r_output(self):
        """Send R's console output to this model and clear its captured messages.

        The rpy2 callbacks are global, so each method that captures R output points them at its own model first.
        """
        self.r_console = []
        self._route_r_output()

    def _route_r_output(self):
        """Send R's console output to this model, keeping its captured messages.

        Used by methods that call R but should neither clear nor print the log, e.g. ``predict()``.
        """
        callbacks.consolewrite_print = self._r_console_handler
        callbacks.consolewrite_warnerror = self._r_console_handler

    def _r_console_handler(self, msg):
        """Handle console messages from R.

        Args:
            msg (str): Message from R console
        """
        if msg:
            self.r_console.append(msg)

    def _r_warnerror_handler(self, msg):
        """Handle warning and error messages from R, printing them in addition to saving.

        Args:
            msg (str): Warning or error message from R
        """
        if msg and msg not in self.r_console:
            self.r_console.append(msg)
            print(msg)

    def _r_print_handler(self, msg):
        """Handle print messages from R, saving them without printing.

        Args:
            msg (str): Print message from R
        """
        if msg and msg not in self.r_console:
            self.r_console.append(msg)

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

    def _configure_family_link(self):
        """Configure the R family and link function objects for the model."""

        if self.family is not None:
            family = getattr(lib_stats, self.family)
            self._r_family_link = (
                family() if self.link == "default" else family(link=self.link)
            )

        self._convert_logit2odds = self.family == "binomial" and self.link in [
            "default",
            "logit",
        ]

    def _handle_weights(self, weights):
        """Set the weights for the model."""
        if weights is None:
            return

        if isinstance(weights, str):
            self.weights = self.data[weights].to_numpy()
        elif isinstance(weights, list):
            self.weights = np.array(weights)
        elif isinstance(weights, np.ndarray):
            self.weights = weights
        else:
            raise ValueError(
                "weights must be a string (column name), list, or numpy array"
            )

    def _initialize(self):
        """Set up the R model with optional contrasts, family, and link.

        Args:
            **kwargs: Additional keyword arguments to pass to the R model function
        """
        if self.weights is not None:
            self._init_kwargs["weights"] = self.weights
        if self.contrasts is not None:
            self._init_kwargs["contrasts"] = self._r_contrasts
        if self.family is not None:
            self._init_kwargs["family"] = self._r_family_link

        self.r_model = self._r_func(self.formula, self.data, **self._init_kwargs)

    def _get_params(self, conf_method, exponentiate, **kwargs):
        """Sets `.result_fit` and `.params` using `easystats` `model_parameters()` function."""

        # Don't allow bootstrapping via this call to model_params()
        # Sub-classes should implement their own bootstrapping and
        # call it within their .fit() after calling super().fit()
        self._params_kwargs = dict(
            ci_method=None if conf_method == "boot" else conf_method,
            bootstrap=False,
            **kwargs,
        )
        self.result_fit = self._param_table(exponentiate)
        self.params = self.result_fit[:, :2]

    def _param_table(self, exponentiate):
        """Parameter table from `model_parameters()` with the arguments of the last fit.

        Args:
            exponentiate (bool): whether R exponentiates the estimates and intervals

        Returns:
            DataFrame: one row per parameter
        """
        table = model_params(
            self.r_model, exponentiate=exponentiate, **self._params_kwargs
        )
        table = table.drop(["effect", "conf_level"], strict=False).rename(
            {"df_error": "df"}, strict=False
        )
        statistic = "t_stat" if self.family in (None, "gaussian") else "z_stat"
        return table.rename({"statistic": statistic}, strict=False)

    def _result_fit_odds(self):
        """``.result_fit`` with estimates exponentiated by R, e.g. odds ratios for logistic models.

        ``parameters::model_parameters(exponentiate = TRUE)`` exponentiates estimates and confidence limits and scales standard errors by the delta method. A bootstrap fit keeps its bootstrap interval, exponentiated.

        Returns:
            DataFrame: ``.result_fit`` on the exponentiated scale
        """
        if self._fit_kwargs.get("exponentiate", False):
            return self.result_fit
        odds = self._param_table(exponentiate=True)
        if self._fit_kwargs["conf_method"] == "boot":
            odds = odds.with_columns(
                conf_low=self.result_fit["conf_low"].exp(),
                conf_high=self.result_fit["conf_high"].exp(),
            )
        return odds

    def _get_fit_stats(self):
        """Sets `.result_fit_stats` (also available as `.diagnostics`) using broom's `glance` function."""
        self.result_fit_stats = glance(self.r_model)
        self.result_fit_stats = self.result_fit_stats.join(
            model_performance(
                self.r_model, estimator=self._init_kwargs.get("REML", True)
            ),
            how="left",
            on=["AIC", "BIC"],
        )
        self.result_fit_stats = self.result_fit_stats.select(
            sorted(self.result_fit_stats.columns)
        )

    def _get_fits_resids(self, type_predict):
        """Updates `.data` with model predictions and residuals using broom's `augment` function. Added columns keep R's leading dot (``.fitted``, ``.resid``, ...), so they never overwrite data columns. Rows R dropped because of missing values get nulls."""
        # Remove columns added by a previous fit so they're replaced, not kept
        if self._augmented_cols:
            self.data = self.data.drop(self._augmented_cols, strict=False)
        augmented = augment(self.r_model)
        self._augmented_cols = [
            c for c in augmented.columns if c not in self.data.columns
        ]

        # R drops rows with missing values, so augment() only returns rows used in
        # the fit. Match them to rows of .data by row number; dropped rows get nulls
        used_rows = np.setdiff1d(
            np.arange(self.data.height), dropped_rows(self.r_model)
        )
        augmented = augmented.select(self._augmented_cols).with_columns(
            _row=Series(used_rows, dtype=UInt32)
        )
        self.data = (
            self.data.with_row_index("_row")
            .join(augmented, on="_row", how="left", maintain_order="left")
            .drop("_row")
        )
        # Make predictions on the response scale rather than relying on augment()'s
        # kwarg, which doesn't work for glmer models. Only predict rows used in the
        # fit: lme4's predict() fails on new data with missing factor values
        # Only glm and glmer predict on a choice of scale; lme4's predict() warns
        # about arguments it doesn't use
        scale_kwargs = {} if self.family is None else {"type_predict": type_predict}
        fitted = np.full(self.data.height, np.nan)
        fitted[used_rows] = self.predict(self.data[used_rows], **scale_kwargs)
        # Replaces augment()'s .fitted, which is on the link scale for glm and glmer
        self.data = self.data.with_columns(Series(".fitted", fitted).fill_nan(None))

    def _get_design(self):
        """Sets `.design_matrix` using `stats` `model_matrix` function."""
        self.design_matrix = model_matrix(self.r_model, unique=True)

    # TODO: Update to handle .over() transforms
    def _apply_transforms(self, v, k: str):
        """Apply transform to array based on internally stored transforms. Used by empredict and emmeans"""

        if not isinstance(v, (list, np.ndarray)):
            v = [v]
        # .transformed is None until set_transforms() is called
        transform = self.transformed.get(k, None) if self.transformed else None
        if transform == "center":
            v = np.array(v) - self.data[f"{k}_orig"].mean()
        elif transform == "scale":
            v = np.array(v) / self.data[f"{k}_orig"].std()
        elif transform == "zscore":
            v = (np.array(v) - self.data[f"{k}_orig"].mean()) / self.data[
                f"{k}_orig"
            ].std()
        return v

    @enable_logging
    def fit(
        self,
        conf_method="wald",
        exponentiate=False,
        nboot=1000,
        save_boots=True,
        type_predict="response",
        **kwargs,
    ):
        """Fit a model. All kwargs are passed to [``model_parameters()``](https://easystats.github.io/parameters/reference/model_parameters.html)

        Args:
            conf_method (str, optional): method for confidence intervals, passed to ``model_parameters()`` as ``ci_method``; "boot" is handled by subclasses that support bootstrapping. Defaults to "wald"
            exponentiate (bool, optional): whether to exponentiate parameter estimates. Defaults to False
            nboot (int, optional): number of bootstrap samples; used only by subclasses that bootstrap. Defaults to 1000
            save_boots (bool, optional): whether to save bootstrap samples; used only by subclasses that bootstrap. Defaults to True
            type_predict (str, optional): scale of the ``fitted`` column added to ``.data``, "response" or "link". Defaults to "response"
            **kwargs: passed to ``model_parameters()``
        """

        self._fit_kwargs = dict(
            conf_method=conf_method,
            exponentiate=exponentiate,
            nboot=nboot,
            save_boots=save_boots,
            **kwargs,
        )
        # Initialize model which handles weights, contrasts, and family
        # attributes if they exist
        self._initialize()

        # Get model design matrix
        self._get_design()

        # Get parameter estimates and inference statistics
        self._get_params(conf_method, exponentiate, **kwargs)

        # Get fit stats from broom
        self._get_fit_stats()

        # Add fits and residuals
        self._get_fits_resids(type_predict=type_predict)

        self.fitted = True

    def show_logs(self):
        """Show any captured messages and warnings from R.

        Prints all messages and warnings that have been captured from R during model fitting
        and analysis.
        """
        if self.r_console:
            messages = "\n".join(self.r_console)
            print(f"R messages: \n{messages}")

    def clear_logs(self):
        """Clear any captured messages and warnings from R.

        Resets the R console message buffer to empty.
        """
        self.r_console = []

    def set_factors(self, factors_and_levels: str | dict | list):
        """Turn 1 or more variables into factors or change the levels of existing factors. Provide either a list of column names or a dictionary where keys are column names and values are lists of levels in the requested order. Relies on the fact that ``rpy2`` will convert pandas categorical types to R factors: `src <https://rpy2.github.io/doc/v3.5.x/html/changes.html#id12>`_

        Any existing factors can be seen with ``.show_factors()``.

        Args:
            factors_and_levels (str | dict | list): factors and their levels
        """

        if isinstance(factors_and_levels, str):
            factors_and_levels = [factors_and_levels]

        # Unset any existing factors that are being overwritten
        if self.factors is not None:
            to_unset = {
                k: v for k, v in self.factors.items() if k in factors_and_levels
            }
            self.unset_factors(to_unset)

        # Convert categorical dtypes
        self.data, self.factors = make_factors(
            self.data, factors_and_levels, return_factor_dict=True
        )

        # Explicity set default treatment contrasts
        contrasts = {factor: "contr.treatment" for factor in self.factors.keys()}
        self.set_contrasts(contrasts)

    def unset_factors(self, factors: str | list | None = None):
        """Convert factors back to their original data types (e.g. strings, integers, or floats)

        Args:
            factors (str | list | None, optional): factor(s) to convert; if None, all factors are converted. Defaults to None
        """
        if self.factors is None:
            return

        if factors is None:
            to_unset = self.factors
        else:
            factors = [factors] if isinstance(factors, str) else factors
            to_unset = {k: v for k, v in self.factors.items() if k in factors}

        self.data = unmake_factors(self.data, to_unset)
        self.factors = None
        self.contrasts = None

    def show_factors(self):
        """Print any current factors and their levels. The order of factor levels determines what parameter estimates represent and what how post-hoc contrasts are specified."""

        if self.factors is None:
            print("No factors set")
        else:
            print(self.factors)

    def set_contrasts(self, contrasts: dict, normalize=False):
        """
        Change the `default contrast coding scheme used by R <https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/contrast>`_ for factors or specify a set of custom contrasts between factor levels. Unlike base R, custom contrasts should be provided in terms of a human-readable *contrast matrix* representing differences across factor levels. This is similar to the `make.contrasts <https://www.rdocumentation.org/packages/gmodels/versions/2.18.1.1/topics/make.contrasts>`_ function from the ``gmodels`` package. Custom contrast will be *automatically* converted to a *coding matrix* which is what R expects. This allows you specify fewer that *k-1* contrasts for a factor with *k* levels and we will solve for the remaining orthogonal contrasts just like R.

        Note: setting contrasts will not affect the results of ``anova()`` when used with the deafult ``auto_ss_3=True``

        Args:
            contrasts (dict): a dictionary where keys are variables that are factors and value is a string specifying the contrast type, e.g. ``"contr.treatment"``, ``"contr.poly"``, or ``"contr.sum"`` or numeric contrast codes to compare across factor levels
            normalize (bool): whether to normalize contrasts by dividing by their vector norm to put them in standard-deviation units similar to ``contr.poly``; only applies for custom contrasts

        Raises:
            ValueError: if a key in ``contrasts`` is not a factor
        """
        Rcons = {}
        for k, v in contrasts.items():
            if k not in self.factors.keys():
                raise ValueError(f"{k} is not a known factor")
            if isinstance(v, str):
                Rcons[k] = v
            elif isinstance(v, (list, np.ndarray)):
                con = np.array(v) / np.linalg.norm(v) if normalize else np.array(v)
                contrasts[k] = con
                Rcons[k] = con2R(con)
        self._r_contrasts = Rcons
        self.contrasts = contrasts

    def show_contrasts(self):
        """Show the contrasts that have been set"""
        if self.contrasts is None:
            print("No factors set")
        else:
            print(self.contrasts)

    def set_transforms(self, cols_and_transforms: dict, group=None):
        """Scale numeric columns by centering and/or scaling

        Args:
            cols_and_transforms (dict): a dictionary where keys are column names and values are transform functions as strings, e.g. "center", "scale", "zscore", "rank"
            group (str; optional): column name to group by before scaling

        Raises:
            ValueError: if a transform is not one of the supported names
        """

        supported_transforms = dict(
            center=center, scale=scale, zscore=zscore, rank=rank
        )

        compound_expression = []
        applied_transforms = dict()
        for column, transform in cols_and_transforms.items():
            func = supported_transforms.get(transform, None)
            if func is None:
                raise ValueError(
                    f"transform must be one of {supported_transforms.keys()}"
                )
            if self.transformed is not None and column in self.transformed.keys():
                self.unset_transforms(column)

            backup_expr = col(column).alias(f"{column}_orig")
            if group is None:
                new_expr = func(col(column)).alias(column)
            else:
                new_expr = func(col(column)).over(group).alias(column)
            compound_expression.append(backup_expr)
            compound_expression.append(new_expr)

            transform = transform if group is None else f"{transform}_by_{group}"
            applied_transforms[column] = transform

        self.data = self.data.with_columns(compound_expression)
        self.transformed = applied_transforms

    def unset_transforms(self, cols=None):
        """Undo the effect of calling `.set_transforms()`

        Args:
            cols (str | list; optional): column name(s) to unscale; if None, all scaled columns will be unscaled
        """
        if self.transformed is not None:
            if cols is None:
                cols = self.transformed.keys()
            cols = [cols] if isinstance(cols, str) else cols

            originals = [f"{column}_orig" for column in cols]
            compound_expression = []
            for original, transformed in zip(originals, cols):
                compound_expression.append(col(original).alias(transformed))
            self.data = self.data.with_columns(compound_expression).drop(originals)
            self.transformed = {
                k: v for k, v in self.transformed.items() if k not in cols
            }

    def show_transforms(self):
        """Show the columns that have been scaled"""
        if self.transformed is None:
            print("No transformed columns")
        else:
            print(self.transformed)

    @enable_logging
    def jointtest(
        self, summary=False, auto_ss_3=True, jointtest_kwargs={}, anova_kwargs={}
    ):
        """Calculate a Type-III ANOVA table for the model using `joint_tests()` in R.

        Args:
            summary (bool): whether to return the ANOVA summary. Defaults to False
            auto_ss_3 (bool): whether to automatically use balanced contrasts when calculating the result via `joint_tests()`. When False, will use the contrasts specified with `set_contrasts()` which defaults to `"contr.treatment"` and R's `anova()` function; Default is True.
            jointtest_kwargs (dict): additional arguments to pass to `joint_tests()`
            anova_kwargs (dict): additional arguments to pass to `anova()`

        Returns:
            GT | None: summary table if ``summary=True``; otherwise results are stored in ``.result_anova`` (also available as ``.result_jointtest``)
        """
        if not self.fitted:
            self.fit()
        if auto_ss_3:
            self.result_anova = joint_tests(self.r_model, **jointtest_kwargs)
        else:
            self.result_anova = anova(self.r_model, **anova_kwargs)
        if summary:
            return self.summary_anova()

    def anova(self, *args, **kwargs):
        """Alias for ``.jointtest()``; takes the same arguments"""
        return self.jointtest(*args, **kwargs)

    @property
    def result_jointtest(self):
        """Alias for ``.result_anova``"""
        return self.result_anova

    @property
    def effects(self):
        """Result of the last ``.emmeans()`` or ``.empredict()`` call; alias for ``.result_emmeans``"""
        return self.result_emmeans

    @property
    def diagnostics(self):
        """Model fit statistics from ``broom::glance()`` and ``performance::model_performance()``; alias for ``.result_fit_stats``"""
        return self.result_fit_stats

    @enable_logging
    @requires_fit
    def emmeans(
        self,
        marginal_var: str | list,
        by: str | list | None = None,
        p_adjust="auto",
        type="response",
        normalize=False,
        apply_transforms=True,
        **kwargs,
    ):
        """Compute marginal means/trends and optionally contrasts between those means/trends at different factor levels. ``marginal_var`` is the predictor whose levels will have means or trends. ``by`` is an optional factor predictor to calculate separate means or trends for. If ``contrasts`` is provided, they are computed with respect to the marginal means or trends calculated

        Args:
            marginal_var (str | list): name of predictor to compute means or contrasts for
            by (str/list): predictor(s) to compute separate means or trends for
            p_adjust (str): p-value and confidence interval adjustment for multiple comparisons, passed to emmeans as ``adjust``. One of: auto, none, tukey, bonf, sidak, fdr, holm, dunnet, mvt (monte-carlo multi-variate T, aka exact tukey/dunnet). Default 'auto' uses emmeans' default for the request: no adjustment for marginal means and trends, Tukey for one set of pairwise comparisons, and each contrast method's own default otherwise
            type (str): compute marginal means and contrasts on the 'response' or 'link' scale; Default 'response' (e.g. probabilities for logistic regression)
            normalize (bool): normalize numerical contrasts to generate orthogonal polynomial similar to R; preferable for contrasts across more that 2 factor levels; Default False
            apply_transforms (bool): apply transforms set with ``set_transforms()`` to the values in an ``at`` kwarg; Default True
            **kwargs: passed to ``emmeans()`` or ``emtrends()`` in R. Common ones: ``contrasts`` (str | 'pairwise' | 'poly' | dict) how to specify comparison within `marginal_var`; ``interaction`` (str | dict) how to specify any contrasts between levels of `by`; ``at`` (dict) predictor values to compute means at

        Returns:
            DataFrame: Table of marginal means or contrasts; also stored in ``.effects``, replacing any earlier ``.emmeans()`` or ``.empredict()`` result

        Raises:
            TypeError: if multiple ``marginal_var`` mix factors and continuous predictors
        """

        contrasts = kwargs.get("contrasts", None)
        if contrasts and normalize:
            contrasts = {
                k: np.array(v) / np.linalg.norm(v) for k, v in contrasts.items()
            }
            kwargs["contrasts"] = contrasts

        at = kwargs.get("at", None)
        if at and apply_transforms:
            _at = dict()
            for k, v in at.items():
                _at[k] = self._apply_transforms(v, k)
            kwargs["at"] = _at

        # "auto" passes no adjustment, so emmeans picks its default
        if p_adjust != "auto":
            kwargs["adjust"] = p_adjust

        # P-values and CIs display
        infer = np.array([True, False]) if contrasts is None else np.array([True, True])
        marginal_var = [marginal_var] if isinstance(marginal_var, str) else marginal_var

        # Separate continuous and categorical predictors
        if self.factors:
            marginals_are_factors = sum(
                [var in self.factors.keys() for var in marginal_var]
            )
            all_marginal_factors = marginals_are_factors == len(marginal_var)
            all_marginal_trends = marginals_are_factors == 0
            if (not all_marginal_factors) and (not all_marginal_trends):
                raise TypeError(
                    "When using more than 1 marginal_var they must all be the same type, i.e. all factors or all continuous"
                )
        else:
            all_marginal_trends = True
        # Guard against the fact that emtrends works a little differently than emmeans.
        # It will always return slopes per factor level even when by is not specified
        # however specifying a contrast when by=None will produce an error as the
        # categorical variable will be missing in emmgrid. So to marginalize over all
        # factor levels we pass in the continuous variable to both var and specs
        if all_marginal_trends:
            self.result_emmeans = emtrends(
                self.r_model,
                var=marginal_var,
                specs=marginal_var if by is None and contrasts is None else by,
                infer=infer,
                type=type,
                **kwargs,
            )
            if by is None:
                self.result_emmeans = self.result_emmeans.drop(marginal_var)
        else:
            self.result_emmeans = emmeans(
                self.r_model,
                specs=marginal_var,
                by=by,
                infer=infer,
                type=type,
                **kwargs,
            )

        return self.result_emmeans

    @requires_fit
    def empredict(self, at: dict, apply_transforms=True, type="response", **kwargs):
        """Compute marginal predictions at arbitrary levels of predictors by passing in a dictionary of predictor names and values. If the string 'data' is used for predictor, then all observed values for that predictor will be used. If a predictor is ommitted, then it's marginal value will be used (e.g. mean for continuous predictors, grand-mean for factors).

        Args:
            at (dict): Dictionary mapping predictor names to values at which to compute predictions. Use "data" as the value to use all observed values for that predictor.
            apply_transforms (bool, optional): Whether to apply any transformations (center/scale/zscore) that were applied to predictors. Doesn't currently handle `.over()` transforms. Defaults to True.
            type (str, optional): compute predictions on the 'response' or 'link' scale. Defaults to "response".
            **kwargs: passed to ``ref_grid()`` in R

        Returns:
            predictions (DataFrame): A DataFrame containing the predicted values and their uncertainty; also stored in ``.effects``, replacing any earlier ``.emmeans()`` or ``.empredict()`` result

        Examples:
            >>> # Assuming model is y ~ x * group and x has been mean-centered
            >>> model.empredict({'x': [1, 2, 3]})  # Predictions at x=1,2,3 for each level of group
            >>> model.empredict({'x': [1, 2, 3], 'group': 'data'})  # Predictions at x=1,2,3 using all group level assignment of each observation
            >>> model.empredict({'x': [-1, 0, 1]}, apply_transforms=False)  # Pass-in values on the mean-centered scale
        """
        self._route_r_output()
        _at = dict()
        for k, v in at.items():
            if isinstance(v, str) and v == "data":
                _at[k] = self.data[k].to_numpy()
            else:
                if apply_transforms and self.transformed:
                    v = self._apply_transforms(v, k)
                _at[k] = v
        self.result_emmeans = ref_grid(
            self.r_model, at=_at, type=type, infer=np.array([True, False]), **kwargs
        )
        return self.result_emmeans

    def predict(self, data: DataFrame, **kwargs):
        """Make predictions using new data

        Args:
            data (DataFrame): polars DataFrame
            **kwargs: passed to ``pymer4.tidystats.multimodel.predict()``

        Returns:
            predictions (ndarray): predicted values
        """
        self._route_r_output()
        return predict(self.r_model, newdata=data, **kwargs)

    @requires_fit
    def simulate(self, nsim: int = 1, **kwargs):
        """Simulate values from the model

        Args:
            nsim (int): number of simulations to run
            **kwargs: passed to ``pymer4.tidystats.multimodel.simulate()``

        Returns:
            simulations (DataFrame): simulated values with the same number of rows as the original data and columns equal to `nsim`
        """
        self._route_r_output()
        return simulate(self.r_model, nsim, **kwargs)

    @requires_fit
    def summary(self, pretty=True, decimals=3):
        """Print a nicely formatted summary table that contains ``.result_fit``
        Uses the ``great_tables`` package, which can be `exported in a variety of formats <https://posit-dev.github.io/great-tables/reference/#export>`_

        Args:
            pretty (bool): if True return a ``great_tables`` table; if False print R's own summary output instead. Defaults to True
            decimals (int): number of decimal places to round to; p-values are rounded to ``decimals + 1`` places

        Returns:
            GT | None: summary table if ``pretty=True``
        """
        if pretty:
            return self._summary_func(self, decimals=decimals)
        print(get_summary(self.r_model))

    @requires_result("result_anova")
    def summary_anova(self, decimals=3):
        """Print a nicely formatted summary table that contains ``.result_anova``
        Uses the ``great_tables`` package, which can be `exported in a variety of formats <https://posit-dev.github.io/great-tables/reference/#export>`_


        Args:
            decimals (int): number of decimal places to round to; p-values are rounded to ``decimals + 1`` places

        Returns:
            GT: ANOVA summary table
        """
        return anova_table(self, decimals=decimals)

    @requires_fit
    def vif(self):
        """Calculate the variance inflation factor (VIF) of each term in the model with R's ``performance::check_collinearity()``.

        A factor, or any other term with several coefficients, gets one row holding its generalized VIF, as ``car::vif()`` reports; its ``ci_increase_factor`` is adjusted for the term's degrees of freedom so it is comparable across terms. Mixed models report the VIFs of their fixed effects.

        Returns:
            DataFrame: one row per term with columns ``term``, ``vif`` and ``ci_increase_factor`` (how much wider the term's confidence interval is than it would be without collinearity)

        Raises:
            ValueError: if the model has fewer than two terms
        """
        self._route_r_output()
        table = check_collinearity(self.r_model)
        if not isinstance(table, DataFrame):
            # R returns NULL, with a message, when there is nothing to compare
            raise ValueError(
                "vif() needs a model with at least two terms; collinearity is not defined for one"
            )
        out = table.select(term="Term", vif="VIF", ci_increase_factor="SE_factor")
        self.result_vif = out
        return out

    @requires_fit
    def report(self):
        """Generate a natural language report of the model results.

        Uses R's report package to generate a text description of the model,
        its parameters, and fit statistics.

        Returns:
            str: A natural language description of the model results
        """
        self._route_r_output()
        self._report = str(report_(self.r_model))
        print(self._report)
