import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted
from ..tidystats.lmerTest import findbars, formula_variables
from ..tidystats.multimodel import coef
from .lm import lm
from .glm import glm
from .lmer import lmer
from .glmer import glmer

MODEL_CLASSES = {"lm": lm, "glm": glm, "lmer": lmer, "glmer": glmer}


class skmer(RegressorMixin, BaseEstimator):
    """Scikit-learn estimator for pymer4 models, for use in pipelines, cross-validation and grid searches.

    ``.fit()`` builds a polars DataFrame from ``X`` and ``y`` and fits ``model_class`` to it with
    the formula as written, so R evaluates every call in the formula (``center(x)``,
    ``factor(g)``, ``offset(o)``, ...).

    **Columns of X.** ``X`` holds the variables of the formula's right-hand side, as
    `all.vars() <https://www.rdocumentation.org/packages/base/topics/all.names>`_ lists them:
    each variable once, in the order it first appears in the formula, grouping variables
    included. For ``"y ~ x * z + (x | g)"`` they are ``x``, ``z`` and ``g``, and for
    ``"y ~ center(x) + (1 | a/b)"`` they are ``x``, ``a`` and ``b``. A polars or pandas
    DataFrame is matched by column name and may have other columns; a numpy array or list
    is matched by position and needs exactly these columns. ``y`` is the response: the
    variable of the formula's left-hand side, so ``log(y) ~ x`` takes raw ``y``. Every name
    ``all.vars()`` finds must be a column, so calls that name other R objects, such as
    ``C(g, contr.sum)``, do not work. String columns are factors, with R's default levels and
    coding. A numpy array holds one type, so an array that mixes numbers and strings must have
    ``dtype=object``; ``.to_numpy()`` of a DataFrame gives one.

    **Mixed models.** ``.predict()`` uses the random effects when ``X`` has every column used in
    ``.fit()``. Without the variables that appear only in random-effect terms (the grouping
    columns, and slopes that are not also fixed effects) it predicts from the fixed effects
    alone. With several grouping factors, either all of them are given or none. Groups not seen
    during ``.fit()`` get fixed-effects-only predictions.

    Args:
        formula (str): R model formula, e.g. ``"y ~ x1 + x2"`` or ``"y ~ x + (x | g)"``
        model_class (str, optional): ``"lm"``, ``"glm"``, ``"lmer"``, ``"glmer"`` or ``"auto"``. ``"auto"`` picks a mixed model (``lmer``, ``glmer``) when the formula has random-effect terms, found with `reformulas::findbars() <https://search.r-project.org/CRAN/refmans/reformulas/html/formfuns.html>`_, and a generalized model (``glm``, ``glmer``) when ``family`` is given. The class is picked by each ``.fit()``, so ``set_params()`` and grid searches can change it. A named class must agree with the formula and ``family``: ``.fit()`` raises a ``ValueError`` for ``lm`` or ``glm`` with random-effect terms, ``lmer`` or ``glmer`` without them, and ``lm`` or ``lmer`` with a ``family`` or ``link``. Defaults to "auto"
        family (str, optional): distribution family for ``glm`` and ``glmer``, e.g. ``"binomial"``. Defaults to None
        link (str, optional): link function for ``glm`` and ``glmer``; None uses the family's default. Defaults to None
        verbose (bool, optional): whether ``.fit()`` prints R's messages and warnings from fitting, e.g. convergence warnings. Defaults to True

    Attributes:
        model_: the fitted pymer4 model (``lm``, ``glm``, ``lmer`` or ``glmer``), with all its tables and methods, e.g. ``model_.summary()``
        intercept_ (float): the intercept, R's ``(Intercept)`` coefficient; 0.0 for a formula without one
        coef_ (ndarray): the other coefficients, one per column of the design matrix: R's ``coef()`` for ``lm`` and ``glm``, the fixed effects (``lme4::fixef()``) for mixed models
        feature_names_ (list): R's name for each coefficient in ``coef_``, e.g. ``speciesGentoo``
        n_features_in_ (int): number of columns of the design matrix, not counting the intercept; a factor with three levels gives two
        coef_varying_ (DataFrame): each group's coefficients, intercept included, R's ``coef()``; mixed models only
        coef_rfx_ (DataFrame): alias of ``coef_varying_``

    Examples:
        >>> model = skmer("Reaction ~ Days + (Days | Subject)")
        >>> model.fit(sleep.select("Days", "Subject"), sleep["Reaction"])
        >>> model.predict(sleep.select("Days"))  # fixed effects only
    """

    def __init__(
        self, formula, model_class="auto", family=None, link=None, verbose=True
    ):
        self.formula = formula
        self.model_class = model_class
        self.family = family
        self.link = link
        self.verbose = verbose

    def fit(self, X, y, **kwargs):
        """Fit the model to ``X`` and ``y``.

        Args:
            X (array-like): polars or pandas DataFrame, numpy array or list; see the class docstring for its columns
            y (array-like): values of the response, one per row of ``X``
            **kwargs: passed to the pymer4 model's constructor, e.g. ``weights`` or ``REML``

        Returns:
            self: the fitted estimator

        Raises:
            ValueError: if ``model_class`` is not a model class, does not match the formula's random effects, or is ``lm`` or ``lmer`` with a ``family`` or ``link``; if the formula's left-hand side has more than one variable; or if ``y`` is None, ``X`` lacks columns or its rows do not match ``y``
        """
        if y is None:
            raise ValueError("skmer requires y to be passed, but the target y is None")
        model_class = self._resolve_model_class()
        variables = formula_variables(self.formula)
        response = variables["response"]
        if len(response) != 1:
            raise ValueError(
                f"skmer needs a response that is one variable, but the left-hand side of {self.formula!r} has {response}"
            )
        self._x_columns = variables["predictors"]
        self._fixed_x_columns = variables["fixed"]
        if "." in self._x_columns:
            raise ValueError(
                f"skmer does not support '.' in a formula; name the predictors in {self.formula!r}"
            )

        data = _make_frame(X, self._x_columns)
        y = np.ravel(np.asarray(y))
        if len(y) != data.height:
            raise ValueError(f"X has {data.height} rows but y has {len(y)} values")
        data = data.with_columns(pl.Series(response[0], y))

        if model_class in (glm, glmer):
            if self.family is not None:
                kwargs["family"] = self.family
            if self.link is not None:
                kwargs["link"] = self.link
        self.model_ = model_class(self.formula, data=data, **kwargs)
        self.model_.fit(verbose=self.verbose)

        # One row per column of the design matrix: R's coef(), or lme4::fixef()
        estimates = self.model_.result_fit.select("term", "estimate")
        is_intercept = pl.col("term") == "(Intercept)"
        intercept = estimates.filter(is_intercept)["estimate"]
        self.intercept_ = intercept[0] if len(intercept) else 0.0
        self.coef_ = estimates.filter(~is_intercept)["estimate"].to_numpy()
        self.feature_names_ = estimates.filter(~is_intercept)["term"].to_list()
        self.n_features_in_ = len(self.coef_)
        if model_class in (lmer, glmer):
            self.coef_varying_ = coef(self.model_.r_model)
        return self

    @property
    def coef_rfx_(self):
        """Alias of ``coef_varying_``"""
        return self.coef_varying_

    def predict(self, X):
        """Predict the response for the rows of ``X``: ``model_.predict()``, on the response scale for ``glm`` and ``glmer``.

        For mixed models, ``X`` without the columns used only in random-effect terms gives fixed-effects-only predictions; see the class docstring.

        Args:
            X (array-like): polars or pandas DataFrame, numpy array or list

        Returns:
            ndarray: one prediction per row of ``X``

        Raises:
            ValueError: if ``X`` lacks columns
        """
        check_is_fitted(self)
        if not isinstance(self.model_, (lmer, glmer)):
            return self.model_.predict(_make_frame(X, self._x_columns))

        use_rfx = _has_columns(X, self._x_columns)
        columns = self._x_columns if use_rfx else self._fixed_x_columns
        data = _make_frame(X, columns)
        if use_rfx:
            # Rows of groups not seen during fit get fixed-effects-only predictions
            return self.model_.predict(data, use_rfx=True, allow_new_levels=True)
        return self.model_.predict(data, use_rfx=False)

    def _resolve_model_class(self):
        """The pymer4 model class for the current parameters; see ``model_class`` in the class docstring"""
        mixed = findbars(self.formula)
        name = self.model_class
        if name == "auto":
            generalized = self.family is not None
            if mixed:
                name = "glmer" if generalized else "lmer"
            else:
                name = "glm" if generalized else "lm"
        if name not in MODEL_CLASSES:
            raise ValueError(
                f"model_class must be 'auto', 'lm', 'glm', 'lmer' or 'glmer', not {name!r}"
            )
        if name in ("lmer", "glmer") and not mixed:
            raise ValueError(
                f"model_class={name!r} needs random-effect terms, e.g. (1 | group), but {self.formula!r} has none"
            )
        if name in ("lm", "glm") and mixed:
            raise ValueError(
                f"model_class={name!r} cannot fit the random-effect terms in {self.formula!r}; use 'lmer', 'glmer' or 'auto'"
            )
        if name in ("lm", "lmer") and self.family is not None:
            raise ValueError(
                f"family is for 'glm' and 'glmer', but model_class is {name!r}"
            )
        if self.family is None and (self.link is not None or name == "glmer"):
            needs_family = "link" if self.link is not None else "model_class='glmer'"
            raise ValueError(f"{needs_family} needs a family, e.g. family='binomial'")
        return MODEL_CLASSES[name]


def _has_columns(X, columns):
    """Whether ``X`` has the given columns: by name for a DataFrame, by count otherwise"""
    if isinstance(X, (pl.DataFrame, pd.DataFrame)):
        return all(column in X.columns for column in columns)
    return np.shape(X)[1] == len(columns)


def _make_frame(X, columns):
    """Polars DataFrame of ``X`` with the given column names.

    A DataFrame's columns are selected by name; an array or list must have exactly
    ``len(columns)`` columns, named in order, and is checked with scikit-learn's
    ``check_array()``. Object columns become floats if they
    hold only numbers and keep their values otherwise, so text such as "4" stays text.
    """
    if isinstance(X, pd.DataFrame):
        X = pl.from_pandas(X)
    if isinstance(X, pl.DataFrame):
        missing = [column for column in columns if column not in X.columns]
        if missing:
            raise ValueError(f"X has no columns {missing}; it needs {columns}")
        # With no columns to select, e.g. for "y ~ 1", X is kept for its rows
        return X.select(columns) if columns else X

    # Rejects sparse, complex and 1-D input with scikit-learn's messages; missing values
    # are R's to handle
    X = check_array(X, dtype=None, ensure_all_finite=False, ensure_min_features=0)
    if X.shape[1] != len(columns):
        raise ValueError(
            f"X must have {len(columns)} columns, {columns}, but has shape {X.shape}"
        )
    data = {}
    for name, values in zip(columns, X.T):
        holds_text = any(isinstance(value, str) for value in values)
        if values.dtype == object and holds_text:
            values = values.tolist()
        elif values.dtype == object:
            try:
                values = values.astype(float)
            except (TypeError, ValueError):
                values = values.tolist()
        data[name] = values
    return pl.DataFrame(data)
