import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import ClassifierTags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_array, check_is_fitted
from ..tidystats.lme4 import findbars, formula_variables
from ..tidystats.multimodel import coef
from ..tidystats.stats import lib_base, lib_stats
from .lm import lm
from .glm import glm
from .lmer import lmer
from .glmer import glmer

MODEL_CLASSES = {"lm": lm, "glm": glm, "lmer": lmer, "glmer": glmer}

# Families for which skmer is a classifier: R predicts the probability of the second class
BINOMIAL_FAMILIES = ("binomial", "quasibinomial")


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

    **Binomial models.** With ``family="binomial"`` or ``"quasibinomial"``, ``skmer`` is a
    scikit-learn classifier (``is_classifier()`` is True). The response must have two classes,
    ``classes_``, taken from the response R fits: 0 and 1, ``False`` and ``True``, or the two
    levels of a factor such as ``factor(y)``. ``.predict_proba()`` gives R's probability of each
    class, ``.predict()`` the label of the more probable class, and ``.score()`` the accuracy.
    Scorers such as ``"accuracy"``, ``"roc_auc"``, ``"neg_log_loss"`` and ``"neg_brier_score"``
    work, and an integer ``cv`` in ``cross_val_score()`` and ``GridSearchCV`` makes stratified
    folds. For other families ``skmer`` is a regressor: ``.predict()`` gives R's predictions on
    the response scale and ``.score()`` R².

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
        classes_ (ndarray): the two classes of the response in the order R models them, R predicting the probability of the second: ``[0, 1]`` for a numeric response, ``[False, True]`` for a logical one, the two levels of a factor such as ``factor(y)``; binomial families only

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
            ValueError: if ``model_class`` is not a model class, does not match the formula's random effects, or is ``lm`` or ``lmer`` with a ``family`` or ``link``; if the formula's left-hand side has more than one variable; if ``y`` is None, ``X`` lacks columns or its rows do not match ``y``; or, for a binomial family, if the response R fitted does not have two classes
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
        if self.family in BINOMIAL_FAMILIES:
            self.classes_ = _response_classes(self.model_.r_model, self.formula)
        return self

    def __sklearn_tags__(self):
        """scikit-learn's tags: a classifier for binomial families, a regressor otherwise"""
        tags = super().__sklearn_tags__()
        if self.family in BINOMIAL_FAMILIES:
            tags.estimator_type = "classifier"
            tags.classifier_tags = ClassifierTags()
            tags.regressor_tags = None
        return tags

    @property
    def coef_rfx_(self):
        """Alias of ``coef_varying_``"""
        return self.coef_varying_

    def predict(self, X):
        """Predict the response for the rows of ``X``.

        For a binomial family, the label of the more probable class: ``classes_[1]`` where its probability from ``.predict_proba()`` is above 0.5, otherwise ``classes_[0]``, as scikit-learn's ``LogisticRegression`` does. For other families, ``model_.predict()``, on the response scale for ``glm`` and ``glmer``. For mixed models, ``X`` without the columns used only in random-effect terms gives fixed-effects-only predictions; see the class docstring.

        Args:
            X (array-like): polars or pandas DataFrame, numpy array or list

        Returns:
            ndarray: one prediction per row of ``X``; for a binomial family, with the dtype of ``classes_``

        Raises:
            ValueError: if ``X`` lacks columns, or, for a binomial family, if a row has a missing predictor, which gives it no probability
        """
        check_is_fitted(self)
        if self.family not in BINOMIAL_FAMILIES:
            return self._predict_response(X)
        probability = self._predict_response(X)
        missing = np.isnan(probability).sum()
        if missing:
            raise ValueError(
                f"{missing} rows of X have missing predictors, so R gives them no probability and "
                "they have no label; drop or impute them, or use predict_proba(), which gives them NaN"
            )
        return self.classes_[(probability > 0.5).astype(int)]

    def score(self, X, y, sample_weight=None):
        """Accuracy of ``.predict(X)`` for a binomial family, R² otherwise, as scikit-learn's classifiers and regressors score.

        Args:
            X (array-like): polars or pandas DataFrame, numpy array or list
            y (array-like): values of the response, one per row of ``X``
            sample_weight (array-like, optional): weight of each row. Defaults to None

        Returns:
            float: ``sklearn.metrics.accuracy_score()`` for a binomial family, ``sklearn.metrics.r2_score()`` otherwise
        """
        if self.family in BINOMIAL_FAMILIES:
            return accuracy_score(y, self.predict(X), sample_weight=sample_weight)
        return r2_score(y, self.predict(X), sample_weight=sample_weight)

    def _predict_response(self, X):
        """R's predictions on the response scale: ``model_.predict()``, with random effects when ``X`` has their columns"""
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

    def _check_binomial(self):
        """``available_if`` check for ``predict_proba``: the family must be binomial"""
        if self.family not in BINOMIAL_FAMILIES:
            raise AttributeError(
                f"predict_proba needs family='binomial' or 'quasibinomial', but family is {self.family!r}"
            )
        return True

    @available_if(_check_binomial)
    def predict_proba(self, X):
        """Predicted probability of each class of ``classes_`` for the rows of ``X``.

        Column 1 is R's `predict(type = "response") <https://www.rdocumentation.org/packages/stats/topics/predict.glm>`_, the probability of ``classes_[1]``, and column 0 is one minus it. Rows with a missing predictor are ``NaN`` in both columns. Mixed models use the random effects as ``.predict()`` does. Exists only for ``family="binomial"`` or ``"quasibinomial"``.

        Args:
            X (array-like): polars or pandas DataFrame, numpy array or list

        Returns:
            ndarray: shape ``(n_samples, 2)``, one row per row of ``X``

        Raises:
            ValueError: if ``X`` lacks columns
        """
        probability = self._predict_response(X)
        return np.column_stack([1 - probability, probability])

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


def _response_classes(r_model, formula):
    """The two classes of a binomial model's response in R's order.

    Reads the response R fitted, ``model.response(model.frame(model))``. R's binomial family
    models the probability of 1 for a numeric response, of ``TRUE`` for a logical one and of
    every level but the first for a factor. Raises a ``ValueError`` unless a factor has two
    levels or the values are 0 and 1 (``FALSE`` and ``TRUE``).
    """
    response = lib_stats.model_response(lib_stats.model_frame(r_model))
    name = formula.split("~")[0].strip()
    if lib_base.is_factor(response)[0]:
        levels = list(lib_base.levels(response))
        if len(levels) != 2:
            raise ValueError(
                f"a binomial skmer needs a response with two classes, but R's response {name} "
                f"is a factor with {len(levels)} levels: {levels}"
            )
        return np.array(levels)

    values = np.unique(np.asarray(response))
    if lib_base.is_logical(response)[0]:
        values = values.astype(bool)
    if len(values) != 2 or not np.isin(values, [0, 1]).all():
        shown = values.tolist() if len(values) <= 5 else f"{values[:5].tolist()}, ..."
        message = (
            f"a binomial skmer needs a response with two classes, 0 and 1, but R's response "
            f"{name} has {len(values)} distinct value{'s' if len(values) != 1 else ''}: {shown}"
        )
        if not np.isin(values, [0, 1]).all():
            message += "; pymer4's glm fits proportions with weights"
        raise ValueError(message)
    return values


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
