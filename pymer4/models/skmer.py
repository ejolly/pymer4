import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import ClassifierTags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_array, check_is_fitted
from rpy2.rinterface_lib.embedded import RRuntimeError
from ..tidystats.base import as_character
from ..tidystats.lme4 import findbars, formula_variables
from ..tidystats.multimodel import coef
from ..tidystats.stats import model_response, used_rows
from .lm import lm
from .glm import glm
from .lmer import lmer
from .glmer import glmer

MODEL_CLASSES = {"lm": lm, "glm": glm, "lmer": lmer, "glmer": glmer}

# Families for which skmer is a classifier: R predicts the probability of the second class
BINOMIAL_FAMILIES = ("binomial", "quasibinomial")

# R's binomial family refuses a response that is not a factor and holds values other
# than 0 and 1, such as 1 and 2, or text such as "yes" and "no"
NOT_ZERO_ONE = "y values must be 0 <= y <= 1"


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
    ``.fit()``, and predicts from the fixed effects alone when ``X`` has none of the columns of
    the random-effect terms: the grouping columns and the variables that appear only in those
    terms, such as a slope that is not also a fixed effect. Giving only some of them raises a
    ``ValueError``; for ``"y ~ x + (z | g)"``, ``X`` has ``x``, ``z`` and ``g``, or only ``x``.
    Groups not seen during ``.fit()`` get fixed-effects-only predictions.

    **Binomial models.** With ``family="binomial"`` or ``"quasibinomial"``, ``skmer`` is a
    scikit-learn classifier (``is_classifier()`` is True). ``y`` must hold two classes, and the
    response must be ``y`` itself or ``factor(y)``: 0 and 1 or ``False`` and ``True`` work as
    they are, and a polars Enum or Categorical or a pandas categorical is already a factor, but
    text and other pairs of values, such as 1 and 2, need ``factor(y)``. A response that
    changes ``y``, such as ``I(y > 1)``, makes ``.fit()`` raise a ``ValueError``, because its
    classes are not values of ``y``. ``classes_`` holds ``y``'s two values, with ``y``'s type,
    sorted as scikit-learn expects. R models the probability of one of them: 1, ``True``, or
    the second level of a factor, e.g. ``"no"`` for an Enum with levels ``["yes", "no"]``.
    ``coef_`` and ``intercept_`` are R's, on the log-odds of that class, while
    ``.predict_proba()`` has one column per class of ``classes_``, in that order, each holding
    R's probability of its class. ``.predict()`` gives the label of the more probable class and
    ``.score()`` the accuracy. Scorers such as ``"accuracy"``, ``"roc_auc"`` and
    ``"neg_log_loss"`` and ``CalibratedClassifierCV`` work, and an integer ``cv`` in
    ``cross_val_score()`` and ``GridSearchCV`` makes stratified folds. For other families
    ``skmer`` is a regressor: ``.predict()`` gives R's predictions on the response scale and
    ``.score()`` R².

    Args:
        formula (str): R model formula, e.g. ``"y ~ x1 + x2"`` or ``"y ~ x + (x | g)"``
        model_class (str, optional): ``"lm"``, ``"glm"``, ``"lmer"``, ``"glmer"`` or ``"auto"``. ``"auto"`` picks a mixed model (``lmer``, ``glmer``) when the formula has random-effect terms, found with `reformulas::findbars() <https://search.r-project.org/CRAN/refmans/reformulas/html/formfuns.html>`_, and a generalized model (``glm``, ``glmer``) when ``family`` is given. The class is picked by each ``.fit()``, so ``set_params()`` and grid searches can change it. A named class must agree with the formula and ``family``: ``.fit()`` raises a ``ValueError`` for ``lm`` or ``glm`` with random-effect terms, ``lmer`` or ``glmer`` without them, and ``lm`` or ``lmer`` with a ``family`` or ``link``. Defaults to "auto"
        family (str, optional): distribution family for ``glm`` and ``glmer``, e.g. ``"binomial"``. Defaults to None
        link (str, optional): link function for ``glm`` and ``glmer``; None uses the family's default. Defaults to None
        verbose (bool, optional): whether ``.fit()`` prints R's messages and warnings from fitting, e.g. convergence warnings. Defaults to True

    Attributes:
        model_: the fitted pymer4 model (``lm``, ``glm``, ``lmer`` or ``glmer``), with all its tables and methods, e.g. ``model_.summary()``
        intercept_ (float): the intercept, R's ``(Intercept)`` coefficient; 0.0 for a formula without one
        coef_ (ndarray): the other coefficients, one per column of the design matrix: R's ``coef()`` for ``lm`` and ``glm``, the fixed effects (``lme4::fixef()``) for mixed models. For a binomial family they are on the log-odds of the class R models, which can be ``classes_[0]``; see above
        feature_names_ (list): R's name for each coefficient in ``coef_``, e.g. ``speciesGentoo``
        n_features_in_ (int): number of columns of the design matrix, not counting the intercept; a factor with three levels gives two
        coef_varying_ (DataFrame): each group's coefficients, intercept included, R's ``coef()``; mixed models only
        coef_rfx_ (DataFrame): alias of ``coef_varying_``
        classes_ (ndarray): ``y``'s two classes, with ``y``'s type, sorted; binomial families only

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
            y (array-like): values of the response, one per row of ``X``; a polars or pandas Series keeps its type, so an Enum or categorical is a factor with its levels in their order
            **kwargs: passed to the pymer4 model's constructor, e.g. ``REML``, or ``weights`` as an array or as the name of a column of ``X``, which must then be a DataFrame

        Returns:
            self: the fitted estimator. A fit that raises leaves the estimator as it was before

        Raises:
            ValueError: if ``model_class`` is not a model class, does not match the formula's random effects, or is ``lm`` or ``lmer`` with a ``family`` or ``link``; if the formula's left-hand side has more than one variable; if ``y`` is None, ``X`` lacks columns or its rows do not match ``y``; if ``weights`` names a column ``X`` lacks; or, for a binomial family, if R refuses the response because it is not 0 and 1 or a factor (e.g. 1 and 2, or text, without ``factor()``), if the response R fitted does not have two classes, or if its classes are not values of ``y``, as for ``I(y > 1)``
        """
        # Everything is built in local variables and assigned at the end, so a fit
        # that raises leaves the estimator as it was before
        if y is None:
            raise ValueError("skmer requires y to be passed, but the target y is None")
        model_class = self._resolve_model_class()
        binomial = self.family in BINOMIAL_FAMILIES
        variables = formula_variables(self.formula)
        response = variables["response"]
        if len(response) != 1:
            raise ValueError(
                f"skmer needs a response that is one variable, but the left-hand side of {self.formula!r} has {response}"
            )
        x_columns = variables["predictors"]
        if "." in x_columns:
            raise ValueError(
                f"skmer does not support '.' in a formula; name the predictors in {self.formula!r}"
            )

        weights = kwargs.get("weights")
        fit_columns = x_columns
        if isinstance(weights, str):
            if not isinstance(X, (pl.DataFrame, pd.DataFrame)):
                raise ValueError(
                    f"weights={weights!r} names a column, so X must be a polars or pandas DataFrame with it; or pass the weights as an array"
                )
            if weights not in X.columns:
                raise ValueError(f"weights={weights!r} is not a column of X")
            if weights not in x_columns:
                fit_columns = [*x_columns, weights]
        data = _make_frame(X, fit_columns)
        y_series = _response_series(y, response[0])
        if len(y_series) != data.height:
            raise ValueError(
                f"X has {data.height} rows but y has {len(y_series)} values"
            )
        data = data.with_columns(y_series)

        if model_class in (glm, glmer):
            if self.family is not None:
                kwargs["family"] = self.family
            if self.link is not None:
                kwargs["link"] = self.link
        model = model_class(self.formula, data=data, **kwargs)
        # The left-hand side as written, e.g. factor(y), for messages
        lhs = self.formula.split("~")[0].strip()
        try:
            model.fit(verbose=self.verbose)
        except RRuntimeError as error:
            if binomial and NOT_ZERO_ONE in str(error):
                raise ValueError(
                    f"R's binomial family needs a response of 0 and 1, FALSE and TRUE, or a factor, "
                    f"but {lhs} holds other values; wrap the response in factor(), e.g. "
                    f"'factor({response[0]}) ~ ...', or pass y as 0 and 1 (R: {str(error).strip()})"
                ) from error
            raise
        if binomial:
            # R models the probability of its second class; scikit-learn wants the
            # classes sorted, so the estimator keeps which of them R models
            r_classes = _response_classes(model, lhs, y, y_series)
            classes = np.unique(r_classes)
            modeled_column = int(np.flatnonzero(classes == r_classes[1])[0])

        # One row per column of the design matrix: R's coef(), or lme4::fixef()
        estimates = model.result_fit.select("term", "estimate")
        is_intercept = pl.col("term") == "(Intercept)"
        intercept = estimates.filter(is_intercept)["estimate"]
        mixed = model_class in (lmer, glmer)
        coef_varying = coef(model.r_model) if mixed else None

        self.model_ = model
        self._x_columns = x_columns
        self._fixed_x_columns = variables["fixed"]
        # The columns of the random-effect terms: grouping variables, and variables
        # used only in those terms, such as a slope that is not a fixed effect
        self._rfx_columns = [
            v
            for v in x_columns
            if v in variables["grouping"] or v not in variables["fixed"]
        ]
        self.intercept_ = intercept[0] if len(intercept) else 0.0
        self.coef_ = estimates.filter(~is_intercept)["estimate"].to_numpy()
        self.feature_names_ = estimates.filter(~is_intercept)["term"].to_list()
        self.n_features_in_ = len(self.coef_)
        # Attributes of the previous fit that do not apply to this one are removed
        if mixed:
            self.coef_varying_ = coef_varying
        elif hasattr(self, "coef_varying_"):
            del self.coef_varying_
        if binomial:
            self.classes_ = classes
            self._modeled_column = modeled_column
        elif hasattr(self, "classes_"):
            del self.classes_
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

        For a binomial family, the label of the more probable class: the class R models where R's probability of it is above 0.5, otherwise the other class. For other families, ``model_.predict()``, on the response scale for ``glm`` and ``glmer``. For mixed models, ``X`` without the columns used only in random-effect terms gives fixed-effects-only predictions; see the class docstring.

        Args:
            X (array-like): polars or pandas DataFrame, numpy array or list

        Returns:
            ndarray: one prediction per row of ``X``; for a binomial family, with the dtype of ``classes_``

        Raises:
            ValueError: if ``X`` lacks columns or has only some of the columns of the random-effect terms, or, for a binomial family, if a row has a missing predictor, which gives it no probability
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
        other_column = 1 - self._modeled_column
        return self.classes_[
            np.where(probability > 0.5, self._modeled_column, other_column)
        ]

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
        if not use_rfx and isinstance(X, (pl.DataFrame, pd.DataFrame)):
            given = [c for c in self._rfx_columns if c in X.columns]
            missing = [c for c in self._rfx_columns if c not in X.columns]
            if given and missing:
                raise ValueError(
                    f"X has the random-effect columns {given} but not {missing}; give all of "
                    f"{self._rfx_columns} (grouping columns and variables used only in "
                    "random-effect terms) for predictions with each group's random effects, "
                    "or none of them for fixed-effects-only predictions"
                )
        if not isinstance(X, (pl.DataFrame, pd.DataFrame)) and not use_rfx:
            n_columns = np.shape(X)[1]
            if n_columns != len(self._fixed_x_columns):
                raise ValueError(
                    f"X must have {len(self._x_columns)} columns, {self._x_columns}, for "
                    f"predictions with each group's random effects, or "
                    f"{len(self._fixed_x_columns)}, {self._fixed_x_columns}, for "
                    f"fixed-effects-only predictions, but has {n_columns}"
                )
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

        The column of the class R models (1, ``True``, or the second level of a factor) is R's `predict(type = "response") <https://www.rdocumentation.org/packages/stats/topics/predict.glm>`_, and the other column is one minus it. Columns follow ``classes_``. Rows with a missing predictor are ``NaN`` in both columns. Mixed models use the random effects as ``.predict()`` does. Exists only for ``family="binomial"`` or ``"quasibinomial"``.

        Args:
            X (array-like): polars or pandas DataFrame, numpy array or list

        Returns:
            ndarray: shape ``(n_samples, 2)``, one row per row of ``X``

        Raises:
            ValueError: if ``X`` lacks columns or has only some of the columns of the random-effect terms
        """
        probability = self._predict_response(X)
        if self._modeled_column == 1:
            return np.column_stack([1 - probability, probability])
        return np.column_stack([probability, 1 - probability])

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


def _response_series(y, name):
    """``y`` as a polars Series named ``name``.

    A polars or pandas Series keeps its type, so an Enum or categorical reaches R as a
    factor, as a column of a pymer4 model's data does. A pandas categorical becomes an
    Enum of its categories' text, in the categories' order, whatever their type: polars
    would make a Categorical, whose levels are in order of appearance, from text
    categories, and a numeric column, which R does not treat as a factor, from numbers.
    Arrays and lists are flattened, so a single-column 2-D array works.
    """
    if isinstance(y, pd.Series) and isinstance(y.dtype, pd.CategoricalDtype):
        levels = [str(category) for category in y.cat.categories]
        # Code -1 is a missing value
        values = [levels[code] if code >= 0 else None for code in y.cat.codes]
        return pl.Series(name, values, dtype=pl.Enum(levels))
    if isinstance(y, pd.Series):
        y = pl.from_pandas(y)
    if isinstance(y, pl.Series):
        return y.alias(name)
    return pl.Series(name, np.ravel(np.asarray(y)))


def _y_values(y, positions):
    """The values of ``y`` at ``positions``, as an array of ``y``'s own type"""
    if isinstance(y, pd.Series):
        return y.iloc[positions].to_numpy()
    if isinstance(y, pl.Series):
        return y.gather(positions).to_numpy()
    return np.ravel(np.asarray(y))[positions]


def _r_class_labels(response, name):
    """R's text for the two classes of a binomial response, in the order R models them.

    ``response`` is the table :func:`~pymer4.tidystats.stats.model_response` returns.
    R's binomial family models the probability of 1 for a numeric response, of ``TRUE``
    for a logical one and of every level but the first for a factor. Raises a
    ``ValueError`` unless a factor has two levels or the values are 0 and 1 (``FALSE``
    and ``TRUE``).
    """
    if response.columns != ["response"]:
        raise ValueError(
            f"a binomial skmer needs a response with two classes, but R's response {name} "
            f"is a matrix with {response.width} columns; pymer4's glm fits counts of "
            f"successes and failures"
        )
    response = response["response"]
    if isinstance(response.dtype, pl.Enum):
        levels = response.dtype.categories.to_list()
        if len(levels) != 2:
            raise ValueError(
                f"a binomial skmer needs a response with two classes, but R's response {name} "
                f"is a factor with {len(levels)} level{'s' if len(levels) != 1 else ''}: {levels}"
            )
        return levels

    values = response.unique().sort().to_numpy()
    if len(values) != 2 or not np.isin(values, [0, 1]).all():
        shown = values.tolist() if len(values) <= 5 else f"{values[:5].tolist()}, ..."
        message = (
            f"a binomial skmer needs a response with two classes, 0 and 1, but R's response "
            f"{name} has {len(values)} distinct value{'s' if len(values) != 1 else ''}: {shown}"
        )
        if not np.isin(values, [0, 1]).all():
            message += "; pymer4's glm fits proportions with weights"
        raise ValueError(message)
    return ["FALSE", "TRUE"] if response.dtype == pl.Boolean else ["0", "1"]


def _response_classes(model, name, y, y_series):
    """The two classes of a binomial model's response, as values of ``y``, in R's order.

    ``name`` is the formula's left-hand side as written, e.g. ``factor(y)``, for messages.
    Reads the response R fitted (:func:`~pymer4.tidystats.stats.model_response`) and
    compares R's text for it with R's text for ``y``
    (:func:`~pymer4.tidystats.base.as_character`), row by row over the rows R kept
    (:func:`~pymer4.tidystats.stats.used_rows`): R drops rows with missing values. When
    they agree, as for ``y`` itself or ``factor(y)``, the classes are ``y``'s values for
    R's two classes, in R's order, with ``y``'s type. Raises a ``ValueError`` when they
    do not, as for ``I(y > 1)``, whose classes are not values of ``y``.
    """
    response = model_response(model.r_model)
    labels = _r_class_labels(response, name)
    response = response["response"]
    if isinstance(response.dtype, pl.Enum):
        response_text = response.cast(pl.String).to_list()
    else:
        # The values are 0 and 1, or FALSE and TRUE, which R writes as the labels
        response_text = [labels[int(value)] for value in response]

    y_text = as_character(y_series)
    kept = used_rows(model.r_model, model.data)
    agrees = len(response_text) == len(kept) and all(
        y_text[row] == text for row, text in zip(kept, response_text)
    )
    positions = [y_text.index(label) for label in labels if label in y_text]
    if not agrees or len(positions) != 2:
        y_classes = list(dict.fromkeys(y_text[row] for row in kept))
        shown = y_classes if len(y_classes) <= 5 else [*y_classes[:5], "..."]
        raise ValueError(
            f"the response {name} does not hold y's classes: R's classes are {labels}, "
            f"and y's values are {shown}. A binomial skmer predicts y's own classes, so y "
            f"must already hold the two classes, and the response be y itself or factor(y)"
        )
    return _y_values(y, positions)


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
        # With no columns to select, e.g. for "y ~ 1", only X's number of rows is kept
        return X.select(columns) if columns else pl.DataFrame(height=X.height)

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
