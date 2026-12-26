# `pymer4.models.skmer`

## Scikit-learn compatible estimators

`skmer()` wraps a pymer4 model in the `scikit-learn` estimator API, so it works with pipelines, cross-validation and grid searches. Create it with a formula, then call `.fit(X, y)` and `.predict(X)`; with a binomial family it is a classifier with `.predict_proba(X)`. With the default `model_class="auto"`, `.fit()` picks `lm`, `glm`, `lmer` or `glmer` from the formula and `family`, fits it, and stores the fitted model in `.model_`.

`X` holds the variables of the formula's right-hand side, grouping variables included; `y` holds the response. A polars or pandas DataFrame is matched by column name and can have other columns. A numpy array or list is matched by position: it must have exactly those columns, in the order they first appear in the formula. For `"y ~ x * z + (x | g)"` they are `x`, `z` and `g`.

```{note}
For mixed models, `.predict()` uses the random effects when `X` has every column `.fit()` used, and predicts from the fixed effects alone when `X` has none of the columns of the random-effect terms: the grouping columns and the variables that appear only in those terms, such as a slope that is not also a fixed effect. Giving only some of them raises an error; for `"y ~ x + (z | g)"`, `X` has `x`, `z` and `g`, or only `x`. Groups not seen during `.fit()` get fixed-effects-only predictions.
```

### Linear Models

```python
from pymer4 import load_dataset
from pymer4.models import skmer
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# Prepare data sklearn style
penguins = load_dataset('penguins')
penguins = penguins.drop_nulls()

# Features, in the order the formula names them
X = penguins[["bill_length_mm", "bill_depth_mm", "body_mass_g"]].to_numpy()

# Labels
y = penguins["flipper_length_mm"].to_numpy()

# Split up
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Linear Regression initialized with a formula
ols = skmer("flipper_length_mm ~ bill_length_mm + bill_depth_mm + body_mass_g")

# Fit & predict
ols.fit(X_train, y_train)
preds = ols.predict(X_test)

# Evaluate
r2_score(y_test, preds)

```

### Logistic regression

With `family="binomial"` (or `"quasibinomial"`) `skmer` is a scikit-learn classifier. `y` must hold two classes, and the response must be `y` itself or `factor(y)`: 0 and 1 or `False` and `True` work as they are, and a polars Enum or Categorical or a pandas categorical is already a factor, but text and other pairs of values, such as 1 and 2, need `factor(y)`. A response that changes `y`, such as `I(y > 1)`, makes `.fit()` raise an error, because its classes are not values of `y`. `.classes_` holds `y`'s two values, with `y`'s type, sorted as scikit-learn expects. R models the probability of one of them: 1, `True`, or the second level of a factor, e.g. `"no"` for an Enum with levels `["yes", "no"]`. `.coef_` and `.intercept_` are R's, on the log-odds of that class, while `.predict_proba()` has one column per class of `.classes_`, in that order, each holding R's probability of its class. `.predict()` gives the label of the more probable class and `.score()` the accuracy, so scorers such as `"accuracy"`, `"roc_auc"` and `"neg_log_loss"` and `CalibratedClassifierCV` work, and an integer `cv` gives stratified folds. `.predict()` raises an error for rows with a missing predictor, which have no probability; `.predict_proba()` gives them `NaN`. A grid search over `family` that includes a binomial family compares accuracy with R², because the default score depends on the family. For three or more classes, scikit-learn's `OneVsRestClassifier(skmer(..., family="binomial"))` fits one logistic regression per class against the rest; it is not a multinomial model.

```python
from pymer4 import load_dataset
from pymer4.models import skmer
from sklearn.model_selection import cross_val_score

titanic = load_dataset("titanic_train").drop_nulls(["Survived", "Sex", "Age"])

logit = skmer("Survived ~ Sex + Age", family="binomial")
logit.fit(titanic, titanic["Survived"])
logit.classes_                   # [0, 1], Survived's values, sorted: R models the probability of 1
logit.predict_proba(titanic)     # column 1 is R's predict(type = "response")
logit.predict(titanic)           # 1 where that probability is above 0.5

cross_val_score(logit, titanic, titanic["Survived"], scoring="roc_auc")
```

### Multi-level models

```python
from pymer4 import load_dataset
from pymer4.models import skmer
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

# Prepare data sklearn style
penguins = load_dataset('penguins')
penguins = penguins.drop_nulls()

lmm = skmer("flipper_length_mm ~ bill_length_mm + (bill_length_mm | species)")

# A DataFrame is matched by column name and can have other columns
lmm.fit(penguins, penguins["flipper_length_mm"])
lmm.coef_varying_                              # each species' intercept and slope
lmm.predict(penguins.select("bill_length_mm"))  # fixed effects only

# An array holds the formula's variables in order: bill_length_mm, then species
X = penguins[["bill_length_mm", "species"]].to_numpy()
y = penguins["flipper_length_mm"].to_numpy()

# This is for the cross-validator to know how to split up the data
groups = penguins['species'].to_numpy()

# Out-of-sample r2 per species; each held-out species is a new group, so its
# predictions use the fixed effects only
scores = cross_val_score(lmm, X, y, cv=LeaveOneGroupOut(), groups=groups)
```


## API

```{eval-rst}
.. autoclass:: pymer4.models.skmer.skmer
   :members:
   :inherited-members: BaseEstimator, RegressorMixin
   :exclude-members: get_params, set_params, set_score_request, coef_rfx_
```
