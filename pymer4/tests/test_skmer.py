import numpy as np
import polars as pl
from pymer4.models import skmer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut
from pymer4 import load_dataset
from scipy.stats import pearsonr

penguins = load_dataset("penguins")
sleep = load_dataset("sleep")
mtcars = load_dataset("mtcars")
titanic = load_dataset("titanic")
corr = lambda x, y: pearsonr(x, y)[0]


def test_skmer_lm(penguins):
    # Initialize just with formula
    # default model class is lm()
    ols = skmer("flipper_length_mm ~ bill_length_mm + bill_depth_mm + body_mass_g")
    # We expect many tests to fail because the model X shape is parameterized by its formula
    # results = check_estimator(ols, on_fail=None)

    # Prepare data sklearn style
    penguins = penguins.drop_nulls()
    X = penguins[["bill_length_mm", "bill_depth_mm", "body_mass_g"]].to_numpy()
    y = penguins["flipper_length_mm"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Test fit
    ols.fit(X_train, y_train)
    assert hasattr(ols, "coef_")
    assert ols.coef_.shape[0] == 3  # 3 features; the intercept is intercept_
    assert hasattr(ols, "intercept_")
    assert hasattr(ols, "n_features_in_")
    assert ols.n_features_in_ == 3

    # Test predict
    y_pred_train = ols.predict(X_train)
    y_pred_test = ols.predict(X_test)
    score_train = r2_score(y_train, y_pred_train)
    score_test = r2_score(y_test, y_pred_test)
    assert isinstance(y_pred_train, np.ndarray)
    assert isinstance(y_pred_test, np.ndarray)
    # Both scores should be reasonable (model is fitting well)
    assert score_train > 0.7
    assert score_test > 0.7

    # Test get_params
    params = ols.get_params()
    assert (
        params["formula"]
        == "flipper_length_mm ~ bill_length_mm + bill_depth_mm + body_mass_g"
    )
    assert params["model_class"] == "auto"

    # Test set_params
    ols.set_params(formula="flipper_length_mm ~ bill_length_mm + bill_depth_mm")
    assert ols.formula == "flipper_length_mm ~ bill_length_mm + bill_depth_mm"

    # Categorical features encoded as treatment contrasts
    # in R, so we don't need to use sklearn's OneHotEncoder
    ols = skmer("flipper_length_mm ~ species")

    # Prepare data sklearn style
    X = penguins[["species"]].to_numpy()
    y = penguins["flipper_length_mm"].to_numpy()
    mask = ~np.isnan(y)
    X = X[mask]
    y = y[mask]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Test fit
    ols.fit(X_train, y_train)


def test_skmer_lmer(sleep):
    # LMM
    lmm = skmer(
        "Reaction ~ Days + (Days | Subject)",
        model_class="lmer",
    )

    # Prepare data
    sleep = sleep.drop_nulls()
    X = sleep[["Days"]].to_numpy()
    y = sleep["Reaction"].to_numpy()
    group = sleep["Subject"].to_numpy()

    # For mixed models, append group as last column of X
    X_with_group = np.column_stack([X, group])

    lmm.fit(X_with_group, y)
    assert len(lmm.coef_) == 1

    # RFX coef_
    assert isinstance(lmm.coef_rfx_, pl.DataFrame)
    assert lmm.coef_rfx_.shape == (18, 3)
    assert lmm.n_features_in_ == 1

    # Predict with/without random effects
    y_fixed = lmm.predict(X)
    y_rfx = lmm.predict(X_with_group)
    assert not np.allclose(y_fixed, y_rfx)
    score = r2_score(y, y_fixed)
    assert 0 <= score <= 1
    score_rfx = r2_score(y, y_rfx)
    assert score_rfx > score


def test_skmer_glm(titanic):
    # Create binary outcome for GLM testing
    glm = skmer(
        "survived ~ sex + pclass + age + fare", model_class="glm", family="binomial"
    )

    # Prepare data
    titanic = titanic.drop_nulls()
    X = titanic[["sex", "pclass", "age", "fare"]].to_numpy()
    y = titanic["survived"].to_numpy()

    glm.fit(X, y)

    # Predictions should be probabilities between 0 and 1
    y_pred = glm.predict(X[:10])
    assert y_pred.shape[0] == 10
    assert np.all((y_pred >= 0) & (y_pred <= 1))


def test_skmer_sklearn_integration(penguins, mtcars, sleep):
    # Prepare data
    penguins = penguins.drop_nulls()
    X = penguins[["bill_length_mm", "bill_depth_mm", "body_mass_g"]].to_numpy()
    y = penguins["flipper_length_mm"].to_numpy()

    # Test in sklearn pipeline
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                skmer(
                    "flipper_length_mm ~ bill_length_mm + bill_depth_mm + body_mass_g"
                ),
            ),
        ]
    )

    pipeline.fit(X, y)
    y_pred = pipeline.predict(X[:10])
    assert y_pred.shape[0] == 10

    # Test cross-validation
    mtcars = mtcars.drop_nulls()
    X = mtcars[["disp", "hp"]].to_numpy()
    y = mtcars["mpg"].to_numpy()

    scores = cross_val_score(
        skmer("mpg ~ disp + hp"),
        X,
        y,
        cv=5,
        scoring="r2",
    )
    linreg_scores = cross_val_score(
        LinearRegression(),
        X,
        y,
        cv=5,
        scoring="r2",
    )
    assert np.allclose(scores, linreg_scores)
    assert len(scores) == 5

    # cross_validation with lmer
    sleep = sleep.drop_nulls()
    X = sleep[["Days"]].to_numpy()
    y = sleep["Reaction"].to_numpy()
    group = sleep["Subject"].to_numpy()

    # For cross-validation with mixed models, append group as last column of X
    X_with_group = np.column_stack([X, group])

    # Test cross-validation with mixed models works
    lmm_is_scores = cross_val_score(
        skmer("Reaction ~ Days + (Days | Subject)"),
        X_with_group,
        y,
        groups=group,  # Still needed for GroupKFold splitting
        cv=LeaveOneGroupOut(),
        scoring="r2",
    )
    assert len(lmm_is_scores) == len(np.unique(group))
    scores = np.maximum(lmm_is_scores, 0)
    assert scores.mean() > 0.2


def test_skmer_predict_unseen_string_groups():
    """Groups not seen during fit get fixed-effects-only predictions, while groups
    seen during fit keep their random effects, including in the same call."""
    from pymer4.models import lmer

    data = penguins.drop_nulls()
    seen = data.filter(pl.col("species") != "Gentoo")
    unseen = data.filter(pl.col("species") == "Gentoo")
    formula = "flipper_length_mm ~ bill_length_mm + (bill_length_mm | species)"
    columns = ["bill_length_mm", "species"]

    model = skmer(formula).fit(
        seen[columns].to_numpy(), seen["flipper_length_mm"].to_numpy()
    )
    mixed = pl.concat([seen.head(5), unseen.head(5)])
    predictions = model.predict(mixed[columns].to_numpy())

    reference = lmer(formula, data=seen)
    reference.fit()
    with_rfx = reference.predict(seen.head(5))
    fixed_only = reference.predict(unseen.head(5), use_rfx=False)
    assert np.allclose(predictions, np.concatenate([with_rfx, fixed_only]))

    # Leave-one-species-out cross-validation predicts a new species every fold
    scores = cross_val_score(
        skmer(formula),
        data[columns].to_numpy(),
        data["flipper_length_mm"].to_numpy(),
        groups=data["species"].to_numpy(),
        cv=LeaveOneGroupOut(),
        error_score="raise",
    )
    assert np.isfinite(scores).all()


def test_skmer_cross_val_pandas(mtcars):
    from sklearn.model_selection import KFold, cross_val_predict

    X = mtcars.select("wt", "hp")
    y = mtcars["mpg"].to_numpy()
    folds = KFold(5, shuffle=True, random_state=0)
    predicted = cross_val_predict(skmer("mpg ~ wt + hp"), X.to_pandas(), y, cv=folds)
    expected = cross_val_predict(skmer("mpg ~ wt + hp"), X.to_numpy(), y, cv=folds)
    assert np.allclose(predicted, expected)


def _r_coefs(code, data):
    """R's coefficient vector of ``code`` run on ``d``"""
    import rpy2.robjects as ro
    from pymer4.tidystats.bridge import polars2R

    return np.asarray(ro.r(f"function(d) {code}")(polars2R(data)))


def test_skmer_coef_matches_r(sleep):
    X, y = sleep[["Days"]].to_numpy(), sleep["Reaction"].to_numpy()
    ols = skmer("Reaction ~ Days").fit(X, y)
    expected = _r_coefs("coef(lm(Reaction ~ Days, d))", sleep)
    np.testing.assert_allclose([ols.intercept_, *ols.coef_], expected)

    X_with_group = np.column_stack([X, sleep["Subject"].to_numpy()])
    lmm = skmer("Reaction ~ Days + (Days | Subject)").fit(X_with_group, y)
    expected = _r_coefs(
        "lme4::fixef(lme4::lmer(Reaction ~ Days + (Days | Subject), d))", sleep
    )
    np.testing.assert_allclose([lmm.intercept_, *lmm.coef_], expected)


def test_skmer_set_params_repicks_class(sleep):
    from pymer4.models import lmer

    X = np.column_stack([sleep["Days"].to_numpy(), sleep["Subject"].to_numpy()])
    model = skmer("Reaction ~ Days").set_params(
        formula="Reaction ~ Days + (1 | Subject)"
    )
    model.fit(X, sleep["Reaction"].to_numpy())
    assert isinstance(model.model_, lmer)
    expected = _r_coefs(
        "lme4::fixef(lme4::lmer(Reaction ~ Days + (1 | Subject), d))", sleep
    )
    np.testing.assert_allclose([model.intercept_, *model.coef_], expected)
