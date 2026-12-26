import numpy as np
import pytest
import polars as pl
from pymer4.models import skmer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut


def test_skmer_lm(penguins):
    # Initialize just with formula
    # default model class is lm()
    ols = skmer("flipper_length_mm ~ bill_length_mm + bill_depth_mm + body_mass_g")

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


def test_skmer_glm(titanic, r_vector):
    glm = skmer(
        "survived ~ sex + pclass + age + fare", model_class="glm", family="binomial"
    )

    # Prepare data
    titanic = titanic.drop_nulls()
    X = titanic[["sex", "pclass", "age", "fare"]].to_numpy()
    y = titanic["survived"].to_numpy()

    glm.fit(X, y)

    # Labels are 1 where R's probability of 1 is above 0.5
    probability = r_vector(
        "predict(glm(survived ~ sex + pclass + age + fare, binomial, d), type = 'response')",
        d=titanic,
    )
    np.testing.assert_array_equal(glm.predict(X), (probability > 0.5).astype(int))


def test_skmer_sklearn_integration(penguins, mtcars, sleep, r_vector):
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

    # Test cross-validation: each fold's score is that of R's predictions
    X = mtcars[["disp", "hp"]].to_numpy()
    y = mtcars["mpg"].to_numpy()

    scores = cross_val_score(
        skmer("mpg ~ disp + hp"),
        X,
        y,
        cv=5,
        scoring="r2",
    )
    expected = [
        r2_score(
            y[test],
            r_vector(
                "predict(lm(mpg ~ disp + hp, train), test)",
                train=mtcars[train],
                test=mtcars[test],
            ),
        )
        for train, test in KFold(5).split(X)
    ]
    np.testing.assert_allclose(scores, expected)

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


def test_skmer_predict_unseen_string_groups(penguins):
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


def test_skmer_cross_val_pandas(mtcars, r_vector):
    from sklearn.model_selection import cross_val_predict

    X = mtcars.select("wt", "hp")
    y = mtcars["mpg"].to_numpy()
    folds = KFold(5, shuffle=True, random_state=0)
    predicted = cross_val_predict(skmer("mpg ~ wt + hp"), X.to_pandas(), y, cv=folds)
    expected = np.empty(len(y))
    for train, test in folds.split(X):
        expected[test] = r_vector(
            "predict(lm(mpg ~ wt + hp, train), test)",
            train=mtcars[train],
            test=mtcars[test],
        )
    np.testing.assert_allclose(predicted, expected)


def test_skmer_coef_matches_r(sleep, r_vector):
    X, y = sleep[["Days"]].to_numpy(), sleep["Reaction"].to_numpy()
    ols = skmer("Reaction ~ Days").fit(X, y)
    expected = r_vector("coef(lm(Reaction ~ Days, d))", d=sleep)
    np.testing.assert_allclose([ols.intercept_, *ols.coef_], expected)

    X_with_group = np.column_stack([X, sleep["Subject"].to_numpy()])
    lmm = skmer("Reaction ~ Days + (Days | Subject)").fit(X_with_group, y)
    expected = r_vector(
        "lme4::fixef(lme4::lmer(Reaction ~ Days + (Days | Subject), d))", d=sleep
    )
    np.testing.assert_allclose([lmm.intercept_, *lmm.coef_], expected)


def test_skmer_set_params_repicks_class(sleep, r_vector):
    from pymer4.models import lmer

    X = np.column_stack([sleep["Days"].to_numpy(), sleep["Subject"].to_numpy()])
    model = skmer("Reaction ~ Days").set_params(
        formula="Reaction ~ Days + (1 | Subject)"
    )
    model.fit(X, sleep["Reaction"].to_numpy())
    assert isinstance(model.model_, lmer)
    expected = r_vector(
        "lme4::fixef(lme4::lmer(Reaction ~ Days + (1 | Subject), d))", d=sleep
    )
    np.testing.assert_allclose([model.intercept_, *model.coef_], expected)


def test_skmer_predict_proba_binomial(titanic, r_vector):
    data = titanic.drop_nulls(["age"])
    model = skmer("survived ~ sex + age + factor(pclass)", family="binomial")
    probabilities = model.fit(data, data["survived"]).predict_proba(data)
    expected = r_vector(
        "predict(glm(survived ~ sex + age + factor(pclass), binomial, d), type = 'response')",
        d=data,
    )
    np.testing.assert_allclose(probabilities[:, 1], expected)
    np.testing.assert_allclose(probabilities[:, 0], 1 - probabilities[:, 1])


def test_skmer_binomial_score_is_accuracy(titanic, r_vector):
    data = titanic.drop_nulls(["age"])
    model = skmer("survived ~ sex + age", family="binomial")
    model.fit(data, data["survived"])
    expected = r_vector(
        "mean((predict(glm(survived ~ sex + age, binomial, d), type = 'response') > 0.5) == d$survived)",
        d=data,
    )
    np.testing.assert_allclose(model.score(data, data["survived"]), expected)


def test_skmer_binomial_fit_needs_two_classes(titanic, r_vector):
    data = titanic.drop_nulls(["age"])
    n_levels = r_vector(
        "nlevels(model.response(model.frame(glm(factor(pclass) ~ age, binomial, d))))",
        d=data,
    )
    model = skmer("factor(pclass) ~ age", family="binomial", verbose=False)
    with pytest.raises(ValueError, match=f"is a factor with {int(n_levels[0])} levels"):
        model.fit(data, data["pclass"])


def test_skmer_classes_are_y_values(titanic, r_vector):
    data = titanic.drop_nulls(["age"]).with_columns(y=pl.col("survived") + 1)
    model = skmer("factor(y) ~ age + sex", family="binomial")
    model.fit(data, data["y"])
    assert model.classes_.tolist() == np.unique(data["y"]).tolist()

    fit = "glm(factor(y) ~ age + sex, binomial, d)"
    probability = r_vector(f"predict({fit}, type = 'response')", d=data)
    levels = r_vector(f"levels(model.response(model.frame({fit})))", d=data)
    r_probability = {levels[0]: 1 - probability, levels[1]: probability}
    probabilities = model.predict_proba(data)
    for column, label in enumerate(model.classes_):
        np.testing.assert_allclose(probabilities[:, column], r_probability[str(label)])


def test_skmer_enum_response(titanic, r_vector):
    from sklearn.metrics import get_scorer, roc_auc_score

    data = titanic.drop_nulls(["age"])
    y = data["alive"].cast(pl.Enum(["yes", "no"]))
    model = skmer("alive ~ age + sex", family="binomial").fit(data, y)

    with_levels = "d$alive <- factor(d$alive, levels = c('yes', 'no'))"
    expected = r_vector(
        f"{with_levels}; coef(glm(alive ~ age + sex, binomial, d))", d=data
    )
    np.testing.assert_allclose([model.intercept_, *model.coef_], expected)
    assert model.classes_.tolist() == ["no", "yes"]

    # R models the probability of "no", its second level
    probability_no = r_vector(
        f"{with_levels}; predict(glm(alive ~ age + sex, binomial, d), type = 'response')",
        d=data,
    )
    expected_auc = roc_auc_score(data["alive"] == "yes", 1 - probability_no)
    np.testing.assert_allclose(get_scorer("roc_auc")(model, data, y), expected_auc)


def test_skmer_weights_column(mtcars, r_vector):
    model = skmer("carb ~ wt", family="poisson")
    model.fit(mtcars.select("wt", "gear"), mtcars["carb"], weights="gear")
    expected = r_vector("coef(glm(carb ~ wt, poisson, d, weights = gear))", d=mtcars)
    np.testing.assert_allclose([model.intercept_, *model.coef_], expected)


def test_skmer_partial_grouping_columns(sleep_g, r_vector):
    formula = "Reaction ~ Days + (1 | Subject) + (1 | g)"
    model = skmer(formula).fit(sleep_g, sleep_g["Reaction"])
    fit = f"lme4::lmer({formula}, d)"

    with_rfx = r_vector(f"predict({fit}, d, re.form = NULL)", d=sleep_g)
    np.testing.assert_allclose(model.predict(sleep_g), with_rfx)
    fixed_only = r_vector(f"predict({fit}, d, re.form = NA)", d=sleep_g)
    np.testing.assert_allclose(model.predict(sleep_g.select("Days")), fixed_only)
    with pytest.raises(ValueError, match="random-effect columns"):
        model.predict(sleep_g.select("Days", "Subject"))

    # A slope used only in a random-effect term is one of those columns
    slope = skmer("Reaction ~ 1 + (Days | Subject)").fit(sleep_g, sleep_g["Reaction"])
    with pytest.raises(ValueError, match=r"but not \['Days'\]"):
        slope.predict(sleep_g.select("Subject"))
