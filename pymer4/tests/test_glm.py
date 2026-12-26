import numpy as np
import pytest
from pymer4.models import lm, glm, glmer
from pymer4 import compare
from great_tables import GT
from polars import DataFrame


def test_logistic_regression(titanic, r_table):
    model = glm("survived ~ fare", data=titanic, family="binomial")
    model.fit()

    # Model calculates coefs on link scale by default like R
    params, result_fit = model.params, model.result_fit
    assert isinstance(params, DataFrame)
    assert isinstance(result_fit, DataFrame)

    coefs = model.summary()
    assert isinstance(coefs, GT)

    # Predictions are on the response scale by default, i.e. probabilities for logistic regression
    preds = model.predict(model.data)
    assert 0 <= preds.max() <= 1
    assert 0 <= preds.min() <= 1

    # Link scale, i.e. log-odds for logistic regression, as R's augment() gives .fitted
    preds = model.predict(model.data, type="link")
    assert preds.min() < 0 and preds.max() > 1
    assert np.allclose(preds, model.data[".fitted"].to_numpy().squeeze())

    # Bootstrapped CI
    prev_result_fit = model.result_fit
    model.fit(conf_method="boot", nboot=100, save_boots=False)
    assert not prev_result_fit.select("conf_low", "conf_high").equals(
        model.result_fit.select("conf_low", "conf_high")
    )
    assert model.result_boots is None
    model.fit(conf_method="boot", nboot=100, save_boots=True)
    assert model.result_boots.height == 100
    assert isinstance(model.summary(), GT)

    # Anova
    model = glm("survived ~ sex", data=titanic, family="binomial")
    model.set_factors("sex")
    model.fit()
    model.anova()
    out = model.summary_anova()
    assert isinstance(model.result_anova, DataFrame)
    assert isinstance(out, GT)

    # Compare GLMs using LRT instead of F-test which is the default
    c = glm("survived ~ 1", data=titanic, family="binomial")
    a = glm("survived ~ fare", data=titanic, family="binomial")
    out = compare(c, a, test="LRT")
    expected = r_table(
        """as.data.frame(broom::tidy(anova(
            glm(survived ~ 1, binomial, d), glm(survived ~ fare, binomial, d),
            test = "LRT")))""",
        d=titanic,
    )
    assert out["p_value"][1] == pytest.approx(expected["p_value"][1])


def test_link_functions(titanic):
    # By default glm uses gaussian family with identity link
    gaussian = glm("survived ~ fare", data=titanic)
    gaussian.fit()

    # Which is the same as ols
    # OLS estimator = MLE for gaussian family
    ols = lm("survived ~ fare", data=titanic)
    ols.fit()
    # Compare the coefficient values from the DataFrames
    gaussian_estimates = gaussian.params.get_column("estimate")
    ols_estimates = ols.params.get_column("estimate")
    assert np.allclose(gaussian_estimates, ols_estimates)

    # Logistic regression with 2 different link functions
    log_binom = glm("survived ~ fare", data=titanic, family="binomial")
    log_binom.fit()
    log_probit = glm("survived ~ fare", data=titanic, family="binomial", link="probit")
    log_probit.fit()
    # Compare the coefficient values from the DataFrames
    log_binom_estimates = log_binom.params.get_column("estimate")
    log_probit_estimates = log_probit.params.get_column("estimate")
    assert not np.allclose(log_binom_estimates, log_probit_estimates)
    assert log_binom.link != log_probit.link

    # Logistic regression with poisson family
    poisson = glm("survived ~ fare", data=titanic, family="poisson")
    poisson.fit()
    poisson_identity = glm(
        "survived ~ fare", data=titanic, family="poisson", link="identity"
    )
    poisson_identity.fit()
    # Compare the coefficient values from the DataFrames
    poisson_estimates = poisson.params.get_column("estimate")
    poisson_identity_estimates = poisson_identity.params.get_column("estimate")
    assert not np.allclose(poisson_estimates, poisson_identity_estimates)
    assert poisson.link != poisson_identity.link


def test_summary_exponentiate_uses_r_odds_ratios(titanic, r_table):
    model = glm("survived ~ fare", data=titanic, family="binomial")
    model.fit()
    expected = r_table(
        """
        m <- glm(survived ~ fare, binomial, d)
        t <- as.data.frame(broom::tidy(m, exponentiate = TRUE))
        ci <- exp(confint.default(m)); t$conf.low <- ci[, 1]; t$conf.high <- ci[, 2]
        t
        """,
        d=titanic,
    )
    odds = model._result_fit_odds()
    for column in ["estimate", "conf_low", "conf_high", "p_value"]:
        np.testing.assert_allclose(odds[column], expected[column])
    assert "std_error" not in odds.columns
    assert isinstance(model.summary(exponentiate=True), GT)


@pytest.mark.slow
def test_exponentiate_after_boot_exponentiates_boot_interval(titanic):
    from rpy2.robjects import r

    model = glm("survived ~ fare", data=titanic, family="binomial")
    r("set.seed(1)")
    model.fit(conf_method="boot", nboot=50, parallel="no")
    odds = model._result_fit_odds()
    np.testing.assert_allclose(odds["conf_low"], np.exp(model.result_fit["conf_low"]))
    np.testing.assert_allclose(odds["conf_high"], np.exp(model.result_fit["conf_high"]))


@pytest.mark.parametrize(
    "model_class, formula",
    [(glm, "survived ~ fare"), (glmer, "survived ~ fare + (1 | pclass)")],
)
def test_summary_text_rejects_exponentiate(titanic, model_class, formula):
    model = model_class(formula, data=titanic, family="binomial")
    model.fit()
    with pytest.raises(ValueError, match="pretty=True"):
        model.summary(pretty=False, exponentiate=True)


def test_compare_glm_default_test_is_rs(mtcars, r_table):
    # R's anova() picks the test from the family: likelihood-ratio for binomial
    small = glm("am ~ wt", family="binomial", data=mtcars)
    large = glm("am ~ wt + hp", family="binomial", data=mtcars)
    out = compare(small, large)
    expected = r_table(
        "as.data.frame(broom::tidy(anova(glm(am ~ wt, binomial, d), glm(am ~ wt + hp, binomial, d))))",
        d=mtcars,
    )
    assert out["p_value"][1] == pytest.approx(expected["p_value"][1])


def test_glm_boot_warnings_print_once(mtcars, capsys):
    m = glm("am ~ wt + hp", data=mtcars, family="binomial")
    m.fit(conf_method="boot", nboot=30, parallel="no", seed=1)
    # boot::boot.ci() warns when an interval uses the most extreme replicates
    assert capsys.readouterr().out.count("extreme order statistics") == 1
    m.fit(conf_method="boot", nboot=30, parallel="no", seed=1, verbose=False)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "model_class, formula, r_model",
    [
        (glm, "am ~ wt", "glm(am ~ wt, binomial, d)"),
        (glmer, "am ~ wt + (1 | cyl)", "lme4::glmer(am ~ wt + (1 | cyl), d, binomial)"),
    ],
    ids=["glm", "glmer"],
)
def test_predict_type_link_matches_r(mtcars, r_table, model_class, formula, r_model):
    m = model_class(formula, data=mtcars, family="binomial").fit(verbose=False)
    expected = r_table(f'predict({r_model}, d, type = "link")', d=mtcars)
    np.testing.assert_allclose(m.predict(mtcars, type="link"), expected["value"])
