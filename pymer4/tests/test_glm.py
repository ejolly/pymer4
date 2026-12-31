import numpy as np
import pytest
from polars.testing import assert_frame_equal
import rpy2.robjects as ro
from pymer4.models import lm, glm
from pymer4 import compare
from great_tables import GT
from polars import Int64, col


def test_compare_glm_test_matches_r(mtcars, r_table):
    # compare() passes test= to R's anova(): Rao's score test, not the default LRT
    small = glm("am ~ wt", data=mtcars, family="binomial")
    large = glm("am ~ wt + hp", data=mtcars, family="binomial")
    out = compare(small, large, test="Rao")
    expected = r_table(
        """as.data.frame(broom::tidy(anova(
            glm(am ~ wt, binomial, d), glm(am ~ wt + hp, binomial, d),
            test = "Rao")))""",
        d=mtcars,
    ).drop("term")
    assert_frame_equal(out.select(expected.columns), expected)


@pytest.mark.parametrize(
    "kwargs, r_family",
    [
        ({}, "gaussian"),
        ({"family": "binomial"}, "binomial"),
        ({"family": "binomial", "link": "probit"}, 'binomial(link = "probit")'),
        ({"family": "poisson"}, "poisson"),
        ({"family": "poisson", "link": "identity"}, 'poisson(link = "identity")'),
    ],
    ids=["gaussian", "logit", "probit", "poisson", "poisson-identity"],
)
def test_link_functions(titanic, r_table, kwargs, r_family):
    model = glm("survived ~ fare", data=titanic, **kwargs).fit(verbose=False)
    expected = r_table(f"coef(glm(survived ~ fare, {r_family}, d))", d=titanic)
    np.testing.assert_allclose(model.params["estimate"], expected["value"])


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


def test_exponentiate_after_boot_exponentiates_boot_interval(titanic):
    from rpy2.robjects import r

    model = glm("survived ~ fare", data=titanic, family="binomial")
    r("set.seed(1)")
    model.fit(conf_method="boot", nboot=50, parallel="no")
    odds = model._result_fit_odds()
    np.testing.assert_allclose(odds["conf_low"], np.exp(model.result_fit["conf_low"]))
    np.testing.assert_allclose(odds["conf_high"], np.exp(model.result_fit["conf_high"]))


def test_glm_boot_warnings_print_once(mtcars, capsys):
    m = glm("am ~ wt + hp", data=mtcars, family="binomial")
    m.fit(conf_method="boot", nboot=30, parallel="no", seed=1)
    # boot::boot.ci() warns when an interval uses the most extreme replicates
    assert capsys.readouterr().out.count("extreme order statistics") == 1
    m.fit(conf_method="boot", nboot=30, parallel="no", seed=1, verbose=False)
    assert capsys.readouterr().out == ""


def test_glm_intervals_survive_r_garbage_collection(mtcars, r_table):
    m = glm("am ~ wt", data=mtcars, family="binomial").fit()
    for _ in range(3):
        glm("vs ~ wt", data=mtcars, family="binomial").fit()
    ro.r("gc()")
    expected = r_table(
        "as.data.frame(confint.default(glm(am ~ wt, binomial, d)))", d=mtcars
    )
    np.testing.assert_allclose(m.result_fit["conf_low"], expected.to_series(0))


def test_glm_fit_logs_r_warnings_to_its_own_model(mtcars):
    separated = mtcars.with_columns(y=(col("wt") > 3.2).cast(Int64))
    m = glm("y ~ wt", data=separated, family="binomial")
    lm("mpg ~ wt", data=mtcars).fit()
    m.fit()
    assert any("fitted probabilities" in line for line in m.r_console)


def test_fixed_effects_unknown_conf_method(mtcars):
    from pymer4.tidystats import fixed_effects

    m = glm("am ~ wt", data=mtcars, family="binomial").fit()
    with pytest.raises(ValueError, match="profile"):
        fixed_effects(m, conf_method="Wald")


@pytest.mark.parametrize("family", ["inverse_gaussian", "inverse.gaussian"])
def test_family_inverse_gaussian_spellings(mtcars, r_vector, family):
    m = glm("mpg ~ wt", data=mtcars, family=family).fit()
    expected = r_vector("coef(glm(mpg ~ wt, inverse.gaussian, d))", d=mtcars)
    np.testing.assert_allclose(m.params["estimate"], expected)


def test_glm_boot_matches_r_boot(mtcars, r_table):
    m = glm("am ~ wt", data=mtcars, family="binomial")
    ro.r("set.seed(1)")
    m.fit(conf_method="boot", nboot=100, parallel="no", verbose=False)
    expected = r_table(
        """set.seed(1)
        b <- boot::boot(d, function(x, i) stats::coef(stats::glm(am ~ wt, binomial, data = x[i, ])), R = 100)
        as.data.frame(t(sapply(1:2, function(k) utils::tail(boot::boot.ci(b, type = "perc", index = k)[["percent"]][1, ], 2))))""",
        d=mtcars,
    )
    np.testing.assert_allclose(
        m.result_fit.select("conf_low", "conf_high").to_numpy(), expected.to_numpy()
    )
