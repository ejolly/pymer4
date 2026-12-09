from datetime import date

import numpy as np
import polars as pl
import rpy2.robjects as ro
from numpy import ndarray
from polars import DataFrame
from polars.datatypes import String, Enum
from rpy2.robjects.vectors import FactorVector, StrVector
import pymer4.tidystats as ts
from pymer4.config import test_install
from pymer4.models import lmer, lm, glm, glmer
from rpy2.robjects.packages import importr
import pytest

lib_stats = importr("stats")


def test_config():
    test_install()


def test_categorical_conversion(poker):
    # By default str -> R string/character
    rframe = ts.polars2R(poker)
    assert isinstance(poker["hand"].dtype, String)
    assert isinstance(rframe.rx2("hand"), StrVector)

    # enum (polars categorical) -> factor
    poker = ts.make_factors(poker, ["hand"])
    rframe = ts.polars2R(poker)
    assert isinstance(poker["hand"].dtype, Enum)
    assert isinstance(rframe.rx2("hand"), FactorVector)
    # we didn't convert this to a factor
    assert isinstance(rframe.rx2("limit"), StrVector)


def test_to_dict(poker):
    """Test converting unsupported types to Python dicts. Mostly applies to R models and summaries."""

    model = ts.lm("balance ~ hand", data=poker)
    model_dict = ts.to_dict(model)
    assert isinstance(model_dict, dict)

    summary = ts.summary(model)
    summary_dict = ts.to_dict(summary)
    assert isinstance(summary_dict, dict)


def test_anova_emmeans(poker):
    # Basic lm with categorical variables
    model = ts.lm("balance ~ hand*skill*limit", data=poker)
    result = ts.tidy(model)
    assert isinstance(result, DataFrame)

    # Anova
    anova_table = ts.joint_tests(model)
    assert isinstance(anova_table, DataFrame)
    assert anova_table.shape == (7, 5)

    # Marginal means
    means = ts.emmeans(model, specs="hand")
    assert isinstance(means, DataFrame)
    assert means.shape == (3, 6)

    # Multiple factors
    means2 = ts.emmeans(model, specs=["hand", "skill"])
    assert isinstance(means2, DataFrame)
    assert means2.shape == (6, 7)

    # Equivalent
    means2by = ts.emmeans(model, specs="hand", by="skill")
    assert isinstance(means2by, DataFrame)
    assert means2by.shape == (6, 7)
    assert means2.equals(means2by)

    # Pairwise contrasts
    means = ts.emmeans(model, specs="hand", contrasts="pairwise")
    assert isinstance(means, DataFrame)
    assert means.shape == (3, 6)

    # Custom contrasts
    means = ts.emmeans(
        model, specs="hand", contrasts={"lin_bad_neutral_good": [-1, 1, 0]}
    )
    assert isinstance(means, DataFrame)
    assert means.shape == (1, 6)


def test_model_contrast_setting(poker):
    # Dummy/treatment default
    treatment = ts.lm("balance ~ hand", data=poker)
    mat_treat = ts.model_matrix(treatment)
    assert "handgood" in mat_treat.columns and "handneutral" in mat_treat.columns

    # Set explicitly
    m = ts.lm("balance ~ hand", data=poker, contrasts={"hand": "contr.treatment"})
    mat = ts.model_matrix(m)
    assert mat_treat.equals(mat)

    # Or with explicit factor conversion on the Python side
    m = ts.lm("balance ~ hand", data=ts.make_factors(poker, ["hand"]))
    mat = ts.model_matrix(m)
    assert mat_treat.equals(mat)

    # Sum
    sum_code = ts.lm("balance ~ hand", data=poker, contrasts={"hand": "contr.sum"})
    mat_sum = ts.model_matrix(sum_code).unique()
    assert "hand1" in mat_sum.columns and "hand2" in mat_sum.columns
    assert not mat_treat.equals(mat_sum)

    # Poly
    poly_code = ts.lm("balance ~ hand", data=poker, contrasts={"hand": "contr.poly"})
    mat_poly = ts.model_matrix(poly_code).unique()
    # Note: our decorators auto-convert names with "." to "_"
    assert "hand_L" in mat_poly.columns and "hand_Q" in mat_poly.columns
    assert not mat_treat.equals(mat_poly) and not mat_sum.equals(mat_poly)


def test_predict_simulate(sleep):
    ols = ts.lm("Reaction ~ Days", data=sleep)

    preds = ts.predict(ols)
    assert isinstance(preds, ndarray)
    assert len(preds) == sleep.height

    preds = ts.predict(ols, sleep[:10])
    assert len(preds) == 10

    sims = ts.simulate(ols)
    assert isinstance(sims, DataFrame)
    assert sims.height == sleep.height

    sims = ts.simulate(ols, nsim=3)
    assert sims.height == sleep.height
    assert sims.width == 3


@pytest.mark.slow
def test_bootMer(sleep):
    formula = "Reaction ~ Days + (1 | Subject)"
    model = ts.lmer(formula, data=sleep)
    cis, boots = ts.bootMer(model, nsim=500, ncpus=1)
    assert cis.height == 4
    assert boots.shape == (500, 4)


def test_glm_family(titanic):
    formula = "survived ~ fare"

    # Logit link default
    model = ts.glm(formula, data=titanic, family="binomial")
    coef_1 = ts.tidy(model)

    # Manually set family and link
    family = getattr(lib_stats, "binomial")
    r_family_link = family()
    model = ts.glm(formula, data=titanic, family=r_family_link)
    coef_2 = ts.tidy(model)
    assert coef_1.equals(coef_2)

    probit_family_link = family(link="probit")
    model = ts.glm(formula, data=titanic, family=probit_family_link)
    coef_3 = ts.tidy(model)
    assert not coef_1.equals(coef_3)


@pytest.mark.slow
def test_easy_boot(sleep):
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    model.fit()
    boots = ts.bootstrap_model(model)
    assert boots.shape == (1000, 2)


def test_model_params(sleep):
    ols = lm("Reaction ~ Days", data=sleep)
    ols.fit()
    lmm = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    lmm.fit()
    mle = glm("Reaction ~ Days", data=sleep, family="gaussian")
    mle.fit()
    log_lmm = glmer(
        "Reaction ~ Days + (Days | Subject)", data=sleep, family="gamma", link="log"
    )
    log_lmm.fit()

    ols_params = ts.model_params(ols)
    mle_params = ts.model_params(mle)
    assert ols_params.shape == mle_params.shape
    # Compare fixed effects only: with lme4 >= 2.0, parameters::model_parameters()
    # (<= 0.31.0) leaves out the residual SD of GLMMs with a dispersion parameter
    lmm_params = ts.model_params(lmm, effects="fixed")
    log_lmm_params = ts.model_params(log_lmm, effects="fixed", ci_method="wald")
    assert lmm_params.shape == log_lmm_params.shape


def test_R2numpy_copies_values():
    """Arrays converted from R own their memory instead of viewing memory R can free,
    which made predictions intermittently come back as zeros."""
    import rpy2.robjects as ro

    arr = ts.R2numpy(ro.FloatVector([1.5, 3.0, 4.5]))
    assert arr.flags.owndata
    assert arr.tolist() == [1.5, 3.0, 4.5]


def test_bool_list_converts_to_r_logical():
    from rpy2.robjects.vectors import BoolVector

    converted = ts.convert_argkwarg_list([True, False, True])
    assert isinstance(converted, BoolVector)
    assert list(converted) == [True, False, True]


def test_model_objects_convert_as_keyword_arguments(sleep):
    import numpy as np

    model = lm("Reaction ~ Days", data=sleep)
    model.fit()
    np.testing.assert_allclose(ts.predict(model=model), ts.predict(model.r_model))


def test_simulate_glm_matches_r(titanic):
    from polars.testing import assert_frame_equal

    model = ts.glm("survived ~ fare", data=titanic, family="binomial")
    sims = ts.simulate(model, nsim=2, seed=10)
    expected = ts.R2polars(lib_stats.simulate(model, nsim=2, seed=10))
    assert_frame_equal(sims, expected)


@pytest.mark.parametrize("wrapper", [ts.fixef, ts.ranef])
def test_mixed_wrappers_accept_model_objects(sleep, wrapper):
    import numpy as np

    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    model.fit()
    result, expected = wrapper(model), wrapper(model.r_model)
    if isinstance(expected, DataFrame):
        assert result.equals(expected)
    else:
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("wrapper", [ts.coef, ts.predict, ts.simulate, ts.confint])
def test_model_wrappers_reject_non_models(wrapper):
    with pytest.raises(TypeError, match="got str"):
        wrapper("not a model")


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["lm", "lmer"])
def test_boot_dispatches_on_model_type(sleep, kind):
    from rpy2.robjects import r

    if kind == "lm":
        model = lm("Reaction ~ Days", data=sleep)
        model.fit()
        r("set.seed(1)")
        expected, _ = ts.boot_lm(model, nboot=20, parallel="no")
    else:
        model = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
        model.fit()
        r("set.seed(1)")
        expected, _ = ts.bootMer(model, nsim=20, parallel="no")
    r("set.seed(1)")
    cis, _ = ts.boot(model, nboot=20, parallel="no")
    assert cis.equals(expected)


def test_R2polars_keeps_dates():
    rdf = ro.r('data.frame(d = as.Date(c("2020-01-01", NA)))')
    assert ts.R2polars(rdf)["d"].to_list() == [date(2020, 1, 1), None]


def test_R2polars_keeps_missing_values():
    # R's NA in integer and logical columns becomes null, not a number
    rdf = ro.r(
        "data.frame(int = c(NA, 1L), lgl = c(NA, TRUE), all_na = c(NA, NA), num = c(NA, 1.5))"
    )
    out = ts.R2polars(rdf)
    expected_missing = np.asarray(ro.r("is.na")(rdf)).reshape(2, 4, order="F")
    assert (out.select(pl.all().is_null()).to_numpy() == expected_missing).all()
    assert out["int"].to_list() == [None, 1]
    assert out["lgl"].to_list() == [None, True]


def test_center_matches_scale(r_table, mtcars):
    # coefficients and predictions on new rows reuse the training mean
    out = r_table(
        """
        a <- lm(mpg ~ center(wt), d); b <- lm(mpg ~ scale(wt, scale = FALSE), d)
        nd <- data.frame(wt = c(2, 3))
        data.frame(coef_a = coef(a), coef_b = coef(b),
                   pred_a = predict(a, nd), pred_b = predict(b, nd))
        """,
        d=mtcars,
    )
    assert out["coef_a"].to_list() == pytest.approx(out["coef_b"].to_list())
    assert out["pred_a"].to_list() == pytest.approx(out["pred_b"].to_list())


def test_varcorr_matches_r(r_table, sleep):
    model = ts.lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    expected = r_table(
        "as.data.frame(lme4::VarCorr(lme4::lmer(Reaction ~ Days + (Days | Subject), d)))",
        d=sleep,
    )
    out = ts.varcorr(model)
    assert out.select("vcov", "sdcor").equals(expected.select("vcov", "sdcor"))
    assert out.filter(pl.col("grp").str.starts_with("Subject"))[
        "group"
    ].unique().to_list() == ["Subject"]


def test_get_predicted_matches_r(r_table, sleep):
    model = ts.lm("Reaction ~ Days", data=sleep)
    expected = r_table(
        "as.data.frame(insight::get_predicted(lm(Reaction ~ Days, d), ci = 0.95))",
        d=sleep,
    )
    assert ts.get_predicted(model).equals(expected)


@pytest.mark.slow
def test_bootMer_ranef_matches_r(r_table, sleep):
    model = ts.lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    ts.set_seed(1)
    out = ts.bootMer_ranef(model, nsim=20, parallel="no")
    expected = r_table(
        """
        m <- lme4::lmer(Reaction ~ Days + (Days | Subject), d)
        set.seed(1)
        b <- lme4::bootMer(m, function(x) as.data.frame(lme4::ranef(x))$condval, nsim = 20)
        as.data.frame(broom::tidy(b, conf.int = TRUE))
        """,
        d=sleep,
    )
    assert out.select("std_error", "conf_low", "conf_high").equals(
        expected.select("std_error", "conf_low", "conf_high")
    )


@pytest.mark.slow
def test_boot_lm_keeps_transform_values(r_table, mtcars):
    # Each resample is refit with terms(model), so scale(wt) keeps the original data's mean and SD
    model = ts.lm("mpg ~ scale(wt)", data=mtcars)
    ts.set_seed(1)
    cis, _ = ts.boot_lm(model, nboot=50, parallel="no")
    expected = r_table(
        """
        m <- lm(mpg ~ scale(wt), d)
        statistic <- function(d, i) coef(lm(terms(m), data = d[i, , drop = FALSE]))
        set.seed(1)
        b <- boot::boot(d, statistic, R = 50)
        ci <- boot::boot.ci(b, type = "perc", index = 2)$percent
        data.frame(conf_low = ci[4], conf_high = ci[5])
        """,
        d=mtcars,
    )
    out = cis.filter(pl.col("term") == "scale(wt)")
    assert out["conf_low"].item() == pytest.approx(expected["conf_low"].item())
    assert out["conf_high"].item() == pytest.approx(expected["conf_high"].item())
