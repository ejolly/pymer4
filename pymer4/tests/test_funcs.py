from datetime import date

import numpy as np
import polars as pl
import rpy2.robjects as ro
from numpy import ndarray
from polars import DataFrame
from polars.testing import assert_frame_equal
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
    assert "hand.L" in mat_poly.columns and "hand.Q" in mat_poly.columns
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
    cis, boots = ts.bootMer(model, nboot=500, ncpus=1)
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
    np.testing.assert_allclose(ts.predict(r_model=model), ts.predict(model.r_model))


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
        expected, _ = ts.bootMer(model, nboot=20, parallel="no")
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
    out = ts.bootMer_ranef(model, nboot=20, parallel="no")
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


@pytest.mark.parametrize(
    "effects, r_args",
    [
        ("ran_vals", "effects = 'ran_vals', conf.int = TRUE"),
        ("ran_coefs", "effects = 'ran_coefs'"),
    ],
)
def test_random_effects_matches_broom_mixed(effects, r_args, sleep, r_table):
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit()
    expected = r_table(
        "as.data.frame(broom.mixed::tidy(lme4::lmer(Reaction ~ Days + (Days | Subject), d), "
        f"{r_args}))",
        d=sleep,
    )
    assert_frame_equal(
        ts.random_effects(model, effects=effects), expected, check_dtypes=False
    )


# Each case: the pymer4 model and the same model fit in R on data `d`
RESIDUAL_CASES = {
    "lm": ("lm", "mpg ~ wt + hp", {}, "lm(mpg ~ wt + hp, d)"),
    "lm_missing": ("lm", "Reaction ~ Days", {}, "lm(Reaction ~ Days, d)"),
    "lm_zero_weight": (
        "lm",
        "mpg ~ wt + hp",
        {"weights": "w"},
        "lm(mpg ~ wt + hp, d, weights = w)",
    ),
    "glm_binomial": (
        "glm",
        "am ~ wt",
        {"family": "binomial"},
        "glm(am ~ wt, binomial, d)",
    ),
    "glm_poisson": (
        "glm",
        "carb ~ wt",
        {"family": "poisson"},
        "glm(carb ~ wt, poisson, d)",
    ),
}

# The points plot.lm() draws, from R's own functions
RESIDUAL_POINTS_R = """
m <- {fit}
w <- weights(m)
keep <- if (is.null(w)) TRUE else w != 0
is_glm <- inherits(m, "glm")
r <- (if (is_glm) residuals(m, type = "pearson") else residuals(m))[keep]
yh <- predict(m)[keep]
rs <- if (is_glm) rstandard(m, type = "pearson") else rstandard(m)
qy <- if (is_glm) abs(rstandard(m, type = "deviance")) else rstandard(m)
q <- if (is_glm) qnorm((ppoints(length(qy)) + 1) / 2) else qnorm(ppoints(length(qy)))
sm <- lowess(yh, r, f = 2/3, iter = if (is_glm) 0 else 3)
data.frame(
    p1x = yh, p1y = r, p2x = q[order(order(qy))], p2y = qy,
    p3y = sqrt(abs(rs)), p5x = hatvalues(m), p5y = rs, smx = sm$x, smy = sm$y,
    label = ifelse(seq_along(r) %in% order(-abs(r))[1:3], names(r), NA)
)
"""


@pytest.mark.parametrize("case", list(RESIDUAL_CASES))
def test_residual_panels_lm_matches_r(case, mtcars, sleep_missing, r_table):
    kind, formula, kwargs, fit = RESIDUAL_CASES[case]
    data = sleep_missing if case == "lm_missing" else mtcars
    if case == "lm_zero_weight":
        data = data.with_row_index("w").with_columns(
            w=pl.when(pl.col("w") == 3).then(0.0).otherwise(1.0)
        )
    model = (lm if kind == "lm" else glm)(formula, data=data, **kwargs).fit()
    panels = ts.residual_panels(model)
    expected = r_table(RESIDUAL_POINTS_R.replace("{fit}", fit), d=data)

    def layer(panel, name="points"):
        return panels.filter(panel=panel, layer=name)

    def check(actual, column):
        np.testing.assert_allclose(actual, expected[column], rtol=1e-10)

    check(layer("Residuals vs Fitted")["x"], "p1x")
    check(layer("Residuals vs Fitted")["y"], "p1y")
    check(layer("Residuals vs Fitted", "smoother")["x"], "smx")
    check(layer("Residuals vs Fitted", "smoother")["y"], "smy")
    check(layer("Q-Q Residuals")["x"], "p2x")
    check(layer("Q-Q Residuals")["y"], "p2y")
    check(layer("Scale-Location")["x"], "p1x")
    check(layer("Scale-Location")["y"], "p3y")
    check(layer("Residuals vs Leverage")["x"], "p5x")
    check(layer("Residuals vs Leverage")["y"], "p5y")
    assert (
        layer("Residuals vs Fitted")["label"].to_list() == expected["label"].to_list()
    )


def test_residual_panels_mixed_matches_lme4(sleep, r_table):
    cbpp = ts.R2polars(ro.r("lme4::cbpp"))
    cases = [
        (
            lmer("Reaction ~ Days + (Days | Subject)", data=sleep),
            "lme4::lmer(Reaction ~ Days + (Days | Subject), d)",
            sleep,
        ),
        (
            glmer(
                "cbind(incidence, size - incidence) ~ period + (1 | herd)",
                data=cbpp,
                family="binomial",
            ),
            "lme4::glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), d, binomial)",
            cbpp,
        ),
    ]
    for model, fit, data in cases:
        panels = ts.residual_panels(model.fit())
        expected = r_table(
            f"m <- {fit}\n"
            "v <- residuals(m, type = 'pearson', scaled = TRUE)\n"
            "data.frame(fx = fitted(m), fy = residuals(m, type = 'pearson'), "
            "qx = qnorm(ppoints(length(v))), qy = sort(v))",
            d=data,
        )
        fitted = panels.filter(panel="Residuals vs Fitted", layer="points")
        qq = panels.filter(panel="Q-Q Residuals", layer="points")
        np.testing.assert_allclose(fitted["x"], expected["fx"], rtol=1e-6)
        np.testing.assert_allclose(fitted["y"], expected["fy"], rtol=1e-6)
        np.testing.assert_allclose(qq["x"], expected["qx"], rtol=1e-10)
        np.testing.assert_allclose(qq["y"], expected["qy"], rtol=1e-6)


def test_cor_matches_r(mtcars, r_table):
    columns = ["mpg", "wt", "hp"]
    out = ts.cor(mtcars.select(columns))
    expected = r_table(
        "as.data.frame(cor(mtcars[c('mpg', 'wt', 'hp')]))", mtcars=mtcars
    )
    assert out["term"].to_list() == columns
    assert_frame_equal(out.drop("term"), expected)


def test_design_terms_matches_r(mtcars, r_table):
    formula = "mpg ~ factor(cyl) * wt + hp"
    out = ts.design_terms(formula, mtcars)
    expected = r_table(
        f"""mm <- model.matrix({formula}, d)
        labels <- c("(Intercept)", attr(terms({formula}), "term.labels"))
        data.frame(column = colnames(mm), term = labels[attr(mm, "assign") + 1])""",
        d=mtcars,
    )
    assert_frame_equal(out, expected)


def test_design_rows_matches_r(sleep_missing, r_table):
    out = ts.design_rows("Reaction ~ Days + (1 | Subject)", sleep_missing)
    expected = r_table(
        "match(rownames(model.matrix(Reaction ~ Days, d)), rownames(d)) - 1",
        d=sleep_missing,
    )
    np.testing.assert_array_equal(out, expected["value"])


@pytest.mark.parametrize(
    "fit_func, formula, kwargs, r_model",
    [
        (ts.lm, "mpg ~ wt + hp", {}, "lm(mpg ~ wt + hp, d)"),
        (ts.glm, "am ~ wt", {"family": "binomial"}, "glm(am ~ wt, binomial, d)"),
    ],
    ids=["lm", "glm"],
)
def test_predict_se_fit_lm_glm(mtcars, r_table, fit_func, formula, kwargs, r_model):
    model = fit_func(formula, data=mtcars, **kwargs)
    result = ts.predict(model, newdata=mtcars, se_fit=True)
    expected = r_table(
        f'as.data.frame(predict({r_model}, d, se.fit = TRUE)[c("fit", "se.fit")])',
        d=mtcars,
    )
    np.testing.assert_allclose(result["fit"], expected["fit"])
    np.testing.assert_allclose(result["se_fit"], expected["se_fit"])


def test_predict_glm_with_custom_method(mtcars):
    r_model = ro.r(
        "function(d) glm(am ~ wt, binomial, d, method = function(...) glm.fit(...))"
    )(ts.polars2R(mtcars))
    expected = ro.r('function(m) predict(m, type = "response")')(r_model)
    np.testing.assert_allclose(
        ts.predict(r_model, type="response"), np.asarray(expected)
    )


def test_augment_glance_polars_newdata_and_pymer4_model(sleep, mtcars, r_table):
    mixed = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit(verbose=False)
    expected = r_table(
        """m <- lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)
        as.data.frame(broom.mixed::augment(m, newdata = head(d, 5)))""",
        d=sleep,
    )
    assert_frame_equal(ts.augment(mixed, newdata=sleep.head(5)), expected)

    ols = lm("mpg ~ wt + hp", data=mtcars).fit()
    expected = r_table("as.data.frame(broom::glance(lm(mpg ~ wt + hp, d)))", d=mtcars)
    assert_frame_equal(ts.glance(ols), expected)


def test_sig_stars_at_cutpoints():
    from pymer4.tidystats.tables import _sig_stars

    expected = ro.r(
        """as.character(symnum(c(.001, .01, .05, .1), corr = FALSE, na = FALSE,
            cutpoints = c(0, .001, .01, .05, .1, 1),
            symbols = c("***", "**", "*", ".", " ")))"""
    )
    assert [_sig_stars(p) for p in [0.001, 0.01, 0.05, 0.1]] == list(expected)


def test_predict_interval_matches_r(mtcars, r_table):
    model = ts.lm("mpg ~ wt", data=mtcars)
    out = ts.predict(model, newdata=mtcars, interval="confidence")
    expected = r_table(
        'as.data.frame(predict(lm(mpg ~ wt, d), d, interval = "confidence"))',
        d=mtcars,
    )
    assert_frame_equal(out, expected)


def test_model_matrix_matches_r(mtcars, r_table):
    out = ts.model_matrix(ts.lm("mpg ~ wt", data=mtcars))
    expected = r_table("as.data.frame(model.matrix(lm(mpg ~ wt, d)))", d=mtcars)
    assert out.height == 32
    assert_frame_equal(out, expected)


def test_model_params_lmer_satterthwaite(sleep, r_table):
    model = ts.lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    out = ts.model_params(model).filter(pl.col("effect") == "fixed")
    expected = r_table(
        """s <- coef(summary(lmerTest::lmer(Reaction ~ Days + (1 | Subject), d)))
        data.frame(df = s[, "df"], p = s[, "Pr(>|t|)"])""",
        d=sleep,
    )
    np.testing.assert_allclose(out["df_error"], expected["df"])
    np.testing.assert_allclose(out["p_value"], expected["p"])


def test_confint_term_matches_rownames(sleep, r_table):
    model = ts.lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    out = ts.confint(model, method="Wald", as_df=True)
    expected = ro.r(
        """function(d) rownames(confint(
            lme4::lmer(Reaction ~ Days + (1 | Subject), d), method = "Wald"))"""
    )(ts.polars2R(sleep))
    assert out["term"].to_list() == list(expected)


@pytest.mark.slow
def test_bootMer_exponentiate_fixed_only(mtcars):
    model = ts.glmer("am ~ wt + (1 | cyl)", data=mtcars, family="binomial")
    ts.set_seed(1)
    exponentiated, _ = ts.bootMer(model, nboot=30, exponentiate=True)
    ts.set_seed(1)
    raw, _ = ts.bootMer(model, nboot=30, exponentiate=False)
    is_fixed = pl.col("term").is_in(["(Intercept)", "wt"])
    r_exp = ro.r("exp")
    for column in ["statistic", "conf_low", "conf_high"]:
        values = ro.FloatVector(raw.filter(is_fixed)[column].to_list())
        np.testing.assert_allclose(
            exponentiated.filter(is_fixed)[column], np.asarray(r_exp(values))
        )
    assert_frame_equal(exponentiated.filter(~is_fixed), raw.filter(~is_fixed))


def test_r_factors_return_as_enum():
    factor_frame = ro.r(
        'data.frame(f = factor(c("b", "a", NA), levels = c("c", "b", "a")))'
    )
    out = ts.R2polars(factor_frame)
    levels = list(ro.r("function(d) levels(d$f)")(factor_frame))
    assert out["f"].dtype == pl.Enum(levels)
    assert out["f"].to_list() == ["b", "a", None]

    # addNA() makes NA a level of its own
    out = ts.R2polars(ro.r('data.frame(f = addNA(factor(c("a", NA, "b"))))'))
    assert out["f"].to_list() == ["a", None, "b"]


def test_make_factors_matches_r_factor():
    data = pl.DataFrame({"x": [10, 2, 9], "s": ["B", "a", "b"]})
    _, levels = ts.make_factors(data, ["x", "s"], return_factor_dict=True)
    assert levels["x"] == list(ro.r("levels(factor(c(10, 2, 9)))"))
    assert levels["s"] == list(ro.r('levels(factor(c("B", "a", "b")))'))


def test_logit2prob_matches_plogis():
    from pymer4.expressions import logit2prob

    logits = [-1000.0, 0.3, 0.0, 1000.0]
    out = pl.DataFrame({"x": logits}).select(logit2prob("x"))["x"]
    np.testing.assert_allclose(out, np.asarray(ro.r("plogis")(ro.FloatVector(logits))))
