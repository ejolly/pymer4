from datetime import date

import numpy as np
import polars as pl
import rpy2.robjects as ro
from polars import DataFrame
from polars.testing import assert_frame_equal
from polars.datatypes import String, Enum
from rpy2.robjects.vectors import FactorVector, StrVector
import pymer4.tidystats as ts
from pymer4 import config
from pymer4.models import lmer, lm, glm, glmer
import pytest


def test_config():
    config.test_install()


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


def test_to_dict(poker, r_vector):
    """R lists, such as models and their summaries, become dicts keyed by R's names"""
    model = ts.lm("balance ~ hand", data=poker)
    model_dict = ts.to_dict(model)
    np.testing.assert_allclose(model_dict["coefficients"], r_vector("coef(m)", m=model))
    summary_dict = ts.to_dict(ts.summary(model))
    np.testing.assert_allclose(
        summary_dict["r.squared"], r_vector("summary(m)$r.squared", m=model)
    )


@pytest.mark.slow
def test_bootMer(sleep):
    formula = "Reaction ~ Days + (1 | Subject)"
    model = ts.lmer(formula, data=sleep)
    cis, boots = ts.bootMer(model, nboot=500, ncpus=1)
    assert cis.height == 4
    assert boots.shape == (500, 4)


def test_glm_family(titanic, r_table):
    """An R family object, link included, reaches glm()"""
    probit = ro.r('binomial(link = "probit")')
    model = ts.glm("survived ~ fare", data=titanic, family=probit)
    expected = r_table(
        'as.data.frame(broom::tidy(glm(survived ~ fare, binomial(link = "probit"), d)))',
        d=titanic,
    )
    assert_frame_equal(ts.tidy(model), expected)


@pytest.mark.slow
def test_easy_boot(sleep):
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    model.fit()
    boots = ts.bootstrap_model(model)
    assert boots.shape == (1000, 2)


@pytest.mark.parametrize(
    "model_class, formula, kwargs, params_kwargs, r_model",
    [
        (lm, "Reaction ~ Days", {}, {}, "lm(Reaction ~ Days, d)"),
        (
            glm,
            "Reaction ~ Days",
            {"family": "gaussian"},
            {},
            "glm(Reaction ~ Days, gaussian, d)",
        ),
        # Fixed effects only: with lme4 >= 2.0, parameters::model_parameters()
        # (<= 0.31.0) leaves out the residual SD of GLMMs with a dispersion parameter
        (
            glmer,
            "Reaction ~ Days + (Days | Subject)",
            {"family": "gamma", "link": "log"},
            {"effects": "fixed", "ci_method": "wald"},
            'lme4::glmer(Reaction ~ Days + (Days | Subject), d, Gamma(link = "log"))',
        ),
    ],
    ids=["lm", "glm", "glmer"],
)
def test_model_params(
    sleep, r_table, model_class, formula, kwargs, params_kwargs, r_model
):
    model = model_class(formula, data=sleep, **kwargs).fit(verbose=False)
    r_args = "".join(f', {name} = "{value}"' for name, value in params_kwargs.items())
    expected = r_table(
        f"""p <- parameters::model_parameters({r_model}{r_args})
        as.data.frame(insight::standardize_names(p, style = "broom"))""",
        d=sleep,
    )
    columns = ["estimate", "std_error", "conf_low", "conf_high", "p_value"]
    np.testing.assert_allclose(
        ts.model_params(model, **params_kwargs).select(columns),
        expected.select(columns),
        rtol=1e-5,
    )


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


def test_simulate_glm_matches_r(titanic, r_table):
    model = ts.glm("survived ~ fare", data=titanic, family="binomial")
    sims = ts.simulate(model, nsim=2, seed=10)
    expected = r_table("as.data.frame(simulate(m, nsim = 2, seed = 10))", m=model)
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


def test_R2polars_keeps_nan():
    # R's NaN stays NaN; NA is null
    out = ts.R2polars(ro.r("data.frame(x = c(1, NaN, NA))"))
    assert out["x"].is_nan().to_list() == [False, True, None]


def test_R2polars_types_without_values():
    # A column with no rows or only NA keeps the type it has in R
    all_na = ts.R2polars(ro.r("data.frame(text = c(NA_character_, NA_character_))"))
    no_rows = ts.R2polars(ro.r("data.frame(text = character(0), flag = logical(0))"))
    assert all_na.schema == {"text": pl.String}
    assert no_rows.schema == {"text": pl.String, "flag": pl.Boolean}


def test_model_response(r_table, mtcars):
    model = ts.glm("factor(am) ~ wt", data=mtcars, family=ts.family("binomial")[0])
    expected = r_table(
        "data.frame(response = model.response(model.frame(glm(factor(am) ~ wt, binomial, d))))",
        d=mtcars,
    )
    assert_frame_equal(ts.model_response(model), expected)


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
    assert ts.get_predicted(model, conf_level=0.95).equals(expected)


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


def test_residual_panels_mixed_na_exclude(sleep_missing, r_table):
    # R's residuals have NA in the rows na.exclude kept; the panels leave them out
    model = lmer(
        "Reaction ~ Days + (1 | Subject)",
        data=sleep_missing,
        **{"na.action": ro.r("na.exclude")},
    )
    panels = ts.residual_panels(model.fit(verbose=False))
    expected = r_table(
        """m <- lme4::lmer(Reaction ~ Days + (1 | Subject), d, na.action = na.exclude)
        v <- residuals(m, type = "pearson", scaled = TRUE)
        v <- v[!is.na(v)]
        keep <- !is.na(fitted(m))
        data.frame(fx = fitted(m)[keep], fy = residuals(m, type = "pearson")[keep],
                   qx = qnorm(ppoints(length(v))), qy = sort(v))""",
        d=sleep_missing,
    )
    fitted = panels.filter(panel="Residuals vs Fitted", layer="points")
    qq = panels.filter(panel="Q-Q Residuals", layer="points")
    np.testing.assert_allclose(fitted["x"], expected["fx"], rtol=1e-6)
    np.testing.assert_allclose(fitted["y"], expected["fy"], rtol=1e-6)
    np.testing.assert_allclose(qq["x"], expected["qx"], rtol=1e-10)
    np.testing.assert_allclose(qq["y"], expected["qy"], rtol=1e-6)


def test_residual_panels_reference_lines(mtcars, sleep, r_table, r_vector):
    model = lm("mpg ~ wt + hp", data=mtcars).fit()
    panels = ts.residual_panels(model)

    # The Q-Q line qqline(rstandard(m)) draws: through the quartiles, as plot.lm does
    line = r_table(
        """r <- rstandard(lm(mpg ~ wt + hp, d))
        y <- quantile(r, c(0.25, 0.75), names = FALSE)
        x <- qnorm(c(0.25, 0.75))
        slope <- diff(y) / diff(x)
        data.frame(intercept = y[1] - slope * x[1], slope = slope)""",
        d=mtcars,
    )
    qqline = panels.filter(panel="Q-Q Residuals", layer="qqline")
    np.testing.assert_allclose(
        qqline["y"], line["intercept"].item() + line["slope"].item() * qqline["x"]
    )

    # Cook's distance 0.5 contour: sqrt(0.5 * p * (1 - h) / h) at each leverage h
    contour = panels.filter(panel="Residuals vs Leverage", layer="cook_0.5").filter(
        pl.col("y") > 0
    )
    expected = r_vector(
        "p <- lm(mpg ~ wt + hp, d)$rank; sqrt(0.5 * p * (1 - h$h) / h$h)",
        d=mtcars,
        h=contour.select(h="x"),
    )
    np.testing.assert_allclose(contour["y"], expected)

    # pymer4 adds a line at 0 across the fitted values to lme4's residuals vs fitted
    mixed = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit()
    zero = ts.residual_panels(mixed).filter(panel="Residuals vs Fitted", layer="zero")
    fitted_range = r_vector(
        "range(fitted(lme4::lmer(Reaction ~ Days + (Days | Subject), d)))", d=sleep
    )
    np.testing.assert_allclose(zero["x"], fitted_range)
    np.testing.assert_allclose(zero["y"], [0, 0])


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


def test_predict_glm_with_custom_method(mtcars, r_vector):
    r_model = ro.r(
        "function(d) glm(am ~ wt, binomial, d, method = function(...) glm.fit(...))"
    )(ts.polars2R(mtcars))
    expected = r_vector('predict(m, type = "response")', m=r_model)
    np.testing.assert_allclose(ts.predict(r_model, type="response"), expected)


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


def test_sig_stars_at_cutpoints(r_vector):
    from pymer4.tidystats.tables import _sig_stars

    expected = r_vector(
        """as.character(symnum(c(.001, .01, .05, .1), corr = FALSE, na = FALSE,
            cutpoints = c(0, .001, .01, .05, .1, 1),
            symbols = c("***", "**", "*", ".", " ")))"""
    )
    assert [_sig_stars(p) for p in [0.001, 0.01, 0.05, 0.1]] == expected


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


def test_confint_term_matches_rownames(sleep, r_vector):
    model = ts.lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    out = ts.confint(model, method="Wald", as_df=True)
    expected = r_vector(
        """rownames(confint(
            lme4::lmer(Reaction ~ Days + (1 | Subject), d), method = "Wald"))""",
        d=sleep,
    )
    assert out["term"].to_list() == expected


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


def test_r_factors_return_as_enum(r_vector):
    factor_frame = ro.r(
        'data.frame(f = factor(c("b", "a", NA), levels = c("c", "b", "a")))'
    )
    out = ts.R2polars(factor_frame)
    levels = r_vector("levels(d$f)", d=factor_frame)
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
