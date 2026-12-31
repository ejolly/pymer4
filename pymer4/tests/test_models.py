"""Tests that run on several model classes: each case against the R call it stands for."""

import re

import numpy as np
import polars as pl
import pytest
from great_tables import GT
from polars import DataFrame
from polars.testing import assert_frame_equal
from rpy2.rinterface_lib.embedded import RRuntimeError

from pymer4 import compare
from pymer4.models import glm, glmer, lm, lmer


@pytest.mark.parametrize(
    "model_class, formula, family, r_model",
    [
        (lm, "Reaction ~ Days", None, "lm(Reaction ~ Days, d)"),
        (glm, "slow ~ Days", "binomial", "glm(slow ~ Days, binomial, d)"),
        (
            lmer,
            "Reaction ~ Days + (1 | Subject)",
            None,
            "lmerTest::lmer(Reaction ~ Days + (1 | Subject), d)",
        ),
        (
            glmer,
            "slow ~ Days + (1 | Subject)",
            "binomial",
            "lme4::glmer(slow ~ Days + (1 | Subject), d, binomial)",
        ),
    ],
)
def test_anova_summary_matches_r(r_table, sleep, model_class, formula, family, r_model):
    data = sleep.with_columns(slow=(pl.col("Reaction") > 300).cast(pl.Int64))
    family = {} if family is None else {"family": family}
    m = model_class(formula, data=data, **family).fit()

    summary = m.jointtest(summary=True, auto_ss_3=False)

    expected = r_table(f"as.data.frame(broom::tidy(anova({r_model})))", d=data)
    assert_frame_equal(m.result_jointtest, expected)
    assert isinstance(summary, GT)


@pytest.mark.parametrize(
    "model_class, formula, kwargs, r_model, performance_args",
    [
        (
            lm,
            "Balance ~ Income",
            {"weights": "Education"},
            "lm(Balance ~ Income, d, weights = Education)",
            "",
        ),
        (
            glm,
            "Cards ~ Income",
            {"family": "quasipoisson"},
            "glm(Cards ~ Income, quasipoisson, d)",
            "",
        ),
        (
            lmer,
            "Balance ~ Income + (1 | Ethnicity)",
            {},
            "lmerTest::lmer(Balance ~ Income + (1 | Ethnicity), d)",
            ', estimator = "REML"',
        ),
    ],
)
def test_diagnostics_match_r(
    r_table, credit, model_class, formula, kwargs, r_model, performance_args
):
    m = model_class(formula, data=credit, **kwargs)
    m.fit()

    glance = r_table(f"as.data.frame(broom::glance({r_model}))", d=credit)
    performance = r_table(
        f"as.data.frame(performance::model_performance({r_model}{performance_args}))",
        d=credit,
    )
    duplicates = {"r_squared": "R2", "adj_r_squared": "R2_adjusted", "sigma": "Sigma"}
    glance = glance.drop(
        [name for name, kept in duplicates.items() if kept in performance.columns],
        strict=False,
    )
    expected = glance.hstack(performance.drop("AIC", "BIC", strict=False))
    assert_frame_equal(m.diagnostics, expected, check_column_order=False)


@pytest.mark.parametrize(
    "model_class, formula, r_predictions",
    [
        (
            lm,
            "Reaction ~ Days + offset(o)",
            "predict(lm(Reaction ~ Days + offset(o), d), d[c(2, 5), ])",
        ),
        (
            lmer,
            "Reaction ~ Days + offset(o) + (1 | Subject)",
            "predict(lmerTest::lmer(Reaction ~ Days + offset(o) + (1 | Subject), d), d[c(2, 5), ])",
        ),
    ],
)
def test_offset_matches_r(r_table, sleep_missing, model_class, formula, r_predictions):
    data = sleep_missing.with_columns(o=(pl.int_range(pl.len()) % 4 + 1).log())
    m = model_class(formula, data=data)
    m.fit()
    expected = r_table(r_predictions, d=data)
    np.testing.assert_allclose(m.predict(data[[1, 4]]), expected["value"])


@pytest.mark.parametrize(
    "model_class, formula",
    [(lm, "Reaction ~ Days"), (lmer, "Reaction ~ Days + (1 | Subject)")],
)
def test_bootstrap_seed_reproducible(sleep, model_class, formula):
    intervals = []
    for _ in range(2):
        m = model_class(formula, data=sleep)
        m.fit(conf_method="boot", nboot=50, seed=1)
        intervals.append(m.result_fit.select("conf_low", "conf_high"))
    assert intervals[0].equals(intervals[1])


@pytest.mark.parametrize(
    "model_class, formula, dataset, factors, new, predict_kwargs, r_code",
    [
        (
            lm,
            "mpg ~ wt + cyl",
            "mtcars",
            {"cyl": [8, 4, 6]},
            {"wt": [2.0, 3.0, 3.5], "cyl": [4, 8, 6]},
            {},
            "predict(lm(mpg ~ wt + factor(cyl, levels = c(8, 4, 6)), d), nd)",
        ),
        (
            glm,
            "am ~ wt + cyl",
            "mtcars",
            ["cyl"],
            {"wt": [2.0, 3.0, 3.5], "cyl": [4, 8, 6]},
            {},
            "predict(glm(am ~ wt + factor(cyl), binomial, d), nd, type = 'response')",
        ),
        (
            lmer,
            "Reaction ~ Days + g + (1 | Subject)",
            "sleep_g",
            ["g"],
            {"Days": [1, 2, 3], "g": ["b", "c", "a"], "Subject": [308, 309, 999]},
            {"allow_new_levels": True},
            """predict(lme4::lmer(Reaction ~ Days + factor(g) + (1 | Subject), d), nd,
                       allow.new.levels = TRUE)""",
        ),
    ],
    ids=["lm", "glm", "lmer"],
)
def test_new_data_factor_matches_r(
    request,
    r_table,
    model_class,
    formula,
    dataset,
    factors,
    new,
    predict_kwargs,
    r_code,
):
    data = request.getfixturevalue(dataset)
    new = DataFrame(new)
    family = {"family": "binomial"} if model_class is glm else {}
    m = model_class(formula, data=data, **family)
    m.set_factors(factors)
    m.fit()
    expected = r_table(r_code, d=data, nd=new)["value"]
    np.testing.assert_allclose(m.predict(new, **predict_kwargs), expected)


def test_new_data_unseen_factor_level_raises(mtcars):
    m = lm("mpg ~ wt + cyl", data=mtcars).set_factors("cyl").fit()
    with pytest.raises(RRuntimeError, match="new level"):
        m.predict(DataFrame({"wt": [2.0], "cyl": [5]}))


def test_fit_returns_model(mtcars, sleep, titanic):
    data = titanic.select("survived", "age", "pclass").drop_nulls()
    for m in [
        lm("mpg ~ wt", data=mtcars),
        glm("am ~ wt", data=mtcars, family="binomial"),
        lmer("Reaction ~ Days + (1 | Subject)", data=sleep),
        glmer("survived ~ age + (1 | pclass)", data=data, family="binomial"),
    ]:
        assert m.fit(verbose=False) is m


@pytest.mark.parametrize("kind", ["lm", "lmer"])
def test_jointtest_returns_table(r_table, sleep_g, kind):
    if kind == "lm":
        m = lm("Reaction ~ Days * g", data=sleep_g).fit(verbose=False)
        call = "emmeans::joint_tests(lm(Reaction ~ Days * g, d))"
    else:
        m = lmer("Reaction ~ Days * g + (1 | Subject)", data=sleep_g).fit(verbose=False)
        call = """emmeans::joint_tests(
            lmerTest::lmer(Reaction ~ Days * g + (1 | Subject), d),
            lmer.df = "satterthwaite")"""
    expected = r_table(f"as.data.frame({call})", d=sleep_g)
    assert_frame_equal(
        m.jointtest(), expected.rename({"model term": "term"}), check_dtypes=False
    )


@pytest.mark.parametrize(
    "kind, type, regrid",
    [
        ("glm", "response", ', regrid = "response"'),
        ("glm", "link", ""),
        ("log_lm", "response", ', regrid = "response"'),
        ("lmer", "response", ', lmer.df = "satterthwaite"'),
    ],
)
def test_emtrends_type(r_table, titanic, mtcars, cake, kind, type, regrid):
    if kind == "glm":
        data = titanic.select("survived", "age", "sex").drop_nulls()
        m = glm("survived ~ age * sex", data=data, family="binomial")
        var, by = "age", "sex"
        r_model = "glm(survived ~ age * sex, binomial, d)"
    elif kind == "log_lm":
        data = mtcars
        m = lm("log(mpg) ~ wt * factor(cyl)", data=data)
        var, by = "wt", "cyl"
        r_model = "lm(log(mpg) ~ wt * factor(cyl), d)"
    else:
        data = cake
        m = lmer("angle ~ recipe * temperature + (1 | replicate)", data=data)
        var, by = "temperature", "recipe"
        r_model = "lmerTest::lmer(angle ~ recipe * temperature + (1 | replicate), d)"
    result = m.fit(verbose=False).emtrends(var, by=by, type=type)
    expected = r_table(
        f"""m <- {r_model}
        trends <- emmeans::emtrends(m, ~{by}, var = "{var}"{regrid})
        as.data.frame(trends)[c("{var}.trend", "SE", "df")]""",
        d=data,
    )
    np.testing.assert_allclose(result.select(f"{var}_trend", "SE", "df"), expected)


@pytest.mark.parametrize("which", ["lmer", "lm"])
def test_design_matrix_before_fit(which, sleep_missing, mtcars, r_table):
    if which == "lmer":
        f, d = "Reaction ~ center(Days) + (Days | Subject)", sleep_missing
        m = lmer(f, data=d)
        prepare = ""
    else:
        f, d = "mpg ~ wt * cyl", mtcars
        m = lm(f, data=d)
        m.set_factors("cyl")
        m.set_contrasts({"cyl": "contr.sum"})
        prepare = "d$cyl <- factor(d$cyl); contrasts(d$cyl) <- contr.sum(3)"
    expected = r_table(
        f"""
        {prepare}
        f <- {f}
        as.data.frame(model.matrix(lme4::nobars(f), model.frame(lme4::subbars(f), d)))
        """,
        d=d,
    )
    np.testing.assert_allclose(m.design_matrix.to_numpy(), expected.to_numpy())


@pytest.mark.parametrize(
    "model_class, formula, data, kwargs, conf_method, r_call, r_intervals",
    [
        (
            lm,
            "Balance ~ Income + Student",
            "credit",
            {},
            "wald",
            "lm(Balance ~ Income + Student, d)",
            "confint(m)",
        ),
        (
            glm,
            "survived ~ sex + age",
            "titanic",
            {"family": "binomial"},
            "wald",
            "glm(survived ~ sex + age, binomial, d)",
            "confint.default(m)",
        ),
        (
            glm,
            "survived ~ sex + age",
            "titanic",
            {"family": "binomial"},
            "profile",
            "glm(survived ~ sex + age, binomial, d)",
            "confint(m)",
        ),
        (
            glm,
            "mpg ~ wt",
            "mtcars",
            {"family": "Gamma"},
            "wald",
            "glm(mpg ~ wt, Gamma, d)",
            "confint.default(m)",
        ),
    ],
)
def test_result_fit_matches_broom(
    request,
    r_table,
    model_class,
    formula,
    data,
    kwargs,
    conf_method,
    r_call,
    r_intervals,
):
    d = request.getfixturevalue(data)
    m = model_class(formula, data=d, **kwargs).fit(conf_method=conf_method)
    expected = r_table(
        f"""
        m <- {r_call}
        t <- as.data.frame(broom::tidy(m))
        ci <- {r_intervals}
        t$conf.low <- ci[, 1]; t$conf.high <- ci[, 2]
        t$df <- df.residual(m)
        t
        """,
        d=d,
    )
    for column in ["estimate", "std_error", "p_value", "conf_low", "conf_high"]:
        np.testing.assert_allclose(m.result_fit[column], expected[column])
    np.testing.assert_allclose(m.result_fit["statistic"], expected["statistic"])
    if kwargs.get("family") == "binomial":
        assert "df" not in m.result_fit.columns
    else:
        np.testing.assert_allclose(m.result_fit["df"], expected["df"])


@pytest.mark.parametrize(
    "model_class, r_call",
    [(lm, "lm(mpg ~ wt + I(wt * 2), d)"), (glm, "glm(mpg ~ wt + I(wt * 2), data = d)")],
)
def test_result_fit_keeps_aliased_terms(mtcars, r_table, model_class, r_call):
    m = model_class("mpg ~ wt + I(wt * 2)", data=mtcars).fit()
    expected = r_table(
        f"""
        m <- {r_call}
        t <- as.data.frame(broom::tidy(m, conf.int = TRUE))
        if (inherits(m, "glm")) {{
            ci <- confint.default(m); t$conf.low <- ci[, 1]; t$conf.high <- ci[, 2]
        }}
        t
        """,
        d=mtcars,
    )
    assert m.result_fit["term"].to_list() == expected["term"].to_list()
    aliased = m.result_fit.filter(pl.col("term") == "I(wt * 2)").drop("term")
    assert all(aliased[name].is_null().all() for name in aliased.columns)
    assert expected.filter(pl.col("term") == "I(wt * 2)")["conf_low"].is_null().all()


@pytest.mark.parametrize(
    "model_class, formula, kwargs, conf_method",
    [
        (lm, "am ~ wt", {}, "satterthwaite"),
        (glm, "am ~ wt", {"family": "binomial"}, "normal"),
        (lmer, "mpg ~ wt + (1 | cyl)", {}, "normal"),
        (glmer, "am ~ wt + (1 | cyl)", {"family": "binomial"}, "satterthwaite"),
    ],
)
def test_unknown_conf_method(mtcars, model_class, formula, kwargs, conf_method):
    with pytest.raises(ValueError, match="wald"):
        model_class(formula, data=mtcars, **kwargs).fit(conf_method=conf_method)


def _compare_row_cells(table, row):
    """Text of each cell in a row of a compare(pretty=True) table, keyed by the column's HTML id"""
    html = table.as_raw_html()
    return dict(re.findall(rf'headers="stub-{row} ([^"]+)"[^>]*>(.*?)</td>', html))


def test_compare_pretty_matches_anova_print(mtcars, sleep, r_table):
    table = compare(
        lm("mpg ~ wt + hp", data=mtcars),
        lm("mpg ~ wt + qsec", data=mtcars),
        pretty=True,
    )
    expected = r_table(
        "as.data.frame(broom::tidy(anova(lm(mpg ~ wt + hp, d), lm(mpg ~ wt + qsec, d))))",
        d=mtcars,
    )
    cells = _compare_row_cells(table, 2)
    assert cells["df_residual"] == str(int(expected["df_residual"][1]))
    assert cells["df"] == str(int(expected["df"][1])) == "0"
    # R gives no F test between models with the same residual df
    assert expected.select("statistic", "p_value").row(1) == (None, None)
    assert cells["statistic"] == cells["p_value"] == ""

    small = lmer("Reaction ~ 1 + (1 | Subject)", data=sleep).fit(verbose=False)
    big = lmer("Reaction ~ Days + (1 | Subject)", data=sleep).fit(verbose=False)
    table = compare(small, big, pretty=True)
    expected = r_table(
        """a <- lmerTest::lmer(Reaction ~ 1 + (1 | Subject), d)
        b <- lmerTest::lmer(Reaction ~ Days + (1 | Subject), d)
        as.data.frame(broom::tidy(anova(a, b)))""",
        d=sleep,
    )
    for row, deviance in enumerate(expected["minus2logL"], start=1):
        assert _compare_row_cells(table, row)["minus2logL"] == f"{deviance:.3f}"


@pytest.mark.parametrize(
    "model_class, formula, data, kwargs, conf_method, r_limits",
    [
        (lm, "mpg ~ wt", "mtcars", {}, "wald", "confint(lm(mpg ~ wt, d), level = 0.9)"),
        (
            glm,
            "am ~ wt",
            "mtcars",
            {"family": "binomial"},
            "wald",
            "confint.default(glm(am ~ wt, binomial, d), level = 0.9)",
        ),
        (
            glm,
            "am ~ wt",
            "mtcars",
            {"family": "binomial"},
            "profile",
            "confint(glm(am ~ wt, binomial, d), level = 0.9)",
        ),
        (
            lmer,
            "Reaction ~ Days + (Days | Subject)",
            "sleep",
            {},
            "satterthwaite",
            """broom.mixed::tidy(lmerTest::lmer(Reaction ~ Days + (Days | Subject), d),
                effects = "fixed", conf.int = TRUE, conf.level = 0.9
            )[c("conf.low", "conf.high")]""",
        ),
        (
            glmer,
            "am ~ wt + (1 | cyl)",
            "mtcars",
            {"family": "binomial"},
            "wald",
            """confint(lme4::glmer(am ~ wt + (1 | cyl), d, binomial),
                parm = "beta_", method = "Wald", level = 0.9)""",
        ),
    ],
    ids=["lm", "glm-wald", "glm-profile", "lmer", "glmer-wald"],
)
def test_fit_conf_level_matches_r(
    request, r_table, model_class, formula, data, kwargs, conf_method, r_limits
):
    d = request.getfixturevalue(data)
    m = model_class(formula, data=d, **kwargs).fit(
        conf_method=conf_method, conf_level=0.9, verbose=False
    )
    expected = r_table(f"as.data.frame({r_limits})", d=d)
    np.testing.assert_allclose(
        m.result_fit.select("conf_low", "conf_high").to_numpy(), expected.to_numpy()
    )


@pytest.mark.parametrize(
    "model_class, formulas, kwargs, r_models",
    [
        (
            lm,
            ["mpg ~ wt", "mpg ~ wt + hp"],
            {},
            "lm(mpg ~ wt, d), lm(mpg ~ wt + hp, d)",
        ),
        (
            lm,
            ["mpg ~ wt", "mpg ~ wt + hp", "mpg ~ wt + hp + qsec"],
            {},
            "lm(mpg ~ wt, d), lm(mpg ~ wt + hp, d), lm(mpg ~ wt + hp + qsec, d)",
        ),
        (
            glm,
            ["am ~ wt", "am ~ wt + hp"],
            {"family": "binomial"},
            "glm(am ~ wt, binomial, d), glm(am ~ wt + hp, binomial, d)",
        ),
    ],
    ids=["lm", "lm-three-models", "glm"],
)
def test_compare_tidy_matches_r(
    mtcars, r_table, model_class, formulas, kwargs, r_models
):
    models = [model_class(formula, data=mtcars, **kwargs) for formula in formulas]
    out = compare(*models, verbose=False)
    expected = r_table(f"as.data.frame(broom::tidy(anova({r_models})))", d=mtcars)
    expected = expected.drop("term")
    assert_frame_equal(out.select(expected.columns), expected)


@pytest.mark.parametrize(
    "model_class, formula",
    [(glm, "survived ~ fare"), (glmer, "survived ~ fare + (1 | pclass)")],
)
def test_summary_text_rejects_exponentiate(titanic, model_class, formula):
    model = model_class(formula, data=titanic, family="binomial")
    model.fit()
    with pytest.raises(ValueError, match="pretty=True"):
        model.summary(pretty=False, exponentiate=True)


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


@pytest.mark.parametrize("which", ["lmer", "glmer"])
def test_mixed_summary_shows_icc_r2(which, sleep, titanic, r_table):
    if which == "lmer":
        m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
        call, d = "lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)", sleep
    else:
        m = glmer("survived ~ sex + (1 | pclass)", data=titanic, family="binomial")
        m.set_factors("pclass")
        call = (
            "lme4::glmer(survived ~ sex + (1 | pclass), "
            "transform(d, pclass = factor(pclass)), family = binomial)"
        )
        d = titanic
    m.fit(verbose=False)
    expected = r_table(f"as.data.frame(performance::model_performance({call}))", d=d)
    header = m.summary(decimals=2)._heading.subtitle.text
    for column in ["ICC", "R2_marginal", "R2_conditional"]:
        assert f"{expected[column].item():.2f}" in header


@pytest.mark.parametrize(
    "model_class, formula, family, r_model, r_simulate",
    [
        (lm, "mpg ~ wt", None, "lm(mpg ~ wt, d)", ""),
        (glm, "am ~ wt", "binomial", "glm(am ~ wt, binomial, d)", ""),
        (
            lmer,
            "mpg ~ wt + (1 | cyl)",
            None,
            "lmerTest::lmer(mpg ~ wt + (1 | cyl), d)",
            ", re.form = NA",
        ),
        (
            glmer,
            "am ~ wt + (1 | cyl)",
            "binomial",
            "lme4::glmer(am ~ wt + (1 | cyl), d, binomial)",
            ", re.form = NA",
        ),
    ],
    ids=["lm", "glm", "lmer", "glmer"],
)
def test_predict_simulate_match_r(
    mtcars, r_table, model_class, formula, family, r_model, r_simulate
):
    family = {} if family is None else {"family": family}
    m = model_class(formula, data=mtcars, **family).fit(verbose=False)
    new = mtcars.head(5).with_columns(wt=pl.col("wt") + 0.5)
    # Mixed models predict with their random effects by default, as R does
    expected = r_table(f'predict({r_model}, nd, type = "response")', d=mtcars, nd=new)
    np.testing.assert_allclose(m.predict(new), expected["value"])
    # and simulate new random effects by default, as R does
    expected = r_table(
        f"as.data.frame(simulate({r_model}, nsim = 2, seed = 1{r_simulate}))", d=mtcars
    )
    assert_frame_equal(m.simulate(2, seed=1), expected)
