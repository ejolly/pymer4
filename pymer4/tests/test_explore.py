"""Tests of ``model.explore()``: each formula against the R call it stands for."""

import re

import numpy as np
import pytest
from polars import Boolean, Series, col, when
from polars.testing import assert_frame_equal
from pymer4.models import glm, glmer, lm, lmer

CREDIT = "Balance ~ Income * Student"
PENGUIN = "body_mass_g ~ sex * species * flipper_length_mm"
CARS = "mpg ~ center(wt) + factor(cyl) + big"  # big = hp > 120, Boolean
AT = "at = list(Income = c(20, 50, 80))"


@pytest.fixture(scope="module")
def datasets(credit, penguins, mtcars):
    """The data of each model formula"""
    return {
        CREDIT: credit,
        PENGUIN: penguins.filter(col("sex") != "NA").drop_nulls(),
        CARS: mtcars.with_columns(big=col("hp") > 120),
    }


@pytest.fixture(scope="module")
def survival(titanic):
    return titanic.select("survived", "age", "sex").drop_nulls()


def fit_in_r(model, call):
    """R code that fits ``model`` as ``m``, then returns the table of ``call``"""
    return f"""
    library(emmeans); library(datawizard)
    m <- {model}
    as.data.frame(summary({call}, infer = TRUE))
    """


def test_explore_formula_errors(credit, mtcars):
    cars = lm("mpg ~ factor(cyl)", data=mtcars).fit(verbose=False)
    for formula, message in [
        ("cyl[5 - 4]", "4, 6, 8"),  # a number that is not a level: lists the levels
        ("cyl[2*4 - 6]", "quotes"),  # two numbers multiplied: which is the level?
    ]:
        with pytest.raises(ValueError, match=re.escape(message)):
            cars.explore(formula)
    m = lm(CREDIT, data=credit).fit(verbose=False)
    for formula, message in [
        ("Incme", "Income"),  # misspelled: lists the predictors
        ("Student[Yse - No]", "Yes"),  # unknown level: lists the levels
        ("Income[40 - 20]", "Income"),  # subtracting bare numbers
        ("Income + Student", "one"),  # two variables left of ~
        ("pairwise(Student) ~ Student[Yes - No]", "pairwise"),
        ("Income[", "Income["),  # not valid syntax
    ]:
        with pytest.raises(ValueError, match=re.escape(message)):
            m.explore(formula)
    # Negative and decimal values are values, not contrasts
    assert m.explore("Income[-1, 0, 1.5]")["Income"].to_list() == [-1, 0, 1.5]


@pytest.mark.parametrize(
    "model, formula, estimate, call",
    [
        (CREDIT, "Income", "Income_trend", 'emtrends(m, ~1, var = "Income")'),
        (CREDIT, "Income[20, 50, 80]", "emmean", f"emmeans(m, ~Income, {AT})"),
        (
            CREDIT,
            "Income ~ Student",
            "Income_trend",
            'emtrends(m, ~Student, var = "Income")',
        ),
        (CREDIT, "Student", "emmean", "emmeans(m, ~Student)"),
        (
            CREDIT,
            "Student[Yes]",
            "emmean",
            'emmeans(m, ~Student, at = list(Student = "Yes"))',
        ),
        (
            CREDIT,
            "Student[Yes - No] ~ Income[20, 50, 80]",
            "estimate",
            f"contrast(emmeans(m, ~Student | Income, {AT}), list(c(-1, 1)))",
        ),
        (
            PENGUIN,
            "pairwise(species)",
            "estimate",
            'contrast(emmeans(m, ~species), "pairwise")',
        ),
        (
            PENGUIN,
            "species[Gentoo - (Adelie + Chinstrap)/2]",
            "estimate",
            "contrast(emmeans(m, ~species), list(c(-.5, -.5, 1)))",
        ),
        (
            PENGUIN,
            "species ~ sex[male - female]",
            "estimate",
            "contrast(emmeans(m, ~sex | species), list(c(-1, 1)))",
        ),
        (
            PENGUIN,
            "species[Chinstrap - Adelie] ~ sex[male - female]",
            "estimate",
            "contrast(emmeans(m, ~species * sex), list(c(1, -1, 0, -1, 1, 0)))",
        ),
        (
            PENGUIN,
            "flipper_length_mm ~ species[Gentoo - Adelie]",
            "estimate",
            'contrast(emtrends(m, ~species, var = "flipper_length_mm"), list(c(-1, 0, 1)))',
        ),
        (
            PENGUIN,
            "flipper_length_mm ~ species + sex",
            "flipper_length_mm_trend",
            'emtrends(m, ~species * sex, var = "flipper_length_mm")',
        ),
        (CARS, "wt[2, 3]", "emmean", "emmeans(m, ~wt, at = list(wt = c(2, 3)))"),
        (
            CARS,
            'cyl["6" - "4"]',
            "estimate",
            "contrast(emmeans(m, ~cyl), list(c(-1, 1, 0)))",
        ),
        (
            CARS,
            "big[True - False]",
            "estimate",
            "contrast(emmeans(m, ~big), list(c(-1, 1)))",
        ),
    ],
)
def test_explore_mem_matches_emmeans(datasets, r_table, model, formula, estimate, call):
    data = datasets[model]
    table = lm(model, data=data).fit(verbose=False).explore(formula)
    expected = r_table(fit_in_r(f"lm({model}, data = d)", call), d=data)
    assert_frame_equal(table.select(estimate, "SE"), expected.select(estimate, "SE"))


@pytest.mark.parametrize(
    "formula, type, estimate, call",
    [
        (
            "sex[female] ~ age[30]",
            "response",
            "prob",
            'emmeans(m, ~sex | age, at = list(age = 30, sex = "female"), type = "response")',
        ),
        (
            "sex[male - female]",
            "response",
            "odds_ratio",
            'contrast(emmeans(m, ~sex), list("male - female" = c(-1, 1))), type = "response"',
        ),
        (
            "sex[male - female]",
            "link",
            "estimate",
            'contrast(emmeans(m, ~sex), list("male - female" = c(-1, 1)))',
        ),
        (
            "age",
            "response",
            "age_trend",
            'emtrends(m, ~1, var = "age", regrid = "response")',
        ),
    ],
)
def test_explore_mem_response_scale(survival, r_table, formula, type, estimate, call):
    model = "survived ~ age * sex"
    m = glm(model, data=survival, family="binomial").fit(verbose=False)
    table = m.explore(formula, how="mem", type=type)
    fit = f"glm({model}, data = d, family = binomial)"
    expected = r_table(fit_in_r(fit, call), d=survival)
    columns = [estimate, "SE"]
    if "contrast" in expected.columns:
        columns.append("contrast")  # an odds ratio is labelled "male / female"
    assert_frame_equal(
        table.select(columns), expected.select(columns), categorical_as_str=True
    )


def test_slopes_at_levels_of_factor_call(mtcars, r_table):
    # emtrends(at = list(cyl = c(6, 4))) gives a slope of 494 labelled 6 in R, so
    # compare with the rows of the full grid for those levels
    model = "mpg ~ wt * factor(cyl)"
    m = lm(model, data=mtcars).fit(verbose=False)
    call = 'emtrends(m, ~cyl, var = "wt")[c(2, 1)]'
    expected = r_table(fit_in_r(f"lm({model}, data = d)", call), d=mtcars)
    for table in [
        m.explore("wt ~ cyl[6, 4]"),
        m.emtrends("wt", by="cyl", at={"cyl": [6, 4]}, infer=True),
    ]:
        assert table["cyl"].cast(str).to_list() == ["6", "4"]
        columns = ["wt_trend", "SE", "lower_CL", "upper_CL", "p_value"]
        assert_frame_equal(table.select(columns), expected.select(columns))

    # Text levels keep the order asked for too
    m = lm(model, data=mtcars.with_columns(col("cyl").cast(str))).fit(verbose=False)
    call = 'emtrends(m, ~cyl, var = "wt")[c(3, 1)]'
    expected = r_table(fit_in_r(f"lm({model}, data = d)", call), d=mtcars)
    table = m.emtrends("wt", by="cyl", at={"cyl": ["8", "4"]}, infer=True)
    assert table["cyl"].cast(str).to_list() == ["8", "4"]
    assert_frame_equal(table.select(columns), expected.select(columns))


def test_empredict_at_levels_of_factor_call(mtcars, r_table):
    # ref_grid(at = list(dose = c(2.5, 0.5))) labels the levels 2 and 0 in R, so
    # compare with the rows of the full grid for those levels
    model = "mpg ~ wt + factor(dose)"
    data = mtcars.with_columns(dose=Series([0.5, 1, 2.5, 1000] * 8))
    m = lm(model, data=data).fit(verbose=False)
    table = m.empredict({"dose": [2.5, 0.5]})
    expected = r_table(
        f"""
        m <- lm({model}, data = d)
        as.data.frame(summary(emmeans::ref_grid(m)[c(3, 1)], infer = c(TRUE, FALSE)))
        """,
        d=data,
    )
    columns = ["dose", "prediction", "SE", "lower_CL", "upper_CL"]
    assert_frame_equal(table.select(columns), expected.select(columns))


def test_emmeans_at_factor_with_space(mtcars, r_table):
    # A declared factor whose name has a space, with at= on a factor() term
    data = mtcars.with_columns(col("gear").cast(str).alias("my col"))
    m = lm("mpg ~ wt + factor(cyl) + `my col`", data=data)
    m = m.set_factors("my col").fit(verbose=False)
    table = m.emmeans("my col", at={"cyl": [8, 4]})
    expected = r_table(
        """
        d$cyl <- factor(d$cyl)
        m <- lm(mpg ~ wt + cyl + `my col`, data = d)
        as.data.frame(emmeans::emmeans(m, "my col", at = list(cyl = c("8", "4"))))
        """,
        d=data,
    )
    columns = ["emmean", "SE", "lower_CL", "upper_CL"]
    assert_frame_equal(table.select(columns), expected.select(columns))


def test_emmeans_options_at_levels_of_factor_call(mtcars, r_table):
    # Options that act while emmeans makes its grid, with at= on factor() terms,
    # against R with cyl as a factor column
    data = mtcars.with_columns(col("gear").cast(str))
    at = {"cyl": [8, 4]}
    poly = lm("mpg ~ poly(wt, 2) * factor(cyl)", data=data).fit(verbose=False)
    m = lm("mpg ~ wt * factor(cyl) + hp + gear", data=data).fit(verbose=False)
    for table, model, call in [
        (
            poly.emtrends("wt", by="cyl", at=at, **{"max.degree": 2}),
            "mpg ~ poly(wt, 2) * cyl",
            'emtrends(m, "cyl", var = "wt", at = A, max.degree = 2)',
        ),
        (
            m.emmeans("cyl", at=at, nuisance="gear", weights="proportional"),
            "mpg ~ wt * cyl + hp + gear",
            'emmeans(m, "cyl", at = A, nuisance = "gear", weights = "proportional")',
        ),
        (
            m.emmeans("cyl", at=at, counterfactuals="cyl"),
            "mpg ~ wt * cyl + hp + gear",
            'emmeans(m, "cyl", at = A, counterfactuals = "cyl")',
        ),
    ]:
        expected = r_table(
            f"""
            library(emmeans)
            d$cyl <- factor(d$cyl)
            A <- list(cyl = c("8", "4"))
            m <- lm({model}, data = d)
            as.data.frame({call})
            """,
            d=data,
        )
        estimate = table.columns[table.columns.index("SE") - 1]
        np.testing.assert_allclose(
            table.select(estimate, "SE"), expected.select(estimate, "SE")
        )


def test_at_unknown_level_of_factor_call(mtcars):
    # R's emmeans(at = list(cyl = c("4", "5"))) on a factor column raises
    # "factor cyl has new levels 5"
    m = lm("mpg ~ wt * factor(cyl)", data=mtcars).fit(verbose=False)
    for method in [
        lambda: m.emmeans("cyl", at={"cyl": [4, 5]}),
        lambda: m.emtrends("wt", by="cyl", at={"cyl": [5]}),
    ]:
        with pytest.raises(ValueError, match="factor cyl has new level.* 5"):
            method()


def test_explore_mem_satterthwaite(cake, r_table):
    model = "angle ~ recipe * temperature + (1 | recipe:replicate)"
    table = lmer(model, data=cake).fit(verbose=False).explore("temperature ~ recipe")
    call = 'emtrends(m, ~recipe, var = "temperature", lmer.df = "satterthwaite")'
    expected = r_table(fit_in_r(f"lmerTest::lmer({model}, data = d)", call), d=cake)
    columns = ["temperature_trend", "SE", "df"]
    assert_frame_equal(table.select(columns), expected.select(columns))


def test_explore_weights(mtcars, r_table):
    model = "mpg ~ wt * cyl + am"
    data = mtcars.with_columns(col("cyl", "am").cast(str))
    m = lm(model, data=data).fit(verbose=False)
    call = 'emmeans(m, "am", weights = "proportional")'
    expected = r_table(fit_in_r(f"lm({model}, data = d)", call), d=data)
    columns = ["emmean", "SE", "df"]
    table = m.explore("am", weights="proportional")
    assert_frame_equal(table.select(columns), expected.select(columns))
    with pytest.raises(ValueError, match="weights.*mem"):
        m.explore("am", how="ame", weights="proportional")


LOGIT = "survived ~ age * sex + fare + pclass"
CARS_LM = "mpg ~ center(wt) + factor(cyl)"
LOGIT_GLMER = "survived ~ age * sex + (1 | pclass)"


@pytest.mark.parametrize(
    "model, how, formula, estimate, call",
    [
        (
            LOGIT,
            "auto",
            "sex",
            "prob",
            'avg_predictions(m, variables = "sex", by = "sex")',
        ),
        (
            LOGIT,
            "auto",
            "age[20, 40]",
            "prob",
            'avg_predictions(m, variables = list(age = c(20, 40)), by = "age")',
        ),
        (
            LOGIT,
            "auto",
            "sex[male - female]",
            "estimate",
            """avg_predictions(m, variables = "sex", by = "sex",
                hypothesis = matrix(c(-1, 1)))""",
        ),
        (LOGIT, "auto", "age", "age_trend", 'avg_slopes(m, variables = "age")'),
        (
            LOGIT,
            "auto",
            "age ~ sex",
            "age_trend",
            """avg_slopes(m, variables = "age", by = "sex", newdata = datagrid(
                model = m, sex = c("female", "male"), grid_type = "counterfactual"))""",
        ),
        (
            CARS_LM,
            "ame",
            'cyl["6" - "4"]',
            "estimate",
            """avg_predictions(m, variables = list(cyl = c(4, 6, 8)), by = "cyl",
                hypothesis = matrix(c(-1, 1, 0)))""",
        ),
        (
            CARS_LM,
            "ame",
            "wt[2, 3]",
            "emmean",
            'avg_predictions(m, variables = list(wt = c(2, 3)), by = "wt")',
        ),
        (
            LOGIT_GLMER,
            "auto",
            "sex",
            "prob",
            'avg_predictions(m, variables = "sex", by = "sex")',
        ),
    ],
)
def test_explore_ame_matches_marginaleffects(
    titanic, mtcars, r_table, model, how, formula, estimate, call
):
    if model == CARS_LM:
        data, m, fit_call = mtcars, lm(model, data=mtcars), f"lm({model}, data = d)"
    else:
        # Missing ages are kept, so R drops those rows
        data = titanic.select("survived", "age", "sex", "fare", "pclass")
        model_class, r_name = (
            (glmer, "lme4::glmer") if model == LOGIT_GLMER else (glm, "glm")
        )
        m = model_class(model, data=data, family="binomial")
        fit_call = f"{r_name}({model}, data = d, family = binomial)"
    table = m.fit(verbose=False).explore(formula, how=how)
    expected = r_table(
        f"""
        library(marginaleffects); library(datawizard)
        m <- {fit_call}
        as.data.frame({call})[c("estimate", "std.error")]
        """,
        d=data,
    )
    assert_frame_equal(
        table.select(estimate, "SE"),
        expected.rename({"estimate": estimate, "std_error": "SE"}),
    )


def test_explore_ame_skips_rows_without_weights(mtcars, r_table):
    model = "mpg ~ wt + hp * gear_f"
    data = mtcars.with_columns(
        gear_f=col("gear").cast(str),
        w=when(col("qsec") > 17).then(col("qsec")),  # missing in the other rows
    )
    m = lm(model, data=data, weights="w").fit(verbose=False)
    for formula, estimate, call in [
        ("gear_f", "emmean", 'avg_predictions(m, variables = "gear_f", by = "gear_f")'),
        ("hp", "hp_trend", 'avg_slopes(m, variables = "hp")'),
    ]:
        expected = r_table(
            f"""
            library(marginaleffects)
            m <- lm({model}, data = d, weights = w)
            as.data.frame({call})[c("estimate", "std.error")]
            """,
            d=data,
        )
        table = m.explore(formula, how="ame")
        np.testing.assert_allclose(table.select(estimate, "SE"), expected)

    # Slopes within levels, whose rows datagrid() makes; a glm's slopes differ by row
    model = "carb ~ wt + hp * gear_f"
    m = glm(model, data=data, weights="w", family="poisson").fit(verbose=False)
    expected = r_table(
        f"""
        library(marginaleffects)
        m <- glm({model}, data = d, weights = w, family = poisson)
        grid <- datagrid(model = m, newdata = d[!is.na(d$w), ],
                         gear_f = c("3", "4"), grid_type = "counterfactual")
        table <- avg_slopes(m, variables = "hp", by = "gear_f", newdata = grid)
        as.data.frame(table)[c("estimate", "std.error")]
        """,
        d=data,
    )
    table = m.explore("hp ~ gear_f", how="ame")
    np.testing.assert_allclose(table.select("hp_trend", "SE"), expected)


def test_explore_ame_logical_predictor_matches_mem_types(mtcars):
    m = lm("mpg ~ wt + big", data=mtcars.with_columns(big=col("hp") > 150))
    m.fit(verbose=False)
    ame = m.explore("big", how="ame")
    mem = m.explore("big", how="mem")
    assert ame["big"].dtype == mem["big"].dtype == Boolean
    assert ame["big"].to_list() == mem["big"].to_list()


def test_explore_ame_predictor_named_model(mtcars):
    # marginaleffects mistakes the column for an argument and gives wrong means
    data = mtcars.with_columns(model=col("cyl").cast(str))
    m = glm("am ~ wt + model", data=data, family="binomial").fit(verbose=False)
    with pytest.raises(ValueError, match="'model'.*how=\"mem\""):
        m.explore("wt")


def test_explore_ame_unused_reserved_name(survival, r_table):
    # marginaleffects refuses data with a column named group
    data = survival.with_columns(group=col("age") > 30)
    m = glm("survived ~ sex + age", data=data, family="binomial").fit(verbose=False)
    expected = r_table(
        """
        library(marginaleffects)
        m <- glm(survived ~ sex + age, data = d, family = binomial)
        table <- avg_predictions(m, variables = "sex", by = "sex")
        as.data.frame(table)[c("estimate", "std.error")]
        """,
        d=survival,
    )
    np.testing.assert_allclose(m.explore("sex").select("prob", "SE"), expected)


@pytest.mark.parametrize(
    "name",
    [
        "group",
        "type",
        "contrast_level",
        "df",
        "rowid",
        "predicted",
        "tmp_idx",
        "newdata",
        "marginaleffects_internal",
    ],
)
def test_explore_ame_reserved_name_in_formula(survival, name):
    # marginaleffects refuses group; type and contrast_level give wrong slopes
    data = survival.rename({"sex": name})
    m = glm(f"survived ~ {name} + age", data=data, family="binomial").fit(verbose=False)
    with pytest.raises(ValueError, match=f"'{name}'.*how=\"mem\""):
        m.explore("age")


def test_explore_ame_p_adjust(titanic, r_table):
    model = "survived ~ sex * pclass + age"
    data = (
        titanic.select("survived", "sex", "pclass", "age")
        .drop_nulls()
        .with_columns(col("pclass").cast(str))
    )
    m = glm(model, data=data, family="binomial").fit(verbose=False)
    table = m.explore("pairwise(pclass) ~ sex", p_adjust="holm")
    expected = r_table(
        f"""
        library(marginaleffects)
        m <- glm({model}, data = d, family = binomial)
        # Rows are female 1, 2, 3 then male 1, 2, 3
        pairs <- cbind(c(1, -1, 0), c(1, 0, -1), c(0, 1, -1))
        contrasts <- avg_predictions(
            m, variables = c("sex", "pclass"), by = c("sex", "pclass"),
            hypothesis = cbind(rbind(pairs, 0 * pairs), rbind(0 * pairs, pairs))
        )
        p <- contrasts$p.value
        c(p.adjust(p[1:3], "holm"), p.adjust(p[4:6], "holm"))
        """,
        d=data,
    )
    np.testing.assert_allclose(table["p_value"], expected["value"])


@pytest.mark.parametrize(
    "method, r_method", [("hochberg", "hochberg"), ("BY", "BY"), ("bonf", "bonferroni")]
)
def test_explore_ame_p_adjust_matches_p_adjust(titanic, method, r_method):
    import rpy2.robjects as ro

    data = (
        titanic.select("survived", "sex", "pclass", "age")
        .drop_nulls()
        .with_columns(col("pclass").cast(str))
    )
    m = glm("survived ~ sex * pclass + age", data=data, family="binomial")
    m.fit(verbose=False)
    contrast = "pairwise(pclass) ~ sex"
    table = m.explore(contrast, how="ame", p_adjust=method)
    unadjusted = m.explore(contrast, how="ame", p_adjust="none")
    p_adjust = ro.r["p.adjust"]
    expected = [
        p
        for _, group in unadjusted.group_by("sex", maintain_order=True)
        for p in p_adjust(ro.FloatVector(group["p_value"]), method=r_method)
    ]
    np.testing.assert_allclose(table["p_value"], expected)


def test_explore_ame_intervals(survival, r_table):
    # Intervals are computed in log-odds and converted, so they stay between 0 and 1
    model = "survived ~ age * sex"
    m = glm(model, data=survival, family="binomial").fit(verbose=False)
    table = m.explore("sex ~ age[5, 80]")
    expected = r_table(
        f"""
        library(marginaleffects)
        m <- glm({model}, data = d, family = binomial)
        # by = age, then sex gives explore()'s row order
        as.data.frame(avg_predictions(
            m, variables = list(age = c(5, 80), sex = c("female", "male")),
            by = c("age", "sex"),
            hypothesis = function(x) data.frame(term = 1:4, estimate = qlogis(x$estimate)),
            transform = plogis
        ))[c("estimate", "conf.low", "conf.high")]
        """,
        d=survival,
    )
    np.testing.assert_allclose(table.select("prob", "asymp_LCL", "asymp_UCL"), expected)


def test_explore_ame_glmer_intervals(titanic, r_table):
    # As for a glm, intervals are computed in log-odds and converted
    data = titanic.select("survived", "age", "sex", "pclass").drop_nulls()
    m = glmer(LOGIT_GLMER, data=data, family="binomial").fit(verbose=False)
    table = m.explore("sex", how="ame")
    expected = r_table(
        f"""
        library(marginaleffects)
        m <- lme4::glmer({LOGIT_GLMER}, data = d, family = binomial)
        as.data.frame(avg_predictions(
            m, variables = list(sex = c("female", "male")), by = "sex",
            hypothesis = function(x) data.frame(term = 1:2, estimate = qlogis(x$estimate)),
            transform = plogis
        ))[c("estimate", "conf.low", "conf.high")]
        """,
        d=data,
    )
    np.testing.assert_allclose(table.select("prob", "asymp_LCL", "asymp_UCL"), expected)


@pytest.mark.parametrize(
    "formula, estimate, call",
    [
        (
            "Days[2, 5]",
            "emmean",
            'avg_predictions(m, variables = list(Days = c(2, 5)), by = "Days")',
        ),
        ("Days", "Days_trend", 'avg_slopes(m, variables = "Days")'),
    ],
    ids=["means", "slope"],
)
def test_explore_ame_lmer_z_tests(sleep, r_table, formula, estimate, call):
    # marginaleffects' z intervals, not the Satterthwaite df of how="mem"
    model = "Reaction ~ Days + (Days | Subject)"
    m = lmer(model, data=sleep).fit(verbose=False)
    table = m.explore(formula, how="ame")
    expected = r_table(
        f"""
        m <- lmerTest::lmer({model}, d)
        t <- as.data.frame(marginaleffects::{call})
        t[c("estimate", "std.error", "conf.low", "conf.high")]
        """,
        d=sleep,
    )
    np.testing.assert_allclose(
        table.select(estimate, "SE", "asymp_LCL", "asymp_UCL"), expected
    )
    assert (table["df"] == float("inf")).all()


@pytest.mark.parametrize(
    "method, r_method", [("trt_vs_ctrl", "trt.vs.ctrl"), ("del_eff", "del.eff")]
)
def test_explore_mem_contrast_with_underscores(mtcars, r_table, method, r_method):
    model = "mpg ~ factor(cyl)"
    table = lm(model, data=mtcars).fit(verbose=False).explore(f"{method}(cyl)")
    call = f'contrast(emmeans(m, "cyl"), "{r_method}")'
    expected = r_table(fit_in_r(f"lm({model}, data = d)", call), d=mtcars)
    assert_frame_equal(
        table.select("estimate", "SE"), expected.select("estimate", "SE")
    )


@pytest.mark.parametrize("how", ["mem", "ame"])
def test_explore_unknown_contrast_method(mtcars, how):
    m = lm("mpg ~ factor(cyl)", data=mtcars).fit(verbose=False)
    with pytest.raises(ValueError, match="no contrast method named 'foo'"):
        m.explore("foo(cyl)", how=how)


@pytest.mark.parametrize(
    "model, formula, call",
    [
        ("mpg ~ factor(am)", "am[1 - 0]", 'contrast(emmeans(m, "am"), list(c(-1, 1)))'),
        (
            "mpg ~ factor(cyl)",
            "cyl[(4 + 6)/2 - 8]",
            'contrast(emmeans(m, "cyl"), list(c(0.5, 0.5, -1)))',
        ),
    ],
)
def test_explore_numeric_levels_without_quotes(mtcars, r_table, model, formula, call):
    table = lm(model, data=mtcars).fit(verbose=False).explore(formula)
    expected = r_table(fit_in_r(f"lm({model}, data = d)", call), d=mtcars)
    assert_frame_equal(
        table.select("estimate", "SE"), expected.select("estimate", "SE")
    )
