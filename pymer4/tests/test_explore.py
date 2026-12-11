"""Tests of ``model.explore()``: each formula against the R call it stands for."""

import re

import pytest
from polars import col
from polars.testing import assert_frame_equal
from pymer4.models import glm, lm, lmer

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


def test_explore_formula_errors(credit):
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


def test_explore_mem_satterthwaite(cake, r_table):
    model = "angle ~ recipe * temperature + (1 | recipe:replicate)"
    table = lmer(model, data=cake).fit(verbose=False).explore("temperature ~ recipe")
    call = 'emtrends(m, ~recipe, var = "temperature", lmer.df = "satterthwaite")'
    expected = r_table(fit_in_r(f"lmerTest::lmer({model}, data = d)", call), d=cake)
    columns = ["temperature_trend", "SE", "df"]
    assert_frame_equal(table.select(columns), expected.select(columns))
