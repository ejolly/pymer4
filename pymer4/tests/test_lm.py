import re
from datetime import date

import numpy as np
from pymer4.models import lm, glm, lmer, glmer
from pymer4 import compare
from pymer4.tidystats import emtrends
from great_tables import GT
import polars as pl
from polars import DataFrame, String, Float64, Int64, col, selectors as cs
from polars.testing import assert_frame_equal
import pytest
from rpy2.rinterface_lib.embedded import RRuntimeError
import rpy2.robjects as ro


def test_model_basics(credit):
    # Model stores data
    m = lm("Balance ~ Income", data=credit)
    assert m.data.width == 11

    # Fitting model adds output of augment()
    m.fit()
    assert m.data.width == 17

    # Summary is a Great Table
    assert isinstance(m.summary(), GT)

    # But coef is a DataFrame
    assert isinstance(m.result_fit, DataFrame)

    # We can get the summary table during fit instead
    assert isinstance(m.fit(summary=True), GT)

    # Parameters are now a polars DataFrame
    assert isinstance(m.params, DataFrame)

    # Anova
    m.anova()
    assert isinstance(m.result_anova, DataFrame)
    assert isinstance(m.summary_jointtest(), GT)

    # Bootstrapped CI summary
    prev_result_fit = m.result_fit
    m.fit(conf_method="boot")
    assert not prev_result_fit.select("conf_low", "conf_high").equals(
        m.result_fit.select("conf_low", "conf_high")
    )

    # We can optionally return bootstrapped coefficients as a DataFrame
    m.fit(conf_method="boot", save_boots=True)
    assert m.result_boots.height == 1000


@pytest.mark.parametrize("transform", ["center", "standardize", "normalize", "rescale"])
def test_datawizard_transforms_take_raw_values(r_table, mtcars, transform):
    m = lm(f"mpg ~ {transform}(wt) * cyl", data=mtcars)
    m.set_factors("cyl")
    m.fit()
    raw_model = "m <- lm(mpg ~ wt * factor(cyl), d)"

    expected = r_table(f"{{{raw_model}; predict(m, d[3, ])}}", d=mtcars)
    np.testing.assert_allclose(m.predict(mtcars[[2]]), expected["value"])

    expected = r_table(
        f"{{{raw_model}; predict(m, data.frame(wt = 3, cyl = 4))}}", d=mtcars
    )
    prediction = m.empredict({"wt": [3], "cyl": "4"})["prediction"]
    np.testing.assert_allclose(prediction, expected["value"])

    expected = r_table(
        f"{{{raw_model}; predict(m, data.frame(wt = 3, cyl = c(4, 6, 8)))}}", d=mtcars
    )
    means = m.emmeans("cyl", at={"wt": 3})["emmean"]
    np.testing.assert_allclose(means, expected["value"])


def test_methods_equal_formula_calls(r_table, mtcars, sample_data, capsys):
    m = lm("mpg ~ wt + cyl", data=mtcars)
    m.set_factors({"cyl": [8, 4, 6]})
    m.set_contrasts({"cyl": "contr.sum"})
    m.fit()
    expected = r_table(
        """coef(lm(mpg ~ wt + C(factor(cyl, levels = c(8, 4, 6)), contr.sum), d))""",
        d=mtcars,
    )["value"]
    np.testing.assert_allclose(m.params["estimate"], expected)

    m.show_factors()
    assert capsys.readouterr().out == "{'cyl': ['8', '4', '6']}\n"

    with pytest.raises(ValueError):
        m.set_factors({"nope": [1]})

    # Levels given as strings are cast to the float column's type, so every row is used
    m = lm("DV ~ IV3", data=sample_data)
    m.set_factors({"IV3": ["0.5", "1.0", "1.5"]})
    m.fit()
    assert m.result_fit_stats["nobs"].item() == sample_data.height


def test_model_comparison(credit):
    null_model = lm("Balance ~ 1", data=credit)
    full_model = lm("Balance ~ Income", data=credit)

    # Model comparison will automatically call .fit()
    out = compare(null_model, full_model, pretty=True)
    assert isinstance(out, GT)

    table = compare(null_model, full_model)
    assert isinstance(table, DataFrame)

    # And handle cases where some models are fit and others aren't
    null_model = lm("Balance ~ 1", data=credit)
    full_model = lm("Balance ~ Income", data=credit)
    full_model.fit()

    out = compare(null_model, full_model, pretty=True)
    assert isinstance(out, GT)

    # Or fit via different methods
    null_model = lm("Balance ~ 1", data=credit)
    full_model = lm("Balance ~ Income", data=credit)
    null_model.fit()
    full_model.fit(conf_method="boot")

    out = compare(null_model, full_model)
    assert isinstance(out, DataFrame)


def test_factors_and_default_R_contrasts(chickweight, capsys):
    # For testing purposes we'll cast an integer to float and recover it
    df = chickweight.with_columns(col("Time").cast(float))

    # By default numeric Python types are treated as numeric R types
    # and thus continuous predictors
    # time is float and diet is int
    model = lm("weight ~ Time * Diet", data=df)
    assert model.data["Time"].dtype == Float64
    assert model.data["Diet"].dtype == Int64

    model.fit()
    assert model.result_fit.height == 4

    model.anova()
    cont_anova = model.result_anova
    cont_design = model.design_matrix

    # But we can request factors, which R makes from the columns when fitting.
    # The data keeps its types and no coding is set, so R uses its default
    capsys.readouterr()
    model.set_factors(["Diet", "Time"])
    assert model.data["Time"].dtype == Float64
    assert model.data["Diet"].dtype == Int64
    model.show_factors()
    times = ["0", "2", "4", "6", "8", "10", "12", "14", "16", "18", "20", "21"]
    assert (
        capsys.readouterr().out
        == f"{{'Time': {times}, 'Diet': ['1', '2', '3', '4']}}\n"
    )
    model.show_contrasts()
    default = "{'Time': 'contr.treatment', 'Diet': 'contr.treatment'}\n"
    assert capsys.readouterr().out == default

    # And now estimates a different number of parameters
    model.fit()
    assert model.result_fit.height == 48

    model.anova()
    fac_anova = model.result_anova
    # Which is reflected in the model's design matrix
    assert not fac_anova.equals(cont_anova)
    assert not model.design_matrix.equals(cont_design)
    dummy_design = model.design_matrix

    # Change contrasts from dummy/treatment to poly
    model.set_contrasts({"Diet": "contr.poly", "Time": "contr.poly"})
    model.fit()
    assert not model.design_matrix.equals(dummy_design)

    # And back to dummy/treatment to verify it's the default
    model.set_contrasts({"Diet": "contr.treatment", "Time": "contr.treatment"})
    model.fit()
    assert model.design_matrix.equals(dummy_design)

    # Without factors the predictors are continuous again
    model.unset_factors()
    assert model.data["Time"].dtype == Float64
    assert model.data["Diet"].dtype == Int64
    model.fit()
    assert model.design_matrix.equals(cont_design)


def test_factor_levels_and_planned_contrasts(poker, capsys):
    good_mean = poker.filter(col("hand") == "good").select("balance").mean().item()
    bad_mean = poker.filter(col("hand") == "bad").select("balance").mean().item()
    neutral_mean = (
        poker.filter(col("hand") == "neutral").select("balance").mean().item()
    )

    # Let's say we want 'hand' to be treated as a factor with 3 levels
    # Fitting this model will have unpredictable behavior
    # if levels of hand are numbers R will treat it continuously
    # if levels of hand are strings R will treat it categorically
    model = lm("balance ~ hand", data=poker)
    assert isinstance(model.data["hand"].dtype, String)

    # Instead explicitly set the factors, which R makes from the column when
    # fitting; the data is not changed
    model.set_factors("hand")
    assert isinstance(model.data["hand"].dtype, String)
    # and the default factor levels are alphabetical
    default_order = ["bad", "good", "neutral"]

    model.show_factors()
    assert capsys.readouterr().out == f"{{'hand': {default_order}}}\n"

    model.fit()
    # Emmeans will also use the specified level order
    assert model.emmeans("hand")["hand"].to_list() == default_order

    # By default b0 = bad, b1 = good-bad, b2 = neutral-bad
    assert np.allclose(model.params.select("estimate")[0, 0], bad_mean)
    assert np.allclose(model.params.select("estimate")[1, 0], good_mean - bad_mean)
    assert np.allclose(model.params.select("estimate")[2, 0], neutral_mean - bad_mean)

    # We can also re-order factor levels by using a dictionary instead
    # If we don't unset factors first we'll get an error
    # with pytest.raises(ValueError):
    #     model.set_factors({"hand": ["good", "bad", "neutral"]})

    # model.unset_factors()
    model.set_factors({"hand": ["good", "bad", "neutral"]})
    model.show_factors()
    assert capsys.readouterr().out == "{'hand': ['good', 'bad', 'neutral']}\n"
    model.fit()
    assert model.emmeans("hand")["hand"].to_list() == ["good", "bad", "neutral"]
    assert np.allclose(model.params.select("estimate")[1, 0], bad_mean - good_mean)

    # Changing the default contrast type will also respect the level order
    # bad < neutral < good
    # model.unset_factors()
    model.set_factors({"hand": ["bad", "neutral", "good"]})
    model.set_contrasts({"hand": "contr.poly"})
    model.fit()

    # Check against the linear combination of means
    # One row per level: the distinct rows of the design matrix
    contrast_weights = (
        model.design_matrix.select("hand.L")
        .unique(maintain_order=True)
        .to_numpy()
        .squeeze()
    )
    lin_poly = np.dot(contrast_weights, [bad_mean, neutral_mean, good_mean])
    assert np.allclose(model.params.select("estimate")[1, 0], lin_poly)

    # We can also specify custom contrasts in terms of cell means and they'll
    # be convert to R contrast codes for us
    # model.unset_factors()
    model.set_factors({"hand": ["bad", "neutral", "good"]})
    model.set_contrasts({"hand": [-1, 0, 1]}, normalize=True)
    model.fit()
    assert np.allclose(model.params.select("estimate")[1, 0], lin_poly)

    # If we don't normalize then we'll just use the raw contrast values
    model.set_contrasts({"hand": [-1, 0, 1]}, normalize=False)
    model.fit()
    raw_lin_con = np.dot([-1, 0, 1], [bad_mean, neutral_mean, good_mean])
    assert np.allclose(model.params.select("estimate")[1, 0], raw_lin_con)

    # We can also set multiple, potentially non-orthgonal contrasts
    model.set_contrasts({"hand": np.array([[-1, 0, 1], [-1, 1, 0]])}, normalize=False)
    model.fit()
    assert np.allclose(model.params.select("estimate")[1, 0], good_mean - bad_mean)
    assert np.allclose(model.params.select("estimate")[2, 0], neutral_mean - bad_mean)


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


def test_summary_of_saturated_lm():
    m = lm("y ~ x", data=DataFrame({"x": [1.0, 2.0], "y": [1.0, 3.0]}))
    m.fit()
    assert isinstance(m.summary(), GT)


def test_unbalanced_anova(poker):
    df_unbalanced = poker[10:, :]
    m = lm("balance ~ hand+skill", data=df_unbalanced)
    m.set_factors(["hand", "skill"])

    m.fit()
    # Unbalanced designs will differ between type I and type III SS
    m.anova()
    typ3 = m.result_anova
    m.anova(auto_ss_3=False)
    typ1 = m.result_anova
    assert not typ3.equals(typ1)

    # And the order of terms will matter for type I SS
    m_flip = lm("balance ~ skill+hand", data=df_unbalanced)
    m_flip.set_factors(["skill", "hand"])
    m_flip.fit()
    m_flip.anova()
    typ3_flip = m_flip.result_anova
    m_flip.anova(auto_ss_3=False)
    typ1_flip = m_flip.result_anova
    assert not typ3_flip.equals(typ1_flip)

    # However order doesn't matter for type III SS
    assert np.allclose(
        typ3[:, 1:].to_numpy(), typ3_flip.sort(by="term")[:, 1:].to_numpy()
    )


def test_categorical_emmeans(poker, sleep):
    # hand: [bad, good, neutral]
    # skill: [average, expert]
    m = lm("balance ~ hand*skill", data=poker)
    m.set_factors(["hand", "skill"])
    m.fit()

    # We can get estimated marginal means aka "cell means" for each combination of factors
    emms = m.emmeans("hand", by="skill").sort(by=["hand", "skill"])
    assert emms.shape == (6, 7)

    # Compare them to the actual cell means
    cell_means = (
        poker.group_by(["hand", "skill"])
        .agg(col("balance").mean())
        .sort(by=["hand", "skill"])
    )
    assert np.allclose(emms["emmean"].to_numpy(), cell_means["balance"].to_numpy())

    # We can also get all pairwise contrasts between levels of a factor
    # [bad-good, bad-neutral, good-neutral] within [average, expert]
    contrasts = m.emmeans("hand", by="skill", contrasts="pairwise")
    assert contrasts.shape == (6, 9)

    # average - expert within [bad, good, neutral]
    contrasts = m.emmeans("skill", by="hand", contrasts="pairwise")
    assert contrasts.shape == (3, 9)

    # We can also run custom contrasts
    # Levels correspond to order of factors levels which is alphabetical by default
    # bad: -1, good: 0, neutral: 1
    custom = m.emmeans("hand", contrasts={"bad_neutral_good_linear": [-1, 1, 0]})
    contrast = custom["estimate"].item()

    # Check against manually computing contrast using marginal means
    emms = m.emmeans("hand")
    assert np.allclose(contrast, np.dot(emms["emmean"].to_numpy(), [-1, 1, 0]))

    # Same but use cell means
    means = (
        poker.group_by("hand")
        .agg(col("balance").mean())
        .sort(by="hand")
        .select("balance")
        .to_numpy()
        .squeeze()
    )
    assert np.allclose(contrast, np.dot(means, [-1, 1, 0]))

    # Contrast with many levels
    model = lm("Reaction ~ Days", data=sleep)
    model.set_factors("Days")
    model.fit()
    assert model.result_fit.height == 10

    # Custom contrast == 1st beta
    contrast = model.emmeans(
        "Days", contrasts={"first_vs_second": [-1, 1, 0, 0, 0, 0, 0, 0, 0, 0]}
    )
    assert np.allclose(model.result_fit[1, "estimate"], contrast["estimate"].item())


def test_mixed_emmeans(credit):
    # Cell means marginalizing over continuous variable
    # Because groups are not balanced and we have an interaction we do not expect these to be the same as the predicted/estimated marginal means!
    yes_mean = credit.filter(col("Student") == "Yes").select("Balance").mean().item()
    no_mean = credit.filter(col("Student") == "No").select("Balance").mean().item()

    # Uncentered continuous predictor + treatment coded 2-level factor
    # b0 = mean for Student=No when Income=0
    # b1 = Income slope for Student=No
    # b2 = difference between Student=Yes - Student=No when Income=0
    # b3 = difference in Income slope for Student=Yes - Student=No
    model = lm("Balance ~ Income*Student", data=credit)
    model.set_factors("Student")
    model.fit()

    # Factor marginal estimates:
    # emmeans holds continuous covariates at their means
    marginal_means = model.emmeans("Student")
    marginal_mean_diff = model.emmeans("Student", contrasts="pairwise")
    no_mean = marginal_means.filter(col("Student") == "No").select("emmean").item()
    yes_mean = marginal_means.filter(col("Student") == "Yes").select("emmean").item()
    yes_minus_no = yes_mean - no_mean
    no_minus_yes = no_mean - yes_mean
    assert marginal_means.shape == (2, 6)

    # Continuous marginal slopes:
    # emmeans uses evenly weighted sum coding for factors
    marginal_slopes = model.emtrends("Income", by="Student")
    no_slope = (
        marginal_slopes.filter(col("Student") == "No").select("Income_trend").item()
    )
    yes_slope = (
        marginal_slopes.filter(col("Student") == "Yes").select("Income_trend").item()
    )
    yes_slope_minus_no_slope = yes_slope - no_slope
    no_slope_minus_yes_slope = no_slope - yes_slope
    average_slope = np.mean([yes_slope, no_slope])

    # Check against default lm parameter estimates:
    # Model parameters will not match emmeans
    # because beta estimates assume Income = 0
    assert model.params.select("estimate")[0, 0] != no_mean
    assert model.params.select("estimate")[2, 0] != yes_minus_no
    # And the continuous term is the slope just for Student=No
    assert np.allclose(model.params.select("estimate")[1, 0], no_slope)
    # But the interaction is correct: difference between slopes across factor levels
    assert np.allclose(model.params.select("estimate")[3, 0], yes_slope_minus_no_slope)

    # If we mean center then our categorical parameters match
    model = lm("Balance ~ scale(Income, scale = FALSE) * Student", data=credit)
    model.set_factors("Student")
    model.fit()
    assert np.allclose(model.params.select("estimate")[0, 0], no_mean)
    assert np.allclose(model.params.select("estimate")[2, 0], yes_minus_no)

    # Which is the same as computing a contrast of the marginal means
    # because emmeans holds covariates at their mean.
    # In this case the order is flipped from the beta estimate
    estimate = marginal_mean_diff.select("estimate").item()
    assert np.allclose(model.params.select("estimate")[2, 0], -estimate)
    assert np.allclose(estimate, no_minus_yes)

    # Specifying 'by' doesn't change anything for marginal mean contrasts
    # We'll simply get another column showing the value of the covariate
    # is being held at
    pairwise_mean_diff_2 = model.emmeans(
        marginal_var="Student", by="Income", contrasts="pairwise"
    )
    assert np.allclose(
        pairwise_mean_diff_2.select(cs.exclude("Income", "contrast")).to_numpy(),
        marginal_mean_diff.select(cs.exclude("contrast")).to_numpy(),
    )

    # However the slope estimate for Income is still only for Student=No
    assert np.allclose(model.params.select("estimate")[1, 0], no_slope)
    # And the interaction is unaffected by centering
    assert np.allclose(model.params.select("estimate")[3, 0], yes_slope_minus_no_slope)

    # To fix the slope, we need to code our factor using sum coding
    # which estimates a slope "in between" factor levels, i.e. their average
    model.set_contrasts({"Student": "contr.sum"})
    model.fit()
    assert np.allclose(model.params.select("estimate")[1, 0], average_slope)

    # however this will change the scale of the interaction and categorical parameters
    # contr.sum will do No: 1; Yes: -1 by default
    assert np.allclose(model.params.select("estimate")[2, 0], no_minus_yes / 2)
    assert np.allclose(
        model.params.select("estimate")[3, 0], no_slope_minus_yes_slope / 2
    )

    # We can set them manually to check
    # When we set them manually, we use *human-readable format*
    # Which is auto-converted to R contrast codes via matrix inversion
    # This will reproduce R's result
    model.set_contrasts({"Student": [0.5, -0.5]})
    model.fit()
    assert np.allclose(model.params.select("estimate")[2, 0], no_minus_yes / 2)
    assert np.allclose(
        model.params.select("estimate")[3, 0], no_slope_minus_yes_slope / 2
    )

    # But we can just do this, which gives us the contrast we actually want
    model.set_contrasts({"Student": [1, -1]})
    model.fit()
    assert np.allclose(model.params.select("estimate")[2, 0], no_minus_yes)
    assert np.allclose(model.params.select("estimate")[3, 0], no_slope_minus_yes_slope)

    # We can also compute slope contrasts, i.e. the interaction by comparing marginal
    # estimates
    contrast = model.emtrends("Income", by="Student", contrasts="pairwise")
    contrast_estimate = contrast.select("estimate").item()
    # Should match the diff in marginal estimates we calculated manually
    assert np.allclose(contrast_estimate, no_slope_minus_yes_slope)
    # And the interaction term
    assert np.allclose(contrast_estimate, model.params.select("estimate")[3, 0])

    # We can also generate more specific marginal predictions
    # using emmeans reference grid
    # Uncenter, reset to treatment contrasts, and re-fit model
    model = lm("Balance ~ Income*Student", data=credit)
    model.set_factors("Student")
    model.set_contrasts({"Student": "contr.treatment"})
    model.fit()
    # Grab the mean
    income_mean = model.data.select("Income").mean().item()

    # Make a marginal prediction per factor level at the mean
    preds = model.empredict({"Income": income_mean})

    # Which are the same as the marginal means we get from emmeans
    assert np.allclose(
        preds.select("prediction").to_numpy().squeeze(), [no_mean, yes_mean]
    )

    # The default uncentered, dummy-coded parameter estimate for student
    # is the difference between levels when Income = 0
    # let's verify that
    beta = model.params.select("estimate")[2, 0]
    # Compute a contrast at a specific value of continuous predictor
    marginal_diff = model.emmeans(
        "Student", contrasts={"yes_minus_no": [-1, 1]}, at={"Income": 0}
    )
    marginal_diff = marginal_diff.select("estimate").item()
    assert np.allclose(beta, marginal_diff)

    # We can very the intercept in the same way
    marginal_pred = (
        model.empredict(at={"Income": 0, "Student": "No"}).select("prediction").item()
    )
    intercept = model.params.select("estimate")[0, 0]
    assert np.allclose(intercept, marginal_pred)


def test_predict_simulate(mtcars):
    m = lm("mpg ~ cyl + hp", data=mtcars)
    m.fit()

    # Predictions require a dataframe and return a numpy array
    pred = m.predict(mtcars)
    assert isinstance(pred, np.ndarray)
    assert np.allclose(pred, m.data[".fitted"].to_numpy())

    # Simulations always return a dataframe with width equal to the number of simulations
    sim = m.simulate(2)
    assert sim.shape == (m.data.height, 2)
    assert isinstance(m.simulate(1), DataFrame)


def test_wls(credit):
    from scipy.stats import ttest_ind

    student = credit.filter(col("Student") == "Yes").select("Balance")
    non_student = credit.filter(col("Student") == "No").select("Balance")
    results = ttest_ind(student, non_student, equal_var=False)

    # Create weight column that's inverse of variance of each factor level
    credit = credit.with_columns(
        pl.when(col("Student") == "No")
        .then(pl.lit(1 / non_student.var(ddof=1).item()))
        .otherwise(pl.lit(1 / student.var(ddof=1).item()))
        .alias("student_weights")
    )

    # Test by referring to weights as a string
    wls = lm("Balance ~ Student", weights="student_weights", data=credit)
    wls.set_factors("Student")
    wls.fit()

    ols = lm("Balance ~ Student", data=credit)
    ols.set_factors("Student")
    ols.fit()

    assert np.allclose(results.statistic[0], wls.result_fit[-1, "statistic"])
    assert not ols.params.equals(wls.params)


def test_emmeans_at(credit):
    model = lm("Balance ~ Student * Income", data=credit)
    model.set_factors("Student")
    model.fit()

    # With treatment contrasts the Student estimate is the difference between
    # levels when Income = 0
    marginal_diff = model.emmeans(
        "Student", contrasts={"yes_minus_no": [-1, 1]}, at={"Income": 0}
    )
    beta = model.params.filter(col("term") == "StudentYes").select("estimate").item()
    assert np.allclose(marginal_diff.select("estimate").item(), beta)


def test_emmeans_default_leaves_adjustment_to_emmeans(poker):
    m = lm("balance ~ hand*skill", data=poker)
    m.set_factors(["hand", "skill"])
    m.fit()

    # Marginal means are not adjusted
    means = m.emmeans("hand", verbose=False)
    assert means.equals(m.emmeans("hand", p_adjust="none", verbose=False))
    assert not means.equals(m.emmeans("hand", p_adjust="sidak", verbose=False))

    # One set of pairwise comparisons gets Tukey
    pairwise = m.emmeans("hand", contrasts="pairwise", verbose=False)
    tukey = m.emmeans("hand", contrasts="pairwise", p_adjust="tukey", verbose=False)
    assert pairwise.equals(tukey)


def test_emmeans_formula_factor_matches_r(r_table, mtcars):
    m = lm("mpg ~ wt + factor(cyl)", data=mtcars)
    m.fit()
    means = m.emmeans("cyl")
    expected = r_table(
        """means <- emmeans::emmeans(lm(mpg ~ wt + factor(cyl), d), "cyl")
        as.data.frame(means)[c("emmean", "SE")]""",
        d=mtcars,
    )
    np.testing.assert_allclose(means.select("emmean", "SE"), expected)


def test_report_logs_to_its_own_model_not_the_latest_one(mtcars, capsys):
    aliased = mtcars.with_columns((pl.col("wt") * 2).alias("wt2"))
    first = lm("mpg ~ wt + wt2 + hp", data=aliased)
    first.fit(verbose=False)
    fit_log = list(first.r_console)
    second = lm("mpg ~ wt", data=mtcars)  # constructed later: holds R's callbacks
    second.fit(verbose=False)
    second.clear_logs()

    first.report()
    capsys.readouterr()

    # report() adds to the log that fit() left, without clearing it
    assert first.r_console[: len(fit_log)] == fit_log
    new_messages = first.r_console[len(fit_log) :]
    assert any("rank deficient" in message for message in new_messages)
    assert second.r_console == []


@pytest.mark.parametrize(
    "call",
    [
        lambda m, data: m.predict(data),
        lambda m, data: m.simulate(2),
        lambda m, data: m.empredict({"wt": [2, 3]}),
    ],
    ids=["predict", "simulate", "empredict"],
)
def test_methods_that_call_r_route_its_output_to_their_model(mtcars, call):
    from rpy2.rinterface_lib import callbacks

    first = lm("mpg ~ wt", data=mtcars)
    first.fit(verbose=False)
    fit_log = list(first.r_console)
    second = lm("mpg ~ hp", data=mtcars)
    second.fit(verbose=False)
    assert callbacks.consolewrite_warnerror == second._r_console_handler

    call(first, mtcars)

    assert callbacks.consolewrite_print == first._r_console_handler
    assert callbacks.consolewrite_warnerror == first._r_console_handler
    assert first.r_console == fit_log


def test_matrix_terms_fit(mtcars):
    from rpy2.robjects import r
    from pymer4.tidystats.bridge import polars2R

    formula = "mpg ~ poly(wt, 2) + scale(hp)"
    m = lm(formula, data=mtcars)
    m.fit()
    direct = r(f"function(d) stats::coef(stats::lm({formula}, data = d))")(
        polars2R(mtcars)
    )
    assert m.result_fit["term"].to_list() == list(direct.names)
    np.testing.assert_allclose(m.result_fit["estimate"], np.array(direct))


def _r_boot_cis(data, nboot, conf_type):
    """boot::boot.ci intervals of a weighted lm(mpg ~ wt) refit to resampled complete rows"""
    from rpy2.robjects import r
    from pymer4.tidystats.bridge import polars2R

    component = {"perc": "percent", "bca": "bca"}[conf_type]
    return np.array(
        r(
            """function(d, n, type, component) {
                d <- d[stats::complete.cases(d), ]
                set.seed(1)
                b <- boot::boot(d, function(x, i) stats::coef(stats::lm(mpg ~ wt, data = x[i, ], weights = w)), R = n)
                t(sapply(1:2, function(k) utils::tail(boot::boot.ci(b, type = type, index = k)[[component]][1, ], 2)))
            }"""
        )(polars2R(data), nboot, conf_type, component)
    )


@pytest.mark.slow
@pytest.mark.parametrize("conf_type", ["perc", "bca"])
def test_boot_matches_r_boot(mtcars, conf_type):
    from rpy2.robjects import r

    # Weights move with their rows; the row R drops for a missing value is not resampled
    data = mtcars.select("mpg", "wt", w=col("qsec")).with_columns(
        mpg=pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(col("mpg"))
    )
    m = lm("mpg ~ wt", data=data, weights="w")
    r("set.seed(1)")
    m.fit(conf_method="boot", nboot=100, conf_type=conf_type, parallel="no")
    cis = m.result_fit.select("conf_low", "conf_high").to_numpy()
    np.testing.assert_allclose(cis, _r_boot_cis(data, 100, conf_type))
    assert m.result_boots.shape == (100, 2)


@pytest.mark.slow
def test_boot_with_aliased_coefficient(mtcars):
    data = mtcars.with_columns(wt2=pl.col("wt") * 2)
    m = lm("mpg ~ wt + wt2 + hp", data=data)
    m.fit(conf_method="boot", nboot=30, parallel="no")
    estimated = m.result_fit.filter(col("estimate").is_not_nan())
    assert np.isfinite(estimated.select("conf_low", "conf_high").to_numpy()).all()


@pytest.mark.slow
def test_boot_bca_with_failed_replicates_matches_r():
    from rpy2.robjects import r
    from pymer4.tidystats.bridge import polars2R

    # Level "c" has two rows, so some resamples cannot estimate its coefficient
    rng = np.random.default_rng(0)
    g = ["a"] * 14 + ["b"] * 14 + ["c"] * 2
    x = rng.normal(size=30)
    data = pl.DataFrame({"y": x + rng.normal(size=30), "x": x, "g": g})
    m = lm("y ~ x + g", data=data)
    r("set.seed(3)")
    m.fit(conf_method="boot", nboot=300, conf_type="bca", parallel="no")
    expected = r(
        """function(d) {
            statistic <- function(d, i) {
                cf <- tryCatch(stats::coef(stats::lm(y ~ x + g, data = d[i, ])), error = function(e) NULL)
                if (length(cf) != 4 || anyNA(cf)) return(rep(NA_real_, 4))
                cf
            }
            set.seed(3)
            b <- boot::boot(d, statistic, R = 300)
            t(sapply(1:4, function(k) utils::tail(boot::boot.ci(b, type = "bca", index = k)$bca[1, ], 2)))
        }"""
    )(polars2R(data))
    cis = m.result_fit.select("conf_low", "conf_high").to_numpy()
    np.testing.assert_allclose(cis, np.array(expected))


def test_weighted_model_saves_and_loads(mtcars, tmp_path):
    from pymer4.io import save_model, load_model

    m = lm("mpg ~ wt", data=mtcars, weights="qsec")
    m.fit()
    save_model(m, tmp_path / "weighted.joblib")
    loaded = load_model(tmp_path / "weighted.joblib")
    np.testing.assert_allclose(loaded.predict(mtcars), m.predict(mtcars))


def test_weighted_dot_formula_matches_r(mtcars):
    from rpy2.robjects import r, FloatVector
    from pymer4.tidystats.bridge import polars2R

    data = mtcars.select("mpg", "wt", "hp")
    weights = np.arange(1.0, 33.0)
    m = lm("mpg ~ .", data=data, weights=weights)
    m.fit()
    expected = r(
        "function(d, w) stats::coef(stats::lm(mpg ~ ., data = d, weights = w))"
    )(polars2R(data), FloatVector(weights))
    assert m.result_fit["term"].to_list() == list(expected.names)
    np.testing.assert_allclose(m.result_fit["estimate"], np.array(expected))


def test_boot_rejects_unknown_conf_type(mtcars):
    m = lm("mpg ~ wt", data=mtcars)
    with pytest.raises(ValueError, match="must be one of"):
        m.fit(conf_method="boot", nboot=10, conf_type="bcaa")


def test_vif_matches_r(mtcars):
    from rpy2.robjects import Formula
    from rpy2.robjects.packages import importr
    from pymer4.tidystats.bridge import polars2R, R2polars

    r_model = importr("stats").lm(
        Formula("mpg ~ wt + factor(cyl) + hp"), data=polars2R(mtcars)
    )
    expected = R2polars(
        importr("base").as_data_frame(
            importr("performance").check_collinearity(r_model)
        )
    )

    m = lm("mpg ~ wt + factor(cyl) + hp", data=mtcars)
    m.fit()
    out = m.vif()

    # a factor is one term with one generalized VIF, not one row per level
    assert out["term"].to_list() == ["wt", "factor(cyl)", "hp"]
    np.testing.assert_allclose(out["vif"], expected["VIF"])
    np.testing.assert_allclose(out["ci_increase_factor"], expected["SE_factor"])


def test_vif_needs_two_terms(mtcars):
    m = lm("mpg ~ wt", data=mtcars)
    m.fit()
    with pytest.raises(ValueError, match="at least two terms"):
        m.vif()


def test_fit_keeps_user_columns_named_like_augment(mtcars):
    data = mtcars.with_columns(fitted=pl.lit("mine"))
    m = lm("mpg ~ wt", data=data)
    m.fit()
    assert m.data["fitted"].to_list() == data["fitted"].to_list()
    assert np.allclose(m.data[".fitted"].to_numpy(), m.predict(data))


def test_none_in_weights_is_missing(r_table, mtcars):
    m = lm("mpg ~ wt", data=mtcars, weights=[*range(1, 32), None])
    m.fit()
    expected = r_table("coef(lm(mpg ~ wt, d, weights = c(1:31, NA)))", d=mtcars)
    np.testing.assert_allclose(m.params["estimate"], expected["value"])


def test_design_matrix_matches_r(r_table, sleep_missing):
    m = lm("Reaction ~ Days", data=sleep_missing)
    m.fit()
    expected = r_table(
        "as.data.frame(model.matrix(lm(Reaction ~ Days, d)))", d=sleep_missing
    )
    assert m.design_matrix.equals(expected)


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


@pytest.mark.slow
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


def test_formula_level_names_keep_spaces(r_table, mtcars):
    data = mtcars.with_columns(
        size=pl.when(pl.col("wt") > 3)
        .then(pl.lit("very big"))
        .otherwise(pl.lit("small"))
    )
    formula = 'mpg ~ factor(size, levels = c("very big", "small"))'
    m = lm(formula, data=data)
    m.fit()
    expected = r_table(
        f"b <- coef(lm({formula}, d)); data.frame(term = names(b), estimate = b)",
        d=data,
    )
    assert m.params["term"].to_list() == expected["term"].to_list()
    np.testing.assert_allclose(m.params["estimate"], expected["estimate"])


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
    if model_class is lm:
        with pytest.raises(RRuntimeError, match="new level"):
            m.predict(new.with_columns(cyl=5))


@pytest.mark.parametrize(
    "x, r_x",
    [
        (pl.int_range(32, dtype=pl.UInt32), "0:31"),
        (pl.int_range(32) * 1000 + 2**31, "(0:31) * 1000 + 2^31"),
    ],
    ids=["UInt32", "beyond-R-integers"],
)
def test_integer_columns_stay_numeric(r_table, mtcars, x, r_x):
    m = lm("mpg ~ x", data=mtcars.with_columns(x=x))
    m.fit()
    expected = r_table(
        f"""d$x <- {r_x}
        b <- coef(lm(mpg ~ x, d))
        data.frame(term = names(b), estimate = b)""",
        d=mtcars,
    )
    assert m.params["term"].to_list() == expected["term"].to_list()
    np.testing.assert_allclose(m.params["estimate"], expected["estimate"])


def test_show_factors_lists_r_defaults(r_table, credit, mtcars, capsys):
    default = r_table('data.frame(x = getOption("contrasts")[["unordered"]])').item()
    for formula, data, name in [
        ("Balance ~ Income * Student", credit, "Student"),
        ("mpg ~ wt + factor(cyl)", mtcars, "factor(cyl)"),
    ]:
        levels = r_table(f"data.frame(x = levels(factor(with(d, {name}))))", d=data)
        m = lm(formula, data=data)
        m.show_factors()
        assert capsys.readouterr().out == f"{ {name: levels['x'].to_list()} }\n"
        m.show_contrasts()
        assert capsys.readouterr().out == f"{ {name: default} }\n"


def test_fit_returns_model(mtcars, sleep, titanic):
    data = titanic.select("survived", "age", "pclass").drop_nulls()
    for m in [
        lm("mpg ~ wt", data=mtcars),
        glm("am ~ wt", data=mtcars, family="binomial"),
        lmer("Reaction ~ Days + (1 | Subject)", data=sleep),
        glmer("survived ~ age + (1 | pclass)", data=data, family="binomial"),
    ]:
        assert m.fit(verbose=False) is m


def test_set_factors_and_contrasts_return_model(mtcars):
    m = lm("mpg ~ cyl", data=mtcars)
    assert m.set_factors("cyl") is m
    assert m.set_contrasts({"cyl": "contr.sum"}) is m
    assert m.unset_factors() is m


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
    expected = r_table(f"as.data.frame({call})[c('F.ratio', 'p.value')]", d=sleep_g)
    np.testing.assert_allclose(m.jointtest().select("F_ratio", "p_value"), expected)


def test_emtrends_overall_slope(r_table, credit):
    m = lm("Balance ~ Income * Student", data=credit).fit(verbose=False)
    result = m.emtrends("Income")
    expected = r_table(
        """m <- lm(Balance ~ Income * Student, d)
        as.data.frame(emmeans::emtrends(m, ~1, var = "Income"))[c("Income.trend", "SE")]""",
        d=credit,
    )
    assert result.columns == ["Income_trend", "SE", "df", "lower_CL", "upper_CL"]
    np.testing.assert_allclose(result.select("Income_trend", "SE"), expected)


def test_emtrends_by_factor_with_infer(r_table, credit):
    m = lm("Balance ~ Income * Student", data=credit).fit(verbose=False)
    result = m.emtrends("Income", by="Student", infer=True)
    expected = r_table(
        """m <- lm(Balance ~ Income * Student, d)
        s <- summary(emmeans::emtrends(m, ~Student, var = "Income"), infer = TRUE)
        as.data.frame(s)[c("Income.trend", "lower.CL", "p.value")]""",
        d=credit,
    )
    np.testing.assert_allclose(
        result.select("Income_trend", "lower_CL", "p_value"), expected
    )


@pytest.mark.parametrize(
    "kind, type, regrid",
    [
        ("glm", "response", ', regrid = "response"'),
        ("glm", "link", ""),
        ("log_lm", "response", ', regrid = "response"'),
        ("lmer", "response", ""),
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
        regrid = ', lmer.df = "satterthwaite"'
    result = m.fit(verbose=False).emtrends(var, by=by, type=type)
    expected = r_table(
        f"""m <- {r_model}
        trends <- emmeans::emtrends(m, ~{by}, var = "{var}"{regrid})
        as.data.frame(trends)[c("{var}.trend", "SE", "df")]""",
        d=data,
    )
    np.testing.assert_allclose(result.select(f"{var}_trend", "SE", "df"), expected)


def test_emmeans_weights(mtcars, r_table):
    data = mtcars.with_columns(col("cyl", "am").cast(String))
    m = lm("mpg ~ wt * cyl + am", data=data).fit(verbose=False)
    for table, call in [
        (
            m.emmeans("am", weights="cells"),
            'emmeans::emmeans(m, "am", weights = "cells")',
        ),
        (
            m.emtrends("wt", weights="proportional"),
            'emmeans::emtrends(m, ~1, var = "wt", weights = "proportional")',
        ),
    ]:
        expected = r_table(
            f"m <- lm(mpg ~ wt * cyl + am, d); as.data.frame({call})", d=data
        )
        columns = expected.columns[1:]
        assert_frame_equal(table.select(columns), expected.select(columns))


INTERACTION_MODEL = "mpg ~ factor(cyl) * factor(am) + factor(gear)"


@pytest.mark.parametrize("by", ["am", ["am", "gear"]])
def test_emmeans_interaction_contrasts(mtcars, r_table, by):
    m = lm(INTERACTION_MODEL, data=mtcars).fit()
    table = m.emmeans("cyl", by=by, contrasts="pairwise", interaction="pairwise")
    by_r = (
        "c(" + ", ".join(f'"{b}"' for b in ([by] if isinstance(by, str) else by)) + ")"
    )
    expected = r_table(
        f"""library(emmeans)
        m <- lm({INTERACTION_MODEL}, data = d)
        first <- contrast(emmeans(m, "cyl", by = {by_r}), "pairwise")
        as.data.frame(summary(contrast(first, "pairwise", by = "contrast"), infer = TRUE))""",
        d=mtcars,
    )
    assert_frame_equal(
        table.select("estimate", "SE", "p_value"),
        expected.select("estimate", "SE", "p_value"),
    )


def test_emtrends_interaction_contrasts(mtcars, r_table):
    model = "mpg ~ wt * factor(cyl) * factor(am)"
    m = lm(model, data=mtcars).fit()
    # The model method's by= is R's specs, so call the tidystats function for R's by=
    table = emtrends(
        m.r_model,
        var="wt",
        specs="cyl",
        by="am",
        contrasts="pairwise",
        interaction="pairwise",
    )
    expected = r_table(
        f"""library(emmeans)
        m <- lm({model}, data = d)
        first <- contrast(emtrends(m, "cyl", var = "wt", by = "am"), "pairwise")
        as.data.frame(summary(contrast(first, "pairwise", by = "contrast"), infer = TRUE))""",
        d=mtcars,
    )
    assert_frame_equal(
        table.select("estimate", "SE", "p_value"),
        expected.select("estimate", "SE", "p_value"),
    )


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
    "model_class, formula, data, kwargs, conf_method, r_call",
    [
        (
            lm,
            "Balance ~ Income + Student",
            "credit",
            {},
            "wald",
            "lm(Balance ~ Income + Student, d)",
        ),
        (
            glm,
            "survived ~ sex + age",
            "titanic",
            {"family": "binomial"},
            "wald",
            "glm(survived ~ sex + age, binomial, d)",
        ),
        (
            glm,
            "survived ~ sex + age",
            "titanic",
            {"family": "binomial"},
            "profile",
            "glm(survived ~ sex + age, binomial, d)",
        ),
        (
            glm,
            "mpg ~ wt",
            "mtcars",
            {"family": "Gamma"},
            "wald",
            "glm(mpg ~ wt, Gamma, d)",
        ),
    ],
)
def test_result_fit_matches_broom(
    request, r_table, model_class, formula, data, kwargs, conf_method, r_call
):
    d = request.getfixturevalue(data)
    m = model_class(formula, data=d, **kwargs).fit(conf_method=conf_method)
    wald_glm = conf_method == "wald" and model_class is glm
    expected = r_table(
        f"""
        m <- {r_call}
        t <- as.data.frame(broom::tidy(m, conf.int = TRUE))
        if ({"TRUE" if wald_glm else "FALSE"}) {{
            ci <- confint.default(m); t$conf.low <- ci[, 1]; t$conf.high <- ci[, 2]
        }}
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
    "model_class, kwargs, conf_method",
    [(lm, {}, "satterthwaite"), (glm, {"family": "binomial"}, "normal")],
)
def test_unknown_conf_method(mtcars, model_class, kwargs, conf_method):
    with pytest.raises(ValueError, match="wald"):
        model_class("am ~ wt", data=mtcars, **kwargs).fit(conf_method=conf_method)


def test_diagnostics_follow_refit(mtcars, r_table):
    m = lm("mpg ~ cyl", data=mtcars).fit()
    m.diagnostics
    m.set_factors("cyl")
    with pytest.raises(ValueError, match="fit"):
        m.diagnostics
    m.fit()
    expected = r_table(
        "as.data.frame(broom::glance(lm(mpg ~ factor(cyl), d)))", d=mtcars
    )
    assert m.diagnostics["AIC"].item() == pytest.approx(expected["AIC"].item())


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


def test_design_matrix_drops_rows_without_weights(mtcars, r_table):
    weights = [None] + [1.0] * 31
    m = lm("mpg ~ wt", data=mtcars, weights=weights)
    expected = r_table(
        "w <- c(NA, rep(1, 31)); as.data.frame(model.matrix(lm(mpg ~ wt, d, weights = w)))",
        d=mtcars,
    )
    assert m.design_matrix.height == expected.height


def test_fixed_effects_unknown_conf_method(mtcars):
    from pymer4.tidystats import fixed_effects

    m = glm("am ~ wt", data=mtcars, family="binomial").fit()
    with pytest.raises(ValueError, match="profile"):
        fixed_effects(m, conf_method="Wald")


@pytest.mark.slow
def test_refit_clears_boots_and_emmeans(mtcars):
    model = lm("mpg ~ wt", data=mtcars)
    model.fit(conf_method="boot", nboot=50)
    model.explore("wt")
    model.fit()
    assert model.result_boots is None
    assert model.result_emmeans is None


def test_jointtest_columns(poker, r_table):
    out = lm("balance ~ hand * skill", data=poker).fit().jointtest()
    expected = r_table(
        """m <- lm(balance ~ hand * skill, d)
        data.frame(term = emmeans::joint_tests(m)[["model term"]])""",
        d=poker,
    )
    assert out.columns[0] == "term"
    assert out["term"].to_list() == expected["term"].to_list()


def test_lm_date_predictor_matches_r(r_table):
    y = np.random.default_rng(0).normal(size=10)
    dates = pl.date_range(date(2024, 1, 1), date(2024, 1, 10), eager=True)
    m = lm("y ~ d", data=DataFrame({"d": dates, "y": y})).fit()
    # R's own Dates, not pymer4's conversion of the column
    expected = r_table(
        'coef(lm(y ~ d, data.frame(d = as.Date("2024-01-01") + 0:9, y = data$y)))',
        data=DataFrame({"y": y}),
    )
    np.testing.assert_allclose(m.result_fit["estimate"], expected["value"])


def test_boot_lm_subset_matches_prefiltered(mtcars):
    data = mtcars.select("mpg", "wt", w=col("qsec"))
    keep = (mtcars["cyl"] != 6).to_numpy()
    m = lm("mpg ~ wt", data=data, weights="w", subset=keep)
    m.fit(conf_method="boot", nboot=100, parallel="no", seed=1)
    cis = m.result_fit.select("conf_low", "conf_high").to_numpy()
    np.testing.assert_allclose(cis, _r_boot_cis(data.filter(keep), 100, "perc"))


def test_setters_clear_results(mtcars):
    m = lm("mpg ~ wt + cyl", data=mtcars).fit()
    m.anova()
    m.vif()
    m.emtrends("wt")
    m.set_factors("cyl")
    assert m.result_anova is None
    assert m.result_vif is None
    assert m.result_emmeans is None
    with pytest.raises(ValueError, match="jointtest"):
        m.summary_jointtest()


def test_summary_header_rounds_fit_stats(mtcars, r_table):
    html = lm("mpg ~ wt + hp", data=mtcars).fit().summary().as_raw_html()
    expected = r_table(
        "m <- lm(mpg ~ wt + hp, d); c(logLik(m), AIC(m), BIC(m))", d=mtcars
    )
    # summary() shows 3 decimals by default
    for value in expected["value"]:
        assert f"<em>{value:.3f}</em>" in html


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


def test_lm_header_p_value_below_001(r_table):
    rng = np.random.default_rng(3)
    x = rng.normal(size=30)
    data = DataFrame({"x": x, "y": 0.6 * x + rng.normal(size=30)})
    p = r_table("broom::glance(lm(y ~ x, d))$p.value", d=data)["value"].item()
    # the seed was chosen for a p-value just below .001, which rounds to .001
    assert 0.00095 <= p < 0.001
    html = lm("y ~ x", data=data).fit().summary().as_raw_html()
    assert "p = &lt;.001" in html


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
    "model_class, small, big, kwargs, r_models",
    [
        (lm, "mpg ~ wt", "mpg ~ wt + hp", {}, "lm(mpg ~ wt, d), lm(mpg ~ wt + hp, d)"),
        (
            glm,
            "am ~ wt",
            "am ~ wt + hp",
            {"family": "binomial"},
            "glm(am ~ wt, binomial, d), glm(am ~ wt + hp, binomial, d)",
        ),
    ],
    ids=["lm", "glm"],
)
def test_compare_tidy_matches_r(
    mtcars, r_table, model_class, small, big, kwargs, r_models
):
    out = compare(
        model_class(small, data=mtcars, **kwargs),
        model_class(big, data=mtcars, **kwargs),
        verbose=False,
    )
    expected = r_table(f"as.data.frame(broom::tidy(anova({r_models})))", d=mtcars)
    expected = expected.drop("term")
    assert_frame_equal(out.select(expected.columns), expected)


def test_data_setter_keeps_state_on_missing_weights(mtcars):
    data = mtcars.with_columns(w=col("qsec"))
    m = lm("mpg ~ wt", data=data, weights="w")
    with pytest.raises(ValueError, match="'w'"):
        m.data = mtcars
    assert m.data.equals(data)


@pytest.mark.slow
def test_compare_keeps_fitted_models(mtcars):
    m1 = lm("mpg ~ wt", data=mtcars).fit(conf_method="boot", nboot=20, parallel="no")
    boots = m1.result_boots
    compare(m1, lm("mpg ~ wt + hp", data=mtcars), verbose=False)
    assert m1.result_boots is boots
