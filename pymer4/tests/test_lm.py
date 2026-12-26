from datetime import date

import numpy as np
from pymer4.models import lm
from pymer4 import compare
from pymer4.tidystats import emtrends
from great_tables import GT
import polars as pl
from polars import DataFrame, String, Float64, Int64, col
from polars.testing import assert_frame_equal
import pytest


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


def test_model_comparison(credit, r_table):
    # compare() fits the models it is given, whether and however they were fitted
    expected = r_table(
        "as.data.frame(broom::tidy(anova(lm(Balance ~ 1, d), lm(Balance ~ Income, d))))",
        d=credit,
    ).drop("term")
    unfitted = [lm("Balance ~ 1", data=credit), lm("Balance ~ Income", data=credit)]
    one_fitted = [
        lm("Balance ~ 1", data=credit),
        lm("Balance ~ Income", data=credit).fit(),
    ]
    bootstrapped = [
        lm("Balance ~ 1", data=credit).fit(),
        lm("Balance ~ Income", data=credit).fit(conf_method="boot", nboot=20, seed=1),
    ]
    for models in [unfitted, one_fitted, bootstrapped]:
        out = compare(*models, verbose=False)
        assert_frame_equal(out.select(expected.columns), expected)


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


def test_factor_levels_and_planned_contrasts(poker, r_table, capsys):
    def r_coefs(formula):
        return r_table(f"coef(lm({formula}, d))", d=poker)["value"]

    def r_contrasts(weights):
        """emmeans' contrasts of the means of hand, in the order bad, neutral, good"""
        return r_table(
            f"""d$hand <- factor(d$hand, levels = c("bad", "neutral", "good"))
            means <- emmeans::emmeans(lm(balance ~ hand, d), "hand")
            as.data.frame(emmeans::contrast(means, {weights}))$estimate""",
            d=poker,
        )["value"]

    # R makes the factor from the column when fitting; the data is not changed
    model = lm("balance ~ hand", data=poker)
    model.set_factors("hand")
    assert isinstance(model.data["hand"].dtype, String)
    # The default levels are R's, alphabetical
    model.show_factors()
    assert capsys.readouterr().out == "{'hand': ['bad', 'good', 'neutral']}\n"
    model.fit()
    assert model.emmeans("hand")["hand"].to_list() == ["bad", "good", "neutral"]
    np.testing.assert_allclose(model.params["estimate"], r_coefs("balance ~ hand"))

    # A dictionary sets the level order, which emmeans also uses
    model.set_factors({"hand": ["good", "bad", "neutral"]})
    model.show_factors()
    assert capsys.readouterr().out == "{'hand': ['good', 'bad', 'neutral']}\n"
    model.fit()
    assert model.emmeans("hand")["hand"].to_list() == ["good", "bad", "neutral"]
    reordered = 'balance ~ factor(hand, levels = c("good", "bad", "neutral"))'
    np.testing.assert_allclose(model.params["estimate"], r_coefs(reordered))

    # Contrasts respect the level order: bad < neutral < good
    model.set_factors({"hand": ["bad", "neutral", "good"]})
    model.set_contrasts({"hand": "contr.poly"})
    model.fit()
    poly = r_coefs(
        'balance ~ C(factor(hand, levels = c("bad", "neutral", "good")), contr.poly)'
    )
    np.testing.assert_allclose(model.params["estimate"], poly)

    # Custom contrasts are weights of the level means, converted to R's codes;
    # normalized, [-1, 0, 1] is contr.poly's linear contrast
    model.set_contrasts({"hand": [-1, 0, 1]}, normalize=True)
    model.fit()
    np.testing.assert_allclose(model.params["estimate"][1], poly[1])

    # Raw values estimate the contrast of the means itself
    model.set_contrasts({"hand": [-1, 0, 1]}, normalize=False)
    model.fit()
    np.testing.assert_allclose(
        model.params["estimate"][1], r_contrasts("list(c(-1, 0, 1))")
    )

    # Several contrasts, which need not be orthogonal
    model.set_contrasts({"hand": np.array([[-1, 0, 1], [-1, 1, 0]])}, normalize=False)
    model.fit()
    np.testing.assert_allclose(
        model.params["estimate"][1:], r_contrasts("list(c(-1, 0, 1), c(-1, 1, 0))")
    )


def test_summary_of_saturated_lm():
    m = lm("y ~ x", data=DataFrame({"x": [1.0, 2.0], "y": [1.0, 3.0]}))
    m.fit()
    assert isinstance(m.summary(), GT)


@pytest.mark.parametrize(
    "formula", ["balance ~ hand + skill", "balance ~ skill + hand"]
)
def test_unbalanced_anova(r_table, poker, formula):
    # In unbalanced data, type I tests depend on the order of the terms and type III do not
    data = poker[10:, :]
    m = lm(formula, data=data)
    m.set_factors(["hand", "skill"])
    m.fit()
    type_3 = r_table(
        f"as.data.frame(emmeans::joint_tests(lm({formula}, d)))", d=data
    ).rename({"model term": "term"})
    assert_frame_equal(m.anova(), type_3, check_dtypes=False)
    type_1 = r_table(f"as.data.frame(broom::tidy(anova(lm({formula}, d))))", d=data)
    assert_frame_equal(m.anova(auto_ss_3=False), type_1)


def test_categorical_emmeans(poker, r_table):
    m = lm("balance ~ hand*skill", data=poker)
    m.set_factors(["hand", "skill"])
    m.fit()
    for table, call in [
        # Means of each combination of the factors
        (m.emmeans("hand", by="skill"), 'emmeans(m, "hand", by = "skill")'),
        # Pairwise contrasts between the levels of one factor within the other's
        (
            m.emmeans("hand", by="skill", contrasts="pairwise"),
            'contrast(emmeans(m, "hand", by = "skill"), "pairwise")',
        ),
        (
            m.emmeans("skill", by="hand", contrasts="pairwise"),
            'contrast(emmeans(m, "skill", by = "hand"), "pairwise")',
        ),
        # Custom contrasts weigh the levels in their order, alphabetical by default
        (
            m.emmeans("hand", contrasts={"bad_neutral_good_linear": [-1, 1, 0]}),
            'contrast(emmeans(m, "hand"), list(c(-1, 1, 0)))',
        ),
    ]:
        expected = r_table(
            f"m <- lm(balance ~ hand * skill, d); as.data.frame(emmeans::{call})",
            d=poker,
        )
        columns = [c for c in ["emmean", "estimate", "SE", "p_value"] if c in expected]
        assert_frame_equal(table.select(columns), expected.select(columns))


def test_mixed_emmeans(credit, r_table):
    # A factor and a continuous predictor: emmeans holds Income at its mean
    model = lm("Balance ~ Income*Student", data=credit)
    model.set_factors("Student")
    model.fit()
    for table, estimate, call in [
        (model.emmeans("Student"), "emmean", 'emmeans(m, "Student")'),
        (
            model.emmeans("Student", contrasts="pairwise"),
            "estimate",
            'contrast(emmeans(m, "Student"), "pairwise")',
        ),
        # The difference between levels where Income = 0
        (
            model.emmeans(
                "Student", contrasts={"yes_minus_no": [-1, 1]}, at={"Income": 0}
            ),
            "estimate",
            'contrast(emmeans(m, "Student", at = list(Income = 0)), list(c(-1, 1)))',
        ),
        # The difference between the Income slopes of the levels
        (
            model.emtrends("Income", by="Student", contrasts="pairwise"),
            "estimate",
            'contrast(emtrends(m, ~Student, var = "Income"), "pairwise")',
        ),
        # Predictions at a given Income, for each level
        (
            model.empredict({"Income": 50}),
            "prediction",
            "ref_grid(m, at = list(Income = 50))",
        ),
    ]:
        expected = r_table(
            f"""library(emmeans)
            m <- lm(Balance ~ Income * Student, d)
            as.data.frame(summary({call}))""",
            d=credit,
        )
        assert_frame_equal(
            table.select(estimate, "SE"), expected.select(estimate, "SE")
        )


def test_wls(credit, r_table):
    # Weights given as a column name: the inverse variance of each level of Student
    data = credit.with_columns(w=1 / col("Balance").var().over("Student"))
    wls = lm("Balance ~ Student", weights="w", data=data)
    wls.set_factors("Student")
    wls.fit()
    expected = r_table(
        "as.data.frame(broom::tidy(lm(Balance ~ Student, d, weights = w)))", d=data
    )
    columns = ["estimate", "std_error", "statistic", "p_value"]
    assert_frame_equal(wls.result_fit.select(columns), expected.select(columns))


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


def test_matrix_terms_fit(mtcars, r_table):
    formula = "mpg ~ poly(wt, 2) + scale(hp)"
    m = lm(formula, data=mtcars)
    m.fit()
    expected = r_table(
        f"b <- coef(lm({formula}, d)); data.frame(term = names(b), estimate = b)",
        d=mtcars,
    )
    assert m.result_fit["term"].to_list() == expected["term"].to_list()
    np.testing.assert_allclose(m.result_fit["estimate"], expected["estimate"])


def _r_boot_cis(r_table, data, nboot, conf_type):
    """boot::boot.ci intervals of a weighted lm(mpg ~ wt) refit to resampled complete rows"""
    component = {"perc": "percent", "bca": "bca"}[conf_type]
    return r_table(
        f"""d <- d[stats::complete.cases(d), ]
        set.seed(1)
        b <- boot::boot(d, function(x, i) stats::coef(stats::lm(mpg ~ wt, data = x[i, ], weights = w)), R = {nboot})
        as.data.frame(t(sapply(1:2, function(k) utils::tail(boot::boot.ci(b, type = "{conf_type}", index = k)[["{component}"]][1, ], 2))))""",
        d=data,
    ).to_numpy()


@pytest.mark.parametrize("conf_type", ["perc", "bca"])
def test_boot_matches_r_boot(mtcars, r_table, conf_type):
    from rpy2.robjects import r

    # Weights move with their rows; the row R drops for a missing value is not resampled
    data = mtcars.select("mpg", "wt", w=col("qsec")).with_columns(
        mpg=pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(col("mpg"))
    )
    m = lm("mpg ~ wt", data=data, weights="w")
    r("set.seed(1)")
    m.fit(conf_method="boot", nboot=100, conf_type=conf_type, parallel="no")
    cis = m.result_fit.select("conf_low", "conf_high").to_numpy()
    np.testing.assert_allclose(cis, _r_boot_cis(r_table, data, 100, conf_type))
    assert m.result_boots.shape == (100, 2)


def test_boot_with_aliased_coefficient(mtcars):
    data = mtcars.with_columns(wt2=pl.col("wt") * 2)
    m = lm("mpg ~ wt + wt2 + hp", data=data)
    m.fit(conf_method="boot", nboot=30, parallel="no")
    estimated = m.result_fit.filter(col("estimate").is_not_nan())
    assert np.isfinite(estimated.select("conf_low", "conf_high").to_numpy()).all()


def test_boot_bca_with_failed_replicates_matches_r(r_table):
    from rpy2.robjects import r

    # Level "c" has two rows, so some resamples cannot estimate its coefficient
    rng = np.random.default_rng(0)
    g = ["a"] * 14 + ["b"] * 14 + ["c"] * 2
    x = rng.normal(size=30)
    data = pl.DataFrame({"y": x + rng.normal(size=30), "x": x, "g": g})
    m = lm("y ~ x + g", data=data)
    r("set.seed(3)")
    m.fit(conf_method="boot", nboot=300, conf_type="bca", parallel="no")
    expected = r_table(
        """statistic <- function(d, i) {
            cf <- tryCatch(stats::coef(stats::lm(y ~ x + g, data = d[i, ])), error = function(e) NULL)
            if (length(cf) != 4 || anyNA(cf)) return(rep(NA_real_, 4))
            cf
        }
        set.seed(3)
        b <- boot::boot(d, statistic, R = 300)
        as.data.frame(t(sapply(1:4, function(k) utils::tail(boot::boot.ci(b, type = "bca", index = k)$bca[1, ], 2))))""",
        d=data,
    )
    cis = m.result_fit.select("conf_low", "conf_high").to_numpy()
    np.testing.assert_allclose(cis, expected.to_numpy())


def test_weighted_model_saves_and_loads(mtcars, tmp_path):
    from pymer4.io import save_model, load_model

    m = lm("mpg ~ wt", data=mtcars, weights="qsec")
    m.fit()
    save_model(m, tmp_path / "weighted.joblib")
    loaded = load_model(tmp_path / "weighted.joblib")
    np.testing.assert_allclose(loaded.predict(mtcars), m.predict(mtcars))


def test_weighted_dot_formula_matches_r(mtcars, r_table):
    data = mtcars.select("mpg", "wt", "hp")
    weights = np.arange(1.0, 33.0)
    m = lm("mpg ~ .", data=data, weights=weights)
    m.fit()
    expected = r_table(
        """b <- coef(lm(mpg ~ ., data = d, weights = w$w))
        data.frame(term = names(b), estimate = b)""",
        d=data,
        w=DataFrame({"w": weights}),
    )
    assert m.result_fit["term"].to_list() == expected["term"].to_list()
    np.testing.assert_allclose(m.result_fit["estimate"], expected["estimate"])


def test_boot_rejects_unknown_conf_type(mtcars):
    m = lm("mpg ~ wt", data=mtcars)
    with pytest.raises(ValueError, match="must be one of"):
        m.fit(conf_method="boot", nboot=10, conf_type="bcaa")


def test_vif_matches_r(mtcars, r_table):
    expected = r_table(
        "as.data.frame(performance::check_collinearity(lm(mpg ~ wt + factor(cyl) + hp, d)))",
        d=mtcars,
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


def test_set_factors_and_contrasts_return_model(mtcars):
    m = lm("mpg ~ cyl", data=mtcars)
    assert m.set_factors("cyl") is m
    assert m.set_contrasts({"cyl": "contr.sum"}) is m
    assert m.unset_factors() is m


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


def test_design_matrix_drops_rows_without_weights(mtcars, r_table):
    weights = [None] + [1.0] * 31
    m = lm("mpg ~ wt", data=mtcars, weights=weights)
    expected = r_table(
        "w <- c(NA, rep(1, 31)); as.data.frame(model.matrix(lm(mpg ~ wt, d, weights = w)))",
        d=mtcars,
    )
    assert_frame_equal(m.design_matrix, expected)


def test_refit_clears_boots_and_emmeans(mtcars):
    model = lm("mpg ~ wt", data=mtcars)
    model.fit(conf_method="boot", nboot=50)
    model.explore("wt")
    model.fit()
    assert model.result_boots is None
    assert model.result_emmeans is None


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


def test_boot_lm_subset_matches_prefiltered(mtcars, r_table):
    data = mtcars.select("mpg", "wt", w=col("qsec"))
    keep = (mtcars["cyl"] != 6).to_numpy()
    m = lm("mpg ~ wt", data=data, weights="w", subset=keep)
    m.fit(conf_method="boot", nboot=100, parallel="no", seed=1)
    cis = m.result_fit.select("conf_low", "conf_high").to_numpy()
    np.testing.assert_allclose(
        cis, _r_boot_cis(r_table, data.filter(keep), 100, "perc")
    )


def test_unfitted_design_matrix_uses_subset(mtcars, r_table):
    keep = (mtcars["am"] == 0).to_numpy()
    m = lm("mpg ~ wt + factor(cyl)", data=mtcars, subset=keep)
    expected = r_table(
        "as.data.frame(model.matrix(lm(mpg ~ wt + factor(cyl), d, subset = am == 0)))",
        d=mtcars,
    )
    assert_frame_equal(m.design_matrix, expected)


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


def test_lm_header_p_value_below_001(r_table):
    rng = np.random.default_rng(3)
    x = rng.normal(size=30)
    data = DataFrame({"x": x, "y": 0.6 * x + rng.normal(size=30)})
    p = r_table("broom::glance(lm(y ~ x, d))$p.value", d=data)["value"].item()
    # the seed was chosen for a p-value just below .001, which rounds to .001
    assert 0.00095 <= p < 0.001
    html = lm("y ~ x", data=data).fit().summary().as_raw_html()
    assert "p = &lt;.001" in html


def test_data_setter_keeps_state_on_missing_weights(mtcars):
    data = mtcars.with_columns(w=col("qsec"))
    m = lm("mpg ~ wt", data=data, weights="w")
    with pytest.raises(ValueError, match="'w'"):
        m.data = mtcars
    assert m.data.equals(data)


def test_compare_keeps_fitted_models(mtcars):
    m1 = lm("mpg ~ wt", data=mtcars).fit(conf_method="boot", nboot=20, parallel="no")
    boots = m1.result_boots
    compare(m1, lm("mpg ~ wt + hp", data=mtcars), verbose=False)
    assert m1.result_boots is boots


def test_subset_polars_series(mtcars, r_vector):
    keep = mtcars["cyl"] > 4
    m = lm("mpg ~ wt", data=mtcars, subset=keep).fit()
    expected = r_vector("coef(lm(mpg ~ wt, d, subset = cyl > 4))", d=mtcars)
    np.testing.assert_allclose(m.params["estimate"], expected)

    # A null in the mask reaches R as NA, which leaves the row out
    with_null = keep.scatter(0, None)
    m = lm("mpg ~ wt", data=mtcars, subset=with_null).fit()
    expected = r_vector(
        "coef(lm(mpg ~ wt, d, subset = replace(cyl > 4, 1, NA)))", d=mtcars
    )
    np.testing.assert_allclose(m.params["estimate"], expected)


def test_set_contrasts_underscore_name(mtcars, r_vector):
    data = mtcars.with_columns(g=col("cyl").cast(String))
    m = lm("mpg ~ g", data=data)
    m.set_contrasts({"g": "contr_sum"})
    m.fit()
    expected = r_vector(
        "d$g <- factor(d$g); contrasts(d$g) <- contr.sum(3); coef(lm(mpg ~ g, d))",
        d=data,
    )
    np.testing.assert_allclose(m.params["estimate"], expected)


def test_summary_text_keeps_dot_formula(mtcars, r_vector, capsys):
    # the R data is named "data", as pymer4 names it in the call
    data = mtcars.select("mpg", "wt", "hp", "qsec")
    lm("mpg ~ . - hp", data=data).fit().summary(pretty=False)
    lines = capsys.readouterr().out.splitlines()
    call = lines[lines.index("Call:") + 1]
    expected = r_vector(
        "out <- capture.output(summary(lm(mpg ~ . - hp, data = data)))"
        "; out[which(out == 'Call:') + 1]",
        data=data,
    )
    assert call == expected[0]
