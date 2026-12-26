import numpy as np
from pymer4.models import glmer
from great_tables import GT
import polars as pl
import pytest


def test_glmer_categorical(titanic, r_table):
    """emmeans of a declared factor: response scale by default, link scale on request"""
    model = glmer("survived ~ sex + (1 | pclass)", data=titanic, family="binomial")
    model.set_factors({"sex": ["male", "female"]})
    model.fit()
    female_minus_male = {"female - male": [-1, 1]}
    for table, columns, call in [
        # Probabilities
        (model.emmeans("sex"), ["prob", "SE"], 'emmeans(m, "sex", type = "response")'),
        # Differences of log-odds, here the parameter for sex
        (
            model.emmeans("sex", contrasts=female_minus_male, type="link"),
            ["estimate", "SE"],
            'contrast(emmeans(m, "sex"), list(c(-1, 1)))',
        ),
        # Odds ratios
        (
            model.emmeans("sex", contrasts=female_minus_male),
            ["odds_ratio", "SE"],
            'contrast(emmeans(m, "sex", type = "response"), list(c(-1, 1)))',
        ),
    ]:
        expected = r_table(
            f"""d$sex <- factor(d$sex, levels = c("male", "female"))
            m <- lme4::glmer(survived ~ sex + (1 | pclass), d, binomial)
            as.data.frame(emmeans::{call})""",
            d=titanic,
        )
        np.testing.assert_allclose(table.select(columns), expected.select(columns))


@pytest.mark.slow
def test_glmer_boot(titanic):
    """Test bootstrapped confidence intervals for glmer models."""
    # Fit model with default parametric CIs
    model = glmer("survived ~ fare + (1 | pclass)", data=titanic, family="binomial")
    model.fit()
    standard_ci = model.result_fit.select("conf_low", "conf_high").to_numpy()

    # Glmer default CIs are Wald
    model.fit(conf_method="wald")
    wald_ci = model.result_fit.select("conf_low", "conf_high").to_numpy()
    assert np.allclose(standard_ci, wald_ci)

    # Fit with bootstrapped CIs
    model.fit(conf_method="boot", nboot=100)
    boot_ci = model.result_fit.select("conf_low", "conf_high").to_numpy()

    # CIs should be different
    assert not np.allclose(standard_ci, boot_ci)

    # Test different bootstrapped CI types
    model.fit(conf_method="boot", nboot=100, conf_type="basic")
    boot_ci_basic = model.result_fit.select("conf_low", "conf_high").to_numpy()
    assert not np.allclose(boot_ci, boot_ci_basic)


@pytest.mark.parametrize(
    "kwargs, r_family",
    [
        ({"family": "binomial"}, "binomial"),
        ({"family": "binomial", "link": "probit"}, 'binomial(link = "probit")'),
        ({"family": "binomial", "link": "cloglog"}, 'binomial(link = "cloglog")'),
        ({"family": "poisson"}, "poisson"),
        ({"family": "poisson", "link": "identity"}, 'poisson(link = "identity")'),
    ],
    ids=["logit", "probit", "cloglog", "poisson", "poisson-identity"],
)
def test_glmer_link_functions(titanic, r_table, kwargs, r_family):
    """The family and link reach lme4::glmer()"""
    formula = "survived ~ fare + (1 | pclass)"
    model = glmer(formula, data=titanic, **kwargs).fit(verbose=False)
    expected = r_table(f"lme4::fixef(lme4::glmer({formula}, d, {r_family}))", d=titanic)
    np.testing.assert_allclose(model.params["estimate"], expected["value"], rtol=1e-5)


@pytest.mark.slow
def test_glmer_conf_methods_and_nagq(titanic, r_vector):
    """Test GLMM-specific conf_method validation, summary labels, and nAGQ pass-through."""
    from pymer4.tidystats.tables import _ci_label

    model = glmer("survived ~ fare + (1 | pclass)", data=titanic, family="binomial")
    model.fit()
    assert _ci_label(model) == "wald"
    wald_ci = model.result_fit.select("conf_low", "conf_high").to_numpy()

    model.fit(conf_method="profile")
    assert _ci_label(model) == "profile"
    profile_ci = model.result_fit.select("conf_low", "conf_high").to_numpy()
    assert not np.allclose(wald_ci, profile_ci)

    # Satterthwaite df are only defined for LMMs
    for conf_method in ["satterthwaite", "parametric"]:
        with pytest.raises(ValueError, match="conf_method must be one of"):
            model.fit(conf_method=conf_method)

    # Laplace approximation by default; nAGQ is passed through to lme4::glmer()
    nagq = "m@devcomp$dims[['nAGQ']]"
    assert r_vector(nagq, m=model.r_model)[0] == 1
    model_agq = glmer(
        "survived ~ fare + (1 | pclass)", data=titanic, family="binomial", nAGQ=5
    )
    model_agq.fit()
    assert r_vector(nagq, m=model_agq.r_model)[0] == 5


@pytest.mark.parametrize(
    "conf_method", ["wald", pytest.param("boot", marks=pytest.mark.slow)]
)
def test_dispersion_glmer_ranef_var(sleep, conf_method):
    """Random-effect table for a GLMM with a dispersion parameter has one row per
    parameter plus the residual SD, which lme4 >= 2.0 leaves out of VarCorr()."""
    from pymer4.tidystats import sigma

    model = glmer(
        "Reaction ~ Days + (Days | Subject)", data=sleep, family="gamma", link="log"
    )
    model.fit(conf_method=conf_method, nboot=20, parallel="no", ncpus=1)

    assert sorted(zip(model.ranef_var["group"], model.ranef_var["term"])) == [
        ("Residual", "sd__Observation"),
        ("Subject", "cor__(Intercept).Days"),
        ("Subject", "sd__(Intercept)"),
        ("Subject", "sd__Days"),
    ]
    residual = model.ranef_var.filter(model.ranef_var["group"] == "Residual")
    assert np.isclose(residual["estimate"].item(), sigma(model.r_model))
    if conf_method == "boot":
        assert model.ranef_var["conf_low"].null_count() == 0
    assert isinstance(model.summary(), GT)


def test_glmer_control_options(titanic, r_vector):
    """Control options set at initialization reach lme4, as a dict or glmer_control().
    lme4 itself rejects a plain list of options for glmer()."""
    from pymer4.tidystats import glmer_control

    def optimizer(r_model):
        return r_vector("m@optinfo$optimizer", m=r_model)

    def maxfun(r_model):
        return r_vector("m@optinfo$control$maxfun", m=r_model)

    formula = "survived ~ fare + (1 | pclass)"

    from_dict = glmer(
        formula,
        data=titanic,
        family="binomial",
        control={"optimizer": "bobyqa", "optCtrl": {"maxfun": 1e5}},
    )
    from_dict.fit()
    assert optimizer(from_dict.r_model)[0] == "bobyqa"
    assert maxfun(from_dict.r_model)[0] == 1e5

    from_func = glmer(
        formula,
        data=titanic,
        family="binomial",
        control=glmer_control(optimizer="bobyqa", optCtrl={"maxfun": 1e5}),
    )
    from_func.fit()
    assert optimizer(from_func.r_model)[0] == "bobyqa"

    with pytest.raises(TypeError, match="when creating the model"):
        from_func.fit(control={"optimizer": "bobyqa"})


def test_glmer_summary_exponentiate_uses_r_odds_ratios(titanic, r_table):
    model = glmer("survived ~ fare + (1 | pclass)", data=titanic, family="binomial")
    model.fit()
    expected = r_table(
        """
        m <- lme4::glmer(survived ~ fare + (1 | pclass), d, family = binomial)
        as.data.frame(broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE, exponentiate = TRUE))
        """,
        d=titanic,
    )
    odds = model._result_fit_odds()
    for column in ["estimate", "conf_low", "conf_high", "p_value"]:
        np.testing.assert_allclose(odds[column], expected[column], rtol=1e-5)
    assert "std_error" not in odds.columns
    assert isinstance(model.summary(exponentiate=True), GT)


def test_exponentiate_after_boot_exponentiates_boot_interval(titanic):
    model = glmer("survived ~ fare + (1 | pclass)", data=titanic, family="binomial")
    model.fit(conf_method="boot", nboot=20, parallel="no", seed=1)
    odds = model._result_fit_odds()
    np.testing.assert_allclose(odds["conf_low"], np.exp(model.result_fit["conf_low"]))
    np.testing.assert_allclose(odds["conf_high"], np.exp(model.result_fit["conf_high"]))


@pytest.mark.parametrize(
    "formula, kwargs, r_family",
    [
        (
            "mpg ~ wt + (1 | cyl)",
            {"family": "Gamma", "link": "log"},
            'Gamma(link = "log")',
        ),
        ("am ~ wt + (1 | cyl)", {"family": "binomial"}, "binomial"),
    ],
)
def test_glmer_result_fit_matches_broom_mixed(
    mtcars, r_table, formula, kwargs, r_family
):
    m = glmer(formula, data=mtcars, **kwargs).fit()
    expected = r_table(
        f"""
        m <- lme4::glmer({formula}, d, family = {r_family})
        as.data.frame(broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE))
        """,
        d=mtcars,
    )
    assert "df" not in m.result_fit.columns
    for column in [
        "estimate",
        "std_error",
        "statistic",
        "p_value",
        "conf_low",
        "conf_high",
    ]:
        np.testing.assert_allclose(m.result_fit[column], expected[column], rtol=1e-5)


def test_glmer_unknown_conf_method(mtcars):
    with pytest.raises(ValueError, match="wald"):
        glmer("am ~ wt + (1 | cyl)", data=mtcars, family="binomial").fit(
            conf_method="satterthwaite"
        )


def test_glmer_fit_logs_hat_matrix_warning_without_printing(titanic, capsys):
    # lme4 warns about the .hat column augment() adds to every glmer fit
    model = glmer("survived ~ fare + (1 | pclass)", family="binomial", data=titanic)
    model.fit()
    assert any("hat matrix may not make sense" in m for m in model.r_console)
    assert "hat matrix" not in capsys.readouterr().out


def test_augment_response_columns_match_r(sleep, r_vector):
    # broom.mixed 0.2.9.7 misplaces these when .std_resid has NaNs (.hat above 1)
    data = sleep.with_columns(slow=(pl.col("Reaction") > 300).cast(pl.Int64))
    model = glmer("slow ~ Days + (Days | Subject)", data=data, family="binomial")
    model.fit(verbose=False)
    assert model.data[".std_resid"].null_count() > 0
    np.testing.assert_allclose(
        model.data[".mu"], r_vector("fitted(m)", m=model.r_model)
    )
    np.testing.assert_allclose(
        model.data[".eta"], r_vector('predict(m, type = "link")', m=model.r_model)
    )


@pytest.mark.slow
def test_glmer_profile_ci_matches_r(titanic, r_table):
    formula = "survived ~ fare + (1 | pclass)"
    model = glmer(formula, data=titanic, family="binomial")
    model.fit(conf_method="profile", verbose=False)
    expected = r_table(
        f"""m <- lme4::glmer({formula}, d, binomial)
        as.data.frame(confint(m, parm = "beta_", method = "profile"))""",
        d=titanic,
    )
    np.testing.assert_allclose(
        model.result_fit.select("conf_low", "conf_high").to_numpy(),
        expected.to_numpy(),
    )
