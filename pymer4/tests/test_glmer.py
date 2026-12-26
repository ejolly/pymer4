import numpy as np
from pymer4.models import glmer, lmer
from great_tables import GT
import polars as pl
import polars.selectors as cs
from rpy2.robjects.packages import importr
import pytest

lib_stats = importr("stats")


def test_glmer_basics(titanic):
    """Test basic glmer functionality with a binomial model."""
    from pymer4.models import glmer
    from pymer4 import load_dataset

    titanic = load_dataset("titanic")
    model = glmer("survived ~ fare + (1 | pclass)", data=titanic, family="binomial")
    model.fit()
    assert model.result_fit.shape == (2, 7)

    # Check that we have the right attributes
    assert model.family == "binomial"
    assert model.ranef is not None
    assert model.ranef_var is not None
    assert model.result_fit is not None

    # Basic assertions for a binomial model
    num_rfx = titanic.select("pclass").n_unique()
    assert model.ranef.shape == (num_rfx, 2)  # Intercept + by group

    # Intercept var
    assert model.ranef_var.shape == (1, 3)

    # Test different summary displays
    assert isinstance(model.summary(), GT)

    # Predictions are on response scale by default, i.e. probabilities for logistic lmm
    preds = model.predict(model.data)
    assert 0 <= preds.max() <= 1
    assert 0 <= preds.min() <= 1

    # Link scale, i.e. log-odds, as R's augment() gives .fitted
    preds = model.predict(model.data, type="link")
    assert preds.min() < 0 and preds.max() > 1
    assert np.allclose(preds, model.data[".fitted"].to_numpy().squeeze())


def test_glmer_categorical(titanic):
    """Test glmer with categorical predictors, ANOVA, and emmeans."""

    model = glmer("survived ~ sex + (1 | pclass)", data=titanic, family="binomial")
    model.set_factors({"sex": ["male", "female"]})
    model.fit()

    # ANOVA
    model.anova()
    assert isinstance(model.summary_anova(), GT)

    # Test emmeans
    # type='response' is the default
    # so the probability scale for logit models
    emmeans_result_prob = model.emmeans("sex")
    assert emmeans_result_prob.shape[0] == 2  # 2 sex levels

    # Contrasts on the link scale
    emmeans_contrasts = model.emmeans(
        "sex", contrasts={"female - male": [-1, 1]}, type="link"
    )
    assert emmeans_contrasts.shape[0] == 1

    # Same as parameter estimate for sex
    assert np.allclose(
        emmeans_contrasts["estimate"].item(), model.result_fit[-1, "estimate"]
    )

    # Get marginal comparison on the probability scale
    # which is odds ratio for logit models
    emmeans_contrasts_odds_ratio = model.emmeans(
        "sex", contrasts={"female - male": [-1, 1]}
    )
    assert "odds_ratio" in emmeans_contrasts_odds_ratio.columns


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


def test_glmer_link_functions(titanic):
    """Test different link functions for glmer models."""
    # Default link for binomial is logit
    model_logit = glmer(
        "survived ~ fare + (1 | pclass)", data=titanic, family="binomial"
    )
    model_logit.fit()

    # Explicitly set logit link
    model_logit_explicit = glmer(
        "survived ~ fare + (1 | pclass)", data=titanic, family="binomial", link="logit"
    )
    model_logit_explicit.fit()

    # Should be the same
    assert np.allclose(
        model_logit.varying_params.select(cs.numeric()),
        model_logit_explicit.varying_params.select(cs.numeric()),
    )

    # Test probit link
    model_probit = glmer(
        "survived ~ fare + (1 | pclass)", data=titanic, family="binomial", link="probit"
    )
    model_probit.fit()

    # Should be different from logit
    assert not np.allclose(
        model_logit.varying_params.select(cs.numeric()),
        model_probit.varying_params.select(cs.numeric()),
    )

    # Test cloglog link
    model_cloglog = glmer(
        "survived ~ fare + (1 | pclass)",
        data=titanic,
        family="binomial",
        link="cloglog",
    )
    model_cloglog.fit()

    # Should be different from logit and probit
    assert not np.allclose(
        model_logit.varying_params.select(cs.numeric()),
        model_cloglog.varying_params.select(cs.numeric()),
    )
    assert not np.allclose(
        model_probit.varying_params.select(cs.numeric()),
        model_cloglog.varying_params.select(cs.numeric()),
    )

    # Test poisson with different links
    model_poisson = glmer(
        "survived ~ fare + (1 | pclass)", data=titanic, family="poisson"
    )
    model_poisson.fit()

    model_poisson_log = glmer(
        "survived ~ fare + (1 | pclass)", data=titanic, family="poisson", link="log"
    )
    model_poisson_log.fit()

    # Default for poisson is log, so these should be the same
    assert np.allclose(
        model_poisson.varying_params.select(cs.numeric()),
        model_poisson_log.varying_params.select(cs.numeric()),
    )

    # Test poisson with identity link
    model_poisson_identity = glmer(
        "survived ~ fare + (1 | pclass)",
        data=titanic,
        family="poisson",
        link="identity",
    )
    model_poisson_identity.fit()

    # Should be different from log link
    assert not np.allclose(
        model_poisson.varying_params.select(cs.numeric()),
        model_poisson_identity.varying_params.select(cs.numeric()),
    )


def test_glmer_predict_simulate(titanic):
    """Test predict and simulate methods for glmer models."""
    model = glmer(
        "survived ~ fare + sex + (1 | pclass)", data=titanic, family="binomial"
    )
    model.set_factors("sex")
    model.fit()

    # Test simulations
    sims = model.simulate(nsim=5)
    assert sims.shape[0] == titanic.shape[0]
    assert sims.shape[1] == 5  # 5 simulation columns

    # For binomial models, simulations should be 0/1
    assert set(np.unique(sims.to_numpy().flatten())).issubset({0, 1})

    # Simulate ignoring class-level random effects
    sims_no_rfx = model.simulate(use_rfx=False).to_numpy().squeeze()

    sims = sims[:, 0].to_numpy()
    assert not np.allclose(sims, sims_no_rfx)


def test_glmer_conf_methods_and_nagq(titanic):
    """Test GLMM-specific conf_method validation, summary labels, and nAGQ pass-through."""
    from pymer4.tidystats.tables import _ci_label
    from rpy2.robjects import r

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
    get_nagq = r("function(m) m@devcomp$dims[['nAGQ']]")
    assert get_nagq(model.r_model)[0] == 1
    model_agq = glmer(
        "survived ~ fare + (1 | pclass)", data=titanic, family="binomial", nAGQ=5
    )
    model_agq.fit()
    assert get_nagq(model_agq.r_model)[0] == 5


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


def test_glmer_control_options(titanic):
    """Control options set at initialization reach lme4, as a dict or glmer_control().
    lme4 itself rejects a plain list of options for glmer()."""
    import rpy2.robjects as ro
    from pymer4.tidystats import glmer_control

    optimizer = ro.r("function(m) m@optinfo$optimizer")
    maxfun = ro.r("function(m) m@optinfo$control$maxfun")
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


@pytest.mark.slow
def test_exponentiate_after_boot_exponentiates_boot_interval(titanic):
    model = glmer("survived ~ fare + (1 | pclass)", data=titanic, family="binomial")
    model.fit(conf_method="boot", nboot=20, parallel="no", seed=1)
    odds = model._result_fit_odds()
    np.testing.assert_allclose(odds["conf_low"], np.exp(model.result_fit["conf_low"]))
    np.testing.assert_allclose(odds["conf_high"], np.exp(model.result_fit["conf_high"]))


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


def test_augment_response_columns_match_r(sleep):
    # broom.mixed 0.2.9.7 misplaces these when .std_resid has NaNs (.hat above 1)
    data = sleep.with_columns(slow=(pl.col("Reaction") > 300).cast(pl.Int64))
    model = glmer("slow ~ Days + (Days | Subject)", data=data, family="binomial")
    model.fit(verbose=False)
    assert model.data[".std_resid"].null_count() > 0
    np.testing.assert_allclose(model.data[".mu"], lib_stats.fitted(model.r_model))
    np.testing.assert_allclose(
        model.data[".eta"], lib_stats.predict(model.r_model, type="link")
    )
