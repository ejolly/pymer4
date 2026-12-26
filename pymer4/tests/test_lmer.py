import re
import polars as pl
from polars.testing import assert_frame_equal
import numpy as np
from pymer4.models import lmer, lm
from pymer4 import compare
from great_tables import GT
from polars import col
from pymer4 import load_dataset
from pymer4.expressions import center
from scipy.stats import pearsonr
import pytest


def test_lmm_basics(sleep):
    from pymer4 import load_dataset
    from pymer4.models import lmer

    sleep = load_dataset("sleep")

    num_rfx = sleep.select("Subject").n_unique()

    lmm = lmer("Reaction ~ 1 + (1 | Subject)", data=sleep)
    lmm.fit()

    # lmms store Blups and deviances as a polars dataframe with rfx level as the first column
    assert lmm.varying_params.shape == (num_rfx, 2)
    assert lmm.ranef.shape == (num_rfx, 2)

    # Intercept & Residual
    assert lmm.ranef_var.shape == (2, 3)
    # We augment with fits
    assert lmm.data.width == 14

    # Now with slopes things get wider
    lmm = lmer("Reaction ~ 1 + (Days | Subject)", data=sleep)
    lmm.fit()
    # lmms store Blups and deviances as a polars dataframe with rfx level as the first column
    assert lmm.varying_params.shape == (num_rfx, 3)
    assert lmm.ranef.shape == (num_rfx, 3)
    # Intercept, Slope, Correlation & Residual
    assert lmm.ranef_var.shape == (4, 3)

    # Multiple RFX creates dict of dataframes
    num_days = sleep.select("Days").n_unique()
    lmm = lmer("Reaction ~ Days + (1 | Subject) + (1 | Days)", data=sleep)
    lmm.fit()

    # now we have a list of 2 dataframes
    assert len(lmm.varying_params.keys()) == 2
    assert len(lmm.ranef.keys()) == 2
    # subID, intercept (varies), slope (fixed)
    assert lmm.varying_params["Subject"].shape == (num_rfx, 3)
    # dayID, intercept (varies), slope (fixed)
    assert lmm.varying_params["Days"].shape == (num_days, 3)
    # subID, intercept deviance
    assert lmm.ranef["Subject"].shape == (num_rfx, 2)
    # dayID, intercept deviance
    assert lmm.ranef["Days"].shape == (num_days, 2)
    # 2 intercepts and residual
    assert lmm.ranef_var.shape == (3, 3)

    assert isinstance(lmm.summary(), GT)

    preds = lmm.predict(lmm.data)
    assert np.allclose(preds, lmm.data[".fitted"].to_numpy().squeeze())


def test_lmm_conf_methods(sleep):
    # Bootstrapped CIs
    lmm = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    lmm.fit()
    assert lmm.ranef_var.shape == (4, 3)

    # Lmer supports: satterthwaite, wald, and boot
    standard_ci = lmm.result_fit.select("conf_low", "conf_high").to_numpy()
    lmm.fit(conf_method="wald")
    wald_ci = lmm.result_fit.select("conf_low", "conf_high").to_numpy()

    lmm.fit(conf_method="boot", nboot=100)
    assert lmm.result_boots.shape == (100, 6)
    assert lmm.ranef_var["conf_low"].is_null().sum() == 0
    assert lmm.ranef_var["conf_high"].is_null().sum() == 0
    # This is equivalent to using the confint function directly
    boot_ci = lmm.result_fit.select("conf_low", "conf_high").to_numpy()

    assert not np.allclose(standard_ci, wald_ci)
    assert not np.allclose(standard_ci, boot_ci)
    assert not np.allclose(wald_ci, boot_ci)

    # Make sure we can handle multiple RFX
    lmm = lmer("Reaction ~ Days + (1 | Subject) + (1 | Days)", data=sleep)
    lmm.fit(conf_method="boot", nboot=100)
    assert lmm.result_boots.shape == (100, 5)
    assert isinstance(lmm.varying_params, dict)
    assert isinstance(lmm.ranef, dict)
    assert len(lmm.varying_params.keys()) == 2
    assert len(lmm.ranef.keys()) == 2

    # Unsupported methods fail before calling R with a clear error
    with pytest.raises(ValueError, match="conf_method must be one of"):
        lmm.fit(conf_method="parametric")


def test_lmm_logging(sleep, capsys):
    # By default we log and display all R messages
    deg_lmm = lmer("Reaction ~ Days + (1 | Subject) + (1 | Days)", data=sleep)

    # Model is degenerate so we should see a singular fit warning
    deg_lmm.fit()
    captured = capsys.readouterr()
    assert captured.out and "singular" in captured.out

    # Which we can suppress, but still store
    deg_lmm.fit(verbose=False)
    captured = capsys.readouterr()
    assert not captured.out

    # And show on demand
    deg_lmm.show_logs()
    captured = capsys.readouterr()
    assert captured.out and "singular" in captured.out

    # Also applies to non-warnings like bootstrapping messages
    good_lmm = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    good_lmm.fit()
    good_lmm.show_logs()

    # Good model no warnings
    assert not capsys.readouterr().out


def test_categorical_lmm(penguins):
    m = lmer("bill_length_mm ~ sex + island + (1 | species)", data=penguins)
    m.set_factors(["sex", "island"])
    m.fit()
    m.anova()
    assert isinstance(m.summary_anova(), GT)
    assert m.result_anova.shape == (2, 5)

    # Test emmeans
    assert m.emmeans("sex").shape == (3, 6)
    assert m.emmeans("island").shape == (3, 6)
    assert m.emmeans("sex", by="island").shape == (9, 7)

    # Test contrasts with multiple comparisons correction
    sidak_p = (
        m.emmeans("sex", by="island", contrasts="pairwise", p_adjust="sidak")
        .select("p_value")
        .to_numpy()
    )
    tukey_p = (
        m.emmeans("sex", by="island", contrasts="pairwise", p_adjust="tukey")
        .select("p_value")
        .to_numpy()
    )
    bonf_p = (
        m.emmeans("sex", by="island", contrasts="pairwise", p_adjust="bonf")
        .select("p_value")
        .to_numpy()
    )
    unc_p = (
        m.emmeans("sex", by="island", contrasts="pairwise", p_adjust="none")
        .select("p_value")
        .to_numpy()
    )
    assert len(sidak_p) == 9
    assert unc_p.sum() < tukey_p.sum() < sidak_p.sum() < bonf_p.sum()

    # 2 factors and 1 continuous
    df = load_dataset("sample_data")
    model = lmer(
        "DV ~ IV1*IV3*DV_l + (IV1|Group)",
        data=df.with_columns(center("IV1")),
    )
    model.set_factors({"IV3": ["0.5", "1.0", "1.5"], "DV_l": ["0", "1"]})
    model.set_contrasts({"IV3": "contr.sum", "DV_l": "contr.sum"})
    model.fit()

    # 3 means
    out = model.emmeans("IV3", p_adjust="sidak")
    assert out.shape == (3, 6)

    # 2 means
    out = model.emmeans("DV_l", p_adjust="sidak")
    assert out.shape == (2, 6)

    # 1 slope, which matches sumary output
    # since we centered and used sum coding
    out = model.emtrends("IV1")
    assert out.shape == (1, 5)  # drop var name?
    trend = out.select("IV1_trend").item()
    beta = model.result_fit.filter(col("term") == "IV1").select("estimate").item()
    assert np.allclose(trend, beta)

    # Slope diffs of IV1 across 2 levels of DV_l
    out = model.emtrends("IV1", "DV_l")
    assert out.shape == (2, 6)
    out = model.emtrends("IV1", "DV_l", contrasts="pairwise")
    assert out.shape == (1, 8)

    # 2 continuous and 1 factor
    model = lmer(
        "DV ~ IV1*IV3*DV_l + (IV1|Group)",
        data=df.with_columns(center("IV1"), center("IV3")),
    )
    model.set_factors({"DV_l": ["0", "1"]})
    model.set_contrasts({"DV_l": "contr.sum"})
    model.fit()

    # Difference between slopes of IV3 at both levels of DV_l
    slope_diffs = (
        model.emtrends("IV3", by="DV_l", contrasts="pairwise").select("estimate").item()
    )
    # Equivalent to the model beta, which is half the diff because of sum-coding
    interaction_beta = (
        model.result_fit.filter(col("term") == "IV3:DV_l1").select("estimate").item()
        * 2
    )
    assert np.allclose(slope_diffs, interaction_beta)
    # Stratify continuous by other continuous at it's mean which is what
    # the marginal slope is since we mean-centered
    at_mean = model.emtrends("IV1", by="IV3", at={"IV3": model.data["IV3"].mean()})
    assert_frame_equal(at_mean.drop("IV3"), model.emtrends("IV1"))


def test_model_comparison(sleep):
    sleep = load_dataset("sleep")
    intercept_only = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    slope_only = lmer("Reaction ~ Days + (0 + Days | Subject)", data=sleep)

    assert not intercept_only.fitted
    assert not slope_only.fitted

    # Unfit models will be auto-fit
    out = compare(intercept_only, slope_only, pretty=True)
    assert isinstance(out, GT)
    assert intercept_only.fitted
    assert slope_only.fitted

    # Multiple calls will not refit
    out = compare(intercept_only, slope_only)

    # Works if models are fit manually before-hand
    intercept_only = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    slope_only = lmer("Reaction ~ Days + (0 + Days | Subject)", data=sleep)
    intercept_only.fit()
    slope_only.fit()
    out2 = compare(intercept_only, slope_only)
    assert out.equals(out2)

    # Or if some models are fit and others arent
    intercept_only = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    intercept_only.fit()
    slope_only = lmer("Reaction ~ Days + (0 + Days | Subject)", data=sleep)
    out2 = compare(intercept_only, slope_only)

    # Or if models are fit via different methods
    intercept_only.fit()
    slope_only.fit(conf_method="boot", nboot=100)
    out3 = compare(intercept_only, slope_only)
    assert out.equals(out3)

    # We can't compute p-vals if models have same number of params
    # so we replace with nans
    pvals = out2[:, -1].to_numpy()
    assert all(np.isnan(pvals))

    # Compare 3 models
    both = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    out4 = compare(intercept_only, slope_only, both)
    assert out4.shape == (3, 10)

    # Compare to OLS via lme4's LRT, which reports -2*log(L)
    ols = lm("Reaction ~ Days", data=sleep)
    assert "minus2logL" in compare(both, ols).columns
    # We can only use LRT with lmm models
    assert "minus2logL" in compare(both, ols, test="F").columns

    # But other tests when comparing lm/glm models: R's F test has a statistic,
    # its chi-square test none
    ols2 = lm("Reaction ~ 1", data=sleep)
    assert "statistic" in compare(ols, ols2).columns
    assert "statistic" not in compare(ols, ols2, test="LRT").columns


def test_predict_simulate(sleep):
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    model.fit()
    fits = model.data.select(".fitted").to_numpy().squeeze()

    # By default model will condition on random effects
    preds = model.predict(model.data)
    assert np.allclose(fits, preds)
    # But we can tell it not to
    preds_without_rfx = model.predict(model.data, use_rfx=False)
    assert not np.allclose(preds, preds_without_rfx)

    assert pearsonr(fits, preds).statistic > pearsonr(fits, preds_without_rfx).statistic

    # We can incorporate rfx just like predict method
    # And respect random seeds
    sims = model.simulate(1, seed=1, use_rfx=True)
    sims2 = model.simulate(1, seed=1, use_rfx=True)
    assert sims.equals(sims2)

    # But we can ignore them
    sims_no_rfx = model.simulate(1, seed=1, use_rfx=False).to_numpy().squeeze()

    sims = sims.to_numpy().squeeze()
    assert not np.allclose(sims, sims_no_rfx)

    data = model.data.select("Reaction").to_numpy().squeeze()
    assert pearsonr(data, sims).statistic > pearsonr(data, sims_no_rfx).statistic


def test_reml_ml(sleep):
    reml = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    reml.fit()
    assert reml._REML
    reml.report()
    assert "REML" in reml._report

    ml = lmer("Reaction ~ Days + (Days | Subject)", data=sleep, REML=False)
    ml.fit()
    assert not ml._REML
    assert not ml._init_kwargs["REML"]
    ml.report()
    assert "REML" not in ml._report


def test_control_options(sleep):
    """Control options set at initialization reach lme4, as a dict or lmer_control()."""
    import rpy2.robjects as ro
    from pymer4.tidystats import lmer_control

    optimizer = ro.r("function(m) m@optinfo$optimizer")
    ftol = ro.r("function(m) m@optinfo$control$FtolAbs")
    formula = "Reaction ~ Days + (Days | Subject)"

    default = lmer(formula, data=sleep)
    default.fit()
    assert optimizer(default.r_model)[0] == "nloptwrap"

    from_dict = lmer(
        formula,
        data=sleep,
        control={"optimizer": "Nelder_Mead", "optCtrl": {"FtolAbs": 1e-8}},
    )
    from_dict.fit()
    assert optimizer(from_dict.r_model)[0] == "Nelder_Mead"
    assert ftol(from_dict.r_model)[0] == 1e-8
    # Refitting keeps the same options
    from_dict.fit(conf_method="wald")
    assert optimizer(from_dict.r_model)[0] == "Nelder_Mead"

    from_func = lmer(
        formula,
        data=sleep,
        control=lmer_control(optimizer="Nelder_Mead", optCtrl={"FtolAbs": 1e-8}),
    )
    from_func.fit()
    assert optimizer(from_func.r_model)[0] == "Nelder_Mead"
    assert np.allclose(from_func.params["estimate"], from_dict.params["estimate"])

    # Control options passed to .fit() would be silently ignored, so they're an error
    with pytest.raises(TypeError, match="when creating the model"):
        default.fit(control={"optimizer": "bobyqa"})


def test_anova_keeps_satterthwaite_df_above_3000_rows(sleep):
    """emmeans switches to asymptotic tests above 3000 rows unless its limit is lifted."""
    import polars as pl

    big = pl.concat([sleep] * 20)
    assert big.height > 3000
    m = lmer("Reaction ~ Days + (Days | Subject)", data=big)
    m.fit(verbose=False)
    m.anova()
    assert m.result_anova["df2"].is_finite().all()
    means = m.emmeans("Days", at={"Days": [0, 5]})
    assert means["df"].is_finite().all()


def test_jointtest_kwargs_keep_satterthwaite(r_table, sleep_g):
    big = pl.concat([sleep_g] * 20)
    assert big.height > 3000
    m = lmer("Reaction ~ Days * g + (1 | Subject)", data=big)
    m.fit(verbose=False)
    m.jointtest(jointtest_kwargs={"by": "g"})

    expected = r_table(
        """
        m <- lmerTest::lmer(Reaction ~ Days * g + (1 | Subject), d)
        as.data.frame(emmeans::joint_tests(
            m, by = "g", lmer.df = "satterthwaite", lmerTest.limit = Inf
        ))
        """,
        d=big,
    )
    expected = expected.rename({"model term": "term"})
    assert_frame_equal(m.result_jointtest, expected, check_dtypes=False)


def test_diag_random_effects_match_r(r_table, sleep):
    m = lmer("Reaction ~ Days + diag(Days | Subject)", data=sleep)
    m.fit(verbose=False)

    expected = r_table(
        """
        m <- lmerTest::lmer(Reaction ~ Days + diag(Days | Subject), d)
        as.data.frame(broom.mixed::tidy(m, effects = "ran_pars"))
        """,
        d=sleep,
    )
    columns = ["group", "term", "estimate"]
    assert_frame_equal(m.varying_spread_corr.select(columns), expected.select(columns))


def test_anova_accepts_verbose(sleep, capsys):
    m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    m.fit(verbose=False)
    capsys.readouterr()
    m.anova(verbose=False)
    assert capsys.readouterr().out == ""
    assert m.result_anova is not None


def test_compare_reports_r_fit_statistics(sleep):
    from pymer4.tidystats import tidy_anova

    intercept_only = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    both = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    intercept_only.fit()
    both.fit()

    # lme4 refits REML models with ML; AIC, BIC and logLik come from those refits
    expected = tidy_anova(intercept_only.r_model, both.r_model)
    out = compare(intercept_only, both, refit=True)
    for name in ["AIC", "BIC", "logLik", "npar", "statistic"]:
        assert np.allclose(
            out[name].to_numpy(), expected[name].to_numpy(), equal_nan=True
        )
    # lme4 orders models by number of parameters, whatever order they are given in
    assert compare(both, intercept_only, refit=True).equals(out)


def test_compare_mixed_and_ols_in_any_order(sleep):
    both = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    ols = lm("Reaction ~ Days", data=sleep)
    ols_first = compare(ols, both)
    assert ols_first.equals(compare(both, ols))
    assert ols_first["npar"].to_list() == [3, 6]


def test_emmeans_default_leaves_adjustment_to_emmeans(penguins):
    m = lmer("bill_length_mm ~ sex + island + (1 | species)", data=penguins)
    m.set_factors(["sex", "island"])
    m.fit()
    means = m.emmeans("island", verbose=False)
    assert means.equals(m.emmeans("island", p_adjust="none", verbose=False))
    pairwise = m.emmeans("island", contrasts="pairwise", verbose=False)
    tukey = m.emmeans("island", contrasts="pairwise", p_adjust="tukey", verbose=False)
    assert pairwise.equals(tukey)


def test_fit_passes_predict_only_arguments_it_uses(sleep):
    # lme4's predict() warns about unused arguments it is passed
    m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    m.fit(conf_method="boot", nboot=10, verbose=False)
    assert not any("unused arguments" in msg for msg in m.r_console)


MAXIMAL_CAKE = "angle ~ recipe * temperature + (recipe * temperature | replicate)"


def test_repeated_r_warning_logged_once(cake):
    # lmer() emits the warning, then model_parameters() refits and emits it twice more
    m = lmer(MAXIMAL_CAKE, data=cake)
    m.fit(verbose=False)
    warnings = [entry for entry in m.r_console if "negative eigenvalues" in entry]
    assert len(warnings) == 1


def test_contrasts_code_random_effects(r_table, sleep_g):
    m = lmer("Reaction ~ g + (g | Subject)", data=sleep_g)
    m.set_contrasts({"g": "contr.sum"})
    m.fit()
    # The coding is set on the column, so the random-effect terms use it too
    expected = r_table(
        """
        d$g <- factor(d$g)
        contrasts(d$g) <- contr.sum(levels(d$g))
        m <- lmerTest::lmer(Reaction ~ g + (g | Subject), d)
        r <- lme4::ranef(m)$Subject
        data.frame(level = rownames(r), r, check.names = FALSE)
        """,
        d=sleep_g,
    )
    assert m.ranef.columns == expected.columns
    for column in expected.columns[1:]:
        assert m.ranef[column].to_list() == pytest.approx(expected[column].to_list())


SUM_CODING = ("set_contrasts", {"g": "contr.sum"})
LEVEL_ORDER = ("set_factors", {"g": ["c", "a", "b"]})


@pytest.mark.parametrize(
    "call, declare, value, lost",
    [
        ("factor(g)", *SUM_CODING, "coding"),
        ("C(g, contr.helmert)", *SUM_CODING, "coding"),
        ('relevel(factor(g), ref = "a")', *LEVEL_ORDER, "level"),
        ("C(g, contr.sum)", *SUM_CODING, None),
        ("factor(g)", *LEVEL_ORDER, None),
    ],
)
def test_formula_call_discarding_declaration_raises(
    sleep_g, call, declare, value, lost
):
    m = lmer(f"Reaction ~ {call} + (1 | Subject)", data=sleep_g)
    getattr(m, declare)(value)
    if lost is None:
        m.fit()
        assert m.fitted
    else:
        with pytest.raises(ValueError, match=f"{re.escape(call)}.*{lost}.*'g'"):
            m.fit()


def test_datawizard_transforms_random_slopes(r_table, sleep):
    m = lmer("Reaction ~ center(Days) + (center(Days) | Subject)", data=sleep)
    m.fit()
    raw_model = "m <- lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)"

    # The two models are equivalent, but lme4's optimizer stops at slightly
    # different estimates, hence the tolerance
    expected = r_table(f"{{{raw_model}; predict(m, d[c(3, 50), ])}}", d=sleep)
    np.testing.assert_allclose(m.predict(sleep[[2, 49]]), expected["value"], rtol=1e-4)

    expected = r_table(
        f"{{{raw_model}; predict(m, data.frame(Days = 4), re.form = NA)}}", d=sleep
    )
    prediction = m.empredict({"Days": [4]})["prediction"]
    np.testing.assert_allclose(prediction, expected["value"], rtol=1e-4)


def test_data_is_users_data(sleep_g):
    m = lmer("Reaction ~ scale(Days) + g + (1 | Subject)", data=sleep_g)
    m.set_factors({"g": ["c", "a", "b"]})
    m.set_contrasts({"g": "contr.sum"})
    m.fit()
    first_params = m.params
    m.fit()
    added = [c for c in m.data.columns if c not in sleep_g.columns]
    assert ".fitted" in added
    assert all(c.startswith(".") for c in added)
    assert m.data.select(sleep_g.columns).equals(sleep_g)
    assert m.params.equals(first_params)


# Same fixed effects, different random effects
SAME_FIXED = ("Reaction ~ Days + (1 | Subject)", "Reaction ~ Days + (Days | Subject)")


@pytest.mark.parametrize(
    "small, big, refit, r_refit",
    [
        (*SAME_FIXED, "auto", "FALSE"),
        (
            "Reaction ~ 1 + (1 | Subject)",
            "Reaction ~ Days + (1 | Subject)",
            "auto",
            "TRUE",
        ),
        (*SAME_FIXED, True, "TRUE"),
        (
            "Reaction ~ 1 + (1 | Subject)",
            "Reaction ~ Days + (1 | Subject)",
            False,
            "FALSE",
        ),
    ],
    ids=["auto-same-fixed", "auto-different-fixed", "refit-true", "refit-false"],
)
def test_compare_refit_matches_r(r_table, sleep, small, big, refit, r_refit):
    out = compare(lmer(small, data=sleep), lmer(big, data=sleep), refit=refit)
    expected = r_table(
        f"""
        m1 <- lmerTest::lmer({small}, d)
        m2 <- lmerTest::lmer({big}, d)
        as.data.frame(broom::tidy(anova(m1, m2, refit = {r_refit})))
        """,
        d=sleep,
    )
    out = out.drop("model", "formula")
    assert_frame_equal(
        out.cast(pl.Float64),
        expected.select(out.columns).cast(pl.Float64),
        check_exact=False,
    )


def test_compare_reports_reml_comparison(sleep):
    a = lmer(SAME_FIXED[0], data=sleep)
    a.fit(verbose=False)
    b = lmer(SAME_FIXED[1], data=sleep)
    b.fit(verbose=False)
    compare(a, b)
    assert any(line.startswith("pymer4:") and "REML" in line for line in a.r_console)


def test_compare_logs_to_first_model(sleep):
    a = lmer("Reaction ~ 1 + (1 | Subject)", data=sleep)
    a.fit(verbose=False)
    b = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    b.fit(verbose=False)
    # The last model to call R before compare()
    other = lm("Reaction ~ Days", data=sleep)
    other.fit(verbose=False)
    compare(a, b)
    assert any("refitting model(s) with ML" in line for line in a.r_console)
    assert other.r_console == []


def test_fit_prints_r_messages_once(cake, capsys):
    # fit() methods call their parent's fit(), each decorated with enable_logging
    m = lmer(MAXIMAL_CAKE, data=cake)
    m.fit()
    assert capsys.readouterr().out.count("R messages:") == 1


def test_null_factor_values_are_dropped(r_table, sleep_missing):
    m = lmer("Reaction ~ factor(Days) + (1 | Subject)", data=sleep_missing)
    m.fit()
    expected = r_table(
        """d$Days[is.nan(d$Days)] <- NA
        b <- lme4::fixef(lmerTest::lmer(Reaction ~ factor(Days) + (1 | Subject), d))
        data.frame(term = names(b), estimate = b)""",
        d=sleep_missing,
    )
    assert m.params["term"].to_list() == expected["term"].to_list()
    np.testing.assert_allclose(m.params["estimate"], expected["estimate"])
    assert m.design_matrix.height == 176  # 3 rows have no Reaction, 1 has no Days


def test_new_data_keeps_training_type(r_table, sleep):
    # The IDs reach R as doubles in training; these rows alone would be integers,
    # which R labels "100000", not "1e+05"
    data = sleep.with_columns(
        uid=pl.when(col("Subject") == 308)
        .then(100_000)
        .otherwise(col("Subject") + 3_000_000_000)
    )
    m = lmer("Reaction ~ Days + (1 | uid)", data=data)
    m.fit()
    expected = r_table(
        """d$uid <- ifelse(d$Subject == 308, 100000, d$Subject + 3e9)
        m <- lmerTest::lmer(Reaction ~ Days + (1 | uid), d)
        predict(m, d[d$uid == 100000, ])""",
        d=sleep,
    )["value"]
    new = data.filter(col("uid") == 100_000)
    np.testing.assert_allclose(m.predict(new), expected)


def test_emmeans_means_at_continuous_values(r_table, cake):
    m = lmer("angle ~ recipe * temperature + (1 | replicate)", data=cake)
    m.fit(verbose=False)
    result = m.emmeans("temperature", at={"temperature": [175, 225]})
    expected = r_table(
        """
        m <- lmerTest::lmer(angle ~ recipe * temperature + (1 | replicate), d)
        as.data.frame(emmeans::emmeans(m, ~temperature,
            at = list(temperature = c(175, 225)), lmer.df = "satterthwaite"
        ))[c("emmean", "SE", "df")]
        """,
        d=cake,
    )
    np.testing.assert_allclose(result.select("emmean", "SE", "df"), expected)


def test_lmer_emmeans_weights(mtcars, r_table):
    model = "mpg ~ wt * cyl + am + (1 | gear)"
    data = mtcars.with_columns(col("cyl", "am").cast(pl.String))
    m = lmer(model, data=data).fit(verbose=False)
    for table, call in [
        (m.emmeans("am", weights="cells"), '"am", weights = "cells"'),
        (
            m.emtrends("wt", weights="proportional"),
            '~1, var = "wt", weights = "proportional"',
        ),
    ]:
        function = "emtrends" if "var" in call else "emmeans"
        expected = r_table(
            f"""
            m <- lmerTest::lmer({model}, data = d)
            as.data.frame(emmeans::{function}(m, {call}, lmer.df = "satterthwaite"))
            """,
            d=data,
        )
        columns = expected.columns[1:]
        assert_frame_equal(table.select(columns), expected.select(columns))


def test_varying_spread_corr_match_r(r_table, sleep):
    m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit(verbose=False)
    expected = r_table(
        """
        m <- lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)
        t <- as.data.frame(broom.mixed::tidy(m, effects = "ran_pars", conf.int = TRUE))
        t[, colSums(!is.na(t)) > 0, drop = FALSE]
        """,
        d=sleep,
    ).drop("effect", strict=False)
    assert_frame_equal(m.varying_spread_corr, expected)


@pytest.mark.parametrize("conf_method", ["satterthwaite", "profile", "wald"])
def test_result_fit_matches_broom_mixed(sleep, r_table, conf_method):
    m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit(
        conf_method=conf_method
    )
    r_conf_method = {"profile": "profile", "wald": "Wald"}.get(conf_method)
    expected = r_table(
        f"""
        m <- lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)
        t <- as.data.frame(broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE))
        if ({"TRUE" if r_conf_method else "FALSE"}) {{
            ci <- broom.mixed::tidy(as(m, "lmerMod"), effects = "fixed", conf.int = TRUE,
                                    conf.method = "{r_conf_method}")
            t$conf.low <- ci$conf.low; t$conf.high <- ci$conf.high
        }}
        t
        """,
        d=sleep,
    )
    for column in ["estimate", "std_error", "df", "p_value", "conf_low", "conf_high"]:
        np.testing.assert_allclose(m.result_fit[column], expected[column], rtol=1e-5)


@pytest.mark.parametrize("conf_method", ["ml1", "normal"])
def test_lmer_unknown_conf_method(sleep, conf_method):
    with pytest.raises(ValueError, match="satterthwaite"):
        lmer("Reaction ~ Days + (1 | Subject)", data=sleep).fit(conf_method=conf_method)


def test_fixef_matches_lme4(sleep, r_table):
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit()
    expected = r_table(
        """f <- lme4::fixef(lme4::lmer(Reaction ~ Days + (Days | Subject), d))
        data.frame(term = names(f), estimate = unname(f))""",
        d=sleep,
    )
    assert_frame_equal(model.fixef, expected)


def test_compare_names_models(sleep, r_table):
    big = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
    small = lmer("Reaction ~ 1 + (1 | Subject)", data=sleep)
    out = compare(big, small)
    order = r_table(
        """big <- lme4::lmer(Reaction ~ Days + (Days | Subject), d)
        small <- lme4::lmer(Reaction ~ 1 + (1 | Subject), d)
        data.frame(name = rownames(anova(big, small, model.names = c("big", "small"))))""",
        d=sleep,
    )["name"]
    formulas = {"big": big.formula, "small": small.formula}
    assert out.columns[:2] == ["model", "formula"]
    assert out["model"].to_list() == [1, 2]
    assert out["formula"].to_list() == [formulas[name] for name in order]


def test_lmer_empredict_satterthwaite_above_3000_rows(sleep, r_table):
    # 20 copies of each subject, with noise so the copies differ
    copies = [sleep.with_columns(Subject=col("Subject") * 100 + i) for i in range(20)]
    big = pl.concat(copies)
    big = big.with_columns(
        Reaction=col("Reaction") + np.random.default_rng(0).normal(0, 10, big.height)
    )
    assert big.height > 3000
    m = lmer("Reaction ~ Days + (Days | Subject)", data=big).fit(verbose=False)
    out = m.empredict({"Days": [0, 5]})
    expected = r_table(
        """m <- lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)
        grid <- emmeans::ref_grid(m, at = list(Days = c(0, 5)),
                                  lmer.df = "satterthwaite", lmerTest.limit = Inf)
        as.data.frame(summary(grid, infer = c(TRUE, FALSE)))""",
        d=big,
    )
    columns = ["df", "lower_CL", "upper_CL"]
    assert_frame_equal(out.select(columns), expected.select(columns))


def test_lmer_summary_random_effect_rows(sleep_g, r_table):
    formula = "Reaction ~ Days + (Days | Subject) + (1 | g)"
    html = lmer(formula, data=sleep_g).fit(verbose=False).summary().as_raw_html()
    # Row labels: group and statistic ("Subject-cor"), then the term without
    # broom.mixed's "sd__" or "cor__" prefix ("(Intercept).Days")
    expected = r_table(
        f"""t <- broom.mixed::tidy(lmerTest::lmer({formula}, d), effects = "ran_pars")
        data.frame(
            rfx = paste(t$group, sub("__.*", "", t$term), sep = "-"),
            param = sub("^[a-z]+__", "", t$term)
        )""",
        d=sleep_g,
    )
    n = expected.height
    rfx = re.findall(r'headers="rfx"[^>]*>(.*?)</td>', html)[:n]
    param = re.findall(r'headers="param"[^>]*>(.*?)</td>', html)[:n]
    assert rfx == expected["rfx"].to_list()
    assert param == expected["param"].to_list()


def test_compare_prints_r_messages_once(sleep, capsys):
    a = lmer("Reaction ~ 1 + (1 | Subject)", data=sleep).fit(verbose=False)
    b = lmer("Reaction ~ Days + (1 | Subject)", data=sleep).fit(verbose=False)
    for _ in range(2):
        compare(a, b)
        assert capsys.readouterr().out.count("refitting model(s) with ML") == 1
    assert sum("refitting model(s) with ML" in line for line in a.r_console) == 1


def test_lmer_simulate_matches_r_default(sleep, r_table):
    m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit(verbose=False)
    expected = r_table(
        """m <- lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)
        as.data.frame(simulate(m, nsim = 3, seed = 42))""",
        d=sleep,
    )
    assert_frame_equal(m.simulate(3, seed=42), expected)


def test_lmer_predict_re_form_wins(sleep, r_table):
    from rpy2.robjects import NA_Logical

    m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit(verbose=False)
    expected = r_table(
        """m <- lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)
        predict(m, d, re.form = NA)""",
        d=sleep,
    )
    np.testing.assert_allclose(m.predict(sleep, re_form=NA_Logical), expected["value"])


@pytest.mark.slow
def test_lmer_boot_conf_level_matches_bootmer(sleep, r_table):
    m = lmer("Reaction ~ Days + (1 | Subject)", data=sleep)
    m.fit(conf_method="boot", nboot=50, seed=1, conf_level=0.9, verbose=False)
    # bootMer() simulates every replicate's data before refitting, in parallel
    # or not, so set.seed() alone reproduces it
    expected = r_table(
        """m <- lmerTest::lmer(Reaction ~ Days + (1 | Subject), d)
        set.seed(1)
        b <- lme4::bootMer(m, lme4::fixef, nsim = 50)
        as.data.frame(broom::tidy(b, conf.int = TRUE, conf.level = 0.9))""",
        d=sleep,
    )
    np.testing.assert_allclose(
        m.result_fit.select("conf_low", "conf_high").to_numpy(),
        expected.select("conf_low", "conf_high").to_numpy(),
    )


def test_grouping_only_call_keeps_coding(sleep_g, r_table):
    # factor(g) in a grouping term does not discard g's coding in the fixed effects
    formula = "Reaction ~ Days + g + (1 | Subject) + (1 | Subject:factor(g))"
    m = lmer(formula, data=sleep_g).set_contrasts({"g": "contr.sum"}).fit(verbose=False)
    expected = r_table(
        f"""d$g <- factor(d$g)
        contrasts(d$g) <- contr.sum(nlevels(d$g))
        as.data.frame(broom.mixed::tidy(lmerTest::lmer({formula}, d), effects = "fixed"))""",
        d=sleep_g,
    )
    assert m.result_fit["term"].to_list() == expected["term"].to_list()
    np.testing.assert_allclose(m.result_fit["estimate"], expected["estimate"])
