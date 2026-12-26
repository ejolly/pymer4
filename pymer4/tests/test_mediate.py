import numpy as np
import polars as pl
import pytest
import rpy2.robjects as ro
from polars.testing import assert_frame_equal
from rpy2.rinterface_lib.embedded import RRuntimeError

from pymer4 import mediate
from pymer4.models import glm, glmer, lm, lmer
from pymer4.tidystats.bridge import R2polars, polars2R

# R's values for the given fields of a mediation::mediate() result, one row per
# field. The total effect is tau.coef with tau.ci and tau.p; every other effect
# f has f.ci and f.p
r_mediate_rows = ro.r(
    r"""
    function(model_m, model_y, fields, seed = 1, ...) {
        set.seed(seed)
        out <- mediation::mediate(model_m, model_y, ...)
        stem <- sub("\\.coef$", "", fields)
        data.frame(
            estimate = sapply(fields, function(f) out[[f]]),
            conf_low = sapply(stem, function(f) out[[paste0(f, ".ci")]][1]),
            conf_high = sapply(stem, function(f) out[[paste0(f, ".ci")]][2]),
            p_value = sapply(stem, function(f) out[[paste0(f, ".p")]])
        )
    }
    """
)
NUMERIC = ["estimate", "conf_low", "conf_high", "p_value"]


def r_rows(model_m, model_y, fields, **kwargs):
    """R's table rows for two fitted pymer4 models"""
    return R2polars(
        r_mediate_rows(model_m.r_model, model_y.r_model, ro.StrVector(fields), **kwargs)
    )


def test_mediate_matches_r(mtcars):
    model_m = lm("wt ~ hp", mtcars)
    model_y = lm("mpg ~ wt + hp", mtcars)
    ro.r("set.seed(1)")
    out = mediate(model_m, model_y, treat="hp", mediator="wt", nboot=50)
    assert out["effect"].to_list() == ["ACME", "ADE", "Total Effect", "Prop. Mediated"]
    expected = r_rows(
        model_m,
        model_y,
        ["d1", "z0", "tau.coef", "n0"],
        treat="hp",
        mediator="wt",
        boot=True,
        sims=50,
    )
    assert_frame_equal(out.select(NUMERIC), expected.select(NUMERIC))


def test_mediate_binomial_outcome_rows(mtcars):
    model_m = lm("wt ~ hp", mtcars)
    model_y = glm("am ~ wt + hp", mtcars, family="binomial")
    ro.r("set.seed(1)")
    out = mediate(model_m, model_y, treat="hp", mediator="wt", nboot=50)
    assert out["effect"].to_list() == [
        "ACME (control)",
        "ACME (treated)",
        "ADE (control)",
        "ADE (treated)",
        "Total Effect",
        "Prop. Mediated (control)",
        "Prop. Mediated (treated)",
        "ACME (average)",
        "ADE (average)",
        "Prop. Mediated (average)",
    ]
    expected = r_rows(
        model_m,
        model_y,
        ["d0", "d1", "z0", "z1", "tau.coef", "n0", "n1", "d.avg", "z.avg", "n.avg"],
        treat="hp",
        mediator="wt",
        boot=True,
        sims=50,
    )
    assert_frame_equal(out.select(NUMERIC), expected.select(NUMERIC))


def test_mediate_mixed_matches_r(sample_data):
    model_m = lmer("IV2 ~ IV1 + (1 | Group)", sample_data)
    model_y = lmer("DV ~ IV2 + IV1 + (1 | Group)", sample_data)
    ro.r("set.seed(1)")
    out = mediate(model_m, model_y, treat="IV1", mediator="IV2", nboot=50)
    assert out["effect"].to_list() == ["ACME", "ADE", "Total Effect", "Prop. Mediated"]

    # The same two models fit by lme4 in R, so R's result does not depend on
    # how pymer4 passes its models
    r_fit_and_mediate = ro.r(
        """
        function(data, rows) {
            model_m <- lme4::lmer(IV2 ~ IV1 + (1 | Group), data)
            model_y <- lme4::lmer(DV ~ IV2 + IV1 + (1 | Group), data)
            rows(model_m, model_y, c("d1", "z0", "tau.coef", "n0"),
                 treat = "IV1", mediator = "IV2", sims = 50)
        }
        """
    )
    expected = R2polars(r_fit_and_mediate(polars2R(sample_data), r_mediate_rows))
    assert_frame_equal(out.select(NUMERIC), expected.select(NUMERIC), rel_tol=1e-6)
    assert any("quasi-Bayesian" in line for line in model_y.r_console)
    # R got copies; the models keep lmerTest's class
    assert "lmerModLmerTest" in list(model_m.r_model.rclass)


def test_mediate_glmer_matches_r(sample_data):
    model_m = lmer("IV2 ~ IV1 + (1 | Group)", sample_data)
    model_y = glmer("DV_l ~ IV2 + IV1 + (1 | Group)", sample_data, family="binomial")
    ro.r("set.seed(1)")
    out = mediate(model_m, model_y, treat="IV1", mediator="IV2", nboot=50)

    r_fit_and_mediate = ro.r(
        """
        function(data, rows) {
            model_m <- lme4::lmer(IV2 ~ IV1 + (1 | Group), data)
            model_y <- lme4::glmer(DV_l ~ IV2 + IV1 + (1 | Group), data,
                                   family = binomial)
            rows(model_m, model_y,
                 c("d0", "d1", "z0", "z1", "tau.coef", "n0", "n1",
                   "d.avg", "z.avg", "n.avg"),
                 treat = "IV1", mediator = "IV2", sims = 50)
        }
        """
    )
    expected = R2polars(r_fit_and_mediate(polars2R(sample_data), r_mediate_rows))
    assert_frame_equal(out.select(NUMERIC), expected.select(NUMERIC), rel_tol=1e-6)


def test_mediate_factor_treatment_matches_r(mtcars):
    model_m = lm("wt ~ cyl", mtcars)
    model_y = lm("mpg ~ wt + cyl", mtcars)
    model_m.set_factors("cyl")
    model_y.set_factors("cyl")
    ro.r("set.seed(1)")
    out = mediate(
        model_m,
        model_y,
        treat="cyl",
        mediator="wt",
        nboot=50,
        control_value="4",
        treat_value="8",
    )
    expected = r_rows(
        model_m,
        model_y,
        ["d1", "z0", "tau.coef", "n0"],
        treat="cyl",
        mediator="wt",
        boot=True,
        sims=50,
        **{"control.value": "4", "treat.value": "8"},
    )
    assert_frame_equal(out.select(NUMERIC), expected.select(NUMERIC))


def _refusal_cases(mtcars, sample_data):
    """Models and arguments R's mediate() refuses, with words from pymer4's error"""
    blocked = sample_data.with_columns(Block=pl.int_range(pl.len()) % 5)
    return {
        "bootstrap": (
            lmer("IV2 ~ IV1 + (1 | Group)", sample_data),
            lmer("DV ~ IV2 + IV1 + (1 | Group)", sample_data),
            dict(treat="IV1", mediator="IV2", boot=True),
            "cannot bootstrap",
        ),
        "two_groups": (
            lmer("IV2 ~ IV1 + (1 | Group) + (1 | Block)", blocked),
            lmer("DV ~ IV2 + IV1 + (1 | Group) + (1 | Block)", blocked),
            dict(treat="IV1", mediator="IV2"),
            "one grouping factor",
        ),
        "lm_mediator": (
            lm("IV2 ~ IV1", sample_data),
            lmer("DV ~ IV2 + IV1 + (1 | Group)", sample_data),
            dict(treat="IV1", mediator="IV2"),
            "mediator model",
        ),
        "transform": (
            lm("wt ~ center(hp)", mtcars),
            lm("mpg ~ wt + center(hp)", mtcars),
            dict(treat="hp", mediator="wt"),
            "without a transform",
        ),
    }


@pytest.mark.parametrize(
    "case", ["bootstrap", "two_groups", "lm_mediator", "transform"]
)
def test_mediate_rewords_r_refusals(case, mtcars, sample_data):
    model_m, model_y, kwargs, message = _refusal_cases(mtcars, sample_data)[case]
    with pytest.raises(ValueError, match=message) as error:
        mediate(model_m, model_y, nboot=10, **kwargs)
    assert isinstance(error.value.__cause__, RRuntimeError)


def test_mediate_prints_r_warning_once(mtcars, capsys):
    model_m = lm("wt ~ cyl", mtcars).set_factors("cyl").fit(verbose=False)
    model_y = lm("mpg ~ wt + cyl", mtcars).set_factors("cyl").fit(verbose=False)
    # R warns that the default control and treatment values, 0 and 1, are not
    # levels of cyl
    for _ in range(2):
        mediate(model_m, model_y, treat="cyl", mediator="wt", nboot=50)
        assert capsys.readouterr().out.count("do not match factor levels") == 1
    assert sum("do not match factor levels" in line for line in model_y.r_console) == 1


def test_mediate_seed_matches_r(mtcars):
    model_m = lm("wt ~ hp", mtcars)
    model_y = lm("mpg ~ wt + hp", mtcars)
    out = mediate(
        model_m, model_y, treat="hp", mediator="wt", seed=7, conf_type="bca", nboot=50
    )
    expected = r_rows(
        model_m,
        model_y,
        ["d1", "z0", "tau.coef", "n0"],
        seed=7,
        treat="hp",
        mediator="wt",
        boot=True,
        sims=50,
        **{"boot.ci.type": "bca"},
    )
    assert_frame_equal(out.select(NUMERIC), expected.select(NUMERIC))


def test_mediate_lm_mediator_one_row_per_group(sleep):
    # A treatment and a mediator for each subject: their mean reaction time on
    # the first two days
    subjects = sleep.group_by("Subject", maintain_order=True).agg(
        m=pl.col("Reaction").filter(pl.col("Days") < 2).mean(),
        treat=pl.col("Subject").first() % 2,
    )
    data = sleep.join(subjects, on="Subject")
    model_m = lm("m ~ treat", subjects)
    model_y = lmer("Reaction ~ m + treat + (1 | Subject)", data)
    out = mediate(model_m, model_y, treat="treat", mediator="m", nboot=50, seed=1)

    r_fit_and_mediate = ro.r(
        """
        function(subjects, data, rows) {
            model_m <- lm(m ~ treat, subjects)
            model_y <- lme4::lmer(Reaction ~ m + treat + (1 | Subject), data)
            rows(model_m, model_y, c("d1", "z0", "tau.coef", "n0"),
                 treat = "treat", mediator = "m", sims = 50)
        }
        """
    )
    expected = R2polars(
        r_fit_and_mediate(polars2R(subjects), polars2R(data), r_mediate_rows)
    )
    assert_frame_equal(out.select(NUMERIC), expected.select(NUMERIC), rel_tol=1e-6)


def test_compare_mediate_verbose_false_prints_nothing(sample_data, capsys):
    from pymer4 import compare

    small = lmer("DV ~ IV1 + (1 | Group)", sample_data)
    big = lmer("DV ~ IV2 + IV1 + (1 | Group)", sample_data)
    # lme4 refits both with ML and says so
    compare(small, big, verbose=False)
    model_m = lmer("IV2 ~ IV1 + (1 | Group)", sample_data)
    # quasi-Bayesian intervals, with pymer4's note
    mediate(model_m, big, treat="IV1", mediator="IV2", nboot=10, verbose=False)
    assert capsys.readouterr().out == ""


def test_mediate_keeps_datawizard_standardize(mtcars, r_table):
    # Attaching mediation would attach mvtnorm, whose standardize() masks datawizard's
    model_m = lm("wt ~ hp", mtcars)
    model_y = lm("mpg ~ wt + hp", mtcars)
    mediate(model_m, model_y, treat="hp", mediator="wt", nboot=10, verbose=False)
    m = lm("mpg ~ standardize(wt)", data=mtcars).fit(verbose=False)
    expected = r_table("predict(lm(mpg ~ datawizard::standardize(wt), d))", d=mtcars)
    np.testing.assert_allclose(m.predict(mtcars), expected["value"])
