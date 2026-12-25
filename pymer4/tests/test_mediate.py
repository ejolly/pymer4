import rpy2.robjects as ro
from polars.testing import assert_frame_equal

from pymer4 import mediate
from pymer4.models import glm, lm, lmer
from pymer4.tidystats.bridge import R2polars, polars2R

# R's values for the given fields of a mediation::mediate() result, one row per
# field. The total effect is tau.coef with tau.ci and tau.p; every other effect
# f has f.ci and f.p
r_mediate_rows = ro.r(
    r"""
    function(model_m, model_y, fields, ...) {
        set.seed(1)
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
