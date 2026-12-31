import numpy as np
import pytest
from polars import col
from scipy import stats

from pymer4 import logit2prob
from pymer4.models import glm, glmer, lm, lmer
from pymer4.simulation import (
    choice,
    create_level,
    cross_levels,
    link_levels,
    nest_level,
    simulate,
)


def assert_estimates_near(fit, truth):
    """Each fixed effect within 3 of R's standard errors of its true value."""
    for term, value in truth.items():
        row = fit.filter(col("term") == term)
        assert row.height == 1, term
        estimate, se = row["estimate"].item(), row["std_error"].item()
        assert abs(estimate - value) < 3 * se, (term, estimate, value, se)


def assert_cell_means_near(emmeans, factors, truth):
    """Each emmeans cell mean within 3 of R's standard errors of its true value."""
    for row in emmeans.iter_rows(named=True):
        value = truth[tuple(row[f] for f in factors)]
        assert abs(row["emmean"] - value) < 3 * row["SE"], (row, value)


def ranef_value(ranef_var, group, term):
    row = ranef_var.filter((col("group") == group) & (col("term") == term))
    return row["estimate"].item()


def test_recover_lm():
    d = simulate(
        n=2000,
        x=stats.norm(0, 1),
        e=stats.norm(0, 2),
        y=1 + 0.5 * col("x") + col("e"),
        seed=1,
    )
    m = lm("y ~ x", data=d)
    m.fit()
    assert_estimates_near(m.result_fit, {"(Intercept)": 1, "x": 0.5})
    assert m.diagnostics["Sigma"].item() == pytest.approx(2, rel=0.2)


def test_recover_glm_binomial():
    d = simulate(
        n=4000,
        group=choice(["ctl", "trt"]),
        x=stats.norm(0, 1),
        eta=-0.5 + 1.0 * (col("group") == "trt") + 0.8 * col("x"),
        y=stats.bernoulli(logit2prob(col("eta"))),
        seed=1,
    )
    m = glm("y ~ group + x", data=d, family="binomial")
    m.fit()
    assert_estimates_near(
        m.result_fit, {"(Intercept)": -0.5, "grouptrt": 1.0, "x": 0.8}
    )


def test_recover_glm_poisson():
    d = simulate(
        n=2000,
        x=stats.norm(0, 1),
        eta=0.5 + 0.3 * col("x"),
        y=stats.poisson(np.exp(col("eta"))),
        seed=1,
    )
    m = glm("y ~ x", data=d, family="poisson")
    m.fit()
    assert_estimates_near(m.result_fit, {"(Intercept)": 0.5, "x": 0.3})


def test_recover_lmer_crossed():
    # subject intercept SD 0.6, slope SD 0.3, correlation 0.05 / (0.6 * 0.3)
    d = simulate(
        subj=create_level(
            n=100,
            u=stats.multivariate_normal([0, 0], [[0.36, 0.05], [0.05, 0.09]]),
        ),
        item=create_level(n=40, v0=stats.norm(0, 0.2)),
        cond=create_level(n=2, c=[0, 1]),
        cell=cross_levels(by=["subj", "item", "cond"]),
        trial=nest_level(
            n=2,
            e=stats.norm(0, 1),
            rt=1 + col("u_0") + col("v0") + (0.5 + col("u_1")) * col("c") + col("e"),
        ),
        seed=1,
    )
    m = lmer("rt ~ c + (1 + c | subj) + (1 | item)", data=d)
    m.fit()
    assert_estimates_near(m.result_fit, {"(Intercept)": 1, "c": 0.5})
    ranef = m.varying_spread_corr
    assert ranef_value(ranef, "subj", "sd__(Intercept)") == pytest.approx(0.6, rel=0.2)
    assert ranef_value(ranef, "subj", "sd__c") == pytest.approx(0.3, rel=0.2)
    assert ranef_value(ranef, "subj", "cor__(Intercept).c") == pytest.approx(
        0.05 / (0.6 * 0.3), abs=0.2
    )
    assert ranef_value(ranef, "item", "sd__(Intercept)") == pytest.approx(0.2, rel=0.2)
    assert ranef_value(ranef, "Residual", "sd__Observation") == pytest.approx(
        1, rel=0.2
    )


def test_recover_lmer_cross_classified():
    d = simulate(
        primary=create_level(n=50, p0=stats.norm(0, 1)),
        secondary=create_level(n=50, s0=stats.norm(0, 1)),
        student=link_levels(
            n=5000,
            by=["primary", "secondary"],
            e=stats.norm(0, 1),
            score=col("p0") + col("s0") + col("e"),
        ),
        seed=1,
    )
    m = lmer("score ~ 1 + (1 | primary) + (1 | secondary)", data=d)
    m.fit()
    ranef = m.varying_spread_corr
    assert ranef_value(ranef, "primary", "sd__(Intercept)") == pytest.approx(1, rel=0.2)
    assert ranef_value(ranef, "secondary", "sd__(Intercept)") == pytest.approx(
        1, rel=0.2
    )


def test_recover_glmer_nested():
    d = simulate(
        school_class=create_level(
            n=300, size=stats.randint(15, 31), u0=stats.norm(0, 0.8)
        ),
        student=nest_level(
            n=col("size"),
            x=stats.norm(0, 1),
            eta=-0.3 + 0.7 * col("x") + col("u0"),
            y=stats.bernoulli(logit2prob(col("eta"))),
        ),
        seed=1,
    )
    m = glmer("y ~ x + (1 | school_class)", data=d, family="binomial")
    m.fit()
    assert_estimates_near(m.result_fit, {"(Intercept)": -0.3, "x": 0.7})
    assert ranef_value(
        m.varying_spread_corr, "school_class", "sd__(Intercept)"
    ) == pytest.approx(0.8, rel=0.2)


def test_recover_between_anova():
    d = simulate(
        drug=create_level(labels=["ctl", "trt"]),
        dose=create_level(labels=["low", "med", "high"]),
        cell=cross_levels(by=["drug", "dose"]),
        subj=nest_level(
            n=50,
            e=stats.norm(0, 2),
            y=10
            + 2 * (col("drug") == "trt")
            + 1 * (col("dose") == "med")
            + 3 * (col("dose") == "high")
            + 1.5 * (col("drug") == "trt") * (col("dose") == "high")
            + col("e"),
        ),
        seed=1,
    )
    m = lm("y ~ drug * dose", data=d)
    m.set_factors(["drug", "dose"])
    m.fit()
    truth = {
        ("ctl", "low"): 10,
        ("ctl", "med"): 11,
        ("ctl", "high"): 13,
        ("trt", "low"): 12,
        ("trt", "med"): 13,
        ("trt", "high"): 16.5,
    }
    assert_cell_means_near(m.emmeans("dose", by="drug"), ["drug", "dose"], truth)


def test_recover_ancova():
    d = simulate(
        drug=create_level(labels=["ctl", "trt"]),
        subj=nest_level(
            n=100,
            age=stats.norm(40, 10),
            e=stats.norm(0, 2),
            y=10 + 2 * (col("drug") == "trt") + 0.3 * (col("age") - 40) + col("e"),
        ),
        seed=1,
    )
    m = lm("y ~ drug + age", data=d)
    m.fit()
    assert_estimates_near(m.result_fit, {"drugtrt": 2, "age": 0.3})


def test_recover_mixed_anova():
    d = simulate(
        group=create_level(labels=["a", "b"]),
        subj=nest_level(n=40, u0=stats.norm(0, 1)),
        cond=create_level(labels=["c1", "c2", "c3"]),
        obs=cross_levels(by=["subj", "cond"]),
        trial=nest_level(
            n=4,
            e=stats.norm(0, 1),
            y=5
            + 1 * (col("group") == "b")
            + 0.5 * (col("cond") == "c2")
            + 1 * (col("cond") == "c3")
            + 0.5 * (col("group") == "b") * (col("cond") == "c3")
            + col("u0")
            + col("e"),
        ),
        seed=1,
    )
    m = lmer("y ~ group * cond + (1 | subj)", data=d)
    m.set_factors(["group", "cond"])
    m.fit()
    truth = {
        ("a", "c1"): 5,
        ("a", "c2"): 5.5,
        ("a", "c3"): 6,
        ("b", "c1"): 6,
        ("b", "c2"): 6.5,
        ("b", "c3"): 7.5,
    }
    assert_cell_means_near(m.emmeans("cond", by="group"), ["group", "cond"], truth)
    assert ranef_value(
        m.varying_spread_corr, "subj", "sd__(Intercept)"
    ) == pytest.approx(1, rel=0.2)


def test_nested_ids_and_sizes():
    # int n: IDs zero-padded and unique across the frame, parent columns carried
    d = simulate(
        school=create_level(n=4, s=[1, 2, 3, 4]), student=nest_level(n=3), seed=1
    )
    assert d.columns == ["school", "student", "s"]
    assert d["student"].to_list() == [f"{i:02d}" for i in range(1, 13)]
    assert d["school"].to_list() == [s for s in ["1", "2", "3", "4"] for _ in range(3)]
    assert d["s"].to_list() == [s for s in [1, 2, 3, 4] for _ in range(3)]

    # n per parent row, as a list and as a parent column
    by_list = simulate(school=create_level(n=3), student=nest_level(n=[1, 2, 3]))
    by_column = simulate(
        school=create_level(n=3, size=[1, 2, 3]), student=nest_level(n=col("size"))
    )
    for d in (by_list, by_column):
        assert d["school"].to_list() == ["1", "2", "2", "3", "3", "3"]

    # labels become the ID column
    d = simulate(drug=create_level(labels=["ctl", "trt"]), subj=nest_level(n=2))
    assert d["drug"].to_list() == ["ctl", "ctl", "trt", "trt"]


def test_cross_levels_order():
    d = simulate(
        a=create_level(n=2), b=create_level(n=3), ab=cross_levels(by=["a", "b"])
    )
    assert d.columns == ["a", "b", "ab"]
    assert d["a"].to_list() == ["1", "2"] * 3
    assert d["b"].to_list() == ["1", "1", "2", "2", "3", "3"]
    assert d["ab"].to_list() == ["1", "2", "3", "4", "5", "6"]


def test_seed_reproducible():
    def sim(seed):
        return simulate(n=50, x=stats.norm(0, 1), g=choice(["a", "b"]), seed=seed)

    assert sim(3).equals(sim(3))
    assert sim(3).equals(sim(np.random.default_rng(3)))
    assert not sim(3).equals(sim(4))


@pytest.mark.parametrize(
    "make",
    [
        # a level no later level uses
        lambda: simulate(a=create_level(n=2), b=create_level(n=3)),
        # a column name shared by crossed levels
        lambda: simulate(
            a=create_level(n=2, x=[1, 2]),
            b=create_level(n=2, x=[1, 2]),
            ab=cross_levels(by=["a", "b"]),
        ),
        # a column name shared by linked levels
        lambda: simulate(
            a=create_level(n=2, x=[1, 2]),
            b=create_level(n=2, x=[1, 2]),
            ab=link_levels(n=5, by=["a", "b"]),
        ),
        # a list whose length is neither 1 nor the level's size
        lambda: simulate(n=3, x=[1, 2]),
        # create_level with both, or neither, of n and labels; repeated labels
        lambda: simulate(a=create_level(n=2, labels=["x", "y"])),
        lambda: simulate(a=create_level()),
        lambda: simulate(a=create_level(labels=["x", "x"])),
        # levels mixed with variables; n given with levels
        lambda: simulate(a=create_level(n=2), x=[1]),
        lambda: simulate(n=3, a=create_level(n=2)),
    ],
)
def test_simulate_raises(make):
    with pytest.raises(ValueError):
        make()
