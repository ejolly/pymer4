import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402
import rpy2.robjects as ro  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

import pymer4.tidystats as ts  # noqa: E402
from pymer4 import plots  # noqa: E402
from pymer4.models import glm, glmer, lm, lmer  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _points(ax):
    """x/y of every marker drawn on ``ax``, in draw order"""
    offsets = [
        c.get_offsets()
        for ax in np.ravel(ax)
        for c in ax.collections
        if isinstance(c, PathCollection)
    ]
    return np.concatenate(offsets)


def _intervals(ax):
    """(low, high) x ends of every horizontal interval drawn on ``ax``"""
    segments = [
        s
        for c in ax.collections
        if isinstance(c, LineCollection)
        for s in c.get_segments()
    ]
    return np.array([[s[0][0], s[1][0]] for s in segments])


def _vertical_lines(ax):
    """x of every full-height vertical line on ``ax``"""
    return [
        line.get_xdata()[0]
        for line in ax.lines
        if line.get_xdata()[0] == line.get_xdata()[1]
    ]


@pytest.fixture
def models(mtcars, sleep):
    cbpp = ts.R2polars(ro.r("lme4::cbpp"))
    return {
        "lm": lambda: lm("mpg ~ wt + hp", data=mtcars),
        "glm": lambda: glm("am ~ wt + hp", data=mtcars, family="binomial"),
        "lmer": lambda: lmer(
            "Reaction ~ Days + I(Days^2) + (Days | Subject)", data=sleep
        ),
        "glmer": lambda: glmer(
            "cbind(incidence, size - incidence) ~ period + size + (1 | herd)",
            data=cbpp,
            family="binomial",
        ),
    }


@pytest.mark.parametrize(
    "case", ["lm", "glm_odds", pytest.param("glm_boot_odds", marks=pytest.mark.slow)]
)
def test_plot_fit_draws_result_fit(case, mtcars, titanic):
    if case == "lm":
        model = lm("mpg ~ wt + hp", data=mtcars).fit()
        grid, table, null = model.plot_fit(), model.result_fit, 0
    else:
        model = glm("survived ~ fare", data=titanic, family="binomial")
        model.fit(
            **({"conf_method": "boot", "nboot": 50} if case == "glm_boot_odds" else {})
        )
        grid, table, null = (
            model.plot_fit(exponentiate=True),
            model._result_fit_odds(),
            1,
        )
    ax = grid.ax
    np.testing.assert_allclose(_points(ax)[:, 0], table["estimate"])
    np.testing.assert_allclose(_intervals(ax), table.select("conf_low", "conf_high"))
    assert _vertical_lines(ax) == [null]
    assert ax.get_xscale() == ("linear" if case == "lm" else "log")


def test_plot_fit_unbounded_interval():
    # Bootstrap odds ratios of glm(am ~ wt, binomial, mtcars) under separation:
    # R's upper end is Inf and its lower end underflows to 0
    table = pl.DataFrame(
        {
            "term": ["(Intercept)", "wt"],
            "estimate": [169459.57, 0.0179],
            "conf_low": [322.47, 0.0],
            "conf_high": [float("inf"), 0.1229],
        }
    )
    ax = plots.fit(table, null=1, log_scale=True).ax
    left, right = ax.get_xlim()
    # each unbounded end is drawn to the axes edge, with an arrow there
    np.testing.assert_allclose(_intervals(ax), [[322.47, right], [left, 0.1229]])
    arrows = [a.xy for a in ax.texts if a.arrow_patch is not None]
    assert sorted(arrows) == sorted([(right, 1), (left, 0)])
    assert ax.get_title() == "Interval unbounded: (Intercept), wt"


def test_plot_ranef_draws_random_effects(sleep):
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit()
    grid = model.plot_ranef()
    table = ts.random_effects(model)
    for (group, term), ax in grid.axes_dict.items():
        expected = table.filter(group=group, term=term).sort("estimate")["estimate"]
        np.testing.assert_allclose(_points(ax)[:, 0], expected)


METHODS = [
    (method, model_type)
    for method in ["plot_fit", "plot_vif", "plot_design", "plot_ranef"]
    for model_type in ["lm", "glm", "lmer", "glmer"]
    if not (method == "plot_ranef" and model_type in ["lm", "glm"])
] + [
    pytest.param("plot_boots", t, marks=pytest.mark.slow)
    for t in ["lm", "glm", "lmer", "glmer"]
]


@pytest.mark.parametrize("method, model_type", METHODS)
def test_plot_methods_return_grid(method, model_type, models):
    model = models[model_type]()
    if method == "plot_boots":
        model.fit(conf_method="boot", nboot=20)
    elif method != "plot_design":
        model.fit()
    assert isinstance(getattr(model, method)(), sns.FacetGrid)


def test_plot_kwargs_customize(mtcars):
    grid = (
        lm("mpg ~ wt + hp", data=mtcars)
        .fit()
        .plot_fit(height=2, aspect=2, color="red", ref_kws={"color": "black"})
    )
    assert tuple(grid.figure.get_size_inches()) == pytest.approx((4, 2))
    points = [c for c in grid.ax.collections if isinstance(c, PathCollection)][0]
    assert tuple(points.get_facecolor()[0]) == to_rgba("red")
    assert to_rgba(grid.ax.lines[0].get_color()) == to_rgba("black")
