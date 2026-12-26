import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from polars import col  # noqa: E402
from polars.testing import assert_frame_equal  # noqa: E402
import pytest  # noqa: E402
import rpy2.robjects as ro  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.collections import (  # noqa: E402
    LineCollection,
    PathCollection,
    PolyCollection,
    QuadMesh,
)
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.text import Annotation  # noqa: E402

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


def _horizontal_lines(ax):
    """y of every two-point horizontal line on ``ax``, such as reference lines"""
    return [
        line.get_ydata()[0]
        for line in ax.lines
        if len(line.get_ydata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]
    ]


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


@pytest.mark.parametrize("case", ["lm", "glm_odds", "glm_boot_odds"])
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


@pytest.mark.parametrize(
    "which, effects", [("offsets", "ran_vals"), ("params", "ran_coefs")]
)
def test_plot_varying_draws_random_effects(which, effects, sleep):
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit()
    grid = model.plot_varying(which=which)
    table = ts.random_effects(model, effects=effects)
    for group, term in table.select("group", "term").unique().iter_rows():
        ax = grid.axes_dict[f"{group} | {term}"]
        expected = table.filter(group=group, term=term).sort("estimate")["estimate"]
        np.testing.assert_allclose(_points(ax)[:, 0], expected)
        fixed = model.result_fit.filter(term=term)["estimate"].item()
        assert _vertical_lines(ax) == pytest.approx(
            [0 if which == "offsets" else fixed]
        )


def test_plot_varying_params_term_without_fixed_effect(cake):
    # dummy(recipe, "B") varies by replicate but is not a fixed-effect term
    model = lmer(
        'angle ~ recipe * temperature + (1 + dummy(recipe, "B") + dummy(recipe, "C") || replicate)',
        data=cake,
    ).fit()
    grid = model.plot_varying(which="params")
    table = ts.random_effects(model, effects="ran_coefs")
    fixed = dict(model.result_fit.select("term", "estimate").iter_rows())
    for group, term in table.select("group", "term").unique().iter_rows():
        ax = grid.axes_dict[f"{group} | {term}"]
        expected = table.filter(group=group, term=term).sort("estimate")["estimate"]
        np.testing.assert_allclose(_points(ax)[:, 0], expected)
        assert _vertical_lines(ax) == (
            [pytest.approx(fixed[term])] if term in fixed else []
        )


METHODS = [
    (method, model_type)
    for method in [
        "plot_fit",
        "plot_vif",
        "plot_design",
        "plot_varying",
        "plot_explore",
        "plot_resid",
    ]
    for model_type in ["lm", "glm", "lmer", "glmer"]
    if not (method == "plot_varying" and model_type in ["lm", "glm"])
] + [("plot_boots", t) for t in ["lm", "glm", "lmer", "glmer"]]


@pytest.mark.parametrize("method, model_type", METHODS)
def test_plot_methods_return_grid(method, model_type, models):
    model = models[model_type]()
    if method == "plot_boots":
        model.fit(conf_method="boot", nboot=20)
    elif method != "plot_design":
        model.fit()
    if method == "plot_explore":
        model.explore(
            {"lm": "wt", "glm": "wt", "lmer": "Days", "glmer": "period"}[model_type]
        )
    assert isinstance(getattr(model, method)(), sns.FacetGrid)


def test_plot_kwargs_customize(mtcars):
    grid = (
        lm("mpg ~ wt + hp", data=mtcars)
        .fit()
        .plot_fit(
            height=2,
            aspect=2,
            scatter_kws={"color": "red", "label": "estimates", "zorder": 5},
            interval_kws={"color": "blue"},
            ref_kws={"color": "black"},
        )
    )
    assert tuple(grid.figure.get_size_inches()) == pytest.approx((4, 2))
    points = [c for c in grid.ax.collections if isinstance(c, PathCollection)][0]
    assert tuple(points.get_facecolor()[0]) == to_rgba("red")
    assert (points.get_label(), points.get_zorder()) == ("estimates", 5)
    assert to_rgba(grid.ax.lines[0].get_color()) == to_rgba("black")
    intervals = [c for c in grid.ax.collections if isinstance(c, LineCollection)][0]
    assert tuple(intervals.get_color()[0]) == to_rgba("blue")


EXPLORE_MODELS = {
    "titanic_glm": lambda d: glm(
        "survived ~ age * sex", data=d["titanic"], family="binomial"
    ),
    "credit_eth": lambda d: lm("Balance ~ Ethnicity", data=d["credit"]),
    "mtcars_factor": lambda d: lm("mpg ~ factor(cyl) + wt", data=d["mtcars"]),
    "poker": lambda d: lm("balance ~ skill * hand * limit", data=d["poker"]),
}


def _title(grid):
    return (
        grid.figure._suptitle.get_text()
        if grid.figure._suptitle
        else grid.ax.get_title()
    )


def _drawn_y(ax):
    """y of every point and line vertex drawn on ``ax``, reference lines excluded"""
    points = [
        c.get_offsets()[:, 1] for c in ax.collections if isinstance(c, PathCollection)
    ]
    lines = [line.get_ydata() for line in ax.lines if len(set(line.get_ydata())) > 1]
    return np.concatenate(points + lines)


def _interval_y(ax):
    """y of every interval end drawn on ``ax``: error bar ends and band vertices"""
    bars = [
        s[:, 1]
        for c in ax.collections
        if isinstance(c, LineCollection)
        for s in c.get_segments()
    ]
    bands = [
        p.vertices[:, 1]
        for c in ax.collections
        if isinstance(c, PolyCollection)
        for p in c.get_paths()
    ]
    return np.concatenate(bars + bands)


@pytest.mark.parametrize(
    "model, spec, expected",
    [
        (
            "titanic_glm",
            "age[0, 10, 20, 30, 40, 50, 60, 70, 80] ~ sex",
            {"x": "age", "hue": "sex", "kind": "line"},
        ),
        ("credit_eth", "pairwise(Ethnicity)", {"x": "contrast", "kind": "point"}),
        ("titanic_glm", "age", {"x": None, "kind": "point", "label": "age_trend"}),
        ("mtcars_factor", "cyl", {"x": "cyl", "kind": "point"}),
        (
            "poker",
            "skill ~ hand[bad] + limit",
            {"x": "skill", "hue": "limit", "kind": "point", "title": "hand = bad"},
        ),
    ],
)
def test_plot_explore_layout(model, spec, expected, titanic, credit, mtcars, poker):
    data = {"titanic": titanic, "credit": credit, "mtcars": mtcars, "poker": poker}
    fitted = EXPLORE_MODELS[model](data).fit()
    table = fitted.explore(spec)
    grid = fitted.plot_explore()
    ax = grid.ax
    estimate = table.columns[table.columns.index("SE") - 1]
    low, high = [c for c in table.columns if c.endswith(("_CL", "LCL", "UCL"))]

    np.testing.assert_allclose(np.sort(_drawn_y(ax)), np.sort(table[estimate]))
    assert np.isin(
        np.round(table[[low, high]].to_numpy(), 8), np.round(_interval_y(ax), 8)
    ).all()
    assert ax.get_xlabel() == (expected["x"] or "")
    assert grid._hue_var == expected.get("hue")
    has_band = any(isinstance(c, PolyCollection) for c in ax.collections)
    assert has_band == (expected["kind"] == "line")
    if "label" in expected:
        assert [t.get_text() for t in ax.get_xticklabels()] == [expected["label"]]
    if "title" in expected:
        assert _title(grid) == expected["title"]


def test_plot_explore_numbers_r_returns_as_factor(titanic):
    # emmeans returns age as a factor in odds-ratio contrasts
    model = glm("survived ~ age * sex", data=titanic, family="binomial").fit()
    table = model.explore("sex[male - female] ~ age[0, 40, 80]", how="mem")
    grid = model.plot_explore()
    line = [line for line in grid.ax.lines if len(set(line.get_ydata())) > 1][0]
    np.testing.assert_allclose(line.get_xdata(), [0, 40, 80])
    np.testing.assert_allclose(line.get_ydata(), table["odds_ratio"])


def test_plot_explore_ratios_on_log_axis(titanic):
    model = glm("survived ~ age * sex", data=titanic, family="binomial").fit()
    table = model.explore("sex[male - female] ~ age[0, 40, 80]", how="mem")
    grid = model.plot_explore()
    assert grid.ax.get_yscale() == "log"
    assert _horizontal_lines(grid.ax) == pytest.approx(table["null"].unique().to_list())


def test_plot_explore_too_many_varying(penguins):
    model = lm(
        "body_mass_g ~ sex * species * flipper_length_mm * bill_length_mm",
        data=penguins,
    ).fit()
    model.explore(
        "flipper_length_mm[180, 200] ~ bill_length_mm[40, 50] + sex + species"
    )
    with pytest.raises(ValueError, match="species"):
        model.plot_explore()


def test_plot_resid_draws_residual_panels(mtcars):
    model = lm("mpg ~ wt + hp", data=mtcars).fit()
    grid = model.plot_resid()
    panels = ts.residual_panels(model)
    names = panels["panel"].unique(maintain_order=True).to_list()
    assert [ax.get_title() for ax in grid.axes.flat] == names
    for name, ax in zip(names, grid.axes.flat):
        points = panels.filter(panel=name, layer="points")
        assert (ax.get_xlabel(), ax.get_ylabel()) == (
            points["xlab"][0],
            points["ylab"][0],
        )
        np.testing.assert_allclose(_points(ax), points.select("x", "y"))
        labels = points["label"].drop_nulls().to_list()
        annotations = [t.get_text() for t in ax.texts if isinstance(t, Annotation)]
        assert sorted(annotations) == sorted(labels)


def test_plot_explore_runs_formula(titanic):
    model = glm("survived ~ age * sex", data=titanic, family="binomial").fit()
    grid = model.plot_explore("sex", how="mem", height=3)
    expected = model.explore("sex", how="mem")
    assert_frame_equal(model.result_emmeans, expected)
    np.testing.assert_allclose(np.sort(_drawn_y(grid.ax)), np.sort(expected["prob"]))
    assert grid.figure.get_size_inches()[1] == pytest.approx(3)


def test_plot_explore_one_level_hue(poker):
    model = lm("balance ~ skill * hand * limit", data=poker).fit()
    table = model.explore("skill ~ hand[bad] + limit")
    grid = model.plot_explore(x="skill", hue="hand", col="limit")
    drawn = np.concatenate([_drawn_y(ax) for ax in grid.axes.flat])
    np.testing.assert_allclose(np.sort(drawn), np.sort(table["emmean"]))


def test_plot_explore_names_rows_r_cannot_estimate(mtcars):
    # no manual 8-cylinder cars, so R has no mean for cyl = 8, am = 1
    data = mtcars.filter(~((col("cyl") == 8) & (col("am") == 1)))
    model = lm("mpg ~ factor(cyl) * factor(am)", data=data).fit()
    table = model.explore("cyl ~ am")
    grid = model.plot_explore()
    np.testing.assert_allclose(
        np.sort(_drawn_y(grid.ax)), np.sort(table["emmean"].drop_nulls())
    )
    assert _title(grid) == "Not estimable: cyl = 8, am = 1"


def test_plot_varying_shows_only_estimated_panels(chickweight):
    # Diet has only an intercept, so its Time panel has nothing to show
    model = lmer("weight ~ Time + (Time | Chick) + (1 | Diet)", data=chickweight).fit()
    grid = model.plot_varying()
    estimated = {
        f"{group} | {term}"
        for group, term in ts.random_effects(model).select("group", "term").iter_rows()
    }
    assert set(grid.axes_dict) == estimated
    # three panels wrap into two rows
    assert len({ax.get_position().y0 for ax in grid.axes.flat}) == 2


def test_plot_explore_unknown_column(titanic):
    model = glm("survived ~ age * sex", data=titanic, family="binomial").fit()
    with pytest.raises(ValueError, match="'nope'.*age.*sex"):
        model.plot_explore("age[0, 40, 80] ~ sex", x="nope")


def _heatmap_values(ax):
    """Cell values of the heatmap on ``ax``, row by row"""
    mesh = [c for c in ax.collections if isinstance(c, QuadMesh)][0]
    rows, columns = np.array(mesh.get_coordinates().shape[:2]) - 1
    return np.asarray(mesh.get_array()).reshape(rows, columns)


def test_plot_vif_draws_vif_and_correlations(credit):
    model = lm("Balance ~ Income * Student + Ethnicity", data=credit).fit()
    grid = model.plot_vif()
    bars_ax = grid.axes_dict["VIF by term"]
    bars = sorted(p.get_width() for p in bars_ax.patches)
    np.testing.assert_allclose(bars, sorted(model.vif()["vif"]))
    lines = {line.get_xdata()[0]: to_rgba(line.get_color()) for line in bars_ax.lines}
    assert lines == {5: to_rgba("tab:orange"), 10: to_rgba("tab:red")}
    correlations = ts.cor(model.design_matrix.drop("(Intercept)"))
    heat_ax = grid.axes_dict["Correlation of design-matrix columns"]
    np.testing.assert_allclose(
        _heatmap_values(heat_ax), correlations.drop("term").to_numpy()
    )
    black = model.plot_vif(ref_kws={"color": "k"}).axes_dict["VIF by term"]
    assert {to_rgba(line.get_color()) for line in black.lines} == {to_rgba("k")}


def test_plot_vif_one_term_draws_correlations(credit):
    model = lm("Balance ~ Ethnicity", data=credit).fit()
    grid = model.plot_vif()
    assert len(grid.axes.flat) == 1
    correlations = ts.cor(model.design_matrix.drop("(Intercept)"))
    np.testing.assert_allclose(
        _heatmap_values(grid.ax), correlations.drop("term").to_numpy()
    )


def test_plot_boots_wraps_at_two():
    draws = pl.DataFrame({name: np.arange(10.0) for name in "abcd"})
    grid = plots.boots(draws)
    assert grid.axes.size == 4
    assert len({ax.get_position().y0 for ax in grid.axes.flat}) == 2


def _bracket_labels(ax):
    """Text of every term label drawn above the heatmap on ``ax``"""
    return [text.get_text() for text in ax.texts]


def test_plot_design_draws_scaled_sample(mtcars):
    model = lm("mpg ~ factor(cyl) * wt + hp", data=mtcars)
    grid = model.plot_design()
    X = model.design_matrix
    scaled = X.select(col(c) / col(c).abs().max() for c in X.columns)
    rows = [int(label.get_text()) for label in grid.ax.get_yticklabels()]
    assert len(rows) == 20
    np.testing.assert_allclose(_heatmap_values(grid.ax), scaled[rows].to_numpy())
    # wt, hp and (Intercept) name their own column, so only these are labelled
    assert _bracket_labels(grid.ax) == [
        "factor(cyl): contr.treatment",
        "factor(cyl):wt",
    ]
    assert "N = 32" in grid.ax.get_title()
    every_row = model.plot_design(max_rows=None)
    assert _heatmap_values(every_row.ax).shape == (32, X.width)


def test_plot_design_labels_codings_and_groups(poker, sleep):
    model = lm("balance ~ hand * skill", data=poker)
    model.set_contrasts({"hand": "contr.sum"})
    assert "hand: contr.sum" in _bracket_labels(model.plot_design().ax)
    mixed = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit()
    groups = ts.ngrps(mixed.r_model)
    assert f"Subject: {groups['Subject']}" in mixed.plot_design().ax.get_title()


def test_plot_design_after_lme4_drops_columns(mtcars, r_table):
    # cyl 8 has no cars with gear 4, so lme4 drops that interaction column
    model = lmer("mpg ~ factor(cyl) * factor(gear) + (1 | carb)", data=mtcars).fit()
    grid = model.plot_design()
    expected = r_table(
        """m <- lme4::lmer(mpg ~ factor(cyl) * factor(gear) + (1 | carb), d)
        data.frame(column = colnames(lme4::getME(m, "X")))""",
        d=mtcars,
    )["column"]
    shown = [label.get_text() for label in grid.ax.get_xticklabels()]
    assert shown == expected.to_list()


def test_plot_vif_intercept_only_raises(mtcars):
    with pytest.raises(ValueError, match="at least two terms"):
        lm("mpg ~ 1", data=mtcars).fit().plot_vif()


def test_plot_design_labels_after_dropped_level(mtcars, r_vector):
    # g loses level "8" in the rows subset= keeps, so R drops its declared coding
    data = mtcars.with_columns(g=col("cyl").cast(pl.String))
    model = lm("mpg ~ g + wt", data=data, subset=data["cyl"] < 8)
    model.set_contrasts({"g": "contr.sum"})
    grid = model.plot_design()
    expected = r_vector(
        """d$g <- factor(d$g); contrasts(d$g) <- contr.sum(3)
        colnames(model.matrix(lm(mpg ~ g + wt, d, subset = cyl < 8)))""",
        d=data,
    )
    shown = [label.get_text() for label in grid.ax.get_xticklabels()]
    assert shown == expected
    assert _bracket_labels(grid.ax) == ["g: contr.treatment"]
