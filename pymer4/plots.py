"""Plots of tables R computed: fixed effects, random effects, residuals, ``.explore()`` results, VIFs, design matrices and bootstrap draws.

Every function takes a polars table and returns a seaborn ``FacetGrid``. They share one look and one way to customize it:

- keyword arguments that ``sns.FacetGrid`` accepts (``height``, ``aspect``, ``col_wrap``, ``palette``, ``sharex``, ...) go to the grid;
- other keyword arguments go to the call that draws the points, lines or bars (``color``, ``marker``, ``s``, ``alpha``, ...);
- ``interval_kws`` restyles intervals and ``ref_kws`` restyles reference and guide lines.

No function sets a seaborn theme, so ``sns.set_theme()`` applies to every plot.
"""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns

__all__ = ["fit", "ranef", "vif", "design", "boots"]

# Size of each facet
GRID_DEFAULTS = {"height": 4, "aspect": 1.3}
# Points and lines of a single series; "C0" follows the active palette
COLOR = "C0"
# R's smoother in residual plots (red in plot.lm)
SMOOTH_COLOR = "C3"
# Interval bands and error bars
BAND_KWS = {"alpha": 0.25, "linewidth": 0}
INTERVAL_KWS = {"linewidth": 1.5}
# Reference, zero and guide lines
REF_KWS = {"color": "0.5", "linestyle": "--", "linewidth": 1}

_GRID_PARAMS = set(inspect.signature(sns.FacetGrid).parameters) - {"data"}


def _grid(data, interval_kws=None, ref_kws=None, **kwargs):
    """Make the grid all plots share.

    Args:
        data (DataFrame): table to draw
        interval_kws (dict | None): updates to the interval style
        ref_kws (dict | None): updates to the reference line style
        **kwargs: ``sns.FacetGrid`` arguments, which override ``GRID_DEFAULTS``; the rest are returned as draw arguments

    Returns:
        tuple: the ``FacetGrid``, then the draw, interval and reference line arguments
    """
    grid_kws = {
        **GRID_DEFAULTS,
        **{k: v for k, v in kwargs.items() if k in _GRID_PARAMS},
    }
    draw_kws = {k: v for k, v in kwargs.items() if k not in _GRID_PARAMS}
    data = data.to_pandas() if isinstance(data, pl.DataFrame) else data
    grid = sns.FacetGrid(data, **grid_kws)
    grid.despine()
    return grid, draw_kws, interval_kws or {}, {**REF_KWS, **(ref_kws or {})}


def _unbounded(low, high, log_scale):
    """Which interval ends have no place on the axis: infinite, or at most 0 on a log axis"""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    low_out = np.isneginf(low) | ((low <= 0) if log_scale else False)
    return low_out, np.isposinf(high)


def _forest(data, label, interval_kws, null=0, top_down=True, color=COLOR, **kwargs):
    """Draw one point and horizontal interval per row of ``data`` on the current axes, first row on top (``top_down``) or at the bottom.

    An interval end with no place on the axis (``_unbounded()``) is drawn to the edge of the axes, ending in an arrow.
    """
    ax = plt.gca()
    position = np.arange(len(data))
    if top_down:
        position = position[::-1]
    low = data["conf_low"].to_numpy(dtype=float)
    high = data["conf_high"].to_numpy(dtype=float)
    low_out, high_out = _unbounded(low, high, ax.get_xscale() == "log")
    if low_out.any() or high_out.any():
        shown = np.concatenate(
            [data["estimate"], low[~low_out], high[~high_out], [null]]
        )
        shown = shown[np.isfinite(shown)]
        log_scale = ax.get_xscale() == "log"
        if log_scale:
            shown = np.log10(shown[shown > 0])
        pad = 0.08 * (np.ptp(shown) or 1)
        left, right = shown.min() - pad, shown.max() + pad
        if log_scale:
            left, right = 10**left, 10**right
        ax.set_xlim(left, right)
        low, high = np.where(low_out, left, low), np.where(high_out, right, high)
        for edge, out, back in [(left, low_out, 10), (right, high_out, -10)]:
            for y in position[out]:
                ax.annotate(
                    "",
                    xy=(edge, y),
                    xytext=(back, 0),
                    textcoords="offset points",
                    arrowprops={
                        "arrowstyle": "-|>",
                        "mutation_scale": 15,
                        "color": color,
                        "linewidth": 0,
                    },
                )
    ax.hlines(position, low, high, color=color, **{**INTERVAL_KWS, **interval_kws})
    ax.scatter(data["estimate"], position, color=color, zorder=3, **kwargs)
    ax.set_yticks(position, data[label])


def fit(table, null=0, log_scale=False, interval_kws=None, ref_kws=None, **kwargs):
    """Forest plot of a fixed-effects table such as ``.result_fit``: each term's estimate and confidence interval, in the table's order from top to bottom, and a line at ``null``.

    Terms R could not estimate (missing estimate) are left out and named in the title. An interval end with no place on the axis (infinite, or 0 on a log axis, as bootstrap odds ratios can be under separation) is drawn to the edge of the axes, ending in an arrow, and its term is named in the title.

    Args:
        table (DataFrame): columns ``term``, ``estimate``, ``conf_low``, ``conf_high``
        null (float, optional): where to draw the reference line; 1 for exponentiated estimates. Defaults to 0
        log_scale (bool, optional): draw estimates on a log axis, as suits exponentiated estimates such as odds ratios. Defaults to False
        interval_kws (dict, optional): style of the intervals (``ax.hlines``)
        ref_kws (dict, optional): style of the reference line
        **kwargs: ``sns.FacetGrid`` arguments, or point styles (``ax.scatter``)

    Returns:
        FacetGrid: the plot
    """
    missing = table.filter(pl.col("estimate").is_null())["term"].to_list()
    table = table.filter(pl.col("estimate").is_not_null())
    grid, draw_kws, interval_kws, ref_kws = _grid(
        table, interval_kws, ref_kws, **kwargs
    )
    if log_scale:
        grid.set(xscale="log")
    grid.map_dataframe(
        _forest, label="term", interval_kws=interval_kws, null=null, **draw_kws
    )
    grid.refline(x=null, **ref_kws)
    grid.set_axis_labels("Estimate", "")
    low_out, high_out = _unbounded(table["conf_low"], table["conf_high"], log_scale)
    unbounded = table.filter(low_out | high_out)["term"].to_list()
    notes = [
        f"{name}: " + ", ".join(terms)
        for name, terms in [
            ("Not estimable", missing),
            ("Interval unbounded", unbounded),
        ]
        if terms
    ]
    if notes:
        grid.ax.set_title("\n".join(notes))
    return grid


def ranef(table, interval_kws=None, ref_kws=None, **kwargs):
    """Caterpillar plot of random effects such as ``tidystats.random_effects()``: one panel per grouping factor and term, levels sorted by estimate, each with its interval, and a line at 0.

    Args:
        table (DataFrame): columns ``group``, ``level``, ``term``, ``estimate``, ``conf_low``, ``conf_high``
        interval_kws (dict, optional): style of the intervals (``ax.hlines``)
        ref_kws (dict, optional): style of the reference line
        **kwargs: ``sns.FacetGrid`` arguments, or point styles (``ax.scatter``)

    Returns:
        FacetGrid: the plot
    """
    table = table.sort("group", "term", "estimate")
    layout = {"row": "group", "col": "term", "sharex": False, "sharey": False}
    grid, draw_kws, interval_kws, ref_kws = _grid(
        table, interval_kws, ref_kws, **{**layout, **kwargs}
    )
    grid.map_dataframe(
        _forest, label="level", interval_kws=interval_kws, top_down=False, **draw_kws
    )
    grid.refline(x=0, **ref_kws)
    grid.set_axis_labels("Estimate", "Level")
    return grid


def vif(table, interval_kws=None, ref_kws=None, **kwargs):
    """Bar plot of variance inflation factors such as ``model.vif()``, with lines at 5 and 10.

    Args:
        table (DataFrame): columns ``term`` and ``vif``
        interval_kws (dict, optional): unused; accepted so every plot takes the same arguments
        ref_kws (dict, optional): style of the lines at 5 and 10
        **kwargs: ``sns.FacetGrid`` arguments, or bar styles (``ax.barh``)

    Returns:
        FacetGrid: the plot
    """
    grid, draw_kws, _, ref_kws = _grid(table, interval_kws, ref_kws, **kwargs)

    def bars(data, color=COLOR, **kws):
        position = np.arange(len(data))[::-1]
        plt.gca().barh(position, data["vif"], color=color, **kws)
        plt.gca().set_yticks(position, data["term"])

    grid.map_dataframe(bars, **draw_kws)
    grid.refline(x=5, **ref_kws)
    grid.refline(x=10, **ref_kws)
    grid.set_axis_labels("VIF", "")
    return grid


def design(table, interval_kws=None, ref_kws=None, **kwargs):
    """Heatmap of a design matrix such as ``model.design_matrix``: one row per row R used, one column per term, R's values unscaled on one colour scale.

    Args:
        table (DataFrame): one column per term
        interval_kws (dict, optional): unused; accepted so every plot takes the same arguments
        ref_kws (dict, optional): unused; accepted so every plot takes the same arguments
        **kwargs: ``sns.FacetGrid`` arguments, or heatmap styles (``sns.heatmap``: ``cmap``, ``center``, ...)

    Returns:
        FacetGrid: the plot
    """
    grid, draw_kws, _, _ = _grid(table, interval_kws, ref_kws, **kwargs)

    def heatmap(data, color=None, **kws):
        # FacetGrid passes a color; heatmaps use a colour map instead
        sns.heatmap(data, ax=plt.gca(), yticklabels=False, **kws)

    grid.map_dataframe(heatmap, **draw_kws)
    grid.set_axis_labels("", "Row")
    return grid


def boots(table, interval_kws=None, ref_kws=None, **kwargs):
    """Histograms of bootstrap draws such as ``.result_boots``, one panel per column with its own bins and axes.

    Args:
        table (DataFrame): one column per statistic, one row per bootstrap draw
        interval_kws (dict, optional): unused; accepted so every plot takes the same arguments
        ref_kws (dict, optional): unused; accepted so every plot takes the same arguments
        **kwargs: ``sns.FacetGrid`` arguments, or histogram styles (``sns.histplot``: ``bins``, ``color``, ...)

    Returns:
        FacetGrid: the plot
    """
    long = table.unpivot(variable_name="statistic", value_name="value")
    layout = {
        "col": "statistic",
        "col_wrap": min(table.width, 4),
        "sharex": False,
        "sharey": False,
    }
    grid, draw_kws, _, _ = _grid(long, interval_kws, ref_kws, **{**layout, **kwargs})
    grid.map_dataframe(sns.histplot, x="value", **{"color": COLOR, **draw_kws})
    grid.set_titles("{col_name}")
    grid.set_axis_labels("", "Count")
    return grid
