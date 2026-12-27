"""Plots of tables R computed: fixed effects, random effects, residuals, ``.explore()`` results, VIFs, design matrices and bootstrap draws.

Every function takes a polars table and returns a seaborn ``FacetGrid``. They share one look and one way to customize it:

- keyword arguments go to ``sns.FacetGrid`` (``height``, ``aspect``, ``col_wrap``, ``palette``, ``sharex``, ...), and only there;
- styles of what is drawn go in a dict named after the call that draws it: ``scatter_kws`` (``ax.scatter``: ``color``, ``marker``, ``s``, ``alpha``, ...) in ``fit()``, ``varying()``, ``resid()`` and ``explore()``, ``line_kws`` (``ax.plot``) in ``explore()``, ``bar_kws`` (``ax.barh``) and ``heatmap_kws`` (``sns.heatmap``) in ``vif()``, ``heatmap_kws`` in ``design()`` and ``hist_kws`` (``sns.histplot``) in ``boots()``;
- ``interval_kws`` restyles intervals and ``ref_kws`` restyles reference and guide lines.

Every function raises a ``TypeError`` for a keyword argument ``sns.FacetGrid`` does not take, naming the dict styles go in; for ``data=``, which pymer4 sets to the table it plots; for ``hue_kws=``, whose entries ``sns.FacetGrid`` would pass to pymer4's drawing function; and for a ``sns.FacetGrid`` argument the function sets itself: ``col`` in ``boots()``, which makes one panel per statistic, and ``col`` and ``col_order`` in ``varying()``, ``resid()`` and ``vif()``, which make one panel per group and term, plot or table.

No function sets a seaborn theme, so ``sns.set_theme()`` applies to every plot.
"""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns

__all__ = ["fit", "varying", "resid", "explore", "vif", "design", "boots"]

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
# VIF guide lines: moderate and severe collinearity
VIF_LINES = {5: "tab:orange", 10: "tab:red"}
VIF_PANEL = "VIF by term"
CORRELATION_PANEL = "Correlation of design-matrix columns"
# Where fit(), varying() and resid() take drawing styles, for error messages
POINT_STYLES = "point styles in scatter_kws={...} (ax.scatter)"
EXPLORE_STYLES = (
    "point styles in scatter_kws={...} (ax.scatter) and line styles in "
    "line_kws={...} (ax.plot)"
)

_GRID_PARAMS = set(inspect.signature(sns.FacetGrid).parameters) - {"data"}


def _check_keywords(function, styles, kwargs, sets=None):
    """Raise a ``TypeError`` for a keyword argument a plot function does not take; its keyword arguments must be ``sns.FacetGrid``'s.

    Args:
        function (str): name of the plot function, e.g. ``"fit"``, which the messages give as ``plot_fit() and plots.fit()``, the model method and the function it calls
        styles (str): where the function takes drawing styles, for the message, e.g. ``POINT_STYLES``
        kwargs (dict): the plot function's keyword arguments
        sets (dict, optional): ``sns.FacetGrid`` arguments the function sets itself, each mapped to a description of its value

    Raises:
        TypeError: for ``data``, which pymer4 sets to the table it plots; for ``hue_kws``, whose entries ``sns.FacetGrid`` would pass to pymer4's drawing function; for each argument in ``sets``; and for arguments ``sns.FacetGrid`` does not take
    """
    names = f"plot_{function}() and plots.{function}()"
    if "data" in kwargs:
        raise TypeError(
            "pymer4 sets sns.FacetGrid's data itself, to the table it plots; "
            "do not pass data="
        )
    if "hue_kws" in kwargs:
        raise TypeError(
            f"{names} do not take hue_kws, which sns.FacetGrid would pass "
            f"to pymer4's drawing function; pass {styles}"
        )
    for name, value in (sets or {}).items():
        if name in kwargs:
            raise TypeError(
                f"{names} set sns.FacetGrid's {name} themselves, to {value}; "
                f"do not pass {name}="
            )
    unknown = sorted(k for k in kwargs if k not in _GRID_PARAMS)
    if unknown:
        raise TypeError(
            f"Pass {styles}, not as {unknown}; the other keyword arguments go to "
            "sns.FacetGrid"
        )


def _grid(
    data,
    function,
    styles,
    kwargs,
    layout=None,
    sets=None,
    interval_kws=None,
    ref_kws=None,
):
    """Make the grid all plots share, after ``_check_keywords()`` of the plot function's keyword arguments.

    Args:
        data (DataFrame): table to draw
        function (str): name of the plot function, for error messages
        styles (str): where the function takes drawing styles, for error messages
        kwargs (dict): the plot function's keyword arguments, all ``sns.FacetGrid``'s; they override ``GRID_DEFAULTS`` and ``layout``
        layout (dict, optional): ``sns.FacetGrid`` arguments the function chooses, e.g. ``col_wrap``; the user may override those not in ``sets``
        sets (dict, optional): arguments in ``layout`` the user may not pass, each mapped to a description of its value
        interval_kws (dict | None): updates to the interval style
        ref_kws (dict | None): updates to the reference line style

    Returns:
        tuple: the ``FacetGrid``, then the interval and reference line arguments
    """
    _check_keywords(function, styles, kwargs, sets)
    data = data.to_pandas() if isinstance(data, pl.DataFrame) else data
    grid = sns.FacetGrid(data, **{**GRID_DEFAULTS, **(layout or {}), **kwargs})
    grid.despine()
    return grid, interval_kws or {}, {**REF_KWS, **(ref_kws or {})}


def _unbounded(low, high, log_scale):
    """Which interval ends have no place on the axis: infinite, or at most 0 on a log axis"""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    low_out = np.isneginf(low) | ((low <= 0) if log_scale else False)
    return low_out, np.isposinf(high)


def _forest(
    data,
    label_column,
    interval_kws,
    scatter_kws,
    null=0,
    top_down=True,
    color=COLOR,
    label=None,
):
    """Draw one point and horizontal interval per row of ``data`` on the current axes, first row on top (``top_down``) or at the bottom.

    An interval end with no place on the axis (``_unbounded()``) is drawn to the edge of the axes, ending in an arrow. A ``color`` in ``scatter_kws`` also colours the intervals and arrows. ``color`` and ``label`` are what ``FacetGrid.map_dataframe()`` passes for a hue level.
    """
    color = scatter_kws.get("color", color)
    ax = plt.gca()
    position = np.arange(len(data))
    if top_down:
        position = position[::-1]
    # tables without intervals, e.g. random_effects(effects="ran_coefs"), draw points only
    missing = np.full(len(data), np.nan)
    low = data["conf_low"].to_numpy(dtype=float) if "conf_low" in data else missing
    high = data["conf_high"].to_numpy(dtype=float) if "conf_high" in data else missing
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
    ax.hlines(position, low, high, **{"color": color, **INTERVAL_KWS, **interval_kws})
    ax.scatter(
        data["estimate"],
        position,
        **{"label": label, "zorder": 3, **scatter_kws, "color": color},
    )
    ax.set_yticks(position, data[label_column])


def fit(
    table,
    null=0,
    log_scale=False,
    scatter_kws=None,
    interval_kws=None,
    ref_kws=None,
    **kwargs,
):
    """Forest plot of a fixed-effects table such as ``.result_fit``: each term's estimate and confidence interval, in the table's order from top to bottom, and a line at ``null``.

    Terms R could not estimate (missing estimate) are left out and named in the title. An interval end with no place on the axis (infinite, or 0 on a log axis, as bootstrap odds ratios can be under separation) is drawn to the edge of the axes, ending in an arrow, and its term is named in the title.

    Args:
        table (DataFrame): columns ``term``, ``estimate``, ``conf_low``, ``conf_high``
        null (float, optional): where to draw the reference line; 1 for exponentiated estimates. Defaults to 0
        log_scale (bool, optional): draw estimates on a log axis, as suits exponentiated estimates such as odds ratios. Defaults to False
        scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``color``, ``marker``, ``s``, ...); a ``color`` here also colours the intervals
        interval_kws (dict, optional): style of the intervals (``ax.hlines``)
        ref_kws (dict, optional): style of the reference line
        **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

    Returns:
        FacetGrid: the plot

    Raises:
        TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``color=``, which goes in ``scatter_kws``; also for ``data`` and ``hue_kws``
    """
    missing = table.filter(pl.col("estimate").is_null())["term"].to_list()
    table = table.filter(pl.col("estimate").is_not_null())
    grid, interval_kws, ref_kws = _grid(
        table, "fit", POINT_STYLES, kwargs, interval_kws=interval_kws, ref_kws=ref_kws
    )
    if log_scale:
        grid.set(xscale="log")
    grid.map_dataframe(
        _forest,
        label_column="term",
        interval_kws=interval_kws,
        scatter_kws=scatter_kws or {},
        null=null,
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


def varying(table, null=0, scatter_kws=None, interval_kws=None, ref_kws=None, **kwargs):
    """Caterpillar plot of each level's random effects, such as ``tidystats.random_effects()``: one panel per grouping factor and term R estimated, titled ``"group | term"`` and two to a row, levels sorted by estimate, each with its interval when the table has one, and a reference line.

    Args:
        table (DataFrame): columns ``group``, ``level``, ``term``, ``estimate``, and optionally ``conf_low``, ``conf_high``
        null (float | dict, optional): where to draw the reference line, or a dict of positions by term, e.g. each term's fixed effect for coefficients; terms missing from the dict get no line. Defaults to 0
        scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``color``, ``marker``, ``s``, ...); a ``color`` here also colours the intervals
        interval_kws (dict, optional): style of the intervals (``ax.hlines``)
        ref_kws (dict, optional): style of the reference line
        **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ``col_wrap``, ...)

    Returns:
        FacetGrid: the plot

    Raises:
        TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``color=``, which goes in ``scatter_kws``; also for ``data``, ``hue_kws``, and ``col`` and ``col_order``, which are set to one panel per grouping factor and term
    """
    table = table.sort("group", "term", "estimate").with_columns(
        panel=pl.format("{} | {}", "group", "term")
    )
    order = table["panel"].unique(maintain_order=True).to_list()
    layout = {
        "col": "panel",
        "col_order": order,
        "col_wrap": min(len(order), 2),
        "sharex": False,
        "sharey": False,
    }
    panel_layout = "one panel per group and term"
    grid, interval_kws, ref_kws = _grid(
        table,
        "varying",
        POINT_STYLES,
        kwargs,
        layout=layout,
        sets={"col": panel_layout, "col_order": panel_layout},
        interval_kws=interval_kws,
        ref_kws=ref_kws,
    )
    grid.map_dataframe(
        _forest,
        label_column="level",
        interval_kws=interval_kws,
        scatter_kws=scatter_kws or {},
        top_down=False,
    )

    def reference(data, color=None, **kws):
        term = data["term"].iloc[0]
        if not isinstance(null, dict):
            plt.gca().axvline(null, **ref_kws)
        elif term in null:
            plt.gca().axvline(null[term], **ref_kws)

    grid.map_dataframe(reference)
    grid.set_titles("{col_name}")
    grid.set_axis_labels("Estimate", "Level")
    return grid


def resid(table, scatter_kws=None, interval_kws=None, ref_kws=None, **kwargs):
    """R's residual plots from ``tidystats.residual_panels()``: one panel per plot R draws, titled with R's caption, with R's points, smoother, reference lines and labelled rows.

    Args:
        table (DataFrame): columns ``panel``, ``layer``, ``x``, ``y``, ``label``, ``xlab``, ``ylab``
        scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``color``, ``s``, ``alpha``, ...)
        interval_kws (dict, optional): accepted and unused, so that every function in ``pymer4.plots`` takes it
        ref_kws (dict, optional): style of the zero line, Q-Q line and Cook's distance contours
        **kwargs: ``sns.FacetGrid`` arguments (``height``, ``col_wrap``, ...)

    Returns:
        FacetGrid: the plot

    Raises:
        TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``s=``, which goes in ``scatter_kws``; also for ``data``, ``hue_kws``, and ``col`` and ``col_order``, which are set to one panel per plot R draws
    """
    order = table["panel"].unique(maintain_order=True).to_list()
    layout = {
        "col": "panel",
        "col_order": order,
        "col_wrap": min(len(order), 2),
        "sharex": False,
        "sharey": False,
    }
    panel_layout = "one panel per plot R draws"
    grid, _, ref_kws = _grid(
        table,
        "resid",
        POINT_STYLES,
        kwargs,
        layout=layout,
        sets={"col": panel_layout, "col_order": panel_layout},
        ref_kws=ref_kws,
    )
    scatter_kws = scatter_kws or {}

    def draw(data, color=COLOR, **kws):
        ax = plt.gca()
        for name, layer in data.groupby("layer", sort=False):
            if name == "points":
                ax.scatter(
                    layer["x"], layer["y"], **{"color": color, **kws, **scatter_kws}
                )
                labelled = layer.dropna(subset=["label", "x", "y"])
                for x, y, label in zip(labelled["x"], labelled["y"], labelled["label"]):
                    ax.annotate(
                        label,
                        (x, y),
                        xytext=(3, 3),
                        textcoords="offset points",
                        fontsize="small",
                    )
            elif name == "smoother":
                ax.plot(layer["x"], layer["y"], color=SMOOTH_COLOR)
            elif name.startswith("cook_"):
                # R's contour at +level and -level, each labelled at its right end
                for branch in [layer[layer["y"] > 0], layer[layer["y"] < 0]]:
                    ax.plot(branch["x"], branch["y"], **ref_kws)
                    end = branch.dropna(subset=["x", "y"]).iloc[-1]
                    ax.text(
                        end["x"],
                        end["y"],
                        name.removeprefix("cook_"),
                        color=ref_kws["color"],
                        fontsize="small",
                        clip_on=True,
                    )
            else:  # zero, qqline
                ax.plot(layer["x"], layer["y"], **ref_kws)
        if data["layer"].str.startswith("cook_").any():
            # plot.lm's y limits, extendrange(range(rs), f = 0.08), clip the contours
            y = data.loc[data["layer"] == "points", "y"]
            pad = 0.08 * (y.max() - y.min())
            ax.set_ylim(y.min() - pad, y.max() + pad)

    grid.map_dataframe(draw)
    grid.set_titles("{col_name}")
    for panel, ax in grid.axes_dict.items():
        labels = table.filter(pl.col("panel") == panel).row(0, named=True)
        ax.set_xlabel(labels["xlab"])
        ax.set_ylabel(labels["ylab"])
    grid.tight_layout()
    return grid


INTERVAL_PAIRS = [
    ("lower_CL", "upper_CL"),
    ("asymp_LCL", "asymp_UCL"),
    ("conf_low", "conf_high"),
]


def _explore_layout(table, x, hue, col):
    """Estimate column, interval columns, plot variables and title of an ``.explore()`` table"""
    if "SE" not in table.columns:
        raise ValueError(
            "The table has no SE column; the estimate is the column before it"
        )
    estimate = table.columns[table.columns.index("SE") - 1]
    interval = next(
        (pair for pair in INTERVAL_PAIRS if set(pair) <= set(table.columns)), None
    )
    descriptors = table.columns[: table.columns.index(estimate)]
    varying = [c for c in descriptors if table[c].n_unique() > 1]
    constant = [c for c in descriptors if c not in varying]

    chosen = {"x": x, "hue": hue, "col": col}
    unknown = [
        name for name in chosen.values() if name is not None and name not in descriptors
    ]
    if unknown:
        raise ValueError(
            f"{unknown[0]!r} is not a column describing the rows; choose x, hue and col from {descriptors}"
        )
    remaining = [c for c in varying if c not in chosen.values()]
    for role in chosen:
        if chosen[role] is None and remaining:
            chosen[role] = remaining.pop(0)
    if remaining:
        raise ValueError(
            f"The table varies in {remaining} besides x={chosen['x']!r}, hue={chosen['hue']!r}, "
            f"col={chosen['col']!r}; drawing them on top of each other would mislead. "
            "Pick x, hue and col, and filter the table (e.g. explore() with fewer variables)"
        )
    # a single contrast labels its point instead
    in_title = [c for c in constant if not (c == "contrast" and not varying)]
    title = ", ".join(f"{c} = {table[c][0]}" for c in in_title)
    return estimate, interval, chosen, title


def explore(
    table,
    x=None,
    hue=None,
    col=None,
    factors=None,
    scatter_kws=None,
    line_kws=None,
    interval_kws=None,
    ref_kws=None,
    **kwargs,
):
    """Plot of an ``.explore()``, ``.emmeans()`` or ``.emtrends()`` table: each row's estimate and interval.

    The estimate is the column before ``SE``, the interval ``lower_CL``/``upper_CL``, ``asymp_LCL``/``asymp_UCL`` or ``conf_low``/``conf_high``. The columns before the estimate describe each row: those whose values vary become ``x``, ``hue`` and ``col`` in table order unless set, and constant ones go in the title. A numeric ``x`` is drawn as a line with an interval band, also when R returns its numbers as a factor (as emmeans does in odds-ratio contrasts) and ``x`` is not in ``factors``; anything else as points with error bars; a table with no varying column as one point. Contrast and slope tables get a reference line at the table's ``null`` value, or 0. Ratios (``odds_ratio``, ``ratio``) are drawn on a log axis. Rows R could not estimate (missing estimate) are left out and named in the title.

    Args:
        table (DataFrame): table to plot
        x (str, optional): column on the x axis
        hue (str, optional): column drawn in colours
        col (str, optional): column drawn in panels
        factors (set, optional): numeric columns to treat as categories, e.g. ``cyl`` of ``factor(cyl)``
        scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``s``, ``marker``, ``color``, ...); ignored when ``x`` is drawn as a line. A ``color`` here colours the points and their error bars in every panel and hue
        line_kws (dict, optional): style of the line (`ax.plot() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html>`_: ``linewidth``, ``marker``, ``markersize``, ``color``, ...); ignored when the rows are drawn as points. A ``color`` here colours the line and its band in every panel and hue
        interval_kws (dict, optional): style of the bands (``ax.fill_between``) or error bars (``ax.vlines``)
        ref_kws (dict, optional): style of the reference line
        **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ``col_wrap``, ``sharey``, ``palette``, ``hue_order``, ...)

    Returns:
        FacetGrid: the plot

    Raises:
        TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``s=``; point and line styles go in ``scatter_kws`` and ``line_kws``. Also for ``data`` and ``hue_kws``
        ValueError: if more than three columns vary, or a varying column is not one of ``x``, ``hue`` or ``col``
    """
    styles = EXPLORE_STYLES
    estimate, interval, chosen, title = _explore_layout(table, x, hue, col)
    x, hue, col = chosen["x"], chosen["hue"], chosen["col"]
    if (
        x is not None
        and x not in (factors or set())
        and not table[x].dtype.is_numeric()
    ):
        # R returns numbers as factors in some tables, e.g. age in emmeans'
        # odds-ratio contrasts; a predictor the model doesn't use as a factor
        # is still drawn as numbers
        as_numbers = table[x].cast(pl.String).cast(pl.Float64, strict=False)
        if as_numbers.null_count() == table[x].null_count():
            table = table.with_columns(as_numbers.alias(x))
    is_line = (
        x is not None and table[x].dtype.is_numeric() and x not in (factors or set())
    )
    if x is None:
        label = table["contrast"][0] if "contrast" in table.columns else estimate
        table = table.with_columns(pl.lit(label).alias("_label"))
    x_column = x or "_label"
    x_order = table[x_column].unique(maintain_order=True).to_list()
    hue_order = [None]
    if hue:
        hue_order = kwargs.pop("hue_order", None)
        if hue_order is None:
            hue_order = table[hue].unique(maintain_order=True)
        hue_order = list(hue_order)
    # rows R could not estimate (missing estimate) are named in the title
    not_estimable = table.filter(pl.col(estimate).is_null())
    if len(not_estimable):
        named = [c for c in (x, hue, col) if c is not None]
        rows = "; ".join(
            ", ".join(f"{c} = {row[c]}" for c in named)
            for row in not_estimable.iter_rows(named=True)
        )
        title = "\n".join(t for t in [title, f"Not estimable: {rows}"] if t)
        table = table.filter(pl.col(estimate).is_not_null())
    layout = {
        "hue": hue,
        "col": col,
        "hue_order": hue_order if hue else None,
        # Only the levels with rows get a panel; a factor column can carry more
        "col_order": table[col].unique(maintain_order=True).to_list() if col else None,
    }
    grid, interval_kws, ref_kws = _grid(
        table,
        "explore",
        styles,
        kwargs,
        layout=layout,
        interval_kws=interval_kws,
        ref_kws=ref_kws,
    )
    draw_kws = (line_kws if is_line else scatter_kws) or {}

    def draw(data, color=COLOR, label=None):
        # a color in scatter_kws or line_kws also colours the intervals
        color = draw_kws.get("color", color)
        ax = plt.gca()
        if is_line:
            data = data.sort_values(x)
            if interval:
                ax.fill_between(
                    data[x],
                    data[interval[0]],
                    data[interval[1]],
                    **{"color": color, **BAND_KWS, **interval_kws},
                )
            ax.plot(
                data[x], data[estimate], **{"label": label, **draw_kws, "color": color}
            )
            return
        # categories at 0, 1, ...; hues side by side within each
        width = 0.4 if len(hue_order) > 1 else 0
        offset = (
            hue_order.index(data[hue].iloc[0]) / (len(hue_order) - 1) - 0.5
            if len(hue_order) > 1
            else 0
        )
        position = [x_order.index(v) + offset * width for v in data[x_column]]
        if interval:
            ax.vlines(
                position,
                data[interval[0]],
                data[interval[1]],
                **{"color": color, **INTERVAL_KWS, **interval_kws},
            )
        ax.scatter(
            position,
            data[estimate],
            **{"label": label, "zorder": 3, **draw_kws, "color": color},
        )
        names = [str(v) for v in x_order]
        # long names such as contrasts would overlap
        long_names = max(len(n) for n in names) > 10
        ax.set_xticks(
            range(len(names)),
            names,
            rotation=30 if long_names else 0,
            ha="right" if long_names else "center",
        )

    grid.map_dataframe(draw)
    if hue:
        grid.add_legend()
    # emmeans' ratios of means, e.g. odds ratios, are drawn on a log axis
    if estimate in ("odds_ratio", "ratio"):
        grid.set(yscale="log")
    if "contrast" in table.columns or estimate.endswith("_trend"):
        null = table["null"][0] if "null" in table.columns else 0
        grid.refline(y=null, **ref_kws)
    grid.set_axis_labels(x or "", estimate)
    if title:
        if col:
            grid.figure.suptitle(title, y=1.02)
        else:
            grid.ax.set_title(title)
    return grid


def vif(
    table,
    correlations=None,
    bar_kws=None,
    heatmap_kws=None,
    interval_kws=None,
    ref_kws=None,
    **kwargs,
):
    """Variance inflation factors such as ``model.vif()`` as bars with lines at 5 and 10, beside a heatmap of correlations such as ``tidystats.cor()`` of a design matrix.

    Args:
        table (DataFrame | None): columns ``term`` and ``vif``; None draws the correlations alone
        correlations (DataFrame, optional): column ``term``, then one column per term, as ``tidystats.cor()`` returns; None draws the VIFs alone
        bar_kws (dict, optional): style of the bars (`ax.barh() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.barh.html>`_: ``color``, ``height``, ``alpha``, ...)
        heatmap_kws (dict, optional): style of the heatmap (`sns.heatmap() <https://seaborn.pydata.org/generated/seaborn.heatmap.html>`_: ``cmap``, ``annot``, ...)
        interval_kws (dict, optional): accepted and unused, so that every function in ``pymer4.plots`` takes it
        ref_kws (dict, optional): style of the lines at 5 (orange) and 10 (red); a ``color`` here colours both
        **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

    Returns:
        FacetGrid: the plot, one panel per table drawn, titled ``VIF_PANEL`` and ``CORRELATION_PANEL``

    Raises:
        TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``color=``, which goes in ``bar_kws``; also for ``data``, ``hue_kws``, and ``col`` and ``col_order``, which are set to one panel per table drawn
    """
    panels = [
        name
        for name, data in [(VIF_PANEL, table), (CORRELATION_PANEL, correlations)]
        if data is not None
    ]
    layout = {"col": "panel", "col_order": panels, "sharex": False, "sharey": False}
    panel_layout = "one panel per table drawn"
    grid, _, _ = _grid(
        pl.DataFrame({"panel": panels}),
        "vif",
        "bar styles in bar_kws={...} (ax.barh) and heatmap styles in "
        "heatmap_kws={...} (sns.heatmap)",
        kwargs,
        layout=layout,
        sets={"col": panel_layout, "col_order": panel_layout},
    )
    grid.set_titles("{col_name}")
    if table is not None:
        ax = grid.axes_dict[VIF_PANEL]
        position = np.arange(table.height)[::-1]
        ax.barh(position, table["vif"], **{"color": COLOR, **(bar_kws or {})})
        ax.set_yticks(position, table["term"])
        for value, color in VIF_LINES.items():
            ax.axvline(value, **{**REF_KWS, "color": color, **(ref_kws or {})})
        ax.set_xlabel("VIF")
    if correlations is not None:
        ax = grid.axes_dict[CORRELATION_PANEL]
        matrix = correlations.drop("term").to_pandas()
        matrix.index = correlations["term"].to_list()
        style = {
            "cmap": "coolwarm",
            "vmin": -1,
            "vmax": 1,
            "annot": True,
            "fmt": ".2f",
            "square": True,
            "cbar_kws": {"label": "Pearson r"},
            **(heatmap_kws or {}),
        }
        sns.heatmap(matrix, ax=ax, **style)
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    return grid


def design(
    table,
    terms=None,
    rows=None,
    max_rows=20,
    title=None,
    heatmap_kws=None,
    interval_kws=None,
    ref_kws=None,
    **kwargs,
):
    """Heatmap of a design matrix such as ``model.design_matrix``: one column per design-matrix column, each coloured by its values divided by its largest absolute value, so 0/1 dummies and -1/0/1 contrast codes keep their values and every column is visible.

    Args:
        table (DataFrame): one column per design-matrix column, one row per observation
        terms (DataFrame, optional): columns ``column`` and ``term``, as ``tidystats.design_terms()`` returns, and optionally ``coding``; draws each term's name, and its coding when there is one, over its columns
        rows (array, optional): a label for each row of ``table``, e.g. ``tidystats.design_rows()``; defaults to 0, 1, 2, ...
        max_rows (int | None, optional): draw this many evenly spaced rows; None draws every row. Evenly spaced rows can line up with a pattern that repeats in the data and make a column look constant. Defaults to 20
        title (str, optional): title of the plot
        heatmap_kws (dict, optional): style of the heatmap (`sns.heatmap() <https://seaborn.pydata.org/generated/seaborn.heatmap.html>`_: ``cmap``, ``linewidths``, ...)
        interval_kws (dict, optional): accepted and unused, so that every function in ``pymer4.plots`` takes it
        ref_kws (dict, optional): accepted and unused, so that every function in ``pymer4.plots`` takes it
        **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

    Returns:
        FacetGrid: the plot

    Raises:
        TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``cmap=``, which goes in ``heatmap_kws``; also for ``data`` and ``hue_kws``
    """
    grid, _, _ = _grid(
        pl.DataFrame({"panel": ["design"]}),
        "design",
        "heatmap styles in heatmap_kws={...} (sns.heatmap)",
        kwargs,
    )
    ax = grid.ax
    rows = np.arange(table.height) if rows is None else np.asarray(rows)
    shown = np.arange(table.height)
    if max_rows is not None and table.height > max_rows:
        shown = np.unique(np.linspace(0, table.height - 1, max_rows, dtype=int))
    largest = table.select(pl.all().abs().max()).row(0)
    scaled = table.select(
        pl.col(name) / (size if size else 1)
        for name, size in zip(table.columns, largest)
    )
    matrix = scaled[shown].to_pandas()
    matrix.index = rows[shown]
    style = {
        "cmap": "vlag",
        "vmin": -1,
        "vmax": 1,
        "linewidths": 0.5,
        "linecolor": "white",
        "cbar_kws": {"label": "value ÷ column's largest |value|"},
        # label every sampled row; seaborn thins labels of long tables
        "yticklabels": True
        if len(shown) < table.height or table.height <= 40
        else "auto",
        **(heatmap_kws or {}),
    }
    sns.heatmap(matrix, ax=ax, **style)
    ax.tick_params(axis="x", labelrotation=45)
    ax.tick_params(axis="y", labelrotation=0)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.set_ylabel("Row")
    longest = _label_terms(ax, table.columns, terms) if terms is not None else 0
    if title:
        # clear the angled term labels
        ax.set_title(title, pad=8 + 4 * longest)
    return grid


def _label_terms(ax, columns, terms):
    """Write each term's name, and coding if any, over its columns, with a bracket over terms that span several. A one-column term named like its column gets no label. Returns the length of the longest label"""
    position = {name: i for i, name in enumerate(columns)}
    above = ax.get_xaxis_transform()  # x in columns, y in axes fractions
    coding = terms["coding"] if "coding" in terms.columns else [None] * terms.height
    labelled = terms.with_columns(coding=pl.Series(list(coding), dtype=pl.String))
    longest = 0
    for (term,), group in labelled.group_by("term", maintain_order=True):
        spots = [position[name] for name in group["column"]]
        start, end = min(spots), max(spots) + 1
        if end - start > 1:
            ax.plot(
                [start + 0.1, end - 0.1],
                [1.02, 1.02],
                transform=above,
                clip_on=False,
                color="0.4",
                linewidth=1.5,
            )
        coding = group["coding"][0]
        if coding is None and group["column"].to_list() == [term]:
            continue
        label = term if coding is None else f"{term}: {coding}"
        longest = max(longest, len(label))
        ax.text(
            (start + end) / 2,
            1.04,
            label,
            transform=above,
            rotation=45,
            rotation_mode="anchor",
            ha="left",
            va="bottom",
            fontsize="small",
        )
    return longest


def boots(table, hist_kws=None, interval_kws=None, ref_kws=None, **kwargs):
    """Histograms of bootstrap draws such as ``.result_boots``, one panel per column with its own bins and axes.

    Args:
        table (DataFrame): one column per statistic, one row per bootstrap draw
        hist_kws (dict, optional): style of the histograms (`sns.histplot() <https://seaborn.pydata.org/generated/seaborn.histplot.html>`_: ``bins``, ``color``, ``stat``, ...)
        interval_kws (dict, optional): accepted and unused, so that every function in ``pymer4.plots`` takes it
        ref_kws (dict, optional): accepted and unused, so that every function in ``pymer4.plots`` takes it
        **kwargs: ``sns.FacetGrid`` arguments (``height``, ``col_wrap``, ...)

    Returns:
        FacetGrid: the plot

    Raises:
        TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``bins=``, which goes in ``hist_kws``; also for ``data``, ``hue_kws`` and ``col``, which is set to one panel per statistic
    """
    long = table.unpivot(variable_name="statistic", value_name="value")
    layout = {
        "col": "statistic",
        "col_wrap": min(table.width, 2),
        "sharex": False,
        "sharey": False,
    }
    grid, _, _ = _grid(
        long,
        "boots",
        "histogram styles in hist_kws={...} (sns.histplot)",
        kwargs,
        layout=layout,
        sets={"col": "one panel per statistic"},
    )
    hist_kws = {"color": COLOR, **(hist_kws or {})}
    grid.map_dataframe(sns.histplot, x="value", **hist_kws)
    grid.set_titles("{col_name}")
    # The y axis shows what sns.histplot() counts: "count" unless stat says otherwise
    grid.set_axis_labels("", hist_kws.get("stat", "count").capitalize())
    return grid
