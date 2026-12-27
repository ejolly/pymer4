"""Simulate datasets from a design, for teaching and power analysis.

Declarative and inspired by `fabricatr 2.0 <https://declaredesign.org/r/fabricatr/>`_:
one :func:`simulate` call takes the levels of a design and their variables and
returns a polars DataFrame. Every level is a frame. :func:`create_level` makes one;
:func:`nest_level`, :func:`cross_levels` and :func:`link_levels` build one from earlier
levels. The last level is the result. Variables are scipy distributions (whose
parameters may be polars expressions) and polars expressions (equations). Python
generates the data; every estimate, including those that check the simulator, comes
from R through the model classes.

Not to be confused with ``model.simulate()`` and ``pymer4.tidystats.simulate``,
which draw new responses from a fitted model.

Examples:
    >>> from scipy import stats
    >>> from polars import col
    >>> from pymer4 import logit2prob
    >>> from pymer4.simulation import simulate, create_level, nest_level, cross_levels, link_levels, choice

    One level:

    >>> d = simulate(n=100, x=stats.norm(0, 1), e=stats.norm(0, 2),
    ...              y=1 + 0.5 * col("x") + col("e"), seed=1)

    Logistic regression, with an expression as a distribution parameter:

    >>> d = simulate(n=500, group=choice(["ctl", "trt"]), x=stats.norm(0, 1),
    ...              eta=-0.5 + 1.0 * (col("group") == "trt") + 0.8 * col("x"),
    ...              y=stats.bernoulli(logit2prob(col("eta"))), seed=1)

    Students nested in classes:

    >>> d = simulate(
    ...     school_class=create_level(n=30, size=stats.randint(15, 31), u0=stats.norm(0, 5)),
    ...     student=nest_level(n=col("size"), hours=stats.uniform(0, 10), e=stats.norm(0, 5),
    ...                        score=50 + 2 * col("hours") + col("u0") + col("e")),
    ...     seed=1)

    Subjects crossed with items and condition, with a correlated random intercept and
    slope, and five trials per cell:

    >>> d = simulate(
    ...     subj=create_level(n=40, u=stats.multivariate_normal([0, 0], [[.36, .05], [.05, .09]])),
    ...     item=create_level(n=20, v0=stats.norm(0, .2)),
    ...     cond=create_level(n=2, c=[0, 1]),
    ...     cell=cross_levels(by=["subj", "item", "cond"]),
    ...     trial=nest_level(n=5, e=stats.norm(0, 1),
    ...                      rt=1 + col("u_0") + col("v0") + (.5 + col("u_1")) * col("c") + col("e")),
    ...     seed=1)

    A 2 x 3 between-subjects ANOVA with 50 subjects per cell:

    >>> d = simulate(
    ...     drug=create_level(labels=["ctl", "trt"]),
    ...     dose=create_level(labels=["low", "med", "high"]),
    ...     cell=cross_levels(by=["drug", "dose"]),
    ...     subj=nest_level(n=50, e=stats.norm(0, 2),
    ...                     y=10 + 2 * (col("drug") == "trt") + 1 * (col("dose") == "med")
    ...                       + 3 * (col("dose") == "high")
    ...                       + 1.5 * (col("drug") == "trt") * (col("dose") == "high") + col("e")),
    ...     seed=1)

    Cross-classified: each student attends one primary and one secondary school:

    >>> d = simulate(
    ...     primary=create_level(n=20, p0=stats.norm(0, 1)),
    ...     secondary=create_level(n=15, s0=stats.norm(0, 1)),
    ...     student=link_levels(n=200, by=["primary", "secondary"], e=stats.norm(0, 1),
    ...                         score=col("p0") + col("s0") + col("e")),
    ...     seed=1)
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from polars import DataFrame, Expr

__all__ = [
    "simulate",
    "create_level",
    "nest_level",
    "cross_levels",
    "link_levels",
    "choice",
]


def simulate(
    n: int | None = None,
    seed: int | np.random.Generator | None = None,
    **levels_or_vars,
) -> DataFrame:
    """Simulate a dataset from a design.

    Levels are built in the order written, and the last one is returned. Within a
    level, variables are evaluated in the order written, and each can use earlier
    variables of its level and every column of the levels it is built from.

    A variable is one of:

    - a scipy frozen distribution: one draw per row. Parameters may be polars
      expressions, evaluated per row, e.g. ``stats.bernoulli(logit2prob(col("eta")))``.
      ``stats.multivariate_normal`` assigned to ``u`` gives columns ``u_0, u_1, ...``
      in the order of its mean.
    - a polars expression: an equation, evaluated with ``with_columns``.
    - a list or numpy array: fixed values, of length 1 or exactly the level's size.
    - a :func:`choice` call: a categorical variable.

    Each level adds an ID column named after the level, holding zero-padded strings
    unique across the whole frame. Inspired by `fabricatr::fabricate()
    <https://declaredesign.org/r/fabricatr/reference/fabricate.html>`_.

    Args:
        n (int, optional): number of rows when ``simulate`` is given variables instead
            of levels; the frame then gets an ``id`` column.
        seed (int | numpy.random.Generator, optional): one generator drives every
            draw, in the order written, so the same seed gives the same data. None
            uses fresh entropy.
        **levels_or_vars: either levels (:func:`create_level`, :func:`nest_level`,
            :func:`cross_levels`, :func:`link_levels`) named after their ID column,
            or, with ``n``, variables.

    Returns:
        DataFrame: the last level, ID columns first.

    Raises:
        ValueError: a level is not used by any later level; a column name is
            shared by two levels joined in ``cross_levels`` or ``link_levels``; a list's
            length is neither 1 nor the level's size; ``create_level`` gets both or
            neither of ``n`` and ``labels``, or repeated labels; levels and variables
            are mixed, or ``n`` is given with levels; a variable or a level's ID
            column is named like a column the level already has, a multivariate
            variable's ``u_0, u_1, ...`` included; ``nest_level`` gets sizes that are
            not of an integer type, e.g. a float column, or a list of sizes whose length
            is not the number of parent rows.
        TypeError: a variable is not a distribution, expression, list, array or
            :func:`choice`.

    A distribution can't be part of an equation: ``y=1 + stats.norm(0, 1)`` fails with
    a ``TypeError`` before ``simulate`` sees it. Write the noise as its own variable.
    """
    rng = np.random.default_rng(seed)
    is_level = [isinstance(value, _Level) for value in levels_or_vars.values()]
    if any(is_level):
        if not all(is_level):
            raise ValueError("simulate() takes either levels or variables, not both")
        if n is not None:
            raise ValueError(
                "n is only for simulate() with variables; give each level its own n"
            )
        levels = levels_or_vars
    elif n is None:
        raise ValueError("simulate() needs levels, or n and variables")
    else:
        levels = {"id": create_level(n=n, **levels_or_vars)}

    frames = {}
    used = set()
    previous = None
    for name, level in levels.items():
        if level.kind == "create":
            frame = _create(name, level)
        elif level.kind == "nest":
            if previous is None:
                raise ValueError(f"nest_level '{name}' needs a level before it")
            frame = _nest(frames[previous], name, level.n)
            used.add(previous)
        else:
            missing = [b for b in level.by if b not in frames]
            if missing:
                raise ValueError(
                    f"'{name}' uses {missing}, which are not earlier levels"
                )
            parents = [frames[b] for b in level.by]
            _check_no_shared_columns(name, parents)
            if level.kind == "cross":
                frame = _cross(parents)
            else:
                frame = _link(parents, level.n, rng)
            frame = _with_ids(frame, name)
            used.update(level.by)
        frame = _add_variables(frame, level.vars, rng)
        level_order = [lv for lv in levels if lv in frame.columns]
        frames[name] = frame.select(
            level_order + [c for c in frame.columns if c not in level_order]
        )
        previous = name

    unused = [name for name in list(levels)[:-1] if name not in used]
    if unused:
        raise ValueError(
            f"levels {unused} are not used by a later level; simulate() returns "
            "only the last level"
        )
    return frames[previous]


def create_level(n: int | None = None, labels: Sequence[str] | None = None, **vars):
    """A standalone level: ``n`` rows, or one row per label.

    With ``labels``, the level's ID column holds the labels, which suits factors:
    ``drug=create_level(labels=["ctl", "trt"])``. Inspired by `fabricatr::declare_level()
    <https://declaredesign.org/r/fabricatr/reference/declare_level.html>`_.

    Args:
        n (int, optional): number of rows; give ``n`` or ``labels``.
        labels (list[str], optional): unique labels, one row each, used as the ID column.
        **vars: the level's variables, in order; see :func:`simulate`.

    Returns:
        A level, resolved by :func:`simulate`.
    """
    if (n is None) == (labels is None):
        raise ValueError("create_level() takes either n or labels")
    if labels is not None:
        labels = list(labels)
        if len(set(labels)) != len(labels):
            raise ValueError(f"create_level() labels must be unique: {labels}")
    return _Level("create", n=n, labels=labels, vars=vars)


def nest_level(n: int | Sequence[int] | Expr, **vars):
    """A level nested under the level written just before it.

    Each row of the previous level (created, nested, crossed or linked) is repeated
    ``n`` times, carrying its columns. Inspired by `fabricatr::nest_level()
    <https://declaredesign.org/r/fabricatr/reference/nest_level.html>`_.

    Args:
        n (int | list[int] | Expr): rows per parent row: one size for all, one size
            per parent row, or a parent column (``col("size")``), of an integer type.
        **vars: the level's variables, in order; see :func:`simulate`.

    Returns:
        A level, resolved by :func:`simulate`.
    """
    return _Level("nest", n=n, vars=vars)


def cross_levels(by: Sequence[str], **vars):
    """Every combination of the rows of the levels named in ``by``, then its own variables.

    The first level in ``by`` varies fastest, as in `fabricatr::cross_levels()
    <https://declaredesign.org/r/fabricatr/reference/cross_levels.html>`_.

    Args:
        by (list[str]): names of earlier levels to cross.
        **vars: variables evaluated on the crossed rows, in order; see :func:`simulate`.

    Returns:
        A level, resolved by :func:`simulate`.
    """
    return _Level("cross", by=list(by), vars=vars)


def link_levels(n: int, by: Sequence[str], **vars):
    """``n`` rows, each pairing one random row of every level named in ``by``.

    Rows are drawn uniformly and with replacement, so a combination can appear more
    than once and others not at all. Use it for cross-classified designs. Inspired by
    `fabricatr::link_levels()
    <https://declaredesign.org/r/fabricatr/reference/link_levels.html>`_, without its
    correlated pairing (``rho``, ``sigma``).

    Args:
        n (int): number of rows.
        by (list[str]): names of earlier levels to link.
        **vars: variables evaluated on the linked rows, in order; see :func:`simulate`.

    Returns:
        A level, resolved by :func:`simulate`.
    """
    return _Level("link", n=n, by=list(by), vars=vars)


def choice(labels: Sequence, p: Sequence[float] | None = None):
    """A categorical variable: one label per row, drawn with probabilities ``p``.

    Args:
        labels (list): the categories.
        p (list[float], optional): one probability per label; equal by default.

    Returns:
        A variable, resolved by :func:`simulate`.
    """
    return _Choice(list(labels), p)


# Internals: levels and choices are recorded by the public functions and built by
# simulate(), which owns the random generator.


@dataclass
class _Level:
    kind: str  # "create", "nest", "cross" or "link"
    n: object = None
    labels: list | None = None
    by: list | None = None
    vars: dict = field(default_factory=dict)


@dataclass
class _Choice:
    labels: list
    p: Sequence[float] | None


def _ids(name, count):
    """Zero-padded string IDs 1..count, padded to the width of count."""
    width = len(str(count))
    return pl.Series(name, [str(i).zfill(width) for i in range(1, count + 1)])


def _with_ids(frame, name):
    """Add the ID column of a level built from earlier levels."""
    if name in frame.columns:
        raise ValueError(
            f"the ID column of level '{name}' would replace an existing column"
        )
    return frame.with_columns(_ids(name, frame.height))


def _create(name, level):
    if level.labels is not None:
        return pl.DataFrame({name: level.labels})
    return pl.DataFrame(_ids(name, level.n))


def _nest(parent, name, n):
    """Repeat each parent row n times (one n, one per row, or a parent column)."""
    if isinstance(n, Expr):
        counts = parent.select(n).to_series().to_numpy()
    elif np.size(n) == 1:
        counts = np.full(parent.height, np.ravel(n)[0])
    else:
        counts = np.asarray(n)
    if not np.issubdtype(counts.dtype, np.integer):
        raise ValueError(
            f"nest_level '{name}': n must be whole numbers of an integer type, not "
            f"{counts.dtype} values; cast a float column, e.g. col('size').cast(int)"
        )
    if len(counts) != parent.height:
        raise ValueError(
            f"nest_level '{name}': n has {len(counts)} sizes for {parent.height} parent rows"
        )
    rows = np.repeat(np.arange(parent.height), counts)
    return _with_ids(parent.select(pl.all().gather(rows)), name)


def _check_no_shared_columns(name, parents):
    seen = set()
    for parent in parents:
        shared = seen.intersection(parent.columns)
        if shared:
            raise ValueError(
                f"'{name}' joins levels that share columns {sorted(shared)}"
            )
        seen.update(parent.columns)


def _cross(parents):
    """Every combination of parent rows, the first parent varying fastest."""
    frame = parents[-1]
    for parent in reversed(parents[:-1]):
        frame = frame.join(parent, how="cross")
    return frame.select([c for parent in parents for c in parent.columns])


def _link(parents, n, rng):
    """n rows, each pairing one random row of every parent."""
    picks = [
        parent.select(pl.all().gather(rng.integers(0, parent.height, size=n)))
        for parent in parents
    ]
    return pl.concat(picks, how="horizontal")


def _add_variables(frame, variables, rng):
    """Add each variable as a column, in order, so later ones can use earlier ones."""
    for name, value in variables.items():
        if name in frame.columns:
            raise ValueError(f"variable '{name}' would replace an existing column")
        if isinstance(value, Expr):
            frame = frame.with_columns(value.alias(name))
        elif isinstance(value, _Choice):
            draws = rng.choice(value.labels, size=frame.height, p=value.p)
            frame = frame.with_columns(pl.Series(name, draws.tolist()))
        elif hasattr(value, "rvs"):
            draws = _draw(frame, name, value, rng)
            # A multivariate draw adds name_0, name_1, ...
            for series in draws:
                if series.name in frame.columns:
                    raise ValueError(
                        f"variable '{series.name}' would replace an existing column"
                    )
            frame = frame.with_columns(draws)
        elif isinstance(value, (list, tuple, np.ndarray)):
            values = list(value)
            if len(values) == 1:
                values = values * frame.height
            if len(values) != frame.height:
                raise ValueError(
                    f"variable '{name}' has {len(values)} values for {frame.height} rows"
                )
            frame = frame.with_columns(pl.Series(name, values))
        else:
            raise TypeError(
                f"variable '{name}': expected a scipy distribution, a polars "
                f"expression, a list or array, or choice(); got {type(value).__name__}"
            )
    return frame


def _draw(frame, name, dist, rng):
    """One draw per row from a frozen scipy distribution, as one or more Series.

    Parameters that are polars expressions are evaluated against the frame first.
    Multivariate distributions give one column per dimension: name_0, name_1, ...
    """
    if not hasattr(dist, "args"):  # multivariate: no per-row parameters
        draws = np.asarray(dist.rvs(size=frame.height, random_state=rng))
        draws = draws.reshape(frame.height, -1)
        return [pl.Series(f"{name}_{i}", draws[:, i]) for i in range(draws.shape[1])]

    def evaluate(value):
        if isinstance(value, Expr):
            return frame.select(value).to_series().to_numpy()
        return value

    args = [evaluate(a) for a in dist.args]
    kwds = {k: evaluate(v) for k, v in dist.kwds.items()}
    draws = dist.dist(*args, **kwds).rvs(size=frame.height, random_state=rng)
    return [pl.Series(name, draws)]
