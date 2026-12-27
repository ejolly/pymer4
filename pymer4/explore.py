"""Reads the formulas of ``model.explore()`` and turns them into calls to R's emmeans and marginaleffects.

Every formula is valid Python on each side of ``~``, so Python's own ``ast`` module
does the parsing.
"""

import ast
import copy
import keyword
import re
from dataclasses import dataclass
from itertools import product

import numpy as np
from polars import DataFrame, Enum, Series, String, col, lit
from .tidystats.bridge import importr, _python_column_name

from .tidystats.emmeans_lib import (
    _r_contrast_method,
    contrast_coefs,
    emmeans,
    emtrends,
    has_transformation,
    ref_grid,
)
from .tidystats.marginaleffects import avg_predictions, avg_slopes
from .tidystats.stats import p_adjust as adjust_p_values

lib_base = importr("base")
lib_stats = importr("stats")

# Column names explore(how="ame") refuses when the model's formula uses them, as
# do names starting with "contrast". marginaleffects reserves these names or
# mistakes them for its own variables or arguments: it refuses some, such as its
# results' column names, returns wrong numbers without an error for others, such
# as rowid, and for the rest fails with an error that does not name the column.
# The wrappers in tidystats/marginaleffects.py point here.
RESERVED_NAMES = [
    "group",
    "term",
    "contrast",
    "estimate",
    "by",
    "statistic",
    "std.error",
    "conf.low",
    "conf.high",
    "p.value",
    "p.value.nonsup",
    "p.value.noninf",
    "type",
    "model",
    "unique",
    "idx",
    "DT1",
    "rowid_dedup",
    "df",
    "rowid",
    "predicted",
    "tmp_idx",
    "newdata",
    "marginaleffects_internal",
]


@dataclass(frozen=True)
class Term:
    """One variable of a formula, with what was asked of it.

    Attributes:
        name (str): column name
        values (list | None): values to hold it at, e.g. ``x[20, 50]`` or ``g[A, B]``
        method (str | None): name of an R contrast method, e.g. ``"pairwise"`` for ``pairwise(g)``
        contrast (ast.expr | None): the arithmetic in ``g[A - B]``
    """

    name: str
    values: list | None = None
    method: str | None = None
    contrast: ast.expr | None = None

    def weights(self, levels: list) -> np.ndarray:
        """The contrast as one number per level, e.g. ``A - B`` with levels A, B, C is ``[1, -1, 0]``.

        Each level stands for a vector with a 1 in its own position, so the weights are the result of the contrast's arithmetic. A bare number that is added or subtracted is a level, e.g. ``1`` and ``0`` in ``am[1 - 0]``; a number that multiplies or divides is a weight, e.g. ``2`` in ``(4 + 6)/2``.
        """
        level_names = [_level_text(level) for level in levels]
        unit_vectors = dict(zip(level_names, np.eye(len(levels))))
        error = ValueError(
            f"Cannot read {self.name}[{ast.unparse(self.contrast)}]. Add and subtract "
            f"levels of {self.name} ({', '.join(level_names)}), and use numbers only to "
            "multiply or divide them. Put quotes around a level that is multiplied or "
            f'divided, e.g. {self.name}[2*"6" - "4"]'
        )

        def is_number(value):
            return np.ndim(value) == 0

        def evaluate(node, numbers_are_levels=True):
            if isinstance(node, ast.BinOp):
                # Numbers added or subtracted are levels; numbers that multiply or divide are weights
                adds = isinstance(node.op, (ast.Add, ast.Sub))
                left = evaluate(node.left, numbers_are_levels=adds)
                right = evaluate(node.right, numbers_are_levels=adds)
                same_kind = is_number(left) == is_number(right)
                if isinstance(node.op, ast.Add) and same_kind:
                    return left + right
                if isinstance(node.op, ast.Sub) and same_kind:
                    return left - right
                if isinstance(node.op, ast.Mult) and (
                    is_number(left) or is_number(right)
                ):
                    return left * right
                if isinstance(node.op, ast.Div) and is_number(right) and right != 0:
                    return left / right
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -evaluate(node.operand, numbers_are_levels)
            elif isinstance(node, (ast.Name, ast.Constant)):
                value = _literal(node)
                numeric = isinstance(value, (int, float)) and not isinstance(
                    value, bool
                )
                if numeric and not numbers_are_levels:
                    return value
                level = _level_text(value)
                _check_level(self.name, level, level_names)
                return unit_vectors[level]
            raise error

        weights = evaluate(self.contrast)
        if is_number(weights):
            raise error
        return weights

    @property
    def label(self) -> str:
        """The contrast as text for the table, e.g. ``African American - Asian``: evenly spaced and without quotes"""

        class RemoveQuotes(ast.NodeTransformer):
            def visit_Constant(self, node):
                return ast.Name(node.value) if isinstance(node.value, str) else node

        return ast.unparse(RemoveQuotes().visit(copy.deepcopy(self.contrast)))


def parse_explore(
    formula: str, levels: dict[str, list], factors: set[str]
) -> tuple[Term, list[Term]]:
    """Read a formula such as ``"Student[Yes - No] ~ Income[20, 50]"``.

    Args:
        formula (str): what to estimate, optionally followed by ``~`` and conditions joined with ``+``
        levels (dict): each predictor's values in R's reference grid, from ``grid_levels()``
        factors (set): names of the predictors that are factors; the others are continuous

    Returns:
        tuple: the term left of ``~`` and a list of the terms right of it

    Raises:
        ValueError: if the formula cannot be read, or names a predictor or level the model does not have
    """
    left, tilde, right = formula.partition("~")
    target = _read_term(_parse(left, formula), formula, levels, factors)
    conditions = []
    if tilde:
        conditions = [
            _read_term(node, formula, levels, factors)
            for node in _split_sum(_parse(right, formula))
        ]

    for condition in conditions:
        if condition.method:
            raise ValueError(
                f"{condition.method}() can only go left of ~ in {formula!r}. To compare "
                f"levels right of it, write them out, e.g. {condition.name}[A - B]"
            )
        if condition.contrast and target.method:
            raise ValueError(
                f"{target.method}() cannot be combined with a contrast right of ~ in "
                f"{formula!r}. Write out the contrast left of ~, e.g. {target.name}[A - B]"
            )

    names = [condition.name for condition in conditions]
    # The slope of x at chosen values of x, "x ~ x[20, 50]", is the only repeat that makes sense
    if not is_slope(target, factors):
        names.append(target.name)
    repeated = {name for name in names if names.count(name) > 1}
    if repeated:
        raise ValueError(
            f"{', '.join(sorted(repeated))} can only be used once in {formula!r}"
        )
    return target, conditions


def is_slope(target: Term, factors: set[str]) -> bool:
    """Whether a formula asks for a slope: its target is continuous and has no values"""
    return target.name not in factors and target.values is None


def _arrange(target, conditions, levels, factors):
    """Split a formula's variables into those to compare and those to repeat the comparison within, as in emmeans' ``~ specs | by``.

    Returns:
        tuple: the terms in ``specs``, the terms in ``by``, and the contrasts between the combinations of ``specs``: None, the name of an R method, or a dict of one label and its weights
    """
    # A slope is estimated within its conditions, so its own variable is in neither list
    terms = conditions if is_slope(target, factors) else [target, *conditions]
    compared = [term for term in terms if term.contrast]

    if target.method:
        specs, contrasts = [target], target.method
    elif compared:
        specs = compared
        # One weight per combination of levels; R varies the first variable fastest
        weights = np.ones(1)
        for term in compared:
            weights = np.kron(term.weights(levels[term.name]), weights)
        contrasts = {", ".join(term.label for term in compared): weights}
    elif is_slope(target, factors):
        specs, contrasts = conditions, None
    else:
        specs, contrasts = [target], None

    return specs, [term for term in terms if term not in specs], contrasts


def explore_mem(model, target, conditions, levels, factors, type, p_adjust, **kwargs):
    """Answer a formula with estimates for a typical case, from ``tidystats.emmeans()`` or ``tidystats.emtrends()``.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model
        target (Term): what to estimate
        conditions (list): terms right of ``~``
        levels (dict): each predictor's values in R's reference grid, from ``grid_levels()``
        factors (set): names of the predictors that are factors
        type (str): 'response' or 'link'
        p_adjust (str): emmeans' ``adjust``, or 'auto' for its default
        **kwargs: passed to emmeans, e.g. ``weights`` or how to compute degrees of freedom

    Returns:
        DataFrame: table of means, slopes or contrasts
    """
    slope = is_slope(target, factors)
    specs, by, contrasts = _arrange(target, conditions, levels, factors)
    specs = [term.name for term in specs]
    at = {
        term.name: term.values
        for term in [target, *conditions]
        if term.values is not None
    }
    if by:
        kwargs["by"] = [term.name for term in by]
    if isinstance(contrasts, str):
        contrasts = _r_contrast_method(contrasts)  # e.g. trt_vs_ctrl is R's trt.vs.ctrl
    if contrasts is not None:
        kwargs["contrasts"] = contrasts
    if at:
        kwargs["at"] = at
    if p_adjust != "auto":
        kwargs["adjust"] = p_adjust
    # Intervals always; tests for slopes and contrasts
    kwargs["infer"] = np.array([True, slope or contrasts is not None])

    if not slope:
        return emmeans(model, specs, type=type, **kwargs)

    if type == "response" and has_transformation(model):
        kwargs["regrid"] = "response"
    # "1" is R's ~1: one row, with a constant column named 1
    slopes = emtrends(model, var=target.name, specs=specs or "1", **kwargs)
    return slopes if specs else slopes.drop("1")


# The methods R's p.adjust() can apply to finished p-values: holm, hochberg, hommel,
# bonferroni, BH, BY, fdr and none
P_ADJUST_METHODS = list(lib_base.get("p.adjust.methods"))


def explore_ame(model, target, conditions, levels, factors, type, p_adjust, has_link):
    """Answer a formula with estimates averaged over the rows of the data, from ``tidystats.avg_predictions()`` or ``tidystats.avg_slopes()``.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model
        target (Term): what to estimate
        conditions (list): terms right of ``~``
        levels (dict): each predictor's values in R's reference grid, from ``grid_levels()``
        factors (set): names of the predictors that are factors
        type (str): 'response' or 'link'; the same for models without a link
        p_adjust (str): 'auto' for no adjustment, a method of `stats::p.adjust() <https://www.rdocumentation.org/packages/stats/topics/p.adjust>`_ (``P_ADJUST_METHODS``), or 'bonf', emmeans' name for 'bonferroni'
        has_link (bool): whether the model is a ``glm`` or ``glmer``

    Returns:
        DataFrame: table of means, slopes or contrasts with emmeans' column names, row order and predictor column types: an ``Enum`` of the levels asked for when they are text, numbers for a factor made in the formula such as ``factor(cyl)``

    Raises:
        ValueError: if ``p_adjust`` is not one of these, or the formula uses a column in ``RESERVED_NAMES``
    """
    if p_adjust == "bonf":
        p_adjust = "bonferroni"
    if p_adjust not in ("auto", *P_ADJUST_METHODS):
        raise ValueError(
            f"p_adjust={p_adjust!r} is not available with average marginal effects; use "
            f'one of {", ".join(["auto", "bonf", *P_ADJUST_METHODS])}, or how="mem"'
        )
    variables = list(lib_base.all_vars(lib_stats.formula(model)))
    reserved = [
        name
        for name in variables
        if name in RESERVED_NAMES or name.startswith("contrast")
    ]
    if reserved:
        raise ValueError(
            "Average marginal effects are not available when the formula uses a column "
            f"named {' or '.join(repr(name) for name in reserved)}, a name R's "
            'marginaleffects reserves. Use how="mem", or rename the column and fit the '
            "model again"
        )
    slope = is_slope(target, factors)
    specs, by, contrasts = _arrange(target, conditions, levels, factors)
    if isinstance(contrasts, str):
        level_names = [_level_text(level) for level in levels[target.name]]
        contrasts = contrast_coefs(contrasts, level_names)

    # Every variable gets explicit values: the ones asked for, or those in R's grid
    values = {
        term.name: levels[term.name] if term.values is None else term.values
        for term in [*specs, *by]
    }
    # marginaleffects calls the only scale of a model without a link "response"
    options = {"type": type if has_link else "response"}
    if values:
        options["by"] = list(values)

    def average(**kwargs):
        if not slope:
            return avg_predictions(model, variables=values, **options, **kwargs)
        if values:
            kwargs["counterfactual"] = values
        return avg_slopes(model, target.name, **options, **kwargs)

    if contrasts is None:
        if not slope and options["type"] == "response" and has_link:
            options["link_intervals"] = True
        estimates = average()
        estimates = estimates[_emmeans_row_order(estimates, values)]
        labels, n_groups = estimates.select(_table_columns(values)), 1
    else:
        # The weights have to follow marginaleffects' row order, so get the rows first
        rows = average(vcov=False)
        order = _emmeans_row_order(rows, values)
        weights = np.column_stack(list(contrasts.values()))
        n_combinations, n_contrasts = weights.shape
        n_groups = len(order) // n_combinations
        hypothesis = np.zeros((len(order), n_contrasts * n_groups))
        # The same contrasts within each group
        hypothesis[order] = np.kron(np.eye(n_groups), weights)
        estimates = average(hypothesis=hypothesis)
        labels = DataFrame({"contrast": list(contrasts) * n_groups})
        if by:
            groups = rows[order][::n_combinations].select(
                _table_columns(term.name for term in by)
            )
            repeats = np.repeat(np.arange(n_groups), n_contrasts)
            labels = labels.hstack(groups[repeats])

    if contrasts is not None:
        estimate_name = "estimate"
    elif slope:
        estimate_name = f"{_python_column_name(target.name)}_trend"
    else:
        estimate_name = _mean_name(model, type, has_link)
    if "df" not in estimates.columns:
        estimates = estimates.with_columns(df=lit(float("inf")))  # z tests
    columns = {
        "estimate": estimate_name,
        "std_error": "SE",
        "df": "df",
        "conf_low": "asymp_LCL",
        "conf_high": "asymp_UCL",
    }
    if slope or contrasts is not None:
        columns |= {"statistic": "z_ratio", "p_value": "p_value"}
        if p_adjust != "auto":
            adjusted = [
                adjust_p_values(p_values, p_adjust)
                for p_values in np.split(estimates["p_value"].to_numpy(), n_groups)
            ]
            estimates = estimates.with_columns(p_value=np.concatenate(adjusted))
    estimates = estimates.select(list(columns)).rename(columns)
    if not values:
        return estimates
    return _emmeans_column_types(labels, values).hstack(estimates)


def _table_columns(names):
    """The columns of a table from R for the predictors ``names``: the bridge writes ``a.b`` as ``a_b``"""
    return [_python_column_name(name) for name in names]


def _emmeans_column_types(labels, values):
    """``labels`` with each predictor column in the type emmeans' table gives it.

    Levels that are text are an ``Enum`` of the levels asked for, in that order. The
    levels of a factor made in the formula, e.g. ``factor(cyl)``, are numbers.
    """
    for name, levels in values.items():
        column = _python_column_name(name)
        if column not in labels.columns:
            continue
        if all(isinstance(level, str) for level in levels):
            dtype = Enum(list(levels))
        elif labels[column].dtype.is_numeric():
            continue
        else:
            dtype = Series(levels).dtype
        if labels[column].dtype == dtype:
            continue
        labels = labels.with_columns(col(column).cast(String).cast(dtype))
    return labels


def _emmeans_row_order(rows, values):
    """Positions of ``rows`` in the order emmeans lists them: values as requested, first variable fastest"""
    if not values:
        return [0]
    position = {
        tuple(_level_text(value) for value in row): i
        for i, row in enumerate(rows.select(_table_columns(values)).iter_rows())
    }
    # product() varies the last variable fastest, so reverse on the way in and out
    combinations = product(*reversed(values.values()))
    return [
        position[tuple(_level_text(value) for value in reversed(combination))]
        for combination in combinations
    ]


def _mean_name(model, type, has_link):
    """emmeans' column name for means on this scale, e.g. ``prob`` for a logistic model"""
    if type == "link" or not has_link:
        return "emmean"
    columns = ref_grid(model, type="response").columns
    name = columns[columns.index("SE") - 1]
    return "emmean" if name == "prediction" else name


# Python's reserved words, which can be column or level names, e.g. class
PYTHON_KEYWORDS = "|".join(sorted(set(keyword.kwlist) - {"True", "False", "None"}))
PLACEHOLDER = "_reserved_word_"
# A name with a dot in it: starts with a letter that is not part of a number, e.g. the e of 1.5e3
DOTTED_NAME = re.compile(r"(?<![\w.])[A-Za-z][\w.]*\.[\w.]*")
DOT_PLACEHOLDER = "_r_dot_"


def _parse(side: str, formula: str) -> ast.expr:
    """One side of the formula as a Python expression.

    Python cannot parse its reserved words as names, nor R names with a dot such as
    ``Sepal.Length`` or ``x.1``. Outside quotes, each dot in a name is swapped for a
    placeholder and each reserved word gets a prefix before parsing; both are undone in
    the names afterwards.
    """
    pieces = re.split(r"""("[^"]*"|'[^']*')""", side.strip())
    for i in range(0, len(pieces), 2):  # the pieces outside quotes
        pieces[i] = DOTTED_NAME.sub(
            lambda name: name.group().replace(".", DOT_PLACEHOLDER), pieces[i]
        )
        pieces[i] = re.sub(rf"\b({PYTHON_KEYWORDS})\b", rf"{PLACEHOLDER}\1", pieces[i])
    try:
        expression = ast.parse("".join(pieces), mode="eval").body
    except SyntaxError:
        raise ValueError(
            f"Cannot read {formula!r}. Check its brackets, and put quotes around level "
            'names that are not a single word, e.g. g["Level 1" - B]. Column names '
            "cannot contain spaces or backticks: rename such a column in the data, "
            "e.g. with .rename({'my var': 'my_var'}), and fit the model again"
        ) from None
    for node in ast.walk(expression):
        if isinstance(node, ast.Name):
            node.id = node.id.removeprefix(PLACEHOLDER).replace(DOT_PLACEHOLDER, ".")
    return expression


def _split_sum(node: ast.expr) -> list[ast.expr]:
    """The terms of ``a + b + c``"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_split_sum(node.left), node.right]
    return [node]


def _read_term(node, formula, levels, factors) -> Term:
    """Turn ``x``, ``x[...]`` or ``method(x)`` into a checked ``Term``"""
    match node:
        case ast.Name(id=name):
            _check_predictor(name, levels)
            return Term(name)
        case ast.Call(func=ast.Name(id=method), args=[ast.Name(id=name)], keywords=[]):
            _check_predictor(name, levels)
            try:
                _r_contrast_method(method)
            except ValueError:
                raise ValueError(
                    f"emmeans has no contrast method named {method!r} in {formula!r}. "
                    f"Name a predictor by its column, e.g. {name} for {ast.unparse(node)} "
                    "in the model's formula"
                ) from None
            if name not in factors:
                raise ValueError(
                    f"{method}() compares the levels of a factor, but {name} is "
                    f"continuous. Use the column name alone for its slope: {name}"
                )
            return Term(name, method=method)
        case ast.Call(
            func=ast.Name(id=method),
            args=[ast.Call(args=[ast.Name(id=name), *_]) as inner],
            keywords=[],
        ):
            raise ValueError(
                f"Name a predictor by its column in {formula!r}, e.g. {name} for "
                f"{ast.unparse(inner)} in the model's formula: {method}({name})"
            )
        case ast.Subscript(
            value=ast.Call(args=[ast.Name(id=name), *_]) as inner, slice=inside
        ):
            # ast writes x[4, 6] as x[(4, 6)]
            brackets = ast.unparse(inside)
            if isinstance(inside, ast.Tuple):
                brackets = brackets[1:-1]
            raise ValueError(
                f"Name a predictor by its column in {formula!r}, e.g. {name} for "
                f"{ast.unparse(inner)} in the model's formula: {name}[{brackets}]"
            )
        case ast.Subscript(value=ast.Name(id=name), slice=inside):
            _check_predictor(name, levels)
            if isinstance(inside, ast.BinOp):
                return _read_contrast(name, inside, levels, factors)
            return _read_values(name, inside, levels, factors)
        case ast.BinOp(op=ast.Add()):
            raise ValueError(
                f"Only one variable can go left of ~ in {formula!r}. Put the others "
                'right of it, e.g. "x ~ g"'
            )
    raise ValueError(
        f"Cannot read {ast.unparse(node)!r} in {formula!r}. Use a predictor (x), values "
        "(x[20, 50]), a contrast (g[A - B]) or a contrast method (pairwise(g))"
    )


def _read_contrast(name, inside, levels, factors) -> Term:
    if name not in factors:
        raise ValueError(
            f"{name} is continuous, so {name}[{ast.unparse(inside)}] has no levels to "
            f"compare. Use {name} for its slope, or {name}[20, 40] for means at two values"
        )
    term = Term(name, contrast=inside)
    term.weights(levels[name])  # raises if a level or the arithmetic is wrong
    return term


def _read_values(name, inside, levels, factors) -> Term:
    elements = inside.elts if isinstance(inside, ast.Tuple) else [inside]
    try:
        values = [_literal(element) for element in elements]
    except ValueError:
        raise ValueError(
            f"Cannot read {name}[{ast.unparse(inside)}]. Use values separated by commas "
            "or one contrast, e.g. g[A, B] or g[A - B]"
        ) from None

    if name in factors:
        # The grid's own values: R wants the number 6, not "6", for factor(cyl)
        grid_values = {_level_text(level): level for level in levels[name]}
        for value in values:
            _check_level(name, _level_text(value), grid_values)
        return Term(name, values=[grid_values[_level_text(value)] for value in values])

    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{name} is continuous, so its values must be numbers, not {value!r}"
            )
    return Term(name, values=values)


def _literal(node: ast.expr):
    """The value of a number, string or ``True``; a bare name is its own text"""
    return node.id if isinstance(node, ast.Name) else ast.literal_eval(node)


def _level_text(value) -> str:
    """A level as R writes it: ``4.0`` is ``"4"`` and ``True`` is ``"TRUE"``"""
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _check_predictor(name, levels):
    if name not in levels:
        raise ValueError(
            f"{name!r} is not a predictor in the model's fixed effects. Its predictors "
            f"are: {', '.join(levels)}"
        )


def _check_level(name, level, known_levels):
    if level not in known_levels:
        raise ValueError(
            f"{name} has no level {level!r}. Its levels are: {', '.join(known_levels)}"
        )
