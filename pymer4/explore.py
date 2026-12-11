"""Reads the formulas of ``model.explore()`` and turns them into calls to R's emmeans.

Every formula is valid Python on each side of ``~``, so Python's own ``ast`` module
does the parsing.
"""

import ast
import copy
from dataclasses import dataclass

import numpy as np

from .tidystats.emmeans_lib import emmeans, emtrends, has_transformation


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

        Each level stands for a vector with a 1 in its own position, so the weights are the result of the contrast's arithmetic.
        """
        level_names = [_level_text(level) for level in levels]
        unit_vectors = dict(zip(level_names, np.eye(len(levels))))
        error = ValueError(
            f"Cannot read {self.name}[{ast.unparse(self.contrast)}]. Add and subtract "
            f"levels of {self.name} ({', '.join(level_names)}), and use numbers only to "
            "multiply or divide them. Put quotes around levels that are numbers, e.g. "
            f'{self.name}["6" - "4"]'
        )

        def is_number(value):
            return np.ndim(value) == 0

        def evaluate(node):
            if isinstance(node, ast.BinOp):
                left, right = evaluate(node.left), evaluate(node.right)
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
                return -evaluate(node.operand)
            elif isinstance(node, (ast.Name, ast.Constant)):
                value = _literal(node)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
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
        **kwargs: passed to emmeans, e.g. how to compute degrees of freedom

    Returns:
        DataFrame: table of means, slopes or contrasts
    """
    slope = is_slope(target, factors)
    # emtrends() takes the predictor whose slope it estimates separately
    grouping = conditions if slope else [target, *conditions]
    compared = [term for term in grouping if term.contrast]

    if target.method:
        specs, contrasts = [target.name], target.method
    elif compared:
        specs = [term.name for term in compared]
        # One weight per combination of levels; R varies the first variable fastest
        weights = np.ones(1)
        for term in compared:
            weights = np.kron(term.weights(levels[term.name]), weights)
        contrasts = {", ".join(term.label for term in compared): weights}
    elif slope:
        specs, contrasts = [term.name for term in conditions], None
    else:
        specs, contrasts = [target.name], None

    by = [term.name for term in grouping if term.name not in specs]
    at = {
        term.name: term.values
        for term in [target, *conditions]
        if term.values is not None
    }
    if by:
        kwargs["by"] = by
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


def _parse(side: str, formula: str) -> ast.expr:
    """One side of the formula as a Python expression"""
    try:
        return ast.parse(side.strip(), mode="eval").body
    except SyntaxError:
        raise ValueError(
            f"Cannot read {formula!r}. Check its brackets, and put quotes around level "
            'names that are not a single word, e.g. g["Level 1" - B]'
        ) from None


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
            if name not in factors:
                raise ValueError(
                    f"{method}() compares the levels of a factor, but {name} is "
                    f"continuous. Use the column name alone for its slope: {name}"
                )
            return Term(name, method=method)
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
