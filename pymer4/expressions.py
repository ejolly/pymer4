"""polars expressions for columns computed once, before a model is fit, e.g. ``df.with_columns(rank("x"))``.

Transforms a model should apply belong in its formula: ``center()``, ``standardize()``,
``normalize()`` and ``rescale()`` from R's datawizard, which R applies again, with the
training values, to new data. Use these expressions for what R would recompute on new
data instead, such as ranks and centering within groups (``center("x").over("g")``).
"""

from polars import Expr, col

__all__ = ["rank", "center", "scale", "zscore", "logit2odds", "logit2prob"]


def rank(expr: Expr | str, method="average", descending=False) -> Expr:
    """Rank the values in the expression

    Args:
        expr (Expr | str): The expression to rank
        method (str, optional): The method to use for ranking. Defaults to "average".
        descending (bool, optional): Whether to rank in descending order. Defaults to False.

    Returns:
        Expr: polars expression of ranks
    """
    if isinstance(expr, str):
        expr = col(expr)
    return expr.rank(method, descending=descending)


def center(expr: Expr | str) -> Expr:
    """Mean center the values in the expression

    Args:
        expr (Expr | str): The expression to center

    Returns:
        Expr: polars expression of mean-centered values
    """
    if isinstance(expr, str):
        expr = col(expr)
    return expr - expr.mean()


def scale(expr: Expr | str) -> Expr:
    """Divide the values in the expression by their sample standard deviation, without centering them, ignoring nulls.

    In R this is ``x / sd(x, na.rm = TRUE)``, or ``scale(x, center = FALSE, scale = sd(x, na.rm = TRUE))``.
    R's ``scale(x, center = FALSE)`` differs: it divides by the root mean square,
    ``sqrt(sum(x^2) / (n - 1))``, which equals the standard deviation only when the
    mean is 0. R's ``scale(x)`` also centers; use :func:`zscore` for that.

    Args:
        expr (Expr | str): The expression to scale

    Returns:
        Expr: polars expression of scaled values
    """
    if isinstance(expr, str):
        expr = col(expr)
    return expr / expr.std()


def zscore(expr: Expr | str) -> Expr:
    """Z-score the values in the expression: subtract the mean and divide by the sample standard deviation, ignoring nulls, as R's ``scale(x)`` does

    Args:
        expr (Expr | str): The expression to z-score

    Returns:
        Expr: polars expression of z-scores
    """
    if isinstance(expr, str):
        expr = col(expr)
    return (expr - expr.mean()) / expr.std()


def logit2odds(expr: Expr | str) -> Expr:
    """Convert logits (log-odds) to odds

    Args:
        expr (Expr | str): The expression to convert

    Returns:
        Expr: polars expression of odds
    """
    if isinstance(expr, str):
        expr = col(expr)
    return expr.exp()


def logit2prob(expr: Expr | str) -> Expr:
    """Convert logits to probabilities

    Args:
        expr (Expr | str): The expression to convert

    Returns:
        Expr: polars expression of probabilities
    """
    if isinstance(expr, str):
        expr = col(expr)
    # exp(x) / (1 + exp(x)) is inf / inf, NaN, for large logits
    return (1 / (1 + (-expr).exp())).name.keep()
