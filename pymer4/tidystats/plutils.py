from polars import col, Enum, String, concat, Float64, Int64, DataFrame
import polars as pl
import numpy as np
from string import ascii_uppercase
from itertools import product

__all__ = [
    "expand_grid",
    "join_on_common_cols",
    "make_factors",
    "unmake_factors",
    "RandomExpr",
]


def expand_grid(*args, column_names=None):
    """Expand a list of lists into a dataframe of all combinations

    Args:
        *args (list): values of each column
        column_names (list[str]): name of each column, in the same order as ``args``

    Returns:
        DataFrame: one row per combination of values

    Raises:
        ValueError: if ``column_names`` is not provided
    """
    if column_names is None:
        raise ValueError("column_names must be provided")
    return DataFrame(list(product(*args)), schema=column_names)


def get_str_numeric_type(x):
    """Get the type of a string that represents a number

    Args:
        x (str): The string to check

    Returns:
        type: The type of the string
    """
    if "." in x:
        try:
            float(x)
            return float
        except ValueError:
            return str
    else:
        try:
            int(x)
            return int
        except ValueError:
            return str


def join_on_common_cols(df1, df2):
    """Combine two polars DataFrames side by side, keeping ``df1``'s version of any columns they share. Both must have the same rows in the same order.

    Args:
        df1 (DataFrame): left DataFrame; its shared columns are kept
        df2 (DataFrame): right DataFrame; its shared columns are dropped

    Returns:
        DataFrame: the combined DataFrame

    Raises:
        ValueError: if the DataFrames have different numbers of rows
    """
    if df1.height != df2.height:
        raise ValueError(
            f"Can't combine DataFrames with different numbers of rows ({df1.height} and {df2.height})"
        )
    common_cols = list(set(df1.columns).intersection(set(df2.columns)))
    result_df = concat([df1, df2.drop(common_cols)], how="horizontal")
    return result_df


def make_factors(
    df, factors_and_levels: str | dict | list, return_factor_dict: bool = False
):
    """Convert specified polars columns to categorical types 'enums' which are correctly converted to R factors

    Args:
        df (DataFrame): The DataFrame to convert
        factors_and_levels (str | dict | list): The column(s) to convert to factors and their levels
        return_factor_dict (bool, optional): Whether to return the factor dictionary. Defaults to False.

    Returns:
        DataFrame: The DataFrame with the specified columns converted to factors; with ``return_factor_dict=True``, a tuple of the DataFrame and a dict mapping each factor to its levels
    """

    if isinstance(factors_and_levels, str):
        factors_and_levels = [factors_and_levels]

    if isinstance(factors_and_levels, list):
        factors_and_levels = {
            factor: df[factor].drop_nulls().unique().cast(String).sort().to_list()
            for factor in factors_and_levels
        }

    compound_expression = []
    for factor, levels in factors_and_levels.items():
        expression = col(factor).cast(String).cast(Enum(levels))
        compound_expression.append(expression)
    if return_factor_dict:
        return df.with_columns(*compound_expression), factors_and_levels
    else:
        return df.with_columns(*compound_expression)


def unmake_factors(df, factors: dict | None):
    """Convert specified polars columns from categorical types 'enums' back to float, integer, or string types, inferred from their levels

    Args:
        df (DataFrame): The DataFrame to convert
        factors (dict | None): The factor dictionary to use for conversion; if None, ``df`` is returned unchanged

    Returns:
        DataFrame: The DataFrame with the specified columns converted from factors to their original types
    """
    if factors is None:
        return df

    # Infer original types from factor dict. Enums must be cast to strings before
    # numbers because polars doesn't allow casting Enums directly to numeric types
    compound_expression = []
    for factor, levels in factors.items():
        as_string = col(factor).cast(String)
        if get_str_numeric_type(levels[0]) is float:
            compound_expression.append(as_string.cast(Float64))
        elif get_str_numeric_type(levels[0]) is int:
            compound_expression.append(as_string.cast(Int64))
        else:
            compound_expression.append(as_string)
    return df.with_columns(*compound_expression)


@pl.api.register_expr_namespace("random")
class RandomExpr:
    """Polars expression namespace for random number generation accessilble as ``.random.*`` as part of a polars expression.

    Examples:
        >>> import polars as pl
        >>> import numpy as np
        >>> np.random.seed(0)
        >>>
        >>> # Create a DataFrame with random numbers from different distributions
        >>> example = pl.DataFrame().with_columns(
        >>>     # Normal distribution
        >>>     pl.col('*').random.norm(1000, .5, .1).alias('x'),
        >>>
        >>>     # Binomial distribution
        >>>     pl.col('*').random.binom(1000, 1, .5).alias('y'),
        >>>
        >>>     # Random selection from a group of 3
        >>>     pl.col('*').random.group(1000, 3).alias('group'),
        >>>
        >>>     # Repeated value
        >>>     pl.repeat('site_1', 1000).alias('dataset')
        >>> )
        >>> example.head()

    Args:
        expr (Expr): the polars expression the namespace is accessed from; registered by polars, not used to generate values

    """

    def __init__(self, expr: pl.Expr) -> None:
        self._expr = expr

    def norm(self, n: int, mean: float = 0, std: float = 1):
        """Generate random numbers from a normal distribution

        Args:
            n (int): number of draws
            mean (float, optional): mean. Defaults to 0.
            std (float, optional): standard deviation. Defaults to 1.

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        return pl.lit(np.random.normal(mean, std, n))

    def binom(self, n: int, size: int, prob: float):
        """Generate random numbers from a binomial distribution

        Args:
            n (int): number of draws
            size (int): number of trials per draw
            prob (float): probability of success per trial

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        return pl.lit(np.random.binomial(size, prob, n))

    def uniform(self, n: int, min: float = 0, max: float = 1):
        """Generate random numbers from a uniform distribution

        Args:
            n (int): number of draws
            min (float, optional): lower bound. Defaults to 0.
            max (float, optional): upper bound. Defaults to 1.

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        return pl.lit(np.random.uniform(min, max, n))

    def group(self, n: int, ngroups: int, replace: bool = True):
        """Generate random group labels ("A", "B", ...) drawn with equal probability

        Args:
            n (int): number of draws
            ngroups (int): number of groups (at most 26)
            replace (bool, optional): draw with replacement. Defaults to True.

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        g = list(ascii_uppercase[:ngroups])
        return pl.lit(np.random.choice(g, n, replace=replace))

    def poisson(self, n: int, lamb: float):
        """Generate random numbers from a Poisson distribution

        Args:
            n (int): number of draws
            lamb (float): expected rate (lambda)

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        return pl.lit(np.random.poisson(lamb, n))

    def beta(self, n: int, _alpha: float, _beta: float):
        """Generate random numbers from a beta distribution

        Args:
            n (int): number of draws
            _alpha (float): alpha shape parameter
            _beta (float): beta shape parameter

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        return pl.lit(np.random.beta(_alpha, _beta, n))

    def gamma(self, n: int, shape: float, scale: float = 1):
        """Generate random numbers from a gamma distribution

        Args:
            n (int): number of draws
            shape (float): shape parameter
            scale (float, optional): scale parameter. Defaults to 1.

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        return pl.lit(np.random.gamma(shape, scale, n))

    def chisq(self, n: int, df: float):
        """Generate random numbers from a chi-squared distribution

        Args:
            n (int): number of draws
            df (float): degrees of freedom

        Returns:
            Expr: literal expression holding the ``n`` draws
        """
        return pl.lit(np.random.chisquare(df, n))
