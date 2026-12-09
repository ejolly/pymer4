import polars as pl
import rpy2.robjects as ro
from polars import col
from pytest import fixture
from pymer4 import load_dataset
from pymer4.tidystats.bridge import R2numpy, R2polars, polars2R


@fixture(scope="module")
def sample_data():
    return load_dataset("sample_data")


@fixture(scope="module")
def sleep():
    return load_dataset("sleep")


@fixture(scope="module")
def sleep_g(sleep):
    """sleep data with a string column ``g``: ``["a", "b", "c"][Days % 3]``"""
    return sleep.with_columns(
        g=(col("Days") % 3).replace_strict([0, 1, 2], ["a", "b", "c"])
    )


@fixture(scope="module")
def credit():
    return load_dataset("credit")


@fixture(scope="module")
def titanic():
    return load_dataset("titanic")


@fixture(scope="module")
def poker():
    return load_dataset("poker")


@fixture(scope="module")
def chickweight():
    return load_dataset("chickweight")


@fixture(scope="module")
def mtcars():
    return load_dataset("mtcars")


@fixture(scope="module")
def penguins():
    return load_dataset("penguins")


@fixture(scope="module")
def cake():
    return load_dataset("cake")


@fixture
def sleep_missing(sleep):
    """sleep data with a few missing outcome and predictor values:
    ``Reaction`` null in rows 0, 5 and 50, ``Days`` null in row 100"""
    return (
        sleep.with_row_index("row")
        .with_columns(
            Reaction=pl.when(col("row").is_in([0, 5, 50]))
            .then(None)
            .otherwise(col("Reaction")),
            Days=pl.when(col("row").is_in([100])).then(None).otherwise(col("Days")),
        )
        .drop("row")
    )


@fixture(scope="session")
def r_table():
    """Run R code on polars frames and return its result as a polars frame.

    Each call runs in a fresh R environment, so nothing carries over between
    calls. Each keyword frame is assigned to an R variable of that name, then
    ``code`` is evaluated. A data.frame result is converted with ``R2polars``;
    a numeric vector becomes a one-column frame ``value``.
    """

    def run(code: str, **frames: pl.DataFrame) -> pl.DataFrame:
        env = ro.r("new.env()")
        for name, frame in frames.items():
            env[name] = polars2R(frame)
        result = ro.r["eval"](ro.r["parse"](text=code), env)
        if isinstance(result, ro.vectors.DataFrame):
            return R2polars(result)
        return pl.DataFrame({"value": R2numpy(result)})

    return run
