import numpy as np
import polars as pl
import pytest
from polars import col
from pymer4.models import lm, glm, lmer, glmer

# Rows with a missing outcome and a missing predictor
MISSING_OUTCOME_ROWS = [0, 5, 50]
MISSING_PREDICTOR_ROWS = [100]


@pytest.fixture
def sleep_missing(sleep):
    """sleep data with a few missing outcome and predictor values"""
    return (
        sleep.with_row_index("row")
        .with_columns(
            Reaction=pl.when(col("row").is_in(MISSING_OUTCOME_ROWS))
            .then(None)
            .otherwise(col("Reaction")),
            Days=pl.when(col("row").is_in(MISSING_PREDICTOR_ROWS))
            .then(None)
            .otherwise(col("Days")),
        )
        .drop("row")
    )


def missing_rows(data):
    """Row numbers where any model variable is missing"""
    return (
        data.with_row_index("row")
        .filter(col("Reaction").is_null() | col("Days").is_null())["row"]
        .to_list()
    )


@pytest.mark.parametrize(
    "model_class, formula, kwargs",
    [
        (lm, "Reaction ~ Days", {}),
        (glm, "Reaction ~ Days", {"family": "gaussian"}),
        (lmer, "Reaction ~ Days + (1 | Subject)", {}),
        (glmer, "Reaction ~ Days + (1 | Subject)", {"family": "gamma", "link": "log"}),
    ],
)
def test_augmented_columns_align_with_rows(sleep_missing, model_class, formula, kwargs):
    """Per-row results line up with the original rows when R drops rows with missing values."""
    model = model_class(formula, data=sleep_missing, **kwargs)
    model.fit()

    assert model.data.height == sleep_missing.height
    # Rows R dropped get nulls; every other row gets values
    for column in [".resid", ".fitted"]:
        null_rows = (
            model.data.with_row_index("row")
            .filter(col(column).is_null())["row"]
            .to_list()
        )
        assert null_rows == missing_rows(sleep_missing)

    # For gaussian models residuals are observed - fitted on every complete row
    if model.family in (None, "gaussian"):
        complete = model.data.drop_nulls(["Reaction", "Days"])
        assert np.allclose(
            complete[".resid"].to_numpy(),
            (complete["Reaction"] - complete[".fitted"]).to_numpy(),
        )

    # Refitting replaces augmented columns instead of keeping stale ones
    model.set_factors("Days")
    model.fit()
    assert model.data.columns.count(".resid") == 1
    if model.family in (None, "gaussian"):
        complete = model.data.drop_nulls(["Reaction", "Days"])
        assert np.allclose(
            complete[".resid"].to_numpy(),
            (complete["Reaction"] - complete[".fitted"]).to_numpy(),
        )


def test_methods_with_missing_data(sleep_missing):
    """Downstream methods work on models fit to data with missing values."""
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep_missing)
    model.fit()

    # Simulations have one row per row used to fit the model
    n_used = sleep_missing.height - len(missing_rows(sleep_missing))
    assert model.simulate(2).shape == (n_used, 2)
    assert isinstance(model.emmeans("Days"), pl.DataFrame)

    model.fit(conf_method="boot", nboot=20, parallel="no", ncpus=1)
    assert model.result_boots.shape[0] == 20

    ols = lm("Reaction ~ Days", data=sleep_missing)
    ols.fit(conf_method="boot", nboot=20)
    assert ols.result_boots.shape[0] == 20
