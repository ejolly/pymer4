import numpy as np
import polars as pl
import pytest
import rpy2.robjects as ro
from polars import col
from polars.testing import assert_series_equal
from pymer4.models import lm, glm, lmer, glmer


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

    # Refitting replaces augmented columns instead of keeping stale ones
    model.set_factors("Days")
    model.fit()
    assert model.data.columns.count(".resid") == 1


def test_methods_with_missing_data(sleep_missing):
    """Downstream methods work on models fit to data with missing values."""
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep_missing)
    model.fit()

    # Simulations have one row per row used to fit the model
    n_used = sleep_missing.height - len(missing_rows(sleep_missing))
    assert model.simulate(2).shape == (n_used, 2)
    assert isinstance(model.emtrends("Days"), pl.DataFrame)

    model.fit(conf_method="boot", nboot=20, parallel="no", ncpus=1)
    assert model.result_boots.shape[0] == 20

    ols = lm("Reaction ~ Days", data=sleep_missing)
    ols.fit(conf_method="boot", nboot=20)
    assert ols.result_boots.shape[0] == 20


@pytest.mark.parametrize(
    "model_class, formula, kwargs, r_call, r_fitted, r_resid",
    [
        (
            lm,
            "Reaction ~ Days",
            {},
            "lm(Reaction ~ Days, d, subset = keep)",
            "fitted(m)",
            "residuals(m)",
        ),
        (
            glm,
            "Reaction ~ Days",
            {"family": "gamma", "link": "log"},
            'glm(Reaction ~ Days, Gamma(link = "log"), d, subset = keep)',
            'predict(m, type = "link")',
            'residuals(m, type = "deviance")',
        ),
        (
            lmer,
            "Reaction ~ Days + (1 | Subject)",
            {},
            "lmerTest::lmer(Reaction ~ Days + (1 | Subject), d, subset = keep)",
            "fitted(m)",
            "residuals(m)",
        ),
        (
            glmer,
            "Reaction ~ Days + (1 | Subject)",
            {"family": "gamma", "link": "log"},
            'lme4::glmer(Reaction ~ Days + (1 | Subject), d, Gamma(link = "log"), subset = keep)',
            'predict(m, type = "link")',
            'residuals(m, type = "deviance")',
        ),
    ],
    ids=["lm", "glm", "lmer", "glmer"],
)
def test_subset_augmented_columns_match_r(
    sleep_missing, r_table, model_class, formula, kwargs, r_call, r_fitted, r_resid
):
    data = sleep_missing.with_columns(keep=(col("Days") != 3).fill_null(True))
    model = model_class(formula, data=data, subset=data["keep"].to_numpy(), **kwargs)
    model.fit(verbose=False)
    # R names each fitted value after its row of d: 0, 1, ...
    expected = r_table(
        f"""m <- {r_call}
        data.frame(row = as.integer(names(fitted(m))), fitted = {r_fitted}, resid = {r_resid})""",
        d=data,
    )
    rows = model.data.with_row_index("row")
    used = rows.join(expected, on="row", how="semi", maintain_order="left")
    np.testing.assert_allclose(used[".fitted"], expected["fitted"])
    np.testing.assert_allclose(used[".resid"], expected["resid"])
    unused = rows.join(expected, on="row", how="anti")
    assert unused[".fitted"].is_null().all()
    assert unused[".resid"].is_null().all()


@pytest.mark.parametrize(
    "model_class, formula, kwargs, r_call, r_fitted",
    [
        (
            lm,
            "Reaction ~ Days",
            {},
            "lm(Reaction ~ Days, d, na.action = na.exclude)",
            "fitted(m)",
        ),
        (
            glm,
            "Reaction ~ Days",
            {"family": "gamma", "link": "log"},
            'glm(Reaction ~ Days, Gamma(link = "log"), d, na.action = na.exclude)',
            'predict(m, type = "link")',
        ),
        (
            lmer,
            "Reaction ~ Days + (1 | Subject)",
            {},
            "lmerTest::lmer(Reaction ~ Days + (1 | Subject), d, na.action = na.exclude)",
            "fitted(m)",
        ),
        (
            glmer,
            "Reaction ~ Days + (1 | Subject)",
            {"family": "gamma", "link": "log"},
            'lme4::glmer(Reaction ~ Days + (1 | Subject), d, Gamma(link = "log"), na.action = na.exclude)',
            'predict(m, type = "link")',
        ),
    ],
    ids=["lm", "glm", "lmer", "glmer"],
)
def test_na_exclude_fitted_matches_r(
    sleep_missing, r_table, model_class, formula, kwargs, r_call, r_fitted
):
    # R's fitted values have NA in the rows it dropped, which become nulls
    model = model_class(
        formula, data=sleep_missing, **kwargs, **{"na.action": ro.r("na.exclude")}
    )
    model.fit(verbose=False)
    expected = r_table(
        f"m <- {r_call}; data.frame(fitted = {r_fitted})", d=sleep_missing
    )
    assert_series_equal(model.data[".fitted"], expected["fitted"], check_names=False)
