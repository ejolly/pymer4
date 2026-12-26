import numpy as np
from great_tables import GT, md, loc, style
import polars.selectors as cs
from polars import col
import polars as pl

__all__ = [
    "summary_lm_table",
    "summary_glm_table",
    "summary_lmm_table",
    "summary_glmm_table",
    "anova_table",
    "compare_anova_table",
]

# Families whose residual SD lme4 fixes at 1 instead of estimating it
FAMILIES_WITHOUT_DISPERSION = ("binomial", "poisson")


def _sig_stars(val):
    """Significance stars for a p-value, as R's ``printCoefmat()`` gives them: each cutpoint (0.001, 0.01, 0.05, 0.1) gets the stars of the interval below it, e.g. p = 0.05 is "*"."""
    star = ""
    if 0 <= val <= 0.001:
        star = "***"
    elif 0.001 < val <= 0.01:
        star = "**"
    elif 0.01 < val <= 0.05:
        star = "*"
    elif 0.05 < val <= 0.1:
        star = "."
    return star


def _format_p_values(column, decimals):
    """Expression that formats a p-value column as text: "<.001" for small values, blank for missing ones."""
    return (
        pl.when(col(column).lt(0.001))
        .then(pl.lit("<.001"))
        .otherwise(col(column).round_sig_figs(decimals + 1).cast(str))
        .fill_null("")
        .alias(column)
    )


def _diagnostic(model, name, fallback):
    """A statistic from ``.diagnostics`` under ``performance``'s name, or ``glance``'s when ``performance`` gives none, e.g. ``sigma`` for a model with no residual degrees of freedom"""
    column = name if name in model.diagnostics.columns else fallback
    return model.diagnostics[column].item()


def _mixed_fit_line(model, decimals):
    """ICC and R² from ``.diagnostics`` as one header line, e.g. "ICC: *0.72* | R² marginal: *0.28* | conditional: *0.80*". Statistics R leaves out are left out, a missing value is "NA", and the line is empty when R gives none of them"""
    labels = {
        "ICC": "ICC",
        "R2_marginal": "R² marginal",
        "R2_conditional": "conditional",
    }
    if "R2_marginal" not in model.diagnostics.columns:
        labels["R2_conditional"] = "R² conditional"
    parts = []
    for column, label in labels.items():
        if column in model.diagnostics.columns:
            value = model.diagnostics[column].item()
            missing = value is None or np.isnan(value)
            text = "NA" if missing else f"{value:.{decimals}f}"
            parts.append(f"{label}: *{text}*")
    return " | ".join(parts) + "  \n" if parts else ""


def _drop_infinite_df(table):
    """Leave out ``df`` when every value is infinite, as R gives it for z tests"""
    if "df" in table.columns and table["df"].is_infinite().all():
        return table.drop("df")
    return table


def _format_stat(value, decimals=None):
    """Format a statistic for a summary header: a count (degrees of freedom, observations) as a whole number when ``decimals`` is None, any other statistic rounded to ``decimals``, and "null" if R reports none."""
    if value is None:
        return "null"
    # e.g. the AIC of a model with as many parameters as rows
    if not np.isfinite(value):
        return value
    if decimals is None:
        return int(value)
    # adding 0.0 turns a rounded -0.0 into 0.0
    return f"{round(value, decimals) + 0.0:.{decimals}f}"


def _ci_label(model):
    """Describe how a model's confidence intervals were calculated, for summary table subtitles."""
    conf_method = model._fit_kwargs["conf_method"]
    if conf_method != "boot":
        return conf_method
    # lm/glm models bootstrap by resampling rows; lmer/glmer models store the
    # lme4::bootMer() type ("parametric" by default) when they are fit
    boot_type = model._fit_kwargs.get("boot_type", "nonparametric")
    return f"{boot_type} bootstrap"


def summary_lm_table(model, decimals=2):
    """
    Create a summary table for a model.

    Args:
        model (lm): fitted ``lm`` model
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 2.

    Returns:
        GT: great_tables summary table
    """

    df_model = model.diagnostics["df"].item()
    df_model = _format_stat(df_model)

    nobs = model.diagnostics["nobs"].item()
    nobs = _format_stat(nobs)

    df_resid = model.diagnostics["df_residual"].item()
    df_resid = _format_stat(df_resid)

    fstat = model.diagnostics["statistic"].item()
    fstat = _format_stat(fstat, decimals)

    fstat_p = model.diagnostics["p_value"].item()
    if fstat_p is None:
        fstat_p = "null"
    else:
        # Formatted by the same rule as the table's p-value column
        fstat_p = pl.DataFrame({"p_value": [fstat_p]}, schema={"p_value": pl.Float64})
        fstat_p = fstat_p.select(_format_p_values("p_value", decimals)).item()

    resid_error = _diagnostic(model, "Sigma", "sigma")
    resid_error = _format_stat(resid_error, decimals)

    r_squared = model.diagnostics["R2"].item()
    r_squared = _format_stat(r_squared, decimals + 1)

    adj_r_squared = _diagnostic(model, "R2_adjusted", "adj_r_squared")
    adj_r_squared = _format_stat(adj_r_squared, decimals + 1)

    log_likelihood = model.diagnostics["logLik"].item()
    log_likelihood = _format_stat(log_likelihood, decimals)

    aic = model.diagnostics["AIC"].item()
    aic = _format_stat(aic, decimals)

    bic = model.diagnostics["BIC"].item()
    bic = _format_stat(bic, decimals)

    table = model.result_fit
    stars = np.array(list(map(_sig_stars, model.result_fit["p_value"].to_numpy())))
    sig_codes = md("Signif. codes: *0 \\*\\*\\* 0.001 \\*\\* 0.01 \\* 0.05 . 0.1*")
    non_numeric = ["term", "stars", "p_value"]
    pcol = "p_value"
    table = table.with_columns(
        _format_p_values(pcol, decimals),
        stars=stars,
    )

    if model._fit_kwargs["conf_method"] == "boot":
        subtitle = md(
            f"""Number of observations: *{nobs}*  
            Confidence intervals: *{_ci_label(model)}*  
            Bootstrap Iterations: *{model._fit_kwargs["nboot"]}*  
            ---------------------  
            R-squared: *{r_squared}*  
            R-squared-adj: *{adj_r_squared}*  
            *F({df_model}, {df_resid}) = {fstat}, p = {fstat_p}*  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            Residual error: *{resid_error}*  
        """
        )
    else:
        subtitle = md(
            f"""Number of observations: *{nobs}*  
            Confidence intervals: *{_ci_label(model)}*  
            ---------------------  
            R-squared: *{r_squared}*  
            R-squared-adj: *{adj_r_squared}*  
            *F({df_model}, {df_resid}) = {fstat}, p = {fstat_p}*  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            Residual error: *{resid_error}*  
        """
        )

    out = (
        GT(table)
        .opt_align_table_header("left")
        .opt_vertical_padding(0.75)
        .tab_stub(rowname_col="term")
        .tab_header(title=f"Formula: lm({model.formula})", subtitle=subtitle)
        .fmt_number(
            columns=cs.exclude(non_numeric),
            decimals=decimals,
            drop_trailing_zeros=False,
            drop_trailing_dec_mark=True,
        )
        .fmt_number(columns=["df"], decimals=0)
        .tab_style(
            locations=loc.stub(),
            style=style.text(style="italic"),
        )
        .cols_label(
            stars="",
            estimate="Estimate",
            conf_low="CI-low",
            conf_high="CI-high",
            std_error="SE",
            statistic="T-stat",
            p_value="p",
        )
        .sub_missing(missing_text="")
        .tab_source_note(source_note=sig_codes)
        .tab_options(source_notes_font_size="small")
    )
    return out


def _statistic_label(result_fit):
    """Label for the ``statistic`` column: "T-stat" when R tests the coefficients with t, as ``summary()`` does for gaussian, Gamma and quasi ``glm`` families, and "Z-stat" otherwise, e.g. for binomial and poisson families and every ``glmer``. ``tidystats.fixed_effects()`` gives a ``df`` column only for t tests."""
    return {"statistic": "T-stat" if "df" in result_fit.columns else "Z-stat"}


def summary_glm_table(model, exponentiate=False, decimals=2):
    """
    Create a summary table for a model.

    Args:
        model (glm): fitted ``glm`` model
        exponentiate (bool, optional): show fixed effects exponentiated by R (``model._result_fit_odds()``), e.g. odds ratios for logistic models. Defaults to False.
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 2.

    Returns:
        GT: great_tables summary table
    """
    df_null = model.diagnostics["df_null"].item()
    df_null = _format_stat(df_null)

    df_resid = model.diagnostics["df_residual"].item()
    df_resid = _format_stat(df_resid)

    null_deviance = model.diagnostics["null_deviance"].item()
    null_deviance = _format_stat(null_deviance, decimals)

    resid_deviance = model.diagnostics["deviance"].item()
    resid_deviance = _format_stat(resid_deviance, decimals)

    log_likelihood = model.diagnostics["logLik"].item()
    log_likelihood = _format_stat(log_likelihood, decimals)

    aic = model.diagnostics["AIC"].item()
    aic = _format_stat(aic, decimals)

    bic = model.diagnostics["BIC"].item()
    bic = _format_stat(bic, decimals)

    if exponentiate:
        table = model._result_fit_odds()
    else:
        table = model.result_fit
    table = _drop_infinite_df(table)
    stars = np.array(list(map(_sig_stars, model.result_fit["p_value"].to_numpy())))
    sig_codes = md("Signif. codes: *0 \\*\\*\\* 0.001 \\*\\* 0.01 \\* 0.05 . 0.1*")
    non_numeric = ["term", "stars", "p_value"]
    pcol = "p_value"
    table = table.with_columns(
        _format_p_values(pcol, decimals),
        stars=stars,
    )

    if model._fit_kwargs["conf_method"] == "boot":
        subtitle = md(
            f"""Family: *{model.family} (link: *{model.link}*)*  
            Number of observations: *{model.diagnostics["nobs"].item()}*  
            Confidence intervals: *{_ci_label(model)}*  
            Bootstrap Iterations: *{model._fit_kwargs["nboot"]}*   
            ---------------------  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            Residual deviance: *{resid_deviance}* | DF: *{df_resid}*  
            Null deviance: *{null_deviance}* | DF: *{df_null}*  
        """
        )
    else:
        subtitle = md(
            f"""Family: *{model.family} (link: *{model.link}*)*  
            Number of observations: *{model.diagnostics["nobs"].item()}*  
            Confidence intervals: *{_ci_label(model)}*  
            ---------------------  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            Residual deviance: *{resid_deviance}* | DF: *{df_resid}*  
            Null deviance: *{null_deviance}* | DF: *{df_null}*  
        """
        )

    out = (
        GT(table)
        .opt_align_table_header("left")
        .opt_vertical_padding(0.75)
        .tab_stub(rowname_col="term")
        .tab_header(title=f"Formula: glm({model.formula})", subtitle=subtitle)
        .fmt_number(
            columns=cs.exclude(non_numeric),
            decimals=decimals,
            drop_trailing_zeros=False,
            drop_trailing_dec_mark=True,
        )
        .tab_style(
            locations=loc.stub(),
            style=style.text(style="italic"),
        )
        .cols_label(
            stars="",
            estimate="Estimate",
            conf_low="CI-low",
            conf_high="CI-high",
            p_value="p",
            **_statistic_label(model.result_fit),
            # an exponentiated table has no SE column
            **({"std_error": "SE"} if "std_error" in table.columns else {}),
        )
        .sub_missing(missing_text="")
        .tab_source_note(source_note=sig_codes)
        .tab_options(source_notes_font_size="small")
    )
    return out


def summary_lmm_table(model, decimals=2):
    """
    Create a summary table for a model.

    Args:
        model (lmer): fitted ``lmer`` model
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 2.

    Returns:
        GT: great_tables summary table
    """

    df_resid = model.diagnostics["df_residual"].item()
    df_resid = _format_stat(df_resid)

    nobs = model.diagnostics["nobs"].item()

    log_likelihood = model.diagnostics["logLik"].item()
    log_likelihood = _format_stat(log_likelihood, decimals)

    aic = model.diagnostics["AIC"].item()
    aic = _format_stat(aic, decimals)

    bic = model.diagnostics["BIC"].item()
    bic = _format_stat(bic, decimals)

    if "REMLcrit" in model.diagnostics.columns:
        reml = model.diagnostics["REMLcrit"].item()
        reml = _format_stat(reml, decimals)
    else:
        reml = "null"

    resid_error = _diagnostic(model, "Sigma", "sigma")
    resid_error = _format_stat(resid_error, decimals)
    fit_line = _mixed_fit_line(model, decimals)
    fit_line += f"Residual error: *{resid_error}*  \n"

    # Fixed effects
    table = model.result_fit
    stars = np.array(list(map(_sig_stars, model.result_fit["p_value"].to_numpy())))
    pcol = "p_value"
    table = table.with_columns(
        _format_p_values(pcol, decimals),
        stars=stars,
    )

    # Random effects
    # Split broom.mixed's "sd__Days" or "cor__(Intercept).Days" at the first "__"
    # only, keeping the rest of the term as R wrote it
    rfx = model.varying_spread_corr.with_columns(
        col("term")
        .str.splitn("__", 2)
        .struct.rename_fields(["statistic", "term"])
        .struct.unnest()
    )

    if model._fit_kwargs["conf_method"] == "satterthwaite":
        rfx = rfx.select("group", "statistic", "term", "estimate")
    else:
        intervals = [c for c in ("conf_low", "conf_high") if c in rfx.columns]
        rfx = rfx.select("group", "statistic", "term", "estimate", *intervals)
    # Keep broom.mixed::tidy()'s order (each group's SDs, then its correlations)
    # and put the residual SD last
    non_resid = rfx.filter(col("group") != "Residual")
    resid = rfx.filter(col("group") == "Residual")
    rfx = pl.concat([non_resid, resid])
    rfx = rfx.with_columns(
        group=pl.concat_str([col("group"), col("statistic")], separator="-")
    ).drop("statistic")

    # Combine
    empty = pl.DataFrame(np.array([None] * rfx.width)[np.newaxis, :], schema=rfx.schema)
    rfx = pl.concat([rfx, empty, empty], how="vertical")
    rfx[-1, 0] = "Fixed Effects:"
    table = pl.concat([rfx, table], how="diagonal_relaxed")
    table = table.rename({"group": "rfx", "term": "param"})

    if model._fit_kwargs["conf_method"] == "boot":
        subtitle = md(
            f"""Number of observations: *{nobs}*  
            Confidence intervals: *{_ci_label(model)}*  
            Bootstrap Iterations: *{model._fit_kwargs["nboot"]}*  
            ---------------------  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            {fit_line}
        """
        )
    else:
        subtitle = md(
            f"""Number of observations: *{nobs}*  
            Confidence intervals: *{_ci_label(model)}*  
            ---------------------  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            {fit_line}
        """
        )

    sig_codes = md("Signif. codes: *0 \\*\\*\\* 0.001 \\*\\* 0.01 \\* 0.05 . 0.1*")
    non_numeric = ["rfx", "param", "stars", "p_value"]

    out = (
        GT(table)
        .opt_align_table_header("left")
        .opt_vertical_padding(0.75)
        .tab_header(title=f"Formula: lmer({model.formula})", subtitle=subtitle)
        .fmt_number(
            columns=cs.exclude(non_numeric),
            decimals=decimals,
            drop_trailing_zeros=False,
            drop_trailing_dec_mark=True,
        )
        .tab_style(
            locations=loc.body(columns=["param"]),
            style=style.text(style="italic"),
        )
        .cols_label(
            rfx="Random Effects:",
            estimate="Estimate",
            conf_low="CI-low",
            conf_high="CI-high",
            std_error="SE",
            statistic="T-stat",
            df="DF",
            param="",
            stars="",
            p_value="p",
        )
        .sub_missing(missing_text="")
        .tab_source_note(source_note=sig_codes)
        .tab_options(source_notes_font_size="small")
    )
    return out


def summary_glmm_table(model, exponentiate=False, decimals=2):
    """
    Create a summary table for a model.

    Args:
        model (glmer): fitted ``glmer`` model
        exponentiate (bool, optional): show fixed effects exponentiated by R (``model._result_fit_odds()``), e.g. odds ratios for logistic models. Defaults to False.
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 2.

    Returns:
        GT: great_tables summary table
    """

    df_resid = model.diagnostics["df_residual"].item()
    df_resid = _format_stat(df_resid)

    nobs = model.diagnostics["nobs"].item()

    log_likelihood = model.diagnostics["logLik"].item()
    log_likelihood = _format_stat(log_likelihood, decimals)

    aic = model.diagnostics["AIC"].item()
    aic = _format_stat(aic, decimals)

    bic = model.diagnostics["BIC"].item()
    bic = _format_stat(bic, decimals)

    if "REMLcrit" in model.diagnostics.columns:
        reml = model.diagnostics["REMLcrit"].item()
        reml = _format_stat(reml, decimals)
    else:
        reml = "null"

    resid_error = _diagnostic(model, "Sigma", "sigma")
    resid_error = _format_stat(resid_error, decimals)
    fit_line = _mixed_fit_line(model, decimals)
    if model.family not in FAMILIES_WITHOUT_DISPERSION:
        fit_line += f"Residual error: *{resid_error}*  \n"

    # Fixed effects
    if exponentiate:
        table = model._result_fit_odds()
    else:
        table = model.result_fit
    table = _drop_infinite_df(table)
    stars = np.array(list(map(_sig_stars, model.result_fit["p_value"].to_numpy())))
    pcol = "p_value"
    table = table.with_columns(
        _format_p_values(pcol, decimals),
        stars=stars,
    )

    # Random effects
    # Split broom.mixed's "sd__Days" or "cor__(Intercept).Days" at the first "__"
    # only, keeping the rest of the term as R wrote it
    rfx = model.varying_spread_corr.with_columns(
        col("term")
        .str.splitn("__", 2)
        .struct.rename_fields(["statistic", "term"])
        .struct.unnest()
    )

    if model._fit_kwargs["conf_method"] == "satterthwaite":
        rfx = rfx.select("group", "statistic", "term", "estimate")
    else:
        intervals = [c for c in ("conf_low", "conf_high") if c in rfx.columns]
        rfx = rfx.select("group", "statistic", "term", "estimate", *intervals)
    # Keep broom.mixed::tidy()'s order (each group's SDs, then its correlations)
    # and put the residual SD last
    non_resid = rfx.filter(col("group") != "Residual")
    resid = rfx.filter(col("group") == "Residual")
    rfx = pl.concat([non_resid, resid])
    rfx = rfx.with_columns(
        group=pl.concat_str([col("group"), col("statistic")], separator="-")
    ).drop("statistic")

    # Combine
    empty = pl.DataFrame(np.array([None] * rfx.width)[np.newaxis, :], schema=rfx.schema)
    rfx = pl.concat([rfx, empty, empty], how="vertical")
    rfx[-1, 0] = "Fixed Effects:"
    table = pl.concat([rfx, table], how="diagonal_relaxed")
    table = table.rename({"group": "rfx", "term": "param"})

    if model._fit_kwargs["conf_method"] == "boot":
        subtitle = md(
            f"""Family: *{model.family} (link: *{model.link}*)*  
            Number of observations: *{nobs}*  
            Confidence intervals: *{_ci_label(model)}*   
            Bootstrap Iterations: *{model._fit_kwargs["nboot"]}*  
            ---------------------  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            {fit_line}
        """
        )
    else:
        subtitle = md(
            f"""Family: *{model.family} (link: *{model.link}*)*  
            Number of observations: *{model.diagnostics["nobs"].item()}*  
            Confidence intervals: *{_ci_label(model)}*  
            ---------------------  
            Log-likelihood: *{log_likelihood}*  
            AIC: *{aic}* | BIC: *{bic}*  
            {fit_line}
        """
        )

    sig_codes = md("Signif. codes: *0 \\*\\*\\* 0.001 \\*\\* 0.01 \\* 0.05 . 0.1*")
    non_numeric = ["rfx", "param", "stars", "p_value"]

    out = (
        GT(table)
        .opt_align_table_header("left")
        .opt_vertical_padding(0.75)
        .tab_header(title=f"Formula: glmer({model.formula})", subtitle=subtitle)
        .fmt_number(
            columns=cs.exclude(non_numeric),
            decimals=decimals,
            drop_trailing_zeros=False,
            drop_trailing_dec_mark=True,
        )
        .tab_style(
            locations=loc.body(columns=["param"]),
            style=style.text(style="italic"),
        )
        .cols_label(
            rfx="Random Effects:",
            estimate="Estimate",
            conf_low="CI-low",
            conf_high="CI-high",
            **({"std_error": "SE"} if "std_error" in table.columns else {}),
            **_statistic_label(model.result_fit),
            param="",
            stars="",
            p_value="p",
        )
        .sub_missing(missing_text="")
        .tab_source_note(source_note=sig_codes)
        .tab_options(source_notes_font_size="small")
    )
    return out


def anova_table(model, decimals=2):
    """
    Create a table of a model's ANOVA results.

    Args:
        model (pymer4 model): model with ``.result_anova`` set by ``.jointtest()`` or ``.anova()``
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 2.

    Returns:
        GT: great_tables ANOVA table
    """
    table = model.result_anova
    # joint_tests() gives Type III tests, with F_ratio. R's anova(), used with
    # auto_ss_3=False, gives sequential tests except for lmer, and no p-values for glmer
    is_type_3 = "F_ratio" in table.columns
    pcol = "p_value"
    if pcol not in table.columns:
        table = table.with_columns(pl.lit(None, pl.Float64).alias(pcol))
    stars = [_sig_stars(p) for p in table[pcol].fill_null(np.nan)]
    sig_codes = md("Signif. codes: *0 \\*\\*\\* 0.001 \\*\\* 0.01 \\* 0.05 . 0.1*")
    table = table.with_columns(
        _format_p_values(pcol, decimals),
        stars=pl.Series(stars),
    )
    table = (
        GT(table)
        .opt_align_table_header("left")
        .opt_vertical_padding(1)
        .tab_header(title="ANOVA (Type III tests)" if is_type_3 else "ANOVA")
        .fmt_number(
            columns=cs.numeric(),
            decimals=decimals,
            drop_trailing_zeros=False,
            drop_trailing_dec_mark=True,
        )
        .cols_label(stars="")
        .sub_missing(missing_text="")
        .tab_source_note(source_note=sig_codes)
        .tab_options(source_notes_font_size="small")
    )
    if not hasattr(model, "varying_spread_corr"):
        table = table.fmt_integer(columns=cs.starts_with("df"))
    return table


def compare_anova_table(result, *models, decimals=3, note=None):
    """
    Create a table comparing models, as returned by ``compare()``.

    Args:
        result (DataFrame): model-comparison table from ``broom::tidy()`` of R's ``anova()``, with ``AIC``, ``BIC``, ``logLik`` and ``p_value`` columns
        *models (pymer4 model): the compared models, in order; used to label each row
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 3.
        note (str | None, optional): a line to add below the model formulas, e.g. which fits were compared. Defaults to None.

    Returns:
        GT: great_tables model-comparison table
    """
    subtitle = ""
    for i, m in enumerate(models):
        formula = m.formula.replace("*", "\\*")
        kind = ("g" if m.family else "") + (
            "lmer" if hasattr(m, "varying_offsets") else "lm"
        )
        subtitle += f"Model {i + 1}: {kind}({formula})   \n"
    if note:
        text = note.removeprefix("pymer4: ").strip()
        subtitle += text[0].upper() + text[1:] + "  \n"

    subtitle = md(subtitle)
    sig_codes = md("Signif. codes: *0 \\*\\*\\* 0.001 \\*\\* 0.01 \\* 0.05 . 0.1*")
    table = result.with_columns(ids=np.array(range(len(models))) + 1)
    # R reports no p-values for some tests, e.g. test=False or test="Cp"
    has_p_values = "p_value" in result.columns
    if has_p_values:
        stars = np.array(list(map(_sig_stars, result["p_value"].to_numpy())))
        table = table.with_columns(_format_p_values("p_value", decimals), stars=stars)
    labels = _anova_print_labels(table.columns)
    # Counts: lme4's npar and the degrees of freedom
    count_columns = [c for c in table.columns if c in ("npar", "df", "df_residual")]

    return (
        GT(table)
        .opt_align_table_header("left")
        .opt_vertical_padding(1)
        .tab_header(title="Analysis of Deviance Table", subtitle=subtitle)
        .fmt_number(
            columns=cs.numeric().exclude(
                ["AIC", "BIC", "logLik", "ids", *count_columns]
            ),
            decimals=decimals,
            use_seps=False,
            drop_trailing_zeros=False,
            drop_trailing_dec_mark=True,
        )
        .fmt_number(
            columns=["AIC", "BIC", "logLik"],
            decimals=1,
            use_seps=False,
            drop_trailing_zeros=True,
            drop_trailing_dec_mark=True,
        )
        .fmt_integer(columns=["ids", *count_columns], use_seps=False)
        # Cells R leaves empty, e.g. the first model's test statistic
        .sub_missing(missing_text="")
        .cols_move_to_start(columns="ids")
        .tab_stub(rowname_col="ids")
        .cols_label(ids="", **labels)
        .tab_source_note(source_note=sig_codes if has_p_values else "")
        .tab_options(source_notes_font_size="small")
    )


def _anova_print_labels(columns):
    """Headers R prints for a model-comparison ``anova()`` table, by broom column name.

    Args:
        columns (list[str]): the table's columns, named by ``broom::tidy()``

    Returns:
        dict: the header for each column R names differently when printing
    """
    is_mixed = "npar" in columns
    if is_mixed:
        p_label = "Pr(>Chisq)"
    elif "statistic" in columns:
        p_label = "Pr(>F)"
    else:
        p_label = "Pr(>Chi)"
    labels = {
        "df_residual": "Resid. Df" if "residual_deviance" in columns else "Res.Df",
        "rss": "RSS",
        "residual_deviance": "Resid. Dev",
        "df": "Df",
        "sumsq": "Sum of Sq",
        "deviance": "Deviance",
        "minus2logL": "-2*log(L)",
        "statistic": "Chisq" if is_mixed else "F",
        "p_value": p_label,
        "stars": "",
    }
    return {column: label for column, label in labels.items() if column in columns}
