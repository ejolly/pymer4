import numpy as np
from great_tables import GT, md, loc, style
import polars.selectors as cs
from polars import col
import polars as pl
from .easystats import coefficient_name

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

# Source note under every table with significance stars
SIG_CODES = "Signif. codes: *0 \\*\\*\\* 0.001 \\*\\* 0.01 \\* 0.05 . 0.1*"

# Exponentiated estimates at or above this size are shown in scientific notation
LARGEST_FIXED_NOTATION = 1e6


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
    """Expression that formats a p-value column as text: "<.001" for small values, blank for missing ones, R's ``NA`` and ``NaN``."""
    return (
        pl.when(col(column).lt(0.001))
        .then(pl.lit("<.001"))
        .otherwise(col(column).fill_nan(None).round_sig_figs(decimals + 1).cast(str))
        .fill_null("")
        .alias(column)
    )


def _with_stars(table, decimals):
    """Add a ``stars`` column from ``p_value`` and format ``p_value`` as text with ``_format_p_values()``; a missing p-value gets no stars"""
    stars = [_sig_stars(p) for p in table["p_value"].fill_null(np.nan)]
    return table.with_columns(
        _format_p_values("p_value", decimals),
        stars=pl.Series(stars, dtype=pl.String),
    )


def _diagnostic(model, name, fallback):
    """A statistic from ``.diagnostics`` under ``performance``'s name, or ``glance``'s when ``performance`` gives none, e.g. ``sigma`` for a model with no residual degrees of freedom"""
    column = name if name in model.diagnostics.columns else fallback
    return model.diagnostics[column].item()


def _format_stat(value, decimals=None):
    """Format a statistic for a summary header: a count (degrees of freedom, observations) as a whole number when ``decimals`` is None, any other statistic rounded to ``decimals``, and "null" if R reports none, as ``NA`` or ``NaN``."""
    if value is None or np.isnan(value):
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


def _likelihood_lines(model, decimals):
    """Header lines with the log-likelihood, AIC and BIC from ``.diagnostics``"""
    log_likelihood = _format_stat(model.diagnostics["logLik"].item(), decimals)
    aic = _format_stat(model.diagnostics["AIC"].item(), decimals)
    bic = _format_stat(model.diagnostics["BIC"].item(), decimals)
    return [
        f"Log-likelihood: *{log_likelihood}*",
        f"AIC: *{aic}* | BIC: *{bic}*",
    ]


def _mixed_fit_lines(model, decimals):
    """ICC and R² from ``.diagnostics`` as one header line, e.g. "ICC: *0.72* | R² marginal: *0.28* | conditional: *0.80*". Statistics R leaves out are left out and a missing value is "null", as in ``_format_stat()``. Returns a list with that line, or an empty list when R gives none of them"""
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
            text = "null" if missing else f"{value:.{decimals}f}"
            parts.append(f"{label}: *{text}*")
    return [" | ".join(parts)] if parts else []


def _subtitle(model, statistic_lines):
    """Summary table subtitle: the family and link (for models with a family), number of observations, how intervals were calculated and, for a bootstrap fit, the number of bootstrap samples; then a rule and ``statistic_lines``, one line each"""
    lines = []
    if model.family:
        lines.append(f"Family: *{model.family} (link: {model.link})*")
    lines.append(
        f"Number of observations: *{_format_stat(model.diagnostics['nobs'].item())}*"
    )
    lines.append(f"Confidence intervals: *{_ci_label(model)}*")
    if model._fit_kwargs["conf_method"] == "boot":
        lines.append(f"Bootstrap Iterations: *{model._fit_kwargs['nboot']}*")
    # The backslash keeps Markdown from reading a line of dashes as the
    # underline of a heading made of the lines above it
    lines.append("\\---------------------")
    lines.extend(statistic_lines)
    # Two trailing spaces end a Markdown line with a line break
    return md("  \n".join(lines))


def _drop_infinite_df(table):
    """Leave out ``df`` when every value is infinite, as R gives it for z tests"""
    if "df" in table.columns and table["df"].is_infinite().all():
        return table.drop("df")
    return table


def _fixed_effects(model, exponentiate):
    """``.result_fit``, or the estimates exponentiated by R (``model._result_fit_odds()``) when ``exponentiate`` is True, without an all-infinite ``df`` column"""
    table = model._result_fit_odds() if exponentiate else model.result_fit
    return _drop_infinite_df(table)


def _with_random_effects(model, fixed_effects):
    """Stack ``.varying_spread_corr`` above the fixed effects, as R's ``summary()`` prints them, in columns ``rfx`` (e.g. "Subject-sd" or "Residual-sd") and ``param`` (the term)"""
    # Split broom.mixed's "sd__Days" or "cor__(Intercept).Days" at the first "__"
    # only, keeping the rest of the term as R wrote it
    rfx = model.varying_spread_corr.with_columns(
        col("term")
        .str.splitn("__", 2)
        .struct.rename_fields(["statistic", "term"])
        .struct.unnest()
    )
    # Interval columns are there only when R gives intervals, e.g. for a bootstrap fit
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

    # Below the random effects come a blank row, a row reading "Fixed Effects:"
    # in the group column, and the fixed effects. The "diagonal_relaxed" concat
    # gives each part the other's columns, filled with nulls, which the table
    # shows as blank cells
    blank_row = rfx.clear(n=1)
    fixed_label_row = blank_row.with_columns(group=pl.lit("Fixed Effects:"))
    table = pl.concat(
        [rfx, blank_row, fixed_label_row, fixed_effects], how="diagonal_relaxed"
    )
    # Columns in the fixed effects' order (estimate, SE, interval, ...), whether or
    # not the random effects have intervals
    statistics = [c for c in fixed_effects.columns if c != "term"]
    table = table.select("group", "term", *statistics)
    return table.rename({"group": "rfx", "term": "param"})


def _estimate_labels(table, result_fit, estimate="Estimate"):
    """Labels for the coefficient columns: ``estimate`` heads the estimates, e.g. R's name for exponentiated ones from ``_estimate_name()``. ``statistic`` is "T-stat" when R tests the coefficients with t, as ``summary()`` does for ``lm``, ``lmer`` and gaussian, Gamma and quasi ``glm`` families, and "Z-stat" otherwise, e.g. for binomial and poisson families and every ``glmer``; ``tidystats.fixed_effects()`` gives a ``df`` column only for t tests. An exponentiated table has no ``std_error`` column"""
    labels = {
        "stars": "",
        "estimate": estimate,
        "conf_low": "CI-low",
        "conf_high": "CI-high",
        "statistic": "T-stat" if "df" in result_fit.columns else "Z-stat",
        "p_value": "p",
    }
    if "std_error" in table.columns:
        labels["std_error"] = "SE"
    return labels


def _estimate_name(model, exponentiate):
    """Header of the estimate column: R's name for exponentiated estimates (``tidystats.coefficient_name()``), e.g. "Odds Ratio" or "IRR", and "Estimate" otherwise"""
    if exponentiate:
        return coefficient_name(model, exponentiate=True)
    return "Estimate"


def _is_extreme(value, decimals):
    """Whether fixed decimals would show a value badly: nonzero and smaller than ``10**-decimals``, which would show as 0, or ``LARGEST_FIXED_NOTATION`` or larger"""
    if value is None or not np.isfinite(value) or value == 0:
        return False
    return abs(value) < 10**-decimals or abs(value) >= LARGEST_FIXED_NOTATION


def _fmt_extreme_estimates(gt, fixed_effects, decimals, first_row=0):
    """Show tiny and huge estimates and interval bounds in scientific notation with ``decimals + 1`` significant figures, e.g. an odds ratio of 0.000309. ``first_row`` is the table row of the first fixed effect"""
    for column in ("estimate", "conf_low", "conf_high"):
        if column not in fixed_effects.columns:
            continue
        rows = [
            first_row + i
            for i, value in enumerate(fixed_effects[column])
            if _is_extreme(value, decimals)
        ]
        if rows:
            gt = gt.fmt_scientific(columns=column, rows=rows, n_sigfig=decimals + 1)
    return gt


def _summary_gt(table, title, subtitle, decimals, labels, is_mixed):
    """The great_tables table shared by the four summaries. A mixed model's table has its random effects stacked above the fixed effects, with terms in an italic ``param`` column; other tables have terms as italic row names"""
    if is_mixed:
        text_columns = ["rfx", "param", "stars", "p_value"]
        integer_columns = []
        labels = {"rfx": "Random Effects:", "param": "", **labels}
        gt = GT(table).tab_style(
            locations=loc.body(columns=["param"]),
            style=style.text(style="italic"),
        )
    else:
        text_columns = ["term", "stars", "p_value"]
        integer_columns = []
        gt = (
            GT(table)
            .tab_stub(rowname_col="term")
            .tab_style(locations=loc.stub(), style=style.text(style="italic"))
        )
        if "df" in table.columns:
            # Residual degrees of freedom of lm and glm t tests are whole numbers
            integer_columns = ["df"]
    return (
        gt.opt_align_table_header("left")
        .opt_vertical_padding(0.75)
        .tab_header(title=title, subtitle=subtitle)
        .fmt_number(
            columns=cs.exclude(text_columns),
            decimals=decimals,
            drop_trailing_zeros=False,
            drop_trailing_dec_mark=True,
        )
        .fmt_number(columns=integer_columns, decimals=0)
        .cols_label(**labels)
        .sub_missing(missing_text="")
        .tab_source_note(source_note=md(SIG_CODES))
        .tab_options(source_notes_font_size="small")
    )


def summary_lm_table(model, decimals=3):
    """
    Create a summary table of a fitted ``lm`` model: its coefficients from ``.result_fit`` and a header with fit statistics from ``.diagnostics``.

    Args:
        model (lm): fitted ``lm`` model
        decimals (int, optional): number of decimal places to round to; p-values and R² are rounded to ``decimals + 1`` significant figures and decimal places. Defaults to 3.

    Returns:
        GT: great_tables summary table
    """
    diagnostics = model.diagnostics
    df_model = _format_stat(diagnostics["df"].item())
    df_resid = _format_stat(diagnostics["df_residual"].item())
    fstat = _format_stat(diagnostics["statistic"].item(), decimals)
    fstat_p = diagnostics["p_value"].item()
    if fstat_p is None or np.isnan(fstat_p):
        fstat_p = "null"
    else:
        # Formatted by the same rule as the table's p-value column
        fstat_p = pl.DataFrame({"p_value": [fstat_p]}, schema={"p_value": pl.Float64})
        fstat_p = fstat_p.select(_format_p_values("p_value", decimals)).item()
    r_squared = _format_stat(diagnostics["R2"].item(), decimals + 1)
    adj_r_squared = _format_stat(
        _diagnostic(model, "R2_adjusted", "adj_r_squared"), decimals + 1
    )
    resid_error = _format_stat(_diagnostic(model, "Sigma", "sigma"), decimals)

    subtitle = _subtitle(
        model,
        [
            f"R-squared: *{r_squared}*",
            f"R-squared-adj: *{adj_r_squared}*",
            f"*F({df_model}, {df_resid}) = {fstat}, p = {fstat_p}*",
            *_likelihood_lines(model, decimals),
            f"Residual error: *{resid_error}*",
        ],
    )

    table = _with_stars(model.result_fit, decimals)
    return _summary_gt(
        table,
        title=f"Formula: lm({model.formula})",
        subtitle=subtitle,
        decimals=decimals,
        labels=_estimate_labels(table, model.result_fit),
        is_mixed=False,
    )


def summary_glm_table(model, exponentiate=False, decimals=3):
    """
    Create a summary table of a fitted ``glm`` model: its coefficients from ``.result_fit`` and a header with fit statistics from ``.diagnostics``.

    Args:
        model (glm): fitted ``glm`` model
        exponentiate (bool, optional): show fixed effects exponentiated by R (``model._result_fit_odds()``), e.g. odds ratios for logistic models, without the SE column, under the name R's ``parameters`` package gives them (``tidystats.coefficient_name()``), e.g. "Odds Ratio" or "IRR". Estimates and interval bounds that are nonzero and smaller than ``10**-decimals``, or 1,000,000 or larger, are shown in scientific notation with ``decimals + 1`` significant figures. Defaults to False.
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 3.

    Returns:
        GT: great_tables summary table
    """
    diagnostics = model.diagnostics
    df_null = _format_stat(diagnostics["df_null"].item())
    df_resid = _format_stat(diagnostics["df_residual"].item())
    null_deviance = _format_stat(diagnostics["null_deviance"].item(), decimals)
    resid_deviance = _format_stat(diagnostics["deviance"].item(), decimals)

    subtitle = _subtitle(
        model,
        [
            *_likelihood_lines(model, decimals),
            f"Residual deviance: *{resid_deviance}* | DF: *{df_resid}*",
            f"Null deviance: *{null_deviance}* | DF: *{df_null}*",
        ],
    )

    table = _with_stars(_fixed_effects(model, exponentiate), decimals)
    out = _summary_gt(
        table,
        title=f"Formula: glm({model.formula})",
        subtitle=subtitle,
        decimals=decimals,
        labels=_estimate_labels(
            table, model.result_fit, _estimate_name(model, exponentiate)
        ),
        is_mixed=False,
    )
    if exponentiate:
        out = _fmt_extreme_estimates(out, table, decimals)
    return out


def summary_lmm_table(model, decimals=3):
    """
    Create a summary table of a fitted ``lmer`` model: its random effects from ``.varying_spread_corr`` above its fixed effects from ``.result_fit``, and a header with fit statistics from ``.diagnostics``.

    Args:
        model (lmer): fitted ``lmer`` model
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 3.

    Returns:
        GT: great_tables summary table
    """
    resid_error = _format_stat(_diagnostic(model, "Sigma", "sigma"), decimals)
    subtitle = _subtitle(
        model,
        [
            *_likelihood_lines(model, decimals),
            *_mixed_fit_lines(model, decimals),
            f"Residual error: *{resid_error}*",
        ],
    )

    fixed_effects = _with_stars(model.result_fit, decimals)
    table = _with_random_effects(model, fixed_effects)
    labels = _estimate_labels(table, model.result_fit)
    return _summary_gt(
        table,
        title=f"Formula: lmer({model.formula})",
        subtitle=subtitle,
        decimals=decimals,
        labels=labels,
        is_mixed=True,
    )


def summary_glmm_table(model, exponentiate=False, decimals=3):
    """
    Create a summary table of a fitted ``glmer`` model: its random effects from ``.varying_spread_corr`` above its fixed effects from ``.result_fit``, and a header with fit statistics from ``.diagnostics``. The residual error is shown only for families with an estimated dispersion (not binomial or poisson).

    Args:
        model (glmer): fitted ``glmer`` model
        exponentiate (bool, optional): show fixed effects exponentiated by R (``model._result_fit_odds()``), e.g. odds ratios for logistic models, without the SE column, under the name R's ``parameters`` package gives them (``tidystats.coefficient_name()``), e.g. "Odds Ratio" or "IRR"; random effects are not exponentiated. Fixed-effect estimates and interval bounds that are nonzero and smaller than ``10**-decimals``, or 1,000,000 or larger, are shown in scientific notation with ``decimals + 1`` significant figures. Defaults to False.
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 3.

    Returns:
        GT: great_tables summary table
    """
    statistic_lines = [
        *_likelihood_lines(model, decimals),
        *_mixed_fit_lines(model, decimals),
    ]
    if model.family not in FAMILIES_WITHOUT_DISPERSION:
        resid_error = _format_stat(_diagnostic(model, "Sigma", "sigma"), decimals)
        statistic_lines.append(f"Residual error: *{resid_error}*")
    subtitle = _subtitle(model, statistic_lines)

    fixed_effects = _with_stars(_fixed_effects(model, exponentiate), decimals)
    table = _with_random_effects(model, fixed_effects)
    out = _summary_gt(
        table,
        title=f"Formula: glmer({model.formula})",
        subtitle=subtitle,
        decimals=decimals,
        labels=_estimate_labels(
            table, model.result_fit, _estimate_name(model, exponentiate)
        ),
        is_mixed=True,
    )
    if exponentiate:
        first_fixed_row = table.height - fixed_effects.height
        out = _fmt_extreme_estimates(out, fixed_effects, decimals, first_fixed_row)
    return out


def anova_table(model, decimals=3):
    """
    Create a table of a model's ANOVA results.

    Args:
        model (pymer4 model): model with ``.result_anova`` set by ``.jointtest()`` or ``.anova()``
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Degrees of freedom of ``lm`` and ``glm`` models are whole numbers. Defaults to 3.

    Returns:
        GT: great_tables ANOVA table, titled "ANOVA (Type III tests)" for ``joint_tests()`` results and "ANOVA" otherwise
    """
    table = model.result_anova
    # joint_tests() gives Type III tests, with F_ratio. R's anova(), used with
    # auto_ss_3=False, gives sequential tests except for lmer, and no p-values for glmer
    is_type_3 = "F_ratio" in table.columns
    if "p_value" not in table.columns:
        table = table.with_columns(pl.lit(None, pl.Float64).alias("p_value"))
    table = _with_stars(table, decimals)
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
        .tab_source_note(source_note=md(SIG_CODES))
        .tab_options(source_notes_font_size="small")
    )
    # Satterthwaite degrees of freedom of mixed models are not whole numbers
    if not model._is_mixed:
        table = table.fmt_integer(columns=cs.starts_with("df"))
    return table


def compare_anova_table(result, *models, decimals=3, note=None):
    """
    Create a table comparing models, as returned by ``compare()``.

    Args:
        result (DataFrame): model-comparison table from ``broom::tidy()`` of R's ``anova()``, one row per model in ``models``' order, with ``AIC``, ``BIC`` and ``logLik`` columns and, when R tests the models, ``p_value``
        *models (pymer4 model): the compared models, in the order of ``result``'s rows; their formulas make the subtitle
        decimals (int, optional): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. AIC, BIC and log-likelihood have at most 1 decimal place, as R prints them, and counts none. Defaults to 3.
        note (str | None, optional): a line to add below the model formulas, e.g. which fits were compared; a leading "pymer4: " is removed and the first letter capitalised. Defaults to None.

    Returns:
        GT: great_tables model-comparison table with R's printed column headers
    """
    subtitle = ""
    for i, m in enumerate(models):
        formula = m.formula.replace("*", "\\*")
        kind = ("g" if m.family else "") + ("lmer" if m._is_mixed else "lm")
        subtitle += f"Model {i + 1}: {kind}({formula})   \n"
    if note:
        text = note.removeprefix("pymer4: ").strip()
        subtitle += text[0].upper() + text[1:] + "  \n"

    table = result.with_columns(ids=np.array(range(len(models))) + 1)
    # R reports no p-values for some tests, e.g. test=False or test="Cp"
    has_p_values = "p_value" in result.columns
    if has_p_values:
        table = _with_stars(table, decimals)
    labels = _anova_print_labels(table.columns)
    # Counts: lme4's npar and the degrees of freedom
    count_columns = [c for c in table.columns if c in ("npar", "df", "df_residual")]

    return (
        GT(table)
        .opt_align_table_header("left")
        .opt_vertical_padding(1)
        .tab_header(title="Analysis of Deviance Table", subtitle=md(subtitle))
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
        .tab_source_note(source_note=md(SIG_CODES) if has_p_values else "")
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
