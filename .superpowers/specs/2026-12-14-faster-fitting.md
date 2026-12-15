# Faster fitting: parameter tables from broom, fit statistics on first read, design matrix before fit

Approved in conversation with Eshin, 2026-12-14.

## Why

Students write resampling loops by hand (notebook 01: 500 permutation refits of `lm('sales ~ center(tv) * center(radio)')`). Each `.fit()` costs about 48 ms, so the loop takes ~24 s. Most of the time is not the model fit (R's `lm()` is 2.6 ms) but `parameters::model_parameters()` (15 ms in R, 26 ms through pymer4), `glance()` + `model_performance()` (14 ms) and the design matrix. Making ordinary fits fast keeps the loop as a teaching exercise without a special "light" mode. R-based permutation (`permuco`) is out of scope for now.

Teaching also wants `.design_matrix` before `.fit()`: notebooks 07 and 08 fit models only to look at the design matrix.

## Goals

- Notebook 01's loop at ~8.5 ms per fit (~4 s for 500 shuffles), measured with these changes prototyped.
- Every fit faster: `lm` ~62 → ~28 ms, `lmer` ~158 → ~95 ms (lme4's own fit, ~19 ms, is the floor).
- `.design_matrix` readable as soon as a model is created, following `.set_factors()` and `.set_contrasts()`.

## Non-goals

- No `skip_fit_stats` or other light-mode argument (considered; computing on first read gets most of the gain).
- No R-side permutation or `.permute()` method.
- `.vif()` stays after `.fit()`: R's `check_collinearity()` needs a fitted model, and for `glm` and mixed models the VIFs depend on the fit (`am ~ wt + hp`: 2.44 logistic, 1.77 linear).
- The augmented columns (`.fitted`, `.resid`, ...) are still added to `.data` during `.fit()`; computing them later would make `.data` change on read.

## Approaches considered

| Approach | Outcome |
|---|---|
| `fit(skip_fit_stats=True)` light mode (skip fit statistics, augmented columns, design matrix; `tidy()` for the table) | ~4.7 ms per fit, but a second kind of fit with a different table. Dropped once the next two rows got close. |
| **broom for every parameter table** | Chosen. Same numbers as now for the defaults of `lm`, `lmer`, binomial and Poisson `glm` and `glmer`; small, listed changes for the rest (below). |
| **Fit statistics and design matrix on first read** | Chosen. Loops that read only `.result_fit` never pay for them. |
| Keep `model_parameters` and only skip steps | ~22 ms per fit; `model_parameters` alone is 15 ms in R. |

## Changes

### 1. `.result_fit` from broom

`broom::tidy()` for `lm` and `glm`, `broom.mixed::tidy()` for `lmer` and `glmer` (`effects = "fixed"`), with `conf.int = TRUE`. Columns are renamed to pymer4's: `term, estimate, std_error, conf_low, conf_high, t_stat | z_stat, df, p_value`. `t_stat` for `lm`, `lmer` and `glm` families R tests with t (gaussian, Gamma, quasi families); `z_stat` for every `glmer`, because lme4 computes its p-values from the normal distribution, even for families with a dispersion parameter, where lme4's own printout says "t value".

- `df`: for `lm` and `glm` t tests, R's `df.residual()`; `lmer` keeps lmerTest's Satterthwaite df from `broom.mixed`; z tests have no `df` (the column is left out).
- `conf_method` per model, each a direct R call:

| Model | `conf_method` | Intervals | Tests and df |
|---|---|---|---|
| `lm` | `"wald"` (default) | `tidy(conf.int = TRUE)`, R's `confint()` | t, `df.residual()` |
| `glm` | `"wald"` (default) | `confint.default()` | R's z or t |
| `glm` | `"profile"` | `tidy(conf.int = TRUE)`, R's `confint()` (profile likelihood) | same |
| `lmer` | `"satterthwaite"` (default) | `broom.mixed::tidy(conf.int = TRUE)` | Satterthwaite (lmerTest) |
| `lmer` | `"profile"`, `"wald"` | `broom.mixed::tidy(as(m, "lmerMod"), conf.method = "profile" / "Wald")`: lme4's `confint()` | Satterthwaite (lmerTest) |
| `glmer` | `"wald"` (default), `"profile"` | `broom.mixed::tidy(conf.method = "Wald" / "profile")` | z |
| all | `"boot"` | as now (pymer4's bootstrap) | as the default method |

  Numbers that change from today, each from following R:
  - `glm` families with a t test (gaussian, Gamma, quasi): Wald intervals from the normal distribution (`confint.default()`) instead of `model_parameters`' t distribution, e.g. a shift of 0.0003 for Gamma `mpg ~ wt`.
  - `glmer` families with a dispersion parameter (Gamma, inverse Gaussian, gaussian with a non-identity link): lme4's normal p-values and intervals, no `df`, column `z_stat`. For `glmer(mpg ~ wt + (1|cyl), Gamma(link = "log"))`, `wt` moves from df 28, p 1.2e-05, CI −0.255 to −0.113 to p 1.1e-07, CI −0.252 to −0.116.
  - Aliased coefficients, which R cannot estimate (e.g. `I(wt * 2)` in `mpg ~ wt + I(wt*2)`), stay as rows of missing values, as in R's `coef()` and `tidy()`; `model_parameters` dropped them. Summary tables show the row with blank cells.

  Any other value raises a `ValueError` listing the valid ones. Removed: `"normal"`, `"residual"`, `"ml1"`, `"betwithin"` (easystats heuristics), and easystats' `"wald"` for `lmer` (a t test with n − p df: for sleepstudy's `Days`, df 174 and p 1.9e-10 instead of Satterthwaite's 17 and 3.3e-06). `"wald"` for `lmer` now means lme4's Wald intervals.
- `fit(**kwargs)` no longer passes arguments to `model_parameters()` (robust SEs, `ci=`, standardizing). Nothing in the tests or docs uses it. Unknown arguments raise Python's `TypeError`. `lmer`/`glmer` keep their own named arguments (`control`, `REML`, bootstrap options).
- `tidystats.model_params()` stays as a wrapper of `model_parameters()` for users who want it.

### 2. `.summary(exponentiate=True)` from `tidy(exponentiate = TRUE)`

Estimates and intervals exponentiated by R; the SE column is left out, because R gives it on the link scale. A bootstrap fit keeps its bootstrap interval, exponentiated, as now. The `.summary()` docstrings and the glmm tutorial point to `tidystats.tidy(model.r_model, conf_int=True, exponentiate=True)` for a polars table of odds ratios.

### 3. `.diagnostics` / `.result_fit_stats` on first read

Both become read-only properties. Before a fit, and after `.set_factors()`, `.set_contrasts()` or `.unset_factors()` until the next fit, they raise a `ValueError` asking to call `.fit()` first (today they return `None` or the previous fit's table). The first read after a fit runs `glance()` and `model_performance()` (same rule for duplicates as now), stores the table, and routes R's messages into the model's log with `_route_r_output()`. `.fit()`, `.set_factors()`, `.set_contrasts()` and `.unset_factors()` clear it. Models saved before this change keep their stored table (the same move as `design_matrix` in `io.load_model`).

### 4. `.design_matrix` before `.fit()`

Built from the formula and the data R would fit, with R's `model.matrix(lme4::nobars(f), model.frame(lme4::subbars(f), d))`: `nobars` drops random-effect terms; `model.frame` of `subbars(f)` drops the same rows with missing values the fit drops, grouping columns included. `d` is the data from `_r_formula_and_data()`, so declared factors and contrasts apply. Computed on first read and cleared by `.fit()`, `.set_factors()`, `.set_contrasts()` and `.unset_factors()`. Checked against the fitted model's matrix: an `lmer` with `center(Days)` and missing values in outcome, predictor and grouping column (176 rows both); an `lm` with sum contrasts; a `glm` with `poly()` and `factor()`. Group 2's "call .fit() first" error goes away.

## Tests

| Test | Compared with |
|---|---|
| `test_result_fit_matches_broom`, parametrized: `lm` `Balance ~ Income + Student` (credit); `glm` binomial `survived ~ sex + age` (titanic) default (`"wald"`) and `"profile"`; `glm` Gamma `mpg ~ wt` (mtcars); `lmer` `Reaction ~ Days + (Days \| Subject)` (sleep) default, `"profile"`, `"wald"`; `glmer` binomial `am ~ wt + (1 \| cyl)` (mtcars) | `broom::tidy(m, conf.int = TRUE)` with `df.residual(m)`; `confint.default(m)` for glm `"wald"` and `tidy(m, conf.int = TRUE)` for `"profile"`; `broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE)`, with intervals from `broom.mixed::tidy(as(m, "lmerMod"), effects = "fixed", conf.int = TRUE, conf.method = ...)` for lmer profile/wald |
| `test_glm_exponentiate` and `test_glmer` exponentiate tests (updated, `test_glm.py:97`, `test_glmer.py:302`) | `tidy(m, conf.int = TRUE, exponentiate = TRUE)` without `std.error` |
| `test_design_matrix_before_fit` (replaces the raising test), parametrized: unfitted `lmer("Reaction ~ center(Days) + (Days \| Subject)", sleep_missing)`; unfitted `lm("mpg ~ wt * cyl")` after `set_factors("cyl")` and sum contrasts | `model.matrix(lme4::nobars(f), model.frame(lme4::subbars(f), d))` |
| `test_result_fit_keeps_aliased_terms`: `lm("mpg ~ wt + I(wt*2)")` | `broom::tidy(m, conf.int = TRUE)` (the `I(wt * 2)` row of NAs) |
| `test_glmer_dispersion_z`: `glmer("mpg ~ wt + (1 \| cyl)", family="Gamma", link="log")` | `broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE)`; column `z_stat` |
| `test_diagnostics_follow_refit`: fit `lm("mpg ~ cyl")`, read `.diagnostics`, `set_factors("cyl")`, check `.diagnostics` raises until refit, refit, read again | `broom::glance(lm(mpg ~ factor(cyl), d))` (AIC) |
| `test_unknown_conf_method` (lm, glm, lmer, glmer) | pymer4's `ValueError` |

Existing tests that compare `.result_fit` with `model_parameters()` or use removed `conf_method` values are updated to the table above; `test_funcs.py::test_model_params` stays (it tests the tidystats wrapper).

## Docs and notebooks

- `docs/pages/new.md`: one line each under Changes (broom tables and the `conf_method` lists; the number changes listed in change 1; exponentiated summary without SE; `fit(**kwargs)` removed; `.diagnostics` on first read; `.design_matrix` before fit).
- `fit()` docstrings of all four models list their `conf_method` values with the R call behind each.
- `CLAUDE.md` "Model lifecycle" paragraph: `_get_params` uses broom; fit statistics and design matrix are computed on first read.
- Re-run docs notebooks; class notebooks 07 and 08 can read `.design_matrix` before fitting (their text currently explains why they fit first): update that text and export both.

## Left to the builder

- Where the R calls live: new `tidystats` functions if no existing wrapper fits (e.g. `confint.default`, `df.residual`, `model.matrix` with `nobars`/`subbars`), each an `importr` wrapper.
- How the cached tables are stored and cleared, as long as `.fit()`, `.set_factors()`, `.set_contrasts()` and `.unset_factors()` clear them.
