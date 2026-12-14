# Teaching gaps: what pymer4 can't do, or makes awkward, in the w26 notebooks

Found while porting the w26 notebooks to pymer4 0.10.0 (plan `.superpowers/plans/2026-12-10-w26-notebooks-on-0.10.0.md`). Each item names the notebooks it came up in and a suggested fix. The suggestions are proposals: any that adds or changes a method needs Eshin's approval first. Within each section, the items most useful for teaching come first.

## Before class

- **Student install** (all notebooks). The class `pyproject.toml` and `README.md` still install bossanova with `uv` (`uv sync`, `uv run poe setup`). pymer4 also needs R and its packages, which `uv` can't install. The notebooks were run here with pymer4's pixi environment (`pixi run --manifest-path .../pymer4/pyproject.toml marimo ...`). **Unresolved.** Fix: switch the class repo to pixi, or to a conda-forge environment with `pymer4`, and rewrite the README setup steps. The plot helpers also need `matplotlib` and `scipy`, which come with seaborn and pymer4.

## Missing features

- **Plots** (07, 08, 03, 01). The notebooks define seaborn helpers of about 10 lines each:
  - `plot_resid(model)` (07, 01): four residual panels from `.fitted`, `.resid`, `.hat`, `.std_resid` and `.cooksd` in `.data`, with `scipy.stats.norm` for the Q-Q panel;
  - `plot_design(model)` (07, 08): the design matrix as a heatmap;
  - `plot_vif(model)` (07, 01): VIF bars with lines at 5 and 10;
  - `plot_explore(table, x, hue=None)` (03): an `.explore()` table as lines with 95% bands;
  - `plot_resamples(model)` (01): histograms of `.result_boots`; seaborn's `displot` needs `common_bins=False`, since the terms' estimates are on different scales.

  03's plots of one slope, and of one slope for each sex, became tables, since one number per line has nothing to draw. Fix: turn the helpers into model methods (`.plot_resid()`, `.plot_vif()`, `.plot_explore()`, ...) or a `pymer4.plots` module.
- **Permutation inference** (01). 01 runs the shuffle loop itself: 500 refits of `lm`, then a join of the shuffled t values to `.result_fit` to count. Fix: a `conf_method="perm"` or a `.permute()` method, once fitting is faster (next item).
- **`.fit()` is slow for resampling loops** (01): about 40 ms per `lm` fit, against 0.4 ms for R's own `lm()`. 01 uses 500 shuffles instead of 1000 to stay near 20 seconds. Profiled over 20 fits of 01's model:

  | Step | Time per fit |
  |---|---|
  | `_get_params` (`parameters::model_parameters`) | 23 ms |
  | `_get_fit_stats` (`glance` plus `model_performance`) | 22 ms |
  | `_get_fits_resids` (`augment`) | 15 ms |
  | `_initialize` | 6 ms |
  | `_get_design` | 4 ms |

  A permutation loop only needs the t values. Fix: a light fit that skips the fit statistics and augmented columns, or a permutation method that computes only what it needs in R.
- **Cross-validated PRE per term** (05). 05 computes it with `skmer`, `cross_val_predict()` and a loop over models missing one predictor (tv 0.84, radio 0.70, newspaper -0.02). Fix: a helper that takes a formula and folds and returns the table.
- **`.explore()` has no range syntax** (03). Notebook 03 used `age@range(50)`; it now lists the ages, `age[0, 10, ..., 80]`. Fix: accept a range form in brackets (spec, change 4, left these out).
- **Weighted average marginal effects** (marginaleffects' `wts`). A model's `weights` change its fit, but every row counts equally in `.explore(how="ame")`. Fix: pass `wts` through when the model has weights.

## Sharp edges

- **Column names differ between MEM and AME tables** (03): `lower_CL`/`upper_CL` and `t_ratio` from emmeans for `lm`; `asymp_LCL`/`asymp_UCL` and `z_ratio` for `glm` and for any `how="ame"`; means are `emmean`, or `prob` for a logistic model. Code that reads the tables, like 03's `plot_explore()`, has to handle each. Contrast labels differ too: emmeans writes `cyl8 - cyl6`, marginaleffects `8 - 6`. Now documented under "Labels and columns" in `.explore()`; renaming would hide R's names.
- **`.diagnostics` mixes two naming styles and repeats statistics** (01, 04). It joins `broom::glance()` and `performance::model_performance()`, so an `lm` has both `r_squared` and `R2`, and both `sigma` and `Sigma`; an `lmer` has `ICC` and `RMSE` in capitals. 04's text had `icc` and `rmse`. Fix: drop the duplicates, keeping one source for each statistic.
- **Odds ratios come only as a formatted table** (03). `.summary(exponentiate=True)` returns a great_tables table, so students can't compute with the exponentiated estimates without doing it themselves in polars. Fix: an `exponentiate=` option on `.result_fit`, or a method that returns the table.
- **`.design_matrix` is `None` before `.fit()`**, with no message (07, 08). 07 and 08 now fit where they create a model and say why the design matrix is still read before the estimates. Fix: raise a "fit the model first" error, as `@requires_fit` methods do.
- **`by` means different things in `.emmeans()` and `.emtrends()`, deliberately.** In `.emmeans("cyl", by="am")`, `by` is R's `by`: groups kept apart, with `contrasts` comparing cyl inside each am. In `.emtrends("wt", by="cyl")`, `by` is R's `specs`: the groups whose slopes are compared, which reads naturally. So `.emtrends()` cannot pass R's `by`, and slope differences across a second factor go through `.explore("wt ~ cyl + am[1 - 0]")`. Eshin chose to keep this (2026-12-14) over a `.emtrends(var, marginal_var, by)` signature; both docstrings say it.
- **`.vif()` needs at least two terms** (08). 08 compared the VIFs of sum and polynomial coding for `Balance ~ Ethnicity`, one term. It now shows the correlation between the design matrix's columns instead (sum 0.63, polynomial 0.18, treatment -0.58). This is R's rule; fix only in the docs.
- **`.varying_spread_corr` has `conf_low` and `conf_high` columns that are always empty** unless intervals were requested (04). Uncorrelated terms from `||` show up as groups `replicate.1`, `replicate.2` (R's names). Fix: drop the empty columns.
- **Silent mistakes, which come from R:** a misspelled predictor in `at`, or a misspelled argument to `.emmeans()`, is ignored. Fix: document it; checking would mean second-guessing R.
- **Nesting:** with `at=` on a `factor()` term, R doesn't find factors nested within the kept levels, as it does for a declared factor, so the means can differ (documented in `.emmeans()`).
- **`factor()` of decimals of 100,000 or more** gives a `KeyError` with `how="ame"`.
- **Column names:** `y ~ . - group` raises the reserved-name error though `group` is excluded. Means and conditions of columns named `response`, `df`, `newdata`, `conf_low`, `std_error` or `p_value` fail with R's errors under `how="ame"`.
- **Inputs that fail as R or earlier versions did:** `y ~ . + (1|g)` in `.explore()`; tuples or polars Series in `at=`; `at=` on `cut()` terms; quoted levels inside `factor()` in a formula.

## Notebook text to look over later

- **04, step 3** says the temperature slopes are "near-zero" in the maximal and additive models. Their SD is about 0.04 per degree, roughly 2 degrees of breakage angle across the 50° range: small next to the intercept SD (6-7) but not zero. The comparison (p = .62) is what actually says to drop them.
- **challenge** had no cell importing `marimo as mo`, so every text cell failed; the setup cell now imports it.

## Fixed after porting (pymer4 `3b91c26` and the follow-up)

- `interaction=` in `.emmeans()` compared every contrast with every other; it now compares each contrast across the levels of `by`, so two or more `by` predictors work.
- `.explore("trt_vs_ctrl(g)")` and `"del_eff(g)"` failed with `how="mem"`; an unknown contrast method now raises the same error with both methods.
- `skmer` failed in cross-validation with a pandas DataFrame (it was pandas, not polars).
- `compare()` of mixed models no longer leaves R's "failed to find model names" warning.
- `.params` having only estimates is now in the model class docstring, and `.explore()` documents its MEM and AME labels and columns.
- Levels that are numbers no longer need quotes in `.explore()` contrasts: `am[1 - 0]`.
