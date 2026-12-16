# Teaching gaps: what pymer4 can't do, or makes awkward, in the w26 notebooks

Found while porting the w26 notebooks to pymer4 0.10.0 (plan `.superpowers/plans/2026-12-10-w26-notebooks-on-0.10.0.md`). Each item names the notebooks it came up in and a suggested fix. The suggestions are proposals: any that adds or changes a method needs Eshin's approval first. Within each section, the items most useful for teaching come first.

## Before class

- **Student install.** Fixed (2026-12-15): the class `pyproject.toml` is a pixi workspace (conda-forge R, the R packages pymer4 wraps, rpy2) with pymer4 from its GitHub `0.10.0` branch; bossanova, uv, `uv.lock`, the poe tasks and the Jupyter kernel setup are gone. README: install pixi, `pixi install`; `pixi run update` pulls the latest pymer4. `update-assignment.sh` keeps the instructor's `pixi.lock` when the merge conflicts on it, then runs `pixi update pymer4`. The lock pins pymer4 `8cb7a44` (pushed 2026-12-15); push and `pixi run update` again after later pymer4 changes. `update-assignment.sh` needs the `gh` CLI, which nothing installs.
- **Rendered snapshots** (class repo `562af09`). marimo saves `__marimo__/<name>.ipynb` with outputs whenever a notebook is open in `marimo edit`, and git tracks them (16 MB so far; every plot change adds a new copy to history). Random draws are seeded (02-polars, 03-seaborn, 05-sampling; 03-seaborn's `group_by` keeps its order), so outputs repeat run to run. Still open: `01-python-fundamentals` can't be exported: two of its cells are deliberate syntax-error demos. 02-polars' two error outputs are deliberate demos too.

## Missing features

- **Permutation inference** (09). 09 runs the shuffle loop itself: 500 refits of `lm`, then a join of the shuffled t values to `.result_fit` to count. At 12 ms per `lm` fit, 500 shuffles take about 6 seconds. Fix: a `conf_method="perm"` or a `.permute()` method; Eshin wants to look at R's `permuco` first. Deferred (D7).
- **Cross-validated PRE per term** (13). 13 computes it with `skmer`, `cross_val_predict()` and a loop over models missing one predictor (tv 0.84, radio 0.70, newspaper -0.02). Fix: a helper that takes a formula and folds and returns the table. Deferred (D7).
- **Weighted average marginal effects** (marginaleffects' `wts`). A model's `weights` change its fit, but every row counts equally in `.explore(how="ame")`. Passing `wts` through was tried and dropped (2026-12-14): `wts=TRUE` needs the model to name a weights column, but pymer4 gives R the weights as a vector. Passing the vector fails once marginaleffects copies the data for means or slopes at chosen values, and a column name fails for slopes within groups. Fix: send R the weights by column name when they come from a column, so the R model is `lm(..., weights = disp)` and R's `wts=TRUE` works in every case. Deferred (D7).

## Sharp edges

- **`skmer` matches `X` columns to predictors by position** (13). With `X` in a different order from the formula's predictors, predictions are silently wrong. Fix: check `X`'s column names against the formula; a separate API change, deferred (D7). 13's skmer cell now says so.
- **Column names differ between MEM and AME tables** (11): `lower_CL`/`upper_CL` and `t_ratio` from emmeans for `lm`; `asymp_LCL`/`asymp_UCL` and `z_ratio` for `glm` and for any `how="ame"`; means are `emmean`, or `prob` for a logistic model. Code that reads the tables has to handle each; `.plot_explore()` does. Contrast labels differ too: emmeans writes `cyl8 - cyl6`, marginaleffects `8 - 6`. Now documented under "Labels and columns" in `.explore()`; renaming would hide R's names.
- **`by` means different things in `.emmeans()` and `.emtrends()`, deliberately.** In `.emmeans("cyl", by="am")`, `by` is R's `by`: groups kept apart, with `contrasts` comparing cyl inside each am. In `.emtrends("wt", by="cyl")`, `by` is R's `specs`: the groups whose slopes are compared, which reads naturally. So `.emtrends()` cannot pass R's `by`, and slope differences across a second factor go through `.explore("wt ~ cyl + am[1 - 0]")`. Eshin chose to keep this (2026-12-14) over a `.emtrends(var, marginal_var, by)` signature; both docstrings say it.
- **`.vif()` needs at least two terms** (08). 08 compared the VIFs of sum and polynomial coding for `Balance ~ Ethnicity`, one term. This is R's rule, and the `.vif()` docstring says so. `.plot_vif()` on a one-term model now draws the correlations between the design matrix's columns (from R's `cor()`) without the VIF panel, so 08 can show sum (0.63), polynomial (0.18) and treatment (-0.58) coding with it.
- **`.plot_design()` samples 20 evenly spaced rows**, which can miss a factor level or alias with a repeating design (sleep's 10-day cycle at `max_rows=10` shows only Day 9). Eshin chose to keep the sampling and document it. 08's credit data misses every African American row at 20, so its heatmaps pass `max_rows=30`.
- **Silent mistakes, which come from R:** a misspelled predictor in `at`, or a misspelled argument to `.emmeans()`, is ignored. The `.emmeans()`, `.emtrends()` and `.empredict()` docstrings now say so; checking would mean second-guessing R.
- **Nesting:** with `at=` on a `factor()` term, R doesn't find factors nested within the kept levels, as it does for a declared factor, so the means can differ (documented in `.emmeans()`).
- **`factor()` of decimals of 100,000 or more** gives a `KeyError` with `how="ame"`.
- **Column names:** `y ~ . - group` raises the reserved-name error though `group` is excluded. Means and conditions of columns named `response`, `df`, `newdata`, `conf_low`, `std_error` or `p_value` fail with R's errors under `how="ame"`.
- **Inputs that fail as R or earlier versions did:** `y ~ . + (1|g)` in `.explore()`; tuples or polars Series in `at=`; `at=` on `cut()` terms; quoted levels inside `factor()` in a formula.

## Fixed in the notebooks (class repo, 2026-12-15)

- Every notebook uses the plot methods; the helper cells and their "`pymer4` doesn't draw plots yet" text are gone. New plots: 07 `m5.plot_explore()`; 08's "Your turn" hint; 10's slopes by species and sex, the three-way prediction plot and `Income ~ Student`; 11's OLS predictions outside 0-1, age slopes by sex, the probability difference and MEM odds ratios by age; 12's `plot_varying()` both ways and `temperature ~ recipe`.
- The text next to each plot describes R's panels, the VIF lines and the scaled design heatmap.
- **12, step 3** no longer calls the temperature slopes "near-zero": their SD is about 0.04 per degree, about 2 angle units across 50°, and the case for dropping them is the singular, non-converged fits and correlations near ±1. `m_cake_add` is said not to converge; "repeated measures ANOVA" now says temperature is a linear trend; "Partial Pooling" is now "No Pooling"; simpson has 11 rows.
- 08's heatmaps show 30 rows so African American rows appear; its sum-coded columns are named (`Ethnicity1` African American, `Ethnicity2` Asian).
- The challenge's setup cell imports `marimo as mo`; before, every text cell failed.
- 08's jointtest text is correct: `anova()`/`aov()` are sequential (Type I) under any coding; Type III needs `car::Anova(type=3)` with sum or polynomial coding.
- 10 explains the estimate column and t vs z intervals; 10, 11, 12 and the challenge explain emmeans' "involvement in interactions" note. 11 says MEM and AME differ in their intervals (t vs z), not their estimates.
- 13's Ridge-best uses RidgeCV's alpha; the challenge's leftover solution code, wrong deadline, "cat experiment" and `compare()` ordering claim are gone.
- 07, 08 and 12 read data from paths built with `mo.notebook_dir()`, so they run from any folder.
- **Layout** (class repo `4fafd9e`): every notebook is at the root, numbered in teaching order: 01-08 (from `previous-weeks/`), then 09-parameter-inference, 10-marginal-effects, 11-logistic-regression, 12-mixed-models, 13-odds-and-ends and the challenge. Notebook numbers in this report follow that layout.
- **Early-week notebooks that failed to run** (`d96011c`): 01, 03 and 04 had no `import marimo as mo`, so every text cell failed; 06's cross-validation cell used `np`, `plt` and `penguins`, which no cell defined; 03 and 04 passed polars DataFrames to seaborn, which the current polars and seaborn reject (now `.to_pandas()`, as 03's text recommends); 04's count plot put the missing sex into `order=`. All run clean now.
- Commits: class repo `562af09` (snapshot config and before-edit snapshots) and `ae07346` (edits and snapshots); a fresh review checked every number in the new text against R's output.

## Fixed after porting: plotting and names (pymer4 `46667b2`..`8d77fbe`, 2026-12-15)

- **Plots** (07, 08, 11, 09, 12). The notebooks' seaborn helpers became model methods, each returning a seaborn `FacetGrid` and calling a function in `pymer4.plots` that takes the table:
  - `.plot_resid()` replaces `plot_resid(model)`: R's own residual plots (`plot.lm()` for `lm`/`glm`, lme4's for `lmer`/`glmer`), with R's labelled rows;
  - `.plot_design()` replaces `plot_design(model)`: each column coloured by value ÷ its largest |value|, term brackets and factor codings over the columns, 20 evenly spaced rows labelled with their `.data` row (`max_rows=None` for all), formula, N and group counts in the title;
  - `.plot_vif()` replaces `plot_vif(model)`: VIF bars with lines at 5 (orange) and 10 (red), beside the correlations between design-matrix columns;
  - `.plot_explore()` replaces `plot_explore(table, x, hue)`: takes an `.explore()` formula or the last table, handles MEM and AME columns, draws numbers R returns as factors as a line, and ratios on a log axis with a line at 1;
  - `.plot_boots()` replaces `plot_resamples(model)`: one histogram per statistic with its own bins, two to a row;
  - new: `.plot_fit()` (forest plot; `exponentiate=True` for odds ratios) and `lmer.plot_varying()` (caterpillar plot of offsets or, with `which="params"`, coefficients, one panel per group and term, two to a row; reference lines only for terms with a fixed effect, which fixed a crash on 12's `dummy()` model).

- **Convergence message** (12): non-converged `lmer` fits print `Convergence status: FALSE (gradient: NA)` instead of R's raw object.
- **`compare()` names the models** (D4): its first columns, `model` (1, 2, ... as `pretty=True` numbers them) and `formula`, follow R's row order, so students no longer match rows by `npar`.
- **`.jointtest()` column `term`** (D5), as in every other table, instead of R's `model term`.
- **`lmer.fixef` is R's `fixef()`** (D6): an alias of `.params`. Each group's coefficients are `.varying_params` only. A breaking change, noted in "What's New".

## Fixed after porting (pymer4 `3b91c26`, the follow-up, group 2 and faster fitting)

- `interaction=` in `.emmeans()` compared every contrast with every other; it now compares each contrast across the levels of `by`, so two or more `by` predictors work.
- `.explore("trt_vs_ctrl(g)")` and `"del_eff(g)"` failed with `how="mem"`; an unknown contrast method now raises the same error with both methods.
- `skmer` failed in cross-validation with a pandas DataFrame (it was pandas, not polars).
- `compare()` of mixed models no longer leaves R's "failed to find model names" warning.
- `.params` having only estimates is now in the model class docstring, and `.explore()` documents its MEM and AME labels and columns.
- Levels that are numbers no longer need quotes in `.explore()` contrasts: `am[1 - 0]`.
- `.design_matrix` is available before the model is fit (R's `model.matrix()` of the formula and data), instead of returning `None`.
- `.diagnostics` no longer repeats statistics: `R2`, `R2_adjusted` and `Sigma` (`performance`'s names) replace `r_squared`, `adj_r_squared` and `sigma`.
- `.varying_spread_corr` leaves out `conf_low` and `conf_high` when R gives no intervals.
- Odds ratios as a table: the `glm`/`glmer` `.summary()` docstrings and the glmm tutorial point to `tidystats.fixed_effects(model, exponentiate=True)`.
- Range syntax in `.explore()`: Eshin chose to keep listing values (`age[0, 10, ..., 80]`); no change.
- `.fit()` takes about 12 ms per `lm` fit, down from 40-48 ms: `.result_fit` comes from `broom::tidy`/`broom.mixed::tidy`, and `.result_fit_stats`, `.diagnostics` and `.design_matrix` are computed on first read. 09 keeps 500 shuffles.
