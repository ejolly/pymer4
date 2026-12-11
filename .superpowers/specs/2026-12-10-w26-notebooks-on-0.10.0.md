---
status: approved
size: project
---
# Course notebooks (w26) on pymer4 0.10.0

## Intent
Eshin teaches 201B with these marimo notebooks. They were written for bossanova, then partly ported to pymer4's unified `model` class, which is not on the `0.10.0` branch. They should work with the `lm`, `glm`, `lmer` and `compare()` that 0.10.0 ships, so the course can be taught with pymer4. Porting them also shows what pymer4 still lacks for teaching.

The marginal-effects lessons matter most. They teach students to question a model with short formulas, `.explore("Income ~ Student")`, instead of learning the arguments of emmeans. pymer4 gets its own `.explore()` so they still can.

## Goals
- All eight model notebooks run top to bottom in pymer4's pixi environment with no failing cell.
- Every number in the prose matches what R gives.
- `.explore()` answers the marginal-effects questions the notebooks ask, with every number from R.
- Small pymer4 changes remove the other sharp edges that would need workarounds in the notebooks.
- A written list of what pymer4 still lacks.

## Non-goals
- The `w27/labs` notebooks. They cover the same material and come next, reusing this work.
- Plot methods, permutation inference or cross-validation in pymer4.
- `.explore()` forms the notebooks don't use (listed under change 4).
- How students install R and pymer4. `pyproject.toml` and `README.md` in the class repo still describe a `uv` setup with bossanova. That must be solved before class, separately.
- Weeks 1-6 notebooks and `helpers.py`, which use neither library.

## Anti-goals
- Trusting bossanova's numbers. It had statistical errors, so its output only shows which question a cell asks.
- Students importing from `pymer4.tidystats` or writing R.
- pymer4 computing a statistic that R does not return.

## Approaches
- **A. Change pymer4 first, then port (chosen by Eshin).** Clean student code, and each notebook is ported once.
- **B. Port to 0.10.0 as it is.** No API changes, but every fit takes two lines, two lessons need workarounds, and notebooks are edited again after any later fix.
- **C. Build plots and permutation first.** The most complete notebooks, but a separate, larger project that delays them.

**Means, slopes and `.explore()`:**
- **A. Split, plus `.explore()` (chosen by Eshin).** `.emmeans()` always gives means and `.emtrends()` always gives slopes, as in R. `.explore()` picks between them, so users don't have to. Existing `.emmeans("x")` code for slopes changes meaning.
- **B. `.explore()` beside today's `.emmeans()`.** No code breaks, but two methods choose for the user, and `.emmeans()` still can't give means at chosen values.
- **C. emmeans' own formulas** (`pairwise ~ species | sex`). Nothing to parse, but they can't hold values: R silently ignores the values in `~ wt[c(2, 3)]`.

**Average marginal effects (AME):**
- **A. R's `marginaleffects` (chosen).** Correct for any model pymer4 fits. Adds one dependency.
- **B. emmeans only.** Enough for notebook 03's `survived ~ age*sex`, where estimates and standard errors agree with marginaleffects. It fails on ordinary larger models. On `survived ~ age*sex + fare + pclass`, the AME of `age` needs a grid of 116,160 rows and runs out of memory, and averages at chosen ages come out wrong with no error (0.369 at age 20; brute force and marginaleffects give 0.468).

## Part 1: pymer4 changes

### 1. `.fit()` returns the model
`lm`, `glm`, `lmer` and `glmer` return `self`, as scikit-learn estimators and `skmer` do. `.fit(summary=True)` still returns the summary table.

A notebook cell ending in `m.fit()` now shows the model's one-line description. Seven cells in the docs do this: `faqs`, `quickstart`, `01_lm` and four in `03_lmms`. Re-run those notebooks.

### 2. `.jointtest()` returns its table
It returns `.result_jointtest`, for every model class and for the `.anova()` alias, with `auto_ss_3` true or false. Versions before 0.9 did this too. `summary=True` still returns the formatted table.

### 3. `.emmeans()` gives means, `.emtrends()` gives slopes
**`.emmeans()`** passes every request to `emmeans::emmeans()`. A continuous predictor gets the mean at its average, or at the values given in `at`. Factors and continuous predictors can be combined, e.g. `emmeans(["Student", "Income"], at={"Income": [20, 50]})`; the `TypeError` for mixing them goes.

**`.emtrends(var, by=None, p_adjust="auto", type="response", normalize=False, infer=None, weights="equal", **kwargs)`** calls `emmeans::emtrends()` and stores its table in `.effects`. With no `by` and no `contrasts`, it passes `specs = ~1`, so there is one overall row, and R's constant `1` column is dropped. `contrasts`, `interaction` and `at` work as in `.emmeans()`.

**`type` in `.emtrends()`.** `"response"` (default) gives slopes in the units of `y`; `"link"` gives them on the scale the model was fit on:

| Model | `"response"` | `"link"` |
|---|---|---|
| `y ~ x` (`lm`, `lmer`) | units of `y` | the same |
| logistic (`glm`, `glmer`) | probability | log-odds |
| `log(y) ~ x` (`lm`, `lmer`) | units of `y` | log units |

R's `emtrends()` ignores `type` without a message, and its default is the link scale. `"response"` passes `regrid = "response"`, but only when emmeans has recorded something to convert: a link, or a transformed outcome such as `log(y)`. Regridding an ordinary `lmer` would leave the slopes alone and lower their Satterthwaite df (cake: 250 to 16). For an `lmer` of `log(y)` there is something to convert, so R's lower shared df applies and intervals are wide; the docstring recommends `type="link"` for testing those slopes. The docstring also says that response-scale slopes hold at the predictor's mean, or at the value in `at`, because the curve bends. A `regrid` the user passes is used as given.

**`infer`**, on both, is R's argument: `True`, `False`, or a pair for intervals and tests. `None` keeps today's behaviour: intervals for means and slopes, intervals and tests for contrasts.

`lmer` and `glmer` pass Satterthwaite df to both, as `.emmeans()` does now.

**This breaks code quietly.** `.emmeans("Income")` returned a slope and will return a mean; only the column names differ. It goes first in the 0.10.0 release notes. In this repo, the calls to change are in `test_lm.py`, `test_lmer.py`, `test_missing_data.py`, `quickstart.ipynb` and `02_categorical.ipynb`.

### 4. `.explore()`
`.explore(formula, how="auto", type="response", p_adjust="auto", weights="auto")` returns a table and stores it in `.effects`.

Left of `~` is what to estimate. Right of it are conditions, joined with `+`.

| Formula | Gives |
|---|---|
| `"x"` | slope of `x` |
| `"x[20, 50]"` | means at those values of `x` |
| `"x ~ x[20, 50]"` | slope of `x` at those values of `x` |
| `"g"` | mean of each group |
| `"g[A, B]"` | means of those groups |
| `"g[A - B]"`, `"g[A - (B + C)/2]"` | that contrast |
| `"pairwise(g)"` | R's contrast method of that name: `pairwise`, `revpairwise`, `consec`, `poly`, `eff`, ... |
| `"... ~ h"` | within each level of `h` |
| `"... ~ z[20, 50]"` | at those values of `z` |
| `"... ~ h[C - D]"` | the difference in it between `C` and `D` |

**Reading the formula.** Split at `~`, then parse each side with Python's `ast`. Every form is valid Python, so pymer4 has no parser of its own. A contrast becomes coefficients by giving each level a unit vector and doing the arithmetic. A trial version of the parsing took about 40 lines.

**Names.** Level names that are not plain words need quotes: `Ethnicity["African American" - Asian]`, `cyl["6" - "4"]`. A level the factor does not have raises an error listing its levels. Subtracting bare numbers (`age[40 - 20]`) raises an error, because Python would read it as one value, 20.

**Factor or continuous** is decided by `_factor_columns()`, as `.emmeans()` does now.

**`how="auto"`** (default, chosen by Eshin) is `"ame"` for `glm` and `glmer`, whatever their family, and `"mem"` for `lm` and `lmer`. Either can be asked for by name on any model. So for `glm` and `glmer`, `.explore()` and `.emmeans()` give different numbers by default: people as they are in the data, against one typical case. The docstring says so.

**`how="mem"`** uses emmeans: other continuous predictors at their means, factor levels weighted equally.

| Request | R call |
|---|---|
| means | `emmeans(m, ~g, by = , at = )` |
| slopes | `emtrends(m, ~h, var = "x")`, or `~1` |
| named contrast | the same with that method, so its default p-value adjustment applies |
| bracket contrast | the same with a coefficient vector; for a difference of differences, one vector over the cells of both factors, within any other conditions |

**`how="ame"`** uses marginaleffects: predict for every row with the named variables set to each requested value, then average.

| Request | R call |
|---|---|
| means | `avg_predictions(m, variables = list(...), by = ...)` |
| slopes | `avg_slopes(m, variables = "x")`; within groups, every row is set to each group (`datagrid(grid_type = "counterfactual")`) |
| contrasts | the same with `hypothesis =` the coefficients; for a named method, emmeans' own (`pairwise.emmc()`, ...) |

**`type`.** `"response"` (default) and `"link"` mean what they do in `.emmeans()` and `.emtrends()`, so `"mem"` returns exactly what those methods return. For a logistic model:

| Request | `"mem"` | `"ame"` |
|---|---|---|
| means | probabilities | probabilities |
| slopes, and contrasts between slopes | change in probability | change in probability |
| contrasts between means | **odds ratios** | **differences in probability** |
| difference of differences | ratio of odds ratios | difference in probability differences |

With `type="link"` all of these are log-odds. Contrasts between means differ because each package's default is kept: emmeans gives ratios, marginaleffects differences. A `log(y)` model's `"mem"` contrasts are ratios too. R relabels a ratio, so `sex[male - female]` gives a row named `male / female`. The docstring states this, and shows how to get a difference in probability for a typical case: `.emmeans("sex", contrasts={"male - female": [-1, 1]}, regrid="response")`.

marginaleffects converts links but not a transformed outcome, so `"ame"` for `log(y)` stays in log units. The docstring says so.

**Columns.** For means and slopes, both `how` values return the same columns in the same order, with emmeans' names. Contrasts between means of a `glm` or `glmer` have `odds_ratio` (or `ratio`) and `null` under `"mem"`, and `estimate` under `"ame"`. AME results are z-based, so they use the names emmeans gives z-based results:

| marginaleffects | Column |
|---|---|
| `estimate` | means: emmeans' name for that model and scale (`prob`, `rate`, ...), and `emmean` for `lm` and `lmer`; slopes: `<x>_trend`, e.g. `age_trend`; contrasts: `estimate` |
| `std.error` | `SE` |
| `df` | `df` (infinite) |
| `conf.low`, `conf.high` | `asymp_LCL`, `asymp_UCL` |
| `statistic`, `p.value` | `z_ratio`, `p_value` |

marginaleffects' other columns (`s.value`, `term`, ...) are dropped, as are its tests of means against zero, which emmeans does not give. The renaming happens in `.explore()`; the `tidystats` wrappers return R's tables. On an `lm` or `lmer`, `"mem"` is t-based, so its columns are `lower_CL`, `upper_CL` and `t_ratio`, as in R.

**Inference.** Means have intervals; slopes and contrasts have intervals and tests. Under `"ame"`, marginaleffects uses z rather than t and does not adjust p-values.

**Intervals of `"ame"` means (chosen by Eshin).** For `glm` and `glmer` they are computed on the link scale and converted, with marginaleffects' `hypothesis` and `transform` arguments, as emmeans does. marginaleffects' default, the mean ± 1.96 SE, can leave 0–1: in notebook 03 it does for 5 of 10 intervals. The means, standard errors, slopes and differences are unchanged.

**`weights`.** How levels of the other factors are averaged, as in emmeans: `"equal"` (the default under `"mem"`), `"proportional"` or `"cells"`. `.emmeans()` and `.emtrends()` take the same argument. Under `"ame"` each row keeps its own values, so there is nothing to choose and anything but `"auto"` raises an error. A model's own `weights` never weight the averages of `"ame"`, as in R.

**`p_adjust`.** Under `"mem"` it works as in `.emmeans()`. Under `"ame"`:
- `"auto"` and `"none"` leave p-values as marginaleffects gives them. So by default `pairwise(g)` is Tukey-adjusted for `lm` and `lmer` and unadjusted for `glm` and `glmer`.
- `"holm"`, `"bonf"` and `"fdr"` use R's `p.adjust()`, separately within each combination of the conditions right of `~`, as emmeans does. Only p-values change, not intervals.
- Anything else, such as `"tukey"`, raises an error that names these three and points to `how="mem"`.

The docstring says all of this.

**Mixed models.** `"mem"` averages the inputs and then predicts: one typical case, with random effects at zero. `"ame"` predicts for every row in its own fitted cluster (marginaleffects' default) and then averages. For a linear mixed model with random intercepts the two handle clusters alike. For a GLMM they differ for two reasons, people and clusters. A simulated `y ~ x + c + (1 | g)`, probabilities for the two levels of `c`:

| | Random effects at zero | Averaged over fitted clusters |
|---|---|---|
| `x` at its mean | 0.656, 0.787 (`"mem"`) | 0.604, 0.716 |
| each row's `x` | 0.642, 0.767 | 0.599, 0.706 (`"ame"`) |

The docstring explains both reasons. It also says that `"ame"` describes the clusters in the data, not new ones, and that its standard errors leave out uncertainty in the random effects. That is the default for `glmer`. R's warning about this is kept. There is no option to mix the two: random effects in `"mem"` would no longer describe a typical case or match `emmeans()`.

**Not included:** more than one variable left of `~`, a named method combined with a contrast on the right, `range()` and `quantile()`. Each raises an error saying so.

### 5. marginaleffects
Add `r-marginaleffects >=1.0.0,<2` to the pixi dependencies and `"marginaleffects"` to `check_rlibs`. Checked: version 1.0.0 resolves with the current lock file on both platforms, changes no existing package, and brings in `r-checkmate`, `r-formula` and `r-rcppeigen`.

New `tidystats/marginaleffects.py` wraps `avg_predictions()`, `avg_slopes()` and `datagrid()`.

marginaleffects refuses data with columns named like those of its results, e.g. `group`, `term`, `contrast`, `estimate` or `by`, even if the model does not use them. The wrappers pass it only the formula's columns, with its `set_modeldata()`, so unused columns do not matter. If the formula uses such a name, `"ame"` raises an error that names the column and `how="mem"`. It raises the same error for names marginaleffects mistakes for its own variables, which give wrong numbers with no error: `type` and names starting with `contrast` (every average slope), and `model`, `unique`, `idx`, `DT1` and `rowid_dedup` (means and conditions of that column). Nothing is shown when the model is created, because everything except `"ame"` works and a warning there would be noise. `.explore()` does not switch to `"mem"` by itself: the quantity it returns should not depend on a column's name.

`tidystats/stats.py` gains a wrapper for `p.adjust()`. CLAUDE.md's Satterthwaite exception gains: "`explore(how="ame")` uses marginaleffects' z tests."

### 6. `.set_factors()` and `.set_contrasts()` return the model
They return `self`, as scikit-learn's `set_params()` does, so `lm(f, d).set_factors({...}).fit().params` works. Notebook 08 teaches this chaining. `.unset_factors()` does the same, for consistency.

### Documentation
- `.explore()`: the formula table, MEM and AME in plain words, links to the R functions, and runnable examples. The examples include quoted level names (`cyl["6" - "4"]`, `Ethnicity["African American" - Asian]`), the sign of `pairwise(sex)` against `sex[male - female]`, and the same question with `how="mem"` and `how="ame"`, including odds ratio against difference in probability.
- `.emmeans()` and `.emtrends()` docstrings (base and `lmer`) point to each other and to `.explore()`. `.emmeans()` says that a continuous predictor gets a mean, not a slope.
- `quickstart.ipynb` and `02_categorical.ipynb`: slopes use `.emtrends()`, and quickstart introduces `.explore()`. Re-run both.
- The new return values in each docstring.
- `docs/pages/new.md`, 0.10.0 section: one entry per change.

### Tests
Each compares with the direct R call. Existing tests that get slopes from `.emmeans()` move to `.emtrends()`, and the one for the mixed-type `TypeError` is deleted.

| Test | Compares with |
|---|---|
| `test_fit_returns_model` (lm, glm, lmer, glmer) | the returned object is the model; no R call |
| `test_jointtest_returns_table` (lm, lmer) | `emmeans::joint_tests(m)` |
| `test_emmeans_means_at_continuous_values` (lmer) | `emmeans(m, ~temperature, at = list(temperature = c(175, 225)))` with Satterthwaite df |
| `test_emtrends_overall_slope` (lm) | `emtrends(m, ~1, var = "Income")` |
| `test_emtrends_by_factor_with_infer` (lm) | `summary(emtrends(m, ~Student, var = "Income"), infer = TRUE)` |
| `test_emtrends_type` (logistic glm; lm of `log(mpg)`; lmer) | glm: default against `emtrends(m, ~sex, var = "age", regrid = "response")`, `type="link"` against the same without `regrid`; lm: default against `regrid = "response"`; lmer: default against plain `emtrends()`, df included |
| `test_explore_mem_matches_emmeans` (lm; one case per formula row) | the `emmeans()`, `emtrends()` or `contrast()` call for that row |
| `test_explore_mem_response_scale` (glm, `how="mem"`) | `emmeans(m, ~sex, at = list(age = 30), type = "response")`; `summary(contrast(emmeans(m, ~sex), list(c(-1, 1))), type = "response")`, an odds ratio; `emtrends(m, ~1, var = "age", regrid = "response")` |
| `test_explore_mem_satterthwaite` (lmer) | `emtrends(m, ~recipe, var = "temperature")` with Satterthwaite df |
| `test_explore_ame_matches_marginaleffects` (glm, two continuous predictors; means, means at values, contrast, slope, slope by group; plus `sex` on a glmer, `survived ~ age*sex + (1 \| pclass)`) | the `avg_predictions()` or `avg_slopes()` call for that case |
| `test_explore_ame_differs_from_mem` (glm, `survived ~ age*sex`, 714 rows; `sex`, `age`) | `how="mem"` and the default against their emmeans and marginaleffects calls; also that the two differ and have the same columns. In R: `sex` 0.765, 0.204 (MEM), 0.761, 0.209 (AME); `age` slope 0.00003 (MEM), -0.00087 (AME) |
| `test_explore_ame_p_adjust` (glm, `survived ~ sex * pclass + age`; `"pairwise(pclass) ~ sex"`, `p_adjust="holm"`) | `p.adjust(p, "holm")` within each sex, on the p-values of the `avg_predictions()` contrasts |
| `test_explore_ame_intervals` (glm, `survived ~ age * sex`; `"sex ~ age[5, 80]"`) | `avg_predictions()` with `hypothesis =` the averages in log-odds and `transform = plogis` |
| `test_explore_formula_errors` (lm) | unknown level and `age[40 - 20]` raise; no R call |
| `test_set_factors_and_contrasts_return_model` (lm) | the returned object is the model; no R call |

## Part 2: the notebooks

### Where the work happens
The class repo at `class-notebooks/w26`, folder `201b-w26-wk08-lab-201b-ghct-08-models`, branch `pymer`. It is separate from the pymer4 repo, which ignores it. Start from Eshin's uncommitted edits to 07 and 08 and keep his structure: three ways to center a predictor in 07, and `lm` in place of `model`.

Order: 07, 08, 02, 03, 01, 04, 05, `challenge.py`.

### Conventions

| In the notebooks now | Becomes |
|---|---|
| `model(f, d)` | `lm(f, d)`; `glm(f, d, family="binomial")`; `lmer(f, d)` |
| `.infer().params`, or `.params` where the text discusses SE, t or p | `.result_fit` (columns `std_error`, `conf_low`, `conf_high`, `t_stat`, `df`, `p_value`) |
| `.params` where only estimates matter | `.params` |
| `.infer(how="boot", seed=0)` | `.fit(conf_method="boot", seed=0)`; resamples are in `.result_boots` |
| `.designmat` | `.design_matrix`, after `.fit()` |
| `.diagnostics["rsquared"]` | `.diagnostics["r_squared"]` |
| `.varying_spread` | `.varying_spread_corr` |
| `.exponentiate()` | `.summary(exponentiate=True)` |
| `.metadata` | rows used, `.diagnostics["nobs"]`, next to the data's row count |
| `treatment(g, ref="B")` | `.set_factors({"g": ["B", "A", "C"]})`; the first level is the reference |
| `sum(g)`, `poly(g)` | `.set_contrasts({"g": "contr.sum"})`, `"contr.poly"` |
| 07's `.set_transforms()` section | polars column and formula only: `center(x)`, or `scale(x, scale = FALSE)` |
| `zscore(x)` | `standardize(x)` |
| `data=df` in a seaborn call | `data=df.to_pandas()`; seaborn 0.13 rejects polars 2 |

`.design_matrix` and `.vif()` need a fitted model, so lessons that inspect them first will fit first. The text should say why the order is still "look at these before interpreting estimates".

### `.explore()` in the notebooks
The calls stay close to what is there:

| In the notebooks now | Becomes |
|---|---|
| `"Income@[20, 50, 80]"` | `"Income[20, 50, 80]"` |
| `"Student[Yes - No]"`, `"Income ~ Student"`, `"species ~ sex[male - female]"` | unchanged |
| `effect_scale="response"`, `"link"` | `type=`; `"response"` is the default |
| `how="auto"` | unchanged: AME for `glm` and `glmer`, MEM for `lm` and `lmer` |
| `.explore(...).effects`, `.explore(...).infer()` | `.explore(...)` |
| `"pairwise(g)"` | unchanged, but R subtracts in the other order (first level minus second) |

`"species ~ sex[male - female]"` gives the sex difference within each species.

**Order of ideas.** Notebook 02 has only linear models, so it teaches MEM: other continuous predictors at their means, factor levels weighted equally. Notebook 03 uses the default throughout, which is AME for its logistic model. Its text already says that pymer4 computes AME automatically, calls the age slope an "average change in survival probability", and presents `how="auto"` before comparing `"ame"` with `"mem"`. All of that stays. It also says AME is generally preferred, which stays.

**Odds ratios in notebook 03.** `explore("sex[male-female] ~ age@[0, ..., 80]", effect_scale="response")` is followed by text about differences in survival probability, so it becomes `explore("sex[male - female] ~ age[0, ..., 80]")`, whose default is differences in probability. With only `age` and `sex` in the model, this is also the typical-case difference at each age. Beside it, the same call with `how="mem"` shows odds ratios, which change by the same factor with each step in age (the interaction coefficient), while the probability differences do not. That is the notebook's point about the two scales.

**AME by hand.** Next to `explore("age")`, students compute the same number themselves: predict for everyone, nudge `age`, predict again, average the change. That matches the notebook's own explanation.

### Features pymer4 does not have
- **Plots:** short seaborn cells. Residual panels from `.fitted`, `.resid`, `.hat`, `.std_resid` and `.cooksd` in `.data`; the design matrix as a heatmap; VIF as a bar chart; resamples from `.result_boots`; predictions from `.empredict()` over a range, with its interval. They are drafts for later plot methods.
- **Permutation (01):** run the shuffle loop the notebook already shows as pseudocode, with a seed. Count how many shuffled |t| values are at least as large as the observed one, with the add-one correction. The text's formula for the smallest p-value is wrong (it gives 2/1001 = 0.000999) and becomes 1/1001.
- **Cross-validated PRE (05):** `cross_val_predict()` with `skmer` for the full model and for each model missing one predictor, on numpy arrays. Checked: tv 0.84, radio 0.70, newspaper -0.02 with 5 folds and seed 42. The negative value is a good lesson, since newspaper makes predictions worse.

### Notebook 04's conclusion
Keep the uncorrelated model, `(1 + dummy(recipe, "B") + dummy(recipe, "C") || replicate)`, for the later cells. `compare()` gives:

| Adding | p | Singular fit |
|---|---|---|
| recipe slopes, uncorrelated | .047 | no |
| their correlations | .014 | yes, with one correlation at .99 |
| temperature slopes | .62 | no |
| recipe by temperature slopes (maximal) | .99 | yes |

The summary stops saying the simpler structure "fit just as well". It says the correlated model fits better by the test, but the data can't support estimating its correlations, so the p-value is not the only criterion.

### Prose
Known corrections; the rest come out of checking each number.

| Notebook | Says | Should say |
|---|---|---|
| 02 | species means 4703, 3885, 3823 | 4688, 3871, 3810 |
| 02 | males 666 g heavier | 619 g, weighting species equally as emmeans does |
| 02 | Gentoo slope is steeper than Adelie's | 10.9 g/mm steeper, but p = .12 |
| 03 | predictions are on the log-odds scale by default | probabilities by default |
| 03 | "Income", "Rating", "being a student" in the titanic lesson | age, sex, survival |
| 03 | in OLS, AME = MEM "always" | true for `sex` here; not for the `age` slope, because the model has an interaction and emmeans weights the sexes equally (-0.0038 vs -0.0040) |
| 04 | the five-model comparison text | the section above |
| 03, 05, challenge | links to bossanova's site | pymer4 or emmeans documentation, or removed |

R's note "Results may be misleading due to involvement in interactions" prints under many `.explore()` cells. Notebook 02 explains it the first time.

## How we know it works
1. `pixi run ok` passes, then `pixi run tests-all`.
2. Each notebook exports with `marimo export html`, run from the notebook's own folder, with no failing cell. "Your code here" cells stay empty.
3. Each number in the prose is compared with the cell output beside it.
4. Each kind of estimate in the tables above is compared with a direct R call, and AMEs with brute-force predictions.

## Gaps to record for later
Goes in `.superpowers/reports/2026-12-10-teaching-gaps.md`, updated while porting.
- **Plots:** residuals, design matrix, VIF, resamples, marginal effects.
- **Permutation inference** and **cross-validated PRE per term**.
- **`.explore()` forms left out** (change 4).
- **Silent mistakes, which come from R:** a misspelled predictor in `at`, or a misspelled argument to `.emmeans()`, is ignored.
- **`interaction` with two or more `by` predictors** fails in `.emmeans()`.
- **`.design_matrix` is `None` before `.fit()`**, with no message.
- **`skmer` fails in cross-validation when given a DataFrame;** numpy arrays work.
- **`.params` has only estimates;** students need `.result_fit` for the rest.

## Calls made here, for Eshin to check
- `.explore(how="ame")` drops marginaleffects' tests of means against zero, so both tables match (change 4).
- `.unset_factors()` returns the model too (change 6).
- 03 keeps `drop_nulls()` on every column, which leaves 182 of 891 passengers, because the worked probabilities use them. `w27` drops only missing ages.
- Notebooks get no new sections beyond the AME calculation, the permutation loop and the plot cells.
- Part 1 is committed in the pymer4 repo and Part 2 in the class repo, after Eshin approves each part. Nothing is pushed.

## Left to the builder
Plot styling, exact wording, test data, and how to split the work into steps.
