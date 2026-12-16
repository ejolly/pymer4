# What's New

*You can checkout the [development roadmap on Github](https://github.com/users/ejolly/projects/1/views/1?query=sort%3Aupdated-desc+is%3Aopen)*

## 0.10.0 (Dec '26)

### New

- `.fit()`, `.set_factors()`, `.unset_factors()` and `.set_contrasts()` return the model, so calls can be chained, e.g. `lm("mpg ~ cyl", data).set_factors("cyl").fit().params`. They previously returned `None`, so a notebook cell that ends in `.fit()` now shows the model. `.fit(summary=True)` still returns the summary table
- `.jointtest()` and `.anova()` return the ANOVA table as a polars DataFrame, and still store it in `.result_anova`. `summary=True` still returns the formatted table
- `.emtrends()` gives slopes of a continuous predictor, overall or for each level of a factor, with R's `emmeans::emtrends()`, e.g. `model.emtrends("x", by="group", contrasts="pairwise")`. Slopes are in the units of `y` by default, e.g. change in probability for a logistic model. `type="link"` gives them on the model's scale, e.g. log-odds, which is what `.emmeans("x")` gave before
- `.explore()` answers questions about a model written as short formulas, e.g. `model.explore("x ~ condition")` for the slope of `x` in each condition, or `model.explore("condition[A - B] ~ x[20, 50]")` for a difference between conditions at two values of `x`. It chooses between means and slopes for you. For `lm` and `lmer` it describes one typical case, with R's `emmeans`. For `glm` and `glmer` it averages over everyone in the data (average marginal effects), with R's `marginaleffects`; pass `how="mem"` or `how="ame"` to choose
- `marginaleffects` is a new required R package. `conda` and `pixi` install it; if you installed `pymer4` with `pip`, run `install.packages("marginaleffects")` in R
- `tidystats.avg_predictions()`, `avg_slopes()` and `p_adjust()` wrap `marginaleffects::avg_predictions()`, `marginaleffects::avg_slopes()` and `stats::p.adjust()`
- `.emmeans()`, `.emtrends()` and `.explore()` take `weights`, which sets how levels of the other factors are averaged: `"equal"` (the default), `"proportional"` to how common each level is, or `"cells"`, how common it is within each group. With `.explore()` it needs `how="mem"`
- `.emmeans()` and `.emtrends()` take `infer`, which chooses whether to show intervals and tests, e.g. `infer=True` adds p-values to means and slopes
- `.summary(exponentiate=True)` on `glm` and `glmer` models shows estimates and intervals exponentiated by R's `broom::tidy(exponentiate = TRUE)`, e.g. odds ratios for logistic models. The SE column is left out, because R gives it on the link scale
- `lm` and `glm` bootstrap confidence intervals come from R's `boot::boot.ci()`, and `conf_type` accepts `"perc"`, `"basic"`, `"norm"`, and `"bca"`
- formulas with matrix-valued terms such as `scale(x)`, `poly(x, 2)`, and `splines::ns(x, 2)` now fit
- `center()`, `standardize()`, `normalize()` and `rescale()` from R's [`datawizard`](https://easystats.github.io/datawizard/reference/index.html) are available in formulas, e.g. `lmer("y ~ center(x) + (center(x) | g)", data=data)`
- `tidystats.boot()` bootstraps any model type: `tidystats.boot_lm()` (case resampling with `boot::boot()`) for `lm` and `glm`, `tidystats.bootMer()` for `lmer` and `glmer`
- `.fit(conf_method="boot", seed=...)` seeds R's random number generator with `set.seed()` before bootstrapping, so intervals are reproducible
- `tidystats.set_seed()` and `tidystats.ngrps()` wrap R's `set.seed()` and `lme4::ngrps()`
- `tidystats.varcorr()`, `findbars()`, `get_predicted()`, `bootMer_ranef()`, `set_codings()` and `matrix_rank()` wrap `lme4::VarCorr()`, `reformulas::findbars()`, `insight::get_predicted()`, `lme4::bootMer()` over `lme4::ranef()`, `contrasts<-` and `qr()$rank`
- `.jointtest()` computes the ANOVA table and stores it in `.result_jointtest`. `.summary_jointtest()` shows it as a formatted table. `.anova()`, `.result_anova` and `.summary_anova()` still work
- new names for model results: `.diagnostics` (fit statistics), `.varying_params` (each group's coefficients), `.varying_offsets` (each group's random effects), `.varying_spread_corr` (random-effect SDs and correlations) and `.effects` (marginal estimates). The old names `.result_fit_stats`, `.ranef`, `.ranef_var` and `.result_emmeans` still work
- `pymer4.simulation` simulates datasets from a design, for teaching and power analysis. See the [simulation tutorial](../tutorials/05_simulation.ipynb)
- plots: `.plot_fit()` (estimates and intervals; `exponentiate=True` for odds ratios on a log axis), `.plot_resid()` (R's residual plots: `plot.lm()` for `lm`/`glm`, lme4's for `lmer`/`glmer`), `.plot_explore()` (a `.explore()` formula, or the last `.explore()`, `.emmeans()` or `.emtrends()` table), `.plot_varying()` (each group's offsets with intervals, or with `which="params"` its coefficients), `.plot_vif()` (VIFs beside the correlations between design-matrix columns; correlations only for a one-term model), `.plot_design()` (each column scaled by its largest absolute value, with term brackets, factor codings and `.data` row numbers) and `.plot_boots()`. Each returns a seaborn `FacetGrid` and calls a function in `pymer4.plots` that takes the table, so it also works on `tidystats` output. See the [plotting tutorial](../tutorials/07_plotting.ipynb)
- `tidystats.random_effects()` wraps `broom.mixed::tidy(effects = "ran_vals", conf.int = TRUE)` (or `effects="ran_coefs"`), and `tidystats.residual_panels()` returns the points and lines of R's residual plots
- `seaborn` is a new required dependency (`seaborn-base` and `matplotlib-base` from conda-forge)

### Changes

- `.jointtest()` and `.anova()` name the column of terms `term`, as every other pymer4 table does; R's `emmeans::joint_tests()` calls it `model term`, which `tidystats.joint_tests()` keeps
- **`.fixef` is the fixed effects**, as R's `lme4::fixef()` returns them: an alias of `.params`. It used to hold each group's coefficients, R's `coef()`, which are now `.varying_params` only. Code that reads `.fixef` for group coefficients gets the fixed-effects table instead of an error, so change it to `.varying_params`
- `.diagnostics` no longer repeats statistics that both R sources give: `r_squared`, `adj_r_squared` and `sigma` are gone; use `Sigma`, which every model type has, and `R2` and `R2_adjusted` where `performance` gives them (`lm`). Mixed models have `R2_marginal` and `R2_conditional`, and a binomial `glm` has `R2_Tjur`. A model with no residual degrees of freedom keeps `adj_r_squared` and `sigma`, since `performance` gives neither
- `.result_fit` comes from R's `broom::tidy()` (`lm`, `glm`) and `broom.mixed::tidy()` (`lmer`, `glmer`) instead of `parameters::model_parameters()`, which makes every fit faster (`lm` about 4 times). `conf_method` takes: `lm` `"wald"` (R's `confint()`) or `"boot"`; `glm` `"wald"` (R's `confint.default()`), `"profile"` (R's `confint()`) or `"boot"`; `lmer` `"satterthwaite"`, `"wald"` or `"profile"` (lme4's `confint()`, with Satterthwaite tests) or `"boot"`; `glmer` `"wald"`, `"profile"` or `"boot"`. `"normal"`, `"residual"`, `"ml1"` and `"betwithin"` are gone, and `lmer`'s `"wald"` now means lme4's normal intervals, not a t test with residual df
- numbers that change by following R: `glm` families tested with t (gaussian, Gamma, quasi) get Wald intervals from the normal distribution, as R's `confint.default()` gives them; `glmer` families with a dispersion parameter (e.g. Gamma) get lme4's normal p-values and intervals, without `df`, in a `z_stat` column; coefficients R cannot estimate (aliased terms) stay in `.result_fit` as rows of missing values
- `.fit()` no longer passes extra arguments to `model_parameters()`; an unknown argument raises `TypeError`. For `model_parameters()`' options, such as robust standard errors, call `tidystats.model_params(model.r_model, ...)`
- `.diagnostics` (`.result_fit_stats`) is computed when first read, so fits that never read it are faster. It raises a `ValueError` before the model is fit and after `.set_factors()`, `.unset_factors()` or `.set_contrasts()` until the next fit, instead of returning `None` or the previous fit's statistics
- `.fit()`, `.set_factors()`, `.unset_factors()` and `.set_contrasts()` clear `.result_boots` and `.result_emmeans`, so a plot or table never shows results from an earlier fit; refit with `conf_method="boot"` or call `.explore()` again
- `.design_matrix` is available before `.fit()`: R's `model.matrix()` of the formula and data, with the levels and codings set by `.set_factors()` and `.set_contrasts()`. `tidystats.design_matrix(formula, data)` does the same for any formula
- Summary tables of mixed models show ICC and R² (marginal and conditional) when R gives them. `glmer` tables leave out the residual error for `binomial` and `poisson` models, where lme4 always reports 1, and `glm` and `glmer` tables leave out the `df` column when every test is a z test
- `.ranef_var` and `.varying_spread_corr` leave out `conf_low` and `conf_high` when R gives no intervals, as after a default fit
- **`.emmeans()` always gives means.** `.emmeans("x")` for a continuous `x` now returns the mean outcome at the average `x`. It previously returned the slope of `x`. Old code still runs without an error, so change it to `.emtrends("x")` where you want slopes. Factors not set with `.set_factors()`, such as string columns and `factor(cyl)`, also get means, where they previously got slopes or failed
- `at={"cyl": [4, 6]}` now gives the right levels when the formula has `factor(cyl)`, in `.emmeans()`, `.emtrends()` and `.empredict()`. R's `emmeans` can round or drop those levels, and its `emtrends` returns wrong slopes for them
- calls in a formula belong to R. `factor()`, `C()`, `relevel()`, `scale()` and any other call reach R as written and change only the term they are in. See the [factors & codings tutorial](../tutorials/06_factors_contrasts.ipynb)
- `.set_factors()` and `.set_contrasts()` apply to every term that uses the column, including `lmer` and `glmer` random effects, which previously kept treatment coding. Fixed-effect estimates are unchanged, but `.ranef`, `.ranef_var` and `.varying_params` now report random-effect parameters in the requested coding
- `.fit()` raises a `ValueError` if a call in the formula discards a setting, e.g. `factor(g)` after `.set_contrasts({"g": "contr.sum"})`
- `.set_factors()` and `.set_contrasts()` keep the settings of other columns when called again, `.unset_factors("g")` clears only the settings of `g`, and `.set_contrasts()` works on string columns without `.set_factors()`
- `.show_factors()` and `.show_contrasts()` work before fitting and list every factor in the fixed effects or on the left of a random-effect bar. This includes string columns and formula calls such as `factor(cyl)`, with the levels and coding R gives them by default
- `contrasts=` raises a `ValueError` when creating a model, because R's `lmer()` applied it to the fixed effects only. Use `.set_contrasts()`, or `C()` in the formula. `.emmeans(contrasts=...)` is unchanged
- `offset=` raises a `ValueError` when creating a model. Earlier versions passed the array to R, but `.predict()` could not apply it to new data. Use `offset(o)` in the formula, where `o` is a column of the data
- changing factors or contrasts after `.fit()` requires calling `.fit()` again before `.predict()`, `.emmeans()`, `.summary()` and other methods that use the fitted model. Previously they used the old fit
- `.set_transforms()`, `.unset_transforms()` and `.show_transforms()` are removed; `.set_transforms()` raises a `ValueError` that names the replacements. Transform predictors in the formula, or add a column with `pymer4.expressions`, e.g. `data.with_columns(x_rank=rank("x"))`

  | `.set_transforms()` | In the formula | New column |
  |---|---|---|
  | `{"x": "center"}` | `center(x)` | `center("x")` |
  | `{"x": "zscore"}` | `standardize(x)` | `zscore("x")` |
  | `{"x": "scale"}`, which divided by the standard deviation without centering | `scale(x, center = FALSE, scale = sd(x, na.rm = TRUE))` | `scale("x")` |
  | `{"x": "rank"}` | use a new column: R would rank new data separately | `rank("x")` |
  | any of these with `group="g"` | use a new column: R would recompute group values on new data | e.g. `center("x").over("g")` |

- `.predict()`, `.empredict()` and `.emmeans(at=...)` take raw values of predictors transformed in the formula, and R applies the mean, SD or range of the training data. Predictions are wrong, without an error, if the transform is inside another call, e.g. `I(center(x)^2)`, because R recomputes the mean, SD or range on new data; use `poly(x, 2)` for a quadratic. For a column you added, such as `x_rank`, pass values of that column
- `.emmeans()` and `.empredict()` no longer have an `apply_transforms` argument. It is silently ignored if passed by name. In `.empredict(at, False)`, the `False` is now read as `type`
- `.data` keeps your columns and their types. `.set_factors()` no longer converts columns, there are no `_orig` columns, and `.fit()` adds only R's dotted columns, not formula terms such as `factor(cyl)`
- the attributes `.factors`, `.contrasts` and `.transformed` are removed; use `.show_factors()` and `.show_contrasts()`. `.conf_method`, `.conf_level`, `.nboot` and `.data_augmented`, which were always `None`, are removed too
- `tidystats.plutils.unmake_factors()` is removed; nothing in pymer4 used it
- `.emmeans()` defaults to `p_adjust='auto'`, which leaves the adjustment to `emmeans`: no adjustment for marginal means and trends, Tukey for one set of pairwise comparisons. In 0.9.3 everything used Sidak, so marginal-mean intervals are now narrower and pairwise p-values slightly smaller
- `.vif()` uses R's `performance::check_collinearity()`. A factor gets one row with its generalized VIF (as `car::vif()` reports) instead of one row per level. A model with one term raises a `ValueError`
- `lmer.fit()` no longer accepts `conf_method="kenward"` or `"kr"`; mixed models use Satterthwaite degrees of freedom throughout
- columns `.fit()` adds to `.data` keep R's leading dot (`.fitted`, `.resid`, `.hat`, `.cooksd`, `.std_resid`, ...), so they never overwrite data columns. They were previously named `fitted`, `resid`, etc.: `fitted` replaced any data column with that name, and the others were skipped when a data column already had their name. All `tidystats` functions keep a leading dot in R column names
- `lm` and `glm` percentile bootstrap intervals shift slightly because `boot::boot.ci()` interpolates between order statistics
- the `.fitted` column `.fit()` adds to `.data` is now R's `augment()` value for every model. For `glm` and `glmer` that is the link scale (e.g. log-odds), not the response scale. `glm.fit()` and `glmer.fit()` ignore `type_predict`; use `.predict(data, type_predict="response")` for response-scale predictions
- data with column names starting with `.` raises a `ValueError` naming those columns, because the columns `.fit()` adds from R start with `.`
- `save_model()` raises a `ValueError` for an unfitted model before writing any file
- `.design_matrix` has one row per observation used in the fit; it previously kept only distinct rows
- `.design_matrix`, `.varying_params` and `.varying_offsets` name their columns as R does, e.g. `cyl.L` instead of `cyl_L` and `C(g, contr.sum)1` instead of `C(g, contr_sum)1`, matching the terms in `.result_fit`
- `compare()` returns a polars DataFrame. `compare(..., pretty=True)` returns the great_tables table it returned before. `as_dataframe` is gone. Its first columns are `model`, each model's number as `pretty=True` numbers it, and `formula`, in R's row order: lme4 sorts mixed models by number of parameters
- `compare()` of mixed models takes `refit="auto"`. When every model is fit by REML and all share the same `model.matrix()`, as when comparing random-effect structures, it compares the REML fits with `anova(refit = FALSE)`. Otherwise lme4 refits them with ML first, as before. `refit=True` or `False` overrides this. When it compares the REML fits, a note says so in the first model's log and in the table's subtitle
- bootstrapping an `lm` or `glm` refits each resample with the model's `terms()`. Data-dependent formula transforms such as `scale(x)` and `poly(x, 2)` keep the values they took on the original data, the same values `predict()` uses. Previously each resample recomputed them, so those coefficients meant something different in every resample. `tidystats.boot_lm()` also returns each coefficient's bootstrap standard error as `std_error`, from `broom::tidy()`
- a message R repeats within one method call appears once in `r_console`, such as lme4's convergence warning, which lmerTest's Satterthwaite refit emits a second time
- `glm.fit()` and `glmer.fit()` no longer take `exponentiate`, so `.result_fit`, `.params`, `.varying_params`, `.ranef` and `.result_boots` stay on the link scale. For exponentiated estimates, use `.summary(exponentiate=True)`, which also exponentiates bootstrap intervals, or `tidystats.fixed_effects(model, exponentiate=True)` for R's table with its own non-bootstrap intervals. For `.varying_params` and `.ranef`, apply `expressions.logit2odds()`. Positional arguments shift by one: `fit(True)` now means `summary=True`
- `.jointtest(auto_ss_3=False)` returns R's `anova()` table in the format of `broom::tidy()`: a `term` column, then e.g. `df`, `sumsq`, `meansq`, `statistic` and `p_value` for `lm`. It previously had R's column names and no term names
- `.empredict()` stores its result in `.effects`, replacing any earlier `.emmeans()` or `.emtrends()` result, as they replace an earlier `.empredict()` result
- `summary` is the first argument of `.jointtest()` and of every model's `.fit()`
- models saved by earlier versions load for reading only, with a warning. `.data`, `.r_model` and results such as `.result_fit` are as they were saved, but `.fit()` and methods such as `.summary()` and `.predict()` raise a `ValueError`; create the model again from the original data to use them. Tables saved after `fit(exponentiate=True)` stay exponentiated
- pymer4 sets R's `warn` option to 1 when it is at R's default of 0, so R prints each warning as it occurs and the model whose call raised it logs it
- `load_dataset()` drops the names `"sleepmissing"` and `"credit-mini"`, which had no data file, and adds lme4's `"cake"` dataset
- `.link` is now the link R uses, e.g. `"logit"` for a binomial model, not `"default"`. Summaries show it

### Fixes

- missing values in numeric columns reach R as `NA` instead of `NaN`, which `factor(x)` in a formula turned into an extra level
- integer columns of every polars type reach R as numbers. Some, such as `UInt32`, previously became text and were treated as categories. IDs beyond 2^53 still become text so that no two are merged
- new data for `.predict()` can hold plain values for columns set as factors, e.g. the integer `4` for `cyl`; R previously rejected them
- `lmer.anova()` and `lmer.emmeans()` keep Satterthwaite degrees of freedom on data with more than 3000 rows. Both previously fell back to asymptotic tests because pymer4 passed the arguments that lift `emmeans`' row limit under names R ignores
- `lm.fit()` and `glm.fit()` pass `parallel`, `ncpus`, and `conf_type` to the bootstrap instead of silently ignoring them
- bootstrapping a weighted `lm` or `glm` resamples the weights with their rows; replicates previously kept them in their original order
- `lmer` and `glmer` summaries after `.fit(conf_method="boot")` report the number of bootstrap iterations run; they previously always said 1000
- bootstrapping an `lm` or `glm` with an aliased coefficient no longer fails
- `.summary(exponentiate=True)` after a bootstrap fit exponentiates the bootstrap intervals, so they match the estimates' scale
- `compare()` of mixed models reports AIC, BIC, and log-likelihood from the fits R compares (ML refits, or the REML fits when `refit` says so), on the correct rows for any argument order. It also accepts `lm`/`glm` and `lmer`/`glmer` models mixed in any order
- `tidystats.simulate()` works for `glm` models
- `lmer.diagnostics` fills `AICc`, `ICC`, `R2_conditional`, `R2_marginal`, and `RMSE` for REML fits; they were missing because pymer4 asked `performance::model_performance()` for ML statistics
- `compare()` stores R's messages, such as lme4's refit with ML, in the first model's log instead of whichever model last called R
- a data column named `_row` no longer breaks `.fit()`
- `.summary()` of a gaussian-family `glm` or `glmer` model no longer fails; its table labels the t statistics it reports
- fitting an `lmer` model no longer leaves R warnings about unused arguments in its log, which appeared after the next R call, e.g. bootstrapping
- the `show_odds` argument of `summary_glm_table()` and `summary_glmm_table()` raised `AttributeError`; it is now `exponentiate` and works
- `tidystats` functions convert pymer4 models passed as keyword arguments, and lists of booleans become R logical vectors
- `tidystats.fixef()` and `ranef()` accept pymer4 models, and the functions in `tidystats.multimodel` raise a clear `TypeError` for unsupported inputs
- R messages go to the `r_console` of the model whose method is running, instead of the most recently created model; `anova(verbose=False)` no longer raises
- docstrings across the package list every argument and return value and correct several wrong defaults and types
- `.jointtest(summary=True, auto_ss_3=False)` no longer fails
- `.diagnostics` always has the statistics from `performance::model_performance()`. Some `lm` and `glm` models, often weighted ones, lost `AICc`, `R2`, `RMSE` and `Sigma`, and models without an AIC, such as `quasipoisson`, failed at `.fit()`
- `lmer.jointtest(jointtest_kwargs=...)` keeps Satterthwaite degrees of freedom
- summary tables show a p-value of exactly 0 as `<.001` instead of leaving it blank
- `.empredict()` and `.emmeans()` accept numpy integers, floats and booleans in `at`, alone or in a list, e.g. `{"x": np.mean(x)}`. So does `.simulate()` for the number of simulations
- `lmer()` and `glmer()` fit formulas such as `diag(x | g)`, for which `broom.mixed` cannot calculate confidence intervals of the random effects; `.varying_spread_corr` leaves those blank
- a model counts as fitted only if `.fit()` finishes, instead of also when it fails partway
- `.summary()` works for an `lm` with as many parameters as rows, whose AIC is infinite, and shows missing standard errors as blanks instead of "None". A statistic of exactly 0 in a summary header shows as 0 instead of "null"

### Development

- declare `r-boot`, `r-datawizard` and `r-reformulas` as dependencies; `check_rlibs()` checks every R package pymer4 calls
- bootstrap and profile tests are marked `slow`: `pixi run tests` skips them and `pixi run tests-all` (CI) runs everything
- `pixi run docs-execute` re-runs the docs notebooks in place

## 0.9.3 (Dec '26)

### New

- [#146](https://github.com/ejolly/pymer4/issues/146) `lmer` and `glmer` accept optimizer settings at creation through `control`, either a dict (e.g. `control={'optimizer': 'bobyqa'}`) or the output of `tidystats.lmer_control()` or the new `tidystats.glmer_control()`. `.fit()` now raises an error when given `control` instead of silently ignoring it

All model classes gain the following new private attributes for convenience:  
- `._init_kwargs` to track initialization arguments passed to `lm(), lmer()`, etc in R  
- `._REML` to track whether REML or ML estimation was used (`lmer` models only)
- `._report` the string printed by the `.report()` method (which returns `None`) 

### Fixes

- [#153](https://github.com/ejolly/pymer4/issues/153) all models now properly support R keyword arguments at initialization time, which is most useful for controlling REML vs ML estimation in `lmer` models, i.e. `lmer('y ~ x + (1|group)', data=data, REML=False)`  
- [#152](https://github.com/ejolly/pymer4/issues/152) `lmer.fit()` and `glmer.fit()` document every supported `conf_method` and raise a clear error for unsupported ones; summary tables report the confidence-interval method actually used instead of always *parametric*; `glmer` docs cover the Laplace approximation and `nAGQ`
- `fitted`, `resid`, `hat`, and other columns `.fit()` adds to `.data` now line up with the correct rows when data have missing values; rows that R drops get nulls
- `lmer` and `glmer` models no longer fail when a factor predictor has missing values
- refitting a model replaces the columns it added to `.data` instead of keeping those from the previous fit
- factors now always reach R as *unordered*; recent `polars` versions made them ordered, which silently switched R to polynomial contrasts
- `set_factors()` and `unset_factors()` work with missing values and recent `polars` versions
- `.emmeans(at=...)` no longer fails on models that never had `set_transforms()` called
- predictions and other numeric results from R no longer intermittently come back as zeros; they were read from memory R could free
- `skmer.predict()` handles groups it didn't see during fitting (e.g. with `LeaveOneGroupOut` cross-validation): their rows get fixed-effects-only predictions, while rows from known groups keep their random effects
- `glmer` models with a dispersion parameter, such as `family="gamma"`, now work with `lme4` 2 and keep the residual SD row in `.ranef_var` and bootstrap results; their random-effect SDs differ from `lme4` 1.1 because `lme4` 2 fixed a bug that scaled them by the dispersion parameter

### Development

- update to R 4.5 and current versions of all R and Python dependencies, including `lme4` 2, `polars` 2, `pandas` 3, `great_tables` 1, and `emmeans` 2; `lme4` 1.1 is still supported
- cap all runtime dependencies below their next untested major version; require `polars >= 1.44.2`
- remove unused `r-arrow` dependency
- add `pixi run ok` to run linting and tests


## 0.9.2 (May '25)

### New

- `skmer()` class that acts as a `scikit-learn` `Estimator`. See the [api](../api/models/skmer.md) for usage examples
- Models have additional `.diagnostics` from `performance::model_performance()`, including [variance partitioning](../tutorials/03_lmms.ipynb#variance-partitioning) of multi-level models
- Added [tutorial](./installation.md#using-pixi) on installing `pymer4` with `pixi` as an alternative to `conda`
- Added [tutorial](./comingfromR.md) on similarities-and-differences in coming from R

## 0.9.1 (May '25)

### Fixes

- make `compare()` more robust by automatically refitting all models if any are not fit *or* if any have been fit via bootstrapping

### Development

- move `expand_grid()` to `tidystats.plutils` 
- Move all dependencies from `pip` to `conda-forge` anticipating `conda-forge` availability

## 0.9.0 (May '25)
This is release is a **major overhaul** of `pymer4` that involved a near complete re-write of internals to faciliate future maintenance and integrate more advanced functionality from additional R libraries. This is a **backwards incompatible** release with numerous dependency and **API breaking changes.** You can check out the [migration guide](./migrating.md) for more details. The `0.8.x` version line is still available on github for community contributions/maintenance if desired.

As of this version, `pymer4` is now *only* installable via `conda` following the instructions [here](./installation.md) using the `ejolly` channel. We expect to move to the `conda-forge` channel soon.

### Summary of changes
- Adoption of `polars` as dataframe "backend"
- New consistent API that supports `lm`, `glm`, `lmer` and `glmer` models
- Full support for factors and marginal-estimates/comparisons for all model types
- Overhauled docs and tutorials with several included datasets for demo and teaching purposes
- Much more extensive testing
- Replaced bespoke code with "battle-tested" implementations of helper and utility functions in different R libaries (e.g. `broom`, `insight`, `parameters`)
- Switched `setup.py` and `requirements.txt/requirements-dev.txt` to `pyproject.toml`
- Switched over to [Pixi.sh](../development/design.md#development-tooling) for development-tooling and Github Actions
- Switched documentation from `sphinx` to `jupyterbook`
- Switched project linting from `black` to `ruff`
- Exclusively create `noarch` builds for conda
  - Currently implemented as a `pixi task` using `conda build`, with plans to switch to [`pixi build` when ready](https://pixi.sh/latest/build/python/)

### Encompassed Fixes
- [#61](https://github.com/ejolly/pymer4/issues/61)
- [#71](https://github.com/ejolly/pymer4/issues/71)
- [#99](https://github.com/ejolly/pymer4/issues/99)
- [#102](https://github.com/ejolly/pymer4/issues/102)
- [#124](https://github.com/ejolly/pymer4/issues/124)
- [#130](https://github.com/ejolly/pymer4/issues/130)
- [#132](https://github.com/ejolly/pymer4/issues/132)
- [#134](https://github.com/ejolly/pymer4/issues/134)
- [#139](https://github.com/ejolly/pymer4/pull/139)

### Planned features
These following features are planned for upcoming versions in `0.9.x` line

- support for `lmerControl` options
- simulation and power modules

## 0.8.2

### Fixes
- Issue in `LogisticRegression` API name change

## 0.8.1

### Compatibility Updates
- This version includes a `noarch` build that should be installable on arm-based macOS platforms (e.g. M1, M2, etc)
- This version drops support for Python 3.7 and adds support for 3.9-3.11

### Breaking changes 

- This version also uses `joblib` for model saving and loading and drops supported hdf5 files previously handled with the `deepdish` library as it is no longer actively maintained. This means that 0.8.1 will **not** be able to load modelssaved with earlier versions of `pymer4`!

###  Fixes
- [#119](https://github.com/ejolly/pymer4/issues/119)
- [#122](https://github.com/ejolly/pymer4/issues/122)
- [#125](https://github.com/ejolly/pymer4/issues/125)

## 0.8.0

### NOTE

-   there was no 0.7.9 release as there were enough major changes to warrant a new minor release version
-   this version unpins the maximum versions of `rpy2` and `pandas`
-   if there are install issues with the `conda` release accompanying this version you should be able to successfully install into a conda environment using pip with the following: `conda install 'r-lmerTest' 'r-emmeans' rpy2 -c conda-forge` followed by `pip install pymer4`

### Bug fixes
- fixed as issue where `Lmer` with `family='binomial'` was not converting logits into probabilities correctly
- fixes [#79](https://github.com/ejolly/pymer4/issues/79)
- fixes [#88](https://github.com/ejolly/pymer4/issues/88)
- fixes [#113](https://github.com/ejolly/pymer4/issues/113)
- fixes [#114](https://github.com/ejolly/pymer4/issues/114)
- generally more robust conversion of R types to pandas

### New features

- `Lm` models now support `family='binomial'` and uses the `LogisticRegression` class from scikit-learn with no
regularization for estimation. Estimates and errors have been verified against the `glm` implementation in R
- new `lrt` function for estimating likelihood-ratio tests between `Lmer` models thanks to[@dramanica](https://github.com/dramanica). This replicates the functionality of `anova()` in R for `lmer` models. 
- new `.confint()` method for `Lmer` models thanks to [@dramanica](https://github.com/dramanica). This allows
computing confidence intervals on 1 or more paramters of an already fit model including random effects which are not computed by default when calling `.fit()`

## 0.7.8

- Maintenance release that pins `rpy2 >= 3.4.5,< 3.5.1` due to R to Python dataframe conversion issue on recent `rpy2` versions that causes a [recursion error](https://github.com/rpy2/rpy2/issues/866).
- Pending code changes to support `rpy2 >= 3.5.1` are tracked on [this development branch](https://github.com/ejolly/pymer4/tree/dev_rpy2_3.5.1).
- **Upcoming releases will drop support for** `rpy2 < 3.5.X`
- Clearer error message when making circular predictions using `Lmer` models

## 0.7.7

- This version is identical to 0.7.6 but supports `R >= 4.1`
- Installation is also more flexible and includes instructions for using `conda-forge` and optimized libraries (MKL) for Intel CPUs

# 0.7.6

-   

    **Bug fixes:**

    :   -   fixes an issue in which a `Lmer` model fit using categorical
            predictors would be unable to use `.predict` or would return
            fitted values instead of predictions on new data. random
            effect and fixed effect index names were lost thanks to
            Mario Leaonardo Salinas for discovering this issue

# 0.7.5

-   This version is identical to 0.7.4 and simply exists because a
    naming conflict that resulted in a failed released to Anaconda
    cloud. See release notes for 0.7.4 below

# 0.7.4

-   

    **Compatibility updates:**

    :   -   This version drops official support for Python 3.6 and adds
            support for Python 3.9. While 3.6 should still work for the
            most part, development support and testing against this
            version of Python will no longer continue moving forward.

-   

    **New features:**

    :   -   `utils.result_to_table` function nicely formats the
            `model.coefs` output for a fitted model. The docstring also
            contains instructions on using this in conjunction with the
            [gspread-pandas](https://github.com/aiguofer/gspread-pandas)
            library for \"exporting\" model results to a google sheet

# 0.7.3

-   

    **Bug fixes:**

    :   -   fix issue in which random effect and fixed effect index
            names were lost thanks to
            [\@jcheong0428](https://github.com/jcheong0428) and
            [\@Shotgunosine](https://github.com/Shotgunosine) for the
            quick PRs!

# 0.7.2

-   

    **Bug fixes:**

    :   -   fix bug in which `boot_func` would fail iwth `y=None` and
            `paired=False`

-   

    **Compatibility updates:**

    :   -   add support for `rpy2>=3.4.3` which handles model matrices
            differently
        -   pin maximum `pandas<1.2`. This is neccesary until our other
            dependency `deepdish` adds support. See [this
            issue](https://github.com/uchicago-cs/deepdish/issues/45)

# 0.7.1

-   

    **Pymer4 will be on conda as of this release!**

    :   -   install with
            `conda install -c ejolly -c defaults -c conda-forge pymer4`
        -   This should make installation much easier
        -   Big thanks to [Tom
            Urbach](https://turbach.github.io/toms_kutaslab_website/)
            for assisting with this!

-   

    **Bug fixes:**

    :   -   design matrix now handles rfx only models properly
        -   compatibility with the latest version of pandas and rpy2 (as
            of 08/20)
        -   `Lmer.residuals` now save as numpy array rather than
            `R FloatVector`

-   

    **New features:**

    :   -   `stats.tost_equivalence` now takes a `seed` argument for
            reproducibility

-   

    **Result Altering Change:**

    :   -   Custom contrasts in `Lmer` models are now expected to be
            specified in *human readable* format. This should be more
            intuitive for most users and is often what users expect from
            R itself, even though that\'s not what it actually does! R
            expects custom contrasts passed to the `contrasts()`
            function to be the *inverse* of the desired contrasts. See
            [this
            vignette](https://rstudio-pubs-static.s3.amazonaws.com/65059_586f394d8eb84f84b1baaf56ffb6b47f.html)
            for more info.
        -   In `Pymer4`, specifying the following contrasts:
            `model.fit(factors = {"Col1": {'A': 1, 'B': -.5, 'C': -.5}}))`
            will estimate the difference between A and the mean of B and
            C as one would expect. Behind the scenes, `Pymer4` is
            performing the inversion operation automatically for R.

-   Lots of other devops changes to make testing, bug-fixing,
    development, future releases and overall maintenance much easier.
    Much of this work has been off-loaded to automated testing and
    deployment via Travis CI.

# 0.7.0

-   **dropped support for versions of** `rpy2 < 3.0`

-   **Result Altering Change:** `Lm` standard errors are now computed
    using the square-root of the adjusted mean-squared-error
    `(np.sqrt(res.T.dot(res) / (X.shape[0] - X.shape[1])))` rather than
    the standard deviation of the residuals with DOF adjustment
    `(np.std(res, axis=0, ddof=X.shape[1]))`. While these produce the
    same results if an intercept is included in the model, they differ
    slightly when an intercept is not included. Formerly in the
    no-intercept case, results from pymer4 would differ slightly from R
    or statsmodels. This change ensures the results are always identical
    in all cases.

-   **Result Altering Change:** `Lm` rsquared and adjusted rsquared now
    take into account whether an intercept is included in the model
    estimation and adjust accordingly. This is consistent with the
    behavior of R and statsmodels

-   **Result Altering Change:** hc1 is the new default robust estimator
    for `Lm` models, changed from hc0

-   **API change:** all model residuals are now saved in the
    `model.residuals` attribute and were formerly saved in the
    `model.resid` attribute. This is to maintain consistency with
    `model.data` column names.

-   **New feature:** addition of `pymer4.stats` module for various
    parametric and non-parametric statistics functions (e.g. permutation
    testing and bootstrapping)

-   **New feature:** addition of `pymer4.io` module for saving and
    loading models to disk

-   **New feature:** addition of `Lm2` models that can perform
    multi-level modeling by first estimating a separate regression for
    each group and then performing inference on those estimates. Can
    perform inference on first-level semi-partial and partial
    correlation coefficients instead of betas too.

-   **New feature:** All model classes now have the ability to rank
    transform data prior to estimation, see the rank argument of their
    respective `.fit()` methods.

-   

    **New features for Lm models:**

    :   -   `Lm` models can transform coefficients to partial or
            semi-partial correlation coefficients
        -   `Lm` models can also perform weight-least-squares (WLS)
            regression given the weights argument to `.fit()`, with
            optional dof correction via Satterthwaite approximation.
            This is useful for categorical (e.g. group) comparison where
            one does not want to assume equal variance between groups
            (e.g. Welch\'s t-test). This remains an experimental feature
        -   `Lm` models can compute hc1 and hc2 robust standard errors

-   **New documentation look:** the look and feel of the docs site has
    been completely changed which should make getting information much
    more accessible. Additionally, overview pages have now been turned
    into downloadable tutorial jupyter notebooks

-   All methods/functions capable of parallelization now have their
    default `n_jobs` set to 1 (i.e. no default parallelization)

-   Various bug fixes to all models

-   Automated testing on travis now pins specific r and r-package
    versions

-   Switched from lsmeans to emmeans for post-hoc tests because lsmeans
    is deprecated

-   Updated interactions with rpy2 api for compatibility with version 3
    and higher

-   Refactored package layout for easier maintainability

# 0.6.0

-   **Dropped support for Python 2**
-   upgraded `rpy2` dependency version
-   Added conda installation instructions
-   Accepted [JOSS](https://joss.theoj.org/) version

# 0.5.0

-   `Lmer` models now support all generalized linear model family types
    supported by lme4 (e.g. poisson, gamma, etc)
-   `Lmer` models now support ANOVA tables with support for
    auto-orthogonalizing factors using the `.anova()` method
-   Test statistic inference for `Lmer` models can now be performed via
    non-parametric permutation tests that shuffle observations within
    clusters
-   `Lmer.fit(factors={})` arguments now support custom arbitrary
    contrasts
-   New forest plots for visualizing model estimates and confidence
    intervals via the `Lmer.plot_summary()` method
-   More comprehensive documentation with examples of new features
-   Submission to [JOSS](https://joss.theoj.org/)

# 0.4.0

-   Added `.post_hoc()` method to `Lmer` models
-   Added `.simulate()` method to `Lmer` models
-   Several bug fixes for Python 3 compatibility

# 0.3.2

-   addition of `simulate` module

# 0.2.2

-   Official pyipi **release**

# 0.2.1

-   Support for standard linear regression models
-   Models include support for robust standard errors, boot-strapped
    CIs, and permuted inference

# 0.2.0

-   Support for categorical predictors, model predictions, and model
    plots

# 0.1.0

-   Linear and Logit multi-level models
