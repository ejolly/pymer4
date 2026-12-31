# What's New

*You can checkout the [development roadmap on Github](https://github.com/users/ejolly/projects/1/views/1?query=sort%3Aupdated-desc+is%3Aopen)*

## 0.10.0 (Dec '26)

This release adds `.explore()` and `.emtrends()` for questions about a fitted model, plot methods for every model, and simulation. Transforms and factor codings now belong to R: write them in the formula or set them with `.set_factors()` and `.set_contrasts()`, and every term that uses the column follows them. Results come from R's `broom` and `easystats`, which makes fits faster and changes some numbers.

### Breaking changes

Some code runs as before but gives different results. Read [Migrating from 0.9 to 0.10](#migrating-0-10) before upgrading; it lists each change with what to do. The main ones:

- `.emmeans("x")` of a continuous `x` returns the mean outcome, not the slope; use `.emtrends("x")`
- `.fixef` is the fixed effects, as R's `fixef()` returns them; each group's coefficients are `.varying_params`
- `.emmeans()` leaves the p-value adjustment to `emmeans` instead of always using Sidak
- columns `.fit()` adds to `.data` keep R's leading dot (`.fitted`, `.resid`, ...), and `.fitted` of `glm` and `glmer` is on the link scale
- `.result_fit` comes from `broom::tidy()`, with the test statistic in `statistic` (0.9: `t_stat` or `z_stat`); `conf_method` options changed
- `glm.predict()` and `glmer.predict()` take `type` (0.9: `type_predict`)
- `lmer.simulate()` and `glmer.simulate()` draw new random effects for each simulation, R's default; `use_rfx=True` keeps the fitted ones
- `glmer` requires `family`, and `.jointtest()` requires a fitted model
- `.set_transforms()`, `.report()`, the `contrasts=` and `offset=` arguments, and `glm.fit(exponentiate=)` are removed
- `compare()` moves to `pymer4` (`from pymer4 import compare`) and returns a polars DataFrame with broom's column names; for `glm` models R chooses the test, so binomial and poisson comparisons use likelihood-ratio tests instead of F tests
- factors in tables from R are polars `Enum` columns with R's levels in R's order; cast them to `pl.String` to combine or relabel them
- `skmer`'s `X` holds the variables of the formula's right-hand side, matched by name or position, instead of the predictors with the group column last
- `skmer` with `family="binomial"` or `"quasibinomial"` is a scikit-learn classifier: `.predict()` returns class labels (0.9 returned probabilities; they are a column of `.predict_proba()`, the column of the class R models, i.e. `[:, 1]` for 0/1 responses), `.score()` and default scoring are accuracy (0.9: R²), an integer `cv`, including the default, gives stratified folds (0.9: `KFold`), `.fit()` raises an error for a response without two classes, and `.predict()` raises an error for rows with a missing predictor

### New

#### Exploring models

- `.explore()` answers questions about a model written as short formulas, e.g. `model.explore("x ~ condition")` for the slope of `x` in each condition, or `model.explore("condition[A - B] ~ x[20, 50]")` for a difference between conditions at two values of `x`. It chooses between means and slopes for you. For `lm` and `lmer` it describes one typical case, with R's `emmeans`. For `glm` and `glmer` it averages over everyone in the data (average marginal effects), with R's `marginaleffects`; pass `how="mem"` or `how="ame"` to choose
- `.emtrends()` gives slopes of a continuous predictor, overall or for each level of a factor, with R's `emmeans::emtrends()`, e.g. `model.emtrends("x", by="group", contrasts="pairwise")`. Slopes are in the units of `y` by default, e.g. change in probability for a logistic model; `type="link"` gives them on the model's scale, e.g. log-odds
- `.emmeans()`, `.emtrends()` and `.explore()` take `weights`, which sets how levels of the other factors are averaged: `"equal"` (the default), `"proportional"` to how common each level is, or `"cells"`, how common it is within each group. With `.explore()` it needs `how="mem"`
- `.emmeans()` and `.emtrends()` take `infer`, which chooses whether to show intervals and tests, e.g. `infer=True` adds p-values to means and slopes
- with `how="ame"`, `.explore(p_adjust=...)` takes any method of R's `p.adjust()`, or `"bonf"`
- `.explore()` formulas name columns, e.g. `cyl` for a `factor(cyl)` term; `.explore("factor(cyl)")` raises an error that names the column to use
- `.explore(how="ame")` raises an error when the formula uses a column name marginaleffects reserves or mistakes for its own, e.g. `group`, `type`, `df` or `rowid`. marginaleffects would refuse it or return wrong numbers
- `.explore()` tables have the same predictor column types with `how="mem"` and `how="ame"`: an `Enum` of the levels asked for when the levels are text, and numbers for a factor made in the formula, e.g. `factor(cyl)`
- `marginaleffects` is a new required R package. `conda` and `pixi` install it; if you installed `pymer4` with `pip`, run `install.packages("marginaleffects")` in R

#### Mediation

- `mediate()` tests whether the effect of a treatment on an outcome goes through a mediator, with R's `mediation::mediate()`: `mediate(model_m, model_y, treat="x", mediator="m")` returns the indirect effect (ACME), direct effect (ADE), total effect and proportion mediated. `lm` and `glm` models get bootstrap intervals; `lmer` and `glmer` models get R's quasi-Bayesian intervals, because R cannot bootstrap them. `seed` makes the intervals reproducible, and `conf_type="bca"` gives bias-corrected bootstrap intervals. See the [mediation tutorial](../tutorials/08_mediation.ipynb).
- `mediation` is a new required R package. `conda` and `pixi` install it; if you installed `pymer4` with `pip`, run `install.packages("mediation")` in R

#### Plotting

Each plot method returns a seaborn `FacetGrid` and calls a function in `pymer4.plots` that takes the table, so it also works on `tidystats` output. See the [plotting tutorial](../tutorials/07_plotting.ipynb).

| Method | Draws |
|---|---|
| `.plot_fit()` | estimates and intervals; `exponentiate=True` for odds ratios on a log axis, with the axis named as R's `parameters` names them, e.g. "Odds Ratio" or "IRR" |
| `.plot_resid()` | R's residual plots: `plot.lm()` for `lm` and `glm`, lme4's for `lmer` and `glmer` |
| `.plot_explore()` | a `.explore()` formula, or the last `.explore()`, `.emmeans()` or `.emtrends()` table |
| `.plot_varying()` | each group's offsets with intervals, or with `which="params"` its coefficients |
| `.plot_vif()` | VIFs beside the correlations between design-matrix columns; correlations only for a one-term model |
| `.plot_design()` | the design matrix, each column scaled by its largest absolute value, with term brackets, factor codings and `.data` row numbers |
| `.plot_boots()` | histograms of the bootstrap draws, one panel per statistic |

`.plot_explore()` passes `how`, `type`, `p_adjust` and `weights` to `.explore()` with a formula, and raises an error if they are set without one; `verbose=False` stops it from printing `.explore()`'s R messages, which stay in `.r_console`.

Every plot method and `pymer4.plots` function passes its keyword arguments to `sns.FacetGrid` only, e.g. `height`, or `hue_order`, which orders `.plot_explore()`'s points. Styles of what is drawn go in a dict named after the call that draws it: `scatter_kws` (`ax.scatter`) in `.plot_fit()`, `.plot_resid()`, `.plot_varying()` and `.plot_explore()`; `line_kws` (`ax.plot`) in `.plot_explore()`; `bar_kws` (`ax.barh`) and `heatmap_kws` in `.plot_vif()`; `heatmap_kws` (`sns.heatmap`) in `.plot_design()`; and `hist_kws` (`sns.histplot`) in `.plot_boots()`. `interval_kws` and `ref_kws` restyle intervals and reference lines. Any other keyword argument raises a `TypeError` that names the dict it belongs in, and so do `data=`, `hue_kws=` and grid arguments a plot sets itself: `col` in `.plot_boots()`, which makes one panel per statistic, and `col` and `col_order` in `.plot_resid()`, `.plot_varying()` and `.plot_vif()`.

`seaborn` is a new required dependency (`seaborn-base` and `matplotlib-base` from conda-forge).

#### Formulas and factors

- formulas with matrix-valued terms such as `scale(x)`, `poly(x, 2)`, and `splines::ns(x, 2)` fit
- `center()`, `standardize()`, `normalize()` and `rescale()` from R's [`datawizard`](https://easystats.github.io/datawizard/reference/index.html) work in formulas, e.g. `lmer("y ~ center(x) + (center(x) | g)", data=data)`. `.predict()` and the other methods take raw values, and R applies the training data's mean, SD or range
- calls in a formula belong to R: `factor()`, `C()`, `relevel()`, `scale()` and any other call reach R as written and change only the term they are in. See the [factors & codings tutorial](../tutorials/06_factors_contrasts.ipynb)
- `.design_matrix` is available before `.fit()`: R's `model.matrix()` of the formula and data, with the levels and codings set by `.set_factors()` and `.set_contrasts()`. `tidystats.design_matrix(formula, data)` does the same for any formula. Both keep only the rows `subset` selects, as `.show_factors()`, `.plot_design()`, `tidystats.design_rows()` and `factors_in_use()` do

#### Results and tables

- `.fit()`, `.set_factors()`, `.unset_factors()` and `.set_contrasts()` return the model, so calls can be chained, e.g. `lm("mpg ~ cyl", data).set_factors("cyl").fit().params`. A notebook cell that ends in `.fit()` now shows the model. `.fit(summary=True)` still returns the summary table
- `.jointtest()` computes the ANOVA table, returns it as a polars DataFrame, and stores it in `.result_jointtest`. `.summary_jointtest()` shows it as a formatted table. `.anova()`, `.result_anova` and `.summary_anova()` are other names for them
- new names for model results: `.diagnostics` (fit statistics), `.varying_params` (each group's coefficients), `.varying_offsets` (each group's random effects), `.varying_spread_corr` (random-effect SDs and correlations) and `.effects` (marginal estimates). The old names `.result_fit_stats`, `.ranef`, `.ranef_var` and `.result_emmeans` still work
- `.fit(conf_level=0.9)` sets the level of every interval method, bootstrap included
- `.predict(se_fit=True)` and `.predict(interval="confidence")` return a polars DataFrame with R's columns, e.g. `fit` and `se_fit`
- `.summary(exponentiate=True)` on `glm` and `glmer` models shows estimates and intervals exponentiated by R's `broom::tidy(exponentiate = TRUE)`, e.g. odds ratios for logistic models, under the name R's `parameters` gives them: "Odds Ratio" for a logit link, "IRR" for a count model, "Risk Ratio" for a binomial log link, and "Coefficient" when R has no special name, e.g. for a probit link. The SE column is left out, because R gives it on the link scale. Exponentiated estimates and bounds below `10**-decimals` or from 1,000,000 up show in scientific notation
- summary tables of every class have the columns Estimate, SE, CI-low, CI-high, the test statistic, df (t tests only) and p, and round to 3 decimals by default, `tidystats.summary_lm_table()` and the other `tidystats.tables` functions included
- `.summary(pretty=False)` prints R's full `summary()` for every class, with the call as R would show it, e.g. `lm(formula = mpg ~ wt, data = data)`, and a formula with a dot as written, e.g. `mpg ~ . - hp`. R's warnings go to that model's log. `rfuncs.get_summary()` returns the same text
- summary tables of mixed models show ICC and R² (marginal and conditional) when R gives them
- `lmer` has a read-only `.REML`: the `REML` argument before `.fit()`, and lme4's `isREML()` after. The model's repr shows it. `glmer` fits by maximum likelihood and has no `.REML`

#### Bootstrapping

- `lm` and `glm` bootstrap confidence intervals come from R's `boot::boot.ci()`, and `conf_type` accepts `"perc"`, `"basic"`, `"norm"`, and `"bca"`
- `.fit(conf_method="boot", seed=...)` seeds R's random number generator with `set.seed()` before bootstrapping, so intervals are reproducible
- `.result_boots_summary` holds R's `broom::tidy()` of the bootstrap on every model: each statistic's estimate, bias, standard error and interval. It replaces the `.cis` of `lmer` and `glmer`
- `tidystats.boot()` bootstraps any model type: `tidystats.boot_lm()` (case resampling with `boot::boot()`, with each coefficient's bootstrap standard error) for `lm` and `glm`, `tidystats.bootMer()` for `lmer` and `glmer`

#### Simulation

- `pymer4.simulation` simulates datasets from a design, for teaching and power analysis. See the [simulation tutorial](../tutorials/05_simulation.ipynb)

#### New `tidystats` functions

| Function | R function |
|---|---|
| `avg_predictions()`, `avg_slopes()` | `marginaleffects::avg_predictions()`, `marginaleffects::avg_slopes()` |
| `p_adjust()` | `stats::p.adjust()` |
| `fixed_effects()` | `broom::tidy()` or `broom.mixed::tidy(effects = "fixed")` with Wald, profile or Satterthwaite intervals: the table `.result_fit` holds |
| `random_effects()` | `broom.mixed::tidy(effects = "ran_vals", conf.int = TRUE)`, or `effects="ran_coefs"` |
| `tidy_anova()` | `broom::tidy()` of `anova()`, for one model or a comparison of several |
| `formula_variables()` | `all.vars()` of a formula: its response, predictors, fixed-effect variables and grouping variables |
| `residual_panels()` | the points and lines of R's residual plots |
| `design_matrix()` | `model.matrix()` of a formula and data |
| `boot()`, `boot_lm()`, `bootMer_ranef()` | `boot::boot()`, `lme4::bootMer()`; `bootMer_ranef()` bootstraps `lme4::ranef()` |
| `set_seed()` | `set.seed()` |
| `ngrps()`, `varcorr()` | `lme4::ngrps()`, `lme4::VarCorr()` |
| `findbars()` | `reformulas::findbars()` |
| `get_predicted()` | `insight::get_predicted()` |
| `set_codings()` | `contrasts<-` |
| `matrix_rank()` | `qr()$rank` |
| `family()` | `stats` family functions, e.g. `binomial()`, with the link they use |
| `contrast_codings()` | names of the `contr.*` functions `stats` exports |
| `augmented_rows()` | row names of `fitted()`: the rows a model's fitted values describe |
| `factor_columns()` | columns a fitted model uses as factors, from `terms()` and `model.frame()` |
| `is_reml()` | `lme4::isREML()` |
| `coefficient_name()` | the coefficient name `parameters::model_parameters()` gives, e.g. "Odds Ratio" |
| `summary_text()` | `capture.output(summary())` |
| `set_warn_immediate()` | `options(warn = 1)` |
| `model_response()` | `model.response(model.frame())`: the response a model was fitted to |
| `as_character()` | `as.character()` |
| `used_rows()` | row names of `model.frame()`: the rows of the data R used to fit a model |
| `design_rows()` | row names of `model.matrix()`: the rows of the data the design matrix uses |
| `design_terms()` | the `assign` attribute of `model.matrix()` and term labels of `terms()`: the term each design-matrix column belongs to |
| `check_collinearity()` | `performance::check_collinearity()`: variance inflation factors, one generalized VIF per factor |
| `cor()` | `stats::cor()`: Pearson correlations of a table's columns |
| `mediate()` | `mediation::mediate()` |
| `mediate_summary()` | the table `mediation::summary.mediate()` prints, with R's rows and labels |
| `declare_columns()` | `factor()` and `contrasts<-`: set the declared levels and codings on R's copy of the data |
| `check_declarations_kept()` | raises if a call in the formula discards the levels or coding declared for a column |
| `prepare_new_data()` | converts new data to R with the types and levels the columns had in training |
| `factors_in_use()` | the factors a model uses, with the levels and codings R uses for them |
| `factor_levels()` | levels of a column as `factor()` gives them |
| `contrast_coefs()` | the weight of each level in an emmeans contrast method, e.g. `pairwise.emmc()` |
| `has_transformation()` | whether `emmeans::ref_grid()` can convert a model's predictions to the units of `y` (a link function or a transformed outcome) |
| `grid_levels()` | the values each predictor takes in `emmeans::ref_grid()` |

### Other changes

- `tidystats.to_dict()` is renamed `tidystats.R2dict()`, like the other converters in `tidystats.bridge` (`R2polars()`, `R2numpy()`)
- `tidystats.model_icc()`, `model_performance_cv()` and `easystats.bootstrap_params()` have R's defaults (`by_group=False`, `method="holdout"` and `stack=True`, `centrality="median"`)
- fits are faster (`lm` about 4 times) because `.result_fit` comes from `broom::tidy()` instead of `parameters::model_parameters()`, and `.diagnostics` is computed when first read
- `.fit()`, `.set_factors()`, `.unset_factors()` and `.set_contrasts()` clear `.result_boots`, `.result_boots_summary` and `.result_emmeans`, so a plot or table never shows results from an earlier fit
- `.set_factors()` and `.set_contrasts()` keep the settings of other columns when called again, `.unset_factors("g")` clears only the settings of `g`, and `.set_contrasts()` works on string columns without `.set_factors()`
- `.show_factors()` and `.show_contrasts()` work before fitting and list every factor in the fixed effects or on the left of a random-effect bar, including string columns and formula calls such as `factor(cyl)`, with the levels and coding R gives them by default
- `at={"cyl": [4, 6]}` gives the right levels when the formula has `factor(cyl)`, in `.emmeans()` and `.empredict()`; R's `emmeans` can round or drop those levels
- `glmer` summary tables leave out the residual error for `binomial` and `poisson` models, where lme4 always reports 1, and `glm` and `glmer` tables leave out the `df` column when every test is a z test
- `.ranef_var` leaves out `conf_low` and `conf_high` when R gives no intervals, as after a default fit. `.fit(conf_method="profile", profile_varying=True)` gives the random-effect standard deviations and correlations lme4's profile intervals, in `.ranef_var` and the summary table; profiling them takes much longer than the fixed effects alone (9 seconds for `Reaction ~ Days + (Days | Subject)` on the sleep data, against 0.4), so it is off by default
- `.explore()` formulas can name columns and levels that are Python keywords, e.g. `class` or `in`, and columns with a dot in their name, e.g. `Sepal.Length`
- a message R repeats within one method call appears once in `r_console`, such as lme4's convergence warning, which lmerTest's Satterthwaite refit emits a second time
- `glmer` fits log lme4's warning "the hat matrix may not make sense for GLMMs" without printing it; it concerns the `.hat` column, which pymer4 does not use. `.show_logs()` shows it
- pymer4 sets R's `warn` option to 1 when it is at R's default of 0, so R prints each warning as it occurs and the model whose call raised it logs it
- `compare()` takes `refit` for mixed models; see [Migrating](#migrating-0-10) for the new default. It also takes `verbose` and `decimals`, and fits only models that are not fitted, so a bootstrapped model keeps its intervals
- `subset` takes one True or False per row of the data, as a list, tuple, numpy array, or polars or pandas Series, e.g. `subset=data["cyl"] > 4`. A missing value (a null, or `None` in a list) leaves its row out, as `NA` does in R's `subset`. Any other value, e.g. a number, which R would read as its own 1-based row number, or text, raises a `ValueError`, and so does a mask with a different number of values than the data has rows, also when new data is assigned to `.data`
- `family="inverse_gaussian"` fits R's `inverse.gaussian` family, which is accepted under that name too, and `.set_contrasts()` takes coding names written with an underscore, e.g. `"contr_sum"`, which it keeps under R's name, `contr.sum`
- `.formula` is read-only and holds the formula as written. Assigning `.data` marks the model as unfitted and clears its results, as `.set_factors()` does
- results and model state (`.result_fit`, `.params`, `.r_model`, `.fitted`, `.family`, `.varying_params`, ...) are read-only, and assigning to them raises an `AttributeError`
- `skmer` takes formulas with any number of random-effect terms and calls such as `center(x)`. `X` holds the variables of the formula's right-hand side, matched by name for a DataFrame and by position for an array. `model_class="auto"` picks the class at each `.fit()`, so `set_params()` and grid searches can change it. Fitted estimators have `intercept_`, `coef_` (without the intercept), `feature_names_` (R's coefficient names), `coef_varying_` (each group's coefficients) and `model_`, the fitted pymer4 model. `verbose=False` silences R's messages. With `family="binomial"` or `"quasibinomial"` it is a scikit-learn classifier with `.predict_proba()` (R's probability of each class) and `classes_` (`y`'s two values, with `y`'s type, sorted, with `.predict_proba()`'s columns in that order); `.predict()` returns labels and `.score()` accuracy, so scorers such as `"accuracy"`, `"f1"`, `"roc_auc"`, `"neg_log_loss"` and `"neg_brier_score"` work. scikit-learn's `OneVsRestClassifier` around a binomial `skmer` classifies three or more classes with one logistic regression per class; see the [scikit-learn tutorial](../tutorials/09_sklearn.ipynb)
- `tidystats` modules match the R packages they wrap: `tidystats.lme4` (`glmer()`, `fixef()`, `ranef()`, `bootMer()`, `ngrps()`, `varcorr()`, ...), `tidystats.lmerTest` (`lmer()`) and `tidystats.boot_lib` (`boot_lm()`). The old paths, e.g. `tidystats.lmerTest.glmer` and `tidystats.stats.boot_lm`, still work
- `pymer4.__version__` gives the installed version
- `load_dataset()` adds lme4's `"cake"` dataset

### Fixes

#### Data passed to R

- missing values in numeric columns reach R as `NA` instead of `NaN`, which `factor(x)` in a formula turned into an extra level
- integer columns of every polars type reach R as numbers. Some, such as `UInt32`, previously became text and were treated as categories. IDs beyond 2^53 still become text so that no two are merged
- new data for `.predict()` can hold plain values for columns set as factors, e.g. the integer `4` for `cyl`; R previously rejected them
- `.empredict()` and `.emmeans()` accept numpy integers, floats and booleans in `at`, alone or in a list, e.g. `{"x": np.mean(x)}`. So does `.simulate()` for the number of simulations
- a data column named `_row` no longer breaks `.fit()`
- a model whose formula uses two columns that differ only by `.` and `_`, e.g. `a.b` and `a_b`, raises a `ValueError` that names them; both would be named `a_b` in tables from R
- a positional dict passed to a `tidystats` function becomes an R list, as a keyword dict does
- text, logical and integer columns of tables from R keep their type when they have no rows or only missing values; they were `Float64`
- `tidystats` functions convert pymer4 models passed as keyword arguments, and lists of booleans become R logical vectors, with `None` as `NA`
- `tidystats.fixef()` and `ranef()` accept pymer4 models, and the functions in `tidystats.multimodel` raise a clear `TypeError` for unsupported inputs
- fits with `na.action = na.exclude` keep the rows R dropped as nulls in `.fitted`, `.resid` and the other columns `.fit()` adds
- `.plot_resid()` and `tidystats.residual_panels()` work for `lmer` and `glmer` models fitted with `na.action = na.exclude`
- `Categorical` columns reach R as text, so R sorts their levels as it does for a text column. They previously arrived with their levels in order of first appearance, which changed the reference level; an `Enum` column keeps its own order
- `Decimal` columns reach R as numbers; they became text and were treated as categories
- data that is not a polars DataFrame raises a `TypeError` that says to convert it, e.g. with `polars.from_pandas()`
- `lm` and `lmer` raise a `ValueError` for `family=` or `link=` that points to `glm` or `glmer`; `lm` stored the family, which made `.explore()` use `how="ame"`
- `.design_matrix`, `tidystats.model_matrix()`, `coef()` and `ranef()` work when two term names differ only by `.` and `_`, e.g. factor levels `a.b` and `a_b`; these tables keep R's names

#### Mixed models

- `lmer.anova()` and `lmer.emmeans()` keep Satterthwaite degrees of freedom on data with more than 3000 rows. Both previously fell back to asymptotic tests because pymer4 passed the arguments that lift `emmeans`' row limit under names R ignores
- `lmer.anova(jointtest_kwargs=...)` keeps Satterthwaite degrees of freedom
- `lmer` fit statistics (`.diagnostics`, 0.9's `.result_fit_stats`) fill `AICc`, `ICC`, `R2_conditional`, `R2_marginal`, and `RMSE` for REML fits; they were missing because pymer4 asked `performance::model_performance()` for ML statistics
- `lmer()` and `glmer()` fit formulas such as `diag(x | g)`, for which `broom.mixed` cannot calculate confidence intervals of the random effects; those intervals are left blank
- fitting an `lmer` model no longer leaves R warnings about unused arguments in its log, which appeared after the next R call, e.g. bootstrapping

#### Bootstrapping

- `lm.fit()` and `glm.fit()` pass `parallel`, `ncpus`, and `conf_type` to the bootstrap instead of silently ignoring them
- bootstrapping a weighted `lm` or `glm` resamples the weights with their rows; replicates previously kept them in their original order
- bootstrapping an `lm` or `glm` with an aliased coefficient no longer fails
- `lmer` and `glmer` summaries after `.fit(conf_method="boot")` report the number of bootstrap iterations run; they previously always said 1000
- exponentiated `glm` and `glmer` estimates come with exponentiated bootstrap intervals; with 0.9's `fit(exponentiate=True)` the intervals stayed on the link scale
- a model counts as fitted only if `.fit()` finishes, instead of also when it fails partway, e.g. in the bootstrap

#### Summaries and tables

- fit statistics (`.diagnostics`) always have the statistics from `performance::model_performance()`. Some `lm` and `glm` models, often weighted ones, lost `AICc`, `R2`, `RMSE` and `Sigma`, and models without an AIC, such as `quasipoisson`, failed at `.fit()`
- `.summary()` of a gaussian-family `glm` or `glmer` model no longer fails; its table labels the t statistics it reports, with whole-number df
- `.anova(summary=True, auto_ss_3=False)` no longer fails
- `.summary()` works for an `lm` with as many parameters as rows, whose AIC is infinite, and shows missing standard errors as blanks instead of "None". A statistic of exactly 0 in a summary header shows as 0 instead of "null"
- summary tables show a p-value of exactly 0 as `<.001` instead of leaving it blank
- the `show_odds` argument of `summary_glm_table()` and `summary_glmm_table()` raised `AttributeError`; it is now `exponentiate` and works

#### Model comparison

- `compare()` of mixed models reports AIC, BIC, and log-likelihood from the fits R compares, on the correct rows for any argument order. It also accepts `lm`/`glm` and `lmer`/`glmer` models mixed in any order
- `compare()` stores R's messages, such as lme4's refit with ML, in the first model's log instead of whichever model last called R

#### Other

- R messages go to the `r_console` of the model whose method is running, instead of the most recently created model; `anova(verbose=False)` no longer raises
- `tidystats.simulate()` works for `glm` models
- every class raises the same error for an unknown `conf_method`, naming the class and its methods
- `save_model()` names the `.rds` file after the `.joblib` file even when `.joblib` appears elsewhere in the path, and raises `IOError` if either file is not written. It writes the R model to both files; `load_model()` reads it from the `.rds` file when that file is there, and otherwise from the `.joblib` file
- `simulation.simulate()` raises an error when a level's ID column would replace an existing column, or `nest_level` gets a list of sizes that does not match the parent rows
- `skmer.fit()` takes `weights` as a column name of `X`, keeps the type of a polars or pandas `y`, so an Enum or categorical response is a factor with its own level order, and leaves the estimator as it was when it raises. A successful fit removes `classes_` and `coef_varying_` when the new model has none
- a binomial `skmer` with a 1/2 or text `y` and no `factor()` raises a `ValueError` that says to wrap the response in `factor()`, instead of R's "y values must be 0 <= y <= 1"
- `simulation.simulate()` also raises when a multivariate variable's `u_0`, `u_1`, ... would replace an existing column, and when `nest_level` gets sizes that are not integers
- calling a method on a model that is not fitted leaves `r_console` as it was
- docstrings across the package list every argument and return value and correct several wrong defaults and types

### Development

- declare `r-boot`, `r-datawizard` and `r-reformulas` as dependencies, and `r-tibble` instead of `r-tidyverse`; `check_rlibs()` checks every R package pymer4 calls
- bootstrap and profile tests are marked `slow`: `pixi run tests` skips them and `pixi run tests-all` (CI) runs everything
- `pixi run docs-execute` re-runs the docs notebooks in place

## 0.9.3 (Dec '26)

### New

- [#146](https://github.com/ejolly/pymer4/issues/146) `lmer` and `glmer` accept optimizer settings at creation through `control`, either a dict (e.g. `control={'optimizer': 'bobyqa'}`) or the output of `tidystats.lmer_control()` or the new `tidystats.glmer_control()`. `.fit()` now raises an error when given `control` instead of silently ignoring it

All model classes gain the following new private attributes for convenience:  
- `._init_kwargs` to track initialization arguments passed to `lm(), lmer()`, etc in R  
- `._REML` to track whether REML or ML estimation was used (`lmer` models only; 0.10: `.REML`)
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
- Added [tutorial](./installation.md#install-with-pixi-or-conda) on installing `pymer4` with `pixi` as an alternative to `conda`
- Added [tutorial](./comingfromR.md) on similarities-and-differences in coming from R

## 0.9.1 (May '25)

### Fixes

- make `compare()` more robust by automatically refitting all models if any are not fit *or* if any have been fit via bootstrapping

### Development

- move `expand_grid()` to `tidystats.plutils` 
- Move all dependencies from `pip` to `conda-forge` anticipating `conda-forge` availability

## 0.9.0 (May '25)
This is release is a **major overhaul** of `pymer4` that involved a near complete re-write of internals to facilitate future maintenance and integrate more advanced functionality from additional R libraries. This is a **backwards incompatible** release with numerous dependency and **API breaking changes.** You can check out the [migration guide](./migrating.md) for more details. The `0.8.x` version line is still available on github for community contributions/maintenance if desired.

As of this version, `pymer4` is now *only* installable via `conda` following the instructions [here](./installation.md) using the `ejolly` channel. We expect to move to the `conda-forge` channel soon.

### Summary of changes
- Adoption of `polars` as dataframe "backend"
- New consistent API that supports `lm`, `glm`, `lmer` and `glmer` models
- Full support for factors and marginal-estimates/comparisons for all model types
- Overhauled docs and tutorials with several included datasets for demo and teaching purposes
- Much more extensive testing
- Replaced bespoke code with "battle-tested" implementations of helper and utility functions in different R libraries (e.g. `broom`, `insight`, `parameters`)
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

- This version also uses `joblib` for model saving and loading and drops supported hdf5 files previously handled with the `deepdish` library as it is no longer actively maintained. This means that 0.8.1 will **not** be able to load models saved with earlier versions of `pymer4`!

### Fixes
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
computing confidence intervals on 1 or more parameters of an already fit model including random effects which are not computed by default when calling `.fit()`

## 0.7.8

- Maintenance release that pins `rpy2 >= 3.4.5,< 3.5.1` due to R to Python dataframe conversion issue on recent `rpy2` versions that causes a [recursion error](https://github.com/rpy2/rpy2/issues/866).
- Pending code changes to support `rpy2 >= 3.5.1` are tracked on [this development branch](https://github.com/ejolly/pymer4/tree/dev_rpy2_3.5.1).
- **Upcoming releases will drop support for** `rpy2 < 3.5.X`
- Clearer error message when making circular predictions using `Lmer` models

## 0.7.7

- This version is identical to 0.7.6 but supports `R >= 4.1`
- Installation is also more flexible and includes instructions for using `conda-forge` and optimized libraries (MKL) for Intel CPUs

## 0.7.6

-   

    **Bug fixes:**

    :   -   fixes an issue in which a `Lmer` model fit using categorical
            predictors would be unable to use `.predict` or would return
            fitted values instead of predictions on new data. random
            effect and fixed effect index names were lost thanks to
            Mario Leaonardo Salinas for discovering this issue

## 0.7.5

-   This version is identical to 0.7.4 and simply exists because a
    naming conflict that resulted in a failed released to Anaconda
    cloud. See release notes for 0.7.4 below

## 0.7.4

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

## 0.7.3

-   

    **Bug fixes:**

    :   -   fix issue in which random effect and fixed effect index
            names were lost thanks to
            [\@jcheong0428](https://github.com/jcheong0428) and
            [\@Shotgunosine](https://github.com/Shotgunosine) for the
            quick PRs!

## 0.7.2

-   

    **Bug fixes:**

    :   -   fix bug in which `boot_func` would fail with `y=None` and
            `paired=False`

-   

    **Compatibility updates:**

    :   -   add support for `rpy2>=3.4.3` which handles model matrices
            differently
        -   pin maximum `pandas<1.2`. This is necessary until our other
            dependency `deepdish` adds support. See [this
            issue](https://github.com/uchicago-cs/deepdish/issues/45)

## 0.7.1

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

## 0.7.0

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

## 0.6.0

-   **Dropped support for Python 2**
-   upgraded `rpy2` dependency version
-   Added conda installation instructions
-   Accepted [JOSS](https://joss.theoj.org/) version

## 0.5.0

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

## 0.4.0

-   Added `.post_hoc()` method to `Lmer` models
-   Added `.simulate()` method to `Lmer` models
-   Several bug fixes for Python 3 compatibility

## 0.3.2

-   addition of `simulate` module

## 0.2.2

-   Official pypi **release**

## 0.2.1

-   Support for standard linear regression models
-   Models include support for robust standard errors, boot-strapped
    CIs, and permuted inference

## 0.2.0

-   Support for categorical predictors, model predictions, and model
    plots

## 0.1.0

-   Linear and Logit multi-level models
