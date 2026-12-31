# Migrating from Previous Versions

(migrating-0-10)=
## From 0.9 to 0.10

Most 0.9 code runs unchanged in 0.10. Check three kinds of change, in this order: results that differ without an error, code that now raises an error, and renamed or removed attributes. See [What's New](./new.md) for everything else in 0.10.0.

### Results that change without an error

These run as before but return different numbers or a different kind of result.

| Code | 0.9 | 0.10 | What to do |
|---|---|---|---|
| `.emmeans("x")`, `x` continuous | slope of `x` | mean outcome at the average `x` | `.emtrends("x")` for slopes |
| `.emmeans("g")`, `g` a string column or `factor(g)` not set with `.set_factors()` | slopes, or an error | means of each level | none |
| `.fixef` (`lmer`, `glmer`) | each group's coefficients, R's `coef()` | fixed effects, R's `fixef()`, the same as `.params` | `.varying_params` for group coefficients |
| `.emmeans()` p-values and intervals | Sidak adjustment for everything | `p_adjust="auto"`: `emmeans`' default, which is no adjustment for means and trends and Tukey for one set of pairwise comparisons | `p_adjust="sidak"` for 0.9's numbers |
| `.data[".fitted"]` of `glm`, `glmer` (0.9: `fitted`) | response scale, or as set by `fit(type_predict=)` | link scale, e.g. log-odds | `.predict(data, type="response")` |
| `lmer.simulate()`, `glmer.simulate()` | kept the fitted random effects | draws new random effects for each simulation, R's default | `use_rfx=True` for 0.9's simulations |
| `compare()` of fitted models | refit every model when any was unfitted or bootstrapped | compares fitted models as they are; fits only unfitted models, with `.fit()`'s defaults | fit each model as you want it compared |
| `.predict(data, se_fit=True)` or `interval=` | R's list, or a numpy array without column names | a polars DataFrame with R's names, e.g. `fit`, `se_fit` or `fit`, `lwr`, `upr` | none |
| factor columns of tables from R, e.g. `cyl` in `.emmeans("cyl")` | polars `Categorical` | polars `Enum` of R's levels in R's order; concatenating it with text, or relabeling it, raises | `.cast(pl.String)` first |
| `tidystats.make_factors(df, ["x"])` | levels sorted as text, e.g. `"10"` before `"2"` | levels as R's `factor()` orders them: numbers in numeric order | pass a dict of levels to choose the order |
| `tidystats.model_params()` of an `lmer` fit | `parameters`' residual df | Satterthwaite df, as everywhere in pymer4 | `ci_method="residual"` for `parameters`' default |
| `tidystats.model_matrix(m)` | distinct rows | one row per observation used in the fit; `unique=` raises `TypeError` | `.unique(maintain_order=True)` |
| `.formula` | spaces removed | the formula as written | none |
| numbers R returns as `NaN`, e.g. `.data[".std_resid"]` where the leverage is 1, or the standard errors of a model with no residual df | null | `NaN`; R's `NA` is still null. Aggregations such as `.mean()` return `NaN` and `.drop_nulls()` keeps the rows | `.fill_nan(None)` |
| `model(..., subset=[True, False, ...])`, a list of booleans | reached R as 1s and 0s, R's row numbers, so the fit used the first row once per True | the rows marked True | none |
| `skmer.model_` | the pymer4 model, not fitted | the fitted pymer4 model, with all its results | none |
| `skmer.feature_names_`, `n_features_in_` | the formula's predictors | design-matrix columns without the intercept, e.g. `speciesGentoo` | none |
| `skmer(..., family="binomial").predict()` | predicted probabilities | class labels from `.classes_`: the class R models where its probability is above 0.5 | the column of `.predict_proba(X)` for the class R models, `[:, 1]` for 0/1 responses |
| `skmer(..., family="binomial").score()` and default scoring in `cross_val_score()`, `GridSearchCV` | R² | accuracy, on stratified folds when `cv` is an integer | `scoring=make_scorer(r2_score, response_method="predict_proba")` for 0.9's R² |
| `.ranef`, `.ranef_var`, group coefficients after `.set_factors()` or `.set_contrasts()` | random effects in treatment coding | random effects in the requested coding; fixed effects unchanged | none |
| `.vif()` with a factor | one row per level | one row per factor with its generalized VIF, as `car::vif()` reports | none |
| `lmer.fit(conf_method="wald")` | t tests with residual df | lme4's normal intervals | `"satterthwaite"`, the default |
| `.result_fit` of `glm` families tested with t (gaussian, Gamma, quasi), `glmer` families with a dispersion parameter, and aliased terms | `parameters::model_parameters()` | `broom::tidy()`: normal Wald intervals (`confint.default()`) for those `glm`; lme4's normal p-values without `df` for those `glmer`; aliased terms kept as rows of missing values | none |
| `compare()` of binomial or poisson `glm` models | F tests | likelihood-ratio tests, R's default for these families | `test="F"` for 0.9's tests |
| `compare()` of REML mixed models with the same `model.matrix()` | compares ML refits | compares the REML fits (`refit="auto"`), and says so in the table's subtitle | `refit=True` |
| bootstrapped `lm`, `glm` with `scale(x)`, `poly(x, 2)`, ... | each resample recomputed the transform | each resample keeps the original data's values, as `predict()` does | none |
| `lm`, `glm` percentile bootstrap intervals | | shift slightly: `boot::boot.ci()` interpolates between order statistics | none |
| `.design_matrix` | distinct rows | one row per observation used in the fit | `.unique()` |
| `glm.fit(True)`, `glmer.fit(True)` | `exponentiate=True` | `summary=True` | `.summary(exponentiate=True)` |
| `.empredict(at, False)` | `apply_transforms=False` | `type=False` | drop the argument |
| `.emmeans(apply_transforms=...)`, `.empredict(apply_transforms=...)` | applied transforms | silently ignored | pass raw values; R applies formula transforms |
| `.link` | `"default"` | the link R uses, e.g. `"logit"` | none |
| `.summary(pretty=False)`, `rfuncs.get_summary()` | R's `summary()` from the coefficients on | R's full `summary()`, starting with the call, e.g. `lm(formula = mpg ~ wt, data = data)` | none |
| `tidystats.summary_lm_table()` and the other `tidystats.tables` functions | 2 decimals by default | 3, as `.summary()` | `decimals=2` |

### Code that now raises an error

| Old code | Error | Use instead |
|---|---|---|
| `.set_transforms(...)` | `ValueError` | a transform in the formula, or a new column (see [below](#replacing-set-transforms)) |
| `.unset_transforms()`, `.show_transforms()` | `AttributeError` | none needed |
| `lmer(..., contrasts=...)` and other models | `ValueError` | `.set_contrasts()`, or `C()` in the formula. `.emmeans(contrasts=...)` is unchanged |
| `model(..., offset=array)` | `ValueError` | `offset(o)` in the formula, where `o` is a column of the data |
| `model(..., subset=[1, 2, 5])`: numbers, which 0.9 passed to R as its 1-based row numbers | `ValueError` | one True or False per row, e.g. `subset=data["cyl"] > 4` |
| `conf_method="kenward"`, `"kr"`, `"normal"`, `"residual"`, `"ml1"` or `"betwithin"` | `ValueError` | `lm`: `"wald"`, `"boot"`; `glm`: `"wald"`, `"profile"`, `"boot"`; `lmer`: `"satterthwaite"`, `"wald"`, `"profile"`, `"boot"`; `glmer`: `"wald"`, `"profile"`, `"boot"` |
| `.fit()` with `model_parameters()` options | `TypeError` | `.fit(conf_level=0.9)` for the interval level; otherwise `tidystats.model_params(model.r_model, ...)`, which gives `lmer` fits Satterthwaite tests by default |
| `glm.fit(type_predict=...)`, `glmer.fit(type_predict=...)` | `TypeError` | `.predict(data, type=...)` |
| `.predict(data, type_predict=...)` | `TypeError` | `.predict(data, type=...)` |
| `glmer(formula, data)` without `family` | `TypeError`; `family=None` raises `ValueError` | `family="binomial"`, ...; `lmer` for a gaussian model with the identity link |
| `.jointtest()` before `.fit()` | `ValueError` (0.9 fitted the model) | `.fit()` first |
| `model.formula = ...` | `AttributeError` | create a new model |
| `glm.fit(exponentiate=True)`, `glmer.fit(exponentiate=True)` | `TypeError` | `.summary(exponentiate=True)`, `tidystats.fixed_effects(model, exponentiate=True)`, or `expressions.logit2odds()` on group estimates |
| `compare(..., as_dataframe=...)` | `TypeError` | `compare()` returns a polars DataFrame; `pretty=True` returns the formatted table |
| a formula call that discards a setting, e.g. `factor(g)` after `.set_contrasts({"g": "contr.sum"})` | `ValueError` | drop the call, or use `C()` |
| `.predict()`, `.emmeans()`, `.summary()`, ... after `.set_factors()`, `.set_contrasts()` or assigning `.data`, without refitting | `ValueError` | `.fit()` again |
| `.result_fit_stats` before `.fit()`, or after `.set_factors()` or `.set_contrasts()` | `ValueError` (0.9: `None`, or the previous fit's statistics) | `.fit()` first |
| data with a column name starting with `.` | `ValueError` | rename the column; R's added columns start with `.` |
| `save_model()` of an unfitted model | `ValueError` | `.fit()` first |
| `.vif()` of a model with one term | `ValueError` | none |
| `skmer(..., family="binomial").fit()` with a response that is not two classes, e.g. proportions or a factor with three levels | `ValueError` | `glm` for proportions with weights; a two-level response |
| `skmer(..., family="binomial").fit()` with a response that changes `y`, e.g. `I(y > 1)` | `ValueError` | pass `y` that holds the two classes, e.g. `y > 1`, as the response or in `factor()` |
| `skmer.predict()` of a mixed model given only some of the columns of its random-effect terms (grouping columns and variables used only in those terms) | `ValueError` | give all of them, or none for fixed-effects-only predictions |
| `skmer(..., family="binomial").predict()` on rows with a missing predictor | `ValueError` | drop or impute those rows, or `.predict_proba()`, which gives them `NaN` |
| `.fit()`, `.summary()`, `.predict()`, ... on a model saved by 0.9 | `ValueError`; the saved data and results load for reading | create the model again from the original data |

### Renamed or removed

| 0.9 | 0.10 |
|---|---|
| `.factors`, `.contrasts`, `.transformed` | `.show_factors()`, `.show_contrasts()` |
| `.conf_method`, `.conf_level`, `.nboot`, `.data_augmented` | removed; they were always `None` |
| `.result_fit` columns `t_stat`, `z_stat` | `statistic`; tables of t tests also have a `df` column |
| `.cis` (`lmer`, `glmer`) | `.result_boots_summary`, on all four models: R's `broom::tidy()` of the bootstrap (`term`, `statistic`, `bias`, `std_error`, `conf_low`, `conf_high`) |
| `glm.predict(type_predict=)`, `glmer.predict(type_predict=)` | `type=` |
| `tidystats.to_dict()` | `tidystats.R2dict()`, named like the other converters (`R2polars()`, `R2numpy()`) |
| `tidystats.bootMer(nsim=, conf_method=)` | `nboot=`, `conf_type=` |
| `tidystats.bootstrap_model(n_cpus=)`, `bootstrap_params(n_cpus=)` | `ncpus=` |
| `tidystats.model_icc()` returned one ICC per grouping factor | R's default, the adjusted and unadjusted ICC of the model; pass `by_group=True` for the 0.9 table |
| `tidystats.model_performance_cv()` used k-fold cross-validation, averaged over folds | R's defaults, a holdout sample with the indices computed once; pass `method="k_fold", stack=False` for the 0.9 result |
| `tidystats.easystats.bootstrap_params()` summarized with the mean | R's default, the median; pass `centrality="mean"` for the 0.9 result |
| `skmer`: `X` of the formula's predictors with the group column last | `X` of the variables on the formula's right-hand side, grouping variables included, matched by name for a DataFrame and by position for an array |
| `skmer.coef_` with the intercept; `coef_rfx_` | `coef_` without it, and `intercept_`; `coef_varying_` (alias `coef_rfx_`) |
| `skmer.model_terms_`, `term_response_`, `term_ffx_`, `term_rfx_` | removed |
| `.data` columns `fitted`, `resid`, `hat`, `cooksd`, `std_resid`, ... | `.fitted`, `.resid`, `.hat`, `.cooksd`, `.std_resid`, ... |
| `.data` columns converted by `.set_factors()`, `_orig` columns, formula terms such as `factor(cyl)` | removed; `.data` keeps your columns and their types |
| `.result_fit_stats` columns `r_squared`, `adj_r_squared`, `sigma` | `R2`, `R2_adjusted` (`lm`), `R2_marginal`, `R2_conditional` (mixed models), `R2_Tjur` (binomial `glm`), `Sigma` |
| columns such as `cyl_L` and `C(g, contr_sum)1` in `.design_matrix` and group estimates | R's names: `cyl.L`, `C(g, contr.sum)1` |
| `.anova()` column `model term` | `term` |
| `.anova(auto_ss_3=False)`: R's column names, no term names | `broom::tidy()` format: `term`, then e.g. `df`, `sumsq`, `meansq`, `statistic`, `p_value` |
| `from pymer4.models import compare` | `from pymer4 import compare` |
| `compare()` returned a great_tables table | a polars DataFrame with `model` and `formula` first; `pretty=True` for the table |
| `summary_glm_table(show_odds=)`, `summary_glmm_table(show_odds=)` | `exponentiate=` |
| `.report()` | removed; `print(tidystats.report(model))` gives the text. R's `report` package uses residual degrees of freedom for `lmer` models, so its intervals and tests differ from `.summary()`, which uses Satterthwaite's |
| `tidystats.plutils.unmake_factors()` | removed |
| `lmer._REML` (0.9.3) | `.REML`, read-only; after `.fit()`, lme4's `isREML()` of the fit. `glmer` has none |
| `load_dataset("sleepmissing")`, `load_dataset("credit-mini")` | removed; they had no data file |

New names that replace older ones, which still work:

| Old name | New name |
|---|---|
| `.anova()`, `.result_anova`, `.summary_anova()` | `.jointtest()`, `.result_jointtest`, `.summary_jointtest()` |
| `.result_fit_stats` | `.diagnostics` |
| `.ranef` | `.varying_offsets` |
| `.ranef_var` | `.varying_spread_corr` |
| `.result_emmeans` | `.effects` |

(replacing-set-transforms)=
### Replacing `.set_transforms()`

Transform predictors in the formula, or add a column with `pymer4.expressions`, e.g. `data.with_columns(x_rank=rank("x"))`.

| `.set_transforms()` | In the formula | New column |
|---|---|---|
| `{"x": "center"}` | `center(x)` | `center("x")` |
| `{"x": "zscore"}` | `standardize(x)` | `zscore("x")` |
| `{"x": "scale"}`, which divided by the standard deviation without centering | `scale(x, center = FALSE, scale = sd(x, na.rm = TRUE))` | `scale("x")` |
| `{"x": "rank"}` | use a new column: R would rank new data separately | `rank("x")` |
| any of these with `group="g"` | use a new column: R would recompute group values on new data | e.g. `center("x").over("g")` |

`.predict()`, `.empredict()` and `.emmeans(at=...)` take raw values of predictors transformed in the formula, and R applies the training data's mean, SD or range. If the transform is inside another call, e.g. `I(center(x)^2)`, R recomputes it on new data and predictions are wrong without an error; use `poly(x, 2)` for a quadratic. For a column you added, such as `x_rank`, pass values of that column.

## From 0.8 and earlier to 0.9

If you were using a version of `pymer4` older than `v0.9.X` you can refer to the notes and table below for how to migrate your workflow. These changes were motivated by two goals: (a) making a more consistent and intuitive API; (b) simplifying library maintenance and extensibility. In particular, we now offload *all computations* to R including multi-core parallelization (e.g. for bootstrapping) by leveraging various popular R libraries (e.g. `broom`, `lme4::bootMer`). Python code is almost entirely a means to store and convert the inputs and outputs of a variety of R functions in the [`tidystats`](../api/tidystats.md) module using [`polars` dataframes](https://docs.pola.rs/api/python/stable/reference/index.html).

### API Changes

| New models classes | Old model classes |
|---------|---------|
| `lm()`  | `Lm()` |
| `glm()`  | `Lm()`; only `family ='binomial'`|
| `lmer()`  | `Lmer()` |
| `glmer()`  | `Lmer()`; with `family` kwarg |

| Function | New models API | Old model API |
|-------|---------|---------|
| Create a model | `model('y ~ x', data=polars_df)` | `Model('y ~ x', data=pandas_df)` |
| Fit a model | `.fit()` | same | 
| ANOVA table | `.jointtest()` (alias `.anova()`) | `.anova()` | 
| Marginal estimates & comparisons | `.emmeans()` / `.empredict()` | `.post_hoc()` | 
| Parameter estimates | `.params`, `.result_fit` | `.coef` | 
| Fit statistics | `.diagnostics` (alias `.result_fit_stats`) | `.AIC`, `.BIC`, etc | 
| Group coefficients (BLUPs) LMMs/GLMMs | `.varying_params` | `.fixef` | 
| Group random effects LMMs/GLMMs | `.varying_offsets` (alias `.ranef`) | `.ranef` | 
| Random-effect SDs and correlations LMMs/GLMMs | `.varying_spread_corr` (alias `.ranef_var`) | `.ranef_var` | 
| Use various statistical functions | `pymer4.tidystats` (R-based) | `pymer4.stats` (python-based) |

### Deprecated Features

- Removed support for `Lm2()` models
- Removed permutation-based inference for, e.g. `model.fit(permute=1000)`
- Removed miscellaneous stats and simulation functions

### Planned Improvements

You can see the updated [development roadmap on github](https://github.com/users/ejolly/projects/1/views/1?query=sort%3Aupdated-desc+is%3Aopen)

- additional models (e.g. ordinal regression via `ordinal::clm`)
