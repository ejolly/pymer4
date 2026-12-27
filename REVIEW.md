# 0.10.0 branch review

Date: 2026-12-25. Scope: all of `pymer4/` and `docs/` on branch `0.10.0` (121 commits ahead of `main`), read by nine reviewers, one per area. Each finding gives the location, the problem, the fix, and whether the fix changes the API.

Marks: **✔** reproduced a second time after the review; **(read)** found by reading the code, not run. Unmarked findings were run once by the reviewer.

No statistic from `explore()`, `mediate()` or `compare()` disagreed with the direct R call. The cases compared are listed under "Checked and sound".

## Work order

1. Bugs fixed without an API change (section 1).
2. Decisions on departures from R and on naming (section 2).
3. Cleanup, docs and test repairs (sections 3 to 6). New tests are listed for approval before they are written.

Commits: section 1 `650bd2f`, its tests `6e2b0bb`; section 2 `070db4e`, tests `1f9f1c5`, docs `1f16087`; three bugs found while fixing `708dc77`; cleanup for sections 3 to 5 `771424a`. Everything after `771424a` is committed too, through `da8bad9`.

## 1. Bugs fixed without an API change

Status (2026-12-25): all of 1.1 to 1.15 are fixed and committed (`650bd2f`), and were reviewed by two independent reviewers; `pixi run ok` passes. The 16 tests at the end of this section are written and committed (`6e2b0bb`); each fails when its bug is put back.

### Bridge

- **1.1 ✔ `Date` columns reach R as date-times.** `tidystats/bridge.py:242-265` (`polars2R`). pandas hands rpy2 a naive `datetime64`, which rpy2 reads as local time, so a `pl.Date` becomes `POSIXct` in seconds. `y ~ d` on ten daily dates gives slope 0.000023; the per-day slope is 2.018. The value depends on the machine's time zone. Naive `pl.Datetime` also returns from R time-zone-aware. Fix: send `Date` as day counts with R class `Date`; treat naive datetimes as UTC.

### Models

- **1.2 ✔ `lmer.empredict()` loses Satterthwaite df above 3000 rows.** `models/base.py:952`; `models/lmer.py` has no override. `emmeans`, `emtrends`, `jointtest` and `explore` pass `_emmeans_options` (`lmer.df`, `lmerTest.limit`); `empredict` does not. On 3600 rows it returns `df = inf` and `asymp_LCL`. Fix: base `emmeans`, `emtrends` and `empredict` add `self._emmeans_options`; delete the `lmer.emmeans` and `lmer.emtrends` overrides, which only add those options.
- **1.3 ✔ `subset=` crashes `fit()`.** `models/base.py:481-489` (`_get_fits_resids`). Used rows are computed as all rows minus R's NA-dropped rows, which is wrong when `subset` removes rows: `OutOfBoundsError: gather indices are out of bounds`. Fix: take the used rows from R (row names of `model.frame()`) through a `tidystats` helper. The helper is `tidystats.used_rows(model, data)`; `dropped_rows`, which counts within the subset, is removed (Eshin, 2026-12-25).
- **1.4 ✔ `result_anova` and `result_vif` survive a refit and the factor and contrast setters.** `models/base.py:514-519, 568-572, 597-601, 686-690`. The reset block is written four times and misses both. `summary_jointtest()` then returns a table for an unfitted model. Fix: one private `_clear_results()` that also clears `result_anova`, `result_vif` and `_report`.
- **1.5 `lm` and `glm` bootstrap warnings are logged but never printed.** `models/lm.py:71`. `lm.fit` lacks `@enable_logging`, so the bootstrap runs after `base.fit` has printed and returned. `glm(...).fit(conf_method="boot")` printed nothing while `r_console` held "glm.fit: algorithm did not converge". Fix: decorate `lm.fit` and `glm.fit`.

### Wrappers

- **1.6 ✔ `ts.predict(se_fit=True)` is ignored for `lm` and `glm`.** `tidystats/multimodel.py:69-71`. The branch calls the generic `stats::predict(object, ...)`, so rpy2 does not translate `se_fit` and R drops it. Fix: call `predict_lm` or `predict_glm`, chosen as `confint()` chooses.
- **1.7 `ts.augment()` and `ts.glance()` lack `@ensure_r_input`.** `tidystats/broom.py:214-260`. A polars `newdata` raises `NotImplementedError`; a pymer4 model or an unsupported input raises `UnboundLocalError`. `tidy()` has the same `if/elif` with no `else`. Fix: add the decorator to both and an `else` that raises `multimodel._unsupported_model_error`.

### Summary tables (`tidystats/tables.py`)

- **1.8 ✔ Fit statistics are truncated.** `:77-84` (`_format_stat`). `int(value)` cuts toward zero: log-likelihood −74.33 shows as −74, AIC 156.65 as 156, residual deviance 10.06 as 10. Fix: integers only for df and nobs; round the rest to `decimals`.
- **1.9 ✔ Significance stars are off at the boundaries.** `:20-31` (`_sig_stars`). p = .001, .01, .05, .1 give `**`, `*`, `.`, nothing; R's `symnum` gives `***`, `**`, `*`, `.`. Fix: `<=` at each upper bound.
- **1.10 Correlation rows are mislabelled.** `:374-379`, `:516-521`. `str.split(".").list.get(0)` turns `cor__(Intercept).Days` into `Subject-cor | (Intercept)`. A slope term with a dot in its name (`hand.L`) would also be cut (read). Fix: strip only the `sd__` or `cor__` prefix.
- **1.11 Random-effect rows are sorted across groups.** `:387-389` and the `glmer` copy. `sort(by="statistic")` puts one group's correlation after another group's SD, and the sort is not stable. Fix: keep `broom.mixed::tidy()`'s order and move Residual last.
- **1.12 `compare(pretty=True)` abbreviates statistics.** `:693-705`. `compact=True` shows 1786.47 as `1.79K`. Fix: drop it.
- **1.13 `compare(pretty=True)` formats counts as decimals and blanks real zeros.** `:684-716`. Row ids show as `1.00`, `npar` as `4.00`, `Res_Df` as `30.00`. `fill_null(0.0)` with `sub_zero()` hides a true Df of 0. Fix: `fmt_integer` for ids and counts; `sub_missing` on nulls.
- **1.14 The `lm` F-test p-value is rounded before the `< 0.001` check.** `:122-124`. p in [0.00095, 0.001) shows as `p = 0.001`. Fix: format with `_format_p_values`.

### Logging in `mediate()` and `compare()`

- **1.15 R's warnings never reach the user.** `mediate.py:72-74`, `compare.py:72-73`. With a factor treatment and the default `control_value=0, treat_value=1`, R warns "treatment and control values do not match factor levels; using 4 and 6"; it lands in a model's `r_console` unprinted. The same happens to lme4's "refitting model(s) with ML". The log is never cleared, so repeated calls accumulate. Fix: clear the log, then print what R adds during the call.

### Found while fixing

- **Fixed**: `boot_lm` re-applied the original `subset` to each resample, refitting on too few rows (14 of 19 in the check). With `subset`, its intervals equal a bootstrap of the pre-filtered data; without, they are unchanged.
- **Fixed**: `predict`, `confint`, `tidy`, `glance` and `augment` chose between `lm` and `glm` by `model$method == "glm.fit"`, which is false for a `glm` fit with another method (brglm2, glm2, a function). They use R's class through one `multimodel._is_glm`.
- **Fixed**: `plot_design` row labels ignored `subset` after a fit.
- **Changed inside the fixes**: the factor and contrast setters clear `result_fit` and `params` too; `mediate()` and `compare()` print pymer4's own notes (`QUASI_BAYES_NOTE`, `REML_NOTE`) with R's messages, and one call's messages replace those of the previous `mediate()` or `compare()` on that model; the `glm` bootstrap summary header has the DF and null-deviance lines of the non-bootstrap one; header statistics show exactly `decimals` places; `UNPRINTED_R_MESSAGES` lives in `models/rconsole.py`.
- **Decided (Eshin, 2026-12-25)**: `predict(se_fit=True)` and `predict(interval=...)` return R's `as.data.frame()` of the result as a polars table (`fit`, `se_fit`, `df`, `residual_scale`; `fit_fit`, `fit_lwr`, `fit_upr` with `interval`), from `ts.predict` and `model.predict`. A plain call still returns an array.
- **Fixed**: a model fitted with `na.action = na.exclude` crashed `fit()`: `broom::augment()` needs the rows R dropped passed as `data=` to return them. `_get_fits_resids` passes them, found with `tidystats.augmented_rows()` (the row names of R's `fitted()`); `.fitted` equals R's for all four classes, with and without `subset`.
- **Fixed**: an unfitted model's `.design_matrix`, `plot_design()` rows and `show_factors()` levels ignored `subset`. `tidystats.design_matrix()`, `design_rows()` and `declarations.factors_in_use()` take `subset` and pass it to `model.frame()`.
- **Fixed**: `compare()` of `lm` and `glm` models read each model's `.diagnostics` inside its logging block, which pointed R's output at the last model; they are read before the block.
- **Decided (Eshin, 2026-12-25)**: `mediate()` and `compare()` get `verbose=True`; `verbose=False` prints neither R's messages nor pymer4's notes, which stay in the log.

### Tests for the fixes (approved by Eshin, 2026-12-25)

| Fix | Test | Compares with |
|---|---|---|
| 1.1 | `test_lm_date_predictor_matches_r` | `coef(lm(y ~ d, data.frame(d = as.Date("2024-01-01") + 0:9, y = y)))` |
| 1.2 | `test_lmer_empredict_satterthwaite_above_3000_rows` | `summary(emmeans::ref_grid(m, at = list(Days = c(0, 5)), lmer.df = "satterthwaite", lmerTest.limit = Inf), infer = c(TRUE, FALSE))` |
| 1.3 | `test_subset_augmented_columns_match_r` (four classes; NAs and `subset`) | `fitted(m)`, `residuals(m)` by row name; `predict(m, type = "link")`, `residuals(m, type = "deviance")` for `glm`, `glmer` |
| 1.3 | `test_boot_lm_subset_matches_prefiltered` | `boot::boot` on the pre-filtered rows, same seed |
| 1.4 | `test_setters_clear_results` | after `fit`, `anova`, `vif`, `set_factors`: results are `None` and `summary_jointtest()` raises |
| 1.5 | `test_glm_boot_warnings_print_once` | `capsys`: the bootstrap warning once with `verbose=True`, nothing with `False` |
| 1.6 | `test_predict_se_fit_lm_glm` | `predict(m, d, se.fit = TRUE)` for `lm` and a binomial `glm` |
| 1.6 | `test_predict_glm_with_custom_method` | `predict(glm(am ~ wt, binomial, mtcars, method = function(...) glm.fit(...)), type = "response")` |
| 1.7 | `test_augment_glance_polars_newdata_and_pymer4_model` | `broom.mixed::augment(m, newdata = head(d, 5))`; `broom::glance(m)` |
| 1.8 | `test_summary_header_rounds_fit_stats` | `logLik(m)`, `AIC(m)`, `BIC(m)` |
| 1.9 | `test_sig_stars_at_cutpoints` | `symnum(c(.001, .01, .05, .1), cutpoints = c(0, .001, .01, .05, .1, 1), symbols = c("***", "**", "*", ".", " "))` |
| 1.10, 1.11 | `test_lmer_summary_random_effect_rows` | `broom.mixed::tidy(m, effects = "ran_pars")` terms, groups and order |
| 1.12, 1.13 | `test_compare_pretty_matches_anova_print` | `anova(lm(mpg ~ wt + hp), lm(mpg ~ wt + qsec))`: integer counts, Df 0, blank F and p; an `lmer` pair's `-2*log(L)` in full |
| 1.14 | `test_lm_header_p_value_below_001` | a fit whose F-test p is in [0.00095, 0.001) |
| 1.15 | `test_mediate_prints_r_warning_once` | `capsys`: R's "do not match factor levels" warning once per call, once in `r_console` after two calls |
| 1.15 | `test_compare_prints_r_messages_once` | `capsys`: "refitting model(s) with ML" once per call, once in `r_console` |

## 2. Decisions

Status (2026-12-25): every decided item below is implemented, by five implementers with separate files, and read by three independent reviewers who compared the results with direct R calls; their findings are fixed. `emtrends(by=)` (2.18) is unchanged by decision.

Decided during implementation (Eshin, 2026-12-25):

- `predict()` keeps `type`; passing `type_predict` raises `TypeError`, because R would ignore it and predict on the response scale.
- `tidystats.predict()` returns R's `as.data.frame()` of the result as a table whenever R returns a list or a matrix: `se_fit=True`, `interval=` and `type="terms"`.
- `compare()` and `mediate()` take `verbose=True`; `compare(pretty=True)` shows the headers R prints.
- Bootstrapped fits set `result_boots_summary` on all four classes (`broom::tidy()` of the bootstrap: `term`, `statistic`, `bias`, `std_error`, `conf_low`, `conf_high`); `lmer.cis` is removed.
- `.formula` is a read-only property holding the formula as written.
- `tidystats.formula_variables()` is added, so `skmer` makes no R calls of its own.
- `skmer`: `intercept_` is separate from `coef_`; `feature_names_` names the design-matrix columns and `n_features_in_` counts them; `coef_varying_` holds each group's coefficients, with `coef_rfx_` as its alias; `verbose` is a constructor parameter.
- `formulae` is no longer a dependency.

Also decided (Eshin, 2026-12-25): `explore.py`'s `_as_factors` is removed; `skmer`'s `X` holds the formula's right-hand-side variables; `tidystats.report()` accepts a pymer4 model like the other wrappers.

### Decided (Eshin, 2026-12-25)

For 2.8 to 2.14 the decision is the recommendation made in this review.

| # | Item | Decision |
|---|---|---|
| 2.1 | `lmer.simulate()` keeps the fitted random effects by default (`re.form=NULL`); R's `simulate.merMod` draws new ones (`re.form=NA`). ✔ Row-0 variance over 200 draws: 1013 against 2566. `models/lmer.py:454-469` | Use R's default. |
| 2.2 | `explore(how="ame", p_adjust=...)` refuses `bonferroni`, `hochberg`, `hommel`, `BH`, `BY`. `explore.py:264` | Accept every method R's `p.adjust()` accepts and list them in the docstring. |
| 2.3 | `explore(weights=...)` refuses `outer` and `flat`. `models/base.py:1048` | Keep the four values. Remove the docstring's pointer to "other options". |
| 2.4 | `make_factors` sorts levels as text (`10, 2, 9`; `B, a, b`); R gives `2, 9, 10` and `a, b, B`. `tidystats/plutils.py:72-76`. `skmer` uses it. | Match R. |
| 2.5 | `mediate(conf_method="perc" or "bca")` names the bootstrap interval type, which `.fit()` calls `conf_type`. `mediate.py:24,54` | Rename to match `.fit()` and say in the docstring what it refers to. |
| 2.6 | `pymer4.scale` divides by the SD without centering. `expressions.py` | Keep. The docstring gives the R call it equals, `x / sd(x, na.rm = TRUE)`; R's `scale(x, center = FALSE)` divides by the root mean square, not the SD. |
| 2.7 | `.formula` strips spaces inside string literals: `ref = "a b"` shows as `"ab"` in `repr`, table titles and plots. `models/base.py:268-269` | Fix. |
| 2.8 | `ts.model_matrix(unique=True)` drops duplicate rows: ✔ 29 of 32 for `mpg ~ wt`. Both internal callers pass `unique=False`. `tidystats/stats.py:98-111` | Remove the argument; R's `model.matrix()` has none. |
| 2.9 | `ts.model_params()` on an `lmer` fit returns `parameters`' residual-df tests (`df_error = 176`; Satterthwaite gives 22.8 and 161). Nothing in pymer4 calls it; `docs/pages/migrating.md:42` sends users to it. `tidystats/easystats.py:197-209` | Default `ci_method="satterthwaite"` for `lmer` fits, under the Satterthwaite exception; a user's `ci_method` wins. The docstring states the default and that `glmer` fits keep Wald z tests. |
| 2.10 | R factors return as plain `Categorical`, losing level order and unused levels. `tidystats/bridge.py:315-349` | Return `pl.Enum` with R's levels. |
| 2.11 | `lmer.jointtest()` lets `lmer.df` or `mode` override Satterthwaite (deliberate, commit `c40fd35`); `emmeans()` and `emtrends()` raise a duplicate-keyword `TypeError`. `models/lmer.py:335-344, 379-389, 428-438` | `emmeans`, `emtrends` and `empredict` follow the same rule: Satterthwaite unless the user passes `lmer.df` or `mode`. Done with fix 1.2. |
| 2.12 | `compare()` refits every model with default arguments when one is unfitted or bootstrapped (✔ discards draws and fit options); `mediate()` and `jointtest()` also refit silently. `compare.py:66-71`, `mediate.py:69-71`, `models/base.py:724-725` | `compare()` and `mediate()` fit only unfitted models; `jointtest()` gets `@requires_fit`. |
| 2.13 | ✔ `set_contrasts(normalize=True)` divides a matrix of contrasts by its overall norm (row norms 0.5 and 0.866 for `[[-1,1,0],[-1,-1,2]]`); also on `main`. `models/base.py:679-681` | Divide each contrast by its own norm. |
| 2.14 | `glmer()` defaults to `family="gaussian"`: lme4 hands the fit to `lmer` with a deprecation warning, `r_model` is a plain `lmerMod` without Satterthwaite df, and a `control` dict fails. `models/glmer.py:27` | No default family; `glmer` requires one. |

### Open, with a recommendation

- **2.15 Parameter names.** Decided (Eshin, 2026-12-25): the Recommended column, with `r_model` as the R model argument.

  | Concept | Variants | Recommended |
  |---|---|---|
  | Interval method (wald, satterthwaite, profile, boot) | `conf_method` in `.fit()`, `ts.fixed_effects()` | `conf_method` |
  | Bootstrap interval type (perc, bca, ...) | `conf_type` in `.fit()`; `conf_method` in `mediate()`, `ts.boot()`, `ts.boot_lm()`, `ts.bootMer()`, `ts.bootMer_ranef()`, `lmer._bootstrap` | `conf_type` everywhere (2.5 settles `mediate()`) |
  | Resamples | `nboot`; `nsim` in `ts.bootMer()`, `ts.bootMer_ranef()` | `nboot` |
  | CPUs | `ncpus`; `n_cpus` in `ts.bootstrap_model()`, `bootstrap_params()` | `ncpus` |
  | Confidence level | `conf_level`; `ci` in `ts.get_predicted()`; none in `.fit()` | `conf_level`; add it to `.fit()` |
  | Prediction scale | `type`; `type_predict` in `glm.predict()`, `glmer.predict()` | `type` (also ends the duplicate-keyword `TypeError` on `predict(type="link")`) |
  | Return the formatted table | `summary=True` in `.fit()`, `.jointtest()`; `pretty=True` in `.summary()`, `compare()` | keep both: `summary=` asks a method for its table, `pretty=` chooses the table's form |
  | Decimals | 3 in `.summary()`; 2 in `ts.summary_*_table`, `ts.anova_table`; none in `compare()` | 3 everywhere; add `decimals` to `compare()` |
  | Extra R arguments | dict parameters with mutable `{}` defaults (`jointtest_kwargs`, `anova_kwargs`, `bootMer_kwargs`); `**kwargs` elsewhere | keep the dicts where a method calls two R functions; default them to `None` |
  | R model argument | `model` in 46 `tidystats` functions; `r_model` in 12 (`easystats.py`, `rfuncs.get_summary`) | `r_model` for every function that works on the R model; the docstring says a pymer4 model is also accepted and unwrapped. `model` stays for functions that need a pymer4 model (the table builders in `tables.py`) |
  | `seed` | `lmer.fit(seed=)`; none in `mediate()` | add `seed` to `mediate()` |

- **2.16 Result attributes.** Stored: `result_fit`, `result_boots`, `result_vif`, `result_anova`, `result_emmeans`, `result_fit_stats`, `ranef`, `ranef_var`. Property aliases: `result_jointtest`, `effects`, `diagnostics`, `varying_offsets`, `varying_spread_corr`, `fixef`; method aliases `anova`, `summary_anova`. `lmer._bootstrap` sets an undocumented `self.cis` (`models/lmer.py:179`) that survives later fits. `.report()` prints and stores `_report`; `.summary()` returns its table.
  - Decided (Eshin, 2026-12-25): the aliases stay, for backwards compatibility. The rule applies to names added from here on: `result_*` for a table a method produces, a plain noun for a property of the fitted model. `self.cis` is removed; `result_boots_summary` replaces it on every class.
- **2.17 `result_fit` statistic column.** `models/base.py:423` renames broom's `statistic` to `t_stat` or `z_stat`, which is neither broom's name nor emmeans' `t_ratio`. `compare()` keeps raw `anova()` names (`Pr(>F)`, `Pr(>Chisq)`, `Sum of Sq`, `Res_Df`, `Resid_ Df` with a space), while `jointtest(auto_ss_3=False)` returns `broom::tidy.anova()` names.
  - Decided (Eshin, 2026-12-25): `result_fit` keeps broom's `statistic`; the summary table labels the column t or z as it does now. `compare()` builds its table with `broom::tidy()` as `tidy_anova` does, giving `p_value`, `statistic`, `df`.
- **2.18 `emtrends(by=)` maps to R's `specs`; `emmeans(by=)` maps to R's `by`.** `models/base.py:913`. Deliberate: `.superpowers/specs/2026-12-14-group1-fixes.md` item 6 records that Eshin considered R's meaning and kept this one. It agrees with `explore()`: `emtrends("x", by="g")` and `explore("x ~ g")` both send `g` as `specs`, and `explore` sends its own `by` terms as R's `by`. No change.
- **2.19 Other behaviour changes.** Decided (Eshin, 2026-12-25): the recommendation for each, except the `bootMer(exponentiate=True)` and `RESERVED_NAMES` items, which are open.
  - `ts.confint()` returns no term column (✔ `tidystats/multimodel.py:131-132`); for `lmer` it returns six unlabelled rows, four null. Recommended: add `term` from R's row names, as `stats.cor()` does.
  - `emmeans(interaction=...)` without `contrasts` is silently ignored (`tidystats/emmeans_lib.py:165`, `:213`). Recommended: raise `ValueError`.
  - `verbose=` reaches R from `emmeans()` and `emtrends()`, and `empredict(verbose=False)` passes it to `ref_grid()` (`models/base.py:129-139`). Recommended: the decorator pops `verbose`; document it on each method.
  - `ts.boot()` drops `**kwargs` for `lm` and `glm` without a message (`tidystats/multimodel.py:173-181`). Recommended: raise `TypeError`.
  - Decided (Eshin, 2026-12-25): `ts.bootMer(exponentiate=True)` stays and exponentiates the fixed effects only, as `broom.mixed::tidy(exponentiate=TRUE)` does; random-effect SDs and correlations are left as they are (`tidystats/lmerTest.py:177-185`). `lme4::bootMer()` has no such argument: pymer4 passes it to `broom::tidy.boot()`, which exponentiates every statistic, and pymer4's statistic holds the fixed effects and the SDs in one vector.
  - Decided (Eshin, 2026-12-25): `RESERVED_NAMES` (`explore.py:33`) keeps the 12 names marginaleffects 1.0.0 also refuses (`sanity_reserved`). The overlap is deliberate (commit `0ca383a`, spec `2026-12-10-w26-notebooks-on-0.10.0.md`): pymer4's error names the column and `how="mem"`, where R's only says to rename it. Not reported upstream. `df`, `rowid`, `predicted`, `tmp_idx`, `newdata` and `marginaleffects_internal`, which fail under `how="ame"` with pandas, `KeyError` or broadcast errors, are added.
  - `.data` can be reassigned, leaving results and `design_matrix` stale (`models/base.py:274-275`). Recommended: a property whose setter clears results.
  - `config.check_modelfit` prints and swallows errors, so `test-install` exits 0 on a broken install (read; `config.py:56-62`). Recommended: re-raise.
  - `pymer4.__version__` does not exist. Recommended: export it.
  - `skmer` (section 3.1).

## 3. Structure

Status (2026-12-25), by subsection. "Kept" means Eshin decided to leave it.

- **3.1 `skmer`**: done with section 2 (`070db4e`). `docs/tutorials/09_sklearn.ipynb` is its tutorial. Decided (Eshin, 2026-12-25): with a binomial or quasibinomial family `skmer` is a scikit-learn classifier: `classes_` from R's response, `predict()` returns labels (probability above 0.5), `predict_proba()` returns R's probabilities, `.score()` is accuracy, `fit()` raises unless the response has two classes, and `predict()` raises for rows with missing predictors. The built-in scorers (`"accuracy"`, `"roc_auc"`, `"neg_log_loss"`) work, and `OneVsRestClassifier` around it handles three or more classes; the tutorial shows both. Multinomial regression (`nnet::multinom`) is not wrapped.
- **3.2**: kept. `ts.summary_*_table` take a pymer4 model and read its private fit settings (Eshin, 2026-12-25). The builders use `model._is_mixed`.
- **3.3**: done except `explore.py`. Six wrappers replace the R calls in `models/base.py`, `compare.py` and `models/rconsole.py`: `stats.family()`, `stats.contrast_codings()`, `declarations.factor_columns()`, `base.summary_text()`, `lme4.is_reml()`, `base.set_warn_immediate()`. `get_summary` returns `summary_text()`: R's full summary for all four classes, of a copy of the model whose call names the function and its arguments (`lm(formula = mpg ~ wt, data = data)`), as `tidystats.mediate()` does for mixed models. `broom.py` no longer computes `np.exp()`; `_r_dropped_rows` is gone. `skmer.py` reads the response through `stats.model_response()`, `base.as_character()` and `stats.used_rows()`. Kept (decided): `explore.py` reads R's `p.adjust.methods` and a formula's variables itself, and assembles its emmeans and marginaleffects calls at package root.
- **3.4**: done. `tidystats/lme4.py` holds the lme4 and reformulas functions, `lmerTest.py` only `lmer`, `boot_lib.py` `boot_lm` (named like `emmeans_lib.py`, because `tidystats.boot` is a function). Every earlier import path still works.
- **3.5**: done (`771424a`), and the mixed-model check inside `tidystats` is one helper, `lme4._is_mixed()`, which asks R (`inherits(model, "merMod")`). `glm` and `glmer` share `summary` and `plot_fit` through `_ExponentiableMixin`; every class has a `_conf_methods` attribute and one error message; the four summary builders share their header, stars, random-effects and table code; `emmeans()` and `emtrends()` share `_contrast_table`.
- **3.6**: dead private code is removed (`771424a`): the `rconsole` handlers, `keep_log`, unused table variables, the dead `compare.py` branch, commented-out code and stale TODOs. Kept (Eshin, 2026-12-25): the public functions with no callers, the functions used only by their tests, and the bundled CSVs. `lmer.REML` is a public read-only property shown in the repr. `lmer.fixed_names`, the unused `lib_boot` in `multimodel.py` and the `conda-forge-pypi` step of `prep-conda-forge` are gone; the `random` polars namespace stays (decided).
- **3.7**: done (`771424a`): `to_dict` docstring, `_align_rows` as a join, `lmer._bootstrap` joins with `maintain_order`, `check_rlibs` reads package names, the `{{ }}` R string, the summary tables' column order (Estimate, SE, CI in every table). `ensure_r_input` converts positional and keyword arguments the same way (a positional dict reached the wrapped function unconverted; `avg_slopes(model, "wt", {...})` failed). `R2polars` gives character, logical and integer columns their R type when they have no rows or only `NA` (they arrived as `Float64`; in pymer4's own tables this was the `label` column of `residual_panels()` when no point is labelled). Two R columns that would share a name (`a.b`, `a_b`) raise a `ValueError` naming them. R's `NaN` stays `NaN` and `NA` is null (decided); summary tables leave both blank. `explore()` formulas take columns with a dot in their name, with `"mem"` and `"ame"`. Kept (decided): the length of `explore_ame`.

### 3.1 `skmer` (`models/skmer.py`)

- **✔ `set_params` never re-picks the model class** (`:436-457`, `:45-64`). `model_class="auto"` is resolved in `__init__`. `skmer("Reaction ~ Days").set_params(formula="Reaction ~ Days + (1|Subject)")` stays `lm`; R fits `1 | Subject` as a logical term (`coef_ = [251.4, 10.47, nan]`) with no error. `set_params(family="poisson")` on an `lm` drops the family. `GridSearchCV` sets parameters this way.
- `get_params()` returns the resolved class, not `"auto"`; `set_params` ignores unknown keys (sklearn raises); an invalid `model_class` raises `KeyError`.
- `fit()` calls only `model_._initialize()` and sets `fitted = True` (`:288-299`), so `model_.summary()` raises `TypeError` and `model_.result_fit` is `None`. R's fit warnings are captured and never printed.
- `fit()` reads `X.shape` and `X[:, -1]` before `np.asarray(X)` (`:256-270`): pandas and list inputs fail in `fit` and work in `predict`.
- It parses formulas with the Python `formulae` package (`:5, 51, 235-238`), against the no-parser rule. `ts.findbars()` (`tidystats/lmerTest.py:275`) does this in R and has no callers. `formulae` is in `pyproject.toml:84` only for this.
- It builds factors with `make_factors`, not `set_factors()`.
- `_make_dataframe` (`:81-142`) collects `all_vars` and `group_vars` for a branch that cannot run; the dtype block (`:152-168`, `:345-362`) and group lookup (`:172-181`, `:367-376`) are copied between `fit` and `predict`.
- Fix: store parameters as given, resolve the class in `fit()`, use `BaseEstimator`'s `get_params`/`set_params`, call `model_.fit()`, detect random effects with `findbars()`, drop `formulae`. Changes `get_params()` output and `set_params` errors.

### 3.2 Functional core depends on the shell

- `tidystats/tables.py` reads `model._fit_kwargs` (`:89, 94, 154, 269, 381, 404, 523, 546`), `model._result_fit_odds()` (`:256, 504`), `.diagnostics`, `.result_fit`, `.varying_spread_corr`, `.result_anova`. The exported `ts.summary_*_table` functions work only on pymer4 models. Fix: pass tables and fit settings as arguments, or move the builders beside the models (changes exported signatures).
- `tables.py:646, 667-668` detect a mixed model with `hasattr(model, "varying_spread_corr")`; `model._is_mixed` exists.

### 3.3 R calls outside `tidystats`

- `models/base.py:615-633` `_factor_columns()` calls `terms`, `model_frame`, `is_factor`, `all_vars`, `parse`; it belongs with `factors_in_use()` in `declarations.py`.
- `models/base.py:672` checks coding names against `dir(lib_stats)`; `tidystats/stats.py:363` maps them again.
- `compare.py:25-43` calls `logLik`, `attr`, `lme4::isREML`.
- `explore.py:27-28, 299` calls R; the module assembles emmeans and marginaleffects calls at package root.
- `rfuncs.get_summary` (`rfuncs.py:7`) recompiles an R string on each call and is exported as `pymer4.get_summary`.
- `tidystats/broom.py:161-163` computes `np.exp()` of R's Wald intervals; `lib_base.exp(confint_default(model))` keeps it in R.
- `tidystats/stats.py:207-209` `_r_dropped_rows` is an `ro.r()` string; `stats::na.action()` returns the same rows (needs a guard for `NULL`).

### 3.4 Module contents against names

`tidystats/lmerTest.py` holds lme4 functions (`fixef`, `ranef`, `bootMer`, `ngrps`, `varcorr`, `lmer_control`) and `reformulas::findbars`. `stats.py` holds `boot_lm` (boot) and `matrix_rank` (base). Bootstrapping is spread over `stats.boot_lm`, `lmerTest.bootMer`/`bootMer_ranef`, `multimodel.boot`, `easystats.bootstrap_model`/`bootstrap_params`. Renaming modules changes import paths.

### 3.5 Duplication

- Mixed-model check, five ways: `isinstance(model, RS4)` in `multimodel.py` and `lmerTest.py:151, 227`; `ro.methods.RS4` in `broom.py`; `compare._is_mixed` (`compare.py:30`) and `mediate.py:77`; `model._is_mixed`; unused `easystats.is_mixed_model`.
- glm check written inline at `broom.py:58-63, 228-232, 254-258` and `multimodel.py:123-127`, beside `broom._is_glm()` (`:69`).
- `glm.summary`/`glmer.summary` (`glm.py:77-97`, `glmer.py:86-106`) and `glm.plot_fit`/`glmer.plot_fit` (`glm.py:99-110`, `glmer.py:108-119`) are identical. `glm.fit` and `glmer.fit` only re-pass arguments.
- Allowed `conf_method` values come from `_conf_methods` class attributes (`lm`, `glm`) and from module constants chosen by `self.family is None` (`lmer.py:22-23, 265-267`).
- `tables.py:98-603`: the four summary builders repeat the diagnostics extraction, stars and p-value block, `sig_codes` string (six copies) and GT chain; `lmer` and `glmer` share the random-effects block (`:365-402`, `:503-544`). Each writes its subtitle twice (boot and non-boot) and the copies have drifted: the `glm` boot subtitle lacks the DF and null-deviance lines, and `glm` prints df as `30.000` where `lm` prints `29`.
- `emmeans_lib.py:160-176` and `:208-224`: the contrast and interaction tail of `emmeans()` and `emtrends()`. `explore.py:256-260` repeats `model.emtrends()`'s slope logic (`base.py:905-917`).

### 3.6 Dead code

- `plutils.RandomExpr` (`plutils.py:88`): importing `pymer4.tidystats` registers a global polars `.random` namespace. No callers; documented at `docs/api/tidystats.md:150`.
- No callers and no tests: `easystats.get_fixed_params`, `is_mixed_model`, `model_icc`, `model_performance_cv`, `bootstrap_params` (not in `__all__`); `lmerTest.is_singular`, `findbars`; `stats.matrix_rank`; `tidystats.base.summary` ("Currently unused"); `plutils.expand_grid`; `bridge.R2con` (`bridge.py:569`, dead goo.gl link).
- Used only by their own tests: `bootMer_ranef`, `bootstrap_model`, `get_predicted`, `model_params`, `varcorr`.
- `models/rconsole.py:58-75`: `_r_warnerror_handler`, `_r_print_handler`.
- `models/base.py:112-159` `enable_logging`: unused `keep_log` option; the `else: new_messages = self.r_console` branch looks unreachable (read).
- `models/lmer.py`: `_REML` (`:62`, read only by `test_lmer.py:318,324`); `fixed_names` (`:141`); the `getattr(self, "_init_kwargs", {})` shim (`:84-85`); `_fit_kwargs` always records `save_boots=True`.
- `tables.py:339-340, 353-357, 476-477, 490-494`: `df_resid` and `reml` computed and unused; `:381-385, 523-527`: a redundant `satterthwaite` branch.
- `compare.py:109-114`: the `when(col(pcol).lt(0.0))` branch never fires; only the cast to float is needed.
- `glm.py:6-8`, `glmer.py:8`: unused `lib_stats`. `multimodel.py:10-12`: unused `lib_boot`, `lib_broom`, `lib_broom_mixed`.
- Commented-out code: `bridge.py:80, 94, 164`. Stale TODOs: `easystats.py:97-99`, `lmerTest.py:119`.
- `pymer4/resources/gammas.csv`, `titanic_train.csv`, `titanic_test.csv`: named only in `io.py:102-116`, a hand-kept copy of the directory listing.
- `pyproject.toml:142`: `prep-conda-forge` depends on `conda-forge-pypi`, which is not defined.

### 3.7 Readability

- `bridge.ensure_r_input` (`:169-198`, `:483-519`) runs six converters on every argument; positional and keyword arguments take different paths (a positional dict raises `NotImplementedError`; `[1, None]` raises `TypeError` while `["a", None]` becomes `c("a", NA)`; `pl.Series` and tuples are not converted). `ensure_py_output` (`:395-453`) holds `ranef`/`coef`-specific code and returns `IntVector`, `BoolVector`, `FactorVector` and `NULL` unconverted. `polars2R` casts integers three times. `__all__` exports `convert_argkwarg_*` and `sanitize_polars_columns`.
- `bridge.to_dict` (`:43-98`): data frames become nested dicts, factors become integer codes, unnamed lists raise, duplicate names collapse; the docstring says otherwise.
- `bridge.R2polars` (`:315-349`): all-NA and zero-row character columns return as `Float64`; R names `a.b` and `a_b` collide with `DuplicateError`; R `NaN` becomes null.
- `explore.explore_ame` (`:267-371`): about 100 lines mixing argument checks, the hypothesis matrix, R calls and renaming. `np.kron(np.eye(n_groups), weights)`, `rows[order][::n_combinations]` and `np.split` depend on an unstated row order. The reserved-name check (`:300`) runs after the contrast set-up. `Term.weights` (`:71-122`) nests a closure with a flag and defines a class inside a property.
- `tables.py:398-402, 540-544`: random and fixed effects are stacked through an empty numpy row and `diagonal_relaxed` concat; a boot `lmer` table orders columns Estimate, CI, SE and a non-boot one Estimate, SE, CI. great_tables row groups do this directly.
- `models/lmer.py:145-210, 273-288`: `_bootstrap`'s `conf_method` parameter is the interval type; `default_conf_method` is assigned in one branch and read in a ternary; the `ranef_var` join (`:205-207`) has no `maintain_order`.
- `models/base.py:64-69` `_align_rows`: a `-1` sentinel, `replace(-1, None)`, then `gather` (moot after fix 1.3).
- `tidystats/lmerTest.py:155-172`: `{{ }}` in an R string that is not an f-string.
- `config.check_rlibs` (`config.py:43`) scans every cell of `installed.packages()`, versions and paths included.

## 4. Smaller bugs and messages

Status (2026-12-25): fixed and committed (`771424a`, or `070db4e` for `logit2prob`, the grouping-only coding check, the mediation message and AME labels), except as listed.

- `prepare_new_data`: unchanged, because R does the same (`predict()` on a double group column with integer training IDs fails with "new levels detected"); the docstring says so.
- `io.py`: paths and checks are fixed; `load_model` reads the `.rds` when it is there and otherwise the R model joblib saved, and `save_model` writes both, for use from R.
- Exponentiated estimates that are nonzero and below `10^-decimals`, or at least 1e6, show in scientific notation.
- `plots.explore` (Eshin, 2026-12-25): `scatter_kws` go to `ax.scatter`, `line_kws` to `ax.plot`, and `**kwargs` to `sns.FacetGrid` only; any other keyword raises `TypeError`. `plot_explore()` lists `.explore()`'s `how`, `type`, `p_adjust` and `weights` in its signature, after `formula`; passing one without a formula raises `ValueError`. A user `hue_order` moves the points.
- Exponentiated estimates carry R's name (Eshin, 2026-12-25): `tidystats.coefficient_name()` reads `attributes(parameters::model_parameters(m, exponentiate = TRUE))$coefficient_name` ("Odds Ratio", "IRR", "Prevalence Ratio", or "Coefficient" when R has no special name), used for the summary table's estimate header and the x axis of `plot_fit(exponentiate=True)`. Unexponentiated output reads "Estimate". `plots.fit()` is unchanged; its grid can be relabelled.
- `explore("factor(cyl)")` raises an error that names the column to use.
- Summary tables (`771424a`): `df` header and whole-number `glm` df; default `decimals=3` in `ts.summary_*_table`; the family line has no nested italics.

- `expressions.logit2prob` (`:89`) returns NaN for large logits. Fix: `1 / (1 + (-x).exp())`.
- `declarations.check_declarations_kept` (`:222`) raises for a grouping-only `(1 | factor(g))` with a declared coding, which lme4 never uses.
- `declarations.prepare_new_data` (`:257-288`): float IDs in new data do not match integer training IDs for grouping columns (R labels 100000.0 as `1e+05`).
- `io.py:35, 39, 43, 66`: `filepath.replace(".joblib", ".rds")` replaces every occurrence (read); `assert` checks vanish under `python -O`; joblib already pickles `r_model`, so the `.rds` is redundant.
- `simulation.py:180, 332`: a later level's ID column silently replaces an earlier variable of the same name; the docstring says it raises. `:324-329`: `nest_level(n=[1, 2])` under three parents raises numpy's broadcast error before the intended message.
- `tables.py:255-259, 503-507`: exponentiated estimates use fixed decimals (0.000309 shows as `0.000`; a large intercept as `156,145,483.506`).
- `plots.py:404, 421`: one `draw_kws` goes to `ax.plot` and `ax.scatter`, so `s=` works for one layout only; a user `hue_order` does not move the dodge offsets (read). `plots.py:146`: the x axis reads "Estimate" for odds ratios.
- `explore.py:423`: `explore("factor(cyl)")` fails with "emmeans has no contrast method named 'factor'".
- `mediation.py:38`: the missing-column message names the argument (`treat`), not the user's column.
- AME label columns are `str` where emmeans' are `cat`.

## 5. Docs

Status (2026-12-25): docstrings and pages were edited with sections 1 and 2 (`650bd2f`, `070db4e`, `1f16087`) and the cleanup (`771424a`), but the items below have not each been rechecked against the code. Rechecked today and fixed: `design.md` no longer names the removed steps; `docs/api/tidystats.md` has the residuals section; R reference links are unversioned (218 links, each distinct URL returning 200; base R, lme4, lmerTest, broom.mixed and mediation on rdocumentation.org, broom, emmeans, easystats and marginaleffects on their own sites); `make_rfunc`'s example runs as a doctest; `tidyverse` is replaced by `tibble` in `pyproject.toml` and `check_rlibs`, and the `r-reformulas` comment names the five functions used. The changelog, migration guide, API pages and tutorials cover the changes after `771424a`, and the notebooks are re-run.

- `docs/development/design.md:24-28` describes `_get_design()` (gone), `_get_params()` through `parameters::model_parameters()` (now `broom::tidy`), and `_get_fit_stats()` as a fit step (now on first read).
- `docs/api/tidystats.md` has no section for `tidystats.residuals`.
- `"bca"` is listed for mixed models (`multimodel.py:154`, `lmerTest.py:140, 219`, `models/lmer.py:158`); R refuses it for a parametric bootstrap.
- Mediation: an `lm` or `glm` mediator with a mixed outcome is called unsupported (`tidystats/mediation.py:33-36, 125`, `mediate.py:64`, `docs/tutorials/08_mediation.ipynb`). R runs it when the mediator model has one row per group with matching IDs. The reworded error is wrong when only the IDs mismatch.
- Mediation: `tidystats/mediation.py:88-95, 112` and `CLAUDE.md` say `mediate()` compares the call head with `"lmer"`. `mediate()` looks only at class; the comparison is in `print.summary.mediate.mer`. The class change is needed for `mediate()`, the rename for the summary table.
- `explore` docstring (`models/base.py:998`): interval columns follow the test (t or z), not the model class (a Gamma `glm` returns `lower_CL` and df); the mean column is also `rate` or `response`; AME contrast labels are made by pymer4, not marginaleffects; "Tables keep the names of the R package that made them" is false for AME (`explore.py:350-370`). The list of names that return wrong numbers (`base.py:987`, `marginaleffects.py:44, 78`) omits `unique`, `idx`, `DT1`.
- `jointtest` (`base.py:713-719`) says Type III, but `auto_ss_3=False` gives Type I for `lm`, `glm`, `glmer`; no R links. `vif` and `report` have no R links. `_initialize` (`:349-354`) documents `**kwargs` it lacks. `simulate` says "same number of rows as the original data". `emtrends` (`:881, 909`) does not say that `contrasts=` without `by` contrasts every grid point.
- `summary()` (`base.py:1117`) says p-values are rounded to `decimals + 1` places; the code uses significant figures. `.summary()` docstrings say "Print" and return a table.
- `stats.py:233` `sigma()` is the square root of the dispersion; `lmerTest.py:77` `ranef` is annotated `-> ndarray`; `:250` `is_singular()` cites lmerTest and calls lme4; `stats.py:67` `anova()` cites `anova.glm` and calls the generic.
- `models/lmer.py:145-210` `_bootstrap` cites `confint.merMod`, easystats and `lm()`, and "Returns: tuple" for a method that returns `None`.
- `emmeans_lib.py:120, 135, 182, 230`: links to emmeans 1.3.5.1; `model` args omit `glmer`; `emtrends` "returns marginal effects and/or means"; `:158` passes `spec=`, which works by R's partial matching.
- `expressions.py` and `docs/api/expressions.ipynb` do not say that model transforms belong in the formula, or that an expression column is computed once and not re-applied to new data.
- `rfuncs.py:53-56`: the `make_rfunc` example is not valid Python.
- R reference links mix 80 version-pinned rdocumentation URLs (`stats/versions/3.6.2` ×31, `emmeans/versions/1.3.5.1` ×8, `broom/versions/0.7.0` ×6) with 41 unversioned ones and pkgdown sites.
- Missing `Returns:` on `glm.summary`, `glmer.summary`, `model.report`, `check_declarations_kept`. No R link on `ts.multimodel.boot`, `ts.stats.dropped_rows`.
- `pyproject.toml` and `check_rlibs` require `tidyverse`; only `tibble` is imported. The `r-reformulas` comment (`pyproject.toml:63`) names one of four functions used.
- Typos: `bridge.py:466, 484, 571, 574`; `plutils.py:90`.

## 6. Tests

Status (2026-12-25): done; `pixi run tests-all` passes with 409 tests (400 before: 20 deleted, 11 added by splitting tests into parametrized cases, 18 new). Eshin approved every category below, the tests in "Proposed tests", and `test_na_exclude_fitted_matches_r` and `test_unfitted_design_matrix_uses_subset`. Each new or repaired test was shown to fail with its expectation changed. No tests are added for the explore-plot keywords or the coefficient names (Eshin, 2026-12-25).

- **Cannot fail as named**: each test compares with the R call, or is deleted where another R-backed test covers it. `test_load_model_restores_r_model` writes a different R model to the `.rds` after saving, so it fails if the `.rds` is not read.
- **Against the test rules**: hand calculations and pymer4-against-pymer4 references are replaced with R calls; tests of R's own behaviour and duplicates are deleted.
- **Proposed tests**: written, except `test_lmer_boot_matches_bootmer` (`test_lmer_boot_conf_level_matches_bootmer` covers it) and `test_compare_lm_matches_r` (`test_compare_tidy_matches_r[lm]` covers it).
- **Housekeeping**: tests that span classes live in `test_models.py`; R is called through the `r_table` and `r_vector` fixtures (`test_mediate.py` keeps its own helpers, which pass R functions between calls); `slow` marks the tests over about 2 s; `pixi run tests` runs 403 tests in 49 s (375 in 45 s before).
- **Found by the tests and fixed**: an unfitted model's `.design_matrix` kept factor levels that `subset` or missing values remove (`factor(cyl)6` with `subset = cyl != 6`), unlike the fitted one; `_r_design_matrix` passes `drop.unused.levels = TRUE` to `model.frame()`, as `lm()` and lme4 do.
- **Added** (Eshin, 2026-12-26): `test_glm_boot_matches_r_boot` against `boot::boot()` and `boot.ci()`; `test_lmer_boot_rank_deficient` against `lme4::bootMer()` on a model with an aliased column; `test_residual_panels_mixed_na_exclude` against lme4's residuals and Q-Q positions. The last found that `residual_panels()`, and so `plot_resid()`, failed for a mixed model fitted with `na.exclude`: the Q-Q positions counted the rows R returns as `NA`. They are left out, as lattice leaves them out. `compare()` of `glm` models is compared with the whole `anova()` table (`test_compare_tidy_matches_r[glm]`), and `skmer` with two grouping factors is in `test_skmer_partial_grouping_columns`.

### Cannot fail as named

- `test_lm.py:359` `test_unbalanced_anova`: `assert not typ3.equals(typ1)` compares tables with different columns.
- `test_io.py:6, 23` `test_saveload_*`: assert only `result_fit`, which joblib pickles; they pass if the `.rds` is never read. The "lm" test fits a `glm`.
- `test_lm.py:449` `test_mixed_emmeans`: float `!=` on estimates; pymer4 against pymer4.
- `test_funcs.py:176` `test_model_params`: equal shapes only.
- `test_lmer.py:427` `test_compare_reports_r_fit_statistics`: expected values come from pymer4.
- Shape or type only: `test_funcs.py:39, 51, 120`; `test_lmer.py:15, 133`; `test_glmer.py:12, 49`; `test_lm.py:99, 1366`; `test_glm.py:9`.

### Against the test rules

- Hand calculations as the reference: `test_lm.py:191, 387, 618`; `test_missing_data.py:42-58`; `test_skmer.py:171-178`.
- pymer4 against pymer4: `test_glm.py:58`, `test_glmer.py:111`, `test_funcs.py:148` (links only differ); `test_lmer.py:285`, `test_glmer.py:195`, `test_skmer.py:239`.
- R's own behaviour: `test_lm.py:660` and `test_lmer.py:454` (two copies); `test_funcs.py:91`; `test_explore.py:431`.
- One behaviour, several tests: `jointtest` at `test_lm.py:295, 1072, 1394` and `test_lmer.py:369, 383, 418`; `test_lm.py:646` repeats `:589-593`; `test_lmer.py:226` overlaps `test_compare_refit_matches_r`.

### Listed exceptions without a full test

AME link-scale intervals and z tests (only `glm`); `residual_panels` reference lines, Cook's contours and the added 0 line; the mediation namespace call; `tidystats.mediate()` keeping `boot = FALSE`; `.wtres` in the `augment` row fix.

### Proposed tests (approved by Eshin, 2026-12-25)

| Test | R call it compares with |
|---|---|
| `test_explore_ame_glmer_intervals` | `avg_predictions(glmer(...), hypothesis = function(x) qlogis(...), transform = plogis)` |
| `test_explore_ame_lmer_z_tests` | `marginaleffects::avg_predictions(lmerTest::lmer(...))` |
| `test_residual_panels_reference_lines` | `qqline(rstandard(m))`; `sqrt(0.5 * p * (1 - h) / h)`; the 0 line of `plot.merMod` |
| `test_mediate_keeps_datawizard_standardize` | `predict(lm(mpg ~ datawizard::standardize(wt), d))` after `mediate()` |
| `test_lmer_boot_matches_bootmer` (slow) | `confint(lme4::bootMer(m, fixef, nsim = 50), type = "perc")` |
| `test_predict_simulate_match_r` (four classes) | `predict(m, nd, re.form = NA, type = "response")`; `simulate(m, nsim = 2, seed = 1)` |
| `test_compare_lm_matches_r` | `anova(lm(Balance ~ 1, d), lm(Balance ~ Income, d))` |
| `test_glmer_profile_ci_matches_r` (slow) | `confint(m, parm = "beta_", method = "profile")` |
| `test_load_model_restores_r_model` | `predict(readRDS(path), d)` |
| `test_skmer_coef_matches_r` | `coef(lm(...))`, `lme4::fixef(...)` |

Tests for the section 1 fixes are listed with the fix report.

### Housekeeping

- `test_funcs.py:12` imports `test_install`, which pytest collects as a test.
- The `slow` marker does not follow run time: unmarked bootstrap tests at `test_lm.py:14, 99`, `test_lmer.py:69, 226, 465`, `test_glm.py:9`, `test_missing_data.py:61` and profile tests at `test_lmer.py:718`, `test_glmer.py:218`, `test_lm.py:1238`; most marked tests run under 0.6 s. Only `test_glmer_boot`, `test_easy_boot`, `test_bootMer` and `test_dispersion_glmer_ranef_var[boot]` take over 2 s.
- Three ways of calling R: the `r_table` fixture; inline `ro.r("function(d) ...")` at `test_lm.py:733, 747, 792, 830, 851` and `test_lmer.py:335`; module-level `lib_stats` in `test_glmer.py:9`, `test_funcs.py:17`.
- Datasets reloaded where fixtures exist (`test_lmer.py:16-19, 170, 227`; `test_glmer.py:14-17`; `test_skmer.py:13-17`, four of them unused).
- Commented-out code: `test_lm.py:225-229, 239, 257`; `test_io.py:10, 28`; `test_skmer.py:25`.
- `test_lm.py` (1400 lines) holds `glm`, `lmer` and `glmer` tests; `test_glm.py:128` tests `glmer`; `test_glmer.py:333` tests `lmer`; `test_funcs.py` is the tidystats and bridge file.
- Hard to follow: `test_lm.py:960` (nine parameters and a branch), `:1275` (R code templated by string), `:1120` (a branch that overrides a parameter).

## 7. Second review, of the code written for sections 3 to 6

Status (2026-12-25): fixed; `pixi run tests-all` passes with 423 tests, lint is clean and the docs build succeeds. Three reviewers read the new code (models and wrappers, plots and `explore`, `skmer`) and one rechecked section 5; a fifth then read the fixes. Eshin decided each item marked "decided".

### `skmer`

- **`classes_` was R's labels, not `y`'s** ✔: `factor(y)` with 0/1 gave `['0', '1']` and `.score()` raised; `I(y > 1)` scored 0.09 for an accuracy of 0.78. `classes_` holds `y`'s two values in `y`'s dtype, sorted, and `predict_proba()`'s columns follow it (decided: in R's level order, scikit-learn's scorers read the wrong column for a factor with unsorted levels: `roc_auc` 0.228 for 0.772). A response that is not `y` or `factor(y)` raises at `fit()` (decided).
- **`y` lost its type** ✔: an `Enum` or pandas categorical became text, so `glm` fitted where `skmer` failed, and `factor(y)` lost the level order. A polars or pandas `y` reaches R as it is; a pandas categorical becomes a factor in its category order.
- **A failed fit left a half-updated estimator** ✔. A fresh estimator stays unfitted and a failed refit keeps the earlier fit; `classes_` and `coef_varying_` are removed when they no longer apply.
- **`weights` as a column name always failed** ✔. The column is kept for the fit.
- **Some of the random-effect columns at `predict()`** dropped every random effect without a message. Raises unless all or none are given (decided), slope variables used only in random-effect terms included. `tidystats.formula_variables()` returns the grouping variables (`grouping`).
- R's "y values must be 0 <= y <= 1" is raised as a `ValueError` that says to use `factor()`.

### Models and wrappers

- **`subset`** ✔: integers were read by R as row numbers, floats too, a polars Series failed, a mask with a missing value crashed, and R recycles a mask of the wrong length without a message. `subset` takes one True or False per row as a list, tuple, array or Series; a missing value leaves the row out, as in R; anything else raises, also when `.data` is assigned (decided; listed in `CLAUDE.md`).
- `summary(pretty=False)` sent R's warnings to another model's log. Fixed.
- `plot_design()` lost a factor's label when `subset` or weights removed a level. Fixed.
- `family="inverse.gaussian"` raised `AttributeError`; both it and `inverse_gaussian` are accepted (decided). `set_contrasts()` accepts `contr_sum` as well as `contr.sum` (decided).
- `summary(pretty=False)` expanded a `.` formula. Prints as R does.
- `load_model()` reads the R model from the `.rds` when it is there and otherwise from the `.joblib`; `save_model()` writes both (decided).
- Results and state are read-only properties backed by private attributes (decided, option 1 of three); `__setstate__` moves the names earlier versions saved.
- `prep-conda-forge` depended on a task that does not exist. Removed (decided).

### Plots and `explore`

- Every plot function sends `**kwargs` to `sns.FacetGrid` only and takes drawing styles in a named dict: `scatter_kws`, `line_kws`, `bar_kws`, `heatmap_kws`, `hist_kws` (decided). `data=`, `hue_kws=` and grid arguments a plot sets itself raise a `TypeError`. Figures for calls without style keywords are unchanged, pixel for pixel.
- An array `hue_order` crashed. Fixed. `plot_explore()` has `verbose` (decided).
- `explore("pairwise(factor(cyl))")` gets the error that names the column.

### Docs

- Of the 49 claims in section 5, 41 were already fixed; the rest are fixed: the reserved-names sentence in `explore`, eight pinned R links, `design.md` on what clears cached results, missing R links and `Returns:` sections.
- Removed from `migrating.md` and from the fixes in `new.md`: rows about `plot_explore()` and `explore()`, which 0.9 did not have.

### Kept

- Star imports from `tidystats.lmerTest` and `tidystats.stats` give only the names each module defines (decided; no migration row).
- A `color` in `scatter_kws` or `line_kws` colours every hue level; documented (decided).

### Open

- Fixed (`6cc22e7`): `None` among numbers in a list reaches R as `NA`; `plot_explore()` rejects a keyword before R runs.
- Fixed (decided): `explore()` formulas take columns and levels named after Python keywords (`class`), with `"mem"` and `"ame"`; `fit(conf_method="profile", profile_varying=True)` gives the random-effect standard deviations and correlations profile intervals, as `confint(method = "profile")` does, at R's cost (0.4 s to 9.2 s on the sleep model).
- Fixed: `explore("factor(cyl)[4 - 6]")` raises an error that names the column to use, `cyl[4 - 6]`.
- Fixed (decided): `fit(profile_varying=True)` raises unless `conf_method="profile"`.
- Third review, of `e6d3e79..da8bad9` (one reviewer, every finding reproduced), fixed: the `lm` summary header printed `nan` and a stray `*` where R reports `NaN` (it reads "null", as for `NA`); `explore()` formulas take every R name with a dot (`x.1`, `Score..1.`), read before Python parses the formula; a date-time column with `NaN` stays a date-time; the column-collision error names both R columns; the `.explore()` docstring says dots and keywords work; `model_response()` names a matrix response's columns as the bridge does.
- Fixed (decided, `2456aa2`): `explore(how="ame")` tables have the predictor column types of `how="mem"`: an `Enum` of the levels asked for when the levels are text, numbers for a factor made in the formula such as `factor(cyl)`. The two paths agree in type and values on 7 formula shapes for a declared factor, a text column and `factor(cyl)`.
- Checked, no change: the third review's two suspicions. The null filters at `lmer.py:199` and `plots.py:213, 498` read tables where R returns `NA`, not `NaN`: rank-deficient `lm` and `glm` coefficients, non-estimable emmeans rows and contrasts, and `ranef_var` intervals after default, profile and bootstrap fits. `plot_explore(x=, hue=, col=)` takes the table's column names, so a column `my.class` is `x="my_class"`; `x="my.class"` raises a `ValueError` that lists the names to choose from.
- `test_load_old_style_state` is written; `test_subset_numbers_raise` and `test_data_subset_length_raises` are not (Eshin).

## Checked and sound

- **`explore()`** against emmeans and marginaleffects, to 1e-5: `lm`, binomial `glm`, `lmer` (Satterthwaite df) and `glmer`; means, pairwise and custom contrasts, slopes, factor × factor, factor × continuous and continuous × continuous interactions, `by` groups, `at` values including `factor()` made in the formula, declared and reordered factors, adjustment within `by` groups, link-scale AME intervals.
- **`mediate()`** against `mediation::mediate()` with the same seed: `lm`/`lm` (BCa, `conf_level`, weights), `glm` mediator and outcome, covariates, treatment × mediator interaction with `control_value`/`treat_value`, `lmer`/`lmer`, `lmer` mediator with `lm` outcome, `glmer` mediator with `lmer` outcome. The copied summary expressions match mediation 4.5.1. The user's models and R's RNG are untouched. `R_REFUSALS` match only R's specific errors.
- **`compare()`** against `anova()`: `lm`, `glm` (Chisq, F, Gamma), `lmer` with `refit="auto"` on both branches, `glmer`, mixed classes, mismatched data.
- **`residuals.py`** against `stats:::plot.lm`, `lme4:::plot.merMod`, `lme4:::qqmath.merMod` in R 4.5.3 and lme4 2.0.6: residual types, Q-Q positions and line, scale-location, Cook's contours, labelled points.
- **`plots.py`**: no seaborn statistics, no theme or rcParams; `_grid` routes keywords as documented; reference lines sit at the right value on link and exponentiated scales.
- **`fixed_effects()`** against R for all four classes, including aliased coefficients; the broom.mixed `augment` workaround does what `CLAUDE.md` says and no more.
- **Bridge**: `con2R` matches `gmodels::make.contrasts`; declared levels and contrasts reach fixed and random-slope terms; `prepare_new_data` handles unseen, missing and NA levels; nulls, Enum order, large integers, empty and single-row frames convert correctly.
- **Models**: every method that calls R routes its output, except those in 1.5 and 1.15; `@requires_fit` guards are in place; save and load keep factors, contrasts, bootstraps and a working `r_model`; seeded bootstraps reproduce.
- **`simulation.py`**: seeded, and recovers its parameters when fitted with `lmer` and a logistic `glm`.
- **Docs**: no notebook or page calls a missing method or attribute; versions agree; every R package imported is in `pyproject.toml` and `check_rlibs`.

## Not covered

By decision (Eshin, 2026-12-26), no tests for: failed `bootMer` replicates, which are hard to force and are R's to handle; `skmer` with interactions, whose formula goes to R as written; `model_performance_cv`, `model_icc` and `report` beyond a smoke run; nested factors with `at=` on a `factor()` term, where pymer4's means can differ from R's (`CLAUDE.md`); `plots.design` with custom contrasts, whose labels are R's.
