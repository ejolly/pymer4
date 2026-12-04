# Legacy-class fixes and behaviour changes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring the fixes and behaviour changes to `lm`, `glm`, `lmer`, `glmer`, `compare` and the `tidystats` wrappers that were made on branch `0.10.0` onto `main`, without any unified-`model` code, re-implemented where the branch departed from "R decides".

**Architecture:** Each task ports one fix from `0.10.0` (source commits named per task; read them with `git show <hash>` and `git diff main 0.10.0 -- <file>`), but writes the code fresh on `main`. Port only what the task describes: the branch's versions of these files also carry unified-model code (`ModelResult`, `unified_model`, `extract.py`, `boot_cases(statistic=)`), which stays behind. Tasks 1–8 are bug fixes (a possible 0.9.4); Tasks 9–12 change behaviour users will notice (0.10).

**Tech Stack:** Python 3.12, polars, rpy2, R (stats, lme4, lmerTest, emmeans, parameters, performance, boot), pixi, pytest.

**Spec:** No separate spec. The decisions are in this plan; the user-facing summary of the same changes is the "Changes" and "Fixes" lists of `docs/pages/new.md` on `0.10.0` (`git show 0.10.0:docs/pages/new.md`).

## Global Constraints

- Work on `main` directly; do not create branches. Commit at the end of each task; no AI attribution; never push.
- Gate: `pixi run ok` passes at the end of every task.
- Design rule (added to `CLAUDE.md` in Task 1): R decides, pymer4 translates. Call R's function; R's defaults, labels and numerical methods are the behaviour; no Python copies of R computations; custom R only as glue.
- Tests compare with the direct R call (via `r_table` in `conftest.py`, added in Task 1), not hand calculations. Removed code is deleted with its tests; no test asserts that something is absent or that a removed option raises.
- Do not port from `0.10.0`: anything mentioning `unified`, `ModelResult`, `explore`, `marginaleffects` or `reformulas`; `tidystats/extract.py`; `boot_cases(statistic=)`; `test_kenward_roger_is_not_supported`; `test_vif_of_two_numeric_predictors_is_the_textbook_value`; `test_boot_lm_on_unified_model_with_weights`; `test_boot_lm_refuses_subset_models`; `test_boot_lm_finds_data_local_to_an_r_function`; `test_boot_lm_reads_weights_named_in_the_call`; `test_boot_refits_formula_like_bootstrap_model`.
- R argument names containing dots are passed from Python with the dots: `**{"lmer.df": ..., "lmerTest.limit": ...}`. rpy2 only translates `_` to `.` for an R function's named formals, not for arguments that travel through `...`.
- Docstrings that name an R function link its page in the existing RST style (``` `pkg::fn <url>`_ ```); easystats packages use their reference sites, others `https://www.rdocumentation.org/packages/<pkg>/topics/<topic>`.
- polars, not pandas. Google-style docstrings.

## Review Focus

1. A weighted `lm`/`glm`/`lmer` whose data already has a column named `weights__`: the user's column must not be overwritten silently. Expect a `ValueError` naming the column. Test in Task 7.
2. A model fit on data with missing values, bootstrapped: replicates resample only the rows R used (`na.action`), so each replicate has the original fit's number of rows. Test in Task 7.
3. Two matrix-valued terms whose flattened names collide with an existing column (a data column literally named `poly(x, 2)_1`): conversion still yields unique polars column names. Test in Task 3.
4. `show_odds=True` on a model fit with `conf_method="boot"`: the odds table shows the bootstrap interval exponentiated, not a Wald interval. Test in Task 6.
5. `.data` after a weighted fit holds the user's columns and the augmented columns, and no `weights__` column. Test in Task 7.

---

### Task 1: Satterthwaite df above 3000 rows; design rule in CLAUDE.md

Source: 09881d2 (the `lmer.py` hunks only), 95126ac (CLAUDE.md design rule).

**Files:**
- Modify: `pymer4/models/lmer.py:313` (`anova` `jointtest_kwargs` default), `pymer4/models/lmer.py:349-352` (`emmeans`)
- Modify: `pymer4/tests/conftest.py` (add `r_table`, `mtcars_factor` from `0.10.0`)
- Modify: `CLAUDE.md`
- Test: `pymer4/tests/test_lmer.py`

**Interfaces:**
- Produces: `r_table(code: str, **frames: pl.DataFrame) -> pl.DataFrame` fixture helper in `conftest.py`, exactly as on `0.10.0` (evaluates R code with each frame bound by name, returns the result as polars). Later tasks' tests use it.

- [ ] **Step 1: Port the test.** Copy `test_anova_keeps_satterthwaite_df_above_3000_rows` from `0.10.0:pymer4/tests/test_lmer.py`, and add `test_emmeans_keeps_satterthwaite_df_above_3000_rows`: on the same >3000-row data, `model.emmeans(<factor>)["df"]` equals `emmeans::emmeans(m, ~<factor>, lmer.df = "satterthwaite", lmerTest.limit = Inf)` df via `r_table`, with `rtol=1e-6`. Copy `r_table` and `mtcars_factor` into `conftest.py`.
- [ ] **Step 2: Run; expect FAIL** (`pixi run pytest pymer4/tests/test_lmer.py -k satterthwaite -v`): df are asymptotic (`inf`).
- [ ] **Step 3: Fix.** Pass `**{"lmer.df": "satterthwaite", "lmerTest.limit": float("inf")}` in both places; drop `mode=` and the underscore names.
- [ ] **Step 4: CLAUDE.md.** Add the "Design rule: R decides, pymer4 translates" section from `0.10.0`'s CLAUDE.md, with only the first exception (Satterthwaite at any sample size; drop the clause about `explore()` replicates) and without the two `explore()` exceptions. Add the dotted-argument bullet to Architecture. Replace the two sentences that say docs-build executes notebooks with `0.10.0`'s wording (`execute_notebooks: 'off'`).
- [ ] **Step 5: Run; expect PASS.** `pixi run ok`.
- [ ] **Step 6: Commit** `Keep Satterthwaite df above 3000 rows in lmer.anova and lmer.emmeans`.

### Task 2: R output goes to the model whose method runs; `anova(verbose=)`

Source: 2bff11d, c4124db, and the `base.py` hunks of 58a8a91 that add `_capture_r_output`/`_route_r_output`.

**Files:**
- Modify: `pymer4/models/base.py` (`enable_logging`, `__init__`, new `_capture_r_output`, `_route_r_output`; call `_route_r_output()` at the start of `predict`, `simulate`, `empredict`, `report`, `vif`)
- Modify: `CLAUDE.md` (R console paragraph, as on `0.10.0`)
- Test: `pymer4/tests/test_lm.py`, `pymer4/tests/test_lmer.py`

**Interfaces:**
- Produces: `model._capture_r_output() -> None` (points the rpy2 callbacks at this model and empties `r_console`); `model._route_r_output() -> None` (points the callbacks only). Task 11 uses `_route_r_output`.

- [ ] **Step 1: Port tests** `test_anova_accepts_verbose`, `test_methods_that_call_r_route_its_output_to_their_model`, `test_report_logs_to_its_own_model_not_the_latest_one`. Strip any reference to the unified class.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.** `enable_logging` calls `_capture_r_output()`, passes `verbose` only to methods whose signature takes it or `**kwargs` (`inspect.signature`), and prints captured lines when `verbose` is true.
- [ ] **Step 4: `pixi run ok`; expect PASS.**
- [ ] **Step 5: Commit** `Route R output to the calling model; accept verbose in anova()`.

### Task 3: Bridge conversions

Source: 8a92a32 (`bridge.py`), 608c25a (replaced by a one-line R call, below).

**Files:**
- Modify: `pymer4/tidystats/bridge.py` (`convert_argkwarg_list`, `convert_argkwarg_dict`, `R2polars`)
- Test: `pymer4/tests/test_funcs.py`, `test_lm.py`, `test_glm.py`, `test_lmer.py`

- [ ] **Step 1: Port tests** `test_bool_list_converts_to_r_logical`, `test_model_objects_convert_as_keyword_arguments` (test_funcs), `test_matrix_terms_fit_and_downstream`, `test_matrix_columns_do_not_collide` (test_lm), `test_matrix_term_fits` (test_glm, test_lmer). In `test_matrix_columns_do_not_collide`, the expected names are R's: `make.unique(..., sep = "_")` applied to `names(do.call(data.frame, c(as.list(d), check.names = FALSE)))`, then `.` → `_`; compute the expectation with `r_table`, not by hand.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.**
  - `convert_argkwarg_list`: strings → `StrVector`; a non-empty list of only bools → `BoolVector(arg)` (checked before numbers, since bools are ints); floats → `FloatVector`; ints → `IntVector`.
  - `convert_argkwarg_dict`: values not otherwise converted go through `convert_argkwarg_model`.
  - `R2polars` first passes the R data.frame through a module-level glue function, with a comment block above it stating its argument and return value:
    ```r
    function(d) {
        d <- do.call(data.frame, c(as.list(d), check.names = FALSE))
        names(d) <- make.unique(names(d), sep = "_")
        d
    }
    ```
    R splits a k-column matrix into `name.1` … `name.k`; the existing `.` → `_` mapping makes them `name_1` … `name_k`.
- [ ] **Step 4: `pixi run ok`; expect PASS.**
- [ ] **Step 5: Commit** `Bridge: logical vectors, models in dict arguments, matrix-valued columns`.

### Task 4: `tidystats` wrapper fixes

Source: 83603a9, and the `multimodel.py` hunk of 8a92a32.

**Files:**
- Modify: `pymer4/tidystats/multimodel.py` (`predict`, `simulate`, `coef`, `confint`, `boot`), `pymer4/tidystats/lmerTest.py` (`fixef`, `ranef`)
- Test: `pymer4/tests/test_funcs.py`

**Interfaces:**
- Produces: `_unsupported_model_error(model) -> TypeError` in `multimodel.py`, raised by every dispatching wrapper for input that is neither an R model nor a pymer4 model.

- [ ] **Step 1: Port tests** `test_simulate_all_model_types`, `test_simulate_glm_matches_r`, `test_coef_accepts_non_mixed_model_objects`, `test_coef_rejects_non_models`, `test_mixed_wrappers_accept_model_objects`, `test_boot_rejects_non_models`.
- [ ] **Step 2: Run; expect FAIL** (`simulate` on a glm raises because `stats::simulate_glm` does not exist).
- [ ] **Step 3: Implement.** `predict` and `simulate` call `lib_stats.predict` / `lib_stats.simulate` for every non-mixed model and let R dispatch. Decorate `fixef`, `ranef` and the `multimodel` dispatchers with `@ensure_r_input` so pymer4 models convert. Unsupported input raises `_unsupported_model_error`.
- [ ] **Step 4: `pixi run ok`; expect PASS.**
- [ ] **Step 5: Commit** `tidystats: R dispatches predict/simulate; wrappers accept pymer4 models`.

### Task 5: `compare()` reports R's fit statistics on the right rows

Source: the `models/__init__.py` hunks of 8a92a32 and 2e242e4, except the change to the `test=` default (Task 10).

**Files:**
- Modify: `pymer4/models/__init__.py`, `pymer4/tidystats/tables.py` (`compare_anova_table`, if the port needs it)
- Test: `pymer4/tests/test_lmer.py`

- [ ] **Step 1: Port tests** `test_compare_reports_r_fit_statistics`, `test_compare_mixed_and_ols_in_any_order`.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.** Pass a mixed model first to R's `anova` whenever one is present, since lme4's method only runs when a mixed model is the first argument. Take AIC, BIC and log-likelihood from the table R returns (lme4 refits REML models with ML and sorts rows by number of parameters), and label rows in R's order. Do not compute the statistics in Python.
- [ ] **Step 4: `pixi run ok`; expect PASS.**
- [ ] **Step 5: Commit** `compare(): R's fit statistics on R's rows, models in any order`.

### Task 6: `show_odds` in summary tables, from R

Source: the `tables.py`, `glm.py` and `glmer.py` hunks of 8a92a32 and 2e242e4 for the interface. The odds values are new: R computes them, not Python.

**Files:**
- Modify: `pymer4/tidystats/tables.py` (`summary_glm_table`, `summary_glmm_table`, new `_odds_table`), `pymer4/models/glm.py`, `pymer4/models/glmer.py` (`summary(show_odds=False, ...)`)
- Test: `pymer4/tests/test_glm.py`, `pymer4/tests/test_glmer.py`

**Interfaces:**
- Produces: `_odds_table(model) -> pl.DataFrame`, the `.result_fit` columns on the odds scale.

- [ ] **Step 1: Write tests** `test_summary_show_odds` and `test_summary_table_show_odds` (glm), `test_glmer_summary_show_odds` and `test_glmer_summary_table_show_odds` (glmer). Assert that `estimate`, `std_error`, `conf_low` and `conf_high` of `_odds_table(m)` equal `parameters::model_parameters(m, exponentiate = TRUE)` (`Coefficient`, `SE`, `CI_low`, `CI_high`; glmer with `effects = "fixed"`) via `r_table`, `rtol=1e-6`. Add `test_show_odds_after_boot_exponentiates_boot_interval` (Review Focus 4): after `fit(conf_method="boot", nboot=50)` with an R seed, `_odds_table(m)["conf_low"]` equals `exp` of the stored log-odds bootstrap `conf_low`. Port the check that a non-logit model with `show_odds=True` raises `ValueError`.
- [ ] **Step 2: Run; expect FAIL** (`AttributeError: result_fit_odds`).
- [ ] **Step 3: Implement.** `_odds_table` returns `.result_fit` unchanged when the fit used `exponentiate=True`. Otherwise it calls `model_params(model.r_model, exponentiate=True, **<the fit's model_parameters kwargs>)`. For a bootstrap fit it replaces the interval with `exp` of the stored bootstrap limits. It raises `ValueError` unless the model is binomial with a logit link (`model._convert_logit2odds`).
- [ ] **Step 4: `pixi run ok`; expect PASS.**
- [ ] **Step 5: Commit** `summary(show_odds=True) shows R's odds ratios`.

### Task 7: Bootstrap of lm/glm through `boot::boot`; weights as a data column

Source: the bugs fixed by 8a92a32, ae7419e and 58a8a91 (arguments not reaching the bootstrap, weights left in place, aliased coefficients, `exponentiate`). The implementation is new and much smaller: a short `boot::boot` statistic that refits with `update()`, intervals from `boot::boot.ci`.

**Files:**
- Modify: `pymer4/models/base.py` (`_handle_weights`, `_initialize`), `pymer4/models/lm.py` (`fit`, `_bootstrap`), `pymer4/models/glm.py` (`fit` docstring and argument pass-through), `pymer4/models/lmer.py` (`fit` routes `parallel`, `ncpus`, `conf_type` to `_bootstrap`; `_bootstrap(exponentiate=False)` exponentiates fixed-effect limits), `pymer4/tidystats/stats.py` (new `boot_lm`), `pymer4/config.py` (`"boot"` in `check_rlibs`), `pyproject.toml` (`r-boot` in `[tool.pixi.dependencies]`)
- Test: `pymer4/tests/test_lm.py`, `test_glm.py`, `test_lmer.py`

**Interfaces:**
- Produces: `boot_lm(model, nboot: int = 1000, parallel: str = "multicore", ncpus: int = 4, conf_level: float = 0.95, conf_type: str = "perc") -> tuple[pl.DataFrame, pl.DataFrame]` in `tidystats/stats.py`, decorated `@ensure_r_input`. Returns `cis` (`term`, `conf_low`, `conf_high`, one row per coefficient; NaN for an aliased coefficient) and `boots` (one column per coefficient, one row per successful replicate). `conf_type` is one of `"perc"`, `"basic"`, `"norm"`, `"bca"`.
- Weights: the model sends R its data with a column `weights__` holding the weights and passes `weights=ro.rl("weights__")`, so R's call names the column and `update()` resamples it with the rows. `self.data` never gets a `weights__` column. A user column named `weights__` raises `ValueError` when weights are given.

- [ ] **Step 1: Port and adapt tests** `test_boot_cis_match_r` (lm, glm), `test_boot_carries_weights_with_rows`, `test_boot_carries_offsets_with_rows` (offset as an `offset()` term in the formula), `test_boot_with_aliased_coefficient`, `test_boot_arguments_reach_bootstrap`, `test_boot_resamples_rows_used_in_fit`, `test_boot_bca_with_fewer_replicates_than_rows`. Their R oracles are the direct call: `set.seed(s); b <- boot::boot(d, function(d, i) coef(lm(<formula>, data = d[i, ], weights = <col>)), R = n)` followed by `boot::boot.ci(b, type = <type>, index = k)`. Run them with `parallel="no"` so seeds match. Add `test_weights_column_name_collision_raises` (Review Focus 1), `test_weighted_fit_leaves_data_columns` (Review Focus 5), and the glm/glmer `exponentiate=True` interval tests from 8a92a32. Review Focus 2 is covered by `test_boot_resamples_rows_used_in_fit`: its data has missing values, and each replicate's refit uses the fitted row count.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Weights as a column.** `_handle_weights` keeps the weights vector as today. `_initialize` adds it as `weights__` to the frame passed to R (not to `self.data`) and sets `self._init_kwargs["weights"] = ro.rl("weights__")`. This applies to every model class.
- [ ] **Step 4: `boot_lm`.** A module-level glue function, with a comment block stating its arguments and return value:
  ```r
  function(model, R, parallel, ncpus) {
      data <- stats::getCall(model)$data
      if (!is.null(model$na.action)) data <- data[-model$na.action, , drop = FALSE]
      original <- stats::coef(model)
      refit <- function(d, i) {
          coefs <- tryCatch(
              stats::coef(stats::update(model, data = d[i, , drop = FALSE])),
              error = function(e) NULL
          )
          if (length(coefs) != length(original) ||
              !identical(unname(is.na(coefs)), unname(is.na(original)))) {
              return(rep(NA_real_, length(original)))
          }
          coefs
      }
      out <- boot::boot(data, refit, R = R, parallel = parallel, ncpus = ncpus)
      estimated <- !is.na(out$t0)
      keep <- stats::complete.cases(out$t[, estimated, drop = FALSE])
      out$t <- out$t[keep, , drop = FALSE]
      out$R <- sum(keep)
      out
  }
  ```
  rpy2 puts the data frame itself in the model's call, so `getCall(model)$data` is the frame R fitted. In Python, `boot_lm` calls this glue, then for each coefficient with a non-NA `t0` calls `boot::boot.ci(out, conf = conf_level, type = conf_type, index = k)` through `importr("boot")` and reads the last two values of the component (`percent`, `basic`, `normal`, `bca`). R warnings from `boot.ci` go to the model's R log as usual.
- [ ] **Step 5: Use it.** `lm._bootstrap(nboot, save_boots, parallel, ncpus, conf_type, exponentiate=False)` calls `boot_lm` and joins `cis` to `.result_fit` by `term`. With `exponentiate`, it exponentiates the limits. It stores `boots` in `.result_boots` when `save_boots`. `lm.fit` and `glm.fit` pass `parallel`, `ncpus`, `conf_type` and `exponentiate` to `_bootstrap`, not to `model_parameters`. Remove the `easystats.bootstrap_model` import from `lm.py`. Update the `conf_type` docstrings to the four types.
- [ ] **Step 6: `pixi run ok`; expect PASS.**
- [ ] **Step 7: Commit** `Bootstrap lm/glm with boot::boot and boot.ci; weights move with their rows`.

### Task 8: Docstrings, R package check, 0.9.4 notes

Source: 3fcd33b (legacy-file hunks only), e6f1478 (`config.py`, `test_funcs.py`).

**Files:**
- Modify: the docstrings in every file 3fcd33b touched (`git show --stat 3fcd33b`), except `tidystats/formula.py`; `pymer4/config.py` (`check_rlibs` adds `lme4`, `parameters`, `performance`, `insight`, `boot`); `docs/pages/new.md`
- Test: `pymer4/tests/test_funcs.py`

- [ ] **Step 1: Port** `test_check_rlibs_covers_packages_pymer4_calls`, restricted to packages imported by non-unified modules. Run it; expect FAIL.
- [ ] **Step 2: Implement** the `check_rlibs` list, and apply 3fcd33b's docstring corrections to the legacy files. Where a docstring describes behaviour that Tasks 1–7 changed, describe the code as it now is.
- [ ] **Step 3: `docs/pages/new.md`:** add a `0.9.4` entry whose "Fixes" list holds the fixes from Tasks 1–7, worded as on `0.10.0`. Drop the line about percentile intervals shifting (that goes under 0.10 "Changes" in Task 12) and every unified-model line. Have a sub-agent run an `unslop` pass on the entry.
- [ ] **Step 4: `pixi run ok`; expect PASS.**
- [ ] **Step 5: Commit** `Docstrings, R package check and 0.9.4 notes`.

**Checkpoint:** stop and ask Eshin whether to bump `pymer4/version.py` to `0.9.4` and release from here before Tasks 9–12.

### Task 9: `emmeans()` leaves the adjustment to emmeans

Source: 2e242e4 (`base.py`, `lmer.py` emmeans hunks).

**Files:**
- Modify: `pymer4/models/base.py:549` (`emmeans`), `pymer4/models/lmer.py:334`
- Test: `pymer4/tests/test_lm.py`, `pymer4/tests/test_lmer.py`

- [ ] **Step 1: Port** both `test_emmeans_default_leaves_adjustment_to_emmeans` tests (oracle: the direct `emmeans` call with no `adjust`). Run; expect FAIL.
- [ ] **Step 2: Implement.** Default is `p_adjust=None`. Pass `adjust` to R only when `p_adjust` is not None. The docstring says that None uses emmeans' default for the request (no adjustment for means and trends, Tukey for one family of pairwise comparisons).
- [ ] **Step 3: `pixi run ok`; commit** `emmeans(): leave the default adjustment to emmeans`.

### Task 10: `compare()` picks its test from the model types

**Files:** Modify `pymer4/models/__init__.py:18`. Test: `pymer4/tests/test_lmer.py`.

- [ ] **Step 1: Port** `test_compare_defaults_to_lrt_for_mixed_models`. Run; expect FAIL.
- [ ] **Step 2: Implement.** `test=None`: `"LRT"` if any model is `lmer`/`glmer`, else `"F"`. An explicit `test=` wins.
- [ ] **Step 3: `pixi run ok`; commit** `compare(): LRT for mixed models by default`.

### Task 11: `vif()` from `performance::check_collinearity`

Source: ff66786.

**Files:** Modify `pymer4/tidystats/easystats.py` (new `check_collinearity` wrapper, in `__all__`), `pymer4/models/base.py:710` (`vif`). Test: `pymer4/tests/test_lm.py`.

**Interfaces:**
- Produces: `check_collinearity(model, **kwargs) -> pl.DataFrame | None`, decorated `@ensure_py_output` then `@ensure_r_input`, linking `https://easystats.github.io/performance/reference/check_collinearity.html`.

- [ ] **Step 1: Port** `test_vif_matches_r` and `test_vif_needs_two_terms`. Run; expect FAIL.
- [ ] **Step 2: Implement** as on `0.10.0`: lower-case R's column names and rename `se_factor` to `ci_increase_factor`. When R returns no table (a model with one term), raise `ValueError("vif() needs a model with at least two terms; collinearity is not defined for one")`. Call `_route_r_output()` first. Remove the numpy implementation.
- [ ] **Step 3: `pixi run ok`; commit** `vif() uses performance::check_collinearity`.

### Task 12: Satterthwaite only; 0.10 notes; notebooks

Source: 09881d2 (`LMM_CONF_METHODS`, docstrings).

**Files:** Modify `pymer4/models/lmer.py:20-30, 233` (drop `"kenward"`/`"kr"` from the accepted methods and the docstring); `docs/pages/new.md`; the notebooks under `docs/` that call methods changed in Tasks 6–11.

- [ ] **Step 1: Implement** the removal and update tests that used `"kenward"`. Add no test for its absence.
- [ ] **Step 2: `docs/pages/new.md`:** add a `0.10.0` "Changes" list for Tasks 7 (interval types; percentile limits shift slightly because `boot.ci` interpolates), 9, 10, 11 and 12, worded as on `0.10.0`. Have a sub-agent run an `unslop` pass on it.
- [ ] **Step 3: Re-execute** the notebooks under `docs/` that call `emmeans`, `compare`, `vif`, `summary` or bootstrapping (`pixi run jupyter nbconvert --to notebook --execute --inplace <file>`). Then run `pixi run docs-build`; expect success.
- [ ] **Step 4: `pixi run ok`; commit** `Satterthwaite df only; 0.10 notes; re-run notebooks`.
