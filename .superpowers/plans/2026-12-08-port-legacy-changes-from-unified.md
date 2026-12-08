# Port legacy-class changes from `0.10.0-unified` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring every change the `0.10.0-unified` branch made to the legacy classes (`lm`, `glm`, `lmer`, `glmer`), `compare()`, `io`, the bridge, `tidystats`, tooling, docs and the `pymer4.simulation` module onto `0.10.0`, without the unified `model` class.

**Architecture:** The code already exists on `0.10.0-unified`; each task ports a group of hunks from it and leaves out everything that references `pymer4.models.unified` (`model`, `ModelResult`, `_kind`). Read the source with `git show 0.10.0-unified:<path>` and the change with `git diff 45ef27f 0.10.0-unified -- <path>` (`45ef27f` is the merge base). Hunks are ported by hand, never by checking out whole files, because `0.10.0` has three commits the unified branch lacks (see Global Constraints).

**Tech Stack:** Python, rpy2, polars, R (lme4, lmerTest, broom, parameters, performance, insight, boot, reformulas), pixi, pytest.

**Spec:** No separate spec. The scope is the review in conversation on 2026-12-08, groups 1–5 plus `pymer4.simulation`, all approved by Eshin for the major release. The changelog entries on the unified branch (`git show 0.10.0-unified:docs/pages/new.md`) describe each behaviour and are the reference for intent.

## Global Constraints

- Leave out every reference to the unified model: `from .unified import ...`, `from ..models.unified import ...`, `ModelResult` handling in `io.save_model`, `bridge.convert_argkwarg_model` and `compare()`, the mixed legacy/unified `TypeError` in `compare()`, `_is_mixed`'s `isinstance(m, model)` branch, `_kind` in `compare_anova_table`, `pymer4/models/unified/`, `pymer4/tests/unified/`, `docs/tutorials/06_model.ipynb`, `todo.md`, the unified-branch `CLAUDE.md` goal section and `.superpowers/` files from that branch.
- Keep this branch's commits `5981681`, `aa9f1f8`, `52191c3` intact:
  - `jointtest()` is the ANOVA method; `anova()` is its alias; `result_jointtest` aliases `result_anova`.
  - `.diagnostics` aliases stored `result_fit_stats`; `.varying_params`, `.varying_offsets`, `.varying_spread_corr` alias stored `fixef`, `ranef`, `ranef_var`; `.effects` aliases stored `result_emmeans`.
  - Internal readers (`tables.py`, `compare()`) use the new names: `.diagnostics`, `.varying_spread_corr`, and `hasattr(m, "varying_offsets")` to detect mixed models.
  - `summary` is the first argument of `jointtest()` and every `fit()`.
  - `emmeans(p_adjust="auto")`.
- Stored attribute names never change, so models saved by earlier versions load.
- Tests compare with the direct R call. Every test listed below is either ported from the unified branch (named there) or new and listed here for approval; write no others.
- Commits: this plan authorizes one commit per task, on `0.10.0`, after that task's gate passes. No push. No AI attribution.
- Gate per task: the task's targeted tests, then `pixi run ok`. After Task 1, `pixi run tests` skips `slow` tests; run `pixi run tests-all` in Tasks 6 and 10.

## Review Focus

1. **Models saved before the port, then refit.** `_initialize()` reads `self.offset`, which old pickles lack, so `load_model(...).fit()` would raise `AttributeError`. Expected: it refits. Task 5 adds `offset = None` as a class attribute on `model` and the test `test_fit_without_offset_attribute`.
2. **`glm.fit(True)` positional call.** It now means `summary=True`. Expected: a summary table, no error. Covered by the changelog entry only; no test.
3. **Contrasts on a column that is not yet a factor, used in a random slope.** Expected: R's coding on both fixed and random terms. Covered by ported `test_contrasts_code_random_effects` (Task 5).
4. **`compare()` of REML mixed models whose fixed effects differ.** Expected: lme4 refits with ML and no note is added. Task 7 test `test_compare_refit_matches_r`.
5. **Missing rows with an offset.** Expected: `.design_matrix` and the offset match R's rows. Covered by ported `test_design_matrix_matches_r` and `test_offset_column_matches_r`, which use `sleep_missing` (Task 5).

---

### Task 1: Tooling, fixtures, datasets, dependencies

**Files:**
- Modify: `pyproject.toml` (r-reformulas dep, marimo dev dep, `docs-execute*` tasks, `tests-all` task, `[tool.pytest.ini_options]` slow marker), `.github/workflows/pixi.yml` (`tests-all`), `pymer4/config.py` (`reformulas` in `check_rlibs`), `pymer4/io.py` (`load_dataset` names: add `cake`, drop `sleepmissing`, `credit-mini`), `pymer4/tests/conftest.py` (`cake`, `sleep_missing`, `r_table` fixtures), `pymer4/tests/test_missing_data.py` (drop its local `sleep_missing`), `pymer4/tests/test_funcs.py`, `test_lm.py`, `test_glmer.py` (`@pytest.mark.slow` where the unified branch has it)
- Create: `pymer4/resources/cake.csv` (from the unified branch)
- Delete: `docs/tutorials/nn_mediation.ipynb` (removed in unified `fc50a4c`; not in `_toc.yml`)

**Interfaces:**
- Produces: fixtures `cake`, `sleep_missing` (Reaction null in rows 0, 5, 50; Days null in row 100), `r_table(code: str, **frames) -> pl.DataFrame`; pytest marker `slow`; tasks `tests-all`, `docs-execute`.

- [ ] **Step 1:** Port the hunks listed above. Copy `pyproject.toml` hunks exactly, including the `tests` task change so it passes `-m "not slow"` (read the unified `[tool.pixi.feature.dev.tasks]` block for the exact `tests` / `tests-all` definitions).
- [ ] **Step 2:** `pixi install`, then `pixi run test-install`. Expected: reformulas found.
- [ ] **Step 3:** `pixi run tests`. Expected: all pass, slow tests deselected. `pixi run tests-all -k "boot"`. Expected: slow tests run and pass.
- [ ] **Step 4:** Commit: `Tooling from unified branch: slow marker, tests-all, docs-execute, cake dataset, shared fixtures`.

### Task 2: Bridge keeps R's NA and Dates

**Files:**
- Modify: `pymer4/tidystats/bridge.py` (`_restore_missing`, Date cast in `R2polars`; not the `convert_argkwarg_model` hunk)
- Test: `pymer4/tests/test_funcs.py`

- [ ] **Step 1:** Port tests `test_R2polars_keeps_dates` and `test_R2polars_keeps_missing_values` verbatim; run `pixi run test R2polars`. Expected: FAIL.
- [ ] **Step 2:** Port the two `bridge.py` hunks.
- [ ] **Step 3:** `pixi run test R2polars`, then `pixi run ok`. Expected: PASS.
- [ ] **Step 4:** Commit: `Bridge: R NA in integer and logical columns becomes null; R Dates become dates`.

### Task 3: R console capture in `models/rconsole.py`

**Files:**
- Create: `pymer4/models/rconsole.py` (verbatim from unified)
- Modify: `pymer4/models/base.py` (`class model(RConsole)`; delete the console methods it moves; `enable_logging(func=None, *, keep_log=False)` with new-message printing)
- Test: `pymer4/tests/test_lmer.py`

**Interfaces:**
- Produces: `RConsole` mixin with `_capture_r_output()`, `_route_r_output()`, `show_logs()`, `clear_logs()`; decorator `enable_logging` usable bare or as `@enable_logging(keep_log=True)`.

- [ ] **Step 1:** Write `test_repeated_r_warning_logged_once(cake)` (new, adapted from `tests/unified/test_varying.py`): fit `lmer` with the unified test's `MAXIMAL_CAKE` formula (copy the constant) on `cake`; assert exactly one `r_console` entry contains `"negative eigenvalues"`. Run; expected FAIL (count > 1).
- [ ] **Step 2:** Port the code.
- [ ] **Step 3:** `pixi run test repeated_r_warning`, then `pixi run ok`. Expected: PASS.
- [ ] **Step 4:** Commit: `R console capture shared in models/rconsole.py; warnings reach the model that raised them; repeats logged once`.

### Task 4: New `tidystats` wrappers and `center()`

**Files:**
- Modify: `pymer4/tidystats/base.py` (`set_seed`), `stats.py` (`set_codings`, `matrix_rank`), `lmerTest.py` (`bootMer_ranef`, `ngrps`, `findbars`, `varcorr`), `easystats.py` (`get_predicted`), `tidystats/__init__.py` (`from . import transforms`)
- Create: `pymer4/tidystats/transforms.py` (verbatim)
- Test: `pymer4/tests/test_funcs.py`

**Interfaces:**
- Produces: `set_seed(seed: int) -> None`; `set_codings(r_data, codings: dict) -> R data.frame` (values: R coding-function name `str`, `(function, ref)` tuple, or ndarray coding matrix); `matrix_rank(X) -> int`; `bootMer_ranef(model, nsim=1000, parallel="multicore", ncpus=4, conf_level=0.95, conf_method="perc", **kwargs) -> DataFrame[grpvar, term, grp, std_error, conf_low, conf_high]`; `ngrps(model) -> dict[str, int]`; `findbars(formula: str) -> bool`; `varcorr(model) -> DataFrame[grp, group, var1, var2, vcov, sdcor]`; `get_predicted(r_model, data=None, ci=0.95, **kwargs) -> DataFrame[Predicted, SE, CI_low, CI_high]`; R function `center(x, mean = NULL)`.

New tests (each against the direct R call through `r_table`; approve or trim):
- `test_center_matches_scale` — port from `tests/unified/test_center.py`, using `lm` instead of `model`.
- `test_varcorr_matches_r(sleep)` — equals `as.data.frame(VarCorr(lmer(Reaction ~ Days + (Days | Subject), d)))` on `vcov`, `sdcor`; `group` is `Subject` for both Subject rows.
- `test_get_predicted_matches_r(sleep)` — equals `as.data.frame(insight::get_predicted(lm(Reaction ~ Days, d), ci = 0.95))`.
- `test_bootMer_ranef_matches_r(sleep)` (`slow`) — with `set_seed(1)`, `nsim=20`, `parallel="no"`, equals R's `set.seed(1); bootMer(m, function(x) as.data.frame(ranef(x))$condval, nsim = 20)` summarized with `broom::tidy(conf.int = TRUE)`.
- `set_seed`, `ngrps`, `findbars`, `matrix_rank`, `set_codings`: no direct tests. They are one-line R calls, exercised by Tasks 5–6.

- [ ] **Step 1:** Write the four tests; run `pixi run test "center or varcorr or get_predicted"` and `pixi run tests-all -k bootMer_ranef`. Expected: FAIL (import errors).
- [ ] **Step 2:** Port the code.
- [ ] **Step 3:** Rerun both commands, then `pixi run ok`. Expected: PASS.
- [ ] **Step 4:** Commit: `tidystats: set_seed, set_codings, matrix_rank, bootMer_ranef, ngrps, findbars, varcorr, get_predicted; center() defined in R`.

### Task 5: Legacy model construction: offset, link, reserved columns, contrasts, design matrix

**Files:**
- Modify: `pymer4/models/base.py` (`_check_column_names`, `_align_rows`, `offset` argument and `_column_values`, `.link` from `rx2("link")`, drop `_convert_logit2odds`, `_initialize` with `set_codings`, `_get_design(unique=False)`, `_get_fits_resids` uses `_align_rows`, `model_performance(estimator="REML"/"ML")`, `set_contrasts` docstring); `lm.py`, `glm.py`, `glmer.py`, `lmer.py` (`data` docstrings)
- Test: `pymer4/tests/test_lm.py`, `test_lmer.py`

**Interfaces:**
- Consumes: `set_codings` (Task 4), `polars2R`.
- Produces: `model.__init__(formula, data, family=None, link="default", weights=None, offset=None, **kwargs)`; class attribute `model.offset = None` (Review Focus 1; not on the unified branch).

Tests:
- Port `test_design_matrix_matches_r`, `test_offset_column_matches_r` (`test_lm.py`) and `test_contrasts_code_random_effects` (`test_lmer.py`) verbatim.
- New `test_fit_without_offset_attribute(sleep)`: fit `lm("Reaction ~ Days")`, `del m.offset`, `m.fit()`; assert `m.params.equals` the first fit's params (simulates a model saved before the port).
- Update existing assertions the unified branch changed in `test_lm.py`, `test_lmer.py`, `test_glm.py`, `test_glmer.py` for `.link` and `.design_matrix` shape (port those hunks).

- [ ] **Step 1:** Write and port the tests; run `pixi run test "design_matrix or offset or contrasts_code"`. Expected: FAIL.
- [ ] **Step 2:** Port the code; add `offset = None` on the `model` class body.
- [ ] **Step 3:** Rerun, then `pixi run ok`. Expected: PASS.
- [ ] **Step 4:** Commit: `Legacy models: offset, R's link, reserved dot columns, contrasts on data columns, full design matrix`.

### Task 6: Fit options: exponentiate moves to summary, R's `.fitted`, seed, bootstrap with `terms()`

**Files:**
- Modify: `pymer4/models/base.py` (`fit()` without `exponentiate`/`type_predict`, raises `ValueError` if `exponentiate` passed; `_param_table(exponentiate=False)`; `_result_fit_odds` without the early return; `_get_fits_resids()` keeps `augment()`'s `.fitted`); `lm.py`, `glm.py`, `lmer.py`, `glmer.py` (drop `exponentiate`/`type_predict`; add `seed=None` after `bootMer_kwargs`/`conf_type`, calling `set_seed(seed)` before bootstrapping; `summary(pretty=True, decimals=3, exponentiate=False)` raising `ValueError` when `exponentiate and not pretty`; `lmer._handle_rfx` and `_bootstrap` without exponentiation); `pymer4/tidystats/stats.py` (`boot_lm` refit with `terms(model)`, `std_error` column); `pymer4/tidystats/tables.py` (`exponentiate=` replaces `show_odds=`, `_statistic_label`)
- Test: `pymer4/tests/test_glm.py`, `test_glmer.py`, `test_lm.py`, `test_funcs.py`

**Interfaces:**
- Produces: `glm.fit(summary=False, conf_method="wald", nboot=1000, save_boots=True, parallel="multicore", ncpus=4, conf_type="perc", seed=None, **kwargs)`; `glmer.fit(..., bootMer_kwargs={}, seed=None, **kwargs)` likewise; `lm.fit`/`lmer.fit` gain `seed=None`; `summary_glm_table(model, exponentiate=False, decimals=2)`, `summary_glmm_table(model, exponentiate=False, decimals=2)`; `boot_lm` returns `cis` with `term, conf_low, conf_high, std_error`.
- Keep `summary` first in every `fit()` signature (this branch's order matches the unified branch's after `exponentiate` is removed).

Tests (port verbatim; renames replace the old tests):
- `test_glm.py`: `test_summary_exponentiate_uses_r_odds_ratios`, `test_exponentiate_after_boot_exponentiates_boot_interval` (`slow`), `test_summary_text_rejects_exponentiate`; delete `test_boot_intervals_exponentiate`, `test_show_odds_after_boot_exponentiates_boot_interval`, `test_summary_show_odds_uses_r_odds_ratios`; port the other changed hunks in `test_logistic_regression` and `test_link_functions`.
- `test_glmer.py`: `test_glmer_summary_exponentiate_uses_r_odds_ratios`, `test_exponentiate_after_boot_exponentiates_boot_interval` (`slow`); delete `test_boot_intervals_exponentiate`, `test_glmer_summary_show_odds_uses_r_odds_ratios`; port the changed hunks in `test_glmer_basics` and the `conf_method` parametrization.
- `test_lm.py`: `test_bootstrap_seed_reproducible` (`slow`).
- New `test_boot_lm_keeps_transform_values(mtcars)` (`slow`), `test_funcs.py`: `boot_lm` of `lm("mpg ~ scale(wt)")` with `set_seed(1)`, `nboot=50`, `parallel="no"` equals R's `boot::boot` with the `terms()` refit statistic from the unified `boot_lm` under `set.seed(1)`, summarized with `boot.ci(type = "perc")`, on `conf_low`/`conf_high`.

- [ ] **Step 1:** Port and write the tests; run `pixi run tests-all -k "exponentiate or seed or transform_values"`. Expected: FAIL.
- [ ] **Step 2:** Port the code.
- [ ] **Step 3:** Rerun, then `pixi run tests-all` and `pixi run lint`. Expected: PASS.
- [ ] **Step 4:** Commit: `Legacy fit(): exponentiate moves to summary(), .fitted is augment()'s value, seed for bootstraps, lm/glm bootstrap keeps formula transforms`.

### Task 7: `compare()` returns a frame and compares REML fits when they share fixed effects; `save_model()` on unfitted models

**Files:**
- Modify: `pymer4/models/__init__.py` (`compare(*models, pretty=False, test="auto", refit="auto")`, `REML_NOTE`, `_reml_fits_of_same_fixed_effects`, `models[0]._route_r_output()`; mixed detection `isinstance(m, (lmer, glmer))`; fit statistics from `m.diagnostics[name].item()`), `pymer4/tidystats/tables.py` (`compare_anova_table(result, *models, decimals=2, note=None)`; label `("g" if m.family else "") + ("lmer" if hasattr(m, "varying_offsets") else "lm")`), `pymer4/io.py` (`save_model` raises `ValueError` when `model.r_model is None`; no `ModelResult`)
- Test: `pymer4/tests/test_lmer.py`, `test_lm.py`, `test_io.py`

**Interfaces:**
- Produces: `compare(*models, pretty=False, test="auto", refit="auto") -> DataFrame | GT`; raises `ValueError` for any other `refit`.

Tests:
- Port the changed hunks in `test_lm.py::test_model_comparison` and `test_lmer.py::test_model_comparison`, `test_compare_reports_r_fit_statistics` (`pretty=True`, `refit=True`).
- New, adapted from `tests/unified/test_compare_io.py` to `lmer`: `test_compare_refit_matches_r` (REML fits with different fixed effects equal R's `anova(a, b)`), `test_compare_reports_reml_comparison` (copy `SAME_FIXED`; first model's `r_console` has a line starting `"pymer4:"` containing `"REML"`), `test_compare_logs_to_first_model`, `test_save_unfitted_raises_before_writing` (in `test_io.py`).

- [ ] **Step 1:** Port and write the tests; run `pixi run test "compare or save_unfitted"`. Expected: FAIL.
- [ ] **Step 2:** Port the code.
- [ ] **Step 3:** Rerun, then `pixi run ok`. Expected: PASS.
- [ ] **Step 4:** Commit: `compare() returns a DataFrame (pretty=True for the table) and compares REML fits of identical fixed effects; save_model() rejects unfitted models`.

### Task 8: `pymer4.simulation`

**Files:**
- Create: `pymer4/simulation.py`, `pymer4/tests/test_simulation.py`, `docs/api/simulation.md`, `docs/tutorials/05_simulation.ipynb` (all verbatim; they use only legacy classes)
- Modify: `docs/_toc.yml` (tutorial 05 and `api/simulation.md` entries)

- [ ] **Step 1:** Port the files; `rg "unified|\.result_fit_stats|\.fixef|\.ranef|anova\(" pymer4/simulation.py pymer4/tests/test_simulation.py docs/tutorials/05_simulation.ipynb` and switch any hits to this branch's names (`.diagnostics`, `.varying_*`, `.jointtest()`).
- [ ] **Step 2:** `pixi run tests-all -k simulation`, then `pixi run ok`. Expected: PASS.
- [ ] **Step 3:** Commit: `pymer4.simulation: declarative dataset simulation, tutorial and API page`.

### Task 9: Docs and notebooks

**Files:**
- Modify: `docs/api/models/glm.md`, `docs/api/models/glmer.md`, `docs/development/design.md` (port hunks); `docs/pages/new.md` (merge: keep this branch's entries for `p_adjust="auto"`, `jointtest()`, `.diagnostics`, `.varying_*`, `.effects`, `empredict()` storing results, `summary` first; add the unified branch's entries except ones about the unified model or `ModelResult`; the `glm.fit()` positional-argument note reads "`fit(True)` means `summary=True`"); `docs/pages/quickstart.ipynb`, `faqs.ipynb`, `docs/tutorials/01_lm.ipynb`–`04_glmms.ipynb` (take the unified versions, which use only legacy classes)
- Modify: `CLAUDE.md` (`pixi run tests` skips `slow`; `tests-all`, `docs-execute` commands)

- [ ] **Step 1:** Port and merge. In the notebooks, switch result attributes to this branch's names where they are read (`.diagnostics`, `.varying_params`, `.varying_offsets`, `.varying_spread_corr`, `.jointtest()`).
- [ ] **Step 2:** `pixi run docs-execute`, then `pixi run docs-build`. Expected: notebooks run without errors; build succeeds.
- [ ] **Step 3:** Run an `unslop` pass via a subagent over the changed `new.md`, `glm.md`, `glmer.md` prose.
- [ ] **Step 4:** Commit: `Docs: changelog, model pages and re-executed notebooks for the ported changes`.

### Task 10: Final gate

- [ ] **Step 1:** `pixi run lint`, `pixi run tests-all`, `pixi run test-install`, `pixi run docs-build`. Expected: all pass.
- [ ] **Step 2:** `git diff 45ef27f 0.10.0-unified --stat -- pymer4 docs pyproject.toml` against `git diff 45ef27f HEAD --stat -- ...`: every unified-branch file outside the excluded list in Global Constraints has a counterpart change here.
- [ ] **Step 3:** Whole-branch review with superpowers:requesting-code-review, focused on Review Focus items and unified references left behind (`rg "unified|ModelResult|_kind" pymer4 docs` should return nothing).
