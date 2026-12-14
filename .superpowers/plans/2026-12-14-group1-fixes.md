# Group 1 fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Fix the group 1 items of the w26 teaching gaps without changing pymer4's API.

**Spec:** `.superpowers/specs/2026-12-14-group1-fixes.md`

## Global Constraints
- R decides, pymer4 translates; tests compare with direct R calls (CLAUDE.md).
- No commits until Eshin reviews; then one commit on `0.10.0`. Never push.

## Review Focus
1. `interaction=` with a dict first-stage contrast (tutorial 02): unchanged numbers. (Task 1, docs re-run)
2. `interaction=` together with `at=` on a `factor()` term (full-grid path): same second stage. (Task 1)
3. `mean_chg(g)` under MEM: R's `mean_chg`, not `mean.chg`. (Task 2)

---

### Task 1: interaction contrasts
**Files:** `pymer4/tidystats/emmeans_lib.py` (`emmeans`, `emtrends`), docstrings in `pymer4/models/base.py`; tests in `pymer4/tests/test_lm.py`.
- [ ] Write `test_emmeans_interaction_contrasts` (parametrized by `"am"`, `["am", "gear"]`) and `test_emtrends_interaction_contrasts` against the R calls in the spec; run; expect FAIL (row counts differ).
- [ ] Second-stage `contrast()` gets `by="contrast"` instead of `ro.NULL` in both functions; run; expect PASS.

### Task 2: contrast method names under MEM
**Files:** `pymer4/tidystats/emmeans_lib.py` (private `_r_contrast_method(method) -> str`, used by `contrast_coefs` too), `pymer4/explore.py` (`explore_mem`); tests in `pymer4/tests/test_explore.py`.
- [ ] Write `test_explore_mem_contrast_with_underscores` (`trt_vs_ctrl`, `del_eff`) and `test_explore_unknown_contrast_method` (`how` mem/ame); run; expect FAIL with `RRuntimeError`.
- [ ] `_r_contrast_method` returns `lib_emmeans._rpy2r[f"{method}_emmc"]` without `.emmc`, raising `ValueError("emmeans has no contrast method named ...")`; `explore_mem` passes the R name; run; expect PASS.

### Task 3: skmer with pandas
**Files:** `pymer4/models/skmer.py`; test in `pymer4/tests/test_skmer.py`.
- [ ] Write `test_skmer_cross_val_pandas`; run; expect FAIL (`InvalidIndexError`).
- [ ] Convert pandas input where it fails; run; expect PASS.

### Task 4: compare() names and docstrings
**Files:** `pymer4/models/__init__.py`, `pymer4/models/base.py`, `pymer4/models/lmer.py` if `.explore()` docs live there.
- [ ] Pass `**{"model.names": [...]}` to `anova()` for mixed models; check by hand that the warning is gone and the table is unchanged.
- [ ] Docstrings per the spec.

### Task 5: gate
- [ ] `pixi run ok`, `pixi run tests-all`, `pixi run docs-execute` for tutorial 02 (check the interaction cells' numbers), `pixi run docs-build`.

**STOP: review with Eshin, then commit.**
