# Summary tables for glm, glmer and lmer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Drop the meaningless "Residual error" line and all-infinite `df` column, and show ICC and R² in mixed-model summaries.

**Architecture:** All changes are in `pymer4/tidystats/tables.py` (`summary_glm_table`, `summary_lmm_table`, `summary_glmm_table`), reading `.diagnostics` and `.result_fit` as they are. One new private helper builds the ICC/R² line.

**Tech Stack:** Python, polars, great_tables, pytest, pixi.

**Spec:** `.superpowers/specs/2026-12-14-glm-summary-tables.md`

## Global Constraints

- Branch `0.10.0`; commit after each task; never push; no AI attribution.
- Only the one test the spec lists is new; no absence tests.
- Do not stage `.superpowers/specs/2026-12-10-tidystats-r-names-and-layout.md`.
- Gate: `pixi run ok` per task; `pixi run tests-all` and `pixi run docs-build` at the end.

## Review Focus

1. A `glmer` with `conf_method="boot"`: the bootstrap header branch must get the same ICC/R² line and the same Residual-error rule as the default branch.
2. A `glmer` whose family has a dispersion parameter (`Gamma`) keeps "Residual error" and its finite `df` column.
3. A singular `lmer` (`mpg ~ wt + (1|am)`, mtcars) shows `R² conditional: NA` and no ICC, without raising.
4. A poisson `glmer` (`carb ~ wt + (1|cyl)`, mtcars) has no ICC/R² columns: the header has no ICC/R² line and renders.
5. The `exponentiate=True` path of `summary_glm_table`/`summary_glmm_table` still drops an all-infinite `df` column (it builds the table from `model._result_fit_odds()`).

---

### Task 1: Summary table changes

**Files:**
- Modify: `pymer4/tidystats/tables.py` (`summary_glm_table` 193+, `summary_lmm_table` 296+, `summary_glmm_table` 430+; new helper next to `_diagnostic`)
- Modify: `docs/pages/new.md` (`### Changes` under 0.10.0)
- Test: `pymer4/tests/test_glmer.py`

**Interfaces:**
- Produces: `_mixed_fit_line(model, decimals) -> str`: `"ICC: *0.72* | R² marginal: *0.28* | conditional: *0.80*  \n"` built from whichever of `ICC`, `R2_marginal`, `R2_conditional` are in `model.diagnostics`; a null value is `NA`; `""` when none are present.

- [ ] **Step 1: Write the failing test** (in `test_glmer.py`; uses `sleep` and `titanic` fixtures — add a `titanic` fixture to `conftest.py` via `load_dataset("titanic")` if none exists)

```python
@pytest.mark.parametrize("which", ["lmer", "glmer"])
def test_mixed_summary_shows_icc_r2(which, sleep, titanic, r_table):
    if which == "lmer":
        m = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
        call, d = "lmerTest::lmer(Reaction ~ Days + (Days | Subject), d)", sleep
    else:
        m = glmer("survived ~ sex + (1 | pclass)", data=titanic, family="binomial")
        m.set_factors("pclass")
        call = "lme4::glmer(survived ~ sex + (1 | pclass), transform(d, pclass = factor(pclass)), family = binomial)"
        d = titanic
    m.fit(verbose=False)
    expected = r_table(f"as.data.frame(performance::model_performance({call}))", d=d)
    header = m.summary(decimals=2)._heading.subtitle.text
    for column in ["ICC", "R2_marginal", "R2_conditional"]:
        assert f"{expected[column].item():.2f}" in header
```

- [ ] **Step 2: Run** `pixi run pytest pymer4/tests/test_glmer.py -q -k icc_r2` → FAIL on the assert (values not in header).
- [ ] **Step 3: Implement.**
  - `_mixed_fit_line` as in Interfaces, formatting with `_format_stat(value, decimals)`; inserted after the `AIC | BIC` line in both header branches of `summary_lmm_table` and `summary_glmm_table`.
  - `summary_glmm_table`: the `Residual error` line only when `model.family not in ("binomial", "poisson")`, in both branches.
  - `summary_glm_table` and `summary_glmm_table`: after choosing `table` (plain or exponentiated), drop `df` when every value of `table["df"]` is infinite (`table["df"].is_infinite().all()`).
  - `new.md` `### Changes`: "Summary tables of mixed models show ICC and R² (marginal and conditional) when R gives them; `glmer` tables leave out the residual error for `binomial` and `poisson` models, where lme4 always reports 1; `glm` and `glmer` tables leave out the `df` column when every test is a z test".
- [ ] **Step 4: Run** the test → PASS; check Review Focus 1–5 by rendering each case in `pixi run python` and reading `summary()._heading.subtitle.text` and the table columns; `pixi run ok` → pass.
- [ ] **Step 5: Commit** `tables.py new.md test_glmer.py` (and `conftest.py` if changed), with the spec and plan: "Summary tables: ICC and R2 for mixed models; no residual error or infinite df where meaningless".

### Task 2: Re-run docs

- [ ] **Step 1:** `pixi run docs-execute` → exit 0; source cells unchanged; no error outputs.
- [ ] **Step 2:** `pixi run tests-all` and `pixi run docs-build` → exit 0.
- [ ] **Step 3: Commit** the re-run notebooks: "Re-run docs for the summary table changes".
