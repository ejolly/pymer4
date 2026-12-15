# Faster fitting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `.result_fit` from broom, compute `.diagnostics` on first read, and make `.design_matrix` available before `.fit()`.

**Architecture:** A new `tidystats` function returns R's fixed-effects table from `broom::tidy()` / `broom.mixed::tidy()` plus the R calls for intervals and df; `model._get_params` renames its columns. `.result_fit_stats` and `.design_matrix` become cached properties cleared by `.fit()` and the factor/contrast setters; the design matrix comes from a new `tidystats` function over the formula and data.

**Tech Stack:** Python, polars, rpy2, R (broom, broom.mixed, lme4, lmerTest, stats), pytest, pixi.

**Spec:** `.superpowers/specs/2026-12-14-faster-fitting.md`

## Global Constraints

- Branch `0.10.0`; commit after each task; never push; no AI attribution. Don't stage `.superpowers/specs/2026-12-10-tidystats-r-names-and-layout.md`.
- R decides: every number comes from an R call named in the spec's `conf_method` table; tests compare with that R call through the `r_table` fixture.
- Only the tests the spec lists; no absence tests. Existing tests that compare with `model_parameters()` or use removed `conf_method` values are updated, not kept.
- `conf_method` values: `lm` `"wald"` (default), `"boot"`; `glm` `"wald"` (default), `"profile"`, `"boot"`; `lmer` `"satterthwaite"` (default), `"profile"`, `"wald"`, `"boot"`; `glmer` `"wald"` (default), `"profile"`, `"boot"`.
- Statistic column: `t_stat` for `lm`, `lmer`, and `glm` families R tests with t (gaussian, Gamma, quasi*); `z_stat` for every `glmer` and for binomial/poisson `glm`.
- Gate: `pixi run ok` per task; `pixi run tests-all` and `pixi run docs-build` at the end. Long output to `/private/tmp/claude-501/s/093830827420/scratchpad`.

## Review Focus

1. Bootstrap fits (`lm`, `glm`, `lmer`, `glmer` with `conf_method="boot"`): `.result_fit` gets bootstrap intervals joined by term, including when an aliased row of NAs is present.
2. `.summary()` and `.summary(exponentiate=True)` for all four model types after the swap: tables render with the new columns (no `df` for z tests, no SE when exponentiated, a blank aliased row).
3. `.diagnostics` read inside `.summary()` right after `.fit()`, and after `save_model`/`load_model` (an unfitted-on-load old model keeps its stored table).
4. `.design_matrix` on a model whose formula uses `.` (`y ~ .`) or `poly()`, before and after `.fit()`, and after `.set_contrasts()` without refitting.
5. `skmer` (sklearn wrapper) and `compare()` still work: they fit models and may read `.result_fit` or `.diagnostics`.

---

### Task 1: `.result_fit` from broom for `lm` and `glm`

**Files:**
- Modify: `pymer4/tidystats/broom.py` (new function), `pymer4/models/base.py:368-414` (`_get_params`, `_param_table`, `_result_fit_odds`, `fit` signature/docstring), `pymer4/models/lm.py` (`fit`, `_bootstrap` join comment), `pymer4/models/glm.py` (`fit`, `summary` docstring)
- Modify: `pymer4/tidystats/tables.py` (exponentiated tables without `std_error`; blank aliased rows)
- Test: `pymer4/tests/test_lm.py`, `pymer4/tests/test_glm.py`

**Interfaces:**
- Produces: `tidystats.fixed_effects(model, conf_method: str = "default", exponentiate: bool = False) -> DataFrame` in `broom.py`, exported in `__all__`. Columns as R names them after the bridge: `term, estimate, std_error, statistic, df` (only where set below), `p_value, conf_low, conf_high`. `conf_method`: `"default"` = R's default interval for the model (lm: `confint()`; lmer: Satterthwaite from lmerTest; glmer: Wald), `"wald"`, `"profile"`.
  - `lm`: `broom::tidy(m, conf.int = TRUE)`; `df = df.residual(m)`.
  - `glm`: `broom::tidy(m)`; `"wald"` intervals `confint.default(m)`, `"profile"` `tidy(m, conf.int = TRUE)`; `df = df.residual(m)` only when the family is tested with t (`summary(m)$coefficients` column named `"t value"`).
  - `exponentiate=True`: R's `tidy(exponentiate = TRUE)`; Wald intervals are `exp(confint.default(m))` in R.
- Produces: `model._get_params(conf_method)` sets `.result_fit` from `fixed_effects()`, renaming `statistic` to `t_stat` when the table has a `df` column (R tested with t) and to `z_stat` otherwise; this one rule gives the Global Constraints' naming for all four models. `fit()` no longer takes `**kwargs`.

- [ ] **Step 1: Write the failing tests**

`test_lm.py`:
```python
@pytest.mark.parametrize(
    "model_class, formula, data, kwargs, conf_method, r_call",
    [
        (lm, "Balance ~ Income + Student", "credit", {}, "wald",
         "lm(Balance ~ Income + Student, d)"),
        (glm, "survived ~ sex + age", "titanic", {"family": "binomial"}, "wald",
         "glm(survived ~ sex + age, binomial, d)"),
        (glm, "survived ~ sex + age", "titanic", {"family": "binomial"}, "profile",
         "glm(survived ~ sex + age, binomial, d)"),
        (glm, "mpg ~ wt", "mtcars", {"family": "Gamma"}, "wald",
         "glm(mpg ~ wt, Gamma, d)"),
    ],
)
def test_result_fit_matches_broom(request, r_table, model_class, formula, data, kwargs, conf_method, r_call):
    d = request.getfixturevalue(data)
    m = model_class(formula, data=d, **kwargs).fit(conf_method=conf_method, verbose=False)
    intervals = "confint.default(m)" if conf_method == "wald" and model_class is glm else None
    expected = r_table(f"""
        m <- {r_call}
        t <- as.data.frame(broom::tidy(m, conf.int = {"FALSE" if intervals else "TRUE"}))
        {"ci <- " + intervals + "; t$conf.low <- ci[, 1]; t$conf.high <- ci[, 2]" if intervals else ""}
        t
        """, d=d)
    for column in ["estimate", "std_error", "p_value", "conf_low", "conf_high"]:
        np.testing.assert_allclose(m.result_fit[column], expected[column])


def test_result_fit_keeps_aliased_terms(mtcars, r_table):
    m = lm("mpg ~ wt + I(wt * 2)", data=mtcars).fit(verbose=False)
    expected = r_table("as.data.frame(broom::tidy(lm(mpg ~ wt + I(wt * 2), d), conf.int = TRUE))", d=mtcars)
    assert m.result_fit["term"].to_list() == expected["term"].to_list()
    assert m.result_fit["estimate"].is_null().to_list() == expected["estimate"].is_null().to_list()
```
Also assert `df` for the `lm` and Gamma cases equals R's `df.residual(m)` (add to the parametrized test where `model_class is lm` or family is Gamma), and that binomial has no `df` column and a `z_stat` column.

`test_lm.py` (or `test_glm.py`) `test_unknown_conf_method`: `lm(...).fit(conf_method="satterthwaite")` and `glm(..., family="binomial").fit(conf_method="normal")` raise `ValueError` naming the valid values.

`test_glm.py:97` exponentiate test: expected becomes `broom::tidy(m, conf.int = TRUE, exponentiate = TRUE)` with Wald intervals `exp(confint.default(m))`; compare `estimate, conf_low, conf_high`; assert `"std_error" not in model._result_fit_odds().columns`.

- [ ] **Step 2: Run** `pixi run pytest pymer4/tests/test_lm.py pymer4/tests/test_glm.py -q -k "broom or aliased or unknown_conf or exponentiate"` → FAIL (glm Gamma intervals, missing aliased row, no `ValueError`, SE present).
- [ ] **Step 3: Implement** `fixed_effects()` (R glue only where no single R function exists, kept to the calls in Interfaces), the `_get_params`/`_param_table` swap, `conf_method` validation in `lm.fit`/`glm.fit` (before `super().fit`), `_result_fit_odds` from `fixed_effects(exponentiate=True)` without `std_error` (bootstrap intervals still exponentiated from `.result_fit`), and in `tables.py` select `std_error` only when present. Remove `**kwargs` from `lm.fit`/`glm.fit`/`base.fit` signatures and docstrings; document each `conf_method` with its R call.
- [ ] **Step 4: Run** the Step 2 command → PASS; `pixi run ok` → pass (update any existing test that relied on `model_parameters` columns or dropped aliased rows; ledger each as a ruling).
- [ ] **Step 5: Commit**: "lm/glm: parameter tables from broom".

### Task 2: `.result_fit` from broom.mixed for `lmer` and `glmer`

**Files:**
- Modify: `pymer4/tidystats/broom.py` (`fixed_effects` for merMod), `pymer4/models/lmer.py` (`LMM_CONF_METHODS`, `GLMM_CONF_METHODS`, `fit`, statistic naming), `pymer4/models/glmer.py` (`fit`, `summary` docstring)
- Test: `pymer4/tests/test_lmer.py`, `pymer4/tests/test_glmer.py`

**Interfaces:**
- Consumes: `fixed_effects()` from Task 1.
- Produces: `fixed_effects()` for mixed models: `broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE)`; for `lmer` `"profile"`/`"wald"`, intervals from `broom.mixed::tidy(as(m, "lmerMod"), effects = "fixed", conf.int = TRUE, conf.method = "profile" / "Wald")`; for `glmer` `conf.method = "Wald"` / `"profile"`. `LMM_CONF_METHODS = ("satterthwaite", "profile", "wald", "boot")`, `GLMM_CONF_METHODS = ("wald", "profile", "boot")`.

- [ ] **Step 1: Write the failing tests**

`test_lmer.py`: `test_result_fit_matches_broom_mixed` parametrized over `"satterthwaite"`, `"profile"`, `"wald"` for `lmer("Reaction ~ Days + (Days | Subject)", sleep)`; expected `broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE)` with `conf.low/high` replaced by `broom.mixed::tidy(as(m, "lmerMod"), effects = "fixed", conf.int = TRUE, conf.method = ...)` for profile/wald; compare `estimate, std_error, df, p_value, conf_low, conf_high`.

`test_glmer.py`:
```python
def test_glmer_dispersion_z(mtcars, r_table):
    m = glmer("mpg ~ wt + (1 | cyl)", data=mtcars, family="Gamma", link="log").fit(verbose=False)
    expected = r_table(
        'as.data.frame(broom.mixed::tidy(lme4::glmer(mpg ~ wt + (1 | cyl), d, '
        'family = Gamma(link = "log")), effects = "fixed", conf.int = TRUE))', d=mtcars)
    assert "z_stat" in m.result_fit.columns and "df" not in m.result_fit.columns
    for column in ["estimate", "std_error", "p_value", "conf_low", "conf_high"]:
        np.testing.assert_allclose(m.result_fit[column], expected[column], rtol=1e-5)
```
Plus a binomial case `glmer("am ~ wt + (1 | cyl)", mtcars, family="binomial")` against the same call with `family = binomial`. `test_unknown_conf_method` cases: `lmer.fit(conf_method="ml1")`, `glmer.fit(conf_method="satterthwaite")` raise `ValueError`. `test_glmer.py:302` exponentiate test: expected `broom.mixed::tidy(m, effects = "fixed", conf.int = TRUE, exponentiate = TRUE)`, no `std_error`.

- [ ] **Step 2: Run** `pixi run pytest pymer4/tests/test_lmer.py pymer4/tests/test_glmer.py -q -k "broom_mixed or dispersion_z or unknown_conf or exponentiate"` → FAIL (Gamma df/p, `t_stat`, removed methods accepted, lmer wald df 174).
- [ ] **Step 3: Implement** the merMod branch of `fixed_effects()`, the new conf-method tuples and docstrings, `z_stat` for every `glmer`, and drop the `effects="fixed", ci_random=False` `model_parameters` arguments from `lmer.fit`'s `super().fit` call. Bootstrap code paths keep their joins by term.
- [ ] **Step 4: Run** the Step 2 command → PASS; `pixi run ok` → pass (existing tests using `conf_method="normal"`, etc., are updated; ledger each).
- [ ] **Step 5: Commit**: "lmer/glmer: parameter tables from broom.mixed".

### Task 3: `.diagnostics` on first read

**Files:**
- Modify: `pymer4/models/base.py` (`__init__:253`, `_get_fit_stats:416`, `fit:505`, `diagnostics`/new `result_fit_stats` properties, `set_factors:513`, `unset_factors:546`, `set_contrasts:608`), `pymer4/io.py:70-75`
- Test: `pymer4/tests/test_lm.py`

**Interfaces:**
- Produces: read-only properties `result_fit_stats` and `diagnostics` (same table). Stored in `self._fit_stats`; `None` means "not computed". `fit()`, `set_factors()`, `unset_factors()`, `set_contrasts()` set it to `None`. Reading when `self.fitted` is False raises `ValueError("Fit statistics describe a fitted model; call .fit() first")`. The first read calls `self._route_r_output()` and then `_get_fit_stats()`, which returns the table.

- [ ] **Step 1: Write the failing test**

```python
def test_diagnostics_follow_refit(mtcars, r_table):
    m = lm("mpg ~ cyl", data=mtcars).fit(verbose=False)
    m.diagnostics
    m.set_factors("cyl")
    with pytest.raises(ValueError, match="fit"):
        m.diagnostics
    m.fit(verbose=False)
    expected = r_table("as.data.frame(broom::glance(lm(mpg ~ factor(cyl), d)))", d=mtcars)
    assert m.diagnostics["AIC"].item() == pytest.approx(expected["AIC"].item())
```

- [ ] **Step 2: Run** `pixi run pytest pymer4/tests/test_lm.py -q -k diagnostics_follow_refit` → FAIL (DID NOT RAISE).
- [ ] **Step 3: Implement** as in Interfaces; `fit()` no longer calls `_get_fit_stats()`. `io.load_model`'s pre-0.10.0 branch moves `result_fit_stats` from `__dict__` into `_fit_stats` and lets it be read although `fitted` is False (keep the stored table readable: the property raises only when `_fit_stats is None` and the model is not fitted).
- [ ] **Step 4: Run** the test → PASS; `pixi run ok` → pass. Time notebook 01's loop (`lm('sales ~ center(tv) * center(radio)')` on shuffled `advertising`, 60 fits) in `pixi run python`; record ms/fit in the ledger (spec goal ~8.5 ms once Task 4 lands).
- [ ] **Step 5: Commit**: "diagnostics: computed on first read".

### Task 4: `.design_matrix` before `.fit()`

**Files:**
- Modify: `pymer4/tidystats/stats.py` (new function), `pymer4/models/base.py` (`_get_design`, `design_matrix` property, setters as in Task 3, `fit`)
- Test: `pymer4/tests/test_lm.py` (replace `test_design_matrix_before_fit`)

**Interfaces:**
- Produces: `tidystats.design_matrix(formula: str, data) -> DataFrame` in `stats.py`, exported: R's `model.matrix(lme4::nobars(f), model.frame(lme4::subbars(f), d))`. Columns keep R's names (as `model_matrix()` does).
- Produces: `model.design_matrix` property: computed on first read from `self._r_formula_and_data()`, cached in `self._design_matrix`, cleared by `fit()`, `set_factors()`, `unset_factors()`, `set_contrasts()`. `fit()` no longer calls `_get_design()`.

- [ ] **Step 1: Write the failing test** (replaces the raising test)

```python
@pytest.mark.parametrize("which", ["lmer", "lm"])
def test_design_matrix_before_fit(which, sleep_missing, mtcars, r_table):
    if which == "lmer":
        f, d = "Reaction ~ center(Days) + (Days | Subject)", sleep_missing
        m = lmer(f, data=d)
        prepare = "d"
    else:
        f, d = "mpg ~ wt * cyl", mtcars
        m = lm(f, data=d)
        m.set_factors("cyl")
        m.set_contrasts({"cyl": "contr.sum"})
        prepare = "transform(d, cyl = factor(cyl))"
    expected = r_table(f"""
        d <- {prepare}
        {"contrasts(d$cyl) <- contr.sum(3)" if which == "lm" else ""}
        f <- {f}
        as.data.frame(model.matrix(lme4::nobars(f), model.frame(lme4::subbars(f), d)))
        """, d=d)
    np.testing.assert_allclose(m.design_matrix.to_numpy(), expected.to_numpy())
```

- [ ] **Step 2: Run** `pixi run pytest pymer4/tests/test_lm.py -q -k design_matrix` → FAIL (`ValueError` "call .fit() first").
- [ ] **Step 3: Implement** as in Interfaces; drop group 2's raising branch and its docstring "Raises".
- [ ] **Step 4: Run** → PASS (the existing `test_design_matrix_matches_r` and the set_factors/contrasts test at `test_lm.py:155-186` still pass); `pixi run ok` → pass; re-time notebook 01's loop and ledger it.
- [ ] **Step 5: Commit**: "design_matrix: available before fit".

### Task 5: Docs, notes, notebooks

**Files:**
- Modify: `docs/pages/new.md`, `CLAUDE.md` ("Model lifecycle"), `pymer4/models/glm.py` and `glmer.py` `summary` docstrings (odds-ratio pointer → `tidystats.tidy(model.r_model, conf_int=True, exponentiate=True)`), `docs/tutorials/04_glmms.ipynb` cell 8 (same pointer)
- Modify (class repo): `previous-weeks/07-glm-basics.py`, `08-categorical-coding.py` text and cells that fit only to read `.design_matrix`
- Re-run: `pixi run docs-execute`

- [ ] **Step 1:** `new.md` `### Changes`: one line each, as the spec's "Docs and notebooks" lists (broom tables and `conf_method` per model; the three number changes; exponentiated summary without SE; `fit(**kwargs)` removed; `.diagnostics` on first read and raising before a fit; `.design_matrix` before fit, replacing the group 2 line "raises a `ValueError` before the model is fit"). `CLAUDE.md`: `_get_params` uses broom/broom.mixed; `fit()` no longer runs `_get_design()`/`_get_fit_stats()`.
- [ ] **Step 2:** Re-run docs → exit 0, no error outputs, sources unchanged except edits.
- [ ] **Step 3:** Class notebooks 07/08: read `.design_matrix` before fitting where the text explained the early fit; export both with `marimo export html` from their own folder → exit 0.
- [ ] **Step 4:** `pixi run tests-all`, `pixi run docs-build` → exit 0.
- [ ] **Step 5: Commit** pymer4 ("Docs for faster fitting; re-run notebooks") and the class repo on `pymer` ("Read design matrices before fitting").
