# Formula calls belong to R: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Formula calls go to R untouched; `set_factors`/`set_contrasts` set levels and codings on the columns R fits. The transform methods are removed in favour of `scale()` in the formula and polars columns.

**Architecture:** A small `pymer4/tidystats/declarations.py` composes R functions that already exist (`substitute`, `terms`, `reformulas::subbars`, `model.frame`, `factor`, `contrasts<-`). The model stores what the `set_*` methods declared as plain Python values and builds R's data from the untouched `.data` at every `fit()`.

**Tech Stack:** Python, polars, rpy2, R (`stats`, `lme4`, `reformulas`, `emmeans`), pytest via pixi.

**Spec:** `.superpowers/specs/2026-12-08-column-codings-and-transforms.md`

**Review and commits:** after every task a fresh reviewer subagent reviews it first, then Eshin. Nothing is committed without Eshin's approval, and the next task starts only after that.

## Global Constraints

- R decides, pymer4 translates. R evaluates every factor and coding and supplies every stored training value.
- No formula parsing in Python and no formula walker in R. If a step seems to need one, stop and report.
- Only plain Python values are stored on the model, never rpy2 objects.
- Public signatures are unchanged, except for the transform methods and `apply_transforms` (Task 4).
- `m.formula` and summary tables keep the user's formula with spaces removed.
- The public attributes `m.factors`, `m.contrasts` and `m.transformed` are removed; `show_*` print the private records of method declarations.
- Tests compare with direct R calls through `r_table`. Write only the tests named here; rewrite old tests only where the spec changes what they assert.
- Eshin is editing `docs/`: agents leave `docs/` alone until Tasks 7 and 8, which start after checking with Eshin.
- Gate: `pixi run ok`; final: `pixi run tests-all`.

## Review Focus

Each is pinned by a test or check in its task.

1. A factor value unseen in training (`cyl = 5`) raises R's "new level" error, not an `NA` prediction. Task 2.
2. A null in a numeric column used as a factor drops the row, not a `NaN` level. Task 1.
3. A model saved by 0.9.x is never refitted on recoded or transformed columns: `.fit()` raises. Task 6.

## File map

- Create `pymer4/tidystats/declarations.py`: everything below that talks to R about declarations.
- Modify `pymer4/models/base.py`, `pymer4/tidystats/bridge.py`, `pymer4/tidystats/__init__.py`, `pymer4/io.py`, `pymer4/tidystats/stats.py` (docstring).
- Delete `pymer4/tidystats/formulas.py` (uncommitted) and `pymer4/tidystats/transforms.py`.
- Tests in `test_lm.py`, `test_lmer.py`, `test_funcs.py`, `conftest.py`. Docs in Tasks 7 and 8.

## Model state

| Attribute | Type | Set by |
|---|---|---|
| `_user_formula` | `str` | `__init__`: the formula as written |
| `_factors` | `dict[str, list[str]] \| None` | `set_factors`: R's `levels()` |
| `_contrasts` | `dict[str, str \| ndarray] \| None` | `set_contrasts`: the value given |

Private attributes have class-level defaults (`None`) so old saved models load.

---

### Task 1: Return formulas to R; keep the null fix

**Files:** Delete `pymer4/tidystats/formulas.py`. Modify `pymer4/models/base.py`, `pymer4/tidystats/__init__.py`. Test: `test_lm.py`, `test_lmer.py`.

**Interfaces:**
- Produces: `self._user_formula`; `_initialize()` passes it to R instead of `self.formula`. `polars2R` keeps `_nulls_to_na` as it is in the working tree.

- [ ] **Step 1:** Return `models/base.py`, `tidystats/__init__.py`, `test_lm.py` and `test_lmer.py` to their state at `0111384` by editing, and delete `formulas.py`. Keep the changes to `bridge.py` and the `sleep_g` fixture. `git diff --stat -- pymer4` then lists only `bridge.py` and `conftest.py`.
- [ ] **Step 2: Write `test_null_factor_values_are_dropped` in `test_lmer.py`**
```python
def test_null_factor_values_are_dropped(r_table, sleep_missing):
    m = lmer("Reaction ~ factor(Days) + (1 | Subject)", data=sleep_missing)
    m.fit()
    expected = r_table(
        """d$Days[is.nan(d$Days)] <- NA
        b <- lme4::fixef(lmerTest::lmer(Reaction ~ factor(Days) + (1 | Subject), d))
        data.frame(term = names(b), estimate = b)""",
        d=sleep_missing,
    )
    assert m.params["term"].to_list() == expected["term"].to_list()
    np.testing.assert_allclose(m.params["estimate"], expected["estimate"])
    assert m.design_matrix.height == 176  # 3 rows have no Reaction, 1 has no Days
```
- [ ] **Step 3:** Show it fails without `_nulls_to_na` (disable the call temporarily: the model gets a `NaN` term) and passes with it.
- [ ] **Step 4:** Fit `self._user_formula`. Show in the report that `lm('mpg ~ factor(size, levels = c("very big", "small"))', ...)` on an ad-hoc column now fits; at `0111384` the removed space breaks it.
- [ ] **Step 5:** `pixi run tests-all` and `pixi run lint` pass.
- [ ] **Step 6: Fresh review**, then **Step 7: stop for Eshin's review**. Commit message once approved: `Send nulls to R as NA and formulas as written`

---

### Task 2: Levels and codings on R's column

**Files:** Create `pymer4/tidystats/declarations.py`. Modify `pymer4/models/base.py`, `pymer4/tidystats/__init__.py`. Test: `test_lm.py`, `test_lmer.py`.

**Interfaces (in `declarations.py`):**
- `factor_levels(data, column, levels=None) -> list[str]`: R's `levels(factor(x, levels = levels))`, or `levels(factor(x))` for None. `levels` are cast to the column's polars dtype first. Data values not in `levels` raise `ValueError` naming them.
- `declare_columns(data, factors, contrasts) -> R data.frame`: `polars2R(data)`, then `factor(as.character(x), levels = levels)` per `factors` entry, then `stats.set_codings`, with matrices through `bridge.con2R`.
- `check_declarations_kept(formula, r_data, factors, contrasts) -> None` (A5): the formula's variables come from `terms(subbars(noSpecials(formula, delete = FALSE)), data = r_data)` (both from `reformulas`; `noSpecials` unwraps lme4's `cs()`, `us()`, `diag()`, `ar1()`), attribute `"variables"`. For each variable that is a call with `all.vars()` equal to one declared column, evaluate it on `r_data`. If the result is a factor, compare with `identical()`: `levels()` when the column is in `factors`, `unname(contrasts())` when it is in `contrasts`.
- `prepare_new_data(data, levels) -> R data.frame`: for each column in `levels` that is present, `factor(as.character(x), levels = union(levels, as.character(x)))` without `NA` as a level, so R raises its own new-level error. Other columns unchanged.

**Model:** `_initialize()` calls `declare_columns`, then `check_declarations_kept`, then fits. `predict`, `simulate(newdata=)`, `empredict` and `emmeans(at=)` give columns in `_factors` or `_contrasts` their training levels (`at=` values through R's `as.character()`). `set_factors`, `unset_factors` and `set_contrasts` follow A12 and no longer touch `.data`; no default treatment coding is set. `factors` and `contrasts` become `_factors` and `_contrasts`; `show_contrasts()` prints `No contrasts set` when empty.

- [ ] **Step 1: Write the failing tests**
  - `test_contrasts_code_random_effects` (existing): remove its `set_factors` call and use `sleep_g`.
  - `test_formula_call_discarding_declaration_raises` in `test_lmer.py`, parametrized over `(formula, method, value, lost)` on `Reaction ~ <call> + (1 | Subject)`: `factor(g)` and `C(g, contr.helmert)` with `set_contrasts({"g": "contr.sum"})` raise `ValueError` matching `g`, the call and `coding`; `relevel(factor(g), ref = "a")` with `set_factors({"g": ["c", "a", "b"]})` matches `g`, the call and `level`; `C(g, contr.sum)` with `contr.sum`, and `factor(g)` with the `set_factors` value, fit.
  - `test_new_data_factor_matches_r`, parametrized: `lm` `mpg ~ wt + cyl` with `{"cyl": [8, 4, 6]}`; `glm` `am ~ wt + cyl`, binomial, with `["cyl"]`; `lmer` `Reaction ~ Days + g + (1 | Subject)` with `["g"]` and `allow_new_levels=True`, including a row with `Subject = 999`. `predict()` on plain values equals R's `predict()` from the fit with `factor(...)` in the formula. For `lm`, `cyl = 5` raises with `match="new level"`.
- [ ] **Step 2:** Run them; they fail for the reasons the tests target.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `pixi run tests` and `pixi run lint`. Change existing tests only where they assert Enum columns, the default coding or the removed attributes (check those with `show_*` and `capsys`), and list each with its reason.
- [ ] **Step 5: Fresh review**, then **Step 6: stop for Eshin's review**. Commit message: `Set factor levels and codings on R's data, not on .data`

---

### Task 9: Known limits (runs before Task 8)

**Files:** Modify `pymer4/models/base.py`, `pymer4/tidystats/declarations.py`. Test: `test_lm.py`, `test_lmer.py`.

- **`contrasts=` when creating a model** (`lm`, `glm`, `lmer`, `glmer`) raises `ValueError` in `__init__`, pointing to `set_contrasts()` and to `C()` in the formula. `emmeans(contrasts=)` and `tidystats.lm(contrasts=)` stay. No test.
- **New data keeps the training type.** For `predict()` and `simulate(newdata=)`, a number column reaches R as the type its training column had there (integer, double, or text beyond 2**53), unless that would change a value: `Days = 2.5` with integer training `Days` stays 2.5. Declared columns get the same labels as in training, so `100000.0` matches level `"100000"`.
- **`None` in a `weights` or `offset` list** is missing, as a null in a column is.

- [ ] **Step 1: Write the failing tests.** `test_new_data_keeps_training_type` in `test_lmer.py`: `sleep` with `uid` = 100000 for `Subject` 308 and `Subject + 3_000_000_000` otherwise; `Reaction ~ Days + (1 | uid)`; `predict()` on rows of `uid` 100000 equals R's `predict()` on the same model and rows, with the numbers built in the R code. `test_none_in_weights_is_missing` in `test_lm.py`: `mpg ~ wt` with a list of weights ending in `None` gives the estimates of R's `lm()` with that weight `NA`.
- [ ] **Step 2:** They fail. **Step 3:** Implement. **Step 4:** `pixi run tests-all` and `pixi run lint` pass.
- [ ] **Step 5: Fresh review**, then **Step 6: stop for Eshin's review**. Commit message: `Keep training types in new data; drop contrasts= from model init; allow None in weights`

---

### Task 8: Tutorial (runs after Task 9)

Eshin uses this notebook to check the new behaviour himself. It shows only what is built: factors and codings.

**Files:** Create `docs/tutorials/06_factors_contrasts.ipynb`. Touch no other file in `docs/`; the `_toc.yml` entry and the link in `02_categorical.ipynb` come in Task 7.

- [ ] **Step 1:** Write the factor and coding sections of A17 on `mtcars` and `sleep`: the formula route and the method route side by side, with a cell comparing estimates; what `show_factors()` and `show_contrasts()` print for default, formula and declared factors, random slopes and grouping variables; the random-effects difference between `C(g, contr.sum) + (g | Subject)` and `set_contrasts`; plain values in new data; what raises; an unchanged `.data`. unslop pass by a subagent.
- [ ] **Step 2:** Execute only this notebook, with no errors other than the ones it shows on purpose; every comparison cell prints `True`.
- [ ] **Step 3: Fresh review**, then **Step 4: stop for Eshin's review**. Commit message: `Tutorial on factors and codings`

---

### Task 3: emmeans recognises every factor the model uses

**Files:** Modify `pymer4/models/base.py`, and `pymer4/tidystats/declarations.py` if a helper is needed. Test: `test_lm.py`.

**Scope (Eshin):** keep it small. `emmeans()` decides between means and trends from the columns the fitted model uses as factors, reusing what `show_factors()` already works out, instead of from `self._factors`. Everything else in `emmeans()` stays: the trend branch, its `specs`, `at=`, and the `TypeError` for mixed `marginal_var` lists. No handling of `C()`.

- [ ] **Step 1: Write `test_emmeans_formula_factor_matches_r`** on `lm("mpg ~ wt + factor(cyl)")`: `emmeans("cyl")` against `emmeans::emmeans(fit, "cyl")` (`emmean`, `SE`).
- [ ] **Step 2:** It fails. **Step 3:** Implement in a few lines. **Step 4:** `pixi run tests-all` and `pixi run lint` pass.
- [ ] **Step 5: Fresh review**, then **Step 6: stop for Eshin's review**. The tutorial gets no `emmeans` section; `02_categorical.ipynb` covers it. Commit message: `emmeans gives means for every factor the model uses`

---

### Task 4: Remove the transform methods

**Files:** Modify `pymer4/models/base.py`, `pymer4/tidystats/__init__.py`, `pymer4/tidystats/stats.py`. Delete `pymer4/tidystats/transforms.py`. Test: `test_lm.py`, `test_lmer.py`, `test_funcs.py`. Leave `docs/` and `pymer4/expressions.py` alone.

**Interfaces:** `set_transforms(self, *args, **kwargs)` raises `ValueError` whatever it is given:

> set_transforms() was removed in 0.10.0. To center or z-score a predictor, use scale(x, scale = FALSE) or scale(x) in the formula; R then converts new data for you. For anything else, add a column to your data first, e.g. data.with_columns(x_rank=rank("x")) with pymer4.expressions.

- [ ] **Step 1:** In `base.py`, replace `set_transforms` with the error. Its docstring says it is removed and names the replacements, with a link to R's `scale()`. Delete `unset_transforms`, `show_transforms`, `_apply_transforms`, `self.transformed` and the `expressions` import.
- [ ] **Step 2:** Remove `apply_transforms` from `emmeans` and `empredict`: signature, docstring and code. Rewrite the `empredict` example that passes it. Both methods forward `**kwargs` to R: report what `apply_transforms=False` does now, without adding code for it.
- [ ] **Step 3:** Delete `tidystats/transforms.py`, its import and its comment. In `stats.py`, use `scale(x)` and `poly(x, 2)` as the examples instead of `center(x)`.
- [ ] **Step 4:** Tests. The only new one is `test_methods_equal_formula_calls` in `test_lm.py` (already approved):
  - On `mtcars`, `mpg ~ wt + cyl` with `set_factors({"cyl": [8, 4, 6]})` and `set_contrasts({"cyl": "contr.sum"})` gives the estimates of R's `lm(mpg ~ wt + C(factor(cyl, levels = c(8, 4, 6)), contr.sum))`, and `show_factors()` prints `{'cyl': ['8', '4', '6']}` (`capsys`). `set_factors({"nope": [1]})` raises `ValueError`. On `sample_data`, `set_factors({"IV3": ["0.5", "1.0", "1.5"]})` fits every row.

  Existing tests:
  - `test_funcs.py`: delete `test_center_matches_scale`.
  - `test_lm.py`: delete the centre, unset, z-score and rank block that ends the first model test. In the `credit` `emmeans` test, fit the centred models with `scale(Income, scale = FALSE) * Student` and return to the original formula where it called `unset_transforms()`; keep every assertion. Rename `test_emmeans_at_without_transforms` to `test_emmeans_at`.
  - `test_lmer.py`: pass data with `IV1` (and `IV3`) centred by the polars `center()` expression; keep every assertion.
- [ ] **Step 5:** `rg "transform" pymer4` has no mention left of the removed code. `pixi run tests-all` and `pixi run lint` pass.
- [ ] **Step 6: Fresh review**, then **Step 7: stop for Eshin's review**. Commit message: `Remove set_transforms() in favour of scale() in the formula`

---

### Task 6: .data and saved models

**Files:** Modify `pymer4/models/base.py` (`_get_fits_resids`), `pymer4/io.py`. Test: `test_lmer.py`, `test_lm.py`.

- [ ] **Step 1: Write `test_data_is_users_data`** in `test_lmer.py`: on `sleep_g`, `Reaction ~ scale(Days) + g + (1 | Subject)` with `set_factors` and `set_contrasts`, fitted twice. Added columns all start with `.`, `m.data.select(sleep_g.columns)` equals `sleep_g`, and `params` are equal across fits.
- [ ] **Step 2:** It fails. **Step 3:** Add only dot-prefixed `augment()` columns; drop the `poly(wt, 2)_1`/`scale(hp)` column assertions in `test_lm.py`.
- [ ] **Step 4:** A14. A model is old if `_user_formula` is missing from its `__dict__`.
  - `load_model()`: for an old model, set `fitted = False` and warn. No conversion code.
  - `base.py`: `_r_formula_and_data()` raises `ValueError` when `_user_formula` is `None`, the class default that old models fall back on, and no longer falls back on `self.formula`. `_initialize()` calls it before it uses any other attribute. The class defaults `_factors` and `_contrasts` stay, so the `set_*` methods do not fail with an `AttributeError`. Delete the class default `offset` and `test_fit_without_offset_attribute`: no model that can be fitted lacks `.offset`.
  - The warning and the error say the same thing: the model was saved by a version before 0.10.0, its saved results can be read (the warning only), and to fit it or use methods such as `.summary()` and `.predict()`, create the model again from the original data.
- [ ] **Step 5:** Scratch check on models saved by 0.9.0 to 0.9.3 and `0111384`: each loads with the warning, `result_fit` equals the saved table, `.r_model` works with a `tidystats` function, `.fit()`, `.anova()` and `show_factors()` raise the explaining error, and `.summary()` and `.predict()` say the model is not fitted.
- [ ] **Step 6:** `pixi run tests-all` and `pixi run lint` pass.
- [ ] **Step 7: Fresh review**, then **Step 8: stop for Eshin's review**. Commit message: `.data keeps the user's columns; load older models for reading only`

---

### Task 10: datawizard transforms in formulas (runs before Task 7 is finished)

**Files:** Modify `pymer4/tidystats/easystats.py`, `pymer4/config.py`, `pyproject.toml` (and `pixi.lock`), `pymer4/models/base.py` (`set_transforms` message and docstrings that name `scale(x)`). Test: `test_lm.py`.

**Facts checked:** `importr("datawizard")` attaches the package, so R finds `center()` and `standardize()` in formulas. Only re-exported helpers (`display`, `print_md`, `demean`, ...) share names with other packages pymer4 attaches. `datawizard` is already installed as a dependency of `parameters`. `center()`, `standardize()`, `normalize()` and `rescale()` keep their training values on new data for all four model types. `ranktransform()` and within-group centering are recomputed on new data, so ranks and group-centered values stay polars columns.

- [ ] **Step 1: Write `test_datawizard_transforms_take_raw_values`** in `test_lm.py`, parametrized over `center`, `standardize`, `normalize` and `rescale` (Eshin): on `mtcars`, fit `mpg ~ {transform}(wt) * cyl` with `set_factors("cyl")`. `predict()` on one new row, `empredict({"wt": [3], "cyl": "4"})` and `emmeans("cyl", at={"wt": 3})` equal R's results for `lm(mpg ~ wt * factor(cyl))` at raw weights.
- [ ] **Step 2:** It fails: R finds no function `center`.
- [ ] **Step 3:** In `easystats.py`, `importr("datawizard")` before the other easystats packages, with a comment saying why it is there. Add it to `check_rlibs` and to `[tool.pixi.dependencies]` as `r-datawizard`, below 2. Lower bound 1.0.0; the changelog does not say when support for new data was added.
- [ ] **Step 4:** The `set_transforms()` error names `center(x)` and `standardize(x)`. Docstrings of `set_transforms`, `emmeans` and `empredict` use `center(x)` as their example. The class docstrings of `lm`, `glm`, `lmer` and `glmer` say which transforms the formula takes, that new values stay raw, and that `ranktransform()` is recomputed on new data (Eshin). Docstrings go in the docs commit.
- [ ] **Step 5:** Scratch check, not a test: all four model types, a random slope `(center(Days) | Subject)`, missing values, bootstrap, `compare()`, and a saved model loaded in a new session.
- [ ] **Step 6:** `pixi run tests-all`, `pixi run lint`, `pixi run test-install` pass.
- [ ] **Step 7: Fresh review**, then **Step 8: stop for Eshin's review**. Commit message: `center() and standardize() in formulas, from R's datawizard`

---

### Task 7: Docs and changelog

Check with Eshin which `docs/` files are free before starting; `docs-execute` rewrites every notebook in `docs/pages` and `docs/tutorials`.

- [ ] **Step 1:** Docstrings of `set_*`, `unset_*`, `emmeans`, `empredict`: what is declared, where R applies it, what raises, links to the R functions. Update CLAUDE.md's "Model lifecycle" paragraph.
- [ ] **Step 2:** The tutorial's `_toc.yml` entry and its link in `02_categorical.ipynb`. `docs/pages/new.md` per A16. Remove the transform methods from `docs/api/models/{lm,glm,lmer,glmer}.md`, and replace `set_transforms()` in `docs/pages/comingfromR.md`, `docs/pages/quickstart.ipynb` and `docs/tutorials/{01_lm,02_categorical,04_glmms}.ipynb`; find the rest with `rg 'center\(|"rank"|_orig|_transforms' docs`. Ask Eshin whether `06_factors_contrasts.ipynb` keeps its name.
- [ ] **Step 2b (after Task 10):** Replace the `wt_c`-style columns with `center()` in the formula: `quickstart.ipynb` 25-34 and 41-54, `01_lm.ipynb` 36-49, `02_categorical.ipynb` 2-18 and 79-99, `04_glmms.ipynb` 28, and `comingfromR.md`. Predictions take and plots show raw values, so the cells that subtract a mean go. One note in `01_lm.ipynb` covers what still needs a column (`rank`, within-group centering) and that new values are then on that column's scale. In `new.md`, the table's formula column becomes the first choice (`center(x)`, `standardize(x)`), and the entry on value scales is shortened to match. `emmeans("wt")` on `standardize(wt)` gives the slope per raw unit, while the coefficient is per SD: say so where it comes up.
- [ ] **Step 3:** unslop pass by a subagent. **Step 4:** `pixi run docs-execute`, `pixi run docs-build`, `pixi run tests-all`.
- [ ] **Step 5: Fresh review**, then **Step 6: stop for Eshin's review**. Commit message: `Docs for factor, coding and transform declarations`

- [ ] **Step 7: Whole-branch review** on the most capable model, including the deferred findings in the ledger.
