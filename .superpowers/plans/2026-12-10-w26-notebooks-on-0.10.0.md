# w26 Notebooks on pymer4 0.10.0: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Teach 201B with pymer4: add `.explore()`, `.emtrends()` and chainable methods, then port the eight w26 model notebooks.

**Architecture:** `pymer4/explore.py` reads a formula with Python's `ast` and turns it into calls to `tidystats` wrappers: emmeans for `how="mem"`, marginaleffects for `how="ame"`. `how="auto"`, the default, picks AME for `glm` and `glmer` and MEM for `lm` and `lmer`. Model methods only pass in the fitted R model and store the table. Notebooks are edited in the separate class repo.

**Tech Stack:** Python, polars, rpy2, pixi; R `emmeans`, `marginaleffects` 1.0.0; marimo, seaborn.

**Spec:** `.superpowers/specs/2026-12-10-w26-notebooks-on-0.10.0.md`

## Global Constraints

- Every statistic comes from an R function, called through a `tidystats` wrapper (`importr`, `@ensure_py_output`, `@ensure_r_input`). No R code strings.
- Tests compare with the direct R call through the `r_table` fixture. Only the tests named here are written; a new one needs Eshin's approval.
- Docstrings are Google style and link the R function's reference page.
- R argument names with dots are passed with dots (`**{"lmer.df": ...}`).
- `lmer` and `glmer` pass `lmer.df = "satterthwaite"`, `lmerTest.limit = Inf` to every emmeans call.
- `r-marginaleffects = ">=1.0.0,<2"`.
- Never use bossanova output as the expected value.
- No AI attribution in commits. Work on the current branch. Never push.

## Phases and review stops

**Work stops at the end of every phase.** Show Eshin the uncommitted diff, the test or export output, and anything that departed from the plan. Commit that phase only after he approves it, then start the next. Tasks inside a phase are not committed separately.

| Phase | What Eshin checks | Repo |
|---|---|---|
| 1 | Methods that return the model or their table | pymer4 |
| 2 | `.emmeans()` means, `.emtrends()` slopes | pymer4 |
| 3 | `.explore()` with MEM | pymer4 |
| 4 | `.explore(how="ame")` and marginaleffects | pymer4 |
| 5 | Docs site and full test run; column names that clash with marginaleffects (Task 8b); `weights` (Task 8c); review fixes (Task 8d) | pymer4 |
| 6 | Notebooks 07, 08 | class |
| 7 | Notebooks 02, 03 (marginal effects) | class |
| 8 | Notebooks 01, 04 | class |
| 9 | Notebook 05, challenge, gaps report | both |

## Review Focus

Inputs the spec implies that are most likely to trip a student. Each is a case in a test below.

1. A misspelled predictor (`"Incme"`): an error listing the model's predictors, not an R internal error. (Task 4)
2. Factors with numeric levels (`factor(cyl)`, `cyl["6" - "4"]`) and Boolean columns (`big[True - False]`): matched to R's levels `"4"`, `"TRUE"`. (Tasks 5, 7)
3. A transformed predictor (`center(wt)`, then `"wt[2, 3]"`): values are raw `wt`. (Tasks 5, 7)
4. Negative and decimal values (`"x[-1, 0, 1.5]"`): read as values, not a contrast. (Task 4)
5. Rows with missing data: AMEs average over the rows the model used. (Task 7)

---

## Phase 1: methods return something useful

### Task 1: `.fit()`, `.set_factors()`, `.set_contrasts()` and `.jointtest()` return values

**Files:**
- Modify: `pymer4/models/base.py` (`fit`, `set_factors`, `unset_factors`, `set_contrasts`, `jointtest`), `lm.py`, `glm.py`, `lmer.py` (`fit`, `jointtest`), `glmer.py`
- Modify: `docs/pages/new.md` (0.10.0, New)
- Test: `pymer4/tests/test_lm.py`, `pymer4/tests/test_glmer.py`, `pymer4/tests/test_lmer.py`

**Interfaces:**
- Produces: `fit(...)` returns `self`, or the `GT` table with `summary=True`. `set_factors`, `unset_factors`, `set_contrasts` return `self`. `jointtest` and `anova` return `self.result_anova` (polars), or the `GT` table with `summary=True`.

- [x] **Step 1: Write the failing tests**

```python
# test_lm.py
def test_fit_returns_model(mtcars, sleep, titanic):
    data = titanic.select("survived", "age", "pclass").drop_nulls()
    for m in [
        lm("mpg ~ wt", data=mtcars),
        glm("am ~ wt", data=mtcars, family="binomial"),
        lmer("Reaction ~ Days + (1 | Subject)", data=sleep),
        glmer("survived ~ age + (1 | pclass)", data=data, family="binomial"),
    ]:
        assert m.fit(verbose=False) is m


def test_set_factors_and_contrasts_return_model(mtcars):
    m = lm("mpg ~ cyl", data=mtcars)
    assert m.set_factors("cyl") is m
    assert m.set_contrasts({"cyl": "contr.sum"}) is m
    assert m.unset_factors() is m


@pytest.mark.parametrize("kind", ["lm", "lmer"])
def test_jointtest_returns_table(r_table, sleep_g, kind):
    if kind == "lm":
        m = lm("Reaction ~ Days * g", data=sleep_g).fit(verbose=False)
        call = "emmeans::joint_tests(lm(Reaction ~ Days * g, d))"
    else:
        m = lmer("Reaction ~ Days * g + (1 | Subject)", data=sleep_g).fit(verbose=False)
        call = """emmeans::joint_tests(
            lmerTest::lmer(Reaction ~ Days * g + (1 | Subject), d),
            lmer.df = "satterthwaite")"""
    expected = r_table(f"as.data.frame({call})[c('F.ratio', 'p.value')]", d=sleep_g)
    np.testing.assert_allclose(
        m.jointtest().select("F_ratio", "p_value"), expected
    )
```

- [x] **Step 2:** Run `pixi run pytest pymer4/tests/test_lm.py -k "returns_model or return_model or returns_table"`. Expected: FAIL (`None is m`, `None` has no `select`).
- [x] **Step 3:** Add the return values. `lmer.jointtest` returns what `super().jointtest()` gives. Update each `Returns:` section; `.fit()` and `.set_factors()` docstrings get one chaining example: `lm("mpg ~ cyl", data).set_factors("cyl").fit().params`.
- [x] **Step 4:** Run the same command. Expected: PASS. Then `pixi run ok`. Expected: PASS.
- [x] **Step 5:** Add the release notes: what each method returns, and that a notebook cell ending in `.fit()` now shows the model.

**STOP: Phase 1 review.** Suggested commit: `fit(), set_factors() and set_contrasts() return the model; jointtest() returns its table`

---

## Phase 2: means and slopes

### Task 2: `.emtrends()`, and `.emmeans()` for means only

**Files:**
- Modify: `pymer4/models/base.py` (`emmeans`; new `emtrends` after it), `pymer4/models/lmer.py` (same)
- Modify: `docs/api/models/{lm,glm,lmer,glmer}.md` (add `emtrends` to Estimation Methods)
- Test: `test_lm.py`, `test_lmer.py`, `test_missing_data.py`

**Interfaces:**
- Produces: `model.emmeans(marginal_var, by=None, p_adjust="auto", type="response", normalize=False, infer=None, **kwargs) -> DataFrame`
- Produces: `model.emtrends(var: str, by=None, p_adjust="auto", type="response", normalize=False, infer=None, **kwargs) -> DataFrame`. Both store the result in `.result_emmeans`.
- Produces, in `emmeans_lib.py`: `has_transformation(model) -> bool`: whether `ref_grid(model)`'s `misc` slot has a `tran`. Checked: true for logit `glm` and for `log(y)`, false for `y ~ x`, `lmer` and an identity-link `glm`. It builds the grid with `lmer.df = "asymptotic"`, because only the scale is read.
- `infer=None` means `[True, False]` without contrasts and `[True, True]` with them. `bool` or a pair is passed to R.

- [x] **Step 1: Write the failing tests**

```python
# test_lmer.py
def test_emmeans_means_at_continuous_values(r_table, cake):
    m = lmer("angle ~ recipe * temperature + (1 | replicate)", data=cake).fit(verbose=False)
    result = m.emmeans("temperature", at={"temperature": [175, 225]})
    expected = r_table(
        """
        m <- lmerTest::lmer(angle ~ recipe * temperature + (1 | replicate), d)
        as.data.frame(emmeans::emmeans(m, ~temperature,
            at = list(temperature = c(175, 225)), lmer.df = "satterthwaite"
        ))[c("emmean", "SE", "df")]
        """,
        d=cake,
    )
    np.testing.assert_allclose(result.select("emmean", "SE", "df"), expected)


# test_lm.py
def test_emtrends_overall_slope(r_table, credit):
    m = lm("Balance ~ Income * Student", data=credit).fit(verbose=False)
    result = m.emtrends("Income")
    expected = r_table(
        """m <- lm(Balance ~ Income * Student, d)
        as.data.frame(emmeans::emtrends(m, ~1, var = "Income"))[c("Income.trend", "SE")]""",
        d=credit,
    )
    assert result.columns == ["Income_trend", "SE", "df", "lower_CL", "upper_CL"]
    np.testing.assert_allclose(result.select("Income_trend", "SE"), expected)


def test_emtrends_by_factor_with_infer(r_table, credit):
    m = lm("Balance ~ Income * Student", data=credit).fit(verbose=False)
    result = m.emtrends("Income", by="Student", infer=True)
    expected = r_table(
        """m <- lm(Balance ~ Income * Student, d)
        s <- summary(emmeans::emtrends(m, ~Student, var = "Income"), infer = TRUE)
        as.data.frame(s)[c("Income.trend", "lower.CL", "p.value")]""",
        d=credit,
    )
    np.testing.assert_allclose(
        result.select("Income_trend", "lower_CL", "p_value"), expected
    )
```

- [x] **Step 2:** Run `pixi run pytest pymer4/tests -k "continuous_values or emtrends"`. Expected: FAIL.
- [x] **Step 3:** Implement. Move the handling shared by both methods (normalized contrasts, level labels in `at`, `p_adjust`, `infer`) into one private helper in `base.py`. `emmeans` always calls `tidystats.emmeans`; delete the factor/continuous branch and its `TypeError`. `emtrends` with no `by` and no `contrasts` passes `specs="1"` and drops the column named `1`; otherwise `specs=by`, as today. Both `lmer` methods add the Satterthwaite arguments.
- [x] **Step 4:** Change the existing slope calls from `.emmeans(` to `.emtrends(`: `test_lm.py` (`Income` by `Student`, twice), `test_lmer.py` (`IV1` alone, by `DV_l`, by `IV3`; `IV3` by `DV_l`), `test_missing_data.py` (`Days`). Delete the `pytest.raises(TypeError)` block in `test_mixed_emmeans`. Leave `emmeans("Days", at={"Days": [0, 5]})` in `test_lmer.py`: it now tests means.
- [x] **Step 5:** Docstrings, per the spec's Documentation section. State in `.emmeans()` that a continuous predictor gets its mean.
- [x] **Step 6:** Write the failing test for `type`, and run `pixi run pytest pymer4/tests/test_lm.py -k emtrends_type`. Expected: FAIL (the glm default gives log-odds).

```python
# test_lm.py
@pytest.mark.parametrize("kind, type, regrid", [
    ("glm", "response", ', regrid = "response"'),
    ("glm", "link", ""),
    ("log_lm", "response", ', regrid = "response"'),
    ("lmer", "response", ""),
])
def test_emtrends_type(r_table, titanic, mtcars, cake, kind, type, regrid):
    # glm:    survived ~ age * sex, binomial, missing ages dropped: emtrends(m, ~sex, var = "age")
    # log_lm: log(mpg) ~ wt * factor(cyl):                          emtrends(m, ~cyl, var = "wt")
    # lmer:   angle ~ recipe * temperature + (1 | replicate):       emtrends(m, ~recipe, var = "temperature",
    #                                                                   lmer.df = "satterthwaite")
    # compares the trend, SE and df columns
```

- [x] **Step 7:** Implement `type` as the spec describes: pass `regrid="response"` when `type="response"`, `has_transformation()` is true and the user gave no `regrid`. Any `type` other than `"response"` or `"link"` raises `ValueError`. Docstring (base and `lmer`): the spec's `type` table; that R's default is the link scale; that response-scale slopes hold at the predictor's mean or the value in `at`; `type="link"` for testing slopes of a `log(y)` mixed model. The `.emtrends()` release note says the default is the units of `y`.
- [x] **Step 8:** Run `pixi run ok`. Expected: PASS.

### Task 3: slopes in the docs, and the release note

**Files:** `docs/pages/new.md`, `docs/pages/quickstart.ipynb`, `docs/tutorials/02_categorical.ipynb`, method tables in `docs/tutorials/01_lm.ipynb`, `03_lmms.ipynb`

- [x] **Step 1:** Change the two slope cells in `quickstart` (`wt`; `wt` by `cyl`) and three in `02_categorical` (`flipper_length_mm`; by `species`; by `species` with `contrasts`) to `.emtrends()`, and the text around them. Add `.emtrends()` to each method table that lists `.emmeans()`.
- [x] **Step 2:** Put this first under Changes in the 0.10.0 release notes: `.emmeans("x")` for a continuous `x` now returns its mean instead of its slope, with no error; use `.emtrends("x")`. Remove or correct the existing bullet that says `.emmeans()` gives trends for other predictors. Add `.emtrends()` and `infer` under New.
- [x] **Step 3:** Run `rg -n 'emmeans\(' docs README.md pymer4` and confirm no remaining call asks for a slope. Notebooks are re-run in Phase 5.

**STOP: Phase 2 review.** Suggested commit: `Add emtrends(); emmeans() always gives means`

---

## Phase 3: `.explore()` with MEM

### Task 4: read the formula

**Files:**
- Create: `pymer4/explore.py`
- Modify: `pymer4/tidystats/emmeans_lib.py`
- Test: `pymer4/tests/test_explore.py` (new)

**Interfaces:**
- Produces, in `emmeans_lib.py`: `grid_levels(model) -> dict[str, list]`: column name to the values in `ref_grid(model)`'s `levels` slot. Checked: factors appear under their column name (`cyl` for `factor(cyl)`), continuous predictors as their mean. Hold a Python reference to the grid while reading the slot, or rpy2 raises `ReferenceError`.
- Produces, in `explore.py`:

```python
@dataclass(frozen=True)
class Term:
    name: str                               # column name
    values: list | None = None              # x[20, 50], g[A, B]
    method: str | None = None              # pairwise(g) -> "pairwise"
    contrast: ast.expr | None = None       # the expression in g[A - B]

    def weights(self, levels: list) -> list[float]: ...   # one per level, in order
    @property
    def label(self) -> str: ...            # "A - B": spaces normalized, quotes removed

def parse_explore(formula: str, levels: dict[str, list], factors: set[str]) -> tuple[Term, list[Term]]
```

- `parse_explore` raises `ValueError` for everything invalid, so later code never checks again.

- [x] **Step 1: Write the failing test**

```python
def test_explore_formula_errors(credit, mtcars):
    m = lm("Balance ~ Income * Student", data=credit).fit(verbose=False)
    for formula, message in [
        ("Incme", "Income"),                        # misspelled: lists the predictors
        ("Student[Yse - No]", "Yes"),               # unknown level: lists the levels
        ("Income[40 - 20]", "Income"),              # subtracting bare numbers
        ("Income + Student", "one"),                # two variables left of ~
        ("pairwise(Student) ~ Student[Yes - No]", "pairwise"),
        ("Income[", "Income["),                     # not valid syntax
    ]:
        with pytest.raises(ValueError, match=re.escape(message)):
            m.explore(formula)
    # Negative and decimal values are values, not contrasts
    assert m.explore("Income[-1, 0, 1.5]")["Income"].to_list() == [-1, 0, 1.5]
```

- [x] **Step 2:** Run `pixi run pytest pymer4/tests/test_explore.py`. Expected: FAIL (no `explore`). It passes after Task 5.
- [x] **Step 3:** Implement `grid_levels` and `parse_explore`. Rules:
  - Split once at `~`; parse each side with `ast.parse(side, mode="eval")`; a `SyntaxError` becomes a `ValueError` quoting the formula.
  - Split the right side at top-level `+`.
  - Inside `[...]`: an `ast.BinOp` is a contrast. Anything else is a list of values, read with `ast.literal_eval`, where a bare name is its own text.
  - Levels match on R's text: `4` and `4.0` are `"4"`; `True` is `"TRUE"`.
  - In a contrast, names, strings and `True`/`False` are levels; numbers are only multipliers or divisors. A contrast whose operands are all numbers is an error; for a factor, it says to quote the levels.
  - `weights` gives each level a unit vector and evaluates `+ - * /` and unary minus over them.
  - A contrast on a continuous predictor, a named method on the right of `~`, and a named method combined with a contrast on the right are errors.

### Task 5: `.explore()` through emmeans

**Files:**
- Modify: `pymer4/explore.py`, `pymer4/models/base.py` (new `explore` after `empredict`), `pymer4/models/lmer.py`, `pymer4/models/glm.py`, `pymer4/models/glmer.py`
- Modify: `docs/api/models/{lm,glm,lmer,glmer}.md`
- Test: `pymer4/tests/test_explore.py`

**Interfaces:**
- Consumes: `Term`, `parse_explore`, `grid_levels` (Task 4); `tidystats.emmeans`, `tidystats.emtrends`, `has_transformation` (Task 2).
- Produces: `explore_mem(model, target: Term, conditions: list[Term], levels, factors, type, p_adjust, **kwargs) -> DataFrame`. `model` is the R model, `kwargs` carry the Satterthwaite arguments.
- Produces: `model.explore(formula: str, how="auto", type="response", p_adjust="auto") -> DataFrame`, decorated `@enable_logging @requires_fit`; stores `.result_emmeans`. An unknown `how` or `type` raises `ValueError`. `"auto"` is `"ame"` when the model has a `family` (`glm`, `glmer`) and `"mem"` otherwise. Until Phase 4, anything that resolves to `"ame"` raises `ValueError`, so a `glm` needs `how="mem"` in Phase 3.

- [x] **Step 1: Write the failing tests.** Each case is `(formula, estimate column, R expression)`. The expression is evaluated after the model is fitted as `m`, and `[c(<estimate>, "SE")]` is taken from its data frame.

```python
CREDIT = "Balance ~ Income * Student"
PENGUIN = "body_mass_g ~ sex * species * flipper_length_mm"
CARS = "mpg ~ center(wt) + factor(cyl) + big"   # big = hp > 120, Boolean
AT = "at = list(Income = c(20, 50, 80))"

@pytest.mark.parametrize("model, formula, estimate, call", [
    (CREDIT, "Income", "Income_trend", 'emtrends(m, ~1, var = "Income")'),
    (CREDIT, "Income[20, 50, 80]", "emmean", f"emmeans(m, ~Income, {AT})"),
    (CREDIT, "Income ~ Student", "Income_trend", 'emtrends(m, ~Student, var = "Income")'),
    (CREDIT, "Student", "emmean", "emmeans(m, ~Student)"),
    (CREDIT, "Student[Yes]", "emmean", 'emmeans(m, ~Student, at = list(Student = "Yes"))'),
    (CREDIT, "Student[Yes - No] ~ Income[20, 50, 80]", "estimate",
     f"contrast(emmeans(m, ~Student | Income, {AT}), list(c(-1, 1)))"),
    (PENGUIN, "pairwise(species)", "estimate", 'contrast(emmeans(m, ~species), "pairwise")'),
    (PENGUIN, "species[Gentoo - (Adelie + Chinstrap)/2]", "estimate",
     "contrast(emmeans(m, ~species), list(c(-.5, -.5, 1)))"),
    (PENGUIN, "species ~ sex[male - female]", "estimate",
     "contrast(emmeans(m, ~sex | species), list(c(-1, 1)))"),
    (PENGUIN, "species[Chinstrap - Adelie] ~ sex[male - female]", "estimate",
     "contrast(emmeans(m, ~species * sex), list(c(1, -1, 0, -1, 1, 0)))"),
    (PENGUIN, "flipper_length_mm ~ species[Gentoo - Adelie]", "estimate",
     'contrast(emtrends(m, ~species, var = "flipper_length_mm"), list(c(-1, 0, 1)))'),
    (PENGUIN, "flipper_length_mm ~ species + sex", "flipper_length_mm_trend",
     'emtrends(m, ~species * sex, var = "flipper_length_mm")'),
    (CARS, "wt[2, 3]", "emmean", "emmeans(m, ~wt, at = list(wt = c(2, 3)))"),
    (CARS, 'cyl["6" - "4"]', "estimate", "contrast(emmeans(m, ~cyl), list(c(-1, 1, 0)))"),
    (CARS, "big[True - False]", "estimate", "contrast(emmeans(m, ~big), list(c(-1, 1)))"),
])
def test_explore_mem_matches_emmeans(...): ...


def test_explore_mem_response_scale(...):
    # survived ~ age * sex, binomial; every call passes how="mem"
    # "sex[female] ~ age[30]"  -> column "prob":
    #    emmeans(m, ~sex | age, at = list(age = 30, sex = "female"), type = "response")
    # "sex[male - female]"     -> column "odds_ratio", row "male / female":
    #    summary(contrast(emmeans(m, ~sex), list("male - female" = c(-1, 1))), type = "response")
    # "sex[male - female]", type="link" -> contrast(emmeans(m, ~sex), list(c(-1, 1)))
    # "age"                    -> emtrends(m, ~1, var = "age", regrid = "response")


def test_explore_mem_satterthwaite(...):
    # cake: "temperature ~ recipe" -> estimate, SE and df of
    #    emtrends(m, ~recipe, var = "temperature", lmer.df = "satterthwaite")
```

Penguins drop rows with `sex == "NA"` and nulls first; titanic keeps `survived, age, sex` and drops missing ages.

- [x] **Step 2:** Run `pixi run pytest pymer4/tests/test_explore.py`. Expected: FAIL.
- [x] **Step 3:** Implement `explore_mem`. The request maps to one emmeans call:
  - The target is a slope when it is continuous and has no values; otherwise it is a mean.
  - Values from any term go to `at`.
  - Terms with a contrast form `specs`; the rest form `by`. With no contrast, `specs` is the target (or `~1` for an overall slope) and `by` is the conditions.
  - One bracket contrast passes `{label: weights}`. Two use `specs=[target, condition]` and one weight vector over the cells, first variable fastest (`np.kron(condition_weights, target_weights)`), labelled `"Chinstrap - Adelie, male - female"`. Do not use the wrapper's `interaction`: it fails with a second condition.
  - A named method passes its name, so emmeans' default adjustment applies.
  - Means and contrasts between means pass `type`, so a logistic contrast is an odds ratio, as in `.emmeans()`. Slopes, and contrasts between slopes, follow the `.emtrends()` rule: `regrid="response"` when `type="response"` and `has_transformation()` is true.
  - Intervals always; tests for contrasts and slopes.
- [x] **Step 4:** Run the same command. Expected: PASS. Then `pixi run ok`.
- [x] **Step 5:** Docstring: the spec's formula table, and examples for a slope, means at values, a difference, a difference of differences, `cyl["6" - "4"]`, `Ethnicity["African American" - Asian]`, and `pairwise(sex)` (female minus male) against `sex[male - female]`. Say that logistic and `log(y)` contrasts between means are ratios, and show the `.emmeans(..., regrid="response")` call for a difference. Add pointers to `.explore()` in the `.emmeans()` and `.emtrends()` docstrings. Release note under New.

**STOP: Phase 3 review.** Show the table each notebook 02 formula returns. Suggested commit: `Add explore(): formulas for marginal means, slopes and contrasts`

---

## Phase 4: average marginal effects

### Task 6: marginaleffects wrappers

**Files:**
- Create: `pymer4/tidystats/marginaleffects.py`
- Modify: `pyproject.toml` and `pixi.lock` (`pixi add "r-marginaleffects>=1.0.0,<2"`), `pymer4/tidystats/stats.py`, `pymer4/config.py:check_rlibs`, `pymer4/tidystats/__init__.py`, `pymer4/tidystats/emmeans_lib.py`, `docs/api/tidystats.md`, `CLAUDE.md`

**Interfaces:**
- Produces: `avg_predictions(model, variables, by=None, hypothesis=None, **kwargs) -> DataFrame` and `avg_slopes(model, variables, by=None, counterfactual: dict | None = None, hypothesis=None, **kwargs) -> DataFrame`. `counterfactual` builds `newdata = datagrid(model=, grid_type="counterfactual", ...)` inside the wrapper, so it stays an R object. Both return R's table unchanged.
- Produces, in `tidystats/stats.py`: `p_adjust(p, method: str) -> ndarray`, wrapping `stats::p.adjust()`. Checked: R accepts `"bonf"` for `"bonferroni"`.
- Produces, in `emmeans_lib.py`: `contrast_coefs(method: str, levels: list) -> DataFrame`: emmeans' `<method>.emmc(levels)`, one column per contrast, named with R's label.

- [x] **Step 1:** Add the dependency and confirm `git diff pixi.lock` only adds `r-marginaleffects`, `r-checkmate`, `r-formula` and `r-rcppeigen`. Add `"marginaleffects"` to `check_rlibs`, and the package to CLAUDE.md's list of wrapped R packages. Run `pixi run test-install`. Expected: PASS.
- [x] **Step 2:** Write the wrappers. Task 7's tests cover them.
- [x] **Step 3:** Add to CLAUDE.md's Satterthwaite exception: "`explore(how="ame")` uses marginaleffects' z tests."

### Task 7: `.explore(how="ame")`

**Files:** `pymer4/explore.py`, `pymer4/models/base.py`; test in `pymer4/tests/test_explore.py`

**Interfaces:**
- Consumes: Task 4's `Term`; Task 6's wrappers.
- Produces: `explore_ame(model, target, conditions, levels, factors, type, p_adjust, estimate_name: str) -> DataFrame`.

- [x] **Step 1: Write the failing tests**

```python
LOGIT = "survived ~ age * sex + fare + pclass"   # titanic, binomial; missing ages kept

# (formula, R call): estimate and std.error against the result's estimate column and SE
("sex", 'avg_predictions(m, variables = "sex", by = "sex")')
("age[20, 40]", 'avg_predictions(m, variables = list(age = c(20, 40)), by = "age")')
("sex[male - female]", 'avg_predictions(m, variables = "sex", by = "sex", hypothesis = matrix(c(-1, 1)))')
("age", 'avg_slopes(m, variables = "age")')
("age ~ sex", '''avg_slopes(m, variables = "age", by = "sex",
     newdata = datagrid(model = m, sex = c("female", "male"), grid_type = "counterfactual"))''')
# mpg ~ center(wt) + factor(cyl), lm
('cyl["6" - "4"]', '''avg_predictions(m, variables = list(cyl = c(4, 6, 8)), by = "cyl",
     hypothesis = matrix(c(-1, 1, 0)))''')
("wt[2, 3]", 'avg_predictions(m, variables = list(wt = c(2, 3)), by = "wt")')
# survived ~ age * sex + (1 | pclass), glmer, with the default how
("sex", 'avg_predictions(m, variables = "sex", by = "sex")')
def test_explore_ame_matches_marginaleffects(...): ...


@pytest.mark.parametrize("formula", ["sex", "age"])
def test_explore_ame_differs_from_mem(r_table, titanic, formula):
    # survived ~ age * sex, binomial, the 714 rows with a known age.
    # mem is explore(formula, how="mem"); ame is explore(formula), the default for a glm.
    # Each is checked against R's emmeans and avg_* call; then:
    assert mem.columns == ame.columns
    assert not np.allclose(mem[estimate], ame[estimate], rtol=1e-3)
```

```python
def test_explore_ame_p_adjust(r_table, titanic):
    # survived ~ sex * pclass + age, binomial, pclass as a string column, missing ages dropped
    # explore("pairwise(pclass) ~ sex", p_adjust="holm")["p_value"] against, in R, for each sex:
    #    p.adjust(<p.value of the three avg_predictions() contrasts>, "holm")
```

Reference values from R for the second test: `sex` 0.7648/0.2042 (MEM), 0.7609/0.2088 (AME); `age` 0.0000320, -0.000870.

- [x] **Step 2:** Run `pixi run pytest pymer4/tests/test_explore.py -k ame`. Expected: FAIL.
- [x] **Step 3:** Implement `explore_ame`:
  - Every variable gets explicit values: the ones written, else `levels[name]` (all levels of a factor, the mean of a continuous condition).
  - Means: `avg_predictions(variables={...}, by=[...])`. Slopes: `avg_slopes(variables=target, by=conditions, counterfactual={...})`.
  - Contrasts: call once without `hypothesis`, read the row order from the result, then build the matrix for those rows, one column per contrast per condition, and call again. Attach labels and condition values in Python; marginaleffects returns `custom` as the term.
  - A named method takes its coefficients and labels from `contrast_coefs`.
  - `type` is passed as `"response"` or `"link"`. Contrasts between means stay differences, as marginaleffects gives them, in a column named `estimate`.
  - Rename and drop columns as in the spec's Columns table, in emmeans' column order. `estimate_name` for means is the name emmeans gives for that model and type (`prob`, `rate`, `emmean`, ...), read from the `explore_mem` result for the same formula. For `lm` and `lmer` it is always `emmean`, because marginaleffects does not convert a `log(y)` outcome.
  - `p_adjust`: `"auto"` and `"none"` change nothing. `"holm"`, `"bonf"` and `"fdr"` pass the p-values of each combination of conditions to `tidystats.p_adjust()`. Any other value raises `ValueError`, naming these and pointing to `how="mem"`.
- [x] **Step 4:** Run the same command. Expected: PASS. Then `pixi run ok`.
- [x] **Step 5:** Docstring: what `how="auto"` picks and why (a `glm`'s effect differs from person to person, so average over people), that `.emmeans()` therefore gives different numbers for `glm` and `glmer`, that `pairwise(g)` is unadjusted under `"ame"` unless `p_adjust` is `"holm"`, `"bonf"` or `"fdr"`, with an example, MEM and AME in plain words, the same question asked both ways, that `"mem"` contrasts of a logistic model are odds ratios and `"ame"` ones are differences in probability (differences average cleanly over people, odds ratios do not: the odds ratio of the averages is not the average odds ratio), z tests, and the spec's Mixed models paragraph with its table: a GLMM's MEM and AME differ because of people and because of clusters. Release notes: `how="ame"`, the new R package, and that pip users must install it in R.

**STOP: Phase 4 review.** Show MEM and AME side by side for the titanic model. Suggested commit: `explore(how="ame"): average marginal effects from marginaleffects`

---

## Phase 5: docs and full checks

### Task 8: docs and release checks

**Files:** `docs/pages/quickstart.ipynb`, re-run outputs of the docs notebooks, `docs/pages/new.md`

- [x] **Step 1:** Add a short `.explore()` section to `quickstart` after the `.emmeans()` and `.emtrends()` cells: a slope, means at values, a contrast. Add it to the methods table.
- [x] **Step 2:** Ask Eshin whether he wants an `unslop` pass on the new docstrings, release notes and quickstart text.
- [x] **Step 3:** Run `pixi run docs-execute`, then `pixi run docs-build`. Expected: no errors. Check `git diff --stat docs`: cells ending in `.fit()` now show the model; investigate any other changed number.
- [x] **Step 4:** Run `pixi run tests-all`. Expected: PASS.

**STOP: Phase 5 review.** Suggested commit: `Docs: explore() and emtrends(); re-run notebooks`. Also ask here whether to commit his existing edits to 07 and 08 in the class repo on their own first, so Phase 6's diff shows only the port.

### Task 8b: column names that clash with marginaleffects

**Files:**
- Modify: `pymer4/tidystats/marginaleffects.py`, `pymer4/explore.py`, `pymer4/models/base.py` (`.explore()` docstring)
- Test: `pymer4/tests/test_explore.py`

marginaleffects refuses data with columns named `group`, `term`, `contrast`, `estimate`, `by`, `statistic`, `std.error`, `conf.low`, `conf.high`, `p.value`, `p.value.nonsup` or `p.value.noninf`. It checks every column stored with the model, used or not.

| Column | `.explore()` |
|---|---|
| in the data, not in the formula | works |
| in the formula, random effects included | `how="ame"` raises an error that names the column and `how="mem"`; `how="mem"` works |

A predictor named `model` raises the same error for its means or conditions. Creating and fitting a model shows no message. `.emmeans()`, `.emtrends()` and `.empredict()` work with every name (236 comparisons), so they show none either.

**Interfaces:**
- `tidystats.avg_predictions()` and `avg_slopes()` keep their arguments and results.
- Produces: `_with_used_columns(model)` in `tidystats/marginaleffects.py`: the R model with only its formula's columns as its data, set with marginaleffects' `set_modeldata()`. Both wrappers call it first. `.r_model` and `.data` do not change.
- `explore_ame()` raises the error before calling marginaleffects. R's `all.vars()` lists the formula's columns.

- [ ] **Step 1: Write the two failing tests.**

| Test | Compared with |
|---|---|
| `test_explore_ame_unused_reserved_name`: a `glm` whose data has an unused `group` column, `"sex"` | R's `avg_predictions()` on the data without that column |
| `test_explore_ame_reserved_name_in_formula`: `.explore("age")` on a `glm` with `group` in the formula | `ValueError` naming `'group'` and `how="mem"` |

- [ ] **Step 2:** Run `pixi run pytest pymer4/tests/test_explore.py -k reserved_name`. Expected: both fail with R's "forbidden" error.
- [ ] **Step 3:** Add `_with_used_columns()`.
- [ ] **Step 4:** Raise the error, with this text:

  > Average marginal effects are not available when the formula uses a column named 'group', a name R's marginaleffects reserves. Use how="mem", or rename the column and fit the model again
- [ ] **Step 5:** Update the sentence on names in the `.explore()` docstring.
- [ ] **Step 6:** Compare `.explore(how="ame")` with and without unused reserved columns, on all four model classes, with missing rows, weights, an offset and `y ~ .`. Expected: identical tables.
- [ ] **Step 7:** Run `pixi run tests-all`, `pixi run docs-execute` and `pixi run docs-build`. Expected: PASS, with no notebook output changed.

**STOP: Task 8b review.** Suggested commit: `explore(): ignore unused columns with names marginaleffects reserves; clear error when a formula uses one`

### Task 8c: `weights` for averaging over other factors

**Files:**
- Modify: `pymer4/models/base.py`, `pymer4/models/lmer.py`, `pymer4/explore.py`, `docs/pages/new.md`
- Test: `pymer4/tests/test_lm.py`, `pymer4/tests/test_explore.py`

emmeans' `weights` sets how levels of the other factors are averaged: `"equal"` (its default), `"proportional"` to how common each level is, or `"cells"`, how common it is within each group. It already reaches R through `**kwargs`; this names it and adds it to `.explore()`. Checked against R: 610 calls to `.emmeans()`, `.emtrends()` and `.explore(how="mem")` on five models, with contrasts, `at`, `factor()` terms and model weights.

**Interfaces:**
- `.emmeans(..., infer=None, weights="equal", **kwargs)` and `.emtrends(..., infer=None, weights="equal", **kwargs)`, in `base.py` and `lmer.py`. The new argument is last, so positional calls keep working. The value goes to R unchanged, so emmeans' other options work too.
- `.explore(formula, how="auto", type="response", p_adjust="auto", weights="auto")`. With `"mem"`, `"auto"` is `"equal"`; `"equal"`, `"proportional"` and `"cells"` go to emmeans; anything else raises `ValueError`. With `"ame"`, anything but `"auto"` raises `ValueError` naming `how="mem"`: each row keeps its own values of the other predictors, so there are no levels to average.
- `.empredict()` has no `weights`: it gives one row per level and never averages.

- [ ] **Step 1: Write the failing tests.**

| Test | R call |
|---|---|
| `test_emmeans_weights` in `test_lm.py` (`mpg ~ wt * cyl + am`, `cyl` and `am` as text): `.emmeans("am", weights="cells")` and `.emtrends("wt", weights="proportional")` | `emmeans(m, "am", weights = "cells")`; `emtrends(m, ~1, var = "wt", weights = "proportional")` |
| `test_explore_weights` in `test_explore.py` (same model): `"am"` with `weights="proportional"`; then `how="ame"` with `weights="proportional"` raises `ValueError` | `emmeans(m, "am", weights = "proportional")` |

- [ ] **Step 2:** Run both. Expected: `test_explore_weights` fails with an unexpected keyword argument. `test_emmeans_weights` passes already, because R gets `weights` through `**kwargs`; it guards the new named argument.
- [ ] **Step 3:** Add the arguments. `explore_mem()` gets `weights` and passes it on.
- [ ] **Step 4:** Docstrings.
  - `.emmeans()`, `.emtrends()`: `weights` (str): how levels of the other factors are averaged. `'equal'` counts every level the same; `'proportional'` counts each by how common it is in the data; `'cells'` by how common it is within each group, which lets differences in the groups' makeup back into the comparison. A model's `weights` count toward how common a level is. Default `'equal'`. See the Weights section of `emmeans::emmeans()` (link) for other options.
  - `.emmeans()`, `.emtrends()`, `.empredict()`: continuous predictors are held at their plain means, whatever the weights.
  - `.explore()`: the same `weights` text for `"mem"`, and this paragraph: "**Model weights.** A model's `weights` affect its fit, but with `"ame"` every row still counts equally in the averages. With survey weights, the estimates describe the people in the data, not the population."
- [ ] **Step 5:** Add a line to the release notes.
- [ ] **Step 6:** Repeat the 610 comparisons with the new arguments. Run `pixi run tests-all` and `pixi run docs-build`. Expected: PASS.

Weighted average marginal effects (marginaleffects' `wts`) go in the gaps report.

**STOP: Task 8c review.** Suggested commit: `emmeans(), emtrends() and explore(): weights for averaging over other factors`

### Task 8d: fixes from the review of Tasks 6-8c

A fresh review of `fcafcdb..f895e79` found wrong numbers with no error, two regressions, and gaps in docs and tests. Each fix below was checked in R while planning. Work stops after this task for Eshin's review. Phase 6 starts only when he says so.

**Files:**
- Modify: `pymer4/explore.py`, `pymer4/tidystats/emmeans_lib.py`, `pymer4/tidystats/marginaleffects.py` (docstrings), `pymer4/models/base.py`, `pymer4/models/lmer.py` (docstrings), `CLAUDE.md`, `pymer4/tests/test_explore.py:183` (comment)
- Test: `pymer4/tests/test_explore.py`, `pymer4/tests/test_lm.py`, `pymer4/tests/test_lmer.py`

**Interfaces:** no signature changes. `RESERVED_NAMES` in `explore.py` grows; `_split_at()` and `_keep_levels()` keep their signatures and return types.

#### 8d.1: names that make marginaleffects silently wrong (review C1)

marginaleffects 1.0.0 returns wrong AMEs, with no error, when the formula uses these columns. Direct R calls give the same wrong numbers.

| Column | What goes wrong |
|---|---|
| `type` | every average slope, e.g. `glm("vs ~ wt + hp + type")` gives 0.271 for `wt`, not 0.206 |
| a name starting with `contrast` | the average slope splits into one row per level |
| `model`, `unique`, `idx`, `DT1`, `rowid_dedup` | means, contrasts and conditions of that column |

One rule: `.explore()` with AME raises the existing error when the formula uses any of the 12 refused names, `type`, `model`, `unique`, `idx`, `DT1`, `rowid_dedup`, or a name starting with `contrast`. `model` moves from "means or conditions of it" to "used anywhere", so there is one rule to explain. The cost: a few correct answers, such as the slope of `x` in `y ~ x + model`, now need `how="mem"`. The error text stays as in Task 8b and names the columns found.

- [ ] **Step 1:** Parametrize `test_explore_ame_reserved_name_in_formula` over `group`, `type` and `contrast_level` (rename `sex`, call `.explore("age")`). Change `test_explore_ame_predictor_named_model` to call `.explore("wt")`, the slope of another predictor. Both expect `ValueError` matching the name and `how="mem"`.
- [ ] **Step 2:** Run `pixi run pytest pymer4/tests/test_explore.py -k "reserved_name or named_model"`. Expected: `type`, `contrast_level` and `model` cases fail with no error raised; `group` passes.
- [ ] **Step 3:** In `explore_ame()`, check `all.vars()` of the formula against the longer `RESERVED_NAMES` and `name.startswith("contrast")`; drop the separate `model` check.
- [ ] **Step 4:** Run the Step 2 command. Expected: PASS.
- [ ] **Step 5:** Docs, and the reserved-name text in the spec. The `.explore()` docstring lists the names in one sentence. `tidystats.avg_predictions()` and `avg_slopes()` docstrings say marginaleffects gives wrong results when the formula uses them (these wrappers return R's answer). Replace the `model` bullet in `CLAUDE.md`'s exceptions with: "`explore(how="ame")` raises an error when the formula uses a column whose name marginaleffects reserves or mistakes for its own (`group`, `type`, `model`, names starting with `contrast`, ...): marginaleffects refuses some and returns wrong numbers for the others."

#### 8d.2: `at=` with a space in a factor's name (review I1, a regression from Task 5 fixes)

`_split_at()` parses every factor column name of the model frame as R code, so a declared factor or Enum named `my col` fails with "unexpected symbol". Fix: skip names in `all.vars(formula(model))`; they are plain columns, and only calls such as `factor(cyl)` need parsing.

- [ ] **Step 1:** New `test_emmeans_at_factor_with_space` in `test_lm.py`: `lm("mpg ~ wt + factor(cyl) + \`my col\`")` with `my col` = `gear` as text and declared with `.set_factors("my col")`; `.emmeans("my col", at={"cyl": [8, 4]})` against R `emmeans(m, "my col", at = list(cyl = c("8", "4")))` on `lm(mpg ~ wt + cyl + \`my col\`)` with `cyl` a factor column (the comparison Task 5 uses for `factor()` terms).
- [ ] **Step 2:** Run it. Expected: FAIL, "unexpected symbol".
- [ ] **Step 3:** Fix `_split_at()`.
- [ ] **Step 4:** Run it. Expected: PASS.

#### 8d.3: emmeans options lost when `at=` names a `factor()` term (review I2, and `counterfactuals=`)

The full-grid path (Task 5) builds the grid itself, so three emmeans options no longer reach R the way R uses them. Checked in R on `mpg ~ wt*factor(cyl) + hp + factor(gear)`, `at={"cyl": [8, 4]}`, against the same call with `cyl` a factor column:

| Option | pymer4 now | R | Fix |
|---|---|---|---|
| `.emtrends(..., max.degree=2)` | one averaged slope per level | a linear and a quadratic slope per level | add `"degree"` to `by` when the grid has a `degree` variable |
| `.emmeans(..., nuisance="gear", weights="proportional")` | 19.41, 19.25 | 19.17, 19.01 | pass `wt.nuis=weights` to `ref_grid()` |
| `.emmeans(..., counterfactuals="cyl")` | 19.17, 19.01 | 18.81, 18.56 | `_keep_levels()` also keeps those levels of `actual_cyl`, as R's `at=` does |

- [ ] **Step 1:** New `test_emmeans_options_at_levels_of_factor_call` in `test_explore.py`, three cases against R with `cyl` a factor column: `emtrends(m, "cyl", var = "wt", at = list(cyl = c("8", "4")), max.degree = 2)` on `mpg ~ poly(wt, 2) * cyl`; `emmeans(m, "cyl", at = ..., nuisance = "gear", weights = "proportional")` and `emmeans(m, "cyl", at = ..., counterfactuals = "cyl")` on `mpg ~ wt * cyl + hp + gear`.
- [ ] **Step 2:** Run it. Expected: three failures with the numbers above.
- [ ] **Step 3:** The three fixes in `emmeans_lib.py`.
- [ ] **Step 4:** Run it. Expected: PASS.

#### 8d.4: unknown levels in `at=`

With `at={"cyl": [4, 5]}` on `factor(cyl)`, pymer4 dropped the 5 without a word, and `at={"cyl": [5]}` gave an empty table or an unclear error. R raises "factor cyl has new levels 5" for `at=` on a factor column, so `_keep_levels()` raises a `ValueError` with R's message.

- [ ] **Step 1:** New `test_at_unknown_level_of_factor_call` in `test_explore.py`: `.emmeans("cyl", at={"cyl": [4, 5]})` and `.emtrends("wt", by="cyl", at={"cyl": [5]})` raise `ValueError` matching "factor cyl has new level".
- [ ] **Step 2:** Run it. Expected: FAIL, no error raised.
- [ ] **Step 3:** Raise in `_keep_levels()` for levels the grid does not have.
- [ ] **Step 4:** Run it. Expected: PASS.

#### 8d.5: docs and test gaps (review M1, M2, M3, M6)

- [ ] **Step 1 (M1):** `.emmeans()` docstring: with nested factors, `factor(cyl)` in the formula and a declared `cyl` can give different means at `at={"cyl": [8]}`, because R finds the nesting only in the second. Same note beside the `at=` exception in `CLAUDE.md`.
- [ ] **Step 2 (M2):** `weights` docstrings: with `at=` or listed levels, R counts only the rows at the kept levels.
- [ ] **Step 3 (M6):** Fix the comment at `test_explore.py:183`: R's `emtrends(at = list(cyl = c(6, 4)))` labels the slope +494 as `cyl` 6 (checked).
- [ ] **Step 4 (M3), extending existing tests, no new behaviour:**
  - `test_lmer_emmeans_weights` (new, `test_lmer.py`): `lmer.emmeans(..., weights="cells")` against R `emmeans(m, ..., weights = "cells")` with Satterthwaite df; `lmer` has its own `.emmeans()`.
  - `test_explore_ame_skips_rows_without_weights`: add `"hp ~ gear_f"` against `avg_slopes(m, variables = "hp", by = "gear_f")`, which goes through `datagrid(newdata=)`.
  - `test_slopes_at_levels_of_factor_call`: add a case with text levels in a non-alphabetical order, `at={"cyl": ["8", "4"]}` on a text `cyl` column, against R's rows in that order.
- [ ] **Step 5:** Run the new and extended tests, each once with its fix reverted. Expected: each fails without its fix and passes with it.

#### Left as is (to the gaps report)

- `y ~ . - group` raises the reserved-name error though `group` is excluded (M4).
- Means and conditions of columns named `response`, `df`, `newdata`, `conf_low`, `std_error`, `p_value` fail with R's error (M5).
- `y ~ . + (1|g)` in `.explore()`; tuples or polars Series in `at=`; `at=` on `cut()` terms; quoted levels inside `factor()`. All fail or return empty the same way R or the code before these tasks did.

#### Checks

- [ ] **Step 1:** Rerun the reviewer's comparison scripts in `/private/tmp/claude-501/s/093830827420/scratchpad/review2` and my `check8b.py`, `others.py`, `weights_check2.py`. Expected: every comparison matches R, and the C1, I1 and I2 cases now raise or match.
- [ ] **Step 2:** Check the `glmer` probability table in the `.explore()` docstring against its output (not checked by the reviewer).
- [ ] **Step 3:** `pixi run ok`, `pixi run tests-all`, `pixi run docs-build`. Expected: PASS, no new warnings.

**STOP: Task 8d review.** Suggested commit: `explore() and emmeans: fix review findings (reserved names, at= with spaced names, max.degree, nuisance, counterfactuals)`

---

## Phases 6-9: the notebooks

**Where:** `class-notebooks/w26/201b-w26-wk08-lab-201b-ghct-08-models`, branch `pymer`.

**Every notebook task follows these steps**, using the spec's Conventions, `.explore()` and Prose tables:

1. Port the code, removing each `TODO(pymer4 ...)` comment. Keep Eshin's structure, and leave "Your code here" cells empty. marimo allows one definition of each global name; use `_name` for throwaway variables.
2. Export from the notebook's own folder. Expected: exit code 0 and no `MarimoExceptionRaisedError`.
   ```bash
   pixi run --manifest-path /Users/esh/Documents/pypackages/pymer4/pyproject.toml \
     marimo export html NAME.py -o /private/tmp/claude-501/s/093830827420/scratchpad/NAME.html
   ```
3. Read the exported page. Compare every number and claim in the text with the output beside it, and fix the text. If a claim is wrong as teaching and not just out of date, list it for Eshin.
4. Check each new kind of estimate against a direct R call, and AMEs against brute-force predictions.
5. Run `rg -n "bossanova|TODO\(pymer4|@\[|effect_scale|\.infer\(|designmat|model\(" NAME.py`. Expected: no matches, except in prose about "a model".
6. Add anything pymer4 could not do, or made awkward, to `.superpowers/reports/2026-12-10-teaching-gaps.md` in the pymer4 repo, starting from the spec's list.

### Phase 6

### Task 9: `previous-weeks/07-glm-basics.py`
- [ ] Centering, three ways: the polars column, `scale(Income, scale = FALSE)`, and `center(Income)` in place of `.set_transforms()`. The polars cell currently redefines `credit` and keeps only `.head()`; save to a new name and keep all rows.
- [ ] `m5c` uses `center(Income) * Student`.
- [ ] `.metadata` becomes `m1.diagnostics["nobs"]` beside `credit.height`.
- [ ] `diagnostics["rsquared"]` becomes `["r_squared"]`.
- [ ] Fit before `.design_matrix` and `.vif()`, with a sentence on why they are still read before the estimates.
- [ ] Plot cells: residual panels, design matrix heatmap, VIF bars. Define each helper once per notebook, in plain seaborn, about 10 lines each.
- [ ] Common steps 1-6.

### Task 10: `previous-weeks/08-categorical-coding.py`
- [ ] `treatment(Ethnicity, ref='Caucasian')` becomes `.set_factors({"Ethnicity": ["Caucasian", "African American", "Asian"]})`; the text above it describes setting the first level.
- [ ] `sum(Ethnicity)` and `poly(Ethnicity)` become `.set_contrasts({"Ethnicity": "contr.sum"})` and `"contr.poly"`.
- [ ] Models are fitted where they are created, so later cells have a `.design_matrix`.
- [ ] Common steps 1-6.

**STOP: Phase 6 review.** Commit in the class repo.

### Phase 7

### Task 11: `02-notebook.py`
- [ ] Restore each `.explore()` call from its TODO, without `@`. Results show directly; no `.effects` or `.infer()`.
- [ ] Describe `[ ]` once: values for a slider, a difference for a switch.
- [ ] `sum(Student)` becomes `.set_contrasts()`. Cells discussing SE, t or p show `.result_fit`.
- [ ] Every model is an `lm`, so the default is MEM. Explain R's "Results may be misleading due to involvement in interactions" note the first time it appears.
- [ ] Numbers: species 3871, 3810, 4688; males 619 g heavier; difference of differences -327 g, p = .027; Gentoo minus Adelie slope 10.9 g/mm, p = .12, so not "steeper" as a finding.
- [ ] Common steps 1-6.

### Task 12: `03-notebook.py`
- [ ] Restore each `.explore()` call; `effect_scale=` becomes `type=`. Say that probabilities are the default.
- [ ] Use the default `how`, which is AME here, and keep the text that says so, including the `how="auto"` paragraph. Pass `how=` only where the notebook compares `"ame"` with `"mem"`, and on `m_ols`.
- [ ] Add the by-hand AME cell after `explore("age")`: predict for everyone, add a small amount to `age`, predict again, average the change. It should match -0.0039 on this notebook's 182 rows.
- [ ] "In OLS they're identical" holds for `sex`. Add that it does not hold for the `age` slope here (-0.0038 vs -0.0040), and why.
- [ ] Replace "Income", "Rating" and "being a student" with age, sex and survival.
- [ ] `m_log.exponentiate()` becomes `m_log.summary(exponentiate=True)`.
- [ ] `sex[male-female]` across ages uses the default, which gives the differences in probability its text describes; add the `how="mem"` call beside it for odds ratios. See the spec's "Odds ratios in notebook 03". Add two or three sentences on why AMEs are differences and not odds ratios, with the two-passenger example (0.50/0.10 and 0.90/0.50: both odds ratios 0.11, odds ratio of the averages 0.18).
- [ ] Check every probability interval in the notebook stays between 0 and 1, beside the text showing that OLS predicts above 1.
- [ ] `.plot_explore()` cells: seaborn line plots of `.explore("age[...] ~ sex")` with its interval.
- [ ] Common steps 1-6.

**STOP: Phase 7 review.** Commit in the class repo.

### Phase 8

### Task 13: `01-notebook.py`
- [ ] `.infer(how="boot", seed=0)` becomes `.fit(conf_method="boot", seed=0)`; plot `.result_boots`.
- [ ] Replace the pseudocode and its "not available" cell with a working permutation loop: 1000 shuffles, seeded, p = (number of shuffled |t| at least as large + 1) / 1001. Rewrite the `how=` options list to what pymer4 has.
- [ ] Smallest p-value formula becomes $\frac{1}{1001} = 0.000999$.
- [ ] Residual and VIF plots as in 07.
- [ ] Common steps 1-6.

### Task 14: `04-notebook.py`
- [ ] `.varying_spread` becomes `.varying_spread_corr`.
- [ ] Temperature cell: `m_cake_recipe_nocorr.explore("temperature[175, 185, 195, 205, 215, 225]")`.
- [ ] Rewrite the `compare()` text and the Summary as the spec's "Notebook 04's conclusion": keep the uncorrelated model because the correlated one is singular (one correlation at .99), although its test gives p = .014.
- [ ] The comparison table's `.explore()` row says it describes a typical replicate (random effects at zero), not "population-averaged".
- [ ] Common steps 1-6.

**STOP: Phase 8 review.** Commit in the class repo.

### Phase 9

### Task 15: `05-odds-and-ends.py` and `challenge.py`
- [ ] 05: replace `.infer(how="cv")` with `cross_val_predict()` and `skmer` on numpy arrays, for the full model and each model missing one predictor; `KFold(5, shuffle=True, random_state=42)`. Expected PRE: tv 0.84, radio 0.70, newspaper -0.02. Explain the negative value.
- [ ] challenge: import from `pymer4`; `'skill ~ hand@[bad] + limit'` becomes `"skill ~ hand[bad] + limit"`; section 4's `.infer()` text names `.result_fit`, the intervals in `.explore()`, and `.fit(conf_method="boot")`.
- [ ] Replace links to bossanova's site.
- [ ] Common steps 1-6 for both.

### Task 16: final pass
- [ ] Export all eight notebooks again. Expected: exit code 0 for each.
- [ ] Finish the gaps report: each gap with the notebook that hit it and a suggested fix, most useful for teaching first. Include the student install (`pyproject.toml`, `README.md` still set up `uv` and bossanova) as unresolved before class.

**STOP: Phase 9 review.** Commit the notebooks in the class repo and the report in the pymer4 repo.
