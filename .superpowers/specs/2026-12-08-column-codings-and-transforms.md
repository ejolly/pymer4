---
status: approved
size: medium
---
# Formula calls belong to R; `set_*` methods declare on top of them

## Goal
Formulas mean exactly what they mean in R. `factor()`, `C()`, `relevel()`, `scale()` and any other call in a formula go to R as written, with R's term names, random-effect codings and new-data handling. pymer4 does not parse or rewrite them.

`set_factors()` and `set_contrasts()` are the pymer4 way to declare levels and codings once for every term. They are set on the data column R fits, so every term that uses the column shares them, random effects included, with clean names (`cyl4`).

pymer4 has no transform methods. `center(x)` and `standardize(x)` in the formula are R's [`datawizard`](https://easystats.github.io/datawizard/) functions and keep raw units, as `scale()` does: R stores the training mean and SD and uses them in `predict()`, `emmeans` and `emtrends`. This is the recommended way, because users pass raw values everywhere. Any other transform, such as ranks or centering within groups, is a new column made with polars, e.g. `data.with_columns(x_c=center("x").over("g"))`, and new values are then on that column's scale.

This change also fixes what goes wrong today: `.emmeans()` treats formula factors as continuous, a formula call can silently discard a `set_contrasts()` coding, `.data` is modified, and nulls in numeric columns reach R as `NaN`, which `factor()` makes a level.

Applies to `lm`, `glm`, `lmer`, `glmer`, and `skmer`, which builds them.

Test data: `mtcars`; `sleep` with `g` added as `["a", "b", "c"][Days % 3]` (fixture `sleep_g`); `sleep_missing`.

## Records
The public attributes `m.factors`, `m.contrasts` and `m.transformed` are removed. `show_factors()` and `show_contrasts()` take the place of the first two. `show_factors()` and `show_contrasts()` list the same factors, before or after fitting: every factor that gets a coding, in the fixed effects or on the left of a random-effect bar, declared or not. They appear under R's names (`Student`, `factor(cyl)`) with the levels and coding R uses; a declared coding that R keeps prints as the user gave it. Variables used only for grouping are not listed, because lme4 gives them no coding; nor is the response, or a declared column that the formula uses only inside a call or not at all. R supplies the values each time they are called; nothing is stored. With nothing to show they print `No factors set` and `No contrasts set`.

| Method | What `show_*` prints |
|---|---|
| `set_factors` | a dict, `g` to R's `levels()` of the column (list of strings) |
| `set_contrasts` | a dict, `g` to the string or matrix given (normalised if `normalize=True`) |

`set_factors` declares level order only, and `set_contrasts` a coding only. Levels are applied first, then the coding is built on them.

## Acceptance criteria

Formulas
- [ ] A1. R receives the formula the user wrote, spaces included. `m.formula` and summary tables are unchanged (spaces removed). check: existing tests.
- [ ] A2. Nulls in integer and float columns reach R as `NA`; a float `NaN` stays `NaN`. Every integer column reaches R as numbers, whatever its polars type: as integer if its values fit R's integer type, otherwise as double. The exception is a column with values beyond 2^53, which doubles cannot tell apart: it reaches R as text, so IDs that large keep their groups. check: `test_integer_columns_stay_numeric` (a `UInt32` column and one with values beyond R's range equal R's fit) and `test_null_factor_values_are_dropped`: `lmer("Reaction ~ factor(Days) + (1 | Subject)")` on `sleep_missing` uses 176 rows, has no `NaN` term, and its estimates equal R's fit on data with `Days[is.nan(Days)] <- NA`.

Factors and codings
- [ ] A3. `set_factors`/`set_contrasts` are applied by R (`factor()`, `contrasts<-`) to the data sent to R at each `fit()`; `.data` is not changed. `set_contrasts` accepts any non-numeric column without `set_factors`. A factor without a declared coding gets no explicit coding, so R's default applies. check: `test_contrasts_code_random_effects` (existing) without its `set_factors` call.
- [ ] A4. Level values given to `set_factors` are cast to the column's type first, so `{"IV3": ["0.5", "1.0", "1.5"]}` on a float column matches every row. Data values missing from the given levels raise `ValueError` naming them, as today. check: in `test_methods_equal_formula_calls`, the `IV3` model uses every row.
- [ ] A5. If a formula call on a column would discard what a method declared for it, `fit()` raises `ValueError` naming the column, the call and what is lost. R decides: the call is evaluated on the column and `identical()` compares the declared attribute before and after (`levels()`; `contrasts()` with dimnames removed). Only calls that use that one column and return a factor with the same set of levels, in any order, are compared. A call that returns other levels, such as `factor(cyl == 4 | cyl == 6)` or `factor(g, labels = ...)`, makes a new variable and is left to R (Eshin). check: `test_formula_call_discarding_declaration_raises`: `set_contrasts({"g": "contr.sum"})` raises with `factor(g)` and with `C(g, contr.helmert)`, and fits with `C(g, contr.sum)`; `set_factors({"g": ["c", "a", "b"]})` raises with `relevel(factor(g), ref = "a")` and fits with `factor(g)`.
- [ ] A6. New data for `predict()`, `simulate(newdata=...)`, `empredict()` and `emmeans(at=...)` may give `set_factors`/`set_contrasts` columns as plain values; pymer4 gives them the training levels. A value unseen in training raises R's own error: "new level" for `lm` and `glm`; `lme4` words it less clearly. Other integer columns reach R as the type the training column had there, so IDs keep their labels (check: `test_new_data_keeps_training_type`), and `allow.new.levels` still applies to grouping columns. check: `test_new_data_factor_matches_r`, over `lm`, `glm` and `lmer` models with `set_factors`, equals R's `predict()` on a fit with `factor()` in the formula; `cyl = 5` raises "new level".

Transforms
- [ ] A7. `set_transforms()` raises `ValueError` whatever its arguments, in 0.10.0 only, and names the replacements: `center(x)` or `standardize(x)` in the formula, and a polars column under a new name for anything else. `unset_transforms()`, `show_transforms()`, `m.transformed` and R's `center()` (`tidystats/transforms.py`) are deleted. The polars expressions in `pymer4.expressions` stay. check: one-off calls in the task report.
- [ ] A8. `scale()` in the formula takes raw values in `predict()`, `empredict()` and `emmeans`. check: the rewritten `emmeans` test in `test_lm.py` fits `scale(Income, scale = FALSE) * Student`.

Marginal estimates
- [ ] A11. `.emmeans()` gives means for a column the fitted model uses as a factor, declared or not (strings, booleans, `factor(cyl)` in the formula), and trends otherwise. Trends and `at=` work as before. Formulas where R's `emmeans()` fails, such as those with `C()`, are left to R; `set_factors()`/`set_contrasts()` is the recommended way. check: `test_emmeans_formula_factor_matches_r`: for `mpg ~ wt + factor(cyl)`, `emmeans("cyl")` equals R's `emmeans()`.

Methods and `.data`
- [ ] A12. Signatures of `set_*`, `unset_*`, `show_*`, `predict`, `simulate`, `empredict` and `emmeans` are unchanged, except for the transform methods (A7) and `apply_transforms`, which `emmeans` and `empredict` lose. Calling a method again on a column replaces that method's setting for it and leaves other columns alone. `unset_factors(g)` removes `g`'s levels and coding; with no argument, all of them. Every `set_*`/`unset_*` call sets `m.fitted = False`. `ValueError` naming the column: a column not in the data; `set_contrasts` on a numeric column without `set_factors`. check: `test_methods_equal_formula_calls`: `set_factors` and `set_contrasts` on `mpg ~ wt + cyl` give the same estimates as `mpg ~ wt + C(factor(cyl, levels = c(8, 4, 6)), contr.sum)`; `show_factors()` prints what was declared; `test_show_factors_lists_r_defaults` compares both methods with R's levels and default coding for `Balance ~ Income * Student` and `mpg ~ wt + factor(cyl)`; `set_factors({"nope": [1]})` raises.
- [ ] A13. `.data` stays the user's data: no `_orig` columns, recoded values or changed types. `fit()` adds only dot-prefixed columns, so model-frame columns such as `scale(wt)` are not added. check: `test_data_is_users_data`.
- [ ] A14. A model saved before this change (0.9.x) loads for reading only: its saved results (`.result_fit` and the others), `.data` and `.r_model` are as they were saved, and nothing is reconstructed. `load_model()` sets `fitted = False` and warns that the model has to be created again from the original data to fit it or use its methods; `.fit()` raises `ValueError` saying the same. check: one-off scratch script on models saved by 0.9.0 to 0.9.3 and `0111384`, output reported.

Gate and docs
- [ ] A15. `pixi run ok` and `pixi run tests-all` pass. Tests asserting removed behaviour (`_orig` columns, `set_transforms()`, pymer4's R `center()`) are deleted; tests that only used a transform to set up something else use `scale()` in the formula or a polars column.
- [ ] A16. Docstrings and `docs/pages/new.md` describe the rule "formula calls are R's; `set_*` applies to every term" and every user-visible change above, including the removed attributes. It shows how to replace each `set_transforms()` call. Entries for 0.10.0 that this replaces (`center(x)`, matrix-term columns in `.data`, `.set_contrasts()`) are rewritten, not added to.
- [ ] A18. Importing pymer4 makes `center()`, `standardize()`, `normalize()` and `rescale()` from `datawizard` available in formulas, documented in each model class's docstring, for every model type, with raw values in `predict()`, `empredict()` and `emmeans(at=)`. `datawizard` is a declared dependency. check: `test_datawizard_transforms_take_raw_values`.
- [ ] A17. Tutorial `docs/tutorials/06_factors_contrasts.ipynb`, after `05_simulation` in `docs/_toc.yml` and linked from `02_categorical.ipynb`, teaches levels and codings on `penguins`, methods first and formula calls as the alternative. Other notebooks that used `set_transforms()` use `center()` in the formula. All run without errors with saved outputs.

## Constraints
- R decides, pymer4 translates. R evaluates every factor and coding and supplies every stored training value. No formula parsing in Python, and no formula walker in R: use `substitute()`, `terms()`, `reformulas::subbars()` and `model.frame()`.
- Only plain Python values are stored on the model, never rpy2 objects.
- Tests compare with direct R calls. The tests named here are the approved set.

## Not doing
- Clean names, or codings shared with random effects, for factors declared in a formula. Use `set_factors`/`set_contrasts`.
- Transforms as declarations; within/between decomposition; changes to `skmer`'s string-column detection.

## Decisions
- Two ways to set factors and codings: calls in the formula, and the `set_*` methods (Eshin). `contrasts=` when creating a model raises and points to them; in `lmer` R applied it to the fixed effects only. `emmeans(contrasts=)` and `tidystats.lm(contrasts=)` stay.
- `None` in a `weights` or `offset` list is missing, as a null in a column is (Eshin).
- Formula calls stay with R (Eshin): rewriting `factor(cyl)` to `cyl` merged two different R terms, which changed models or refused formulas R fits. No CLAUDE.md exception is needed.
- Models saved by 0.9.x load for reading only (Eshin). They cannot be rebuilt reliably: 0.9.x overwrote a data column named `fitted`, and 0.9.0 to 0.9.2 did not save `REML` or `offset`.
- The transform methods and pymer4's own R `center()` are removed (Eshin). `datawizard`'s `center()` and `standardize()` in the formula do the same job with R's own handling of new data, and users do not have to remember to transform the values they pass to `empredict()` or `emmeans()` (Eshin), while `set_transforms()` predicted wrongly from raw values without an error.
- `set_transforms()` stays for 0.10.0 as an error naming the replacements (Eshin); the other transform methods go at once.
- `apply_transforms` is removed from `emmeans` and `empredict` (Eshin): they always take values on the scale of the column in the formula.
- Grouped transforms have no method (Eshin): compute the column first, e.g. `data.with_columns(x_c=center("x").over("Subject"))`.
- `show_factors()`/`show_contrasts()` include R's default factors (Eshin).
- `(1 | factor(g))` raises when `g` has a declared coding, although grouping does not use it (Eshin): write `g` instead.
- A discarded declaration raises at `fit()` (Eshin asked for the error; timing is my call): only then are all declarations known.
- `set_factors` levels that miss data values keep raising (my call): R would silently drop those rows. Approved by Eshin.
- `m.factors`, `m.contrasts` and `m.transformed` are removed (Eshin): the `show_*` methods cover the first two.

## Checked in R
With `scale(wt)` or `scale(wt, scale = FALSE)` in the formula, `predict()` (one row included), `empredict()` and `emmeans` trends take raw values and match the untransformed model for `lm`, `glm` and `lmer` with random slopes. Inside another call, as in `I(scale(wt)^2)`, R predicts wrongly on new data. `factor(g)` and `ordered(g)` keep level order but drop the coding; `as.factor(g)` keeps both.
