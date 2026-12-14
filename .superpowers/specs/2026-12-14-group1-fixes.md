# Group 1 fixes from the w26 teaching gaps

Bugs and wrong translations found while porting the w26 notebooks (`.superpowers/reports/2026-12-10-teaching-gaps.md`), and the final review of `b55c7ca..b3e8c9c`. None adds or renames anything; Eshin approved each behaviour on 2026-12-14.

## Changes

1. **`interaction=` in `.emmeans()` and `.emtrends()` (and `tidystats.emmeans()`, `emtrends()`).** The second stage is now `contrast(first, interaction, by = "contrast")`: each first-stage contrast is compared across the cells of all `by` predictors, as R's `contrast()` does. Before, it used `by = NULL`, which compared every first-stage contrast with every other (15 rows for `cyl` pairwise by `am`, where R's interaction contrasts give 3). Dict contrasts keep working. With one first-stage contrast, as in tutorial 02, the result is unchanged. Columns are R's: `contrast1` (between `by` cells) and `contrast`. Eshin chose "across all `by` cells" for two or more `by` predictors.
2. **Contrast methods under `how="mem"`.** `.explore("trt_vs_ctrl(cyl)")` and `"del_eff(cyl)"` call R's `trt.vs.ctrl` and `del.eff`, looked up in rpy2's table of R names (`lib_emmeans._rpy2r`), so `mean_chg` keeps its underscore. A method emmeans doesn't have raises the `ValueError` that `how="ame"` raises ("emmeans has no contrast method named ...").
3. **`skmer` accepts a pandas DataFrame as `X`** in sklearn's cross-validation, as it does numpy arrays and polars DataFrames.
4. **`compare()` of mixed models passes `model.names` to lme4's `anova()`**, so R's "failed to find model names, assigning generic names" warning no longer lands in the first model's log. The table is unchanged. No test (it would test an absence).
5. **Docstrings.** `.effects` lists `.explore()` among the methods that write it; `.params` points to `.result_fit` for standard errors and tests; `.explore()` says contrast labels and columns differ between MEM and AME because they are emmeans' and marginaleffects' own.

## Tests

| Test | Compared with |
|---|---|
| `test_emmeans_interaction_contrasts`, by `"am"` and by `["am", "gear"]` on `mpg ~ factor(cyl) * factor(am) + factor(gear)` | `contrast(contrast(emmeans(m, "cyl", by = ...), "pairwise"), "pairwise", by = "contrast")` |
| `test_emtrends_interaction_contrasts`: `wt` slope by `cyl`, pairwise, by `am`, interaction pairwise | `contrast(contrast(emtrends(m, "cyl", var = "wt", by = "am"), "pairwise"), "pairwise", by = "contrast")` |
| `test_explore_mem_contrast_with_underscores`, `trt_vs_ctrl` and `del_eff` | `contrast(emmeans(m, "cyl"), "trt.vs.ctrl")`, `"del.eff"` |
| `test_explore_unknown_contrast_method`, `how="mem"` and `"ame"` | the same `ValueError` |
| `test_skmer_cross_val_pandas` | `cross_val_predict` with pandas `X` equals the numpy result |

## Done when
`pixi run ok` and `pixi run tests-all` pass; tutorial 02 re-run with `pixi run docs-execute` shows the same interaction numbers.
