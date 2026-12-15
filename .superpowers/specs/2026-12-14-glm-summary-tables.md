# Summary tables for glm, glmer and lmer

Three changes to the `great_tables` summaries in `pymer4/tidystats/tables.py`, approved by Eshin on 2026-12-14 after reviewing the `glm` and `glmer` output.

## Changes

1. **No "Residual error" line for families without a dispersion parameter.** lme4 reports sigma = 1 for `binomial` and `poisson` `glmer` models, so the line means nothing there. `summary_glmm_table` leaves it out for those two families and keeps it for the others, e.g. `Gamma` (0.123 for `mpg ~ wt + (1|cyl)`). This is the same rule as `has_dispersion` in `lmer._handle_rfx`. The `glm` table already has no such line.
2. **No `df` column when every value is infinite.** R marks z tests with `df = Inf`, e.g. binomial `glm` and `glmer`. `summary_glm_table` and `summary_glmm_table` leave the column out when all of `.result_fit["df"]` is infinite. Finite df stay: `gaussian`/`quasipoisson` `glm` (30), `Gamma` `glmer` (28), and every `lmer` table.
3. **ICC and R² in the `lmer` and `glmer` headers**, from `.diagnostics` (`performance::model_performance()`), as one line after AIC/BIC: `ICC: 0.72 | R² marginal: 0.28 | conditional: 0.80` (sleep, `Reaction ~ Days + (Days|Subject)`). The table shows what R gives:
   - a statistic R leaves out is left out of the line, e.g. no ICC or R² for the poisson `glmer` `carb ~ wt + (1|cyl)`, where the line disappears;
   - a statistic R gives as missing shows as `NA`, e.g. `R² conditional` of a singular fit (`mpg ~ wt + (1|am)`: marginal 0.75, conditional NA).
   Both the default and the bootstrap header get the line.

## Tests

| Test | Compared with |
|---|---|
| `test_mixed_summary_shows_icc_r2`, parametrized: `lmer("Reaction ~ Days + (Days \| Subject)", sleep)` and `glmer("survived ~ sex + (1 \| pclass)", titanic, family="binomial")` with `pclass` a factor. The header (`summary()._heading.subtitle.text`) contains the ICC and both R² rounded to `decimals` | `performance::model_performance(m)` in R: `ICC`, `R2_marginal`, `R2_conditional` |

Changes 1 and 2 remove what a table shows, so by the project's no-absence-tests rule they get no new test. The existing `isinstance(model.summary(), GT)` tests in `test_glm.py`, `test_glmer.py` and `test_lmer.py` still render each table.

## Done when
`pixi run ok` and `pixi run tests-all` pass; the docs notebooks that show these summaries (quickstart, `03_lmms`, `04_glmms`) are re-run with `pixi run docs-execute`; `docs/pages/new.md` has one line for the three changes.
