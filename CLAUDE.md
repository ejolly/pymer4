# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`pymer4` wraps R's modeling stack (`lme4`/`lmerTest`, `stats`, `emmeans`, `marginaleffects`, `broom`/`broom.mixed`, easystats `parameters`/`performance`/`report`/`datawizard`, `mediation`) behind a Python API via `rpy2`. DataFrames are **polars**, not pandas (pandas/pyarrow are only used inside the R↔Python conversion). A working R install with those packages is required for anything to import, so always run code through the pixi environment.

## Design rule: R decides, pymer4 translates

pymer4 is a wrapper. Python turns a request into arguments for an R function and returns R's result as a polars table. It does not compute, correct or withhold statistics.

- **Call R's function.** Statistics come from R functions, never from Python or new R code; see "How we work" for wrapping them.
- **R's behaviour is the behaviour.** Defaults, row order, labels, contrast definitions, missing-data handling and numerical methods are R's. When a nicer behaviour is imaginable, still follow R.
- **Never refuse what R answers.** If R returns a number, return it. If the number can mislead, describe R's behaviour in the docs and surface R's warning; do not raise.
- **Don't rebuild or double-check R.** No Python copies of R computations, and no checks that R's output matches what pymer4 expected.
- **Tests compare with R.** A result is tested against the direct R call, not a hand calculation. Removed code is deleted with its tests; no tests that something is absent.
- **Exceptions are Eshin's, and listed here:**
  - Mixed-model df are always Satterthwaite at any sample size (`lmer.df = "satterthwaite"`, `lmerTest.limit = Inf`). `explore(how="ame")` uses marginaleffects' z tests.
  - Means from `explore(how="ame")` on `glm` and `glmer` have intervals computed on the link scale and converted, as emmeans does, so probabilities stay between 0 and 1. marginaleffects' default is the estimate ± 1.96 SE.
  - `explore(how="ame")` raises an error when the formula uses a column whose name marginaleffects reserves or mistakes for its own (`group`, `type`, `model`, `df`, `rowid`, names starting with `contrast`, ...; `RESERVED_NAMES` in `explore.py`): marginaleffects refuses some, returns wrong numbers for others, and for the rest fails with an error that does not name the column.
  - `at=` levels of a factor made in the formula, e.g. `factor(cyl)`, do not go to `ref_grid(at=)`, which rounds the levels and makes `emtrends()` return wrong slopes. `tidystats.emmeans()`, `emtrends()` and `ref_grid()` make the full grid in R and keep the rows for those levels. R then does not find factors nested within the kept levels, as it does with `at=` on a declared factor, so with nesting the means can differ.
  - `compare()` of mixed models defaults to `refit="auto"`: it compares the REML fits (`anova(refit = FALSE)`) when every model is a REML fit with the same `model.matrix()`, as when comparing random-effect structures, and otherwise lets lme4 refit with ML. R's default is always `refit = TRUE`.
  - lme4's warning "the hat matrix may not make sense for GLMMs", which comes with every `glmer` fit because `broom.mixed::augment()` adds a `.hat` column pymer4 does not use, stays in `r_console` but is not printed (`UNPRINTED_R_MESSAGES` in `models/rconsole.py`).
  - `tidystats.augment()` of a mixed model copies the columns broom.mixed takes from the model's response (`.mu`, `.eta`, `.wtres`, ...) back from `model@resp`: broom.mixed 0.2.9.7 puts them in the wrong rows when another column has a missing value, as `.std.resid` does for `glmer` fits with `.hat` above 1 (broom.mixed issue #15). Its warning, "number of items to replace is not a multiple of replacement length", stays in `r_console` but is not printed. Delete both once pymer4 requires broom.mixed 0.2.10, which fixes it.
  - `tidystats.residual_panels()` runs an R function (`tidystats/residuals.py`) that copies the expressions of `stats:::plot.lm`, `lme4:::plot.merMod` and `lme4:::qqmath.merMod`, because those functions compute the half-normal positions, Q-Q lines and Cook's contours while drawing and no R function returns them. pymer4 adds a 0 line to lme4's residuals-vs-fitted plot.
  - `mediate()` defaults to `boot="auto"`: it bootstraps `lm` and `glm` models and uses quasi-Bayesian intervals when either model is `lmer` or `glmer`, which R cannot bootstrap. R's default is `boot = FALSE`, which `tidystats.mediate()` keeps.
  - `tidystats/mediation.py` calls `mediation::mediate` from the package's namespace, not through `importr()`, which would attach `mediation` and the packages it depends on; `mvtnorm::standardize()` then masks `datawizard::standardize()` in formulas.
  - `tidystats.mediate()` passes R a copy of each mixed model: `as(model, "lmerMod")` for `lmer` fits, with the head of the call set to `lmer` or `glmer`. `mediation::mediate()` identifies models by class and rejects lmerTest's; `print.summary.mediate.mer()`, whose table `mediate_summary()` copies, compares the head of the call with `"lmer"`, and calls made through rpy2 hold the function, not its name. It also raises four of R's refusals as `ValueError`s that say what to change (`R_REFUSALS` in `tidystats/mediation.py`), with R's error as the cause.
  - `tidystats.mediate_summary()` runs an R function that copies the table-building expressions of `mediation:::print.summary.mediate` and `print.summary.mediate.mer`, because they build the table only to print it and `broom::tidy()` leaves out the total effect and the proportion mediated.
  - `skmer` follows scikit-learn's estimator contract, not `glm`'s methods. With a binomial family it is a classifier: `predict()` returns the class whose probability from R is above 0.5, `predict_proba()` returns R's probabilities, `.score()` is accuracy, and `classes_` holds the two values of `y`, sorted, and `predict_proba()`'s columns follow it. `fit()` raises unless the response has two classes, where R would model the first level against the rest, and unless the response is `y` itself or `factor(y)`, where R would fit e.g. `I(y > 1)`. For mixed models `predict()` takes all of the columns the random-effect terms use, or none for fixed-effects-only predictions, and raises when given only some.
  - `.summary(exponentiate=True)` of a `glm` or `glmer` fitted with `conf_method="boot"` takes `exp()` of the stored bootstrap limits in Python (`model._result_fit_odds`): R's bootstrap object is not kept after the fit. `broom::tidy(boot, exponentiate = TRUE)` returns the same numbers for every `conf_type`.
  - For GLMMs with a dispersion parameter (e.g. Gamma), `lmer._handle_rfx` adds a Residual row to `.ranef_var` from `sigma()`, and the statistic `tidystats.bootMer()` bootstraps adds `sigma(model)` so that row gets a bootstrap interval: lme4 2.x leaves the residual SD out of `VarCorr()`, so broom.mixed 0.2.9.7 drops it. Delete both once a broom.mixed release keeps the row.
  - `subset` takes one True or False per row (missing values leave the row out, as R's `NA` does). Anything else raises: R would read numbers as its own 1-based row numbers and would recycle or truncate a mask of the wrong length without a message.

What pymer4 owns is the Python surface: method names, polars conversion and column naming.

## How we work

- **Look in `tidystats` first.** Before writing code, check the R packages already imported in `pymer4/tidystats/` and their R docs for a function, or a combination of functions, that does the job. Composing existing functions beats new code: it stays simple, readable and maintainable.
- **Check R's behaviour in R while designing.** When designing or speccing a change, run the R calls in the pixi environment (`pixi run Rscript -e ...` or `pixi run python`) and base the design on what R returns, not on memory or docs alone.
- **Wrap R functions with `importr`.** A new R function becomes a `tidystats` wrapper: `importr(...)` at module level, using the cached `importr` from `tidystats/bridge.py` (rpy2's wraps every function in the package on each call), decorated with `@ensure_py_output`/`@ensure_r_input` so inputs and results pass through the bridge's conversions and checks. Write an R code string (`ro.r(...)`, `make_rfunc`) only when no R function exists or code must run inside R, such as a `boot`/`bootMer` statistic, and keep it to glue.
- **Functional core, imperative shell.** `tidystats` functions do the work. Model methods call them, store results and handle state (see `docs/development/design.md`). When a method needs something new, add the `tidystats` function first so it also works on plain R models and the library stays composable.
- **Docstrings link to R.** When a function wraps or calls an R function, its docstring links that function's reference page in RST: ``` `emmeans::emmeans() <https://...>`_ ```.
- **Ask before changing the API.** Get Eshin's approval before adding, renaming or removing anything, or changing a signature, default, return value or attribute. This covers model classes and `tidystats` functions, public or underscore-prefixed. Propose the change and the reason; don't implement it first.
- **Minimal tests, agreed first.** Before writing tests, list each planned test (its name and the R call it compares against) and wait for approval. One test per behaviour. No tests of R's own behaviour, of conversions the bridge already covers, or of absence.

## Commands

Pixi manages both Python and R (conda-forge) dependencies; everything is configured in `pyproject.toml` (there is no `pixi.toml`). `pixi install` sets up the env in `.pixi/`.

```bash
pixi run ok              # gate: lint + tests; run before calling work done
pixi run lint            # ruff check (CI runs this)
pixi run lint-fix        # ruff check --fix && ruff format
pixi run tests           # pytest pymer4/tests/, skipping tests marked slow (bootstrap, profile)
pixi run tests-all       # full suite, slow tests included (CI runs this)
pixi run test <pattern>  # pytest pymer4/tests -k '<pattern>'
pixi run tests-failed    # rerun last failures
pixi run test-install    # sanity check: R home, required R libs, one lm fit
pixi run docs-build      # jupyter-book build docs/ (notebooks are rendered, not executed)
pixi run docs-execute    # re-run the docs notebooks in place and save their outputs
pixi run build-pip       # sdist + wheel into dist/
pixi run build           # conda-build ./conda
```

Single file/test: `pixi run pytest pymer4/tests/test_lmer.py::test_name`. Ad-hoc scripts: `pixi run python ...`.

CI (`.github/workflows/pixi.yml`) runs lint → test-install → tests-all → docs-build → pip/conda builds on pushes/PRs to `main`. The docs build does not execute notebooks (`execute_notebooks: 'off'` in `docs/_config.yml`); it renders their saved outputs, so notebooks must be re-run (`pixi run docs-execute`) when the API they use changes.

The docs' theme options (GitHub and issues buttons, repository URL and branch, search text, contents depth) live in `docs/_config.yml` under `sphinx: config: html_theme_options`. Jupyter Book replaces, rather than merges, the options it builds from `html:` and `repository:`, so set them there; keep the repository URL and branch in step with `repository:`.

Add dependencies with `pixi add <pkg>` (conda-forge, incl. `r-*` packages) or `pixi add --feature dev <pkg>`. The conda recipe (`conda/meta.yaml`) reads its runtime requirements from `[tool.pixi.dependencies]`, so version bounds there also constrain what users get from conda. Required R packages are also listed in `pymer4/config.py:check_rlibs`.

## Architecture

"Functional core, imperative shell" (see `docs/development/design.md`):

- **`pymer4/tidystats/bridge.py`** — the core. `@ensure_r_input` converts Python args (polars DataFrames, lists, numpy arrays, dicts, `None`, pymer4 model objects → their `.r_model`) to R types; `@ensure_py_output` converts R results back (FloatVector → numpy, StrVector → list, data.frame/tibble → polars, with factors as `pl.Enum` holding R's levels in R's order, list of data.frames → list of polars; R's `NA` is null and `NaN` stays `NaN`). R column names with `.` become `_`, except a leading `.`, which is kept (`.std.resid` → `.std_resid`). Columns named after model terms (`model_matrix()`, `coef()`, `ranef()`) keep R's names, e.g. `hand.L`.
- **`pymer4/tidystats/*.py`** — thin wrappers, one module per R library (`stats`, `lmerTest`, `broom`, `emmeans_lib`, `easystats`, `tibble`, ...). Each does `importr(...)` (the cached one in `bridge.py`) at module level and decorates functions with the bridge decorators. `multimodel.py` holds functions whose R behavior differs by model type (`predict`, `coef`, `simulate`, `confint`, `boot`). `tables.py` builds `great_tables` summary outputs; `plutils.py` holds polars helpers (factors, `expand_grid`).
- **`pymer4/models/`** — the user-facing stateful classes. `base.model` implements nearly everything; `lm` and `lmer` extend it (bootstrapping; `lmer` adds random effects), `glm` extends `lm` and `glmer` extends `lmer` (family/link, exponentiation, response-scale predictions). `skmer` is a scikit-learn estimator wrapper that builds a formula-based pymer4 model under the hood. `pymer4/compare.py:compare` does model comparison via R `anova`; `pymer4/mediate.py:mediate` does mediation analysis via R `mediation::mediate`.
- Pass R argument names that contain dots with the dots (`**{"re.form": ...}`, `lmer.df`, `lmerTest.limit`): rpy2 translates `re_form` to `re.form` only for an R function's named formals, not for arguments that travel through `...`, which R then silently ignores.
- **`pymer4/plots.py`** — drawing functions that take polars tables and return seaborn `FacetGrid`s, all built by `_grid()`, which sends `FacetGrid` keyword arguments to the grid and the rest to the drawing call, and applies the shared styles (`GRID_DEFAULTS`, `COLOR`, `INTERVAL_KWS`, `REF_KWS`, ...). It sets no theme. Model `plot_*()` methods fetch a table and call them; they draw only numbers R computed.
- `pymer4/rfuncs.py:make_rfunc` turns an R code string into a Python-callable with input conversion; `expressions.py` provides polars expressions (`center`, `zscore`, `logit2prob`, ...).

### Model lifecycle

`model.fit()` runs, in order: `_initialize()` (set declared levels and codings on R's copy of the data, then build the R model object with weights/family via the class's `_r_func`) → `_get_params()` (`tidystats.fixed_effects()`: `broom::tidy` / `broom.mixed::tidy`; Satterthwaite df for `lmer`) → `_get_fits_resids()` (`augment`, `.fitted` included). `.result_fit_stats`/`.diagnostics` (`glance` + `model_performance`) and `.design_matrix` (`tidystats.design_matrix()` of the formula and data, available before fitting) are computed on first read and cleared by `.fit()`, the factor/contrast setters and assigning `.data`, which also clear `.result_boots`, `.result_boots_summary` and `.result_emmeans`. Results land on `result_fit`, `result_fit_stats`, `result_anova`, `result_emmeans`, `result_boots`, etc., and augmented columns are appended to `.data` with R's leading dot (`.fitted`, `.resid`, ...), so they never overwrite data columns; `.data` otherwise stays the user's data. Methods guarded by `@requires_fit` / `@requires_result(...)` error before fitting. New model types should subclass an existing model and override `fit()` calling `super().fit(...)`.

Calls in a formula (`factor()`, `C()`, `scale()`, ...) are R's: pymer4 sends the formula as written and never parses or rewrites it. Factor levels and codings are model state (`set_factors`, `set_contrasts`, stored in `_factors` and `_contrasts` as plain Python values); setting them marks the model as unfitted. `tidystats/declarations.py` applies them to R's copy of the data at each fit (`declare_columns`; human-readable contrasts are converted by `bridge.con2R`), so every term that uses the column shares them. It also raises if a formula call discards them (`check_declarations_kept`) and gives new data the training levels (`prepare_new_data`). There are no transform methods (`set_transforms()` only raises an error naming the replacements). Transforms go in the formula: `center()`, `standardize()`, `normalize()` and `rescale()` come from R's `datawizard`, which `importr()` attaches in `tidystats/easystats.py`, and R applies their training values to new data, so methods take raw values. Ranks and within-group centering need a polars column made with `pymer4.expressions`, because R recomputes them on new data. R also recomputes a transform inside another call, e.g. `I(center(x)^2)`.

R console output and warnings are captured into `model.r_console` by overriding `rpy2` callbacks (view with `show_logs()`). The callbacks are global, so every method that calls R points them at its own model first: methods decorated with `@enable_logging` accept `verbose=True`, clear the log and print it; other methods (`predict`, `simulate`) call `_route_r_output()`, which keeps the log and prints nothing. A new method that calls R needs one of the two.

`io.save_model`/`load_model` write a `.joblib` for the Python object plus a sibling `.rds` for `r_model`.

## Conventions

- Everything a user reads on a model (`.result_fit`, `.params`, `.r_model`, `.fitted`, ...) is a read-only property with a docstring, backed by a private attribute of the same name with a leading underscore, which methods assign. Only `.data` has a setter; `.r_console` stays a plain list. A new public attribute is added the same way, and to `model._SAVED_NAMES` only if earlier versions saved it under the public name.
- Google-style docstrings; API docs are generated from them (`docs/api/*.md` via `eval-rst` blocks, nav in `docs/_toc.yml`).
- Ruff ignores `E501`, `E731`, `E741`, `W292`; notebooks are excluded from linting.
- Test fixtures in `pymer4/tests/conftest.py` load bundled datasets from `pymer4/resources/` via `load_dataset(name)`.
- Version lives in `pymer4/version.py`.
