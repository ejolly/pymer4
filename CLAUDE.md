# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`pymer4` wraps R's modeling stack (`lme4`/`lmerTest`, `stats`, `emmeans`, `broom`/`broom.mixed`, easystats `parameters`/`performance`/`report`) behind a Python API via `rpy2`. DataFrames are **polars**, not pandas (pandas/pyarrow are only used inside the R↔Python conversion).

Users install either with pip/uv, where pymer4 downloads its own private R from conda-forge on first import, or with conda/pixi, where R lives in the environment. Development uses the pixi environment, so always run code through it.

## Commands

Pixi manages both Python and R (conda-forge) dependencies; everything is configured in `pyproject.toml` (there is no `pixi.toml`). `pixi install` sets up the env in `.pixi/`.

```bash
pixi run ok              # gate: lint + tests; run before calling work done
pixi run lint            # ruff check (CI runs this)
pixi run lint-fix        # ruff check --fix && ruff format
pixi run tests           # full suite: pytest pymer4/tests/
pixi run test <pattern>  # pytest pymer4/tests -k '<pattern>'
pixi run tests-failed    # rerun last failures
pixi run test-install    # sanity check: R home, required R libs, one lm fit
pixi run docs-build      # jupyter-book build docs/ (notebooks are not executed)
pixi run r-lock          # re-solve pymer4/resources/r-lock.yml; run after changing any r-* or rpy2 bound
pixi run build-pip       # sdist + wheel into dist/
pixi run build           # conda-build ./conda
```

Single file/test: `pixi run pytest pymer4/tests/test_lmer.py::test_name`. Ad-hoc scripts: `pixi run python ...`.

CI has two workflows on pushes/PRs to `main`. `.github/workflows/pixi.yml` runs lint → test-install → tests → docs-build → pip/conda builds in the pixi environment. `.github/workflows/pip-install.yml` (also on pushes to `pip-install`) runs `.github/ci/pip_install_check.sh`, which installs the built wheel into a plain virtual environment, lets pymer4 download its R, and runs the test suite plus marimo checks; the script also runs locally. Each platform (linux-64, linux-aarch64, an older linux-64, osx-arm64) runs twice: with no R on the machine, and with an existing R that `.github/ci/preexisting_r.sh` gives a personal library (holding a broken `lme4`), `~/.Rprofile` and `~/.Renviron`, then verifies afterwards that none of it was used or changed. Two more jobs cover pip-installing into the system Python beside apt's R (the Debian/Ubuntu/Colab layout) and, non-blocking, the oldest supported Linux (glibc 2.28). The docs build does not execute the tutorial notebooks (`execute_notebooks: 'off'` in `docs/_config.yml`), so API changes that break them are not caught by CI.

Tests that download a real R (~400 MB) are marked `provision` and skipped unless `PYMER4_TEST_PROVISION=1`; the pip workflow sets it. `pixi run tests` never downloads R.

Add dependencies with `pixi add <pkg>` (conda-forge, incl. `r-*` packages) or `pixi add --feature dev <pkg>`. The conda recipe (`conda/meta.yaml`) reads its runtime requirements from `[tool.pixi.dependencies]`, so version bounds there also constrain what users get from conda. Required R packages are also listed in `pymer4/config.py:check_rlibs`.

## Architecture

"Functional core, imperative shell" (see `docs/development/design.md`):

- **`pymer4/tidystats/bridge.py`** — the core. `@ensure_r_input` converts Python args (polars DataFrames, lists, numpy arrays, dicts, `None`, pymer4 model objects → their `.r_model`) to R types; `@ensure_py_output` converts R results back (FloatVector → numpy, StrVector → list, data.frame/tibble → polars, list of data.frames → list of polars). R column names with `.` become `_`.
- **`pymer4/tidystats/*.py`** — thin wrappers, one module per R library (`stats`, `lmerTest`, `broom`, `emmeans_lib`, `easystats`, `tibble`, ...). Each does `importr(...)` at module level and decorates functions with the bridge decorators. `multimodel.py` holds functions whose R behavior differs by model type (`predict`, `coef`, `simulate`, `confint`, `boot`). `tables.py` builds `great_tables` summary outputs; `plutils.py` holds polars helpers (factors, `expand_grid`).
- **`pymer4/models/`** — the user-facing stateful classes. `base.model` implements nearly everything; `lm` and `lmer` extend it (bootstrapping; `lmer` adds random effects), `glm` extends `lm` and `glmer` extends `lmer` (family/link, exponentiation, response-scale predictions). `skmer` is a scikit-learn estimator wrapper that builds a formula-based pymer4 model under the hood. `models/__init__.py:compare` does model comparison via R `anova`.
- **`pymer4/r_env.py`** and **`pymer4/r_startup.py`** — which R pymer4 uses and how it starts. `pymer4/__init__.py` calls `r_startup.start_r()` before anything else imports `rpy2`. `r_env.ensure_r()` returns the environment's own R (inside `sys.prefix`) or, for pip installs, a "managed" R installed with `py-rattler` from the exact builds in `pymer4/resources/r-lock.yml` into a per-user cache. pip installs do not depend on PyPI's `rpy2` (it has no Linux wheel and its source build needs, and runs, an R on the `PATH`); the lock includes conda-forge's `rpy2`, whose Python files `r_env._expose_rpy2()` copies to `<managed R>/pymer4-rpy2/` and `start_r()` puts on `sys.path`, used in ABI mode. `start_r()` then removes every environment variable and startup file through which a user's own R setup could leak in, starts R, and verifies it runs only from that R. pymer4 never uses an `R_HOME` or `R` from the shell. `r_env` must not import `rpy2`.
- `pymer4/rfuncs.py:make_rfunc` turns an R code string into a Python-callable with input conversion; `expressions.py` provides polars expressions (`center`, `zscore`, `logit2prob`, ...).

### Model lifecycle

`model.fit()` runs, in order: `_initialize()` (build R model object with contrasts/weights/family via the class's `_r_func`) → `_get_design()` → `_get_params()` (`parameters::model_parameters`; Satterthwaite df for `lmer`) → `_get_fit_stats()` (`glance`) → `_get_fits_resids()` (`augment`, fitted values from `.predict()`). Results land on `result_fit`, `result_fit_stats`, `result_anova`, `result_emmeans`, `result_boots`, etc., and augmented columns are appended to `.data` (original columns kept in `_data_cols`). Methods guarded by `@requires_fit` / `@requires_result(...)` error before fitting. New model types should subclass an existing model and override `fit()` calling `super().fit(...)`.

Factors, contrasts, and transforms are model state set before fitting (`set_factors`, `set_contrasts`, `set_transforms`); human-readable contrasts are converted for R by `bridge.con2R`.

R console output and warnings are captured into `model.r_console` by overriding `rpy2` callbacks in `model.__init__` (view with `show_logs()`); methods decorated with `@enable_logging` accept `verbose=True`. Note the callbacks are global, so the most recently constructed model receives R output.

`io.save_model`/`load_model` write a `.joblib` for the Python object plus a sibling `.rds` for `r_model`.

## Conventions

- Google-style docstrings; API docs are generated from them (`docs/api/*.md` via `eval-rst` blocks, nav in `docs/_toc.yml`).
- Ruff ignores `E501`, `E731`, `E741`, `W292`; notebooks are excluded from linting.
- Test fixtures in `pymer4/tests/conftest.py` load bundled datasets from `pymer4/resources/` via `load_dataset(name)`.
- Version lives in `pymer4/version.py`.
