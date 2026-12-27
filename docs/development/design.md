# Design & Tooling

:::{admonition} Note
:class: note
This page walks-through design and development details that you don't *really* need to know about if you're [just interested in making a quick contribution](./contributing.md)
:::

## Library Architecture

Version `0.9.0` involved a major-rewrite of the `pymer4` internals to follow a more "functional-core, imperative shell" pattern. The heart of the library is really `pymer4.tidystats.bridge` which defines a series of functions and decorators used throughout the library to predictably convert between R and Python types. These are used to bring-in functionality from a variety [R libraries](../api/tidystats.md) under the broader `pymer4.tidystats` module. 

Sitting on-top of this "functional core" is the `pymer4.models` module which  serves as the "imperative shell" that defines the 4 core classes intended for typical use (`lm`, `glm`, `lmer`, `glmer`), plus `skmer` for scikit-learn. These models follow an inheritance diagram that looks like this:

- `pymer4.models.base.model`: base class that implements most of the core functionality shared by all models
- `pymer4.models.lm.lm`: extends the base class with support for bootstrapping
- `pymer4.models.lmer.lmer`: extends the base class with support for bootstrapping and random-effects
- `pymer4.models.glm.glm`: extends `lm` with support for `family` and `link` functions, exponentiated estimates in `.summary(exponentiate=True)` and `.plot_fit(exponentiate=True)`, and predictions on the `'response'` scale by default
- `pymer4.models.glmer.glmer`: extends `lmer` with support for `family` and `link` functions, exponentiated estimates in `.summary(exponentiate=True)` and `.plot_fit(exponentiate=True)`, and predictions on the `'response'` scale by default
- `pymer4.models.skmer.skmer`: a scikit-learn estimator, not a subclass of `model`, that builds and fits one of the classes above from a formula, for use in pipelines, cross-validation and grid searches

## How models are fit

Calling `.fit()` on a model goes through the following sequence of steps with many pass-through key-word arguments going to the underlying R functions in `pymer4.tidystats`:

1. `._initialize()` to create an R-model object from the formula as written and R's copy of the data, with optional weights. Factor levels and contrasts are set on that copy first (see below)
2. `._get_params()` to build `.result_fit` with `tidystats.fixed_effects()` (`broom::tidy()` or `broom.mixed::tidy()`), with Satterthwaite degrees of freedom for `lmer()` models
3. `._get_fits_resids()` to add columns to `.data` using `broom/broom.mixed::augment()`, keeping only those R names with a leading dot (e.g. `'.resid'`); `'.fitted'` is on the link scale for `glm()` and `glmer()` models

`.diagnostics` (`broom/broom.mixed::glance()` and `performance::model_performance()`) and `.design_matrix` are computed when first read, and cleared by `.fit()`, `.set_factors()`, `.unset_factors()`, `.set_contrasts()` and assigning `.data`.

Everything a user reads on a model (`.result_fit`, `.params`, `.r_model`, `.fitted`, ...) is a read-only property with a docstring, backed by a private attribute of the same name with a leading underscore (`._result_fit`, ...) that methods assign. Only `.data` has a setter, and `.r_console`, the log R's output is appended to, stays a plain list. `model._SAVED_NAMES` lists the names earlier versions saved as plain attributes, which `__setstate__` moves to the private ones when a saved model loads.

To create new model classes, it's preferable to inherit from one of the existing models and define a new `.fit()` method that calls `super().fit(*args, **kwargs)` plus extra code.

### How factors and contrasts reach R

`.set_factors()` and `.set_contrasts()` only store what was declared, as plain Python values, and mark the model as unfitted. The functions in `pymer4.tidystats.declarations` pass it to R:

- `declare_columns()` converts `.data` to an R data frame and sets the levels with `factor()`, then the contrasts with `contrasts<-`. `.data` itself doesn't change, and every term that uses a column shares its levels and contrasts, including random effects
- `check_declarations_kept()` raises an error if a call in the formula discards a declaration, e.g. `factor(g)` drops the contrasts set for `g`. R evaluates the call; `pymer4` doesn't parse or rewrite formulas
- `prepare_new_data()` gives new data the levels used in training, for `.predict()` and `.simulate()`
- `factors_in_use()` asks R which levels and contrasts a model uses, for `.show_factors()` and `.show_contrasts()`


## Development Tooling

### Overview

Since version `0.9.0` `pymer4` uses [Pixi](https://prefix.dev/blog/pixi_for_scientists) to simplify package management, development, and testing orchestrated through a single [`pyproject.toml`](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/). While modern tooling like `uv` works for pure Python packages, `pymer4` needs a properly configured and working R installation with several libraries pre-installed. `pixi` allows us to do this by supporting everything that `uv` can do via `pip` *as well as* everything `conda` can do via `conda-forge`.

[Pixi](https://prefix.dev/blog/pixi_for_scientists) is a modern, extremely fast project-management tool that excels at handling Python environments with mixed dependencies from `conda` and `pip`, while building upon Python standards. In other words using Pixi, **the `pyproject.toml` acts as a single source of truth for *all* of pymer4's dependencies**, including both Python and R packages.

Pixi manages projects in a style similar to popular Javascript tools like `npm` rather than traditional Anaconda environments and is powered by extremely fast tooling like Rust, `uv` for `pip` packages, and `mamba` for `conda` packages. Using `pixi install`, Pixi creates 1 or more environments in a hidden `.pixi` folder that are *automatically* used for running a variety of [tasks](https://pixi.sh/latest/features/advanced_tasks/), short commands that can be executed with `pixi run taskName` similar to a `Makefile`. These environments are **completely isolated** just like traditional `conda` environments, but you don't need to manage or switch to them; Pixi handles all that for you based on the configuration in `pyproject.toml` 


### `pyproject.toml`

The various sections of `pyproject.toml` specify:

- `pip` dependencies in `project.dependencies`
- `conda-forge` dependencies in `tool.pixi.dependencies`
- optional development only dependences (`conda-forge`) in `tool.pixi.feature.dev.dependencies`
- the `default` environment and make sure it includes optional dependencies
- various Pixi tasks in `tool.pixi.feature.dev.tasks`

:::{admonition} Note
:class: note
*We hope to replace the last step above with `pixi build` when it [comes out of beta](https://pixi.sh/latest/build/getting_started/) and integrates with `rattler-build`, a replacement for `conda-build`*
:::


### Running pre-configured `pixi` tasks

Installing Pixi is very easy as it has no dependencies and doesn't affect any other Python versions or tools you may already use (e.g. Anaconda). Just copy the following command into your terminal:  

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

Then after cloning the repo just run

```bash
pixi install
```

This will automatically setup all the project dependencies in an isolated environment and make several *task commands* available to help with development You can see all the ones we've setup using `pixi task list` and run one with `pixi run *cmd*`. We've configured several to make it super easy to run tests, build documentation, and build the conda package itself. Running a task will automatically run it in environment for the project without you having to activate or deactivate anything. You can try them out for yourself as you're working with the code base. 

| Pixi Command |  Description |
|--------------|------------------|
| `pixi run ok` | Runs `lint` and `tests`. Use before opening a pull request |
| `pixi run tests` | Runs the test-suite with `pytest`, skipping slow bootstrap and profile tests |
| `pixi run tests-all` | Runs the full test-suite, slow tests included; CI runs this |
| `pixi run lint` | Runs `ruff` to check for errors and formatting issues |
| `pixi run lint-fix` | Runs `ruff` fix errors and formatting issues, rewriting files |
| `pixi run docs-execute` | Re-runs the docs notebooks in place and saves their outputs; `docs-build` only renders saved outputs |
| `pixi run docs-build` | Builds the documentation |
| `pixi run docs-preview` | Open built docs in the browser |
| `pixi run docs-clean` | Removes any built documentation (good for weird caching errors) |


### Additional `pixi` commands

Just like `pip` or `conda` you can use `pixi` to add/remove packages and environments and have this tracked for you in the `pyproject.toml` and `pixi.lock` files

| Pixi Command | Conda/Pip Equivalent | Description |
|--------------|------------------|-------------|
| `pixi install` | `conda create -n env_name` + `conda install ...` | Creates a new environment and installs all dependencies |
| `pixi add package_name` | `conda install package_name` | Adds a `conda-forge` package to the environment |
| `pixi add --feature dev package_name` | `conda install package_name` | Adds a `conda-forge` package to the `dev` environment |
| `pixi add --pypi package_name` | `pip install package_name` | Adds a `pip` package to the environment |
| `pixi add --pypi --feature dev package_name` | `pip install package_name` | Adds a `pip` package to the `dev` environment |
| `pixi remove --pypi package_name` | `pip uninstall package_name` | Removes a `pip` package from the environment |
| `pixi remove package_name` | `conda remove package_name` | Removes a `conda-forge` package from the environment |
| `pixi run task_name` | `conda run -n env_name command` | Runs a command in the project environment |
| `pixi shell` | `conda activate env_name` | Activates the project environment in the current shell |

## Automatic Testing and Deployment

Automated package testing and deployment are handled by a single `pixi.yml` Github Actions (GA) workflow that does the following:

- Setup up Pixi
- Configure an environment and install runtime & development dependencies
- Runs tests using `pixi run tests-all`
- Build and deploys docs using `pixi run docs-build`
- Build and deploys the package to the `pre-release` or `main` labels on the `ejolly` channel at Anaconda.org using `conda-build` and `anaconda-client`

A few other notes about automation & deployment

- Conda packages are exclusively `noarch` builds that should run be cross-compatible for macOS & Linux as long as the minimum required Python version is met (Windows not officially supported)
- The configured GA workflow automatically runs on any commits/PRs against the `main` branch, on published releases, and when started by hand (`workflow_dispatch`). A separate `test-prerelease-install.yml` workflow installs `pymer4` from the `ejolly` channel and runs `test_install()` every Sunday
- Built packages are available on the `ejolly` channel on [Anaconda.org](https://anaconda.org/ejolly/pymer4) under one of the 2 following *labels*
- `main`: built from official Github Release only
- `pre-release`: built from every new commit to the `main` branch on github

:::{admonition} Note
*We hope to have `pymer4` available on the `conda-forge` channel instead of `ejolly` soon!*
:::
