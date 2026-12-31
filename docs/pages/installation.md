# Installation

:::{admonition} **Do NOT use `uv` or `pip`**
:class: danger
Due to the cross-language nature of `pymer4` installing via `pip/uv` is **not officially supported**.  
Please use `pixi` or `conda` as shown below. We recommend `pixi` as it supports `pip/uv` as well as conda-forge and has [additional features](https://pixi.sh/latest/python/tutorial/) closer to `bun/npm` in Javascript.
:::

:::{admonition} ATTENTION: Windows Users
:class: info, dropdown
*Unfortunately, Windows is not officially supported as package installation can be unreliable. We recommend using the [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install) and setting up a conda install through there. Alternatively you can try to follow [this guide](https://joonro.github.io/blog/posts/install-rpy2-windows-10/) to setup an R installation with the `rpy2` Python library.*
:::

## Install with Pixi or Conda

`pymer4` is distributed as a conda package on the `ejolly` channel, with its R dependencies coming from `conda-forge`. You can install it with [Pixi](https://pixi.sh/latest/) or [Anaconda/Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install). Pick whichever tool you already use and the tabs below will stay in sync.

New to both? We recommend Pixi. It's a modern Python package and environment manager that works with [`uv`](https://docs.astral.sh/uv/) and `conda-forge`, allowing you to mix-and-match `pip` and `conda` packages, similar to [`npm`](https://www.npmjs.com/) in Javascript.

### Add to an existing environment

Already have a project or environment you want to use `pymer4` in? Just add the `ejolly` channel and install:

::::{tab-set}
:sync-group: installer

:::{tab-item} Pixi
:sync: pixi

Run these inside your existing Pixi project. `conda-forge` is already a Pixi default channel, so we only need to add `ejolly`:

```bash
# Add the channel pymer4 lives on
pixi workspace channel add ejolly

# Add pymer4
pixi add pymer4
```
:::

:::{tab-item} Conda
:sync: conda

Activate the environment you want to install into, then:

```bash
conda activate myenv
conda install -c ejolly -c conda-forge pymer4
```
:::
::::

### Create a new environment

Starting fresh? Let's create an isolated environment with `pymer4` in it:

::::{tab-set}
:sync-group: installer

:::{tab-item} Pixi
:sync: pixi

After [installing Pixi](https://pixi.sh/latest/#installation), create a new project called `myproject` and add `pymer4` to it:

```bash
# Setup myproject environment
pixi init --format pyproject --channel ejolly --channel conda-forge myproject
cd myproject

# Add pymer4 to it
pixi add pymer4
```

Pixi uses a `pyproject.toml` file as the *blueprints* for an *isolated* environment. Rather than updating that file yourself, you use various [pixi commands](../development/design.md#additional-pixi-commands) like `add`, which keep it up-to-date for you. For example, we can add additional dependencies, e.g. jupyter notebook support, plotting, etc:

```bash
pixi add seaborn ipykernel
```

Or packages from `pip`:

```bash
pixi add --pypi polars
```

```{dropdown} What the resulting pyproject.toml looks like
This tracks our channels (`ejolly`, `conda-forge`, `pip`), dependencies, and versions:

~~~toml
[project]
authors = [{ name = "ejolly", email = "eshin.jolly@gmail.com" }]
name = "myproject"
requires-python = ">= 3.11"
version = "0.1.0"
dependencies = ["polars"]

[build-system]
build-backend = "hatchling.build"
requires = ["hatchling"]

[tool.pixi.workspace]
channels = ["ejolly", "conda-forge"]
platforms = ["osx-arm64"]

[tool.pixi.pypi-dependencies]
myproject = { path = ".", editable = true }

[tool.pixi.tasks]

[tool.pixi.dependencies]
pymer4 = ">=0.10.0,<0.11"
ipykernel = ">=6.29.5,<7"
seaborn = ">=0.13.2,<0.14"
~~~

```

We can simply place this file and the associated `pixi.lock` under version control and our environment becomes fully reproducible with `pixi install` !
:::

:::{tab-item} Conda
:sync: conda

*If you don't already have Anaconda/Miniconda setup, first follow the instructions [here](https://www.anaconda.com/docs/getting-started/miniconda/install)*

Create a new environment called `pymer4` and activate it:

```bash
conda create -n pymer4 -c ejolly -c conda-forge pymer4
conda activate pymer4
```

Then add anything else you need, e.g. jupyter notebook support, plotting, etc:

```bash
conda install -c conda-forge seaborn ipykernel
```
:::
::::

:::{note}
Using `conda-forge` alongside `ejolly` ensures that additional dependencies for `pymer4` are installed via the `conda-forge` channel which contains the relevant R packages, rather than Anaconda `defaults` which does not.
:::

### Test your installation

You can check that everything works by running the following in a terminal:

::::{tab-set}
:sync-group: installer

:::{tab-item} Pixi
:sync: pixi

```bash
pixi run python -c "from pymer4 import test_install; test_install()"
```
:::

:::{tab-item} Conda
:sync: conda

```bash
# With your environment activated
python -c "from pymer4 import test_install; test_install()"
```
:::
::::

### Using the development version of `pymer4`

Want the latest "bleeding-edge" version of `pymer4` from the `main` branch on Github? Use the `pre-release` channel on anaconda.org in place of `ejolly`. The `main` branch may often contain upcoming fixes and features slated for a new release.

::::{tab-set}
:sync-group: installer

:::{tab-item} Pixi
:sync: pixi

```bash
pixi init --format pyproject --channel ejolly/label/pre-release --channel conda-forge myproject
cd myproject
pixi add pymer4
```
:::

:::{tab-item} Conda
:sync: conda

```bash
conda install -c ejolly/label/pre-release -c conda-forge pymer4
```
:::
::::

## Just want to try it? Use Google Colab

If you are having trouble or don't want to install `pymer4` *locally*, you can use it in a Google Colab notebook by following the directions below. Or you can just copy the [Example Notebook](https://colab.research.google.com/drive/19D15LAid9GgqSm9kU_TXy9ERUM7mBvnN?usp=sharing) that we've setup. 


### Manually setting up `conda` on Colab 

In the first cell of your notebook add the following code and run it. This will cause your notebook kernel to appear to "crash" and restart - **this is expected**

```bash
!pip install -q condacolab
import condacolab
condacolab.install()
```

### Installing `pymer4`

Once the kernel restarts, you'll have the `!mamba` command available that you can use to install `pymer4`. You don't need to rerun the previous cell. Just create and run a new cell below it with the following code:

```bash
!mamba install -q pymer4 -c ejolly -c conda-forge
```

Then you should be all set!
