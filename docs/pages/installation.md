# Installation

:::{admonition} **Do NOT use `uv` or `pip`**
:class: danger
Due to the cross-language nature of `pymer4` installing via `pip/uv` is **not officially supported**.  
Please use one of the options below. We recommend `pixi` as it supports `pip/uv` as well as conda-forge and has [additional features](https://pixi.sh/latest/python/tutorial/) closer to `bun/npm` in Javascript.
:::

:::{admonition} ATTENTION: Windows Users
:class: info, dropdown
*Unfortunately, Windows is not officially supported as package installation can be unreliable. We recommend using the [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install) and setting up a conda install through there. Alternatively you can try to follow [this guide](https://joonro.github.io/blog/posts/install-rpy2-windows-10/) to setup an R installation with the `rpy2` Python library.*
:::

## 1. Using Pixi

[Pixi.sh](https://pixi.sh/latest/python/tutorial/) is a new modern Python package and environment manager that works with [`uv`](https://docs.astral.sh/uv/) and `conda-forge` allowing you mix-and-match `pip` and `conda` packages. It uses a `pyproject.toml` file as the *blueprints* for an *isolated* environment and python package. Rather than updating that file yourself, you use various [pixi commands](../development/design.md#additional-pixi-commands) which will keep this file up-to-date. This works similarly to [`npm`](https://www.npmjs.com/) in Javascript.

After [installing pixi](https://pixi.sh/latest/#installation), you can create a fresh project called `myproject` using:

```bash
# Setup myproject environment
pixi init --format pyproject --channel ejolly --channel conda-forge myproject
```

Then just install `pymer4` using:

```bash
# Add pymer4 to it
pixi add pymer4
```

All the changes you make with `pixi` commands like `add` modify the `pyproject.toml` file. For example, we can add additional dependencies, e.g. jupyter notebook support, plotting, etc:

```bash
pixi add seaborn ipykernel
```

Or packages from `pip`:

```bash
pixi add --pypi polars
```

Which will produce a file like this tracking our channels (`ejolly`, `conda-forge`, `pip`), dependencies, and versions:

```toml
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
```

We can simply place this file and the associated `pixi.lock` under version control and our environment becomes fully reproducible with `pixi install` !

## 2. Using Anaconda

*If you don't already have Anaconda/Miniconda setup, first follow the instructions [here](https://www.anaconda.com/docs/getting-started/miniconda/install)*


To install into existing environment use

```bash
conda install -c ejolly -c conda-forge pymer4
```

To create a new environment

```bash
conda create -n pymer4 -c ejolly -c conda-forge pymer4
```

You can test the installation by running the following command in a terminal within the environment you installed `pymer4`

```bash
python -c "from pymer4 import test_install; test_install()"
```

:::{note}
The `-c conda-forge` in the `conda` commands above ensures that additional dependencies for `pymer4` are installed via the `conda-forge` channel which contains the relevant R packages, rather than Anaconda `defaults` which does not.
:::

## 3. Using Google Colab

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

## Using the development version of `pymer4`

To support easy installation of the latest "bleeding-edge" version of `pymer4` on the `main` branch of Github you can use the command below to install from the `pre-release` channel on anaconda.org. The `main` branch may often contain upcoming fixes and features slated for a new release.

```bash
conda install -c ejolly/label/pre-release -c conda-forge pymer4
```
