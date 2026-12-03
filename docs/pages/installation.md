# Installation

`pymer4` runs on macOS (Apple Silicon) and Linux (x86-64 and ARM64, glibc 2.28 or newer, e.g. Ubuntu 20.04+, Debian 10+, RHEL 8+) with Python 3.10 or newer.

:::{admonition} Windows Users
:class: info, dropdown
*Windows is not supported directly. Use the [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install), which counts as Linux, and follow the instructions below from inside it.*
:::

## 1. Using pip or uv

```bash
pip install pymer4
```

or, in a [`uv`](https://docs.astral.sh/uv/) project:

```bash
uv add pymer4
```

You do not need to install R. The first time you `import pymer4` it downloads its own copy of R and the R packages it needs, and prints a message while it does:

```
pymer4: downloading R (340 MB, one time) to /Users/you/Library/Caches/pymer4/r-1a2b3c4d5e6f
```

The download is 340–400 MB depending on your platform and takes about 1.2 GB once unpacked. It happens once: later imports, and other projects using the same version of `pymer4`, reuse it.

You can test the installation by running:

```bash
python -c "from pymer4 import test_install; test_install()"
```

### `pymer4` never touches your own R

If you also use R or RStudio, that setup stays as it is. `pymer4` uses only its own R, and that R ignores your R installation, your installed R packages, and your `~/.Rprofile`, `~/.Renviron`, and saved workspaces (`.RData`). `pymer4` does not install, update, or remove anything in your R either.

This only works if `pymer4` starts R. If you use `rpy2` directly, import `pymer4` first. With a `pip` install this is also what makes `rpy2` importable: `pymer4` uses the copy that comes with its R, so you do not need to install `rpy2` yourself:

```python
import pymer4            # first
import rpy2.robjects     # then rpy2, including %load_ext rpy2.ipython
```

One side effect: to keep its R isolated, `pymer4` changes R's environment variables for the rest of that Python session. If you run your own R from the same session (for example `!Rscript analysis.R` in a notebook), that R will not see your personally installed packages or your `~/.Rprofile`, and prints a warning about `R_HOME`. Run your own R scripts from a separate terminal or session instead. R outside that Python session is unaffected.

### Notebooks

`pymer4` works the same way in Jupyter, [marimo](https://marimo.io), and Google Colab: install it with `pip` and import it.

In Colab, run this in the first cell:

```bash
!pip install -q pymer4
```

For a [sandboxed marimo notebook](https://docs.marimo.io/guides/package_management/inlining_dependencies/), list `pymer4` in the notebook's dependency header. Every sandboxed notebook gets its own Python environment, but they all share the one R download:

```python
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "pymer4",
# ]
# ///
```

marimo notebooks that run entirely in the browser (WebAssembly) are not supported, because R cannot run there.

### Where R is stored

| Platform | Location |
|---|---|
| macOS | `~/Library/Caches/pymer4` |
| Linux | `~/.cache/pymer4` (or `$XDG_CACHE_HOME/pymer4`) |

Set the `PYMER4_CACHE_DIR` environment variable to store it somewhere else, for example on a cluster where your home directory has a small quota. The path cannot contain spaces.

Each release of `pymer4` that changes its R packages downloads a new copy. To see what is stored and delete copies that your current version no longer uses:

```python
from pymer4.config import list_managed_r, remove_stale_managed_r

list_managed_r()          # a table of stored copies and their sizes
remove_stale_managed_r()  # delete the ones this version of pymer4 doesn't use
```

Deleting the whole folder is also safe; `pymer4` downloads R again the next time it is imported.

## 2. Using conda or pixi

Install with `conda` or `pixi` instead if you want to use additional R packages alongside `pymer4`, for example in your own R code via `make_rfunc`. With these tools R lives inside your environment, so you can add R packages to it (e.g. `conda install -c conda-forge r-glmmtmb`). The R that `pip` installs is fixed to the packages `pymer4` itself needs.

The isolation described above applies here too: `pymer4` uses the R inside the environment and ignores any other R on your computer.

### Using Anaconda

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

### Using Pixi

[Pixi.sh](https://pixi.sh/latest/python/tutorial/) is a new modern Python package and environment manager that works with [`uv`](https://docs.astral.sh/uv/) and `conda-forge` allowing you mix-and-match `pip` and `conda` packages. It uses a `pyproject.toml` file as the *blueprints* for an *isolated* environment and python package. Rather than updating that file yourself, you use various [pixi commands](../development/design.md#additional-pixi-commands) which will keep this file up-to-date. This works similarly to [`npm`](https://www.npmjs.com/) in Javascript.

After [installing pixi](https://pixi.sh/latest/#installation), you can create a fresh project called `myproject` using:

```bash
pixi init --format pyproject --channel ejolly --channel conda-forge myproject
```

Then just install `pymer4` using:

```bash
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

## Using the development version of `pymer4`

The `main` branch on Github often contains fixes and features slated for the next release. Install it with `pip`:

```bash
pip install git+https://github.com/ejolly/pymer4.git
```

or from the `pre-release` channel on anaconda.org:

```bash
conda install -c ejolly/label/pre-release -c conda-forge pymer4
```
