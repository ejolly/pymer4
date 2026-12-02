"""Decides which R installation pymer4 uses.

pymer4 only ever uses one of two R installations:

- the R inside the conda/pixi environment pymer4 was installed into, or
- a private "managed" R that pymer4 downloads from conda-forge for pip installs.

This module must not import ``rpy2``: it runs before R is started.
"""

from importlib import resources
from pathlib import Path

# R packages pymer4 loads, plus the tidyverse packages users can rely on in
# their own R code (see ``make_rfunc``)
REQUIRED_R_PACKAGES = (
    "lme4",
    "lmerTest",
    "emmeans",
    "broom",
    "broom.mixed",
    "report",
    "parameters",
    "performance",
    "insight",
    "tibble",
    "dplyr",
    "tidyr",
    "purrr",
    "stringr",
)

# Exact conda-forge builds of R and its packages for each pip platform.
# Regenerate with `pixi run r-lock`.
LOCK_PATH = Path(str(resources.files("pymer4").joinpath("resources/r-lock.yml")))

# The lock is solved for this glibc version, so older Linux systems cannot run
# the managed R. Keep in sync with VIRTUAL_PACKAGES in scripts/make_r_lock.py.
MIN_GLIBC = (2, 28)


def _locked_environment():
    """The lock's single environment. rattler is imported here so conda/pixi
    installs, which never provision R, do not need it."""
    from rattler import LockFile

    return LockFile.from_path(LOCK_PATH).default_environment()


def locked_platforms():
    """Platforms the pip install supports, e.g. ``("linux-64", "osx-arm64")``."""
    return tuple(str(platform) for platform in _locked_environment().platforms())


def locked_records(platform):
    """The exact conda packages that make up the managed R on one platform.

    Args:
        platform (str): a conda platform name such as ``"linux-64"``

    Returns:
        list: one ``rattler.RepoDataRecord`` per package

    Raises:
        KeyError: if the lock has no entry for the platform
    """
    environment = _locked_environment()
    for locked_platform in environment.platforms():
        if str(locked_platform) == platform:
            return environment.conda_repodata_records_for_platform(locked_platform)
    raise KeyError(platform)
