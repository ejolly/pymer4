"""Decides which R installation pymer4 uses.

pymer4 only ever uses one of two R installations:

- the R inside the conda/pixi environment pymer4 was installed into, or
- a private "managed" R that pymer4 downloads from conda-forge for pip installs.

This module must not import ``rpy2``: it runs before R is started.
"""

import hashlib
import os
import platform
import sys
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


INSTALL_DOCS_URL = "https://eshinjolly.com/pymer4/pages/installation.html"

# Written into a managed R directory as the last step of installing it, so a
# directory without it is known to be incomplete
COMPLETE_MARKER = ".pymer4-complete"


class RSetupError(ImportError):
    """pymer4 could not set up the R installation it needs."""


def env_r_home():
    """The R inside the conda/pixi environment pymer4 is installed into.

    Only ``sys.prefix`` is checked. An ``R_HOME`` variable or an ``R`` on the
    ``PATH`` is deliberately ignored so pymer4 never uses someone's own R.

    Returns:
        Path | None: the environment's ``R_HOME``, or None if it has no R
    """
    r_home = Path(sys.prefix) / "lib" / "R"
    if (r_home / "bin" / "R").exists():
        return r_home
    return None


def missing_r_packages(r_home):
    """Required R packages that are not installed in an R installation.

    Args:
        r_home (Path): the ``R_HOME`` to check

    Returns:
        list[str]: names of the missing packages
    """
    library = Path(r_home) / "library"
    return [name for name in REQUIRED_R_PACKAGES if not (library / name).is_dir()]


def cache_dir():
    """Directory that holds every managed R.

    Returns:
        Path: ``$PYMER4_CACHE_DIR`` if set, otherwise the per-user cache folder
    """
    override = os.environ.get("PYMER4_CACHE_DIR")
    if override:
        return Path(override)
    home = Path(os.environ.get("HOME") or Path.home())
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "pymer4"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "pymer4"
    return home / ".cache" / "pymer4"


def lock_id():
    """Short fingerprint of the R lock; changes whenever the locked builds do."""
    return hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()[:12]


def managed_r_prefix():
    """Directory of the managed R for this pymer4's lock.

    Every Python environment with the same lock shares it. Its ``R_HOME`` is
    ``managed_r_prefix() / "lib" / "R"``.
    """
    return cache_dir() / f"r-{lock_id()}"


def current_platform():
    """This machine's conda platform name, e.g. ``"osx-arm64"``."""
    from rattler import Platform

    return str(Platform.current())


def check_platform_supported():
    """Raise RSetupError if a managed R cannot work on this machine."""
    this_platform = current_platform()
    supported = locked_platforms()
    conda_advice = (
        f"Install pymer4 with conda or pixi instead: {INSTALL_DOCS_URL}"
    )

    if this_platform not in supported:
        raise RSetupError(
            f"pymer4 cannot set up R on this platform ({this_platform}). "
            f"pip installs are supported on: {', '.join(supported)}. {conda_advice}"
        )

    if this_platform.startswith("linux"):
        libc_name, libc_version = platform.libc_ver()
        if libc_name == "glibc" and libc_version:
            found = tuple(int(part) for part in libc_version.split(".")[:2])
            if found < MIN_GLIBC:
                needed = ".".join(str(part) for part in MIN_GLIBC)
                raise RSetupError(
                    f"pymer4's R needs glibc {needed} or newer but this system has "
                    f"glibc {libc_version}. {conda_advice}"
                )

    prefix = str(managed_r_prefix())
    if any(character.isspace() for character in prefix):
        raise RSetupError(
            f"pymer4 cannot install R into a path containing spaces: {prefix!r}. "
            "Set the PYMER4_CACHE_DIR environment variable to a folder whose "
            "path has no spaces."
        )
