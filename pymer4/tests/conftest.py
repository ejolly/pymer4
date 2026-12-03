import os

import pytest
from pytest import fixture
from pymer4 import load_dataset


@fixture(scope="module")
def sample_data():
    return load_dataset("sample_data")


@fixture(scope="module")
def sleep():
    return load_dataset("sleep")


@fixture(scope="module")
def credit():
    return load_dataset("credit")


@fixture(scope="module")
def titanic():
    return load_dataset("titanic")


@fixture(scope="module")
def poker():
    return load_dataset("poker")


@fixture(scope="module")
def chickweight():
    return load_dataset("chickweight")


@fixture(scope="module")
def mtcars():
    return load_dataset("mtcars")


@fixture(scope="module")
def penguins():
    return load_dataset("penguins")


# --- Helpers for testing how pymer4 sets up R ---


def pytest_configure(config):
    # Registered here, not in pyproject.toml, so it also applies when the
    # tests are copied out of the repository to test an installed wheel
    config.addinivalue_line(
        "markers",
        "provision: downloads a real managed R; runs only when PYMER4_TEST_PROVISION=1",
    )


def pytest_collection_modifyitems(config, items):
    """Tests marked `provision` download a real R (~400 MB), so they only run on request."""
    if os.environ.get("PYMER4_TEST_PROVISION") == "1":
        return
    skip = pytest.mark.skip(reason="set PYMER4_TEST_PROVISION=1 to download a real R")
    for item in items:
        if "provision" in item.keywords:
            item.add_marker(skip)


@fixture
def fake_install(monkeypatch):
    """Replace the real R download with one that only creates the folders
    pymer4 looks for. Returns the list of prefixes it was asked to install."""
    from pymer4 import r_env

    installed_prefixes = []

    def install(prefix):
        installed_prefixes.append(prefix)
        for package in r_env.REQUIRED_R_PACKAGES:
            (prefix / "lib" / "R" / "library" / package).mkdir(parents=True)
        site_packages = prefix / "lib" / "python3.15" / "site-packages"
        (site_packages / "rpy2").mkdir(parents=True)
        (site_packages / "rpy2" / "rinterface.py").write_text("")
        (site_packages / "_rinterface_cffi_abi.py").write_text("")

    monkeypatch.setattr(r_env, "_install_from_lock", install)
    return installed_prefixes


@fixture
def no_env_r(tmp_path, monkeypatch):
    """Make pymer4 see a Python environment without R and an empty cache."""
    empty_prefix = tmp_path / "venv"
    empty_prefix.mkdir()
    monkeypatch.setattr("sys.prefix", str(empty_prefix))
    cache = tmp_path / "cache"
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(cache))
    return cache


def load_r_env_snippet():
    """Python source that loads pymer4/r_env.py as `r_env` without importing
    pymer4 itself, so a subprocess can use it before (or without) starting R."""
    from pymer4 import r_env

    return (
        "import importlib.util, sys\n"
        f"_spec = importlib.util.spec_from_file_location('pymer4.r_env', {r_env.__file__!r})\n"
        "r_env = importlib.util.module_from_spec(_spec)\n"
        "sys.modules['pymer4.r_env'] = r_env\n"
        "_spec.loader.exec_module(r_env)\n"
    )


@fixture
def student_home(tmp_path):
    """A home directory set up like a student's who also uses R and RStudio.

    It has every personal R setting that could leak into pymer4's R: a
    `.Rprofile`, a `.Renviron` naming a personal library, a personal library
    at R's default location, a saved workspace (`.RData`) plus project-level
    `.Rprofile` / `.Renviron` in the working directory, R_HOME / R_LIBS / PATH
    pointing at a decoy R, the site-wide R_PROFILE / R_ENVIRON files an HPC
    module might set, and the R_*_DIR variables an RStudio terminal exports.

    Returns a dict with the `env` and `cwd` to run a subprocess with, plus
    the `home` path.
    """
    import subprocess

    import rpy2.robjects as ro

    from pymer4 import r_env

    rscript = os.path.join(ro.r("R.home()")[0], "bin", "Rscript")
    real_cache_dir = r_env.cache_dir()

    home = tmp_path / "home"
    work = home / "work"
    work.mkdir(parents=True)
    clean_env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}

    def run_r(code, cwd):
        result = subprocess.run(
            [rscript, "--vanilla", "-e", code],
            env=clean_env,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout

    # Personal library where R looks by default (where RStudio installs packages)
    default_user_library = run_r('cat(Sys.getenv("R_LIBS_USER"))', home)
    assert default_user_library.startswith(str(home))
    os.makedirs(os.path.join(default_user_library, "studentpkg"))

    # Personal library named in ~/.Renviron
    renviron_library = home / "renviron-library"
    (renviron_library / "studentpkg").mkdir(parents=True)
    (home / ".Renviron").write_text(f"R_LIBS_USER={renviron_library}\n")

    # ~/.Rprofile sets an option and leaves a file behind, so it is detected
    # whether the embedded R or any child R process runs it
    (home / ".Rprofile").write_text(
        "options(leaked_rprofile = TRUE)\n"
        'file.create(file.path(Sys.getenv("HOME"), "rprofile-ran"))\n'
    )

    # Saved workspace and project-level startup files in the working directory
    run_r('leaked_rdata <- 1; save.image(".RData")', work)
    (work / ".Rprofile").write_text(
        'file.create(file.path(Sys.getenv("HOME"), "project-rprofile-ran"))\n'
    )
    (work / ".Renviron").write_text("LEAKED_FROM_PROJECT_RENVIRON=yes\n")

    # Site-wide startup files named by environment variables
    site_profile = home / "site-profile.R"
    site_profile.write_text(
        'file.create(file.path(Sys.getenv("HOME"), "site-rprofile-ran"))\n'
    )
    site_environ = home / "site-environ"
    site_environ.write_text("LEAKED_FROM_SITE_RENVIRON=yes\n")
    # R's own startup code runs the file named by R_TESTS in every R session
    tests_startup = home / "tests-startup.R"
    tests_startup.write_text(
        'file.create(file.path(Sys.getenv("HOME"), "r-tests-file-ran"))\n'
    )

    # A different R that must never be picked up
    decoy_r_home = home / "decoy-r"
    (decoy_r_home / "bin").mkdir(parents=True)
    decoy_r = decoy_r_home / "bin" / "R"
    decoy_r.write_text(f"#!/bin/sh\necho {decoy_r_home}\n")
    decoy_r.chmod(0o755)

    lockdown_variables = (
        "R_ENVIRON_USER",
        "R_PROFILE_USER",
        "R_LIBS_USER",
        "RPY2_CFFI_MODE",
    )
    env = {k: v for k, v in os.environ.items() if k not in lockdown_variables}
    env.update(
        HOME=str(home),
        R_HOME=str(decoy_r_home),
        R_LIBS=str(renviron_library),
        R_LIBS_SITE=str(renviron_library),
        R_PROFILE=str(site_profile),
        R_ENVIRON=str(site_environ),
        R_DEFAULT_PACKAGES="studentpkg",
        R_TESTS=str(tests_startup),
        RHOME=str(decoy_r_home),
        R_TRANSLATIONS=str(decoy_r_home / "translations"),
        R_SHARE_DIR=str(decoy_r_home / "share"),
        R_INCLUDE_DIR=str(decoy_r_home / "include"),
        R_DOC_DIR=str(decoy_r_home / "doc"),
        PATH=f"{decoy_r_home / 'bin'}{os.pathsep}{os.environ['PATH']}",
        # Changing HOME would move the default cache; keep using the real one
        PYMER4_CACHE_DIR=str(real_cache_dir),
    )
    return {"env": env, "cwd": str(work), "home": home}
