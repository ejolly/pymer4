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
