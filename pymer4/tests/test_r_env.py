"""Tests for choosing and provisioning pymer4's R (pymer4/r_env.py)."""

import tomllib
from pathlib import Path

import pytest

from pymer4 import r_env

PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"
PIP_PLATFORMS = ["linux-64", "linux-aarch64", "osx-arm64"]


# --- The shipped R lock ---


def test_lock_covers_exactly_the_pip_platforms():
    assert sorted(r_env.locked_platforms()) == PIP_PLATFORMS


def test_lock_satisfies_pixi_r_bounds():
    if not PYPROJECT_PATH.exists():
        pytest.skip("pyproject.toml is only available in a source checkout")
    from rattler import MatchSpec

    pixi_dependencies = tomllib.loads(PYPROJECT_PATH.read_text())["tool"]["pixi"][
        "dependencies"
    ]
    r_bounds = {
        name: bounds for name, bounds in pixi_dependencies.items() if name.startswith("r-")
    }
    assert "r-base" in r_bounds

    for platform in PIP_PLATFORMS:
        records = r_env.locked_records(platform)
        for name, bounds in r_bounds.items():
            matching = [r for r in records if r.name.normalized == name]
            assert len(matching) == 1, f"{name} on {platform}"
            assert MatchSpec(f"{name} {bounds}").matches(matching[0]), (
                f"{name} {matching[0].version} violates {bounds} on {platform}"
            )


def test_lock_has_every_required_r_package():
    required = {f"r-{package.lower()}" for package in r_env.REQUIRED_R_PACKAGES}
    for platform in PIP_PLATFORMS:
        locked = {record.name.normalized for record in r_env.locked_records(platform)}
        assert required <= locked, f"missing on {platform}: {required - locked}"


def test_locked_records_rejects_unknown_platform():
    with pytest.raises(KeyError):
        r_env.locked_records("win-64")


# --- Choosing pymer4's R ---


def make_fake_r_home(prefix, packages=r_env.REQUIRED_R_PACKAGES):
    """Lay out just enough of an R installation for r_env to recognise it."""
    r_home = prefix / "lib" / "R"
    (r_home / "bin").mkdir(parents=True)
    (r_home / "bin" / "R").write_text("#!/bin/sh\n")
    for package in packages:
        (r_home / "library" / package).mkdir(parents=True)
    return r_home


def test_env_r_detected_inside_sys_prefix(tmp_path, monkeypatch):
    r_home = make_fake_r_home(tmp_path)
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    assert r_env.env_r_home() == r_home


def test_no_env_r_when_sys_prefix_has_no_r(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    assert r_env.env_r_home() is None


def test_env_r_ignores_R_HOME_and_PATH(tmp_path, monkeypatch):
    elsewhere = make_fake_r_home(tmp_path / "elsewhere")
    empty_prefix = tmp_path / "venv"
    empty_prefix.mkdir()
    monkeypatch.setattr("sys.prefix", str(empty_prefix))
    monkeypatch.setenv("R_HOME", str(elsewhere))
    monkeypatch.setenv("PATH", str(elsewhere / "bin"))
    assert r_env.env_r_home() is None


def test_missing_r_packages_lists_absent_ones(tmp_path):
    r_home = make_fake_r_home(tmp_path, packages=["lme4"])
    missing = r_env.missing_r_packages(r_home)
    assert "broom.mixed" in missing
    assert "lme4" not in missing
    assert len(missing) == len(r_env.REQUIRED_R_PACKAGES) - 1


def test_cache_dir_honours_PYMER4_CACHE_DIR(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path / "elsewhere"))
    assert r_env.cache_dir() == tmp_path / "elsewhere"


def test_default_cache_dir_is_per_user(tmp_path, monkeypatch):
    monkeypatch.delenv("PYMER4_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.platform", "darwin")
    assert r_env.cache_dir() == tmp_path / "Library" / "Caches" / "pymer4"
    monkeypatch.setattr("sys.platform", "linux")
    assert r_env.cache_dir() == tmp_path / ".cache" / "pymer4"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert r_env.cache_dir() == tmp_path / "xdg" / "pymer4"


def test_managed_prefix_keyed_by_lock_content(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path))
    lock = tmp_path / "r-lock.yml"
    monkeypatch.setattr(r_env, "LOCK_PATH", lock)

    lock.write_text("first")
    first = r_env.managed_r_prefix()
    assert first.parent == tmp_path
    assert first.name == f"r-{r_env.lock_id()}"
    assert len(r_env.lock_id()) == 12

    lock.write_text("second")
    assert r_env.managed_r_prefix() != first


def test_unsupported_platform_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(r_env, "current_platform", lambda: "win-64")
    with pytest.raises(r_env.RSetupError) as error:
        r_env.check_platform_supported()
    message = str(error.value)
    for platform in PIP_PLATFORMS:
        assert platform in message
    assert "win-64" in message
    assert "https://eshinjolly.com/pymer4/pages/installation.html" in message


def test_supported_platform_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(r_env, "current_platform", lambda: "osx-arm64")
    r_env.check_platform_supported()


def test_old_glibc_is_unsupported(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(r_env, "current_platform", lambda: "linux-64")
    monkeypatch.setattr("platform.libc_ver", lambda: ("glibc", "2.17"))
    with pytest.raises(r_env.RSetupError, match="glibc 2.28"):
        r_env.check_platform_supported()


def test_new_enough_glibc_is_supported(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(r_env, "current_platform", lambda: "linux-64")
    monkeypatch.setattr("platform.libc_ver", lambda: ("glibc", "2.39"))
    r_env.check_platform_supported()


def test_cache_path_with_whitespace_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path / "my cache"))
    monkeypatch.setattr(r_env, "current_platform", lambda: "osx-arm64")
    with pytest.raises(r_env.RSetupError, match="PYMER4_CACHE_DIR"):
        r_env.check_platform_supported()


def test_setup_error_is_an_import_error():
    assert issubclass(r_env.RSetupError, ImportError)
