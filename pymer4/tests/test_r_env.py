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
