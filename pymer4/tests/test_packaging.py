"""Checks that the pip and conda dependency declarations in pyproject.toml agree."""

from pathlib import Path

import pytest
from rpy2.robjects.packages import importr

from pymer4.r_env import REQUIRED_R_PACKAGES

PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"
# pip installs take rpy2 from pymer4's downloaded R (PyPI has no Linux build of
# it that installs without R), so pip lists what rpy2 itself needs instead
PIP_ONLY_DEPENDENCIES = {
    "py-rattler": ">=0.29,<0.30",
    "cffi": ">=1.15.1",
    "jinja2": "",
    "tzlocal": "",
}
CONDA_ONLY_DEPENDENCIES = ("rpy2",)


def normalize(name):
    """PyPI and conda spell some names differently (great_tables vs great-tables)."""
    return name.lower().replace("_", "-")


@pytest.fixture(scope="module")
def pyproject():
    if not PYPROJECT_PATH.exists():
        pytest.skip("pyproject.toml is only available in a source checkout")
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    return tomllib.loads(PYPROJECT_PATH.read_text())


def split_requirement(requirement):
    """Split 'polars>=1.44.2,<3' into ('polars', '>=1.44.2,<3')."""
    for position, character in enumerate(requirement):
        if character in "<>=!~":
            return requirement[:position].strip(), requirement[position:].strip()
    return requirement.strip(), ""


def test_pip_dependencies_mirror_pixi_python_dependencies(pyproject):
    pixi_dependencies = {
        normalize(name): bounds
        for name, bounds in pyproject["tool"]["pixi"]["dependencies"].items()
        if not name.startswith("r-") and name not in CONDA_ONLY_DEPENDENCIES
    }
    pip_dependencies = {}
    for requirement in pyproject["project"]["dependencies"]:
        name, bounds = split_requirement(requirement)
        pip_dependencies[normalize(name)] = bounds

    for name in CONDA_ONLY_DEPENDENCIES:
        assert name not in pip_dependencies
    for name, bounds in PIP_ONLY_DEPENDENCIES.items():
        assert pip_dependencies.pop(name) == bounds
    assert pip_dependencies == pixi_dependencies


def test_tidyverse_dropped_and_core_packages_declared(pyproject):
    pixi_dependencies = pyproject["tool"]["pixi"]["dependencies"]
    assert "r-tidyverse" not in pixi_dependencies
    for package in ("dplyr", "tidyr", "purrr", "stringr", "tibble"):
        assert f"r-{package}" in pixi_dependencies


def test_required_r_packages_load():
    assert "tidyverse" not in REQUIRED_R_PACKAGES
    for package in ("dplyr", "tidyr", "purrr", "stringr", "tibble"):
        assert package in REQUIRED_R_PACKAGES
    for package in REQUIRED_R_PACKAGES:
        importr(package)
