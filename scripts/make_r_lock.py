"""Regenerate pymer4/resources/r-lock.yml, the exact R builds pip installs download.

Run with ``pixi run r-lock`` after changing any ``r-*`` bound in
``[tool.pixi.dependencies]``. The lock is solved for each pip platform against
conda-forge and shipped inside the wheel, so every pip user gets the same R
builds that CI tested.
"""

import asyncio
import tomllib
from pathlib import Path

from rattler import (
    GenericVirtualPackage,
    LockChannel,
    LockFile,
    LockPlatform,
    PackageName,
    Version,
    solve,
)
from rattler.package.build_string import BuildString

REPO_ROOT = Path(__file__).parent.parent
LOCK_PATH = REPO_ROOT / "pymer4" / "resources" / "r-lock.yml"
CHANNEL = "https://conda.anaconda.org/conda-forge/"

# The oldest system each platform's lock must work on. Keep the glibc version
# in sync with MIN_GLIBC in pymer4/r_env.py.
VIRTUAL_PACKAGES = {
    "linux-64": [("__glibc", "2.28"), ("__linux", "4.18"), ("__unix", "0")],
    "linux-aarch64": [("__glibc", "2.28"), ("__linux", "4.18"), ("__unix", "0")],
    "osx-arm64": [("__osx", "11.0"), ("__unix", "0")],
}


def r_specs():
    """The ``r-*`` and ``rpy2`` requirements from pyproject.toml as conda match specs.

    rpy2 is locked alongside R because pip installs use this copy of it: PyPI
    has no build of rpy2 for Linux that installs on a machine without R.
    """
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dependencies = pyproject["tool"]["pixi"]["dependencies"]
    return [
        f"{name} {bounds}"
        for name, bounds in dependencies.items()
        if name.startswith("r-") or name == "rpy2"
    ]


async def solve_platform(platform, specs):
    virtual_packages = [
        GenericVirtualPackage(PackageName(name), Version(version), BuildString("0"))
        for name, version in VIRTUAL_PACKAGES[platform]
    ]
    return await solve(
        sources=["conda-forge"],
        specs=specs,
        platforms=[platform, "noarch"],
        virtual_packages=virtual_packages,
    )


async def main():
    specs = r_specs()
    lock_platforms = {name: LockPlatform(name) for name in VIRTUAL_PACKAGES}
    lock = LockFile(list(lock_platforms.values()))
    lock.set_channels("default", [LockChannel(CHANNEL)])

    for platform, lock_platform in lock_platforms.items():
        records = await solve_platform(platform, specs)
        for record in records:
            lock.add_conda_package("default", lock_platform, record)
        megabytes = sum(record.size or 0 for record in records) / 1e6
        print(f"{platform}: {len(records)} packages, {megabytes:.0f} MB download")

    lock.to_path(LOCK_PATH)
    print(f"Wrote {LOCK_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
