"""Decides which R installation pymer4 uses.

pymer4 only ever uses one of two R installations:

- the R inside the conda/pixi environment pymer4 was installed into, or
- a private "managed" R that pymer4 downloads from conda-forge for pip installs.

This module must not import ``rpy2``: it runs before R is started.
"""

import asyncio
import hashlib
import importlib.util
import os
import platform
import shutil
import sys
import threading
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
LOCK_PATH = Path(__file__).parent / "resources" / "r-lock.yml"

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

    Only ``sys.prefix`` is checked, and only if it is a conda environment. An
    ``R_HOME`` variable or an ``R`` on the ``PATH`` is deliberately ignored so
    pymer4 never uses someone's own R.

    Returns:
        Path | None: the environment's ``R_HOME``, or None if it has no R
    """
    prefix = Path(sys.prefix)
    # Every conda/pixi environment has this folder. Without the check, a
    # system Python in /usr would claim a person's own R in /usr/lib/R
    # (the layout on Debian, Ubuntu and Google Colab).
    if not (prefix / "conda-meta").is_dir():
        return None
    r_home = prefix / "lib" / "R"
    if (r_home / "bin" / "R").exists():
        return r_home
    return None


def rpy2_is_conda_package():
    """Whether rpy2 was installed by conda into this environment.

    conda builds rpy2 against the environment's own R. rpy2 from PyPI is
    built against a different R, so it must load pymer4's R at runtime.
    """
    conda_meta = Path(sys.prefix) / "conda-meta"
    return any(conda_meta.glob("rpy2-[0-9]*.json"))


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
    from rattler import Subdir

    return str(Subdir.current())


def check_platform_supported():
    """Raise RSetupError if a managed R cannot work on this machine."""
    this_platform = current_platform()
    supported = locked_platforms()
    conda_advice = f"Install pymer4 with conda or pixi instead: {INSTALL_DOCS_URL}"

    if this_platform not in supported:
        raise RSetupError(
            f"pymer4 cannot set up R on this platform ({this_platform}). "
            f"pip installs are supported on: {', '.join(supported)}. {conda_advice}"
        )

    if this_platform.startswith("linux"):
        # An empty name means Python could not tell; assume glibc, which
        # nearly every Linux distribution uses, and let the install proceed
        libc_name, libc_version = platform.libc_ver()
        too_old = (
            libc_name == "glibc"
            and libc_version
            and tuple(int(part) for part in libc_version.split(".")[:2]) < MIN_GLIBC
        )
        if too_old or libc_name == "musl":
            needed = ".".join(str(part) for part in MIN_GLIBC)
            raise RSetupError(
                f"pymer4's R needs glibc {needed} or newer but this system has "
                f"{libc_name} {libc_version}. {conda_advice}"
            )

    prefix = str(managed_r_prefix())
    if any(character.isspace() for character in prefix):
        raise RSetupError(
            f"pymer4 cannot install R into a path containing spaces: {prefix!r}. "
            "Set the PYMER4_CACHE_DIR environment variable to a folder whose "
            "path has no spaces."
        )


# Free disk space required before downloading, as a multiple of the download
# size: the unpacked R is about three times its download, and the downloaded
# archives sit beside it until the install finishes
DISK_SPACE_FACTOR = 4


def download_size_mb():
    """Size in MB of the one-time R download for this platform."""
    records = locked_records(current_platform())
    return round(sum(record.size for record in records) / 1e6)


def _run_async(coroutine_function):
    """Run an async function to completion and return its result.

    Notebooks (Jupyter, marimo) already have an event loop running, where
    ``asyncio.run`` is not allowed, so the work always runs on its own thread.

    If interrupted (Ctrl-C, or stopping a notebook cell), the work is
    cancelled and this function waits for it to actually stop before
    re-raising, so nothing is still writing files once the caller cleans up.
    """
    outcome = {}
    worker = {}
    stopped = threading.Event()

    def run():
        loop = asyncio.new_event_loop()
        try:
            worker["loop"] = loop
            worker["task"] = loop.create_task(coroutine_function())
            outcome["result"] = loop.run_until_complete(worker["task"])
        except BaseException as error:
            outcome["error"] = error
        finally:
            loop.close()
            stopped.set()

    thread = threading.Thread(target=run, name="pymer4-r-setup")
    thread.start()

    interrupted = False
    while not stopped.is_set():
        try:
            stopped.wait(timeout=0.1)
        except KeyboardInterrupt:
            interrupted = True
            if "task" in worker:
                worker["loop"].call_soon_threadsafe(worker["task"].cancel)
    thread.join()

    if interrupted:
        raise KeyboardInterrupt
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _install_from_lock(prefix):
    """Download and install the locked R packages into ``prefix``.

    This is the only function in pymer4 that uses the network.
    """
    from rattler import install

    records = locked_records(current_platform())
    # Keep rattler's download cache inside pymer4's own folder instead of its
    # default location elsewhere in the home directory
    package_cache = cache_dir() / f"pkgs-{lock_id()}"

    async def install_records():
        await install(
            records=records,
            target_prefix=prefix,
            cache_dir=package_cache,
            show_progress=False,
        )

    try:
        _run_async(install_records)
    finally:
        # Installed files are copies or links, so the archives are no longer needed
        shutil.rmtree(package_cache, ignore_errors=True)


RPY2_FOLDER = "pymer4-rpy2"


def managed_rpy2_path(prefix):
    """Folder inside a managed R holding the rpy2 that pymer4 imports."""
    return Path(prefix) / RPY2_FOLDER


def _expose_rpy2(prefix):
    """Copy rpy2's Python files out of a managed R so any Python can import them.

    The managed R comes with rpy2, installed for a Python of its own that
    pymer4 never runs. That Python's package folder also holds other packages
    built only for it, so it cannot be put on the import path. rpy2's own
    Python files work with any Python once its compiled parts are left out;
    rpy2 then loads R at runtime, which is what pymer4 needs anyway.

    Raises:
        FileNotFoundError: if the managed R does not contain rpy2
    """
    matches = sorted(Path(prefix).glob("lib/python*/site-packages/rpy2"))
    if not matches:
        raise FileNotFoundError(f"no rpy2 found in {prefix}")
    site_packages = matches[0].parent

    target = managed_rpy2_path(prefix)
    skip_compiled_files = shutil.ignore_patterns("*.so", "*.dylib", "__pycache__")
    shutil.copytree(site_packages / "rpy2", target / "rpy2", ignore=skip_compiled_files)
    shutil.copy(site_packages / "_rinterface_cffi_abi.py", target)


def provision():
    """Make sure the managed R exists, downloading it if needed.

    Safe to call from several processes at once: one downloads while the
    others wait, then all use the same R.

    Returns:
        Path: the managed R's ``R_HOME``

    Raises:
        RSetupError: if this machine is unsupported or the download fails
    """
    check_platform_supported()
    prefix = managed_r_prefix()
    r_home = prefix / "lib" / "R"
    marker = prefix / COMPLETE_MARKER
    if marker.exists():
        return r_home

    # Imported here because Windows has no fcntl; it is turned away above
    import fcntl

    size_mb = download_size_mb()
    try:
        cache_dir().mkdir(parents=True, exist_ok=True)
        with open(cache_dir() / f"{prefix.name}.lock", "w") as lock_file:
            # Blocks while another process installs; released when this file
            # closes, including if the process dies
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            if not marker.exists():
                _install_while_locked(prefix, marker, size_mb)
    except RSetupError:
        raise
    except Exception as error:
        raise RSetupError(
            f"pymer4 could not set up its R: {error}. pymer4 needs a one-time "
            f"download of about {size_mb} MB into {prefix}. Check your internet "
            "connection and that the folder is writable, then import pymer4 again. "
            "Set the PYMER4_CACHE_DIR environment variable to use a different folder."
        ) from error
    return r_home


def _install_while_locked(prefix, marker, size_mb):
    """Install the managed R into ``prefix``. The caller must hold the lock.

    Holding the lock means no other process is using ``prefix``, so it is
    safe to delete here: before installing (leftovers from an install that
    never finished) and after a failure. All deleting happens in this
    function, never while waiting for the lock or after releasing it, so one
    process cannot remove files another is installing.
    """
    try:
        if prefix.exists():
            shutil.rmtree(prefix)

        needed_mb = DISK_SPACE_FACTOR * size_mb
        free_mb = shutil.disk_usage(cache_dir()).free // 1_000_000
        if free_mb < needed_mb:
            raise RSetupError(
                f"pymer4 needs {needed_mb} MB of free disk space to set up its R "
                f"in {cache_dir()}, but only {free_mb} MB is available. Free up "
                "space, or set the PYMER4_CACHE_DIR environment variable to a "
                "folder on a disk with more room."
            )

        print(
            f"pymer4: downloading R ({size_mb} MB, one time) to {prefix}",
            file=sys.stderr,
            flush=True,
        )
        _install_from_lock(prefix)
        _expose_rpy2(prefix)
        marker.write_text("")
    except BaseException:
        # Includes KeyboardInterrupt: never leave a half-installed R behind
        shutil.rmtree(prefix, ignore_errors=True)
        raise


def ensure_r():
    """Find or create the one R installation pymer4 will use.

    Returns:
        tuple[Path, bool]: the ``R_HOME`` to use, and whether it is the managed
        R (True) or the conda/pixi environment's own R (False)

    Raises:
        RSetupError: if the environment's R lacks required packages or rpy2, or the
            managed R cannot be set up
    """
    r_home = env_r_home()
    if r_home is None:
        return provision(), True

    missing = missing_r_packages(r_home)
    if missing:
        conda_names = " ".join(f"r-{name.lower()}" for name in missing)
        raise RSetupError(
            f"pymer4 found R in this environment ({r_home}) but these R packages "
            f"are missing: {', '.join(missing)}. Install them with: "
            f"conda install -c conda-forge {conda_names}"
        )
    if importlib.util.find_spec("rpy2") is None:
        # pip does not install rpy2 for pymer4, since pip installs get it with
        # the R pymer4 downloads. A conda environment needs conda's rpy2.
        raise RSetupError(
            f"pymer4 found R in this environment ({r_home}) but rpy2 is not "
            "installed. Install it with: conda install -c conda-forge rpy2"
        )
    return r_home, False


def _directory_size_mb(folder):
    """Total size of the files in a folder, in MB (links are not followed)."""
    total_bytes = sum(
        path.lstat().st_size for path in folder.rglob("*") if not path.is_dir()
    )
    return round(total_bytes / 1e6)


def list_managed_r():
    """List the copies of R that pymer4 has downloaded for pip installs.

    Each pymer4 release that changes its R packages downloads a new copy and
    leaves older ones in place, since another Python environment may still
    use them.

    Returns:
        polars.DataFrame: one row per copy, with its ``path``, ``size_mb``,
        whether it is the one this pymer4 uses (``current``), and whether its
        download finished (``complete``)
    """
    import polars as pl

    rows = []
    if cache_dir().is_dir():
        current_name = managed_r_prefix().name
        for folder in sorted(cache_dir().glob("r-*")):
            if not folder.is_dir():
                continue
            rows.append(
                {
                    "path": str(folder),
                    "size_mb": _directory_size_mb(folder),
                    "current": folder.name == current_name,
                    "complete": (folder / COMPLETE_MARKER).exists(),
                }
            )
    schema = {
        "path": pl.String,
        "size_mb": pl.Int64,
        "current": pl.Boolean,
        "complete": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema)


def remove_stale_managed_r():
    """Delete downloaded copies of R that this version of pymer4 does not use.

    Also deletes leftover download folders. The copy this pymer4 uses is
    kept. Do not run this while another Python environment with a different
    pymer4 version is running; it would need to download its R again.

    Returns:
        list[str]: the paths that were deleted
    """
    if not cache_dir().is_dir():
        return []

    current_name = managed_r_prefix().name
    removed = []
    for path in sorted(cache_dir().iterdir()):
        is_stale_r = (
            path.is_dir() and path.name.startswith("r-") and path.name != current_name
        )
        is_download_cache = path.is_dir() and path.name.startswith("pkgs-")
        is_stale_lock = (
            path.is_file()
            and path.name.startswith("r-")
            and path.suffix == ".lock"
            and path.stem != current_name
        )
        if is_stale_r or is_download_cache:
            shutil.rmtree(path)
            removed.append(str(path))
        elif is_stale_lock:
            path.unlink()
            removed.append(str(path))
    return removed
