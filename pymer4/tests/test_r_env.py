"""Tests for choosing and provisioning pymer4's R (pymer4/r_env.py)."""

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
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    from rattler import MatchSpec

    pixi_dependencies = tomllib.loads(PYPROJECT_PATH.read_text())["tool"]["pixi"][
        "dependencies"
    ]
    r_bounds = {
        name: bounds
        for name, bounds in pixi_dependencies.items()
        if name.startswith("r-")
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


def make_fake_r_home(prefix, packages=r_env.REQUIRED_R_PACKAGES, conda=True):
    """Lay out just enough of a conda environment with R for r_env to recognise it."""
    if conda:
        (prefix / "conda-meta").mkdir(parents=True)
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


def test_system_r_beside_system_python_is_not_env_r(tmp_path, monkeypatch):
    # Debian/Ubuntu and Colab: Python's prefix is /usr and the person's own
    # apt-installed R sits at /usr/lib/R. That is not a conda environment.
    make_fake_r_home(tmp_path, conda=False)
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    assert r_env.env_r_home() is None


def test_rpy2_from_conda_is_detected(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    assert r_env.rpy2_is_conda_package() is False
    (tmp_path / "conda-meta").mkdir()
    (tmp_path / "conda-meta" / "numpy-2.2.6-py312_0.json").write_text("{}")
    assert r_env.rpy2_is_conda_package() is False
    (tmp_path / "conda-meta" / "rpy2-3.6.9-py312r45_0.json").write_text("{}")
    assert r_env.rpy2_is_conda_package() is True


def test_module_loads_without_fcntl_and_reports_unsupported_platform():
    # Windows has no fcntl; importing pymer4 there must still reach the
    # "unsupported platform" message instead of failing on the import
    import subprocess
    import sys

    from conftest import load_r_env_snippet

    code = (
        "import sys\nsys.modules['fcntl'] = None\n"
        + load_r_env_snippet()
        + """
r_env.current_platform = lambda: "win-64"
try:
    r_env.provision()
except r_env.RSetupError as error:
    print("UNSUPPORTED", "win-64" in str(error))
"""
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "UNSUPPORTED True", result.stderr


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


# --- Provisioning the managed R ---


def test_first_call_provisions_and_prints_one_notice(no_env_r, fake_install, capsys):
    r_home, is_managed = r_env.ensure_r()

    prefix = r_env.managed_r_prefix()
    assert is_managed is True
    assert r_home == prefix / "lib" / "R"
    assert fake_install == [prefix]
    assert (prefix / r_env.COMPLETE_MARKER).exists()
    expected_notice = (
        f"pymer4: downloading R ({r_env.download_size_mb()} MB, one time) to {prefix}\n"
    )
    assert capsys.readouterr().err == expected_notice


def test_second_call_does_not_provision(no_env_r, fake_install, capsys):
    r_env.ensure_r()
    capsys.readouterr()

    r_home, is_managed = r_env.ensure_r()

    assert len(fake_install) == 1
    assert is_managed is True
    assert r_home == r_env.managed_r_prefix() / "lib" / "R"
    assert capsys.readouterr().err == ""


def test_download_size_comes_from_the_lock():
    records = r_env.locked_records(r_env.current_platform())
    expected = round(sum(record.size for record in records) / 1e6)
    assert r_env.download_size_mb() == expected
    assert 200 < expected < 800


def test_partial_prefix_is_replaced(no_env_r, fake_install):
    prefix = r_env.managed_r_prefix()
    (prefix / "lib").mkdir(parents=True)
    (prefix / "lib" / "leftover").write_text("from an interrupted install")

    r_env.ensure_r()

    assert fake_install == [prefix]
    assert not (prefix / "lib" / "leftover").exists()
    assert (prefix / r_env.COMPLETE_MARKER).exists()


def test_stale_lock_file_does_not_block(no_env_r, fake_install):
    no_env_r.mkdir()
    (no_env_r / f"r-{r_env.lock_id()}.lock").write_text("")

    r_env.ensure_r()

    assert len(fake_install) == 1


def test_failed_install_raises_and_leaves_nothing(no_env_r, monkeypatch):
    def failing_install(prefix):
        (prefix / "lib").mkdir(parents=True)
        raise OSError("boom")

    monkeypatch.setattr(r_env, "_install_from_lock", failing_install)
    prefix = r_env.managed_r_prefix()

    with pytest.raises(r_env.RSetupError) as error:
        r_env.ensure_r()

    message = str(error.value)
    assert "boom" in message
    assert f"{r_env.download_size_mb()} MB" in message
    assert str(prefix) in message
    assert not prefix.exists()


def test_interrupted_install_leaves_nothing(no_env_r, monkeypatch):
    def interrupted_install(prefix):
        (prefix / "lib").mkdir(parents=True)
        raise KeyboardInterrupt

    monkeypatch.setattr(r_env, "_install_from_lock", interrupted_install)

    with pytest.raises(KeyboardInterrupt):
        r_env.ensure_r()

    assert not r_env.managed_r_prefix().exists()


def test_interrupt_while_waiting_keeps_another_process_install(no_env_r, monkeypatch):
    # Another process finishes installing while this one waits for the lock,
    # then this one is interrupted: the finished R must survive
    prefix = r_env.managed_r_prefix()

    def other_process_finishes_then_interrupt(lock_file, operation):
        (prefix / "lib" / "R").mkdir(parents=True)
        (prefix / r_env.COMPLETE_MARKER).write_text("")
        raise KeyboardInterrupt

    monkeypatch.setattr("fcntl.flock", other_process_finishes_then_interrupt)

    with pytest.raises(KeyboardInterrupt):
        r_env.ensure_r()

    assert (prefix / r_env.COMPLETE_MARKER).exists()


def test_error_before_installing_keeps_existing_files(no_env_r, monkeypatch):
    # A failure before this process starts installing must not delete what
    # another process may be installing right now
    prefix = r_env.managed_r_prefix()

    def another_process_is_installing_then_fail(lock_file, operation):
        (prefix / "lib").mkdir(parents=True)
        raise OSError("lock unavailable")

    monkeypatch.setattr("fcntl.flock", another_process_is_installing_then_fail)

    with pytest.raises(r_env.RSetupError, match="lock unavailable"):
        r_env.ensure_r()

    assert (prefix / "lib").exists()


def test_unwritable_cache_raises(no_env_r, fake_install, tmp_path, monkeypatch):
    read_only = tmp_path / "read-only"
    read_only.mkdir()
    read_only.chmod(0o500)
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(read_only / "cache"))
    try:
        with pytest.raises(r_env.RSetupError, match="read-only"):
            r_env.ensure_r()
    finally:
        read_only.chmod(0o700)
    assert fake_install == []


def test_insufficient_disk_space_raises_before_install(
    no_env_r, fake_install, monkeypatch, capsys
):
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    one_hundred_mb = 100 * 1000 * 1000
    monkeypatch.setattr(
        "shutil.disk_usage", lambda path: usage(10**12, 10**12, one_hundred_mb)
    )

    with pytest.raises(r_env.RSetupError) as error:
        r_env.ensure_r()

    message = str(error.value)
    assert "100 MB" in message
    assert f"{4 * r_env.download_size_mb()} MB" in message
    assert "PYMER4_CACHE_DIR" in message
    assert "internet" not in message
    assert fake_install == []
    assert capsys.readouterr().err == ""


def test_async_work_runs_inside_a_running_event_loop():
    import asyncio

    async def answer():
        return 42

    async def notebook_cell():
        return r_env._run_async(answer)

    assert asyncio.run(notebook_cell()) == 42
    assert r_env._run_async(answer) == 42


def test_interrupt_waits_for_async_work_to_stop():
    # Ctrl-C in a notebook leaves the Python process alive, so the background
    # work must have stopped by the time the interrupt is reported; otherwise
    # it would keep writing files while the caller cleans up
    import _thread
    import asyncio
    import threading

    events = []

    async def slow_download():
        try:
            await asyncio.sleep(2)
            events.append("finished")
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    threading.Timer(0.2, _thread.interrupt_main).start()
    with pytest.raises(KeyboardInterrupt):
        r_env._run_async(slow_download)

    assert events == ["cancelled"]
    worker_threads = [t for t in threading.enumerate() if t.name == "pymer4-r-setup"]
    assert worker_threads == []


def test_musl_linux_is_unsupported(tmp_path, monkeypatch):
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(r_env, "current_platform", lambda: "linux-64")
    monkeypatch.setattr("platform.libc_ver", lambda: ("musl", "1.2.5"))
    with pytest.raises(r_env.RSetupError, match="glibc 2.28"):
        r_env.check_platform_supported()


def test_async_work_propagates_errors():
    async def fails():
        raise ValueError("from the coroutine")

    with pytest.raises(ValueError, match="from the coroutine"):
        r_env._run_async(fails)


def test_env_r_never_provisions(tmp_path, monkeypatch, fake_install):
    r_home = make_fake_r_home(tmp_path)
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path / "cache"))

    assert r_env.ensure_r() == (r_home, False)
    assert fake_install == []
    assert not (tmp_path / "cache").exists()


def test_env_r_missing_packages_raises_without_fallback(
    tmp_path, monkeypatch, fake_install
):
    make_fake_r_home(tmp_path, packages=["lme4"])
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    monkeypatch.setenv("PYMER4_CACHE_DIR", str(tmp_path / "cache"))

    with pytest.raises(r_env.RSetupError) as error:
        r_env.ensure_r()

    message = str(error.value)
    assert "broom.mixed" in message
    assert "conda install -c conda-forge" in message
    assert "r-broom.mixed" in message
    assert "r-lmertest" in message
    assert fake_install == []


# --- Real downloads (run with PYMER4_TEST_PROVISION=1) ---


@pytest.fixture(scope="module")
def real_managed_r(tmp_path_factory):
    """Download a real managed R once, from inside a running event loop the
    way a notebook would."""
    import asyncio
    import os

    cache = tmp_path_factory.mktemp("real-cache")
    previous = os.environ.get("PYMER4_CACHE_DIR")
    os.environ["PYMER4_CACHE_DIR"] = str(cache)

    async def notebook_cell():
        return r_env.provision()

    try:
        r_home = asyncio.run(notebook_cell())
        yield r_home
    finally:
        if previous is None:
            del os.environ["PYMER4_CACHE_DIR"]
        else:
            os.environ["PYMER4_CACHE_DIR"] = previous


@pytest.mark.provision
def test_installed_packages_match_lock(real_managed_r):
    from rattler import PrefixRecord

    prefix = real_managed_r.parent.parent
    installed = set()
    for metadata_file in (prefix / "conda-meta").glob("*.json"):
        record = PrefixRecord.from_path(metadata_file)
        installed.add((record.name.normalized, str(record.version), record.build))

    locked = {
        (record.name.normalized, str(record.version), record.build)
        for record in r_env.locked_records(r_env.current_platform())
    }
    assert installed == locked


@pytest.mark.provision
def test_managed_r_has_required_packages_and_no_download_cache(real_managed_r):
    assert r_env.missing_r_packages(real_managed_r) == []
    assert (real_managed_r / "bin" / "R").exists()
    cache = real_managed_r.parent.parent.parent
    leftovers = [path.name for path in cache.iterdir() if path.name.startswith("pkgs-")]
    assert leftovers == []


@pytest.mark.provision
def test_four_concurrent_processes_share_one_managed_r(tmp_path):
    import os
    import subprocess
    import sys

    from conftest import load_r_env_snippet

    code = load_r_env_snippet() + "print(r_env.provision())\n"
    environment = {**os.environ, "PYMER4_CACHE_DIR": str(tmp_path)}
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    results = [process.communicate() for process in processes]

    assert [process.returncode for process in processes] == [0, 0, 0, 0]
    r_homes = {stdout.strip() for stdout, _ in results}
    assert len(r_homes) == 1
    notices = [stderr for _, stderr in results if "pymer4: downloading R" in stderr]
    assert len(notices) == 1
    managed = [path for path in tmp_path.iterdir() if path.is_dir()]
    assert len(managed) == 1
    assert (managed[0] / r_env.COMPLETE_MARKER).exists()


# --- Listing and removing managed R copies ---


def make_managed_r(cache, name, complete=True, megabytes=0):
    prefix = cache / name
    (prefix / "lib" / "R").mkdir(parents=True)
    if megabytes:
        (prefix / "lib" / "R" / "payload").write_bytes(b"x" * megabytes * 1_000_000)
    if complete:
        (prefix / r_env.COMPLETE_MARKER).write_text("")
    return prefix


def test_list_managed_r_reports_current_and_stale(no_env_r, fake_install):
    r_env.ensure_r()
    current = r_env.managed_r_prefix()
    stale = make_managed_r(no_env_r, "r-000000000000", megabytes=3)
    unfinished = make_managed_r(no_env_r, "r-111111111111", complete=False)

    listing = r_env.list_managed_r()

    assert listing.columns == ["path", "size_mb", "current", "complete"]
    rows = {row["path"]: row for row in listing.to_dicts()}
    assert set(rows) == {str(current), str(stale), str(unfinished)}
    assert rows[str(current)]["current"] is True
    assert rows[str(current)]["complete"] is True
    assert rows[str(stale)]["current"] is False
    assert rows[str(stale)]["size_mb"] == 3
    assert rows[str(unfinished)]["complete"] is False


def test_list_managed_r_ignores_lock_files_and_download_caches(no_env_r, fake_install):
    r_env.ensure_r()
    (no_env_r / "pkgs-000000000000").mkdir()

    listing = r_env.list_managed_r()

    assert listing["path"].to_list() == [str(r_env.managed_r_prefix())]


def test_list_managed_r_empty_cache(no_env_r):
    listing = r_env.list_managed_r()
    assert listing.height == 0
    assert listing.columns == ["path", "size_mb", "current", "complete"]
    assert not no_env_r.exists()


def test_remove_stale_keeps_current(no_env_r, fake_install):
    r_env.ensure_r()
    current = r_env.managed_r_prefix()
    stale = make_managed_r(no_env_r, "r-000000000000")
    leftover_downloads = no_env_r / "pkgs-000000000000"
    leftover_downloads.mkdir()
    stale_lock = no_env_r / "r-000000000000.lock"
    stale_lock.write_text("")
    current_lock = no_env_r / f"{current.name}.lock"

    removed = r_env.remove_stale_managed_r()

    assert sorted(removed) == sorted(
        [str(stale), str(leftover_downloads), str(stale_lock)]
    )
    assert not stale.exists()
    assert not leftover_downloads.exists()
    assert not stale_lock.exists()
    assert (current / r_env.COMPLETE_MARKER).exists()
    assert current_lock.exists()


def test_remove_stale_with_empty_cache(no_env_r):
    assert r_env.remove_stale_managed_r() == []


def test_remove_stale_leaves_unrelated_files_alone(no_env_r, fake_install):
    r_env.ensure_r()
    unrelated = no_env_r / "notes.txt"
    unrelated.write_text("mine")

    assert r_env.remove_stale_managed_r() == []
    assert unrelated.exists()


def test_two_venvs_share_one_managed_r(no_env_r, fake_install, tmp_path, monkeypatch):
    first_r_home, _ = r_env.ensure_r()

    other_venv = tmp_path / "other-venv"
    other_venv.mkdir()
    monkeypatch.setattr("sys.prefix", str(other_venv))
    second_r_home, _ = r_env.ensure_r()

    assert first_r_home == second_r_home
    assert len(fake_install) == 1


def test_config_exposes_managed_r_functions():
    from pymer4 import config

    assert config.list_managed_r is r_env.list_managed_r
    assert config.remove_stale_managed_r is r_env.remove_stale_managed_r
    assert "list_managed_r" in config.__all__
    assert "remove_stale_managed_r" in config.__all__


# --- rpy2 for pip installs comes from the managed R, not from PyPI ---


def test_lock_has_rpy2_for_every_platform():
    for platform in r_env.locked_platforms():
        names = {record.name.normalized for record in r_env.locked_records(platform)}
        assert "rpy2" in names


def make_conda_rpy2(prefix):
    """Lay out rpy2 the way conda installs it, beside an unrelated package."""
    site_packages = prefix / "lib" / "python3.15" / "site-packages"
    (site_packages / "rpy2" / "rinterface_lib").mkdir(parents=True)
    (site_packages / "rpy2" / "rinterface_lib" / "openrlib.py").write_text("")
    (site_packages / "rpy2" / "rinterface_lib" / "_buffer.cpython-315.so").write_text("")
    (site_packages / "rpy2" / "__pycache__").mkdir()
    (site_packages / "rpy2" / "__pycache__" / "x.cpython-315.pyc").write_text("")
    (site_packages / "_rinterface_cffi_abi.py").write_text("")
    (site_packages / "_rinterface_cffi_api.abi3.so").write_text("")
    (site_packages / "numpy").mkdir()
    (site_packages / "numpy" / "__init__.py").write_text("")


def test_expose_rpy2_copies_only_its_python_files(tmp_path):
    make_conda_rpy2(tmp_path)
    r_env._expose_rpy2(tmp_path)

    exposed = r_env.managed_rpy2_path(tmp_path)
    copied = sorted(
        str(path.relative_to(exposed)) for path in exposed.rglob("*") if path.is_file()
    )
    assert copied == ["_rinterface_cffi_abi.py", "rpy2/rinterface_lib/openrlib.py"]


def test_expose_rpy2_fails_when_the_install_has_no_rpy2(tmp_path):
    with pytest.raises(FileNotFoundError):
        r_env._expose_rpy2(tmp_path)


def test_provision_exposes_rpy2(no_env_r, fake_install):
    r_env.provision()
    exposed = r_env.managed_rpy2_path(r_env.managed_r_prefix())
    assert (exposed / "_rinterface_cffi_abi.py").exists()
    assert (exposed / "rpy2").is_dir()


def test_env_r_without_rpy2_raises(tmp_path, monkeypatch, fake_install):
    make_fake_r_home(tmp_path)
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    with pytest.raises(r_env.RSetupError) as error:
        r_env.ensure_r()

    assert "conda install -c conda-forge rpy2" in str(error.value)
    assert fake_install == []
