"""pymer4's R must never read from or write to a user's own R setup.

Each test runs Python in a subprocess, because R can only be started once per
process and these tests are about what happens when it starts.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import load_r_env_snippet
from pymer4 import r_env

FIT_SLEEP_MODEL = """
from pymer4 import load_dataset
from pymer4.models import lmer
model = lmer("Reaction ~ Days + (Days | Subject)", data=load_dataset("sleep"))
model.fit()
days_estimate = model.result_fit["estimate"][1]
"""


def run_python(code, student_home, **env_changes):
    env = {**student_home["env"], **env_changes}
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=student_home["cwd"],
        capture_output=True,
        text=True,
    )


def last_line_as_json(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def expected_r_home():
    """The only R pymer4 is allowed to use in this test session."""
    env_r = r_env.env_r_home()
    if env_r is not None:
        return env_r.resolve()
    return (r_env.managed_r_prefix() / "lib" / "R").resolve()


def is_inside(path, folder):
    return Path(path).resolve().is_relative_to(folder)


def test_student_r_setup_is_never_read(student_home):
    code = """
import json
import pymer4
import rpy2.robjects as ro
print(json.dumps({
    "r_home": ro.r("R.home()")[0],
    "lib_paths": list(ro.r(".libPaths()")),
    "rprofile_ran": bool(ro.r("isTRUE(getOption('leaked_rprofile'))")[0]),
    "rdata_loaded": bool(ro.r("exists('leaked_rdata')")[0]),
    "r_folders": [ro.r(f"R.home('{part}')")[0] for part in ("share", "include", "doc")],
    "site_renviron": ro.r("Sys.getenv('LEAKED_FROM_SITE_RENVIRON')")[0],
    "project_renviron": ro.r("Sys.getenv('LEAKED_FROM_PROJECT_RENVIRON')")[0],
    "default_packages": ro.r("Sys.getenv('R_DEFAULT_PACKAGES')")[0],
}))
"""
    seen = last_line_as_json(run_python(code, student_home))

    assert Path(seen["r_home"]).resolve() == expected_r_home()
    for lib_path in seen["lib_paths"]:
        assert is_inside(lib_path, expected_r_home()), lib_path
    assert seen["rprofile_ran"] is False
    assert seen["rdata_loaded"] is False
    for folder in seen["r_folders"]:
        assert is_inside(folder, expected_r_home()), folder
    assert seen["site_renviron"] == ""
    assert seen["project_renviron"] == ""
    assert seen["default_packages"] == ""
    # These files are created by the fake startup files if any R process,
    # including ones rpy2 launches behind the scenes, runs them
    home = student_home["home"]
    assert not (home / "rprofile-ran").exists()
    assert not (home / "site-rprofile-ran").exists()
    assert not (home / "project-rprofile-ran").exists()
    assert not (home / "r-tests-file-ran").exists()


# pip installs have no rpy2 until pymer4 provides its own, so there is nothing
# to import ahead of pymer4. Conda environments do have one.
RPY2_IMPORTABLE_WITHOUT_PYMER4 = (
    subprocess.run([sys.executable, "-c", "import rpy2"], capture_output=True).returncode
    == 0
)
needs_separately_installed_rpy2 = pytest.mark.skipif(
    not RPY2_IMPORTABLE_WITHOUT_PYMER4,
    reason="rpy2 is only importable through pymer4 in this environment",
)


@needs_separately_installed_rpy2
def test_rpy2_started_first_is_an_error(student_home):
    # Without pymer4's lockdown rpy2 looks for R itself, so point it at the
    # real one; pymer4 must still refuse because R has already started
    # rpy2 on its own cannot even start with some of the student's settings,
    # so leave out the ones that would stop it before pymer4 gets to object
    # rpy2's macOS wheel is compiled against the CRAN R; loading that R while
    # R_HOME names another one crashes, so have rpy2 load R from R_HOME
    env = dict(
        student_home["env"], R_HOME=str(expected_r_home()), RPY2_CFFI_MODE="ABI"
    )
    for name in ("R_DEFAULT_PACKAGES", "R_PROFILE", "R_ENVIRON", "R_TESTS", "RHOME"):
        del env[name]
    result = run_python(
        "import rpy2.robjects\nimport pymer4", {**student_home, "env": env}
    )
    assert result.returncode != 0
    assert "import pymer4 before rpy2" in result.stderr


@needs_separately_installed_rpy2
def test_top_level_rpy2_import_first_is_fine(student_home):
    result = run_python("import rpy2\nimport pymer4", student_home)
    assert result.returncode == 0, result.stderr


def test_worker_process_can_import_pymer4(student_home):
    code = """
import os, subprocess, sys
import pymer4
child = subprocess.run([sys.executable, "-c", "import pymer4"], env=os.environ, capture_output=True, text=True)
sys.stderr.write(child.stderr)
sys.exit(child.returncode)
"""
    result = run_python(code, student_home)
    assert result.returncode == 0, result.stderr


def test_pymer4s_r_launched_as_a_subprocess_is_isolated_too(student_home):
    # R packages start worker R processes this way (e.g. parallel bootstraps);
    # they are pymer4's R and must not pick up the personal setup either
    code = """
import json, os, subprocess
import pymer4
from pymer4 import r_startup
rscript = os.path.join(r_startup.R_HOME, "bin", "Rscript")
child = subprocess.run([rscript, "-e", "cat(.libPaths(), sep='\\n')"], capture_output=True, text=True, check=True)
print(json.dumps(child.stdout.split()))
"""
    lib_paths = last_line_as_json(run_python(code, student_home))
    assert lib_paths != []
    for lib_path in lib_paths:
        assert is_inside(lib_path, expected_r_home()), lib_path
    assert not (student_home["home"] / "rprofile-ran").exists()
    assert not (student_home["home"] / "site-rprofile-ran").exists()


def test_rpy2_from_pip_loads_r_at_runtime(tmp_path, monkeypatch):
    # rpy2's compiled interface from PyPI is linked against some other R, so
    # it may only be used when rpy2 came from conda alongside the env's R
    from pymer4 import r_startup

    environment = {}
    monkeypatch.setattr(r_startup.os, "environ", environment)
    r_home = tmp_path / "lib" / "R"

    monkeypatch.setattr(r_env, "rpy2_is_conda_package", lambda: True)
    r_startup._lock_down_environment(r_home, is_managed=False)
    assert "RPY2_CFFI_MODE" not in environment

    monkeypatch.setattr(r_env, "rpy2_is_conda_package", lambda: False)
    r_startup._lock_down_environment(r_home, is_managed=False)
    assert environment["RPY2_CFFI_MODE"] == "ABI"

    environment.clear()
    monkeypatch.setattr(r_env, "rpy2_is_conda_package", lambda: True)
    r_startup._lock_down_environment(r_home, is_managed=True)
    assert environment["RPY2_CFFI_MODE"] == "ABI"
    assert environment["R_HOME"] == str(r_home)


def test_importing_pymer4_twice_starts_r_once(student_home):
    code = """
import importlib
import pymer4
from pymer4 import r_startup
r_startup.start_r()
importlib.reload(pymer4)
"""
    result = run_python(code, student_home)
    assert result.returncode == 0, result.stderr


def test_fit_from_non_main_thread(student_home):
    code = f"""
import json, threading
outcome = {{}}
def work():
    try:
        {FIT_SLEEP_MODEL.strip().replace(chr(10), chr(10) + "        ")}
        outcome["days"] = days_estimate
    except BaseException as error:
        outcome["error"] = repr(error)
thread = threading.Thread(target=work)
thread.start()
thread.join()
print(json.dumps(outcome))
"""
    outcome = last_line_as_json(run_python(code, student_home))
    assert "error" not in outcome, outcome
    assert outcome["days"] == pytest.approx(10.467, abs=1e-3)


def test_env_r_import_never_provisions(student_home):
    if r_env.env_r_home() is None:
        pytest.skip("only applies to conda/pixi installs, which have their own R")
    code = (
        load_r_env_snippet()
        + """
def must_not_provision():
    raise AssertionError("pymer4 tried to download R despite the environment having one")
r_env.provision = must_not_provision
import pymer4
"""
    )
    result = run_python(code, student_home)
    assert result.returncode == 0, result.stderr


def snapshot(folder):
    return {str(path): path.lstat().st_mtime_ns for path in Path(folder).rglob("*")}


def changed_paths(before, after):
    return sorted(path for path in after if before.get(path) != after[path])


def test_nothing_written_to_home(student_home):
    before = snapshot(student_home["home"])
    result = run_python(FIT_SLEEP_MODEL, student_home)
    assert result.returncode == 0, result.stderr
    assert changed_paths(before, snapshot(student_home["home"])) == []


@pytest.mark.provision
def test_nothing_written_to_home_outside_cache(student_home):
    if r_env.env_r_home() is not None:
        pytest.skip("only applies to pip installs, which download a managed R")
    env = dict(student_home["env"])
    del env["PYMER4_CACHE_DIR"]
    student_home = {**student_home, "env": env}
    default_cache = Path(
        subprocess.run(
            [sys.executable, "-c", load_r_env_snippet() + "print(r_env.cache_dir())"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    assert is_inside(default_cache, student_home["home"].resolve())

    before = snapshot(student_home["home"])
    result = run_python(FIT_SLEEP_MODEL, student_home)
    assert result.returncode == 0, result.stderr

    changed = changed_paths(before, snapshot(student_home["home"]))
    assert changed != []
    outside_cache = [
        path
        for path in changed
        if not is_inside(path, default_cache.resolve())
        # folders leading to the cache are created along the way
        and not default_cache.resolve().is_relative_to(Path(path).resolve())
    ]
    assert outside_cache == []


def test_rpy2_is_importable_after_pymer4(student_home):
    result = run_python(
        "import pymer4\nimport rpy2.robjects as ro\nprint(ro.r('1 + 1')[0])",
        student_home,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("2.0")
