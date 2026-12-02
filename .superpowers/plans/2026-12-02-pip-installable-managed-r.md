# pip/uv-installable pymer4 with a private, isolated R — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `pip install pymer4` works with no conda or R: pymer4 provisions its own R from conda-forge on first import and, on every install path, never reads or writes any other R.

**Architecture:** Two new modules run before anything in pymer4 touches `rpy2`. `pymer4/r_env.py` decides which R to use (the conda env's R, or a managed R installed with `py-rattler` from a lock shipped in the wheel) and has no `rpy2` imports. `pymer4/r_startup.py` applies the lockdown, starts R, and verifies isolation. `pymer4/__init__.py` calls `r_startup.start_r()` as its first statement.

**Tech Stack:** Python ≥3.10, `rpy2` (ABI mode for managed R), `py-rattler` 0.29, pixi, pytest, GitHub Actions, marimo (CI only).

**Spec:** `.superpowers/specs/2026-12-02-pip-installable-managed-r.md` — read it first; criteria are cited as A1–A25.

## Global Constraints

- Pip platforms: `linux-64`, `linux-aarch64`, `osx-arm64`. Python `>=3.10`.
- No setting, env var, or API selects another R or disables automatic provisioning. A pre-set `R_HOME` and any `R` on `PATH` are ignored.
- Lockdown, exactly: R init options `("rpy2", "--quiet", "--no-save", "--no-restore", "--no-environ", "--no-init-file", "--no-site-file")`; env `R_HOME=<pymer4's R>`, `R_ENVIRON_USER=""`, `R_PROFILE_USER=""`, `R_LIBS_USER="NULL"`; `R_LIBS` and `R_LIBS_SITE` removed. Managed R additionally sets `RPY2_CFFI_MODE="ABI"`.
- Lockdown must be in place before `rpy2.rinterface_lib.openrlib` is first imported: that module resolves `R_HOME` at import, and `rpy2.rinterface_lib.embedded` imports it.
- Managed R is installed from `pymer4/resources/r-lock.yml` with no solve on the user's machine.
- A conda prefix cannot be moved after install; managed R is always installed directly into its final directory.
- Apart from user-requested outputs and the OS temp directory, pymer4 and its R write only inside the cache directory. This includes `py-rattler`'s package cache.
- Existing public API keeps its signatures and behavior. Additions: `pymer4.config.list_managed_r`, `pymer4.config.remove_stale_managed_r`.
- Project rules: polars not pandas; Google-style docstrings; gate is `pixi run ok`; commit to the current branch (`pip-install`); no AI attribution in commits; never push without the user's explicit instruction; `rm -r`, never `-f`.
- Tests that download a real managed R carry `@pytest.mark.provision` and are skipped unless `PYMER4_TEST_PROVISION=1`. `pixi run tests` must never download R.

## Review Focus

Conditions the spec implies but no criterion tests, most likely first. Each has a test in the task named.

1. **Linux with glibc older than 2.28** (older HPC nodes): the lock is solved for glibc 2.28, so R would fail to load with a linker error. Expected: the same unsupported-platform error as A10, naming the glibc requirement. → Task 3.
2. **Cache path containing whitespace** (a home directory or `PYMER4_CACHE_DIR` with a space): conda prefixes and R both break on spaces. Expected: a clear error before any download, suggesting `PYMER4_CACHE_DIR`. → Task 3.
3. **Not enough free disk space**: Expected: an error before download stating required and available space, not a half-written env. → Task 4.
4. **Worker processes and re-imports**: joblib/multiprocessing children inherit the parent's lockdown env vars, and `import rpy2` (top level only) may precede pymer4. Expected: both work; only an already-loaded `rpy2.rinterface_lib.openrlib` is an error. → Task 5.
5. **Interrupted provisioning leaving a stale lock file** (Ctrl-C in a notebook): Expected: the next import provisions normally. → Task 4.

## File Structure

| File | Responsibility |
|---|---|
| `pymer4/r_env.py` (create) | Pick pymer4's R; cache paths; provision managed R; list/remove managed R. No `rpy2` imports. |
| `pymer4/r_startup.py` (create) | Lockdown, start R, verify isolation. |
| `pymer4/resources/r-lock.yml` (create, generated) | Exact conda-forge builds for the three platforms. |
| `scripts/make_r_lock.py` (create) | Dev tool behind `pixi run r-lock`. |
| `pymer4/__init__.py` (modify) | Call `start_r()` first. |
| `pymer4/config.py` (modify) | `check_rlibs` uses the shared required list; re-export the two A6 functions. |
| `pyproject.toml`, `conda/meta.yaml` (modify) | Dependencies, package data, pixi task, pytest marker. |
| `pymer4/tests/test_packaging.py`, `test_r_env.py`, `test_isolation.py` (create); `conftest.py` (modify) | Tests and shared fixtures. |
| `.github/workflows/pip-install.yml`, `.github/ci/marimo_lmer.py` (create) | Pip-path CI. |
| `docs/pages/installation.md`, `docs/pages/new.md`, `pymer4/version.py`, `CLAUDE.md` (modify) | Docs and release. |

---

### Task 1: Dependencies and packaging metadata

**Files:**
- Modify: `pyproject.toml`, `conda/meta.yaml`, `pymer4/config.py`
- Create: `pymer4/r_env.py` (constant only), `pymer4/tests/test_packaging.py`

**Interfaces:**
- Produces: `pymer4.r_env.REQUIRED_R_PACKAGES: tuple[str, ...]` = `("lme4", "lmerTest", "emmeans", "broom", "broom.mixed", "report", "parameters", "performance", "insight", "tibble", "dplyr", "tidyr", "purrr", "stringr")`.

- [ ] **Step 1: Write failing tests** in `pymer4/tests/test_packaging.py`

```python
import tomllib
from pathlib import Path
from rpy2.robjects.packages import importr
from pymer4.r_env import REQUIRED_R_PACKAGES

PYPROJECT = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
normalize = lambda name: name.lower().replace("_", "-")

def test_pip_dependencies_mirror_pixi_python_dependencies():  # A19
    pixi = {normalize(k): v for k, v in PYPROJECT["tool"]["pixi"]["dependencies"].items() if not k.startswith("r-")}
    pip = {}
    for requirement in PYPROJECT["project"]["dependencies"]:
        name = requirement.split(">")[0].split("<")[0].split("=")[0].strip()
        pip[normalize(name)] = requirement[len(name):].strip()
    assert pip.pop("py-rattler") == ">=0.29,<0.30"
    assert pip == pixi

def test_tidyverse_dropped_and_core_packages_declared():  # A18
    pixi = PYPROJECT["tool"]["pixi"]["dependencies"]
    assert "r-tidyverse" not in pixi
    assert "tidyverse" not in REQUIRED_R_PACKAGES
    for package in ("dplyr", "tidyr", "purrr", "stringr", "tibble"):
        assert f"r-{package}" in pixi
        importr(package)
```

The pip CI job copies the tests out of the checkout, where `pyproject.toml` does not exist. Load `PYPROJECT` in a module-scoped fixture that calls `pytest.skip` when the file is absent, instead of at module level as sketched above.

- [ ] **Step 2: Run** `pixi run pytest pymer4/tests/test_packaging.py -v` — expect FAIL (`pymer4.r_env` missing).

- [ ] **Step 3: Edit `pyproject.toml`**
  - `[tool.pixi.dependencies]`: delete `r-tidyverse`; add `r-dplyr = ">=1.2.1,<2"`, `r-tidyr = ">=1.3.2,<2"`, `r-purrr = ">=1.2.2,<2"`, `r-stringr = ">=1.6.0,<2"`, `r-tibble = ">=3.3.1,<4"`.
  - `[project] dependencies`: one entry per non-`r-` pixi dependency with the identical bound string (e.g. `"rpy2>=3.5.11,<4"`, `"great_tables>=0.14.0,<2"`), plus `"py-rattler>=0.29,<0.30"`.
  - `[tool.setuptools] package-data`: `{"pymer4" = ["resources/*"]}` already covers `r-lock.yml`; leave it.
  - Add `[tool.pytest.ini_options] markers = ["provision: downloads a real managed R; needs PYMER4_TEST_PROVISION=1"]`.
  - Add classifiers for Python 3.13 only if `pixi run ok` passes there; otherwise leave.

- [ ] **Step 4: Edit `conda/meta.yaml`** — delete the `pip_deps` variable and the `{% if pip_deps %}…{% endif %}` block so run requirements come only from `[tool.pixi.dependencies]`.

- [ ] **Step 5: Create `pymer4/r_env.py`** with the module docstring and `REQUIRED_R_PACKAGES`. In `pymer4/config.py`, `check_rlibs` iterates `REQUIRED_R_PACKAGES` instead of its local tuple; keep its messages.

- [ ] **Step 6: Verify**
  - `pixi install` then `pixi run ok` — expect all pass (confirms nothing needed tidyverse and pixi resolves `py-rattler` from PyPI for the editable install).
  - `pixi run conda-render ./conda | rg -n "rattler|tidyverse"` — expect no output (A17).

- [ ] **Step 7: Commit** — `drop r-tidyverse; declare pip dependencies; conda recipe reads only pixi deps`. Include the spec and this plan in this first commit.

---

### Task 2: R lock generator and the shipped lock

**Files:**
- Create: `scripts/make_r_lock.py`, `pymer4/resources/r-lock.yml`
- Modify: `pyproject.toml` (task), `pymer4/r_env.py`, `pymer4/tests/test_r_env.py` (create)

**Interfaces:**
- Produces in `pymer4/r_env.py`:
  - `LOCK_PATH: Path` — `importlib.resources` path to `resources/r-lock.yml`.
  - `MIN_GLIBC = (2, 28)`.
  - `locked_records(platform: str) -> list[rattler.RepoDataRecord]` — records for one platform from the `default` environment; `KeyError` if the platform is not in the lock.
  - `locked_platforms() -> tuple[str, ...]`.

- [ ] **Step 1: Write failing tests** in `pymer4/tests/test_r_env.py`

```python
def test_lock_covers_exactly_the_pip_platforms():  # A5
    assert sorted(r_env.locked_platforms()) == ["linux-64", "linux-aarch64", "osx-arm64"]

def test_lock_satisfies_pixi_r_bounds():  # A5 (skip if pyproject.toml absent)
    # for each platform and each `r-*` entry in [tool.pixi.dependencies]:
    # exactly one locked record has that name, and
    # rattler.MatchSpec(f"{name} {bound}").matches(record) is True

def test_lock_has_every_required_r_package():
    # for each platform: {"r-" + p.lower() for p in REQUIRED_R_PACKAGES} <= locked names
```

- [ ] **Step 2: Run** — expect FAIL.

- [ ] **Step 3: Write `scripts/make_r_lock.py`**. It reads the `r-*` entries of `[tool.pixi.dependencies]` as specs, solves each platform against `conda-forge` with `platforms=[platform, "noarch"]`, and writes the lock. The `py-rattler` 0.29 calls, verified in a spike:

```python
VIRTUAL_PACKAGES = {
    "linux-64": [("__glibc", "2.28"), ("__linux", "4.18"), ("__unix", "0")],
    "linux-aarch64": [("__glibc", "2.28"), ("__linux", "4.18"), ("__unix", "0")],
    "osx-arm64": [("__osx", "11.0"), ("__unix", "0")],
}
virtual = [GenericVirtualPackage(PackageName(n), Version(v), BuildString("0")) for n, v in VIRTUAL_PACKAGES[platform]]
records = await solve(sources=["conda-forge"], specs=specs, platforms=[platform, "noarch"], virtual_packages=virtual)

lock_platforms = {p: LockPlatform(p) for p in VIRTUAL_PACKAGES}
lock = LockFile(list(lock_platforms.values()))
lock.set_channels("default", [LockChannel("https://conda.anaconda.org/conda-forge/")])
lock.add_conda_package("default", lock_platforms[platform], record)   # per record
lock.to_path("pymer4/resources/r-lock.yml")
```

`BuildString` imports from `rattler.package.build_string`. Reading back: `LockFile.from_path(p).default_environment().conda_repodata_records_for_platform(platform)`.

- [ ] **Step 4:** Add pixi task `r-lock = "python scripts/make_r_lock.py"` under `[tool.pixi.feature.dev.tasks]`. Implement `LOCK_PATH`, `MIN_GLIBC`, `locked_records`, `locked_platforms`; import `rattler` inside the functions so env-R users never load it.

- [ ] **Step 5: Run** `pixi run r-lock`, then `pixi run pytest pymer4/tests/test_r_env.py -v` — expect PASS (A20: the task runs and A5 passes on its output).

- [ ] **Step 6: Verify the lock ships** — `pixi run build-pip && unzip -l dist/pymer4-*.whl | rg r-lock.yml` and `tar tzf dist/pymer4-*.tar.gz | rg r-lock.yml` — expect one hit each (A19). Add `include pymer4/resources/*` handling only if the sdist misses it.

- [ ] **Step 7: Commit** — `add R lock for pip platforms and pixi run r-lock`.

---

### Task 3: Choosing pymer4's R (no downloads)

**Files:**
- Modify: `pymer4/r_env.py`, `pymer4/tests/test_r_env.py`

**Interfaces:**
- Consumes: `REQUIRED_R_PACKAGES`, `LOCK_PATH`, `MIN_GLIBC`, `locked_platforms()`.
- Produces:
  - `class RSetupError(ImportError)` — every setup failure raises this.
  - `env_r_home() -> Path | None` — `Path(sys.prefix) / "lib" / "R"` if it contains `bin/R`, else `None`.
  - `missing_r_packages(r_home: Path) -> list[str]` — required packages with no `r_home / "library" / name` directory.
  - `cache_dir() -> Path` — `PYMER4_CACHE_DIR` if set; else `~/Library/Caches/pymer4` on macOS; else `$XDG_CACHE_HOME/pymer4` or `~/.cache/pymer4`.
  - `lock_id() -> str` — first 12 hex chars of the SHA-256 of the lock file's bytes.
  - `managed_r_prefix() -> Path` — `cache_dir() / f"r-{lock_id()}"`; its `R_HOME` is `prefix / "lib" / "R"`.
  - `COMPLETE_MARKER = ".pymer4-complete"` — file in the prefix, written last.
  - `current_platform() -> str` — `str(rattler.Platform.current())`.
  - `check_platform_supported() -> None`.

- [ ] **Step 1: Write failing tests** (all patch `sys.prefix`, env vars, or module functions with `monkeypatch`; none start R)

```python
def test_env_r_detected_inside_sys_prefix(tmp_path, monkeypatch)        # A15: bin/R present -> lib/R ; absent -> None
def test_missing_r_packages_lists_absent_ones(tmp_path)                 # A16 (part 1)
    # r_home with only library/lme4 -> result contains "broom.mixed", not "lme4"
def test_cache_dir_honours_PYMER4_CACHE_DIR(tmp_path, monkeypatch)      # A6
def test_managed_prefix_keyed_by_lock_content(tmp_path, monkeypatch)    # A6: changing lock bytes changes prefix
def test_unsupported_platform_error(monkeypatch)                        # A10
    # current_platform -> "win-64": RSetupError naming all three platforms and
    # containing "https://eshinjolly.com/pymer4/pages/installation.html"
def test_old_glibc_is_unsupported(monkeypatch)                          # Review Focus 1
    # platform.libc_ver -> ("glibc", "2.17") on linux-64: RSetupError mentioning "glibc 2.28"
def test_cache_path_with_whitespace_is_rejected(tmp_path, monkeypatch)  # Review Focus 2
    # PYMER4_CACHE_DIR="<tmp>/my cache": RSetupError mentioning PYMER4_CACHE_DIR
```

- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement** the Produces list. `check_platform_supported` raises for a platform outside `locked_platforms()`, for glibc below `MIN_GLIBC` on Linux (skip the check when `platform.libc_ver()` reports no glibc), and for whitespace in `managed_r_prefix()`.
- [ ] **Step 4: Run** `pixi run pytest pymer4/tests/test_r_env.py -v` — expect PASS.
- [ ] **Step 5: Commit** — `r_env: locate env R, cache paths, platform checks`.

---

### Task 4: Provisioning managed R

**Files:**
- Modify: `pymer4/r_env.py`, `pymer4/tests/test_r_env.py`, `pymer4/tests/conftest.py`

**Interfaces:**
- Consumes: everything Task 3 produces; `locked_records`.
- Produces:
  - `download_size_mb() -> int` — sum of `record.size` for the current platform, in MB, rounded.
  - `_install_from_lock(prefix: Path) -> None` — the only function that touches the network; tests patch it.
  - `provision() -> Path` — returns the managed `R_HOME`.
  - `ensure_r() -> tuple[Path, bool]` — `(R_HOME, is_managed)`; the single entry point `r_startup` uses.
  - conftest fixture `fake_install(monkeypatch)` — replaces `_install_from_lock` with a function that creates `prefix/lib/R/library/<each required package>` and records its calls.

- [ ] **Step 1: Write failing unit tests** (use `fake_install`, `PYMER4_CACHE_DIR=tmp_path`, `sys.prefix` patched to an empty dir)

```python
def test_first_call_provisions_and_prints_one_notice(capsys, ...)       # A3
    # stderr == f"pymer4: downloading R ({download_size_mb()} MB, one time) to {managed_r_prefix()}\n"
    # marker file exists; fake_install called once
def test_second_call_does_not_provision(...)                            # A3: fake_install not called again, no stderr
def test_partial_prefix_is_replaced(...)                                # A8: prefix dir without marker -> reinstalled
def test_stale_lock_file_does_not_block(...)                            # Review Focus 5: leftover r-<id>.lock file present
def test_failed_install_raises_and_leaves_nothing(...)                  # A9
    # _install_from_lock raises OSError("boom"): RSetupError containing "boom", the size, and the
    # prefix path; prefix does not exist afterwards
def test_unwritable_cache_raises(...)                                   # A9: cache dir chmod 0o500
def test_insufficient_disk_space_raises_before_install(...)             # Review Focus 3
    # shutil.disk_usage free = 100 MB: RSetupError with required and available MB; fake_install not called
def test_provision_inside_running_event_loop(...)                       # A11: asyncio.run(wrapper calling ensure_r())
def test_env_r_never_provisions(...)                                    # A15: sys.prefix has lib/R/bin/R + packages
def test_env_r_missing_packages_raises_without_fallback(...)            # A16 (part 2)
    # sys.prefix has lib/R/bin/R and only library/lme4: ensure_r() raises RSetupError containing
    # "broom.mixed" and "conda install -c conda-forge r-broom.mixed"; fake_install not called
```

- [ ] **Step 2: Run** — expect FAIL.

- [ ] **Step 3: Implement `provision()`** in this order:
  1. `check_platform_supported()`; create `cache_dir()`.
  2. Take an exclusive `fcntl.flock` on `cache_dir() / f"r-{lock_id()}.lock"` (blocks until other processes finish; released automatically if a process dies).
  3. If the marker exists, return. If the prefix exists without it, remove the prefix.
  4. Require free space of at least `4 * download_size_mb()` MB (measured ≈1.2 GB installed plus package cache for a ≈400 MB download).
  5. Write the A3 notice to stderr, call `_install_from_lock(prefix)`, write the marker.
  6. On any exception: remove the prefix, raise `RSetupError` chained from the cause, with the message parts A9 lists.

- [ ] **Step 4: Implement `_install_from_lock(prefix)`** — `rattler.install(records=locked_records(current_platform()), target_prefix=prefix, cache_dir=cache_dir() / f"pkgs-{lock_id()}", show_progress=False)`, then remove that `pkgs-…` directory (files are linked into the prefix, so this frees nothing in use and keeps all writes inside the cache dir). Always run the coroutine with `asyncio.run` on a new `threading.Thread` and join it, so it works with or without a running event loop (A11).

- [ ] **Step 5: Implement `ensure_r()`** — env R if `env_r_home()` is set (raise `RSetupError` per A16 if `missing_r_packages` is non-empty; never fall back); otherwise `provision()`.

- [ ] **Step 6: Run** unit tests — expect PASS.

- [ ] **Step 7: Add real-provisioning tests** marked `@pytest.mark.provision`; add the skip logic to `conftest.py` (`pytest_collection_modifyitems` skipping the marker unless `PYMER4_TEST_PROVISION=1`).

```python
def test_installed_packages_match_lock(tmp_path)                        # A4
    # provision into PYMER4_CACHE_DIR=tmp_path; {(name, version, build)} from
    # rattler.PrefixRecord.from_path over prefix/conda-meta/*.json == same set from locked_records
def test_four_concurrent_imports_share_one_managed_r(tmp_path)          # A7
    # 4 subprocesses running r_env.ensure_r() with the same empty PYMER4_CACHE_DIR:
    # all exit 0; exactly one r-* directory; exactly one notice across their stderr
```

Subprocesses must call `r_env` without triggering `pymer4/__init__` (which starts R after Task 5). Add a conftest helper `load_r_env_snippet() -> str` returning Python source that loads `pymer4/r_env.py` by file path into `sys.modules["pymer4.r_env"]`; subprocess tests prepend it.

- [ ] **Step 8: Run once locally** `PYMER4_TEST_PROVISION=1 pixi run pytest pymer4/tests/test_r_env.py -m provision -v` — expect PASS (downloads ≈400 MB once).
- [ ] **Step 9: Commit** — `r_env: provision managed R from the lock`.

---

### Task 5: Lockdown, startup, and wiring into import

**Files:**
- Create: `pymer4/r_startup.py`, `pymer4/tests/test_isolation.py`
- Modify: `pymer4/__init__.py`, `pymer4/tests/conftest.py`

**Interfaces:**
- Consumes: `r_env.ensure_r() -> tuple[Path, bool]`, `r_env.RSetupError`.
- Produces:
  - `r_startup.start_r() -> None` — idempotent; safe to call from any thread.
  - `r_startup.R_HOME: Path | None` — set after a successful start.
  - conftest fixture `student_home(tmp_path) -> dict` — builds the spec's "fake student home" and returns `{"env": <environment dict for subprocess>, "cwd": <dir containing .RData>, "home": <fake HOME>}`. The `.Rprofile` contains `options(leaked_rprofile = TRUE)`; the `.RData` holds an object named `leaked_rdata` (create it with pymer4's own R: `Rscript --vanilla -e 'leaked_rdata <- 1; save.image(".RData")'`); the default user library path comes from running `Rscript --vanilla -e 'cat(Sys.getenv("R_LIBS_USER"))'` with `HOME` set to the fake home. `Rscript` is `pymer4.r_startup.R_HOME / "bin" / "Rscript"` from the test session's own pymer4. Changing `HOME` moves the default cache, so the fixture sets `PYMER4_CACHE_DIR` to the real cache directory (`r_env.cache_dir()` evaluated before `HOME` changes) to reuse the already-provisioned R; the A13 test overrides this by removing `PYMER4_CACHE_DIR` so the cache lands inside the fake `HOME`.

- [ ] **Step 1: Write failing tests** in `pymer4/tests/test_isolation.py` — each runs `python -c` in a subprocess with `student_home["env"]` and `cwd`, and parses printed JSON.

```python
def test_student_r_setup_is_never_read(student_home)                    # A12
    # after `import pymer4; import rpy2.robjects as ro`:
    # ro.r("R.home()") and every ro.r(".libPaths()") entry is inside pymer4's R
    # ro.r("isTRUE(getOption('leaked_rprofile'))")[0] is False
    # ro.r("exists('leaked_rdata')")[0] is False
def test_rpy2_started_first_is_an_error(student_home)                   # A14
    # `import rpy2.robjects; import pymer4` exits non-zero; stderr contains "import pymer4 before rpy2"
def test_top_level_rpy2_import_first_is_fine(student_home)              # Review Focus 4: `import rpy2; import pymer4` exits 0
def test_child_process_inherits_lockdown_env(student_home)              # Review Focus 4
    # parent imports pymer4 then runs subprocess `import pymer4` with os.environ: child exits 0
def test_fit_from_non_main_thread(student_home)                         # A25
    # import pymer4 and fit lmer("Reaction ~ Days + (Days | Subject)") on load_dataset("sleep")
    # inside threading.Thread; thread sets a result; Days estimate == pytest.approx(10.467, abs=1e-3)
def test_env_r_import_never_provisions(student_home)                    # A15 (skip when not in an env with R)
    # preload r_env by path, patch provision to raise, then `import pymer4` exits 0

@pytest.mark.provision
def test_nothing_written_to_home_outside_cache(student_home)            # A13
    # snapshot {path: mtime_ns} under fake HOME; import pymer4 and fit the lmer model above;
    # every created or changed path is inside the default cache dir
```

- [ ] **Step 2: Run** — expect FAIL; `test_student_r_setup_is_never_read` should fail on all three leaks in the pixi env (confirms the test detects today's behavior).

- [ ] **Step 3: Implement `r_startup.start_r()`** in this order:
  1. Return if already started (module-level flag guarded by a `threading.Lock`).
  2. If `"rpy2.rinterface_lib.openrlib" in sys.modules`: raise `RSetupError` — "rpy2 was loaded before pymer4, so R may already have read your personal R settings. Restart Python and import pymer4 before rpy2 (including `%load_ext rpy2.ipython`)."
  3. `r_home, is_managed = r_env.ensure_r()`.
  4. Apply the Global Constraints env changes to `os.environ`.
  5. `import rpy2.rinterface_lib.embedded as embedded`; `embedded.set_initoptions(<the exact tuple>)`.
  6. `import rpy2.robjects as ro` (starts R).
  7. Verify: `Path(ro.r("R.home()")[0]).resolve()` equals `r_home.resolve()` and every `.libPaths()` entry resolves inside it; otherwise raise `RSetupError` listing the offending paths. Set `R_HOME`.

- [ ] **Step 4: Wire in** — make these the first statements of `pymer4/__init__.py`, above the existing imports and inside the existing `# ruff: noqa`:

```python
from .r_startup import start_r

start_r()
```

- [ ] **Step 5: Run** `pixi run pytest pymer4/tests/test_isolation.py -v` — expect PASS (provision-marked test skipped).
- [ ] **Step 6: Run** `pixi run ok` — expect all pass; confirms lockdown does not change any model result on env R.
- [ ] **Step 7: Run** `pixi run docs-build` — expect success; the tutorial notebooks import pymer4 under Jupyter with a running event loop.
- [ ] **Step 8: Commit** — `isolate pymer4's R from user R settings; start R through r_startup`.

---

### Task 6: Pip-path CI (run Linux first)

**Files:**
- Create: `.github/workflows/pip-install.yml`, `.github/ci/marimo_lmer.py`

**Interfaces:**
- Consumes: the built wheel; the `provision` marker; the notice text from Task 4.

- [ ] **Step 1: Write `.github/ci/marimo_lmer.py`** — a marimo notebook with a PEP 723 header (`requires-python = ">=3.10"`, `dependencies = ["pymer4", "marimo"]`) and one cell that fits `lmer("Reaction ~ Days + (Days | Subject)", data=load_dataset("sleep"))` and prints `f"PYMER4_OK {estimate:.3f}"` for the `Days` row.

- [ ] **Step 2: Write `.github/workflows/pip-install.yml`**, triggered on `pull_request` and `push` to `main`, matrix `os: [ubuntu-latest, ubuntu-24.04-arm, macos-latest]`, steps:
  1. Checkout; `astral-sh/setup-uv`; `uv build --wheel --out-dir dist`.
  2. `uv venv /tmp/venv`; `uv pip install --python /tmp/venv/bin/python dist/*.whl pytest marimo`.
  3. Cache `~/.cache/pymer4` / `~/Library/Caches/pymer4` keyed on `hashFiles('pymer4/resources/r-lock.yml')` and `runner.os`-`runner.arch`.
  4. A1: `cd /tmp && /tmp/venv/bin/python -c "from pymer4 import test_install; test_install()"`.
  5. A2: `cp -r pymer4/tests /tmp/tests && cd /tmp && PYMER4_TEST_PROVISION=1 /tmp/venv/bin/python -m pytest tests -v`, preceded by an assertion that `pymer4.__file__` starts with `/tmp/venv`.
  6. A23: with `PYMER4_CACHE_DIR=$RUNNER_TEMP/empty-cache`, `marimo export html .github/ci/marimo_lmer.py -o out.html` then `grep -q "PYMER4_OK 10.467" out.html`.
  7. A24: with `UV_FIND_LINKS=$PWD/dist` and `PYMER4_CACHE_DIR=$RUNNER_TEMP/sandbox-cache`, run `marimo export html --sandbox … -o s1.html 2> s1.err`, then again to `s2.html 2> s2.err`; assert `PYMER4_OK` in both HTML files, the string `pymer4: downloading R` present in the first run's output (stderr or HTML), absent from the second's, and exactly one `r-*` directory in the cache.

- [ ] **Step 3: Validate locally** — `actionlint .github/workflows/pip-install.yml` if installed; otherwise parse with `python -c "import yaml,sys; yaml.safe_load(open(sys.argv[1]))"`. Run steps 1, 2, 4, 5, 6, 7 by hand on this Mac (`osx-arm64`) and record the result.

- [ ] **Step 4: Commit** — `CI: test the pip install on linux-64, linux-aarch64, osx-arm64`.

- [ ] **Step 5: Stop and ask the user to push `pip-install` and open a PR.** Linux has never been run (spec Open risks). Do not continue to Task 7 until the three jobs are green; if Linux fails, use `superpowers:systematic-debugging` and fix before proceeding. Likely failure points, in order: the `rpy2-rinterface` sdist build without R; `libR.so` dependency resolution without `LD_LIBRARY_PATH`; `ubuntu-24.04-arm` wheel availability for dependencies.

---

### Task 7: Listing and removing managed R

**Files:**
- Modify: `pymer4/r_env.py`, `pymer4/config.py`, `pymer4/tests/test_r_env.py`

**Interfaces:**
- Produces (defined in `r_env`, re-exported in `pymer4.config.__all__`):
  - `list_managed_r() -> polars.DataFrame` — one row per `r-*` directory in `cache_dir()`, columns `path: str`, `size_mb: int`, `current: bool` (matches `lock_id()`), `complete: bool` (marker present). Empty frame with those columns when there are none.
  - `remove_stale_managed_r() -> list[str]` — deletes every directory where `current` is `False`, plus leftover `pkgs-*` directories and non-current `.lock` files; returns the removed paths.

- [ ] **Step 1: Write failing tests**

```python
def test_list_managed_r_reports_current_and_stale(tmp_path, monkeypatch, fake_install)   # A6
def test_list_managed_r_empty_cache(tmp_path, monkeypatch)                               # A6: 0 rows, 4 columns
def test_remove_stale_keeps_current(tmp_path, monkeypatch, fake_install)                 # A6
def test_two_venvs_share_one_managed_r(tmp_path, monkeypatch, fake_install)              # A6
    # two different patched sys.prefix values, same cache dir -> same prefix, fake_install called once
```

- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement** both functions; add them to `docs/api/` wherever `pymer4.config` is documented (check `docs/_toc.yml`).
- [ ] **Step 4: Run** `pixi run ok` — expect PASS.
- [ ] **Step 5: Commit** — `config: list and remove managed R environments`.

---

### Task 8: Docs, release notes, version

**Files:**
- Modify: `docs/pages/installation.md`, `docs/pages/new.md`, `pymer4/version.py`, `CLAUDE.md`, `README.md` (only if it has install instructions), `pymer4/config.py` (`check_rlibs` message)

- [ ] **Step 1: Rewrite `docs/pages/installation.md`** (A21) so it reads as if pip had always been supported. Required content, in this order:
  1. Pip/uv install first: `uv add pymer4` and `pip install pymer4`; what happens on first import (one-time download, size from `download_size_mb()` for each platform, where it is stored); supported platforms; the `test_install()` check.
  2. The isolation guarantee in one short paragraph: pymer4's R never uses or changes an existing R/RStudio setup, and pymer4 must be imported before `rpy2`.
  3. Notebooks: Jupyter; marimo, including a sandboxed notebook's dependency header; Colab using `pip install` (delete the `condacolab` steps).
  4. Managing the download: `PYMER4_CACHE_DIR`, `pymer4.config.list_managed_r()`, `remove_stale_managed_r()`.
  5. Conda and pixi as the alternative, stating it is the route for anyone who needs extra R packages. Keep the existing commands.
  6. Windows note updated: unsupported for pip; WSL counts as Linux.
  Remove the "Do NOT use `pip`" admonition.
- [ ] **Step 2: Update `check_rlibs`' error text** in `pymer4/config.py` to drop the "if you installed using pip because you already have R" advice, which is now wrong.
- [ ] **Step 3: Add a `## 0.10.0` section to `docs/pages/new.md`** (A22) following the existing New / Fixes / Development layout, covering: pip/uv install with automatic private R; isolation now enforced on conda/pixi installs too (what a conda user relying on `~/.Rprofile` or a personal library will notice); pymer4 must be imported before `rpy2` starts R; `r-tidyverse` no longer installed and which packages remain; the two new `config` functions.
- [ ] **Step 4: Set `__version__ = "0.10.0"`** in `pymer4/version.py`.
- [ ] **Step 5: Update `CLAUDE.md`** — replace "A working R install … is required … always run code through the pixi environment" with the two install paths; add `r_env.py` / `r_startup.py` to Architecture; add `pixi run r-lock` and the `provision` marker to Commands.
- [ ] **Step 6: Run an `unslop` pass** on `installation.md` and the new `new.md` section via a sub-agent (project owner's rule for user-facing docs).
- [ ] **Step 7: Verify** `pixi run ok && pixi run docs-build` — expect PASS; open `docs/_build/html/pages/installation.html` and read it.
- [ ] **Step 8: Commit** — `docs and release notes for 0.10.0 pip install`.
- [ ] **Step 9:** Use `superpowers:verification-before-completion`, then `superpowers:finishing-a-development-branch`. The two `human` checks (A21, A22) are the user's to sign off.
