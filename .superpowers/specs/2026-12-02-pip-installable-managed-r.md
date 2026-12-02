---
status: approved
size: large
---
# pip/uv-installable pymer4 with a private, isolated R

## Goal

`pip install pymer4` / `uv add pymer4` gives a working pymer4 with no conda, pixi, or pre-installed R. On first import pymer4 downloads its own R stack from conda-forge into a per-user cache and uses only that. On every install path (pip, conda, pixi) pymer4's R never reads from or writes to any other R the user has: no user R library, `.Rprofile`, `.Renviron`, or `.RData`. The conda path leaks all four today.

## Terms

- **Managed R**: the R environment pymer4 provisions for pip installs, built with `py-rattler` from an exact lock shipped inside the wheel.
- **Env R**: an R located inside `sys.prefix` (conda/pixi installs).
- **pymer4's R**: env R if present, otherwise managed R. Nothing else is ever used.
- **R lock**: `pymer4/resources/r-lock.yml`, a tracked rattler lock holding exact conda-forge builds of R and the required R packages for the three pip platforms. Separate from the gitignored `pixi.lock`.
- **Lockdown**: R starts with `--no-environ --no-init-file --no-site-file --no-restore --no-save`; `R_HOME` is set to pymer4's R; `R_ENVIRON_USER=""`, `R_PROFILE_USER=""`, `R_LIBS_USER="NULL"`; `R_LIBS` and `R_LIBS_SITE` are unset. Flags alone are insufficient (the user library still loads without `R_LIBS_USER`).
- **Fake student home**: a temp `HOME` containing `.Rprofile` (sets an R option), `.Renviron` (sets `R_LIBS_USER` to a decoy library), a decoy library at R's default user-library path for the running R minor version, and a working directory containing `.RData`; plus `R_HOME`, `R_LIBS`, `R_LIBS_SITE` pointing at decoys and a decoy `R` executable first on `PATH`.

## Acceptance criteria

Install and provisioning (pip path)

- [ ] A1. On `linux-64`, `linux-aarch64`, and `osx-arm64` CI runners, installing the built wheel into a fresh venv and running `python -c "from pymer4 import test_install; test_install()"` succeeds. The runner's own R and conda may be present; neither is used — check: new CI job, one per platform, on PRs and pushes to `main`.
- [ ] A2. The full test suite passes against the installed wheel, not the source tree — check: in the A1 job, install `pytest`, copy `pymer4/tests` to a directory outside the checkout, run `pytest` there, and assert `pymer4.__file__` is inside the venv.
- [ ] A3. First import with no managed R provisions it automatically and writes one notice to stderr giving the download size (sum of package sizes in the R lock for the platform, in MB) and the destination path. With managed R present, import provisions nothing and makes no network request — check: test that imports with the provisioning function patched to raise.
- [ ] A4. The packages in managed R (name, version, build) equal the R lock for the platform — check: test comparing `conda-meta/` to the lock.
- [ ] A5. The R lock satisfies the R version bounds in `[tool.pixi.dependencies]` and covers exactly the three A1 platforms — check: test.
- [ ] A6. Managed R lives in a per-user cache directory keyed by the R lock's content, so two venvs with the same pymer4 version share one copy. Setting `PYMER4_CACHE_DIR` moves it. `pymer4.config.list_managed_r()` returns the managed R directories with their sizes and whether each matches the current lock; `pymer4.config.remove_stale_managed_r()` deletes those that do not — check: unit tests.
- [ ] A7. Four processes importing pymer4 simultaneously against an empty cache all succeed and leave exactly one managed R — check: test spawning four subprocesses.
- [ ] A8. A provisioning run that dies partway leaves nothing that a later import treats as complete; the next import provisions again — check: test that plants a partial directory.
- [ ] A9. If provisioning fails (no network, unwritable cache, download error, a locked package no longer on conda-forge), import raises one error stating the cause, the one-time download size from A3, and the cache path; no managed R is left behind — check: unit test with a failing fetch.
- [ ] A10. On any other platform without env R (`osx-64`, `win-64`, …), import raises an error naming the supported platforms and linking the conda install docs, with no download attempted — check: unit test patching platform detection.
- [ ] A11. Provisioning works when `import pymer4` runs inside an already-running asyncio event loop (Jupyter) — check: test importing inside `asyncio.run`.

Isolation (all install paths)

- [ ] A12. With the fake student home, after `import pymer4`: `R.home()` and every entry of `.libPaths()` are inside pymer4's R; the `.Rprofile` option is unset; the `.RData` object does not exist — check: subprocess test, run in both the pixi env (`pixi run tests`) and the A1 job.
- [ ] A13. With the fake student home and the default cache location, after provisioning and fitting an `lmer` model, no file under the fake `HOME` outside pymer4's cache directory was created or modified — check: test comparing a before/after listing with mtimes.
- [ ] A14. After R starts, pymer4 verifies `R.home()` and `.libPaths()` are inside pymer4's R and raises if not. If `rpy2` already started R before pymer4 was imported (e.g. `%load_ext rpy2.ipython` first), pymer4 raises an error telling the user to import pymer4 first — check: subprocess test doing `import rpy2.robjects; import pymer4`.

Conda/pixi path

- [ ] A15. In an environment with env R, pymer4 uses it and never provisions — check: a test in the pixi env that imports pymer4 in a subprocess with the provisioning function patched to raise.
- [ ] A16. Env R that lacks a required R package raises at import, naming the missing packages and the `conda install -c conda-forge r-<name>` command; pymer4 does not fall back to managed R — check: unit test patching the installed-package list.
- [ ] A17. The conda package's run requirements come only from `[tool.pixi.dependencies]` and do not include `py-rattler` — check: `conda-render ./conda`.
- [ ] A18. `r-tidyverse` is no longer a dependency or a `check_rlibs` requirement; `dplyr`, `tidyr`, `purrr`, `stringr`, and `tibble` are declared explicitly and present on both paths — check: `test_install` passes on both paths; test asserts those five load via `importr`.

marimo notebooks

- [ ] A23. In the pip-installed venv with an empty cache, a marimo notebook whose cell imports pymer4 and fits an `lmer` model executes without error, provisioning included — check: `marimo export html <notebook> -o out.html` in the A1 job exits 0 and the output contains the fitted estimate.
- [ ] A24. The same notebook works in marimo's sandbox mode, where marimo builds a fresh venv per notebook from inline script dependencies; a second sandboxed run reuses the managed R and downloads nothing — check: `marimo export html --sandbox` twice in the A1 job with uv pointed at the built wheel, the second with provisioning patched or network-blocked.
- [ ] A25. Importing pymer4 and fitting a model from a non-main thread succeeds (marimo's app mode may host a kernel in a thread) — check: test that does both inside `threading.Thread`.

Packaging, docs, release

- [ ] A19. `project.dependencies` lists every Python runtime dependency in `[tool.pixi.dependencies]` (every entry not starting with `r-`) with the same version bounds, plus the pip-only `py-rattler`; the wheel and sdist include the R lock — check: A1, plus a test comparing the two lists after normalizing names (lowercase, `_` → `-`) and excluding `py-rattler`.
- [ ] A20. `pixi run r-lock` regenerates the R lock for the three platforms from the R bounds in `[tool.pixi.dependencies]` — check: run it, then A4 and A5 pass on its output.
- [ ] A21. `docs/pages/installation.md` leads with pip/uv, drops the "Do NOT use pip" warning, replaces the `condacolab` Colab steps with `pip install`, and states: supported platforms, one-time download size, cache location and how to remove it, the isolation guarantee, use in Jupyter and marimo (including a sandboxed-notebook dependency header), and that adding extra R packages requires the conda/pixi install — check: `pixi run docs-build`; `human: read the page`.
- [ ] A22. Version is `0.10.0` with release notes in `docs/pages/new.md` covering: the pip install; the isolation change for conda users; that pymer4 must be imported before `rpy2` starts R; the tidyverse change — check: `human`.

## Constraints

- Existing public API keeps its signatures and behavior; `test_install()` works on both paths. The only additions are the two functions in A6.
- No setting, environment variable, or API lets pymer4 use an R other than env R or managed R. No setting disables automatic provisioning. A pre-set `R_HOME` and any `R` on `PATH` are ignored.
- Lockdown applies identically to env R and managed R, and is in place before any `importr` call. Today `pymer4/__init__.py` imports `.io` first, which starts R; `config.py`, `tidystats/*`, and `models/*` also call `importr` at import time, so all must load after lockdown.
- Managed R is installed from the R lock with no dependency solve on the user's machine.
- `rpy2` from PyPI is used in ABI mode against managed R (its macOS wheel is compiled against CRAN's R framework and cannot load otherwise).
- Supported for pip: `linux-64`, `linux-aarch64`, `osx-arm64`; Python `>=3.10`.
- Apart from user-requested outputs (e.g. `save_model`) and the OS temp directory, pymer4 and its R write only inside the cache directory.

## Not doing

- Intel macOS and Windows support.
- Letting pip users add R packages to managed R.
- Using a user's existing R under any circumstances.
- Shrinking managed R below what conda-forge `r-base` pulls in (compiler toolchain, unused Python).
- Bundling R inside wheels; webR; conda-forge feedstock work.
- marimo's browser-only WebAssembly notebooks (no `rpy2` or R there).
- Automatic deletion of old managed R environments.
- Detecting a damaged managed R beyond A8's completeness check; A14's startup error is the backstop.

## Decisions

- Provision from conda-forge with `py-rattler` — user's call — same binaries CI already tests; spiked on `osx-arm64` with the full suite passing from a plain uv venv.
- Automatic provisioning on first import, no opt-out, no CLI — user's call.
- No way to point at an external R — user's call.
- Exact pins shipped per release — user's call — pip users get the tested R builds.
- Platforms `linux-64`, `linux-aarch64`, `osx-arm64` — user's call.
- pip/uv is the recommended install; release as 0.10.0 — user's call.
- No extra R packages for pip users — user's call.
- Must work in marimo notebooks — user's call — spiked on `osx-arm64` with marimo 0.26.0: a model fits inside a marimo kernel (main thread, running event loop) and from a non-main thread.
- Drop `r-tidyverse`, declare the five packages in A18 — user's call — pymer4 never loads tidyverse; 51 of 52 tests pass without it (the one failure is `check_rlibs` itself); saves about 70 R packages, pandoc, and 65 MB of download. Lost for `make_rfunc` users: `readr`, `readxl`, `haven`, `lubridate`, `jsonlite`, `data.table`, `rmarkdown`/`knitr`, `httr`, `xml2`.
- Lockdown also applies to conda/pixi installs — my call — it is the fix for the existing leak; conda users relying on `~/.Rprofile` or a personal R library lose that.
- Importing `rpy2` and starting R before pymer4 is an error, not a warning — my call — by then R has already read the user's startup files, so the guarantee is already broken.
- `PYMER4_CACHE_DIR` override — my call — managed R is about 1.2 GB and HPC home quotas are often smaller; it changes where pymer4's R lives, not which R is used.
- Manual cleanup functions instead of automatic deletion — my call — another venv may still use an older lock.

## Open risks

- Linux is unverified end to end: `rpy2-rinterface` has no Linux wheel (sdist reportedly builds ABI-only without R), and `libR` must resolve its dependencies without `LD_LIBRARY_PATH`. A1 on Linux is the first real test; do it early.
- ABI mode passes the tests but is not benchmarked against API mode; bootstrap-heavy code is the place to look.
- First import after provisioning took 58 s on macOS in the spike (about 10 s afterwards); cause unconfirmed.
- uv/pip cache the locally built `rpy2-rinterface` wheel; confirm a cached ABI-only build keeps working after the machine's R situation changes.
- `py-rattler` is 0.x; pin a tested range. It read the current `pixi.lock` in the spike; confirm it writes and re-reads the R lock.
- Exact pins depend on conda-forge keeping those builds downloadable; a build marked broken upstream breaks provisioning for an already-released pymer4 (surfaces as A9's error).
- From a non-main thread `rpy2` warns that it cannot set R's signal handlers; the fit still succeeds, but interrupting a long R call from marimo's app mode is untested.
- Which marimo modes host the kernel in a thread versus a process is unconfirmed; A25 covers the thread case regardless.
- CI downloads 340–465 MB per platform per run unless cached.
