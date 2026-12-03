#!/usr/bin/env bash
# Checks that pymer4 works when installed with pip into a plain virtual
# environment: no conda, no pixi, and no R other than the one pymer4 downloads.
#
# Run from the repository root. Needs `uv`. Used by
# .github/workflows/pip-install.yml and runnable locally:
#
#     bash .github/ci/pip_install_check.sh
#
# PYTHON_VERSION picks the Python to test (default 3.12).
# EXISTING_R=existing-R adds checks for a machine that already has its own R,
# prepared with `.github/ci/preexisting_r.sh setup`.
set -euo pipefail

REPO="$(pwd)"
WORK="$(mktemp -d)"
# marimo and R are both unhappy with symlinked temp paths on macOS
WORK="$(cd "$WORK" && pwd -P)"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
EXPECTED="PYMER4_OK 10.467"
NOTICE="pymer4: downloading R"

step() { printf '\n=== %s ===\n' "$1"; }

step "Build the wheel and install it into a fresh virtual environment"
uv build --wheel --out-dir "$WORK/dist"
uv venv --python "$PYTHON_VERSION" "$WORK/venv"
uv pip install --python "$WORK/venv/bin/python" "$WORK"/dist/pymer4-*.whl pytest marimo
PYTHON="$WORK/venv/bin/python"
MARIMO="$WORK/venv/bin/marimo"

# rpy2 from PyPI is built against whichever R is on the machine, and on Linux
# its build runs that R. pymer4 uses the rpy2 that comes with its own R instead.
if uv pip show --python "$PYTHON" rpy2 rpy2-rinterface > /dev/null 2>&1; then
    echo "installing pymer4 pulled in rpy2 from PyPI"
    exit 1
fi
if [ "${EXISTING_R:-}" = "existing-R" ] && [ -e "$HOME/pymer4-ci-rprofile-ran" ]; then
    echo "installing pymer4 ran the existing R (and its ~/.Rprofile)"
    exit 1
fi

# Everything below runs outside the checkout so the installed wheel is what
# gets imported, never the source tree
cd "$WORK"

step "pymer4 is imported from the virtual environment"
"$PYTHON" - "$WORK/venv" <<'PY'
import sys
import pymer4
assert pymer4.__file__.startswith(sys.argv[1]), pymer4.__file__
print(pymer4.__file__)
PY

step "test_install() passes (first import downloads R)"
"$PYTHON" -c "from pymer4 import test_install; test_install()"

if [ "${EXISTING_R:-}" = "existing-R" ]; then
    step "pymer4 ignores the R that is already installed"
    EXISTING_R_HOME="$(Rscript --vanilla -e 'cat(R.home())')"
    EXISTING_R_LIBRARY="$(Rscript --vanilla -e 'cat(path.expand(Sys.getenv("R_LIBS_USER")))')"
    "$PYTHON" - "$EXISTING_R_HOME" "$EXISTING_R_LIBRARY" <<'PY'
import os
import sys

import pymer4  # noqa: F401
import rpy2.robjects as ro
from pymer4 import r_startup

existing_r_home, existing_r_library = (os.path.realpath(path) for path in sys.argv[1:])
pymer4_r_home = os.path.realpath(ro.r("R.home()")[0])
library_paths = [os.path.realpath(path) for path in ro.r(".libPaths()")]
lme4_version = ro.r("as.character(packageVersion('lme4'))")[0]
print("existing R:  ", existing_r_home)
print("pymer4's R:  ", pymer4_r_home)
print("libraries:   ", library_paths)
print("lme4 version:", lme4_version)

assert pymer4_r_home == os.path.realpath(r_startup.R_HOME)
assert pymer4_r_home != existing_r_home
assert not pymer4_r_home.startswith(existing_r_home + os.sep)
assert existing_r_library not in library_paths
# the personal library holds a broken lme4 0.0.1
assert lme4_version != "0.0.1"
assert ro.r("Sys.getenv('PYMER4_CI_LEAKED_RENVIRON')")[0] == ""
PY
fi

step "Works when other compiled libraries are imported before pymer4"
# On Linux these load the system's C++ runtime first; pymer4's R must still
# load its own compiled packages afterwards
"$PYTHON" - <<'PY'
import pyarrow, pandas, sklearn, numpy  # noqa: F401
from pymer4 import load_dataset
from pymer4.models import lmer
model = lmer("Reaction ~ Days + (Days | Subject)", data=load_dataset("sleep"))
model.fit()
assert abs(model.result_fit["estimate"][1] - 10.467) < 1e-3
print("ok")
PY

step "Full test suite against the installed wheel"
cp -r "$REPO/pymer4/tests" "$WORK/tests"
PYMER4_TEST_PROVISION=1 "$PYTHON" -m pytest "$WORK/tests" -q

# marimo writes session files beside the notebook, so run a copy
cp "$REPO/.github/ci/marimo_lmer.py" "$WORK/marimo_lmer.py"

step "marimo notebook with an empty cache: downloads R and fits a model"
PYMER4_CACHE_DIR="$WORK/marimo-cache" \
    "$MARIMO" export html "$WORK/marimo_lmer.py" -o "$WORK/marimo.html" \
    > "$WORK/marimo.log" 2>&1 || { cat "$WORK/marimo.log"; exit 1; }
grep -q "$EXPECTED" "$WORK/marimo.html"

step "marimo sandbox: each run gets a fresh environment but shares one R"
BUILT_VERSION="$("$PYTHON" -c "from importlib.metadata import version; print(version('pymer4'))")"
export UV_FIND_LINKS="$WORK/dist"
# without this the sandbox picks the newest Python on the machine, which can be
# a pre-release that the dependencies have no wheels for yet
export UV_PYTHON="$PYTHON_VERSION"
export PYMER4_CACHE_DIR="$WORK/sandbox-cache"
for run in first second; do
    "$MARIMO" export html --sandbox "$WORK/marimo_lmer.py" \
        -o "$WORK/sandbox-$run.html" > "$WORK/sandbox-$run.log" 2>&1 \
        || { cat "$WORK/sandbox-$run.log"; exit 1; }
    grep -q "$EXPECTED" "$WORK/sandbox-$run.html"
    # the sandbox must have installed the wheel built above, not one from PyPI
    grep -q "PYMER4_VERSION $BUILT_VERSION" "$WORK/sandbox-$run.html"
done
grep -q "$NOTICE" "$WORK/sandbox-first.log" "$WORK/sandbox-first.html"
if grep -q "$NOTICE" "$WORK/sandbox-second.log" "$WORK/sandbox-second.html"; then
    echo "the second sandboxed run downloaded R again"
    exit 1
fi
managed_r_count="$(find "$WORK/sandbox-cache" -maxdepth 1 -type d -name 'r-*' | wc -l | tr -d ' ')"
if [ "$managed_r_count" != "1" ]; then
    echo "expected exactly one managed R in the sandbox cache, found $managed_r_count"
    exit 1
fi

step "All pip install checks passed"
