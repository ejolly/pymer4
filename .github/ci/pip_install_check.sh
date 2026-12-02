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
BUILT_VERSION="$("$PYTHON" -c "import pymer4; print(pymer4.__version__)")"
export UV_FIND_LINKS="$WORK/dist"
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
