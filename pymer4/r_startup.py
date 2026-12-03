"""Starts pymer4's R so that it is isolated from any other R on the machine.

``start_r()`` runs once, as the first thing ``import pymer4`` does. It picks
pymer4's R (see ``r_env``), tells R to ignore every personal R setting, starts
R through ``rpy2``, and then checks that nothing leaked in.

A person's own R setup is never read or changed: not their R installation,
their package library, ``~/.Rprofile``, ``~/.Renviron``, or a saved workspace
(``.RData``).
"""

import os
import sys
import threading
from pathlib import Path

from . import r_env
from .r_env import RSetupError

# The R_HOME pymer4 is using; None until start_r() succeeds
R_HOME = None

# R command-line options that stop it reading personal and site startup files
# and saved workspaces. The first item is the program name rpy2 expects.
R_INIT_OPTIONS = (
    "rpy2",
    "--quiet",
    "--no-save",
    "--no-restore",
    "--no-environ",
    "--no-init-file",
    "--no-site-file",
)

# The options above are not enough on their own: without R_LIBS_USER set, R
# still adds a personal library at its default location to the search path.
ENVIRONMENT_TO_SET = {
    "R_ENVIRON_USER": "",
    "R_PROFILE_USER": "",
    "R_LIBS_USER": "NULL",
}
# Variables that would point R at other libraries, startup files, or another
# R installation's folders. Some arrive from places people do not expect: HPC
# modules set R_PROFILE / R_ENVIRON, and a terminal inside RStudio exports the
# R_*_DIR variables of RStudio's own R. The startup options above only cover
# the R inside this process, but rpy2 also launches helper R processes, which
# read these variables too.
ENVIRONMENT_TO_REMOVE = (
    "R_LIBS",
    "R_LIBS_SITE",
    "R_PROFILE",
    "R_ENVIRON",
    "R_DEFAULT_PACKAGES",
    "R_SHARE_DIR",
    "R_INCLUDE_DIR",
    "R_DOC_DIR",
    "R_ARCH",
    "R_TRANSLATIONS",
    # Rscript uses RHOME in place of R_HOME
    "RHOME",
    # R's own startup code runs the file this names, in every R session
    "R_TESTS",
)

_start_lock = threading.Lock()


def start_r():
    """Start pymer4's isolated R. Does nothing if it has already started.

    Raises:
        RSetupError: if rpy2 started R before pymer4 could isolate it, if R
            cannot be set up, or if R ends up using anything outside pymer4's
            own R installation
    """
    global R_HOME
    with _start_lock:
        if R_HOME is not None:
            return

        # rpy2 decides which R to use the moment this module is imported, so
        # if it is already loaded pymer4 is too late to choose and isolate R
        if "rpy2.rinterface_lib.openrlib" in sys.modules:
            raise RSetupError(
                "rpy2 was loaded before pymer4, so R may already have read your "
                "personal R settings. Restart Python and import pymer4 before rpy2 "
                "(including before `%load_ext rpy2.ipython`)."
            )

        r_home, is_managed = r_env.ensure_r()
        _lock_down_environment(r_home, is_managed)
        if is_managed:
            # pip installs do not include rpy2; use the one that came with R
            rpy2_path = r_env.managed_rpy2_path(r_env.managed_r_prefix())
            sys.path.insert(0, str(rpy2_path))

        import rpy2.rinterface_lib.embedded as embedded

        embedded.set_initoptions(R_INIT_OPTIONS)

        import rpy2.robjects as ro  # starts R

        _verify_isolation(ro, r_home)
        R_HOME = r_home


def _lock_down_environment(r_home, is_managed):
    """Point rpy2 at pymer4's R and hide personal R settings from it.

    Child processes inherit these variables, so worker processes, the helper
    R processes rpy2 launches, and any R started from this Python session are
    isolated the same way.
    """
    os.environ["R_HOME"] = str(r_home)
    os.environ.update(ENVIRONMENT_TO_SET)
    for name in ENVIRONMENT_TO_REMOVE:
        os.environ.pop(name, None)
    if is_managed or not r_env.rpy2_is_conda_package():
        # rpy2's compiled interface from PyPI is built against a different R
        # and would load that one. Load pymer4's R at runtime instead. Only
        # rpy2 from conda is built against the environment's own R.
        os.environ["RPY2_CFFI_MODE"] = "ABI"


def _verify_isolation(ro, r_home):
    """Raise RSetupError unless R is running entirely from ``r_home``."""
    expected = Path(r_home).resolve()
    running_r_home = Path(ro.r("R.home()")[0]).resolve()
    used_paths = [Path(path).resolve() for path in ro.r(".libPaths()")]
    for part in ("share", "include", "doc"):
        used_paths.append(Path(ro.r(f"R.home('{part}')")[0]).resolve())

    outside = [str(path) for path in used_paths if not path.is_relative_to(expected)]
    if running_r_home != expected or outside:
        raise RSetupError(
            "pymer4's R is not isolated from other R installations. "
            f"Expected R at {expected} but it is running from {running_r_home}"
            + (f" and using files from: {', '.join(outside)}" if outside else "")
            + ". Restart Python and import pymer4 before any other package that uses R."
        )
