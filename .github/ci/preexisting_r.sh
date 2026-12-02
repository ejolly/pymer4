#!/usr/bin/env bash
# Sets up, and later checks, a personal R setup like a student's who already
# uses R and RStudio, on a machine that has its own R installed.
#
#     bash .github/ci/preexisting_r.sh setup    # before installing pymer4
#     bash .github/ci/preexisting_r.sh verify   # after running pymer4
#
# `setup` gives the existing R a personal package library holding broken
# copies of lme4 and Matrix, a ~/.Rprofile and a ~/.Renviron. If pymer4's R
# ever picked up that library, loading lme4 would fail and the tests with it.
# `verify` checks that pymer4 left all of it exactly as it was.
set -euo pipefail

STATE="$HOME/.pymer4-ci-preexisting-r"
RPROFILE_MARKER="$HOME/pymer4-ci-rprofile-ran"

# The person's own R, ignoring startup files so this script does not trip
# the marker it plants
own_r() { Rscript --vanilla -e "$1"; }

snapshot_library() {
    # every file in the personal library with its size and modification time
    find "$1" -type f -exec ls -ln {} + | awk '{print $5, $6, $7, $8, $9}' | sort
}

case "${1:-}" in
setup)
    command -v Rscript >/dev/null || { echo "this job needs R installed first"; exit 1; }
    mkdir -p "$STATE"

    own_r 'cat(R.home())' > "$STATE/r-home"
    USER_LIBRARY="$(own_r 'cat(path.expand(Sys.getenv("R_LIBS_USER")))')"
    echo "$USER_LIBRARY" > "$STATE/user-library"
    echo "Existing R: $(cat "$STATE/r-home")"
    echo "Personal library: $USER_LIBRARY"

    # Broken stand-ins for packages pymer4 depends on
    for package in lme4 Matrix; do
        mkdir -p "$USER_LIBRARY/$package"
        printf 'Package: %s\nVersion: 0.0.1\nNote: broken on purpose by pymer4 CI\n' \
            "$package" > "$USER_LIBRARY/$package/DESCRIPTION"
    done
    snapshot_library "$USER_LIBRARY" > "$STATE/library-before"

    echo "R_LIBS_USER=$USER_LIBRARY" > "$HOME/.Renviron"
    echo "PYMER4_CI_LEAKED_RENVIRON=yes" >> "$HOME/.Renviron"
    echo "file.create('$RPROFILE_MARKER')" > "$HOME/.Rprofile"
    cksum "$HOME/.Renviron" "$HOME/.Rprofile" > "$STATE/startup-files-before"
    rm -f "$RPROFILE_MARKER"

    # Confirm the trap works: the person's own R does see the broken package
    own_r_library_paths="$(Rscript -e 'cat(.libPaths(), sep="\n")')"
    echo "$own_r_library_paths" | grep -qxF "$USER_LIBRARY" \
        || { echo "setup failed: the existing R does not use its personal library"; exit 1; }
    [ -e "$RPROFILE_MARKER" ] \
        || { echo "setup failed: the existing R does not run ~/.Rprofile"; exit 1; }
    rm -f "$RPROFILE_MARKER"
    echo "Personal R setup is in place"
    ;;

verify)
    USER_LIBRARY="$(cat "$STATE/user-library")"
    failed=0

    if [ -e "$RPROFILE_MARKER" ]; then
        echo "FAIL: ~/.Rprofile was run while pymer4 was in use"
        failed=1
    fi
    if ! snapshot_library "$USER_LIBRARY" | diff - "$STATE/library-before"; then
        echo "FAIL: the personal R library changed"
        failed=1
    fi
    if ! cksum "$HOME/.Renviron" "$HOME/.Rprofile" | diff - "$STATE/startup-files-before"; then
        echo "FAIL: ~/.Renviron or ~/.Rprofile changed"
        failed=1
    fi
    if [ "$(own_r 'cat(R.home())')" != "$(cat "$STATE/r-home")" ]; then
        echo "FAIL: the existing R moved or was replaced"
        failed=1
    fi
    if ! own_r 'library(stats); cat("existing R still works\n")'; then
        echo "FAIL: the existing R no longer runs"
        failed=1
    fi

    [ "$failed" = "0" ] || exit 1
    echo "The existing R and its personal setup are untouched"
    ;;

*)
    echo "usage: $0 setup|verify"
    exit 2
    ;;
esac
