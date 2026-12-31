#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT=$PWD
PYTHON=${PYTHON:-python}

usage() {
    echo "Usage: $0 {install|test [PYTEST_ARGS...]|tables DIR|build [DIST]|check-dist [DIST]|smoke [DIST]|lock}" >&2
    exit 2
}

check_dist() {
    "$PYTHON" "$ROOT/publish/wheel_matrix.py" "$1" \
        --profile "${HFMODEM_WHEEL_PROFILE:-pure}" \
        ${HFMODEM_WHEEL_PLATFORM:+--platform "$HFMODEM_WHEEL_PLATFORM"}
}

# auditwheel refuses a wheel that needs newer system symbols than its tag promises.
audit_linux() {
    local wheels=("$1"/*-linux_*.whl)
    auditwheel repair --plat "$HFMODEM_WHEEL_PLATFORM" --only-plat --wheel-dir "$1" "${wheels[@]}"
    rm "${wheels[@]}"
}

smoke() (
    local dist=$1 scratch venv_python
    dist=$(cd "$dist" && pwd)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    # A checkout on PYTHONPATH would satisfy pip and hide the wheels under test.
    unset PYTHONPATH
    "$PYTHON" -m venv "$scratch/venv"
    venv_python="$scratch/venv/bin/python"
    if [[ -f "$scratch/venv/Scripts/python.exe" ]]; then
        venv_python="$scratch/venv/Scripts/python.exe"
    fi
    "$venv_python" -m pip install -c "$ROOT/publish/ci/constraints.txt" "$dist"/*/*.whl
    cd "$scratch"
    if [[ ${HFMODEM_WHEEL_PROFILE:-pure} == native ]]; then
        "$venv_python" -I -c "from hfmodem.core import native_capabilities as n; n.require_station()"
        "$venv_python" -m pip install -c "$ROOT/publish/ci/constraints.txt" pytest pytest-xdist
        "$venv_python" -I -m pytest --noconftest --import-mode=importlib -c "$ROOT/pyproject.toml" -q -n 0 \
            "$ROOT/publish/ci/native_wheel_tests.py"
        "$venv_python" -I - <<'PY'
import hfmodem
import hfhost
import creance.monitor
from hfmodem.kestrel.banks import fit
from hfmodem.shrike import p4longnative
for module in (hfmodem, hfhost, creance, p4longnative, fit):
    print(module.__name__, getattr(module, "__version__", None), module.__file__)
PY
    else
    "$venv_python" -I - <<'PY'
import hfmodem
import hfhost
import creance.monitor
from hfmodem.kestrel.banks import fit
from hfmodem.shrike import p4longnative

assert p4longnative.backend is None, p4longnative.backend
assert fit.backend is None, fit.backend
for module in (hfmodem, hfhost, creance, p4longnative, fit):
    print(module.__name__, getattr(module, "__version__", None), module.__file__)
PY
    fi
    "$venv_python" -I -m creance.cli monitor --help
    "$venv_python" -I -c "from importlib.util import find_spec; from hfmodem.caracara import weights; assert find_spec('torch') is None; weights.load(weights.place())"
    # What a user gets: no compiler, and nothing generated beforehand.
    HFMODEM_C2_CACHE="$scratch/no-c2-cache" CC=no-compiler "$venv_python" -I - <<'PY'
import os
from hfmodem.core import native_capabilities
from hfmodem.shrike import p4c2, p4c2generated

# A build-only dispatch can check a tag from before wheels carried the tables.
if hasattr(p4c2generated, "packaged"):
    ladder = native_capabilities.report()["p4_speed_ladder"]
    assert ladder["max_speedlevel"] == 10 and set(ladder["packaged"].values()) == {"yes"}, ladder
    for size in p4c2generated.DEFAULT_SIZES:
        p4c2.validate(p4c2.permutation(size), size)
    assert not os.path.exists(os.environ["HFMODEM_C2_CACHE"])
    print("PACTOR-4 SL6-10 tables:", ladder["packaged"])

from importlib.util import find_spec
if find_spec("hfmodem.kahu"):
    import json
    from hfmodem.kahu import tables
    if hasattr(tables, "PACKAGED"):
        assert tables._verified(json.loads(tables.PACKAGED.read_bytes())) == tables.load()
PY
)

lock() (
    local scratch
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    "$PYTHON" -m venv "$scratch/venv"
    echo 'torch<0' > "$scratch/no-training.txt"
    HFMODEM_PURE=1 "$scratch/venv/bin/python" -m pip install -c "$scratch/no-training.txt" \
        -e 'packages/hfhost[dev]' -e 'packages/hfmodem[dev,caracara]' -e 'packages/creance[dev]' -e packages/hfcaracara \
        pytest-xdist build twine
    "$scratch/venv/bin/python" -m pip freeze --exclude-editable > "$scratch/freeze.txt"
    "$scratch/venv/bin/python" - "$scratch/freeze.txt" <<'PY'
from pathlib import Path
import re
import sys

lines = Path(sys.argv[1]).read_text().splitlines()
pins = [line for line in lines if not re.match(r"(hfhost|hfmodem|creance|hfcaracara)\b", line, re.I)]
Path("publish/ci/constraints.txt").write_text(
    # REUSE-IgnoreStart
    "# SPDX-License-Identifier: AGPL-3.0-only\n"
    "# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)\n"
    # REUSE-IgnoreEnd
    "# Regenerate: publish/ci/release-check.sh lock (on Linux x86-64, Python 3.13).\n"
    "torch<0  # Training only.\n"
    + "\n".join(pins) + "\n"
)
PY
)

[[ $# -ge 1 ]] || usage
command=$1
shift
case "$command" in
    install)
        [[ $# -eq 0 ]] || usage
        # Exercise the required kernels shipped by the default installation.
        export HFMODEM_NATIVE=1 HFMODEM_PURE=0
        "$PYTHON" -m pip install -c publish/ci/constraints.txt \
            -e 'packages/hfhost[dev]' -e 'packages/hfmodem[dev,caracara]' \
            -e 'packages/creance[dev]' -e packages/hfcaracara pytest-xdist
        ;;
    test)
        export HFMODEM_NATIVE=1 HFMODEM_PURE=0
        # Coexist participants run with a private HOME.
        export HFMODEM_C2_CACHE="${HFMODEM_C2_CACHE:-$HOME/.cache/hfmodem/c2}"
        # The hermetic test guard refuses the compiler these tables need.
        nice -n 19 "$PYTHON" -m hfmodem.shrike.p4c2generated --all --timeout 1800 || {
            echo 'C2 permutation generation failed; no release tests ran' >&2
            exit 1
        }
        nice -n 19 "$PYTHON" -c 'from hfmodem.kahu import tables; tables.load()' || {
            echo 'Ion HF table generation failed; no release tests ran' >&2
            exit 1
        }
        selection='not slow and not realtime and not wall_clock and not corpus and not hardware and not ardopcf'
        failed=0
        nice -n 19 "$PYTHON" -m pytest -c pyproject.toml -q -n "${RELEASE_CHECK_WORKERS:-auto}" --dist worksteal --durations=50 \
            ${RELEASE_CHECK_SHARD:+"--shard=$RELEASE_CHECK_SHARD"} \
            -m "$selection" --ignore packages/hfmodem/hfmodem/tests/coexist packages "$@" || {
            echo 'Release test step (a) failed (packages)' >&2
            failed=1
        }
        if [[ ${RELEASE_CHECK_SHARD:-1/1} == 1/* ]]; then
            nice -n 19 "$PYTHON" -m pytest -c pyproject.toml -q -n 0 --durations=50 \
                -m "$selection" packages/hfmodem/hfmodem/tests/coexist "$@" || {
                echo 'Release test step (b) failed (coexist)' >&2
                failed=1
            }
        fi
        exit "$failed"
        ;;
    tables)
        [[ $# -eq 1 ]] || usage
        "$PYTHON" -m pip install -c publish/ci/constraints.txt numpy
        "$PYTHON" packages/hfmodem/native/c2_tables.py --package "$1" --timeout 1800
        "$PYTHON" packages/hfmodem/native/c2_tables.py --ion "$1/ion.json"
        ;;
    build)
        [[ $# -le 1 ]] || usage
        dist=${1:-dist}
        "$PYTHON" -m pip install -c publish/ci/constraints.txt build twine
        for p in hfhost hfmodem creance hfcaracara; do
            if [[ $p == hfmodem && ${HFMODEM_WHEEL_PROFILE:-pure} == native ]]; then
                HFMODEM_NATIVE=1 HFMODEM_PURE=0 "$PYTHON" -m build "packages/$p" --outdir "$dist/$p"
                [[ ${HFMODEM_WHEEL_PLATFORM:-} != manylinux_* ]] || audit_linux "$dist/$p"
            else
                HFMODEM_PURE=1 "$PYTHON" -m build "packages/$p" --outdir "$dist/$p"
            fi
        done
        "$PYTHON" -m twine check --strict "$dist"/*/*
        check_dist "$dist"
        smoke "$dist"
        ;;
    check-dist)
        [[ $# -le 1 ]] || usage
        check_dist "${1:-dist}"
        ;;
    smoke)
        [[ $# -le 1 ]] || usage
        smoke "${1:-dist}"
        ;;
    lock)
        [[ $# -eq 0 ]] || usage
        lock
        ;;
    *) usage ;;
esac
