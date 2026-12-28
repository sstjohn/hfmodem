#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/hfmodem-cargo}"

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$ROOT/.venv/bin/python" ]]; then
        PYTHON="$ROOT/.venv/bin/python"
    else
        PYTHON=python3
        if COMMON_DIR="$(git -C "$SCRIPT_DIR" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"; then
            MAIN="$(dirname "$COMMON_DIR")"
            if [[ -x "$MAIN/.venv/bin/python" ]]; then
                PYTHON="$MAIN/.venv/bin/python"
            fi
        fi
    fi
fi

# One "kind crate module-path library" line per target in native/targets.toml.
targets="$("$PYTHON" -c '
import sys, tomllib
with open(sys.argv[1], "rb") as declarations:
    for target in tomllib.load(declarations).values():
        print(target["kind"], target["crate"], target["module"].replace(".", "/"), target.get("library", "-"))
' "$SCRIPT_DIR/native/targets.toml")"

(
    cd "$SCRIPT_DIR"
    HFMODEM_NATIVE=1 "$PYTHON" setup.py build_rust --inplace --release
    "$PYTHON" hfmodem/goshawk/opening.py hfmodem/goshawk/_opening.py
)
if [[ "$(uname -s)" == Darwin ]]; then
    suffix=dylib
else
    suffix=so
fi
while read -r kind crate module library; do
    if [[ "$kind" == pyo3 ]]; then
        for artifact in "$SCRIPT_DIR/$module"*.so; do
            printf 'Built %s\n' "$artifact"
        done
        continue
    fi
    cargo build --offline --release --locked --manifest-path "$SCRIPT_DIR/$crate/Cargo.toml"
    library=lib$library.$suffix
    destination="$SCRIPT_DIR/$crate/target/release"
    mkdir -p "$destination"
    cp "$CARGO_TARGET_DIR/release/$library" "$destination/$library"
    printf 'Built %s\n' "$destination/$library"
done <<< "$targets"

# Prewarm Aether and Mercury before the first frame. Without C2 tables PACTOR-4 stops at SL5.
(
    cd "$SCRIPT_DIR"
    "$PYTHON" -m hfmodem.kite.patterns
    "$PYTHON" -m hfmodem.osprey.coding
    "$PYTHON" native/c2_tables.py --ion hfmodem/kahu/assets/tables.json || echo 'Ion HF has no tables.' >&2
    "$PYTHON" -m hfmodem.shrike.p4c2generated --package hfmodem/shrike/assets --timeout 1800
)
