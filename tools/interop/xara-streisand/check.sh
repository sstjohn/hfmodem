#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
set -euo pipefail
here=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
python="${HFMODEM_INTEROP_PYTHON:-python3}"
# Only this exact in-tree layout may use a checkout environment. Standalone
# kits use PATH or the explicit override, never an enclosing tree's venv.
root=$(cd -P -- "$here/../../.." && pwd -P)
if [[ -z "${HFMODEM_INTEROP_PYTHON:-}" && "$here" == "$root/tools/interop/xara-streisand" &&
      -f "$root/packages/hfmodem/pyproject.toml" ]]; then
    if [[ -x "$root/.venv/bin/python" ]]; then
        python="$root/.venv/bin/python"
    elif [[ "$(git -C "$root" rev-parse --show-toplevel 2>/dev/null || true)" == "$root" ]]; then
        # Linked worktrees may share the real checkout's prepared environment.
        common=$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)
        if [[ -x "$(dirname -- "$common")/.venv/bin/python" ]]; then
            python="$(dirname -- "$common")/.venv/bin/python"
        fi
    fi
fi
exec "$python" "$here/cli.py" "$@"
