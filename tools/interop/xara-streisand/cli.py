#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA compatibility tests with xara-streisand: setup, pair or peer-free selftest."""
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
from interop_kit import command_line

if __name__ == '__main__':
    raise SystemExit(command_line(__doc__, Path(__file__).resolve().parent, ('pair',)))
