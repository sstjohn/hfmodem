#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ongoing compatibility tests between open VARA implementations: pair or peer-free selftest."""
from pathlib import Path

from interop_kit import command_line

if __name__ == '__main__':
    raise SystemExit(command_line(__doc__, Path(__file__).resolve().parent, ('pair',)))
