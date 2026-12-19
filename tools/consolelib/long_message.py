# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Operator-selected lorem text for long delivery tests.

Keep this independent of live documentation, local files and station secrets.
Changes to the text deliberately change the measured B2F compressed size.
"""
from pathlib import Path

PROSE = Path(__file__).with_name('lorem-body.txt').read_text(encoding='ascii')
