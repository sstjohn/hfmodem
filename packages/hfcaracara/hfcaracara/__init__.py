# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The trained nets of caracara for RADE V2, NORA V2 and PACE V1."""
from pathlib import Path

__version__ = "1.1.0"


def path() -> Path:
    """The nets, one .npz file for receiving and sending."""
    return Path(__file__).with_name("caracara.npz")
