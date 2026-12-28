# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The trained nets of caracara, hfmodem's FreeDV voice mode."""
from pathlib import Path

__version__ = "1.0.0"


def path() -> Path:
    """The nets, one .npz file for receiving and sending."""
    return Path(__file__).with_name("caracara.npz")
