# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The callsigns a VARA host takes."""
from __future__ import annotations

_LETTER_SSIDS = "TRXL"


def _ssid_code(ssid: str) -> int | None:
    """The 6-bit code of an SSID: 1 to 19, ``T``/``R``/``X``/``L`` as 16 to 19."""
    if len(ssid) == 1 and ssid in _LETTER_SSIDS:
        return 16 + _LETTER_SSIDS.index(ssid)
    return int(ssid) if ssid.isascii() and ssid.isdigit() and 1 <= int(ssid) <= 19 else None


def valid_callsign(call: str) -> bool:
    """A call the host takes: one to eight letters and digits, and an SSID of
    1 to 19 or T, R, X or L, following the MYCALL grammar."""
    base, dash, ssid = call.upper().partition("-")
    return (0 < len(base) <= 8 and base.isascii() and base.isalnum()
            and (not dash or _ssid_code(ssid) is not None))
