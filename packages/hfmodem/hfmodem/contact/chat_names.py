# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Read saved chat settings used to interoperate with VarAC and SafecomLink.

The current channel names are vchat and pchat. Older saved profiles and command
inputs used the peer application names; translate those inputs so existing
interoperability setups still select the same wire protocol and band.
"""

OLD = {'varac': 'vchat', 'scl': 'pchat', 'safecomlink': 'pchat', 'hfmodem-chat/1': 'achat'}


def current(name):
    """`name` in today's spelling; an old prefix keeps the band after it."""
    if name in OLD:
        return OLD[name]
    for old, new in OLD.items():
        band = name.removeprefix(old)
        if band != name and (band.isdigit() or band == 'BAND'):
            return new + band
    return name
