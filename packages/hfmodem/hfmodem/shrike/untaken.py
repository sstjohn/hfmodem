# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stations that called, were granted PACTOR-3 and took none of our packets in it.

Such a station still reads our PACTOR-3 acknowledgements, so the link stands and
only what we send is lost. PACTOR-3 cannot be left for PACTOR-2 inside a contact,
so the next one starts in PACTOR-2.
"""
import json
import os
import time
from contextlib import suppress

KEPT_S = 24 * 3600
#: One whole request for the turn.
TRIES = 3


class UntakenP3:
    def __init__(self, path, *, clock=time.time):
        self.path, self.clock = path, clock

    def _read(self):
        try:
            rows = json.loads(self.path.read_text(encoding='utf-8'))
            return {call: at for call, at in rows.items() if 0 <= self.clock() - at < KEPT_S}
        except (OSError, ValueError, AttributeError, TypeError):
            return {}

    def holds(self, call):
        return bool(call) and call.upper() in self._read()

    def settle(self, call, *, called, keyed, taken):
        """What one contact showed: any packet taken clears `call`."""
        rows = self._read()
        if taken:
            if rows.pop(call.upper(), None) is None:
                return
        elif called and keyed >= TRIES:
            rows[call.upper()] = self.clock()
        else:
            return
        fresh = self.path.with_suffix('.new')
        with suppress(OSError):
            fresh.write_text(json.dumps(rows), encoding='utf-8')
            os.replace(fresh, self.path)
