# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Identification on Winlink offer turns."""


class LinkIdentification:
    def __init__(self, call, target, *, since, interval, confirmed, clock):
        self.line = f'; {target.upper()} DE {call.upper()}'
        self.since, self.interval = since, interval
        self._confirmed, self._clock = confirmed, clock
        self.pending_end = None

    def start(self):
        if self.since is None:
            self.since = self._clock()

    def confirm(self):
        if self.pending_end is not None and self._confirmed() >= self.pending_end:
            self.since = self._clock()
            self.pending_end = None

    def due(self) -> bool:
        return (self.pending_end is None and self.since is not None
                and self._clock() - self.since >= self.interval)
