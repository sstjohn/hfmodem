# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Two RTTY stations on one simulated channel in real time: ours, served to the station page,
and another that the test operates."""
from __future__ import annotations

import json
import socket
import threading
import time

from hfmodem.lanner import page
from hfmodem.tests.lanner.air import Air, retire, station

STEP_S = .01


class OnAir:
    """The channel, moved on by a thread, and the two sessions on it."""

    def __init__(self, root, mycall='N0TST', theirs='N1AAA', contest=None):
        self.air = Air()
        self.ours = station(self.air, mycall, root / 'ours')
        self.theirs = station(self.air, theirs, root / 'theirs')
        self.ours.grid, self.ours.dial_hz, self.ours.log.contest = 'EN52', 14_080_000, contest
        self.closing, self.code = threading.Event(), None
        self.threads = [threading.Thread(target=self._move, daemon=True),
                        threading.Thread(target=self._serve, daemon=True)]
        self.theirs.start()
        for thread in self.threads:
            thread.start()

    def _move(self):
        began, steps = time.monotonic(), 0
        while not self.closing.is_set():
            self.air.step(round(STEP_S * 48000))
            steps += 1
            time.sleep(max(0, began + steps * STEP_S - time.monotonic()))

    def _serve(self):
        self.code = page.run(self.ours)

    def send(self, text):
        """The other station's over, whole."""
        for ch in text:
            self.theirs.type(ch)
        self.theirs.turn_over()
        while self.theirs.state != 'rx':
            time.sleep(.05)

    def close(self):
        with socket.create_connection(('127.0.0.1', self.port['port'])) as asked:
            asked.sendall(json.dumps(dict(do='leave', token=self.port['token'])).encode() + b'\n')
            asked.recv(100)
        self.threads[1].join(5)
        self.closing.set()
        self.threads[0].join(5)
        retire(self.ours)
        retire(self.theirs)

    @property
    def port(self):
        while not page.announcement().exists():
            time.sleep(.02)
        return json.loads(page.announcement().read_text())
