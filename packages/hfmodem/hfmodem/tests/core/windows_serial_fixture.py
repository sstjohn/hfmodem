# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Emulated CAT receipt driver, shared by native child acceptance only."""
import ctypes
import threading
import time
from types import SimpleNamespace
from hfmodem.core import windeadman
from hfmodem.core.x6100_pc import Receipt, X6100PcCat


def armed_watchdog(seconds=60, *, native=True):
    """Emulated protection: an unstarted watchdog, by default holding a live deadline."""
    watchdog = windeadman.Watchdog.__new__(windeadman.Watchdog)
    watchdog._deadline_lock = threading.RLock()
    watchdog._backstop = SimpleNamespace() if native else None
    watchdog._word, watchdog._permit = ctypes.c_uint64(), ctypes.c_uint64()
    watchdog._clock = lambda: 100
    if seconds:
        watchdog.arm(seconds)
    return watchdog


class Line:
    """A fake helper with independent receipts for the core's OFF retry ladder."""
    asynchronous = True
    released_low = None

    def __init__(self, events):
        self.events, self.receipts, self.state = events, {}, None
        self.on_outcome, self.off_outcome = 'accepted', 'accepted'
        self.on_delay = self.off_delay = 0
        self.off_outcomes = []
        self.threads = []

    def submit(self, on, generation):
        prior = [r for (g, direction, _), r in self.receipts.items()
                 if g == generation and direction == on]
        if prior and (on or not prior[-1].done or prior[-1].state == 'accepted' or len(prior) == 3):
            return prior[-1]
        self.events.append(('ON' if on else 'OFF', time.monotonic()))
        receipt = Receipt(generation, on, attempt=len(prior), submitted=time.monotonic())
        self.receipts[generation, on, receipt.attempt] = receipt
        outcome = (self.on_outcome if on else
                   self.off_outcomes.pop(0) if self.off_outcomes else self.off_outcome)
        delay = self.on_delay if on else self.off_delay
        def complete():
            if delay:
                time.sleep(delay)
            if receipt.done:
                return
            if outcome == 'accepted':
                self.state = on
            self.events.append(('receipt_ON' if on else 'receipt_OFF', time.monotonic()))
            receipt.update(outcome, 'fake helper')
        if delay:
            thread = threading.Thread(target=complete)
            self.threads.append(thread)
            thread.start()
        else:
            complete()
        return receipt

    def join(self):
        for thread in self.threads:
            thread.join(2)
            assert not thread.is_alive()

    def sense(self):
        return self.state

    def release(self):
        self.events.append(('release', time.monotonic()))


class Owner(X6100PcCat):
    """X6100PcCat's own quiet-window policy over a fake wire: every ordinary read
    is counted, and refused inside a protected interval exactly as the helper
    driver refuses it."""

    def __init__(self, events):
        super().__init__('fake', profile='x6100_relay', profile_name='x6100_relay', voice_max_key_s=60)
        self.events, self.reads = events, []
        self._line = Line(events)
        self.frequency = 14109000
        self.opened = self.closed = 0

    def open(self):
        self.opened += 1

    def close(self):
        self.closed += 1

    def command(self, line, *, _arming=False):
        self.reads.append(line)
        self._check(time.monotonic() + 1.25, _arming)
        if line == '\\dump_caps':
            return 'Model name:\tX6100'
        if line == 'f':
            return f'Frequency: {self.frequency}'
        if line == 'm':
            return 'Mode: PKTUSB\nPassband: 3000'
        return ''

    def sole_ptt_owner(self, notes):
        notes.append('fake helper owns the rig')
        return True
