# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Measure on the dial thread and yield between receiver commands."""
from collections import deque
from contextlib import contextmanager
import os

from hfmodem.core import rfgain
from hfmodem.core.rates import CARD_RATE_HZ


def attach_width(station):
    from hfmodem.core import rxwidth
    if station.replay is not None or not rxwidth.enabled(station.cfg, station.rx_width_choice):
        return
    profile = station.cfg.resolved_profile
    rig = station.rig
    if not getattr(rig, 'cat', None):
        station.tell('RX width unchanged. CAT unavailable.')
        return

    def change(setting, seconds):
        def ready():
            return (rig.filter_free and rig.line_state in ('low', 'none')
                    and (station.arbiter is None or station.arbiter.idle))

        return ready() and rxwidth.apply(rig.cat, profile, setting, seconds, ready)

    modes = sum(protocol.enabled for protocol in station.cfg.protocols.values())
    width = rxwidth.Follow(profile, change, station.tell, multimode=modes > 1)
    return width if profile.get('rx_filters') else None


def attach(station):
    if station.replay is not None or os.environ.get('HFMODEM_RF_GAIN'):
        return None
    cfg = station.cfg
    enabled = rfgain.enabled(cfg, station.rf_gain_choice)
    if station.rig is None or not getattr(station.rig, 'cat', None):
        if enabled:
            station.tell('RF gain control unavailable on this rig.')
        return None
    path = rfgain.journal(cfg.selected_rig, cfg.resolved_profile.get('cat_port') or '')
    if not enabled and not path.exists():
        return None
    receiver = Receiver(station, rfgain.Gain(path, say=station.tell))
    # The keyer has opened, but neither the lanes nor the poll loop can transmit yet.
    if not station.rig.receiver_free:
        return None
    receiver.gain.start(receiver.radio)
    if enabled and not receiver.gain.stopped:
        station.audio.subscribe(receiver)
        return receiver


class Receiver:
    rate = CARD_RATE_HZ

    def __init__(self, station, gain):
        self.station, self.gain = station, gain
        self.rig, self.arbiter = station.rig, station.arbiter
        self.radio = rfgain.Control(self.rig.cat, station.cfg.resolved_profile)
        self.idle_radio = rfgain.Control(self.rig.cat, station.cfg.resolved_profile, self.exchange)
        self.blocks = deque(maxlen=2048)
        self.listener = rfgain.Listener(gain, CARD_RATE_HZ, self.adjust, require_clear=True)
        self.end = None

    def push(self, block):
        dial = self.rig.dial_read
        arbiter = self.arbiter
        self.blocks.append((block.n0, block.samples, dial and dial[1],
                            self.rig.keyed or arbiter is not None and not arbiter.idle,
                            arbiter is not None and arbiter.last_contact_protocol is not None))

    def flush_to(self, index):
        self.blocks.clear()

    resync = flush_to

    def safe(self):
        return (self.rig.receiver_free and not any(lane.active for lane in self.station.lanes.values())
                and (self.arbiter is None or self.arbiter.contact is None
                     and not self.arbiter.scan_held and not self.arbiter.id_first
                     and not getattr(getattr(self.arbiter, 'identity', None), 'due', False)))

    def hearing(self):
        return any(getattr(lane, 'hearing', False) for lane in self.station.lanes.values())

    def clear(self):
        return self.station._idle() and self.safe() and not self.hearing()

    @contextmanager
    def exchange(self):
        if not self.clear():
            raise rfgain.Deferred
        with self.rig.hold(self.rig.cat.clock() + CARD_RATE_HZ) as ready:
            if not ready or not self.clear():
                raise rfgain.Deferred
            yield

    def adjust(self, dial, reading):
        if not self.clear():
            return False
        if not self.gain.needed(dial, reading):
            return True

        def frequency():
            with self.exchange():
                return self.rig.cat.freq()

        try:
            if rfgain.retry(frequency) != dial:
                if not self.rig.asynchronous and self.clear():
                    self.rig.dial_aside()
                return False
            self.gain.adjust(self.idle_radio, dial, reading, safe=self.clear)
            return self.clear()
        except (rfgain.Deferred, rfgain.RigError, OSError):
            return False

    def poll(self):
        if self.gain.stopped:
            self.blocks.clear()
            return
        try:
            hearing = self.hearing()
            for _ in range(len(self.blocks)):
                try:
                    at, samples, dial, busy, linked = self.blocks.popleft()
                except IndexError:
                    break
                if at != self.end:
                    self.listener.partial()
                    self.listener.reset()
                self.end = at + len(samples)
                self.listener.feed(dial, samples, busy=busy or (hearing and not linked), linked=linked)
        except rfgain.ERRORS as error:
            if not self.gain.stopped:
                self.gain.data['stopped'] = True
                self.station.tell(f'RF gain control unavailable ({error}).')

    def close(self):
        try:
            self.listener.finish()
        finally:
            if self.rig.receiver_free and (not self.arbiter or self.arbiter.idle):
                self.gain.restore(self.radio)
            else:
                self.gain.unrestored('receiver busy')
