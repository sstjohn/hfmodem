# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station PTC owner keys on the card clock while the station lanes run busy.

A card delivers 128-frame blocks three at a time every 8 ms on the monotonic
clock, the real station lanes thread polls the PACTOR lane on its own tick, and
the owner reads a peer control signal at 1054 ms into each cycle and keys the
next boundary 76 ms after it ends: the P1 connect answer, P1 data, the P3 SL1
entry hold and the closing ID, back to back.
"""
import contextlib
import io
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import gil
from hfmodem.core.audio import Block, BurstInvalidated
from hfmodem.shrike import onair, pactor1
from hfmodem.shrike.arq import ISS
from hfmodem.station.arbiter import Identity, TxArbiter
from hfmodem.station.link import ShrikeLink
from hfmodem.station.process import Station
from hfmodem.tests.shrike.test_station_io import Keyer

FS = 48000
CYCLE_N = 60000
BATCH_N = 384
CS_AT_N = round(1.054 * FS)
CS = pactor1.control_signal(pactor1.CS_SPEED)
CS_END_N = CS_AT_N + len(CS)


class LiveCard:
    """Three 128-frame callbacks every 8 ms, delivered on the monotonic clock."""

    blocksize, holdback, loop_lat, lat, tx_latency_n = 128, 660, 1152, 1152, 0
    lat_provenance = 'fixture'

    def __init__(self, source):
        self.source = source
        self.samples = 0
        self.lanes = []
        self.sent = []
        self.pending = None
        self.halt = threading.Event()
        self.t0 = None

    def run(self):
        self.t0 = time.monotonic()
        while not self.halt.is_set():
            due = self.t0 + (self.samples + BATCH_N) / FS
            time.sleep(max(0, due - time.monotonic()))
            for _ in range(BATCH_N // self.blocksize):
                at = self.samples
                self.samples += self.blocksize
                block = Block(self.t0 + at / FS, at, self.source(at, self.blocksize))
                for lane in self.lanes:
                    lane.push(block)

    def sample_now(self):
        return (time.monotonic() - self.t0) * FS

    def breathe(self):
        # As the station's stream does: the lanes thread breathes in the window.
        self.joined = gil.joined()
        self.joined.__enter__()

    def alive(self):
        pass

    check_callbacks = alive

    def wait_until(self, index, *, deadline=None, cancelled=None, healthy=False):
        while self.sample_now() < index:
            if cancelled is not None and cancelled():
                raise BurstInvalidated('cancelled')
            if deadline is not None and time.monotonic() >= deadline:
                raise BurstInvalidated('audio wait deadline expired')
            time.sleep(.0005)

    def wait_until_dac(self, frame, **options):
        self.wait_until(frame + self.loop_lat, **options)

    def arm_burst(self, audio, at):
        at = max(at, int(self.samples) + self.lat + 3 * self.blocksize)
        self.pending = (at, np.array(audio, copy=True))
        return at

    def cancel_burst(self):
        self.pending = None

    def finish_burst(self):
        at, audio = self.pending
        self.pending = None
        self.wait_until(at + len(audio))
        self.sent.append((at, len(audio)))
        return at + len(audio)


def peer(cycle_origin):
    """The peer's control signal at 1054 ms into every cycle of our raster."""
    def source(at, count):
        out = np.zeros(count, np.float32)
        if cycle_origin[0] is None:
            return out
        for k in range(count):
            phase = (at + k - cycle_origin[0]) % CYCLE_N - CS_AT_N
            if 0 <= phase < len(CS):
                out[k] = CS[phase]
        return out
    return source


def lanes_thread(card, link, work_s):
    """The real station lanes loop: its 50 ms tick, then every lane's poll."""
    def busy():
        # Bytecode, so the tick holds the interpreter as a busy station does.
        end = time.perf_counter() + work_s
        while time.perf_counter() < end:
            pass
    station = SimpleNamespace(_poll_stop=threading.Event(), _stop=threading.Event(),
        audio=card, rig=Keyer(), replay=None, capture=None, overheard=None, state='ready',
        lanes={'pactor': link, 'busy': SimpleNamespace(poll=busy)},
        diagnostics=SimpleNamespace(drain=lambda **kw: None), arbiter=None, _receiver=None,
        _identify_if_due=lambda: None, _report_advisories=lambda: None, failures=[],
        _contact_held_said=float('-inf'), _automatic_drive=lambda: False, rx_width=None, _polling=threading.Lock())
    station._tick = lambda: Station._tick(station)
    station._poll_failed = station.failures.append
    return station, threading.Thread(target=Station._poll, args=(station,),
                                     name='station-lanes', daemon=True)


@pytest.mark.wall_clock
@pytest.mark.parametrize('work_s', [0., .03])
def test_owner_keys_every_slot_on_the_card_clock_behind_a_busy_lanes_tick(tmp_path, work_s):
    origin = [None]
    card, rig = LiveCard(peer(origin)), Keyer()
    config = SimpleNamespace(enabled=True, host='ptc', options={}, answers_alone=True, pty='')
    station = SimpleNamespace(audio=card, rig=rig, lanes={},
        cfg=SimpleNamespace(station=SimpleNamespace(mycall='K1ABC'), audio=None,
                            rig=SimpleNamespace(power_w=10), protocols={'pactor': config},
                            declared_power_w=10, resolved_profile={}))
    station.arbiter = TxArbiter(card, rig, drive=.6, settle_s=.04, identity=Identity('K1ABC'))
    link = ShrikeLink(station)
    station.lanes['pactor'] = link
    station.arbiter.active_protocols = lambda: ('pactor',)
    card.lanes.append(link.lane)
    runtime = link.runtime
    runtime._endpoint = SimpleNamespace(service=lambda: True)
    feeder = threading.Thread(target=card.run, name='card', daemon=True)
    lanes, poller = lanes_thread(card, link, work_s)
    feeder.start()
    while card.samples < BATCH_N:
        time.sleep(.001)
    poller.start()
    said = io.StringIO()
    backlogs, decided, missed = [], [], []
    try:
        # The stream's breathing window, which the PTC owner joins.
        with contextlib.redirect_stdout(said), gil.breathing():
            live = runtime._new_transport(tmp_path)
            tx = runtime.tx
            tx.set_host_control('FSKAMPL', 750)
            # Our raster starts a cycle from now, so the peer's word is on it.
            start = int(card.samples) + CYCLE_N
            origin[0] = start
            grid = onair._MasterGrid(start, CYCLE_N, 0, packet_n=46080, cs_n=5760,
                                     d_max_n=6240)
            def p1(what, audio):
                return lambda: tx._tx(audio, what, tx._fsk_drive), 0

            def entry():
                return lambda: tx.send_entry_packet(1, b'', 0x1a), tx.entry_delay_n

            # (what, keyed, read the peer's word first). P1 data 2 is keyed from
            # a decode behind the key: the word between carriers comes in only
            # after its drain, and must still reach `unread_before_key`.
            keys = ([('P1 connect answer CS2', p1('CS2', CS), True)]
                    + [(f'P1 data {k}', p1(f'P1 data {k}',
                                           pactor1.packet_signal(b'w9ssj', packet_count=k)),
                        k != 2) for k in range(1, 4)]
                    + [(f'SL1 ENTRY {k}', entry(), True) for k in range(4)])
            behind = None
            for slot, (what, (key, delay), read) in enumerate(keys):
                cycle = grid.boundary(slot) - CYCLE_N
                if read:
                    # The decision: the peer's word, read whole on the owner thread.
                    window = live.take_until(cycle + CS_END_N)
                    backlogs.append(onair._capture_backlog(live))
                    word = window[len(window) - len(CS):]
                    decided.append(float(np.sqrt(np.mean(word ** 2))))
                tx.aim(grid, slot)
                key()
                if tx.refused or tx.tx_audio_start != grid.boundary(slot) + delay:
                    missed.append(what)
                if slot == 0:
                    tx.host.arq.role, tx.host.arq.dxcall = ISS, 'NC3Z'
                    tx.host.arq._enter_connected()
                if not read:
                    behind = cycle, list(tx.unread_before_key)
            window = live.take_until(grid.boundary(len(keys)) - CYCLE_N + CS_END_N)
            backlogs.append(onair._capture_backlog(live))
            tx.aim(grid, len(keys) - 1)
            tx.identify('K1ABC')
            assert station.arbiter.last_sent['ident'] == tx.tx_end
    finally:
        lanes._poll_stop.set()
        poller.join(5)
        if hasattr(card, 'joined'):
            card.joined.__exit__(None, None, None)
        card.halt.set()
        feeder.join(5)
        if runtime._port is not None:
            runtime._port.close()
    out = said.getvalue()
    late = [line.strip() for line in out.splitlines()
            if onair.LATE_KEY in line or onair.KEYED_LATE in line]
    print(f'backlog at the decision (samples): {backlogs}; missed: {missed}; late: {late}')
    assert not lanes.failures
    assert not missed and not late, (missed, late)
    assert len(card.sent) == len(keys) + 1
    assert all(level > .05 for level in decided), 'every key decided on the read word'
    # One overrun is the scheduler's; the owner itself never falls behind.
    assert sorted(backlogs)[-2] < BATCH_N, f'owner behind the card at its decision: {backlogs}'
    cycle, spans = behind
    words = [audio[cycle + CS_AT_N - at:cycle + CS_END_N - at] for at, audio, *_ in spans
             if at <= cycle + CS_AT_N and cycle + CS_END_N <= at + audio.size]
    assert words and float(np.sqrt(np.mean(words[0] ** 2))) > .05, \
        'the word between carriers is kept for the hold behind the key'
