# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Loss first reported at the key, on a free-running peer's 48 kHz clock."""
import sys
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, pactor1, pactor2, p4robusttx, placement, rxfront
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.onair_support import _Bench, _Rig, _Session
from hfmodem.tests.shrike.test_capture_callback_realtime_1201 import _Card, _stamp, _status
from hfmodem.tests.shrike.test_capture_gap_loss_1201 import grid as p1_grid
from hfmodem.tests.shrike.test_station_io import chunk, port

SLOT = 60000


class Case(NamedTuple):
    burst: str
    where: str
    losses: tuple[int, ...]
    starts: tuple[int | None, ...]
    event: str = 'loss'


CASES = [
    Case(burst, where, (loss,), (240448 if (burst, where, loss) == ('P2', 'during', 480)
                                else start,))
    for burst, start in [('P1', 240000), ('P2', 240222), ('P3', 240000), ('P4', None)]
    for where in ('before', 'during')
    for loss in (48, 144, 480)
] + [
    Case(burst, where, (144,), (None if event == 'unlocated' else start,), event)
    for burst, start in [('P1', 240000), ('P2', 240222), ('P3', 240000), ('P4', 240000)]
    for where in ('before', 'during')
    for event in ('step', 'estimate', 'flag', 'unlocated')
] + [
    Case(burst + ' data', where, (65,), (None if where == 'inside word' else start,))
    for burst, start in [('P1', 240000), ('P2', 240223), ('P3', 239457)]
    for where in ('word start', 'inside word', 'word end', 'timed repeat')
] + [
    Case(burst, where, (144,), (start,))
    for burst, start in [('changeover', 239904), ('P2 turn', 240223), ('P3 turn', 239753)]
    for where in ('read before', 'read after')
] + [
    Case('P1', 'before', (65,), (240000,)),
    Case('P1', 'delayed', (65,), (240000,)),
    Case('P1', 'both', (48, 65), (240000,)),
    Case('P2', 'both', (48, 65), (240222,)),
    Case('P3', 'both', (48, 65), (240000,)),
    Case('P3', 'mail first', (65,), (238365,)),
    Case('P3', 'mail held', (65,), (240000,)),
    Case('P3', 'tracking', (144,), (240000,)),
    Case('P1', 'consecutive', (48, 120), (240000, 300000)),
    Case('P2', 'consecutive', (48, 120), (240222, 300224)),
    Case('P3', 'consecutive', (48, 120), (240000, 300000)),
    Case('P1', 'drain', (48, 144), (240000, 300000)),
    Case('P2', 'drain', (48, 144), (240222, 300224)),
    Case('P3', 'drain', (48, 144), (239323, 299325)),
    Case('P4', 'before', (48, 144), (None, None)),
    Case('P1 data', 'before', (65,), (240000,)),
    Case('P1 data', 'second in word', (48, 65), (None,)),
    Case('P1 data', 'step in word', (48, 65), (240000,)),
    Case('P2 data', 'before', (65,), (240223,)),
    Case('P3 data', 'before', (65,), (239457,)),
    Case('robust', 'before', (65,), (240000,)),
    Case('call', 'before', (65,), (240000,)),
    Case('changeover', 'before', (144,), (239904,)),
    Case('changeover', 'before', (784,), (240144,)),
    Case('changeover', 'before', (785,), (None,)),
    Case('P4 chirp', 'before', (48,), (None,)),
    Case('P1', 'drain', (752,), (240240,)),
    Case('P1', 'drain', (753, 0), (None, 300000)),
    Case('P1', 'drain', (912, 0), (None, 300000)),
    Case('P1', 'overlap', (752,), (None,)),
    Case('P1', 'late overlap', (480,), (None,)),
    Case('P1', 'peer break-in', (752,), (None,)),
    Case('P1', 'different stamps', (256,), (240000,)),
    Case('P1', 'capture only', (480, 480), (240000, 300000)),
    Case('P1', 'capture only', (SLOT // 2,), (None,)),
    Case('P1', 'capture only', (153904,), (None,)),
    Case('P1', 'estimate', (144,), (240000,)),
    Case('P1', 'step', (144,), (240000,)),
    Case('P1', 'historical', (144,), (240000,)),
    Case('P1', 'unlocated', (144,), (None,)),
    Case('P3', 'step', (144,), (239323,)),
]


class Clock(_Bench):
    """Capture omits the hole. Only a skipped output cycle advances the DAC."""
    def __init__(self):
        super().__init__(seconds=12)
        self.air_at, self.lost_at = [], []
        self.air_lost = self.peer_elapsed = self.dac_elapsed = 0
        self.pending = None
        self.starts = []
        self.second = None

    def take_until(self, index):
        if self.pending is None:
            return super().take_until(index)
        if hasattr(self, 'marker'):
            self.read_at = self.marker()
        self.publish(*self.pending)
        if self.second:
            assert self.second[0] < index
            self.publish(*self.second)
        self.pending = None
        return super().take_until(index)

    def publish(self, at, n, where):
        if where == 'estimate':
            self.timestamp_limitation = 'no ADC timestamps'
            self.estimated_lost = n
        elif where == 'flag':
            self.xruns += 1
            self.xrun_at = at
        elif n:
            if where != 'step':
                if where != 'unlocated':
                    self.air_at.append((at, n))
                self.air_lost += n
                self.peer_elapsed += n
            if where not in ('capture only', 'unlocated'):
                stamped = 268 if where == 'different stamps' else n
                self.lost += stamped
                self.lost_at.append((at, stamped, stamped / self.fs))
                self.dac_elapsed += stamped

    def transmit(self, audio, **kwargs):
        assert kwargs['at'] >= self.samples + self.key_notice
        first, end = super().transmit(audio, **kwargs)
        self.sent = audio
        self.starts.append(first + self.dac_elapsed)
        return first, end


def peer_packet(burst, count=0, swapped=False):
    if burst == 'P2':
        path = pactor2.PATHS[0]
        field = pactor2.packet_field(b'a', count, path)
        return pactor2.data_burst(field, path, swapped=swapped, k=count)
    if burst == 'P3':
        return placement.link_packet(1, b'a', count, swapped=swapped)
    if burst == 'P4':
        return p4robusttx.robust_short(7)
    return pactor1.packet_signal(b'a', 100, packet_count=count, invert=swapped)


def check_word(tx, burst, word, swapped):
    if burst == 'P1':
        raw = pactor1.control_signal(word, invert=swapped, msb_first=tx.p1_ack_msb)
        expected = tx._keyed_audio(raw, tx._fsk_drive)
    elif burst == 'P2':
        expected = tx._keyed_audio(pactor2.control_signal(word, swapped=swapped))
    elif burst == 'P3':
        expected = tx._keyed_audio(placement.control_burst(word, tail=True, swapped=swapped))
    else:
        return
    np.testing.assert_allclose(tx.live.sent, expected, atol=1e-6)


def emit(tx, burst, word):
    if burst == 'P1':
        return tx.send_p1_cs(word)
    if burst == 'P2':
        return tx.send_p2_cs(word)
    if burst == 'P3':
        # One admission only. The outer control loop can retry another slot.
        return tx._render_p3_control(word)
    if burst == 'P4':
        return tx._tx(p4robusttx.robust_short(38), 'P4 PROBE ROBUST')
    if burst == 'P4 chirp':
        return tx.send_p4_entry_packet(b'a', 0)
    if burst == 'P1 data':
        return tx.send_p1_packet(b'a', 100, 0)
    if burst == 'P2 data':
        return tx.send_p2_packet(1, b'a', 0)
    if burst == 'P3 data':
        return tx.send_packet(1, b'a', 0)
    if burst == 'robust':
        return tx.send_robust_answer()
    if burst == 'call':
        tx.host.arq.connect_variant = 'robust'
        return tx.connect_burst('W9SSJ', 'DL6MAA')
    tx.breakin_due = True
    if burst == 'P2 turn':
        return tx.send_p2_breakin(b'a', 0)
    if burst == 'P3 turn':
        return tx.send_packet(1, b'a', 0, breakin=True)
    assert burst == 'changeover'
    return tx.send_p1_breakin(b'a', 100, 0)


def read_packet(case, session, tx, grid, cycle):
    burst, where, losses, starts, event = case
    expected = starts[cycle]
    clock, host = tx.live, session.host
    host.stay_in_pactor1 = burst == 'P1'
    host.arq.cfg.speed_up = 'hold'
    host.arq._rx_seen = True  # Last accepted counter was zero.
    tx.defer_p3_cs = where != 'consecutive'
    tx.p3_control_placement = 'audio-start'
    if burst == 'P2':
        clock.LAT = clock._lat = 480
        tx.settle = .02
    if where == 'mail first':
        tx.reply_clock = onair.ReplyClock(entry_phase=151200)
    elif where == 'mail held':
        tx.reply_clock = onair.ReplyClock(entry_phase=151200, pulse_epoch=240675)
    if where in ('tracking', 'mail held'):
        grid.note_p3_packet(136320, 39120, SLOT, identity=(False, 1, 0, b'a'))
        grid.cycles += 1
    slot = 4 + cycle
    tx.aim(grid, slot)
    advance = cycle * SLOT - clock.peer_elapsed
    peer = advance + {'P1': 190080 - 2400, 'P2': 240000 - onair.P2_REPLY_N,
                      'P3': 196320 - 900}[burst]
    packet = peer_packet(burst, count=1, swapped=bool(cycle))
    n = losses[cycle]
    missing = n if event in ('loss', 'unlocated') else 0
    shift = 0 if where in ('during', 'delayed') else missing
    at = peer + len(packet) // 2 if where == 'during' else peer - 960
    if where == 'delayed':
        at = 237200 - 28800
    if not shift and missing:
        packet = np.delete(packet, np.s_[at-peer:at-peer+missing])
    clock.audio[peer-shift:peer-shift+len(packet)] = packet
    close = 238350 if burst == 'P2' else 237200
    if cycle and burst == 'P2':
        close = 238640
    clock.pos = clock.now = advance + close
    if where == 'mail first':
        clock.pos = clock.now = 235980
    clock.pending = (at, n, 'capture only' if where == 'delayed' else event)
    if where == 'both':
        clock.second = (clock.pos + 40, losses[1], 'capture only')

    def marker():
        packet_at = getattr(grid, f'_{burst.lower()}_peer')
        return packet_at and packet_at[0]

    clock.marker = marker
    session.rx.new_cycle()
    # Align the search steps with the marker to isolate the clock move
    # from the decoder's phase quantisation.
    origin = advance + 180000 - shift + (24 if burst == 'P2' else 0)
    onair._scan_frame(session.rx, clock.audio[origin:clock.pos], origin)
    if clock.pending and tx._pending_p3_cs is None:
        host.tick()
    if burst == 'P3' and tx.defer_p3_cs:
        tx._render_p3_control(tx._pending_p3_cs, packet=tx._pending_p3_cs_packet)
    passed = len(session.packets) > cycle and session.packets[-1].packet[3]
    assert passed == (where != 'during' or missing != 480)
    assert clock.pending is None
    assert clock.starts[cycle:] == ([] if expected is None else [expected])
    if expected is None:
        assert tx.refused and tx.refusal_cause == 'input-loss'
        return
    assert grid.boundary(slot) + clock.peer_elapsed == (
        238365 if where == 'mail first' else slot * SLOT)
    if where in ('tracking', 'mail held'):
        assert grid.p3_reply_phase() + clock.peer_elapsed == 196320
    if tx.reply_clock is not None:
        assert tx.reply_clock.pulse_epoch + clock.peer_elapsed == expected + min(tx.tx_pulse_offsets)
    assert tx.tx_audio_start + clock.peer_elapsed == expected
    if passed:
        assert clock.read_at is not None
        assert marker() == clock.read_at - sum(
            size for splice, size in clock.air_at if clock.read_at < splice)
    # CS2 acknowledges counter one. CS1 asks for that counter again.
    check_word(tx, burst, int(passed), bool(cycle) ^ (burst == 'P3' and passed))


@pytest.mark.parametrize('case', CASES, ids=lambda c: f'{c.burst}-{c.where}-{c.event}-{c.losses}')
def test_answer_after_input_loss(case, tmp_path):
    burst, where, losses, starts, event = case
    clock = Clock()
    grid = onair._MasterGrid(0, SLOT, 8880, packet_n=46080, cs_n=5760, d_max_n=6240)
    grid.protocol = {'P2': Protocol.PACTOR2, 'P3': Protocol.PACTOR3}.get(
        burst[:2], Protocol.PACTOR1)
    grid.sending = burst.endswith('data') or burst == 'call'
    grid.d_n, grid.d_ref_n = 4320, 5760
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, settle=.04)
    tx.live, tx.record_audio = clock, False
    tx.p3_control_waveform, tx.p3_control_placement = 'current', 'pulse'
    read = burst in ('P1', 'P2', 'P3') and where in (
        'before', 'during', 'both', 'delayed', 'mail first', 'mail held', 'tracking',
        'consecutive')
    sender = 'word' in where or where == 'timed repeat'
    if read or sender or burst in ('P1', 'call'):
        session = _Session(role=arq.ISS if grid.sending else arq.IRS)
        session.host.protocol = grid.protocol
        tx.attach(session.host)
        session.host.peer, tx.sessrx = tx, session.rx
        tx.tx_end = 180000
    if read:
        for cycle in range(len(starts)):
            read_packet(case, session, tx, grid, cycle)
            grid.cycles += 1
        return
    if burst == 'P3 data':
        tx.reply_clock = onair.ReplyClock(pulse_epoch=240123)
    if burst == 'P4':
        tx.p4_probe = onair.EntryProbe(requested=True, emitting=True, grant_wall=float('inf'))

    packet = peer_packet(burst[:2])
    if where in ('second in word', 'step in word'):
        clock.second = (220100, losses[1], 'step' if where == 'step in word' else 'capture only')
        losses = losses[:1]
    for slot, (n, expected) in enumerate(zip(losses, starts, strict=True), 4):
        due = slot * SLOT
        origin = due - clock.peer_elapsed
        # Only the previous copy has been read when this answer is chosen.
        grid.cycles = slot - 1
        peer = origin - 49920
        if burst in ('P2', 'P2 turn'):
            peer = origin - onair.P2_REPLY_N + onair.P2_PHASE_DELAY_N
            grid._p2_peer = (peer - SLOT, grid.cycles)
        elif burst in ('P3', 'P3 turn'):
            peer = origin - 43680
            grid.note_p3_packet(peer - SLOT, 39120, SLOT, swapped=grid.shift(slot - 1),
                                identity=(False, 1, 0, b'a'))
        elif burst == 'changeover':
            peer -= 96
            grid.peer_onset = peer - SLOT
        elif burst == 'P1':
            if where in ('overlap', 'peer break-in'):
                peer = origin + 5760 + 100 - SLOT
            if where == 'peer break-in':
                grid.peer_onset = peer - SLOT
                grid.note_peer_codeword(grid.peer_onset, 5760, 'CS3/break-in', None,
                                        protocol=Protocol.PACTOR1)
            else:
                grid._p1_peer = (peer - SLOT, grid.cycles)
        tx.aim(grid, slot)
        if grid._p1_peer is not None:
            peer_clock = grid._p1_peer[0] + clock.peer_elapsed
        clock.now = clock.pos = peer - 2400
        at = peer + (len(packet) // 2 if where == 'during' else -960)
        if where == 'historical':
            at = clock.pos - 1
        if where == 'late overlap':
            clock.now = clock.pos = 237000
            peer = due - tx._ptt_lead_n() - grid.data_n - 100
            at = peer - 960
            grid._p1_peer = (peer, grid.cycles)
            peer_clock = peer + n
            peer += n
        if where in ('read before', 'read after'):
            clock.now = clock.pos = 236400
            phase = peer - (n if where == 'read after' else 0)
            if where == 'read before':
                at = peer + len(packet) // 2
            if burst == 'P2 turn':
                grid.note_p2_packet(phase)
            elif burst == 'P3 turn':
                grid.cycles += 1
                grid.note_p3_control(origin - SLOT)
                grid.note_p3_packet(phase, 39120, SLOT, swapped=False,
                                    identity=(False, 1, 1, b'a'))
            else:
                grid.peer_onset = phase
        if sender:
            clock.now = clock.pos = 235000
            start = 220000
            if where != 'timed repeat':
                session.rx.cs_seen = True
                session.rx.cs_log.append(rxfront.Event(
                    start / onair.FS, 'cs', 'ACK', grid.protocol, cs=arq.CS_ACK))
            at = start + {'word start': 0, 'word end': grid.cs_n,
                          'second in word': -144, 'step in word': -144}.get(where, grid.cs_n - 1)
        kind = where if event == 'loss' else event
        clock.pending = (at, n, kind)
        wave = packet
        missing = 0 if kind in ('step', 'flag', 'estimate') else n
        if missing and not sender and where != 'historical':
            if at < peer:
                wave = packet[max(0, at + missing - peer):]
                peer = max(at, peer - missing)
            else:
                wave = np.delete(packet, np.s_[at-peer:at-peer+missing])
        clock.audio[peer:peer+len(wave)] = wave

        # The decision predates the drain. For an unread counter zero the
        # receiver still owes CS2, repeating the last accepted parity.
        before = len(clock.starts)
        word = arq.CS_REQUEST if where == 'during' else arq.CS_ACK
        emit(tx, burst, word)
        assert clock.pending is None
        assert clock.starts[before:] == ([] if expected is None else [expected])
        assert tx.refused == (expected is None)
        assert grid.boundary(slot) + clock.peer_elapsed == due
        if burst == 'P3 turn':
            assert grid._p3_reply_timing().reverse_gap == 6240
        if burst == 'P1' and where != 'peer break-in':
            assert grid._p1_peer[0] + clock.peer_elapsed == peer_clock
        if expected is not None:
            assert tx.tx_audio_start + clock.peer_elapsed == expected
            assert tx.slots_used[-1] == slot
            check_word(tx, burst, word, bool(slot & 1))
            if burst.startswith('P3'):
                pulse = due + (123 if grid.sending else 0)
                assert expected + min(tx.tx_pulse_offsets) == pulse
        else:
            assert tx.refusal_cause == 'input-loss'
        if missing and tx.sessrx is not None:
            assert not tx.sessrx.rx.buf.size
            assert not tx.unread_before_key and tx.heard_to_key is None


def receiver(live, tmp_path):
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, settle=.04)
    tx.live, tx.record_audio = live, False
    session = _Session(role=arq.IRS)
    session.host.protocol = Protocol.PACTOR1
    tx.attach(session.host)
    session.host.peer, tx.sessrx = tx, session.rx
    grid = p1_grid()
    grid.protocol, grid.sending = Protocol.PACTOR1, False
    grid.d_n, grid.d_ref_n = 4320, 5760
    return tx, grid


@pytest.mark.parametrize('event', ['step', 'flag', 'estimate'])
def test_prekey_without_air_preserves_the_reader(tmp_path, capsys, event):
    clock = Clock()
    tx, grid = receiver(clock, tmp_path)
    tx.aim(grid, 4)
    clock.now = 237000
    clock.publish(200000, 144, event)
    tx.host._p1_last_sense = (3., True)
    held = object()
    tx.unread_before_key.append(held)
    tx.heard_to_key = tx.sessrx._p3_long_prepared = held
    capsys.readouterr()
    assert tx._observe_input_loss('pre-key') is False
    assert tx._observe_input_loss('pre-key') is False
    assert tx.host._p1_last_sense == (3., True)
    assert tx.unread_before_key[-1] is tx.heard_to_key is tx.sessrx._p3_long_prepared is held
    assert grid.anchor == 0 and grid.tx_skew == (-144 if event == 'step' else 0)
    assert capsys.readouterr().out.splitlines() == {
        'step': [onair._capture_loss_line(clock, 'at pre-key', [(200000, 144, False)]),
                 onair._keys_line(144)],
        'flag': [onair._capture_loss_line(clock, 'at pre-key', [])],
        'estimate': ['    !! uncertain timestamp loss estimate: 144 samples at pre-key; '
                     'no ADC timestamps; capture continues on the existing grid'],
    }[event]


@pytest.mark.parametrize('event,at,reason', [
    ('step', 220000, None),
    ('step', 237800, 'output stamp still pending'),
    ('unlocated', 220000, 'unlocated capture loss'),
    ('estimate', 220000, 'unlocated capture loss or estimate'),
])
def test_mixed_capture_reports(tmp_path, capsys, event, at, reason):
    clock = Clock()
    tx, grid = receiver(clock, tmp_path)
    clock.pos = clock.now = 210000
    clock.pending = (215000, 65, 'capture only')
    clock.second = (at, 144, event)
    tx.aim(grid, 4)
    result = tx.send_p1_cs(arq.CS_ACK)
    assert grid.anchor == -clock.air_lost
    if reason:
        assert result == onair.REFUSED and not clock.starts
        assert reason in capsys.readouterr().out
    else:
        assert grid.tx_skew == 65 - 144
        assert result is None and clock.starts == [240000]


def test_unproven_step_withdraws_an_armed_reply(tmp_path):
    live = Clock()
    tx, grid = receiver(live, tmp_path)
    grid.protocol = tx.host.protocol = Protocol.PACTOR3
    tx.reply_clock = onair.ReplyClock(pulse_epoch=240675)
    tx.defer_p3_cs = True
    live.now = live.pos = 210000
    tx.aim(grid, 4)
    tx.arm_p3_reply()
    word = tx._p3_armed.cs
    live.pending_loss = 921
    assert tx._render_p3_control(word) == onair.REFUSED
    assert live.armed_at is None and not live.starts and not tx.slots_used
    live.pending_loss = 0
    tx.aim(grid, 5)
    tx._render_p3_control(word)
    assert tx.slots_used == [5] and live.starts == [300000]


# (slot, milliseconds before audio, samples). The peer advances even when
# the stamp has not yet persisted long enough for the receiver to count it.
ALSA = [
    ('jitter', 128, (), (), {}),
    ('small', 128, ((6, 100, 65),), (), {6: 65}),
    ('recent', 128, ((6, 100, 921),), (6,), {}),
    ('early', 128, ((6, 700, 921),), (), {}),
    ('flagged', 128, ((6, 100, 921),), (), {}),
    ('following', 96, ((6, 100, 48), (7, 100, 921)), (7,), {6: 48}),
    ('subthreshold', 128, ((6, 100, 48), (7, 100, 921)), (7,),
     {6: 48, 8: 48, 9: 48, 10: 48}),
    ('combined', 128, ((6, 700, 65), (6, 150, 128), (6, 100, 128)), (6,), {}),
    ('at PTT', 128, ((6, 40, 921),), (6,), {}),
]


@pytest.mark.parametrize('name,block,steps,silent,errors', ALSA, ids=[row[0] for row in ALSA])
def test_alsa_answers(monkeypatch, tmp_path, capsys, name, block, steps, silent, errors):
    edges = {(slot * SLOT - ms * 48) // block * block: n for slot, ms, n in steps}
    pcm = np.zeros((block, 1), np.float32)
    out = np.empty_like(pcm)
    now = elapsed = 0

    class Card(_Card):
        blocksize = block

        def start(self):
            self.callback(pcm, out, block, _stamp(), _status())

    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(Stream=Card))
    monkeypatch.setattr(onair, 'host_api_name', lambda stream: 'ALSA')
    monkeypatch.setattr(onair.time, 'monotonic', lambda: now / onair.FS)
    live = onair._LiveInput('fake', 'fake', blocksize=block)

    def deliver(until):
        nonlocal now, elapsed
        while live.samples < until:
            at = live.samples
            elapsed += edges.get(at, 0)
            jitter = 0
            if name == 'jitter' and (at + 4800) % SLOT < 6000:
                jitter = (64, 73, 99)[at // SLOT % 3]
            stamp = _stamp(at + elapsed)
            stamp.inputBufferAdcTime += jitter / onair.FS
            now = at + block
            live._stream.callback(pcm, out, block, stamp,
                                  _status(input_overflow=name == 'flagged' and at in edges))

    def take(index):
        deliver(index)
        return onair._LiveInput.take_until(live, index)

    def play(timeout):
        deliver(live._tx_at + live._tx.size)
        return live._tx_done.is_set()

    live.take_until = take
    live._sleep_until = lambda deadline: deliver(round(deadline * onair.FS))
    live._tx_done.wait = play
    try:
        tx, grid = receiver(live, tmp_path)
        for slot in range(1, 11):
            due = slot * SLOT
            grid.cycles = slot
            grid._p1_peer = (due - 49920 - elapsed, slot)
            tx.aim(grid, slot)
            result = tx.send_p1_cs(arq.CS_ACK)
            assert grid.anchor == -live.air_lost and grid.tx_skew == 0
            if slot in silent:
                assert result == onair.REFUSED and slot not in tx.slots_used
                assert tx.refusal_cause == ('late' if name == 'at PTT' else 'input-loss')
                if name == 'combined':
                    assert live.pending_loss == 256 and grid.anchor == -65
                    assert 'unproven capture step' in capsys.readouterr().out
                continue
            assert result is None and tx.slots_used[-1] == slot
            assert live.output_enqueue_sample + live._lat + elapsed == due + errors.get(slot, 0)
        assert tx.slots_used == [s for s in range(1, 11) if s not in silent]
        assert tx.rig.edges == [True, False] * len(tx.slots_used)
        assert live.air_at == [(at, n) for at, n in edges.items() if n >= block // 2]
    finally:
        live.close()


def test_station_misses_only_the_slot_refused_after_arming(tmp_path):
    live, station = port()
    card = station.audio
    try:
        tx, grid = receiver(live, tmp_path)
        card.before_wait = lambda: setattr(card, 'pending_loss', 921 if card.pending else 0)
        tx.aim(grid, 1)
        assert tx.send_p1_cs(arq.CS_ACK) == onair.REFUSED
        assert tx.refusal_cause == 'late' and not tx.slots_used
        assert card.cancelled == 1 and not card.sent and not station.rig.edges
        card.before_wait = lambda: None
        card.pending_loss = 0
        live.feed(chunk(0, np.zeros(2 * SLOT, np.float32)))
        tx.aim(grid, 2)
        assert tx.send_p1_cs(arq.CS_ACK) is None
        assert tx.slots_used == [2] and tx.tx_audio_start == 2 * SLOT
        assert station.rig.edges == [True, False]
    finally:
        live.close()
        station.arbiter.close()
