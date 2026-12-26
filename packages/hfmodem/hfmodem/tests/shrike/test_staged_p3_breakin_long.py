# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A changeover answers the old packet and opens a short packet of its own."""
import pytest

from hfmodem.shrike import arq, onair, placement, spec
from hfmodem.shrike.staged_runtime import CYCLE, FS
from hfmodem.shrike.station_runtime import _apply_level
from hfmodem.tests.shrike.test_staged_runtime import Pair

LINE = b'hello there\r'


class TurnPair(Pair):
    def __init__(self, level, zero):
        path = dict(delay=0, settle_samples=0, receive_guard_samples=0) if zero else {}
        # P2 uses the wideband owner with both PTCs capped at MYLEVEL 2.
        super().__init__(level=3 if level == 2 else level, block=4800, **path)
        self.keys, self.reads, self.delivery = [], [], []
        self.pulses = {}
        for station in self.stations:
            if level == 2:
                station.ptc._command('MYLEVEL 2')
                station.ptc.grant_pactor2 = True
                station.ptc.arq.cfg.long_cycle = False
            if level in (2, 3):
                _apply_level(station.ptc, station.tx)

    def record(self, i, ack):
        super().record(i, ack)
        station = self.stations[i]
        if ack.delivery:
            self.delivery.append((i, ack.sample, ack.delivery))
        if ack.stage == 'RX' and station.rx.cs_heard is not None:
            self.reads.append((i, ack.sample, station.rx.cs_at, station.rx.cs_heard))
        for event in ack.observations:
            if event == ('key', True):
                self.keys.append((i, self.transmissions[i][-1], station._pending[2]))
            elif event[0] == 'tx' and event[2] == 'sent' and station.tx.tx_pulse_offsets:
                tx = station.tx
                self.pulses[tx.tx_audio_start] = tx.tx_audio_start + min(tx.tx_pulse_offsets)
            elif event[0] == 'rx-cs' and event[1] is not None:
                self.reads.append((i, ack.sample, event[2], event[1]))
            elif event[0] == 'p4-rx':
                self.reads.append((i, ack.sample, ack.sample, event[2] or event[1].name))

    def advance_to(self, sample):
        while self.sample < sample:
            self.block = min(4800, sample - self.sample)
            self.step()
        self.block = 4800


def exchange(level, sender, zero, phase, blank=0, erase_body=False):
    pair = TurnPair(level, zero)
    breaker = 1 - sender
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == arq.State.CONNECTED for s in pair.stations))
    if level == 4 and sender:
        # The gateway opens on short idles. Its next payload turn climbs the ladder.
        pair.command(0, 'data', b'open')
        pair.until(lambda: pair.received[1])
    pair.command(sender, 'data', bytes(range(256)) * (1 if level == 4 else 12))
    if sender and level != 4:
        pair.command(0, 'over')

    def sending():
        i, tx, label = pair.keys[-1]
        if level >= 3:
            return i == sender and 'LONG' in label
        return i == sender and 'pkt' in label and tx.start_sample >= 10 * FS

    pair.until(sending, seconds=26)
    cycle = (3 if level >= 3 else 1) * CYCLE
    typed = pair.keys[-1][1].start_sample + cycle * (2 * phase + 1) // 12
    pair.advance_to(typed)
    before = len(pair.received[sender])
    pair.command(breaker, 'data', LINE)
    pair.command(breaker, 'breakin')
    mark = len(pair.keys)

    def started():
        i, _, label = pair.keys[-1]
        return (len(pair.keys) > mark and i == breaker
                and ('BREAK-IN' in label or label == 'P4 BODY'))

    pair.until(started, seconds=22)
    index = len(pair.keys) - 1
    turn = pair.keys[index][1].start_sample
    if erase_body:
        pair.advance_to(turn + FS // 3)
        pair.muted.add(breaker)
        pair.advance_to(turn + round(.83 * FS))
        pair.muted.clear()
    if blank:
        pair.muted.add(sender)
        pair.advance_to(turn + blank * CYCLE)
        pair.muted.clear()
    pair.advance_to(turn + 10 * FS)
    keys = pair.keys[index + 1:]
    answer = next(tx for i, tx, _ in keys if i == sender)
    following, label = next((tx, name) for i, tx, name in keys if i == breaker)
    for (_, first, _), (_, second, _) in zip(pair.keys, pair.keys[1:]):
        assert first.unkey_sample <= second.key_sample
    for station in pair.stations:
        assert station.ptc.arq.state == arq.State.CONNECTED
        assert station.ptc.protocol.value == f'PACTOR-{level}'

    heard = [word for i, sample, at, word in pair.reads
             if i == breaker and answer.start_sample <= at <= sample <= turn + CYCLE]
    if level == 4:
        assert any(i == sender and word == 'BODY' and turn < sample <= answer.key_sample
                   for i, sample, _, word in pair.reads)
        assert 'V27' in heard and 'SHORT' in label
    else:
        body = any(i == sender and turn < sample <= answer.key_sample and LINE.startswith(data)
                   for i, sample, data in pair.delivery)
        assert body == (not erase_body)
        assert bool(heard) == (blank == 0)
        assert ('BREAK-IN' in label) == (erase_body or blank == 3)
    if level == 3:
        assert .88 * FS < answer.start_sample - turn < .98 * FS
        if erase_body:
            assert heard[0] == arq.CS_REQUEST
        elif blank:
            answers = [at for i, sample, at, _ in pair.reads
                       if i == breaker and turn <= at <= sample <= following.key_sample]
            assert bool(answers) == (blank == 1)
            assert all(at >= turn + blank * CYCLE for at in answers)
        else:
            assert heard[0] in (arq.CS_ACK, arq.CS_REQUEST, arq.CS_SPEED_UP)
        # Trimming changes the audio start with the waveform, never its symbol clock.
        assert pair.pulses[following.start_sample] - pair.pulses[turn] == min(1 + blank, 3) * CYCLE
    else:
        assert abs(following.start_sample - turn - CYCLE) <= round(.002 * FS)

    assert pair.received[sender][before:] == LINE
    arrived = max(t for i, t, _ in pair.delivery if i == sender)
    elapsed = (arrived - typed) / FS
    print(f'P{level} sender={sender} zero={zero} phase={phase} blank={blank} line={elapsed:.5f}s')
    assert 0 < elapsed < 5 * cycle / FS


@pytest.mark.parametrize('level', [1, 2, 3, 4])
@pytest.mark.parametrize('sender', [0, 1], ids=['caller-sends', 'called-sends'])
@pytest.mark.parametrize('zero', [False, True], ids=['default', 'zero'])
@pytest.mark.parametrize('phase', range(6))
def test_first_turn(level, sender, zero, phase):
    exchange(level, sender, zero, phase)


@pytest.mark.parametrize('sender', [0, 1], ids=['caller-sends', 'called-sends'])
@pytest.mark.parametrize('phase', range(12))
def test_the_sender_s_text_survives_a_break_in(sender, phase):
    pair = TurnPair(3, False)
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == arq.State.CONNECTED for s in pair.stations))
    text = bytes(33 + (i * 7 + i // 90) % 90 for i in range(300))
    pair.command(sender, 'data', text[:256])
    pair.command(sender, 'data', text[256:])
    if sender:
        pair.command(0, 'over')
    pair.advance_to(round(((14 if sender else 9) + phase * .3125) * FS))
    breaker = 1 - sender
    pair.command(breaker, 'data', LINE)
    pair.command(breaker, 'breakin')
    pair.until(lambda: pair.received[sender] == LINE, seconds=20)
    pair.command(breaker, 'over')
    pair.until(lambda: len(pair.received[breaker]) >= len(text), seconds=90)
    assert pair.received[breaker] == text and pair.received[sender] == LINE


@pytest.mark.parametrize('blank', [1, 3])
def test_missing_answer(blank):
    # The second word can answer the turn before the +2.5 s key.
    exchange(3, 0, False, 1, blank)


def test_repeat_request_also_shortens_the_cycle():
    exchange(3, 0, False, 1, erase_body=True)


def live_turn(tmp_path, role):
    from hfmodem.shrike.p3trial import ReplyClock
    from hfmodem.tests.shrike.onair_support import _Bench, _Rig, _Session

    session = _Session(role=role)
    a = session.host.arq
    a.cfg.speed_up, a.cfg.traffic_sl = 'hold', 1
    a.cycle_long = True
    grid = onair._MasterGrid(4 * FS, CYCLE, 8880, packet_n=onair.P3_PACKET_N,
                             cs_n=onair.P3_CS_N, d_max_n=6240)
    grid.protocol = spec.Protocol.PACTOR3
    grid.acquired = grid.corroborated = True
    grid.sending = role == arq.ISS
    grid.regear(True)
    grid.d_n, grid.d_ref_n = 5040, onair.P3_LONG_PACKET_N
    live = _Bench(seconds=14)
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, settle=.04, record_audio=False)
    tx.attach(session.host)
    session.host.peer = tx
    tx.live, tx.sessrx = live, session.rx
    tx.reply_clock = ReplyClock(entry_phase=1, pulse_epoch=grid.anchor)
    tx.defer_p3_cs = True
    tx.aim(grid, 0)
    a.on_host_data(LINE)
    return session, tx, live, grid


def test_live_long_sender_reads_the_body_before_answering(tmp_path):
    from hfmodem.tests.shrike.test_p3_long_changeover_short_answer_1121 import hold_window

    session, tx, live, grid = live_turn(tmp_path, arq.ISS)
    session.host.arq._start_next_packet()
    peer = tx.tx_audio_start + round(3.41 * FS)
    turn = placement.changeover_packet(b'hel', 0)
    live.audio[peer:peer + len(turn)] = turn
    session.rx._p3_answer_at = peer - grid.cycle_n
    read = hold_window(session, tx, live, grid, 0)
    assert session.rx.cs_heard == arq.CS_BREAKIN and not session.packets
    whole = onair._receive_changeover(live, grid, tx, session.host, session.rx,
        read.slot, read.whole, read.seg_start, live.audio[:0], 0, 1920)
    assert session.packets[0].packet[2:] == (b'hel', True)
    assert not grid.cycle_long and not grid.sending
    onair._regrid(live, grid, tx, session.host, session.rx, read.slot, whole, read.seg_start, 1920)
    session.host.tick(cycle_ticks=grid.ticks)
    tx.emit_pending_cs()
    assert tx._p3_emitted_cs == arq.CS_ACK and tx.slots_used == [0, 3]
    assert .90 * FS < tx.tx_audio_start - peer < .96 * FS


@pytest.mark.parametrize('word', [arq.CS_ACK, arq.CS_REQUEST, arq.CS_SPEED_UP])
def test_live_breaker_reads_the_first_answer(tmp_path, word):
    from hfmodem.shrike import p3frame, rxfront
    from hfmodem.tests.shrike.test_p3_cycle_owed_reads_1111 import hold_receive
    from hfmodem.tests.shrike.test_p3_long_changeover_short_answer_1121 import hold_window

    session, tx, live, grid = live_turn(tmp_path, arq.IRS)
    a, rx = session.host.arq, session.rx
    start = grid.anchor - round(3.44 * FS)
    # An established SL1 tracker. Two successive CRCs and our intervening
    # control measure the turnaround needed to place the changeover.
    rx._p3_clock_role, rx.sync.packet_level = arq.IRS, 1
    rx._p3_cycle_n = grid.cycle_n
    rx._p3_span = rxfront._frame_span(placement.LONG_PATHS[1])
    rx._p3_row0 = (start + len(placement.protocol_config().pulse()) // 2
                   + p3frame.DATA_OFFSET * rxfront.SPS - grid.cycle_n)
    for seq in (0, 1):
        tx.aim(grid, seq * grid.ticks)
        packet = placement.link_packet(1, b'long', 0x20 + seq, long_cycle=True, swapped=bool(seq))
        live.audio[start:start + len(packet)] = packet
        rx.new_cycle()
        token = a.begin_receive_opportunity()
        if seq:
            a.on_host_breakin()
        hold_receive(session, tx, grid, live)
        assert rx.frame_seen
        a.on_cycle(cycle_ticks=grid.ticks)
        tx.emit_pending_cs()
        a.finish_receive_opportunity(token)
        start += grid.cycle_n
    onair._grid_reversal(grid, session.host)
    assert grid.sending and grid.cycle_long and a.unconfirmed_breakin
    first = tx.tx_audio_start
    pulse = first + min(tx.tx_pulse_offsets)
    at = first + round(.93 * FS)
    answer = placement.control_burst(word, tail=False, swapped=False)
    live.audio[at:at + len(answer)] = answer
    read = hold_window(session, tx, live, grid, tx.slot)
    assert rx.cs_heard == word and read.slot == 4 and read.long_slot == 6
    assert not grid.cycle_long and tx.slots_used == [0, 3, 4]
    assert tx.tx_audio_start + min(tx.tx_pulse_offsets) == pulse + CYCLE
    assert a.unconfirmed_breakin == (word == arq.CS_REQUEST)
