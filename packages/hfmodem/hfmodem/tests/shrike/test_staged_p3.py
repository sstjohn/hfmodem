# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Sample-clock P3 continuations and PCM-only sessions."""
import random

import numpy as np
import pytest

from hfmodem.shrike.completion import Completion
from hfmodem.shrike.staged_runtime import StagedPactorRuntime


@pytest.mark.parametrize('method,args', [
    ('send_entry_packet', (1, b'entry', 0)),
    ('send_packet', (1, b'packet', 0)),
    ('send_long_packet', (1, b'long', 0)),
    ('send_cs', (0,)),
])
def test_p3_render_waits_for_admitted_consumed_end(method, args):
    s = StagedPactorRuntime(mycall='W9SSJ')
    done = getattr(s.tx, method)(*args)
    assert isinstance(done, Completion)
    emission = s._pending[0]
    assert s.tx.tx_end is None
    assert s.tx._p3_emitted_cs is None
    assert s.tx.tx_pulse_offsets is None
    s.complete(emission.key_sample)
    s.complete(emission.start_sample)
    s.complete(emission.end_sample)
    s.complete_tx(emission.token, emission.end_sample)
    assert s.tx.tx_end == emission.end_sample
    assert s.tx.tx_pulse_offsets is not None
    assert s._pending is None
    if method == 'send_cs':
        assert s.tx._p3_emitted_cs == 0


@pytest.mark.parametrize('method,args', [
    ('send_entry_packet', (1, b'entry', 0)),
    ('send_packet', (1, b'packet', 0)),
    ('send_packet', (1, b'turn', 0, True)),
    ('send_long_packet', (1, b'long', 0)),
    ('send_cs', (0,)),
])
def test_p3_refused_key_cannot_commit_render_bookkeeping(method, args):
    from hfmodem.shrike.arq import REFUSED
    s = StagedPactorRuntime(mycall='W9SSJ')
    done = getattr(s.tx, method)(*args)
    assert isinstance(done, Completion)
    results = []
    from hfmodem.shrike.completion import then
    then(done, results.append)
    emission = s._pending[0]
    s.complete(emission.key_sample, key_outcome='refused')
    s.complete_tx(emission.token, emission.key_sample, 'refused')
    assert results == [REFUSED]
    assert not s.tx.keyed
    assert s.tx.tx_end is None
    assert s.tx.tx_pulse_offsets is None
    assert s.tx._p3_emitted_cs is None
    assert s.tx._p3_emitted_turn is None


def test_short_reply_window_uses_actual_samples_of_clamped_p3_turn(monkeypatch):
    from hfmodem.shrike import spec
    from hfmodem.shrike.arq import ISS, State, _Packet

    s = StagedPactorRuntime(mycall='W9SSJ', level=3, settle_samples=0)
    s.complete(3000)
    s.ptc.protocol = spec.Protocol.PACTOR3
    a = s.ptc.arq
    a.state, a.role, a.cycle_long = State.CONNECTED, ISS, True
    packet = _Packet(0, b'turn', 1, breakin=True)
    a._inflight = packet
    grid = s.tx.raster = s._grid(2760)
    grid.protocol = spec.Protocol.PACTOR3
    grid.regear(True)
    s.tx.aim(grid, 0)

    def place():
        s.tx.boundary = 2760 + lead
        s.tx.placed = True
        return ''

    _, lead = s.tx._p3_breakin_audio(packet.payload, packet.status, s.tx._flip())
    monkeypatch.setattr(s.tx, '_place_breakin', place)
    s.tx.send_packet(packet.sl, packet.payload, packet.status, True)
    emission = s._pending[0]
    assert emission.key_sample == emission.start_sample == 3000
    s.complete(emission.key_sample)
    s.complete(emission.end_sample)
    s.complete_tx(emission.token, emission.end_sample)

    assert not s.tx.p3_short_answer(emission.end_sample - 1)
    assert s.tx.p3_short_answer(emission.end_sample)
    assert not a.cycle_long and not grid.cycle_long
    assert grid._p3_keyed_reply[1:3] == (emission.start_sample, emission.end_sample)


def p3_pair(**kwargs):
    from hfmodem.tests.shrike.test_staged_runtime import Pair
    # Keep the established P3 turnover scenes on their original zero-delay
    # channel; exercise a delayed shared P1 opening explicitly below.
    kwargs.setdefault('delay', 0)
    return Pair(level=3, **kwargs)


def test_first_p3_word_changes_cycle_on_a_steady_path(tools, monkeypatch):
    """Seed 6, 12 dB in 3 kHz, independent noise in each direction."""
    from dataclasses import replace
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.spec import Protocol
    from hfmodem.tests.shrike.test_staged_runtime import Pair

    class SteadyPair(Pair):
        def record(self, i, ack):
            super().record(i, ack)
            for j in range(-len(ack.transmissions), 0):
                tx = self.transmissions[i][j]
                rms = np.sqrt(np.mean(tx.pcm ** 2))
                self.transmissions[i][j] = replace(tx, pcm=.1 * (tx.pcm / rms))

    pair = SteadyPair(level=3, block=4800)
    sigma = np.sqrt(48000 / 6000 / 10 ** 1.2)
    for station, seed in zip(reversed(pair.stations), np.random.SeedSequence(6).spawn(2)):
        def receive(sample, pcm, read=station.receive, rng=np.random.default_rng(seed)):
            return read(sample, pcm + .1 * rng.normal(0, sigma, len(pcm)))
        monkeypatch.setattr(station, 'receive', receive)
    data = b' '.join((tools / 'consolelib' / 'lorem-body.txt').read_bytes().split())[:600]
    caller, answering = pair.stations
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: caller.ptc.arq.state == answering.ptc.arq.state == State.CONNECTED)
    pair.command(0, 'data', data)
    pair.until(lambda: caller.ptc.arq.cycle_long, seconds=3)
    pair.until(lambda: pair.received[1] == data, seconds=30)
    assert all(s.ptc.protocol == Protocol.PACTOR3 for s in pair.stations)


@pytest.mark.parametrize('delay', [0, 720, *range(1550, 1571)])
@pytest.mark.parametrize('caller', [0, 1])
def test_normal_opening_upgrades_from_pcm_and_delivers_p3(delay, caller):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.spec import Protocol
    pair = p3_pair(delay=delay)
    answerer = 1 - caller
    a, b = pair.stations[caller], pair.stations[answerer]
    pair.command(caller, 'connect', b.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    payload = bytes(range(256)) * 2
    pair.command(caller, 'data', payload)
    pair.until(lambda: bytes(pair.received[answerer]) == payload
               and a.flow().confirmed_original == len(payload), seconds=180)
    reverse_payload = bytes(reversed(range(256)))
    trace_start = len(pair.trace)
    pair.command(answerer, 'data', reverse_payload)
    pair.command(answerer, 'breakin')
    pair.until(lambda: bytes(pair.received[caller]) == reverse_payload
               and b.flow().confirmed_original == len(reverse_payload), seconds=180)
    assert bytes(pair.received[answerer]) == payload
    assert any(i == answerer and event[0] == 'tx' and 'BREAK-IN' in event[1]
               and event[2] == 'sent' for i, _, event in pair.trace[trace_start:])
    assert all(s.ptc.protocol == Protocol.PACTOR3 for s in pair.stations)


@pytest.mark.parametrize('caller', [0, 1])
def test_zero_switching_fifty_ms_opening_data_and_breakin(caller):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.spec import Protocol
    pair = p3_pair(delay=2400, settle_samples=0, ptt_tail_samples=0,
                   receive_guard_samples=0)
    answerer = 1 - caller
    a, b = pair.stations[caller], pair.stations[answerer]
    pair.command(caller, 'connect', b.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    first, second = bytes(range(256)) * 2, bytes(reversed(range(256)))
    pair.command(caller, 'data', first)
    pair.until(lambda: a.flow().confirmed_original == len(first), seconds=180)
    pair.command(answerer, 'data', second)
    pair.command(answerer, 'breakin')
    pair.until(lambda: b.flow().confirmed_original == len(second), seconds=180)
    assert bytes(pair.received[answerer]) == first
    assert bytes(pair.received[caller]) == second
    assert all(s.ptc.protocol == Protocol.PACTOR3 for s in pair.stations)
    assert any(i == answerer and event[0] == 'tx' and 'BREAK-IN' in event[1]
               and event[2] == 'sent' for i, _, event in pair.trace)


@pytest.mark.parametrize('content', [9, 86, 103, 10])
def test_a_changeover_behind_the_first_packets_stands_on_the_answers_pulse(content):
    """The trim gives a packet's transmission an end that moves 5 ms with its
    content. On a path with no delay a changeover ahead of the answer's own
    phase lost its first symbol to the longest of them, 9, 86 and 103 here."""
    from hfmodem.shrike import placement
    from hfmodem.shrike.arq import State
    rng = random.Random(content)
    first = bytes(b for b in rng.randbytes(80) if b not in (0x1c, 0x1e, 0x7f))[:52]
    second = b'abc' + rng.randbytes(45)
    pair = p3_pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(1, 'data', second)
    pair.command(0, 'data', first)
    pair.command(0, 'over')
    pair.until(lambda: bytes(pair.received[0]) == second, seconds=30)
    assert bytes(pair.received[1]) == first
    answerer = pair.stations[1].tx
    sent = [(t, len(t.pcm) / 48000) for t in pair.transmissions[1]]
    answer = next(t for t, s in sent if .23 < s < .24)
    changeover = next(t for t, s in sent if .81 < s < .82)
    pulse = answer.start_sample + answerer._p3_control_lead(0)
    center = int(np.argmax(placement.changeover_config().pulse()))
    head = changeover.start_sample + center - placement.leading_trim(
        placement.changeover_packet(b'abc', 0))
    phase = (head - pulse) % 60000
    assert min(phase, 60000 - phase) <= 48


def p3_session_trace(*, block=480, reverse=False):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.spec import Protocol
    pair = p3_pair(block=block, reverse=reverse)
    a, b = pair.stations
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    first, second = bytes(range(256)) * 8, bytes(reversed(range(256))) * 4
    pair.command(0, 'data', first)
    pair.until(lambda: bytes(pair.received[1]) == first and a.flow().native_pending_original == 0,
               seconds=180)
    pair.command(1, 'data', second)
    pair.command(0, 'over')
    pair.until(lambda: bytes(pair.received[0]) == second, seconds=180)
    assert all(s.ptc.protocol == Protocol.PACTOR3 for s in pair.stations)
    pair.command(1, 'close')
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
                          for s in pair.stations), seconds=180)
    assert b.ptc.arq.goodbye_acked
    assert bytes(pair.received[0]) == second
    assert bytes(pair.received[1]) == first
    for s, payload in zip(pair.stations, (first, second)):
        assert s.flow().accepted_original == s.flow().confirmed_original == len(payload)
        assert s.flow().native_pending_original == 0
    sent = [event[2][1] for event in pair.trace if event[2][0] == 'tx']
    assert any('LONG' in label for label in sent)
    assert any(label.startswith('CS4') for label in sent)
    assert any(label.startswith('SL4') for label in sent)
    assert any(label.startswith('CS6') for label in sent)
    packets = [dict(event[3]) for _, _, event in pair.trace
               if event[:2] == ('tx-detail', 'waveform')]
    data = [packet for packet in packets if packet['packet_kind'] == 'DATA']
    assert len({packet['speed_level'] for packet in data}) >= 2
    cycles = [packet['long_cycle'] for packet in data]
    assert (False, True) in set(zip(cycles, cycles[1:]))
    assert not any(event[2][0] == 'tx' and event[2][-1] != 'sent' for event in pair.trace)
    return pair


def test_p3_full_byte_exchange_speed_cycle_turnover_and_acknowledged_close():
    p3_session_trace()


@pytest.mark.parametrize('long_cycle', [False, True])
def test_p3_answer_then_silence_still_answers_each_cycle(long_cycle):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.spec import Protocol
    pair = p3_pair()
    receiver = pair.stations[1]
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', bytes(range(256)) * 8 if long_cycle else bytes(range(32)))
    pair.until(lambda: receiver.ptc.protocol == Protocol.PACTOR3
               and receiver.ptc.arq.cycle_long == long_cycle
               and receiver._pending is not None)
    start = receiver._pending[0]
    used = len(receiver.tx.slots_used)
    slot = receiver.tx.slot
    ticks = 3 if long_cycle else 1
    pair.muted.add(0)
    pair.until(lambda: len(receiver.tx.slots_used) >= used + 3)
    replies = [tx for tx in pair.transmissions[1] if tx.key_sample >= start.key_sample]
    assert len(replies) == 3
    assert receiver.tx.slots_used[used:] == [slot + i * ticks for i in range(3)]
    assert [tx.key_sample for tx in replies] == [start.key_sample + i * ticks * 60000 for i in range(3)]


def test_p3_identical_events_and_pcm_despite_wall_cost_chunks_and_endpoint_order(monkeypatch):
    from types import SimpleNamespace
    from itertools import count
    import numpy as np
    from hfmodem.shrike import onair
    reference = p3_session_trace()
    for block, reverse, step in ((480, False, 1000.), (137, True, .000001)):
        clock = count(0., step)
        # Elapsed CPU time is diagnostic only for this explicitly fixed-work
        # receiver. Simulate radically different costs without sleeping.
        monkeypatch.setattr(onair, 'time', SimpleNamespace(perf_counter=lambda: next(clock)))
        repeated = p3_session_trace(block=block, reverse=reverse)
        for i in range(2):
            assert [e for e in reference.trace if e[0] == i] == [
                e for e in repeated.trace if e[0] == i]
            assert len(reference.transmissions[i]) == len(repeated.transmissions[i])
            for a, b in zip(reference.transmissions[i], repeated.transmissions[i]):
                assert (a.key_sample, a.start_sample, a.end_sample, a.unkey_sample) == (
                    b.key_sample, b.start_sample, b.end_sample, b.unkey_sample)
                # Within-run repeat comparison, never a persisted float hash.
                np.testing.assert_array_equal(a.pcm, b.pcm)


def test_staged_p3_emission_evidence_has_no_wall_clock_envelope(monkeypatch):
    from hfmodem.core import tx_events
    def forbidden(*args, **kwargs):
        raise AssertionError('staged emission journal consulted the wall clock')
    monkeypatch.setattr(tx_events.TxEvents, 'record', forbidden)
    station = StagedPactorRuntime(mycall='W9SSJ')
    station.tx.send_packet(1, b'journal', 0)
    emission = station._pending[0]
    station.complete(emission.key_sample)
    station.complete(emission.start_sample)
    station.complete(emission.end_sample)
    ack = station.complete_tx(emission.token, emission.end_sample)
    details = [row for row in ack.observations if row[0] == 'tx-detail']
    assert len(details) == 1 and details[0][1] == 'waveform'


@pytest.mark.parametrize('method,args', [
    ('send_entry_packet', (1, b'entry', 0)),
    ('send_packet', (4, b'packet', 0)),
    ('send_packet', (1, b'turn', 0, True)),
    ('send_long_packet', (4, b'long', 0)),
    ('send_cs', (0,)),
    ('send_cs', (5,)),
])
def test_p3_staged_pcm_matches_realtime_renderer(monkeypatch, tmp_path, method, args):
    import numpy as np
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike.onair_support import _Bench, _Rig
    live = _Bench(seconds=10)
    realtime = onair.RadioTx(rig=_Rig(), transmit=True, outdir=tmp_path,
                            record_audio=False, settle=.04)
    realtime.live = live
    from hfmodem.shrike.ptc import PtcHost
    realtime.attach(PtcHost(peer=realtime, mycall='W9SSJ'))
    recordings = []
    transmit = live.transmit
    def record(pcm, **kwargs):
        recordings.append(pcm.copy())
        return transmit(pcm, **kwargs)
    monkeypatch.setattr(live, 'transmit', record)
    staged = StagedPactorRuntime(mycall='W9SSJ')
    getattr(realtime, method)(*args)
    getattr(staged.tx, method)(*args)
    pcm = staged._pending[0].pcm
    assert len(pcm) == len(recordings[-1])
    np.testing.assert_allclose(pcm, recordings[-1], rtol=1e-7, atol=1e-8)
