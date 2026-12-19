# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Device-free staged P1 acceptance; only PCM travels between owners."""
import numpy as np
import pytest

from hfmodem.shrike.staged_runtime import CONTROL, CYCLE, StagedPactorRuntime


def test_connect_submission_does_not_advance_clock_or_complete():
    station = StagedPactorRuntime(mycall='W9SSJ')
    station.complete(137)
    ack = station.host(137, 0, 'connect', 'W1AW')
    tx, = ack.transmissions
    assert station.sample == 137
    assert tx.start_sample >= 137
    assert not tx.pcm.flags.writeable
    assert station.tx.tx_end is None
    assert station.next_event_sample() == tx.key_sample
    assert next(e for e in station.events() if e.event_id == 'tx:unkey').stage == 'TX-COMPLETE'
    station.complete(tx.key_sample)
    station.complete(tx.start_sample)
    station.complete(tx.end_sample)
    assert station.tx.tx_end is None
    station.complete_tx(tx.token, tx.end_sample)
    assert station.tx.tx_end == tx.end_sample
    with pytest.raises(ValueError):
        station.complete_tx(tx.token, tx.end_sample)


def test_unsupported_levels_are_not_silent_fallbacks():
    for level in (2, 5):
        with pytest.raises(ValueError, match='P1'):
            StagedPactorRuntime(mycall='W9SSJ', level=level)


class Pair:
    def __init__(self, *, block=480, reverse=False, delay=720, **runtime):
        self.stations = [StagedPactorRuntime(mycall=call, **runtime) for call in ('W9SSJ', 'W1AW')]
        self.delay = delay
        self.path_offsets = [0, 0]
        self.block, self.reverse, self.sample = block, reverse, 0
        self.transmissions = [[], []]
        self.received = [bytearray(), bytearray()]
        self.trace = []
        self.sequences = [0, 0]
        self.muted = set()

    def record(self, i, ack):
        self.transmissions[i].extend(ack.transmissions)
        self.received[i].extend(ack.delivery)
        self.trace.extend((i, ack.sample, event) for event in ack.observations)

    def command(self, i, command, argument=None):
        station = self.stations[i]
        self.record(i, station.complete(self.sample))
        self.record(i, station.host(self.sample, self.sequences[i], command, argument))
        self.sequences[i] += 1

    def step(self):
        nexts = [s.next_event_sample() for s in self.stations]
        stop = min([self.sample + self.block] + [n for n in nexts if n is not None])
        pcm = [np.zeros(stop - self.sample) for _ in self.stations]
        for dst in range(2):
            if 1 - dst in self.muted:
                continue
            for tx in self.transmissions[1 - dst]:
                delay = self.delay + self.path_offsets[1 - dst]
                start, end = tx.start_sample + delay, tx.end_sample + delay
                lo, hi = max(self.sample, start), min(stop, end)
                if lo < hi:
                    pcm[dst][lo-self.sample:hi-self.sample] += tx.pcm[lo-start:hi-start]
        order = (1, 0) if self.reverse else (0, 1)
        for i in order:
            s = self.stations[i]
            self.record(i, s.complete(stop))
            if s._pending is not None and s._pending[3] is None:
                emission = s._pending[0]
                self.transmissions[i].remove(emission)
                self.record(i, s.complete_tx(emission.token, stop, 'refused'))
            if s._pending is not None and s._pending[0].end_sample == stop:
                self.record(i, s.complete_tx(s._pending[0].token, stop))
            self.record(i, s.receive(stop, pcm[i]))
            self.record(i, s.dispatch_host(stop))
            self.record(i, s.timers(stop))
            self.record(i, s.barrier(stop))
        self.sample = stop

    def until(self, predicate, seconds=60):
        end = self.sample + round(seconds * 48000)
        count = 0
        while not predicate() and self.sample < end:
            self.step()
            count += 1
            assert count < 100000, 'same-sample event did not quiesce'
        assert predicate(), (self.delay, [(s.ptc.arq.state, s.ptc.arq.role, s.flow()) for s in self.stations],
                             [[(t.key_sample, t.start_sample, t.end_sample) for t in ts[-3:]]
                              for ts in self.transmissions])


def session_trace(*, block=480, reverse=False):
    from hfmodem.shrike.arq import State
    pair = Pair(block=block, reverse=reverse)
    a, b = pair.stations
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    first = b'forward' + bytes(range(256))
    second = b'reverse' + bytes(reversed(range(256)))
    pair.command(0, 'data', first)
    pair.until(lambda: first in pair.received[1] and a.flow().native_pending_original == 0)
    pair.command(1, 'data', second)
    pair.command(0, 'over')
    pair.until(lambda: second in pair.received[0])
    assert all(s.ptc.protocol.value == 'PACTOR-1' for s in pair.stations)
    # Native disconnect drains admitted data before QRT. Ask while the last
    # payload is still awaiting its ACK, as a feeder ending its offer stream does.
    pair.command(1, 'close')
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING) for s in pair.stations))
    assert bytes(pair.received[0]) == second
    assert bytes(pair.received[1]) == first
    assert a.flow().confirmed_original == a.flow().accepted_original == len(first)
    assert b.flow().confirmed_original == b.flow().accepted_original == len(second)
    assert b.ptc.arq.goodbye_acked
    assert b.flow().native_pending_original == 0
    assert all(not s.ptc.arq.goodbye_unplaceable for s in pair.stations)
    return pair


def test_a_longpath_call_is_answered_and_linked_on_the_longpath_cycle(monkeypatch):
    from types import SimpleNamespace
    from hfmodem.shrike import compress, onair, pactor1, spec
    from hfmodem.shrike.arq import State
    grids = []
    called_grid = onair._called_grid
    def capture(*args, **kwargs):
        grids.append(called_grid(*args, **kwargs))
        return grids[-1]
    monkeypatch.setattr(onair, '_called_grid', capture)
    pair = Pair()
    callee = pair.stations[1]
    cycle = round(spec.CYCLE_SHORT_LONGPATH_S * 48000)
    original = b'longpath answered\r'
    wire = b'1w9ssj\r' + compress.transparent(original)
    capacity = pactor1.DATA_FIELD[100]
    fields = [wire[n:n+capacity] for n in range(0, len(wire), capacity)]
    # A waveform-only caller on the 1.4 s cycle; each packet is sent twice.
    bursts, slot = [(0, pactor1.connect_signal('W1AW', variant='longpath', invert=True,
                                               lead_s=0, tail_s=0))], 1
    for number, field in enumerate(fields, 1):
        for _ in range(2):
            bursts.append((slot * cycle, pactor1.packet_signal(field, 100,
                packet_count=number % 4, invert=not slot % 2, lead_s=0, tail_s=0)))
            slot += 1
    at = 4800
    pair.transmissions[0] = [SimpleNamespace(start_sample=at + offset,
                                             end_sample=at + offset + len(pcm), pcm=pcm)
                             for offset, pcm in bursts]
    pair.until(lambda: original in pair.received[1])
    assert callee.ptc.arq.state == State.CONNECTED
    assert callee.ptc.arq.connect_variant == 'longpath'
    grid, = grids
    assert grid.slot_n == round(1.4 * 48000)
    # The caller falls silent: the callee repeats its answer in every 1.4 s slot.
    pair.until(lambda: pair.sample > at + (slot + 4) * cycle)
    keyed = [tx.start_sample for tx in pair.transmissions[1]]
    assert len(keyed) >= slot + 3
    assert np.diff(keyed).tolist() == [cycle] * (len(keyed) - 1)


TAPE_REF_S = .020
"""Where a robust caller's P2 phase references stand past its call's comb:
18.7-21.2 ms for KJ5XF (14120 kHz, 2026-12-11) and K4MCK (Kiwi 0925)."""

TAPE_REPLY_S = (.840, .847)
"""A stock callee's P2 word, reference past the caller's, less its own FSK
turnaround past the 0.88 s frame: NC3Z 0.841-0.844, AI4Y 0.842-0.846."""


def _robust_caller(schedule, at=4800):
    """A stock robust caller keying `schedule`, one name or None per slot, on the
    call's comb, its P2 bursts alternating arrangement slot by slot."""
    from types import SimpleNamespace
    from hfmodem.shrike import onair, pactor1, pactor2, placement, robust, spec
    bridge = robust.Bridge('W9SSJ', 0)
    bridge.prepare()
    p2 = round(TAPE_REF_S * 48000) - pactor2.pulse_lead()
    entry = onair._trim_silence(placement.link_packet(1, b'', 0x1a, flush=placement.ENTRY_FLUSH))
    data = onair._trim_silence(placement.link_packet(1, b'r-ok\r', spec.status_byte(3), swapped=True))
    bursts = []
    for slot, name in enumerate(schedule):
        swapped = bool(slot & 1)
        if name is not None:
            offset, pcm = {
                'call': (0, pactor1.connect_signal('W1AW', variant='robust', invert=True,
                                                   lead_s=0, tail_s=0)),
                'opening': (p2, pactor2.k9_opening(swapped=swapped)),
                'callsign': (p2, bridge.packets[swapped][0]),
                'entry': (onair.RadioTx.entry_delay_n, entry),
                'data': (onair.RadioTx.entry_delay_n, data),
            }[name]
            bursts.append(SimpleNamespace(start_sample=at + slot * CYCLE + offset,
                                          end_sample=at + slot * CYCLE + offset + len(pcm), pcm=pcm))
    return bursts


def _keyed(pair, heard):
    """Each callee transmission as (slot on the call's comb, what it was, start)."""
    whats = [e[1] for i, _, e in pair.trace if i == 1 and e[0] == 'tx' and e[2] == 'sent']
    return [((tx.start_sample - heard) // CYCLE, what, tx.start_sample)
            for tx, what in zip(pair.transmissions[1], whats)]


def _air(pair, n):
    air = np.zeros(n)
    for tx in pair.transmissions[1]:
        air[tx.start_sample:tx.end_sample] += tx.pcm[:max(0, n - tx.start_sample)]
    return air


def test_a_robust_call_is_answered_bridged_and_linked_in_pactor3():
    """The called side of Robust Connect against a caller timed off the tapes:
    the call until answered, the k9 opening, the level-2 callsign packet, the
    PACTOR-3 entry and a data packet."""
    from hfmodem.shrike import p1rx, robust, spec
    from hfmodem.shrike.arq import State
    pair = Pair(level=3)
    callee = pair.stations[1]
    at = 4800
    pair.transmissions[0] = _robust_caller(
        ['call', 'call', 'call', 'opening', 'callsign', 'entry', 'entry', 'data', 'data'], at)
    pair.until(lambda: b'r-ok\r' in pair.received[1])
    assert callee.ptc.arq.state == State.CONNECTED and callee.ptc.arq.dxcall == 'W9SSJ'
    assert callee.ptc.protocol == spec.Protocol.PACTOR3
    assert callee.tx.raster.robust_reply_n is None
    assert any(i == 1 and e[0] == 'link' and e[1].endswith('CONNECTED to W9SSJ')
               for i, _, e in pair.trace)
    heard = at + pair.delay
    keyed = _keyed(pair, heard)
    air = _air(pair, heard + 10 * CYCLE)
    # The answer word in every slot that holds the call, the turnaround past
    # the 0.88 s frame and complemented slot by slot on the call's shift.
    grid = callee.tx.raster
    turnaround = grid.answer_n - p1rx.CALL_B_N
    answers = [(slot, start) for slot, what, start in keyed if what.startswith('ROBUST ANSWER')]
    assert [slot for slot, _ in answers] == list(range(answers[0][0], 3)) and answers[0][0] <= 1
    for slot, start in answers:
        assert start == heard + slot * CYCLE + p1rx.CALL_B_N + turnaround
        word = p1rx.read_held_answer(air, start, sense=1 ^ (slot & 1),
                                     words={0: p1rx.ROBUST_CS_WORDS[0]})
        assert word is not None and word.errors == 0 and word.bits == 20, slot
    # P2 CS1 to the opening, entry 6 to the callsign, where a stock callee keys
    # them behind the same turnaround and in the arrangement of the burst.
    for slot, entry_word in ((3, 0), (4, 6)):
        ref = heard + slot * CYCLE + round(TAPE_REF_S * 48000)
        lo, hi = (ref + turnaround + round(t * 48000) for t in TAPE_REPLY_S)
        got = robust.acquire(air, (lo + hi) // 2, radius=(hi - lo) // 2 + 48,
                             preferred_swap=bool(slot & 1))
        assert got is not None and (got.entry, got.swapped) == (entry_word, bool(slot & 1)), slot
        assert lo <= got.at <= hi, (slot, (got.at - ref - turnaround) / 48000)
    # The entry is answered in PACTOR-3 in its own slot.
    assert [what.split()[0] for slot, what, _ in keyed if slot == 5] == ['CS1']


@pytest.mark.parametrize('residual', [0, 1440])
def test_the_transmit_residual_keys_the_robust_answer_that_much_earlier(residual):
    from hfmodem.shrike import onair, p1rx
    pair = Pair(level=3, tx_residual_samples=residual)
    at = 4800
    pair.transmissions[0] = _robust_caller(['call', 'call'], at)
    pair.until(lambda: _keyed(pair, at + pair.delay))
    slot, what, start = _keyed(pair, at + pair.delay)[0]
    assert what.startswith('ROBUST ANSWER')
    assert start == (at + pair.delay + slot * CYCLE + p1rx.CALL_B_N
                     + round(onair.ROBUST_ANSWER_S * 48000) - residual)


def test_a_repeated_callsign_draws_entry_6_again():
    from hfmodem.shrike import spec
    pair = Pair(level=3)
    at = 4800
    pair.transmissions[0] = _robust_caller(
        ['call', 'opening', 'callsign', 'callsign', 'entry', 'data', 'data'], at)
    pair.until(lambda: b'r-ok\r' in pair.received[1])
    keyed = _keyed(pair, at + pair.delay)
    assert [(slot, what.split(' phase')[0]) for slot, what, _ in keyed if 2 <= slot <= 3] == [
        (2, 'P2 entry 6'), (3, 'P2 entry 6')]
    assert [what.split()[0] for slot, what, _ in keyed if slot == 4] == ['CS1']
    assert pair.stations[1].ptc.protocol == spec.Protocol.PACTOR3


def test_a_caller_that_never_enters_pactor3_is_answered_in_pactor2():
    """Past `GRANT_BUDGET` grants the caller is still sending its callsign
    packet: the answer is its counter's P2 word, never a P3 control."""
    from hfmodem.shrike import ptc, spec
    pair = Pair(level=3)
    at = 4800
    slots = 3 + ptc.GRANT_BUDGET + 3
    pair.transmissions[0] = _robust_caller(['call', 'opening'] + ['callsign'] * (slots - 2), at)
    pair.until(lambda: pair.sample > at + (slots + 1) * CYCLE)
    callee = pair.stations[1]
    words = [what.split(' phase')[0] for slot, what, _ in _keyed(pair, at + pair.delay)
             if 2 <= slot < slots]
    assert words == (['P2 entry 6'] * ptc.GRANT_BUDGET
                     + ['P2 CS2 REQ'] * (slots - 2 - ptc.GRANT_BUDGET)), words
    assert callee.ptc.protocol == spec.Protocol.PACTOR2
    assert spec.Protocol.PACTOR3 in callee.ptc._ruled_out


def test_a_caller_that_never_opens_is_given_up_after_the_bridge_budget():
    from hfmodem.shrike import onair
    from hfmodem.shrike.arq import State
    pair = Pair(level=3)
    at = 4800
    slots = onair.ROBUST_CALLEE_CYCLES + 6
    pair.transmissions[0] = _robust_caller(['call'] * slots, at)
    pair.until(lambda: pair.sample > at + (slots + 1) * CYCLE, seconds=120)
    keyed = _keyed(pair, at + pair.delay)
    answers = [slot for slot, what, _ in keyed if what.startswith('ROBUST ANSWER')]
    assert answers == list(range(answers[0], answers[0] + onair.ROBUST_CALLEE_CYCLES + 1))
    assert pair.stations[1].ptc.arq.state != State.CONNECTED
    assert not pair.stations[1].ptc.robust_answering


@pytest.mark.parametrize('contype, variant', [
    (2, 'normal'), (2, 'longpath'), (1, 'robust'),
    # A level-1 station has no PACTOR-3 grant for a robust caller.
    (3, 'robust'),
])
def test_a_refused_call_keys_nothing(contype, variant):
    from types import SimpleNamespace
    from hfmodem.shrike import pactor1
    from hfmodem.shrike.arq import State
    pair = Pair()
    callee = pair.stations[1]
    callee.ptc.arq.cfg.contype = contype
    call = pactor1.connect_signal('W1AW', variant=variant, lead_s=0, tail_s=0)
    pair.transmissions[0] = [SimpleNamespace(start_sample=4800, end_sample=4800 + len(call),
                                             pcm=call)]
    pair.until(lambda: pair.sample > 4800 + len(call) + 2 * CYCLE)
    assert pair.transmissions[1] == [] and callee.tx.raster is None
    assert callee.ptc.arq.state != State.CONNECTED


def test_every_tx_edge_is_a_deadline_and_unadmitted_work_blocks_time():
    s = StagedPactorRuntime(mycall='W9SSJ', ptt_tail_samples=731)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    assert {(e.event_id, e.sample) for e in s.events()} >= {
        ('tx:key', tx.key_sample), ('tx:start', tx.start_sample),
        ('tx:end', tx.end_sample), ('tx:unkey', tx.unkey_sample)}
    with pytest.raises(ValueError, match='split'):
        s.complete(tx.end_sample)


def test_native_packet_accounting_waits_for_consumed_end():
    from hfmodem.shrike.arq import State
    pair = Pair()
    a = pair.stations[0]
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', b'pending data')
    pair.until(lambda: a._pending is not None and a.ptc.arq._inflight is not None
               and b'pending' in a.ptc.arq._inflight.payload)
    packet = a.ptc.arq._inflight
    assert packet.sent_at_level == 0
    assert a.flow().host_pending_original == 0
    assert a.flow().native_pending_original == len(b'pending data')
    end = a._pending[0].end_sample
    pair.until(lambda: pair.sample >= end)
    assert packet.sent_at_level == 1


def test_completion_callback_failures_are_not_silenced():
    from hfmodem.shrike.completion import then
    s = StagedPactorRuntime(mycall='W9SSJ', settle_samples=0)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    def failed(_):
        raise RuntimeError('continuation failed')
    then(s._pending[1], failed)
    s.complete(0)
    s.complete(tx.end_sample)
    with pytest.raises(RuntimeError, match='continuation failed'):
        s.complete_tx(tx.token, tx.end_sample)
    assert s._pending is None


def test_failure_after_a_continuation_submits_more_io_is_not_silenced():
    from hfmodem.shrike.completion import Completion, then
    first, second = Completion(), Completion()
    continued = then(first, lambda _: second)
    def failed(_):
        raise RuntimeError('nested continuation failed')
    then(continued, failed)
    first.resolve()
    first.check()
    second.resolve()
    with pytest.raises(RuntimeError, match='nested continuation failed'):
        second.check()


def test_rx_before_key_is_not_erased():
    s = StagedPactorRuntime(mycall='W9SSJ')
    s.complete(137)
    tx, = s.host(137, 0, 'connect', 'W1AW').transmissions
    s.complete(tx.key_sample)
    s.receive(137, np.ones(137))
    np.testing.assert_array_equal(s._buffer, np.ones(137))


def test_two_stations_connect_exchange_and_close():
    session_trace()


def silent_slot_trace(*, block=480, reverse=False):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.staged_runtime import CYCLE
    pair = Pair(block=block, reverse=reverse)
    receiver = pair.stations[1]
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', b'answer this packet')
    pair.until(lambda: b'answer this packet' in pair.received[1])
    assert receiver._pending is not None
    first = receiver._pending[0]
    slot = receiver.tx.slot
    used = len(receiver.tx.slots_used)
    # The decoded packet has queued its ACK in RX, ahead of TIMERS. All
    # following receive slots are silent, so native ticks must request repeats.
    pair.muted.add(0)
    pair.until(lambda: len(receiver.tx.slots_used) >= used + 4)
    assert receiver.tx.slots_used[used:] == list(range(slot, slot + 4))
    replies = [tx for tx in pair.transmissions[1] if tx.key_sample >= first.key_sample]
    assert len(replies) == 4
    assert [tx.key_sample for tx in replies] == [first.key_sample + i * CYCLE for i in range(4)]
    assert not receiver.ptc.arq._rx_this_cycle
    return pair


@pytest.mark.parametrize('block,reverse', [(480, False), (137, True), (317, False)])
def test_pending_ack_then_silence_keys_every_grid_slot(block, reverse):
    silent_slot_trace(block=block, reverse=reverse)


def test_pending_rx_ack_keeps_its_native_tick_visible(monkeypatch):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.staged_runtime import Event
    pair = Pair()
    receiver = pair.stations[1]
    receive, replies = receiver.receive, []
    def record_reply(sample, pcm):
        ack = receive(sample, pcm)
        if ack.transmissions:
            replies.append(ack)
        return ack
    monkeypatch.setattr(receiver, 'receive', record_reply)
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', b'answer this packet')
    pair.until(lambda: b'answer this packet' in pair.received[1])
    ack = replies[-1]
    assert ack.delivery == b'answer this packet'
    assert Event(ack.sample, 'link:grid', 'TIMERS') in ack.due


@pytest.mark.parametrize('trace', [session_trace, silent_slot_trace])
def test_repeated_sessions_are_invariant_to_fragmentation_and_station_order(monkeypatch, trace):
    reference = trace()
    # Wall time may be perturbed independently of both admitted sample clocks.
    import hfmodem.shrike.ptc as ptc
    monkeypatch.setattr(ptc.time, 'monotonic', lambda: 10**9)
    for block, reverse in ((480, False), (137, True), (317, False), (480, True)):
        other = trace(block=block, reverse=reverse)
        for i in range(2):
            assert [e for e in other.trace if e[0] == i] == [e for e in reference.trace if e[0] == i]
        assert other.received == reference.received
        for got, want in zip(other.transmissions, reference.transmissions):
            assert len(got) == len(want)
            for a, b in zip(got, want):
                assert (a.key_sample, a.start_sample, a.end_sample, a.unkey_sample) == (
                    b.key_sample, b.start_sample, b.end_sample, b.unkey_sample)
                np.testing.assert_allclose(a.pcm, b.pcm, rtol=1e-7, atol=1e-8)


def test_realtime_emission_never_enters_staged_code(monkeypatch, tmp_path):
    from hfmodem.shrike.completion import Completion
    from hfmodem.tests.shrike.onair_support import _Bench, _Rig
    def forbidden(*args, **kwargs):
        raise AssertionError('real-time runtime entered staged code')
    for name, value in vars(StagedPactorRuntime).items():
        if callable(value):
            monkeypatch.setattr(StagedPactorRuntime, name, forbidden)
    monkeypatch.setattr(Completion, '__init__', forbidden)
    from hfmodem.shrike import arq, completion, onair, ptc
    for module in (arq, completion, onair, ptc):
        monkeypatch.setattr(module, 'then', forbidden, raising=False)
    rig, live = _Rig(), _Bench(seconds=10)
    tx = onair.RadioTx(rig=rig, transmit=True, outdir=tmp_path,
                      record_audio=False, settle=.04)
    tx.live = live
    tx.connect_burst('W9SSJ', 'W1AW')
    tx.send_p1_packet(b'payload', 200, 1)
    tx.send_p1_cs(0)
    tx.send_p1_breakin(b'reverse', 200, 0)
    assert rig.edges == [True, False] * 4
    assert len(tx.keyed) == len(live.emissions) == 4
    assert tx.tx_end == live.emissions[-1][1]


def test_staged_uses_the_realtime_pcm_render(monkeypatch, tmp_path):
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike.onair_support import _Bench, _Rig
    staged = StagedPactorRuntime(mycall='W9SSJ')
    live = _Bench(seconds=10)
    realtime = onair.RadioTx(rig=_Rig(), transmit=True, outdir=tmp_path,
                            record_audio=False, settle=.04)
    realtime.live = live
    recordings = []
    transmit = live.transmit
    def record(pcm, **kwargs):
        recordings.append(pcm.copy())
        return transmit(pcm, **kwargs)
    monkeypatch.setattr(live, 'transmit', record)
    for method, args in (('connect_burst', ('W9SSJ', 'W1AW')),
                         ('send_p1_packet', (b'payload', 200, 1)),
                         ('send_p1_cs', (0,)),
                         ('send_p1_breakin', (b'reverse', 200, 0))):
        # Fresh renderers give both paths the same native initial shift/state.
        staged = StagedPactorRuntime(mycall='W9SSJ')
        realtime.shift_inverted = False
        realtime.p1_status_bits45 = 0
        getattr(realtime, method)(*args)
        getattr(staged.tx, method)(*args)
        pcm = staged._pending[0].pcm
        assert len(pcm) == len(recordings[-1])
        np.testing.assert_allclose(pcm, recordings[-1], rtol=1e-7, atol=1e-8)


def test_refused_key_has_no_key_edge_and_no_success_accounting():
    s = StagedPactorRuntime(mycall='W9SSJ')
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    ack = s.complete(tx.key_sample, key_outcome='refused')
    assert ('key', True) not in ack.observations
    s.complete_tx(tx.token, tx.key_sample, 'refused')
    assert s.tx.tx_end is None
    assert not s.tx.keyed
    assert s.next_event_sample() > s.sample


def test_refused_key_does_not_hide_other_pending_deadlines():
    s = StagedPactorRuntime(mycall='W9SSJ')
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.ptc.busy_until = 13 / 48000
    s.complete(tx.key_sample, key_outcome='refused')
    assert {e.event_id for e in s.events()} >= {'tx:refused', 'host:busy_until'}


def test_partial_playback_cancel_releases_key_without_credit():
    s = StagedPactorRuntime(mycall='W9SSJ', ptt_tail_samples=731)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.complete(tx.key_sample)
    s.complete(tx.start_sample)
    stop = tx.start_sample + 100
    s.complete(stop)
    ack = s.complete_tx(tx.token, stop, 'cancelled')
    assert ('key', False) in ack.observations
    assert ('partial', tx.token.sequence, tx.start_sample, stop) in ack.observations
    assert s._pending is None and s._unkey is None
    assert not s.tx.keyed and s.tx.tx_end is None


def test_host_pending_is_bounded_separately_from_native_storage():
    from hfmodem.shrike.arq import State
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    a = pair.stations[0]
    pair.command(0, 'data', b'x' * 65536)
    pair.until(lambda: a.flow().native_pending_original == 65536)
    pair.command(0, 'data', b'y' * 65536)
    assert a.flow().host_pending_original == 65536
    assert a.flow().native_free_original == 0
    with pytest.raises(ValueError, match='capacity'):
        pair.command(0, 'data', b'z')


def test_due_host_timer_remains_visible_until_timers_stage():
    s = StagedPactorRuntime(mycall='W9SSJ')
    s.ptc.busy_until = 13 / 48000
    s.complete(13)
    assert ('host:busy_until', 13) in [(e.event_id, e.sample) for e in s.barrier(13).due]
    s.complete(13)
    s.timers(13)
    assert not any(e.event_id == 'host:busy_until' for e in s.events())


def test_refused_deferred_goodbye_ack_does_not_report_orderly_close():
    from hfmodem.shrike import spec
    from hfmodem.shrike.arq import REFUSED, State
    from hfmodem.shrike.completion import Completion
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    # Component test of the native receiver's post-emission continuation.
    receiver = pair.stations[1].ptc.arq
    pending = Completion()
    receiver.io.send_cs = lambda answer: pending
    payload = b'not data'
    status = spec.STATUS_QRT | receiver._expected_seq
    delivered = receiver.io.rcvd_total
    receiver.on_rx_packet(0, payload, status, True, protocol=spec.Protocol.PACTOR1)
    assert receiver.state == State.CONNECTED
    pending.resolve(REFUSED)
    pending.check()
    assert receiver.state == State.DISCONNECTING
    assert receiver._rx_close_pending
    assert receiver.io.rcvd_total == delivered

    pending = Completion()
    receiver.on_rx_packet(0, payload, status, True, protocol=spec.Protocol.PACTOR1)
    pending.resolve()
    pending.check()
    assert receiver.state in (State.DISCONNECTED, State.LISTENING)
    assert receiver.io.rcvd_total == delivered


def test_p1_session_does_not_consult_wall_time(monkeypatch):
    from types import SimpleNamespace
    from hfmodem.shrike import onair, ptc
    def forbidden():
        raise AssertionError('staged P1 used wall time')
    clock = SimpleNamespace(monotonic=forbidden, perf_counter=forbidden, time=forbidden)
    monkeypatch.setattr(onair, 'time', clock)
    monkeypatch.setattr(ptc, 'time', clock)
    session_trace()


def test_realtime_session_never_enters_staged_code(monkeypatch, tmp_path):
    from hfmodem.shrike.completion import Completion
    from hfmodem.tests.shrike.test_answer_loopback import test_an_answered_call_carries_data_both_ways
    def forbidden(*args, **kwargs):
        raise AssertionError('real-time session entered staged code')
    for name, value in vars(StagedPactorRuntime).items():
        if callable(value):
            monkeypatch.setattr(StagedPactorRuntime, name, forbidden)
    monkeypatch.setattr(Completion, '__init__', forbidden)
    from hfmodem.shrike import arq, completion, onair, ptc
    for module in (arq, completion, onair, ptc):
        monkeypatch.setattr(module, 'then', forbidden, raising=False)
    test_an_answered_call_carries_data_both_ways(monkeypatch, tmp_path,
        variant='normal', hz=120.0, noise=.05, ppm=0.0)


def test_tail_and_barrier_do_not_dispatch_host_work():
    s = StagedPactorRuntime(mycall='W9SSJ', ptt_tail_samples=731)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.complete(0)
    s.complete(tx.start_sample)
    s.complete(tx.end_sample)
    ack = s.complete_tx(tx.token, tx.end_sample)
    assert ('key', False) not in ack.observations
    s.host(tx.end_sample, 1, 'abort')
    s.barrier(tx.end_sample)
    assert s.ptc.arq.dxcall == 'W1AW'
    ack = s.complete(tx.unkey_sample)
    assert ('key', False) in ack.observations
    assert any(e.event_id == 'host:queue' for e in s.barrier(tx.unkey_sample).due)
    s.complete(tx.unkey_sample)
    s.dispatch_host(tx.unkey_sample)
    assert s.ptc.arq.role is None


def test_bad_admissions_are_rejected_without_consuming_tx():
    s = StagedPactorRuntime(mycall='W9SSJ')
    with pytest.raises(ValueError):
        s.complete(True)
    with pytest.raises(ValueError):
        s.host(0, 1, 'connect', 'W1AW')
    with pytest.raises(ValueError):
        s.host(0, 0, 'connect', ' %W1AW')
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.complete(0)
    with pytest.raises(ValueError):
        s.complete_tx(tx.token, 0)
    assert s._pending[0] is tx
    s.complete(0)
    with pytest.raises(ValueError):
        s.receive(0, np.ones(3))
    s.barrier(0)
    with pytest.raises(ValueError):
        s.timers(0)


def test_host_admissions_reject_noninteger_sequences_and_nonbytes_data():
    s = StagedPactorRuntime(mycall='W9SSJ')
    with pytest.raises(ValueError):
        s.host(0, False, 'connect', 'W1AW')
    with pytest.raises(ValueError):
        s.host(0, 0, 'data', 64)


def test_native_collision_guard_refuses_staged_emission():
    from hfmodem.shrike.arq import REFUSED
    from hfmodem.tests.shrike.test_qrmguard import FALLBACK, _sending_grid
    # Reuse a witness-measured P1 collision from the unchanged guard tests.
    _, start, _, peer_start, _ = FALLBACK[0]
    s = StagedPactorRuntime(mycall='W9SSJ')
    grid = _sending_grid(peer_start)
    grid.anchor = round(start * 48000)
    s.tx.raster = grid
    result = s.tx.send_p1_packet(b'collision', 200, 0)
    tx = s._pending[0]
    ack = s.complete(tx.key_sample)
    assert ('key', True) not in ack.observations
    assert any(e.event_id == 'tx:refused' for e in ack.due)
    s.complete_tx(tx.token, tx.key_sample, 'refused')
    assert result.result() == REFUSED
    assert s._pending is None and not s.tx.keyed


def test_pcm_receiver_supplies_native_guard_evidence():
    from hfmodem.shrike.arq import State
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    grid = pair.stations[0].tx.raster
    assert grid.peer_cs is not None
    assert grid.cycles > 0


def test_combined_packet_without_an_onset_is_not_used_as_timing(monkeypatch):
    from hfmodem.shrike import rxfront, spec
    from hfmodem.shrike.arq import State
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    s = pair.stations[0]
    event = rxfront.Event(0, 'packet', 'combined P1', protocol=spec.Protocol.PACTOR1,
                         packet=(1, 0, b'combined', True), start=None, combined=True)
    seen = []
    monkeypatch.setattr(rxfront, 'decode_expected_p1_packet', lambda *args: event)
    monkeypatch.setattr(s.ptc, 'on_rx_event', seen.append)
    s._decode()
    assert len(seen) == 1 and seen[0].combined and seen[0].start is None


def test_old_control_outside_current_window_is_not_replayed(monkeypatch):
    from hfmodem.shrike import pactor1
    from hfmodem.shrike.staged_runtime import CYCLE
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: pair.sample >= 3 * CYCLE)
    s = pair.stations[1]
    # A valid old word can remain in the rolling buffer after its cycle has
    # passed. It must not become a new ARQ input when the current window is quiet.
    s._buffer = np.zeros(2 * CYCLE, np.float32)
    s._origin = s.sample - 2 * CYCLE
    word = pactor1.control_signal(0)
    s._buffer[4800:4800 + len(word)] = word
    seen = []
    monkeypatch.setattr(s.ptc, 'on_rx_event', seen.append)
    s._decode()
    assert not seen


@pytest.mark.parametrize('settle', [0, 1920])
@pytest.mark.parametrize('late', [0, 59, 240, 241])
def test_placed_admission_keeps_full_pcm_and_settle(settle, late):
    from hfmodem.shrike import onair
    from hfmodem.shrike.arq import REFUSED
    s = StagedPactorRuntime(mycall='W9SSJ', settle_samples=settle, ptt_tail_samples=35)
    sample = 3000
    s.complete(sample)
    nominal = s.tx.boundary = sample + settle - late
    pcm = np.arange(128, dtype=np.float64)
    result = s._submit(pcm, 'placed packet', 0, placed=True)
    if late > 240:
        assert result == REFUSED
        assert s._sequence == 0 and s._pending is None and not s.tx.keyings
        assert s.tx.refused and s.tx.refusal_cause == 'late'
        assert s.tx.tx_end is None
        ack = s.complete(sample)
        assert not ack.transmissions and ('key', True) not in ack.observations
        return

    tx = s._pending[0]
    assert s.tx.boundary == nominal
    assert (tx.key_sample, tx.start_sample, tx.end_sample, tx.unkey_sample) == (
        sample, sample + settle, sample + settle + len(pcm),
        sample + settle + len(pcm) + 35)
    np.testing.assert_array_equal(tx.pcm, pcm)
    ack = s.complete(sample)
    assert ('key', True) in ack.observations
    assert any(e[:2] == ('tx-detail', onair.KEYED_LATE)
               for e in ack.observations) == bool(late)
    s.complete(tx.start_sample)
    s.complete(tx.end_sample)
    s.complete_tx(tx.token, tx.end_sample)
    assert result.result() is None
    assert s.tx.tx_audio_start == tx.start_sample and s.tx.tx_end == tx.end_sample


def test_guard_checks_the_shifted_placed_emission(monkeypatch):
    from types import SimpleNamespace
    from hfmodem.shrike import onair
    from hfmodem.shrike.arq import REFUSED
    s = StagedPactorRuntime(mycall='W9SSJ', settle_samples=1920)
    sample, late = 3000, 59
    s.complete(sample)
    s.tx.boundary = sample + s.settle - late
    s.tx.raster = s._grid(0)
    pcm = np.ones(128)
    peer_start = sample + s.settle + len(pcm) - 1

    def guard(key, width, *, changeover, audio_at):
        assert changeover and audio_at is None
        assert key == sample and width == s.settle + len(pcm)
        return SimpleNamespace(kind='observed') if key + width > peer_start else None

    monkeypatch.setattr(s.tx.raster, 'key_refusal', guard)
    result = s._submit(pcm, 'placed packet', 0, placed=True)
    tx = s._pending[0]
    ack = s.complete(sample)
    assert ('key', True) not in ack.observations
    assert not any(e[:2] == ('tx-detail', onair.KEYED_LATE) for e in ack.observations)
    s.complete_tx(tx.token, sample, 'refused')
    assert result.result() == REFUSED and not s.tx.keyings


@pytest.mark.parametrize('block,reverse,caller', [(480, False, 0), (137, True, 0),
                                                 (137, True, 1)])
def test_nonholding_close_acknowledged_with_off_comb_peer(block, reverse, caller):
    from hfmodem.shrike import onair
    from hfmodem.shrike.arq import IRS, State
    pair = Pair(block=block, reverse=reverse, settle_samples=0)
    closing, peer = pair.stations[caller], pair.stations[1 - caller]
    pair.command(caller, 'connect', peer.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(1 - caller, 'data', b'peer has the turn')
    pair.command(caller, 'over')
    pair.until(lambda: bytes(pair.received[caller]) == b'peer has the turn')
    assert closing.ptc.arq.role == IRS
    pair.path_offsets[1 - caller] = -59
    pair.command(caller, 'close')
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
                           for s in pair.stations))
    assert closing.ptc.arq.goodbye_acked
    assert bytes(pair.received[caller]) == b'peer has the turn'
    assert not pair.received[1 - caller]
    late_breakin = [dict(e[3]) for i, _, e in pair.trace
                    if i == caller and e[:2] == ('tx-detail', onair.KEYED_LATE)
                    and 'P1 BREAK-IN' in dict(e[3])['label']]
    assert late_breakin and all(0 < e['late_samples'] <= 240 for e in late_breakin)
    assert not any(' QRT' in e['label'] for e in late_breakin)


@pytest.mark.parametrize('last_data', [b'', b'LAST'], ids=['qrt', 'data'])
def test_nonholding_close_retries_on_the_next_peer_packet_after_late_refusal(monkeypatch,
                                                                            last_data):
    from hfmodem.shrike.arq import IRS, State
    pair = Pair(settle_samples=0)
    closing, peer = pair.stations
    pair.command(0, 'connect', peer.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(1, 'data', b'peer has the turn')
    pair.command(0, 'over')
    pair.until(lambda: bytes(pair.received[0]) == b'peer has the turn')
    a = closing.ptc.arq
    assert a.role == IRS
    old_packet, next_seq = a._inflight, a._next_seq
    place = closing.tx._place_breakin

    def miss_once():
        label = place()
        closing.tx.boundary = closing.sample - 241
        monkeypatch.setattr(closing.tx, '_place_breakin', place)
        return label

    monkeypatch.setattr(closing.tx, '_place_breakin', miss_once)
    if last_data:
        pair.command(0, 'data', last_data)
    pair.command(0, 'close')

    def refused_breakin():
        return next((fields['label'] for i, _, e in pair.trace
                     if i == 0 and e[:2] == ('tx-detail', 'completed')
                     and (fields := dict(e[3]))['reason'] == 'late'
                     and 'P1 BREAK-IN' in fields['label']), None)

    pair.until(refused_breakin)
    label = refused_breakin()
    assert ' QRT' not in label
    if last_data:
        assert f' {len(last_data)}B' in label
    assert a.role == IRS and a._qrt_pending and not a.said_goodbye
    assert a._inflight is old_packet and a._next_seq == next_seq
    reads = a.peer_reads
    pair.muted.add(1)
    count = len(pair.transmissions[0])
    until = pair.sample + round(2.4 * 48000)
    pair.until(lambda: pair.sample >= until, seconds=3)
    assert a.peer_reads == reads
    assert a.role == IRS and a._qrt_pending and not a.said_goodbye
    replies = pair.transmissions[0][count:]
    assert replies and all(len(tx.pcm) == CONTROL for tx in replies)
    assert not any(i == 0 and e[0] == 'tx' and 'P1 BREAK-IN' in e[1]
                   for i, _, e in pair.trace)
    pair.muted.remove(1)
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
                           for s in pair.stations))
    assert a.goodbye_acked
    assert bytes(pair.received[0]) == b'peer has the turn'
    assert bytes(pair.received[1]) == last_data



@pytest.mark.parametrize("refuse_fallback", [False, True])
def test_shifted_close_breakin_refusal_leaves_slot_to_fallback_cs(monkeypatch, refuse_fallback):
    from hfmodem.shrike.arq import IRS, State

    pair = Pair(settle_samples=0)
    closing, peer = pair.stations
    pair.command(0, 'connect', peer.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(1, 'data', b'peer has the turn')
    pair.command(0, 'over')
    pair.until(lambda: bytes(pair.received[0]) == b'peer has the turn')
    assert closing.ptc.arq.role == IRS
    pair.path_offsets[1] = -59
    complete = closing.complete
    refused = []

    def refuse_shifted_key(sample):
        pending = closing._pending
        if pending is not None and not refused:
            emission, _, label, keyed, _, placed, late = pending
            if sample == emission.key_sample and keyed is False and 'P1 BREAK-IN' in label:
                assert placed and 0 < late <= 240
                refused.append(emission)
                return complete(sample, key_outcome='refused')
        if refuse_fallback and refused and pending is not None:
            emission, _, label, keyed, *_ = pending
            if (sample == emission.key_sample == refused[0].key_sample
                    and keyed is False and label.startswith('P1 CS')):
                assert closing.ptc.arq._qrt_pending
                return complete(sample, key_outcome='refused')
        return complete(sample)

    monkeypatch.setattr(closing, 'complete', refuse_shifted_key)
    pair.command(0, 'close')
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
                           for s in pair.stations))
    emission, = refused
    replies = [(sample, event) for i, sample, event in pair.trace
               if i == 0 and event[0] == 'tx' and sample >= emission.key_sample]
    sample, (_, label, outcome) = replies[0]
    assert sample == emission.key_sample and 'P1 BREAK-IN' in label and outcome == 'refused'
    fallback_at, (_, fallback, result) = replies[1]
    assert fallback.startswith('P1 CS2 ')
    assert result == ('refused' if refuse_fallback else 'sent')
    if refuse_fallback:
        assert fallback_at == sample
        assert [at for at, _ in replies if at == sample] == [sample, sample]
    finished_at = next(at for at, (_, packet, outcome) in replies[2:]
                       if ' QRT' in packet and outcome == 'sent')
    assert finished_at >= sample + CYCLE
    assert closing.sample >= finished_at
    assert closing.ptc.arq.goodbye_acked
    assert bytes(pair.received[0]) == b'peer has the turn'
    assert not pair.received[1]


def test_overlate_changeover_keeps_sent_packet_history_empty():
    from hfmodem.shrike.arq import REFUSED

    runtime = StagedPactorRuntime(mycall="W9SSJ", settle_samples=0)
    runtime.sample = 3000
    runtime.tx.boundary = 2759
    runtime.tx.placed = True
    runtime.tx._place_breakin = lambda: ""
    tx = runtime.tx
    assert tx.send_p1_breakin(b"", 100, 0, qrt=True) == REFUSED
    assert runtime._pending is None
    assert tx.n == 1 and tx.p1_packets == 0
    assert not (tx.keyings or tx.p1_seq or tx.seq_sent or tx.breakin_at or tx.p1_breakin_at)


def test_every_control_signal_read_is_traced_with_its_counter():
    """Whether a peer's word went unread or was read and ignored is answered from
    the trace: each window the sending station reads is a `rx-cs` event naming
    the word (None when nothing decoded), its onset, the slot, our role and the
    counter in flight before and after it."""
    pair = session_trace()
    words = [e for i, _, e in pair.trace if i == 0 and e[0] == 'rx-cs']
    read = [e for e in words if e[1] is not None]
    assert read and all(len(e) == 7 for e in words)
    assert all(e[4] == 'iss' for e in words if e[1] is None)
    assert any(e[1].endswith('/ack') and e[5] is not None and e[6] == (e[5] + 1) % 4
               for e in read), read
