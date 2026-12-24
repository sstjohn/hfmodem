# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PCM-only P4 self-pairs on the staged sample clock."""
import json
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.shrike import compress, p4robustlongtx, spec, staged_p4
from hfmodem.shrike import p4frame
from hfmodem.shrike.arq import State
from hfmodem.shrike.p4observation import Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role, WORD_SLACK_S
from hfmodem.shrike.p4turn import Kind, LONG_BYTES, P4Turn, Proposal, State as TurnState
from hfmodem.shrike.staged_p4 import _Receiver, GatewayTurn, waveform_label
from hfmodem.shrike.staged_runtime import StagedPactorRuntime, FS
from hfmodem.tests.shrike.test_staged_runtime import Pair
from hfmodem.tests.shrike.ledger import check_pair


class P4Pair(Pair):
    def __init__(self, **kwargs):
        super().__init__(level=4, **kwargs)
        self.labels = []
        self.states = [{s.ptc.arq.state} for s in self.stations]
        self.starts = [set(), set()]
        self.sources = [bytearray(), bytearray()]

    def command(self, i, command, argument=None):
        super().command(i, command, argument)
        if command == 'data':
            self.sources[i].extend(argument)

    def record(self, i, ack):
        super().record(i, ack)
        if not hasattr(self, 'states'):
            return
        s = self.stations[i]
        self.states[i].add(s.ptc.arq.state)
        self.starts[i].update(e[1] for e in ack.observations if e[0] == 'start')
        for tx in ack.transmissions:
            assert tx.key_sample <= tx.start_sample < tx.end_sample <= tx.unkey_sample
            assert tx.end_sample - tx.start_sample == len(tx.pcm)
            assert not tx.pcm.flags.writeable and np.isfinite(tx.pcm).all()
            self.labels.append((i, s._pending[2]))
        assert s.native_round_demand <= 16384
        assert all(e[2] is True for e in ack.observations if e[0] == 'admission')

    def until(self, predicate, seconds=60):
        try:
            result = super().until(predicate, seconds)
            check_pair(self)
            return result
        except AssertionError:
            print('P4_STATE', [(s.p4.state if s.p4 else None,
                s.p4.reason if s.p4 else None, s._closing) for s in self.stations])
            print('P4_TX', [row for row in self.trace if row[2][0] in ('tx', 'host')][-60:])
            raise


def connected_pair(caller=0, **kwargs):
    pair = P4Pair(**kwargs)
    pair.command(caller, 'connect', pair.stations[1-caller].ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    for s in pair.stations:
        assert s.ptc.settings['MODE'] == '0'
        assert s.ptc.settings['MYLEVEL'] == '4'
    return pair


class InteropP4Pair(P4Pair):
    def __init__(self):
        super().__init__(delay=2400, settle_samples=0, ptt_tail_samples=0,
                         receive_guard_samples=0)
        for station, call in zip(self.stations, ('N0CALL', 'N1CALL')):
            station.ptc._command('MYCALL ' + call)

    def record(self, i, ack):
        transmissions = []
        for tx in ack.transmissions:
            x = np.asarray(tx.pcm, dtype=np.float64)
            gain = .12 / np.sqrt(np.dot(x, x) / np.count_nonzero(x))
            pcm = np.frombuffer((x * gain).tobytes(), dtype=np.float64)
            transmissions.append(replace(tx, pcm=pcm))
        super().record(i, replace(ack, transmissions=tuple(transmissions)))


@pytest.mark.parametrize('kind,answer,cycle', [(Kind.SHORT, .935, 1.25),
                                             (Kind.LONG, 3.403, 3.75)])
@pytest.mark.parametrize('delay,associated', [(-.036, False), (-.035, True),
                                             (.100, True), (.130, True), (.131, False)])
def test_propagated_word_association_keeps_the_early_guard_and_own_raster(kind, answer, cycle,
                                                                       delay, associated):
    runtime = StagedPactorRuntime(mycall='N0CALL', level=4, settle_samples=0)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(True)
    turn, rx = runtime.p4, runtime.p4rx
    turn.last = Proposal(kind, FS, state=TurnState.ISS_LADDER if kind == Kind.SHORT
                         else TurnState.ISS_DATA)
    turn._next = None
    rx.note_emission(Emission(kind, Role.ISS, FS, .758 if kind == Kind.SHORT else 3.3))
    at = FS + round((answer + delay) * FS)
    obs = Observation(Kind.WORD, FS, 0, at, at, .244, 0., .99, word='X27')
    assert (rx._response_target(obs) == FS) is associated
    turn_answer = .935 if kind == Kind.SHORT else turn.t[kind]
    assert turn._in_answer_slot(FS + round((turn_answer + delay) * FS), turn.last) is associated
    assert turn.next_raster(FS + FS // 2) == FS + round(cycle * FS)


@pytest.mark.parametrize('kind,answer', [(Kind.SHORT, .925), (Kind.LONG, 3.425), (Kind.CHIRP, 3.425)])
def test_live_window_reads_every_answer_up_to_45_ms_late(kind, answer):
    runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(True)
    turn = P4Turn(runtime.p4.outbox, runtime.p4.adapter)
    receiver = P4Receiver(FS, admitted=True)
    target = Proposal(kind, FS)
    receiver.note_emission(Emission(kind, Role.ISS, FS, .758 if kind == Kind.SHORT else 3.3))
    for late, read in ((0., True), (.020, True), (.040, True), (.045, True), (.046, False)):
        at = FS + round((answer + late) * FS)
        obs = Observation(Kind.WORD, FS, 0, at, at, .244, 0., .99, word='X27')
        assert (receiver._response_target(obs) == FS) is read
        assert (at <= receiver.clock.next_due + round(receiver.clock.slack_s * FS)) is read
        assert turn._in_answer_slot(at, target) is read


@pytest.mark.parametrize('caller', [0, 1], ids=['A', 'B'])
@pytest.mark.parametrize('roundtrip_ms', [20, 40])
def test_distant_stations_exchange_both_ways_under_the_live_window(roundtrip_ms, caller, monkeypatch):
    monkeypatch.setattr(staged_p4, 'RESPONSE_LATE_S', WORD_SLACK_S)
    pair = connected_pair(caller, delay=roundtrip_ms * FS // 2000, settle_samples=0,
                          ptt_tail_samples=0, receive_guard_samples=0)
    other = 1 - caller
    for side, payload in ((caller, bytes(range(256)) * 6), (other, bytes(reversed(range(256))) * 4),
                          (caller, b'ok')):
        for offset in range(0, len(payload), 256):
            pair.command(side, 'data', payload[offset:offset + 256])
        pair.until(lambda: all(bytes(pair.received[1-i]) == bytes(pair.sources[i]) for i in (0, 1)))
    for station in pair.stations:
        sent = {p.kind for p in station.p4._emissions.values()}
        assert {Kind.SHORT, Kind.LONG, Kind.WORD, Kind.BODY} <= sent
    pair.command(caller, 'close')
    pair.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations))


@pytest.mark.parametrize('caller', [0, 1], ids=['A', 'B'])
@pytest.mark.parametrize('roundtrip', [False, True], ids=['forward-close', 'kit-roundtrip'])
def test_hfinterop_clean_replay_2048_chunks_and_acknowledged_close(caller, roundtrip, record_property):
    pair = InteropP4Pair()
    other = 1 - caller
    pair.command(caller, 'connect', pair.stations[other].ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    began = pair.sample
    end = began + 180 * FS

    def wait(predicate):
        pair.until(predicate, seconds=(end - pair.sample) / FS)
        assert pair.sample <= end

    def send(side, payload):
        for offset in range(0, len(payload), 256):
            pair.command(side, 'data', payload[offset:offset + 256])

    forward = bytes(range(256)) * 8
    backward = bytes(reversed(range(256))) * 4 if roundtrip else b''
    send(caller, forward)
    wait(lambda: bytes(pair.received[other]) == forward
         and pair.stations[caller].flow().host_pending_original
         + pair.stations[caller].flow().native_pending_original == 0)
    delivered = pair.sample
    if roundtrip:
        send(other, backward)
        pair.command(caller, 'over')
        wait(lambda: bytes(pair.received[caller]) == backward)
    closer = other if roundtrip else caller
    pair.command(closer, 'close')
    wait(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations))
    assert pair.stations[closer].ptc.arq.goodbye_acked
    assert bytes(pair.received[other]) == forward
    assert bytes(pair.received[caller]) == backward
    for station, payload in ((pair.stations[caller], forward), (pair.stations[other], backward)):
        flow = station.flow()
        assert flow.accepted_original == flow.confirmed_original == len(payload)
        assert flow.host_pending_original == flow.native_pending_original == 0
    record_property('p4_replay', json.dumps(dict(caller='AB'[caller],
        delivered_seconds=(delivered - began) / FS, close_seconds=(pair.sample - began) / FS)))


@pytest.mark.parametrize('caller,ideal', [(0, False), (1, True)])
def test_p4_self_pair_round_trip(caller, ideal):
    rig = dict(settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0) if ideal else {}
    pair = connected_pair(caller, delay=0, **rig)
    answerer = 1-caller
    a, b = pair.stations[caller], pair.stations[answerer]
    forward = bytes(range(256)) * 12
    backward = bytes(reversed(range(256))) * 3
    pair.command(caller, 'data', forward)
    pair.until(lambda: bytes(pair.received[answerer]) == forward
               and a.flow().confirmed_original == len(forward), seconds=240)
    pair.command(answerer, 'data', backward)
    pair.command(caller, 'over')
    pair.until(lambda: bytes(pair.received[caller]) == backward
               and b.flow().confirmed_original == len(backward), seconds=180)
    pair.command(answerer, 'close')
    pair.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations), seconds=90)
    assert b.ptc.arq.goodbye_acked
    assert bytes(pair.received[answerer]) == forward
    assert bytes(pair.received[caller]) == backward
    for i, (s, payload) in enumerate(zip(pair.stations,
            (forward, backward) if caller == 0 else (backward, forward))):
        assert s.ptc.protocol == spec.Protocol.PACTOR4
        assert not s.ptc.arq.goodbye_unplaceable
        assert s.flow().accepted_original == s.flow().confirmed_original == len(payload)
        assert s.flow().native_pending_original == 0
        assert {State.LISTENING, State.CONNECTED, State.DISCONNECTED} <= pair.states[i]
        assert {tx.token.sequence for tx in pair.transmissions[i]} <= pair.starts[i]
    labels = [label for _, label in pair.labels]
    # Rows 39/9, VE3KPG 15:45Z c0/c1: the second clean SF8 draws
    # T27 and admits normal long on the next sender slot.
    assert {'P4 BODY', 'P4 SL3 LONG', 'P4 SL4 LONG', 'P4 SL5 LONG'} <= set(labels)
    assert any(label.startswith('P4 ROBUST SHORT v37/') for label in labels)
    assert type(a.p4).__name__ == 'P4Turn' and isinstance(b.p4, GatewayTurn)
    assert a.p4.normal_long and a.p4.speed_ladder and a.p4._payload_level == 3


def test_saturating_sender_fixed_window(record_property):
    pair = connected_pair(delay=0, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
    start, seconds = pair.sample, 60
    end = start + seconds * FS
    source = bytes(range(256))
    offered = 0
    while pair.sample < end:
        sender = pair.stations[0]
        flow = sender.flow()
        while flow.host_pending_original + flow.native_pending_original <= 16384 - 256:
            pair.command(0, 'data', source)
            offered += len(source)
            flow = sender.flow()
        pair.block = min(480, end-pair.sample)
        pair.step()
    delivered = len(pair.received[1])
    assert delivered > 0
    assert bytes(pair.received[1]) == (source * ((delivered+255)//256))[:delivered]
    assert all(s.ptc.arq.state == State.CONNECTED for s in pair.stations)
    assert all(s.ptc.protocol == spec.Protocol.PACTOR4 for s in pair.stations)
    result = dict(seconds=seconds, delivered_bytes=delivered,
                  bytes_per_second=delivered/seconds, offered_bytes=offered,
                  maximum_round_demand=max(s.native_round_demand for s in pair.stations))
    record_property('p4_throughput', json.dumps(result, sort_keys=True))
    print('P4_WINDOW ' + json.dumps(result, sort_keys=True))
    pair.block = 480
    pair.command(0, 'close')
    # Rows 39/9, VE3KPG 15:45Z c0/c1: two SF8s reach SL5; the cached
    # two-clean higher-form policy reaches the second SL9 at this cut.
    # The quoted suffix includes that inflight SL9: one SL9 (2066 bytes),
    # then ceil((wire-2066)/2584) SL10s. Its key already happened, so
    # only packets-1 further long cycles remain.
    backlog = len(compress.transparent((source * (offered // len(source)))[delivered:]))
    last = pair.stations[0].p4.last
    assert last.kind == Kind.LONG and last.level == 9
    packets = 1 + -(-(backlog-LONG_BYTES[9]) // LONG_BYTES[10])
    record_property('p4_close_backlog', json.dumps(dict(
        original=offered-delivered, wire=backlog, packets=packets)))
    # Rows 43/22/26/47–51: final long -> peer request -> grant -> peer v13
    # -> our request -> grant -> close body -> X27 -> v37 -> V27 takes
    # 3.425+5*.925+3*.325 s. The staged completion barrier then owns one
    # 1.250 s short cycle (local policy, no stock tape for that barrier).
    close_tail = 3.425 + 5*.925 + 3*.325 + 1.25
    deadline = last.stream_sample + round((3.75*(packets-1)+close_tail)*FS)
    pair.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations),
               seconds=(deadline-pair.sample)/FS)
    assert pair.stations[0].ptc.arq.goodbye_acked
    assert bytes(pair.received[1]) == source * (offered // len(source))
    assert pair.stations[0].flow().confirmed_original == offered


def test_idle_turns_resume_payload_and_caller_closes():
    pair = connected_pair(delay=0, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
    pair.until(lambda: pair.sample >= 30*FS)
    assert all(s.ptc.arq.state == State.CONNECTED for s in pair.stations)
    assert not any(pair.received)
    first, second = b'after idle ' + bytes(range(256)), b'returned ' + bytes(reversed(range(256)))
    pair.command(0, 'data', first)
    pair.until(lambda: bytes(pair.received[1]) == first
               and pair.stations[0].flow().confirmed_original == len(first), seconds=120)
    pair.command(1, 'data', second)
    pair.until(lambda: bytes(pair.received[0]) == second
               and pair.stations[1].flow().confirmed_original == len(second), seconds=120)
    pair.command(0, 'close')
    pair.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations), seconds=90)
    assert pair.stations[0].ptc.arq.goodbye_acked
    labels = [label for _, label in pair.labels]
    assert any('SHORT v13/' in label for label in labels)
    assert any('SHORT v10/' in label for label in labels)


@pytest.mark.parametrize('prepared', [False, True])
def test_long_receiver_native_support_and_truncation(prepared):
    wave = p4robustlongtx.robust_long(b'payload', 0x60, 4)
    for cut in (False, True):
        audio = np.r_[np.zeros(4800), wave, np.zeros(4800)]
        if cut:
            audio[4800+round(3.25*FS):] = 0
        rx = _Receiver(admitted=True)
        rx.clock = Clock(Expect.PACKET, 4800, .33, 3.75, 0.)
        if prepared:
            rx.prepare_sf8(audio[:4800+round(3.23*FS)], 0)
        obs = rx._sf8_long(audio, 0)
        if cut:
            assert obs is None
        else:
            assert obs is not None and obs.frame is not None
            assert obs.frame.data == b'payload'.ljust(141, b'\x1e')


def test_native_silence_is_not_a_long_packet():
    rx = _Receiver(admitted=True)
    rx.clock = Clock(Expect.PACKET, 4800, .33, 3.75, 0.)
    assert rx._sf8_long(np.zeros(4*FS), 0) is None


@pytest.mark.parametrize('level,capacity', list(LONG_BYTES.items()))
@pytest.mark.parametrize('escaped', [False, True])
def test_every_native_long_round_fits_shared_queue(level, capacity, escaped):
    consumed = []
    for available in (16384, 65536):
        runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
        runtime.ptc.arq.state = State.CONNECTED
        runtime._enter_p4(False)
        a, turn = runtime.ptc.arq, runtime.p4
        assert a.on_host_data((b'\x1e' if escaped else b'X') * available)
        turn.long_level = level
        turn._first_data = False
        before = len(a._outbuf)
        turn._data(FS)
        demand = before - len(a._outbuf)
        assert 0 < demand <= capacity <= 16384
        assert runtime.native_round_demand == capacity
        assert turn._next.level == level
        consumed.append(demand)
    assert consumed[0] == consumed[1]


@pytest.mark.parametrize('kind,capacity', [(Kind.BODY, 31), (Kind.NORMAL, 40), (Kind.CHIRP, 22)])
@pytest.mark.parametrize('escaped', [False, True])
def test_native_short_and_chirp_rounds_fit_shared_queue(kind, capacity, escaped):
    consumed = []
    for available in (16384, 65536):
        runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
        runtime.ptc.arq.state = State.CONNECTED
        runtime._enter_p4(False)
        a, turn = runtime.ptc.arq, runtime.p4
        assert a.on_host_data((b'\x1e' if escaped else b'X') * available)
        before = len(a._outbuf)
        turn._data(FS, kind=kind)
        consumed.append(before-len(a._outbuf))
        assert turn._next.kind == kind
        assert 0 < consumed[-1] <= runtime.native_round_demand == capacity <= 16384
    assert consumed[0] == consumed[1]


def test_cold_higher_cache_caps_the_ladder_without_construction(monkeypatch, tmp_path, no_packaged_c2):
    from hfmodem.shrike import p4c2generated, p4waveforms
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    def forbidden(*args, **kwargs):
        raise AssertionError('permutation construction during link')
    monkeypatch.setattr(p4c2generated, 'generate', forbidden)
    runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(False)
    assert runtime.p4.step_up(Proposal(Kind.LONG, FS, level=5)) == 5
    key = p4waveforms.cache_key(Kind.LONG, level=6, payload=b'data')
    assert p4waveforms.render(p4waveforms.Waveforms('stock'), key, FS) is None


def test_p4_refusal_does_not_commit_a_proposal():
    runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(True)
    due = runtime.next_event_sample()
    runtime.complete(due)
    runtime.timers(due)
    tx = runtime._pending[0]
    runtime.complete(tx.key_sample, key_outcome='refused')
    assert any(e.event_id == 'tx:refused' for e in runtime.events())
    assert runtime.p4.last is None
    ack = runtime.complete_tx(tx.token, tx.key_sample, 'refused')
    assert ('tx', 'P4 ROBUST SHORT v7/A', 'refused') in ack.observations
    assert runtime.p4.last is None
    with pytest.raises(ValueError, match='unknown'):
        runtime.complete_tx(tx.token, tx.key_sample, 'refused')


def test_p4_labels_cover_native_frame_types():
    assert waveform_label(Proposal(Kind.WORD, 0, word='T27')) == 'P4 T27'
    assert waveform_label(Proposal(Kind.BODY, 0)) == 'P4 BODY'
    assert waveform_label(Proposal(Kind.CHIRP, 0)) == 'P4 SL1 CHIRP'
    assert waveform_label(Proposal(Kind.NORMAL, 0)) == 'P4 SL5 SHORT'
    for sl in LONG_BYTES:
        assert waveform_label(Proposal(Kind.LONG, 0, level=sl)) == f'P4 SL{sl} LONG'


@pytest.mark.parametrize('protocol', [0, 0x40])
@pytest.mark.parametrize('counter', range(4))
def test_gateway_empty_body_takes_normal_offer(protocol, counter):
    runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(False)
    turn = runtime.p4
    turn.last = Proposal(Kind.NORMAL, FS, status=0x40 | counter,
                         state=TurnState.ISS_HOLD)
    turn._register = 'V27'
    field = p4frame.encode_field(b'\x1e' * 31, p4frame.Status.from_byte(protocol))
    obs = Observation(Kind.BODY, FS, 0, 2*FS, 2*FS, .796, 0., .99,
                      frame=p4frame.decode_field(field, data_bytes=31))
    pending = dict(responds_to=FS, receive_epoch=turn._receive_epoch, source_root=None)
    answer = turn._accepted_answer(obs, pending)
    assert pending['offer_request']
    assert (answer.kind, answer.word, answer.stream_sample, answer.state) == (
        Kind.WORD, 'V27', 2*FS + round(.925*FS), TurnState.IRS_ANSWER)


@pytest.mark.parametrize('guard', ['no-offer', 'unassociated', 'provisional', 'weak',
                                   'unexpected', 'source-mode', 'extended', 'close'])
def test_gateway_normal_offer_request_guards(guard):
    runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(False)
    turn = runtime.p4
    turn.last = Proposal(Kind.NORMAL, FS, status=0 if guard == 'no-offer' else 0x40,
                         state=TurnState.ISS_HOLD)
    status = {'source-mode': 0x44, 'extended': 0xC0, 'close': 0x20}.get(guard, 0x40)
    field = p4frame.encode_field(b'\x1e' * 31, p4frame.Status.from_byte(status))
    obs = Observation(Kind.BODY, FS, 0, 2*FS, 2*FS, .796, 0., .99,
                      frame=p4frame.decode_field(field, data_bytes=31),
                      **{guard: True} if guard in ('provisional', 'weak', 'unexpected') else {})
    pending = dict(responds_to=0 if guard == 'unassociated' else FS,
                   receive_epoch=turn._receive_epoch, source_root=None)
    turn._accepted_answer(obs, pending)
    assert not pending.get('offer_request')


def test_gateway_changed_words_t27_and_close_table():
    runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(False)
    turn = runtime.p4
    def packet(counter, *, kind=Kind.LONG, status=0):
        width = 141 if kind == Kind.LONG else 31
        field = p4frame.encode_field(b'data'.ljust(width, b'\x1e'),
                                    p4frame.Status.from_byte(status | counter))
        frame = p4frame.decode_field(field, data_bytes=width)
        # Class B, row 39/rule 1: distinct longs occupy successive 3.750 s
        # slots; two refinements at one onset cannot make a clean run.
        at = FS + counter * round(3.75 * FS)
        return Observation(kind, FS, 0, at, at, 3.3, 0., .99,
                           frame=frame, speedlevel='2')
    pending = dict(receive_epoch=turn._receive_epoch, source_root=None)
    turn._register = 'V27'
    first = turn._accepted_answer(packet(0), pending)
    assert first.word == 'X27'
    turn._register = first.word
    second = turn._accepted_answer(packet(1), pending)
    assert second.word == 'T27'
    turn._register = second.word
    repeat = turn._accepted_answer(packet(1), pending)
    assert repeat.word == 'X27'
    close = turn._accepted_answer(packet(0, kind=Kind.BODY, status=0x20), pending)
    assert (close.word, close.state) == ('X27', TurnState.IRS_CLOSE)
    turn.app_done = True
    turn._break_in(FS)
    assert (turn._next.kind, turn._next.status, turn._next.stream_sample) == (Kind.BODY, 0x20, FS)
    reg = RegisteredObservation(Observation(Kind.WORD, FS, 0, FS, FS, .244, 0., .99,
                                            word='V27'), Registered.NEW)
    turn._take_breakin_turn(reg, FS)
    assert turn._next.value == 29
    first = turn.keyed()
    assert turn._next.value == 37 and turn._next.stream_sample == first.stream_sample + 60000
    turn.state = TurnState.IRS_CLOSE
    turn._register = 'V27'
    terminal = RegisteredObservation(Observation(Kind.SHORT, FS, 0, 3*FS, 3*FS,
        .76, 0., .99, value=37, header='A'), Registered.NEW)
    turn.observe(terminal, now=3*FS+round(.84*FS))
    assert (turn._next.word, turn._next.state) == ('V27', TurnState.IRS_CLOSE)
