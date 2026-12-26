# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfhost.recordings import extents
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import arq, onair, p4host, p4oracle
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_bare_y27_0929 import k0003
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine
from hfmodem.winlink import B2FSession, MailClient
from hfmodem.winlink.session import _DONE

RECORD = 'onair-20261216T145638861942Z-3b2dd9a0-5ab0-4fb7-9496-4cdf30a0414f'
BODY, LONG, REQUEST = 7105602, 7285602, 7449920


def lane_tape(capture, metadata):
    parts = []
    for name in metadata['segments']:
        stem = Path(name).stem
        held = require_input(capture / f'.{stem}.pending.wav')
        journal = capture / f'{stem}.extents'
        if not journal.exists():
            journal = capture / f'.{stem}.pending.extents'
        runs = extents(require_input(journal), held)
        assert runs.rate == FS
        raw = held.read_bytes()
        parts += [(first, np.frombuffer(raw, '<i2', count=count,
                    offset=runs.payload + 2 * offset)) for first, count, offset in runs.runs]
    audio = np.zeros(max(first + len(pcm) for first, pcm in parts), np.float32)
    for first, pcm in parts:
        audio[first:first + len(pcm)] = pcm / 32768.
    return audio


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', lane_tape):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


@cache
def packets():
    probe, audio, _ = recording()
    result = []
    for row in probe['heard']:
        at = row['onset_sample']
        if at < REQUEST or row['provisional'] or row['outcome'] == 'extended':
            continue
        if row['kind'] == Kind.BODY:
            obs = decode(audio, at, Kind.BODY, row['cfo_hz'])
            assert (obs.frame.status.byte, obs.frame.data) == (0, b'\x1e' * 31)
        elif row['kind'] == Kind.SHORT:
            origin = at - n(.1)
            decoded = p4oracle.robust_at(audio[origin:at + n(.86)], FS, .1, row['cfo_hz'])
            assert (decoded['p4_value'], decoded['p4_hdr'], decoded['p4_walsh_peak']) == (
                row['value'], row['header'], 64)
            assert abs(origin + decoded['first_chip'] - at) < n(.003)
            obs = Observation(Kind.SHORT, FS, origin, decoded['first_chip'], at, .76,
                row['cfo_hz'], decoded['coherence'], value=decoded['p4_value'],
                header=decoded['p4_hdr'], walsh_peak=64)
        else:
            continue
        result.append((row, replace(obs, stream_sample=at)))
    return result


def seed():
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079,
        managed_application=True)
    queue.on_host_data(b'FQ\r')
    turn._opening = turn._first_data = False
    turn.counter, turn._heard = 2, 'U27'
    turn._data(LONG)
    packet = turn.keyed()
    assert (packet.kind, packet.status, packet.payload) == (Kind.LONG, 0x42, b'FQ\r')
    return turn, queue


def request(turn, *, head=False):
    row, obs = packets()[0]
    assert row['onset_sample'] == REQUEST and row['responds_to'] == LONG
    if head:
        word = replace(read_word(recording()[1], REQUEST, row['cfo_hz'] + 1.4),
                       stream_sample=REQUEST)
        assert word.word == 'Y27'
        turn.observe(RegisteredObservation(word, Registered.CONFIRMED, responds_to=LONG),
                     now=row['received_at_sample'] - 5)
        # K4MSU-80 12-24 05:56Z closes with this same Y27.
        assert turn.outbox.arq.tx_acked_bytes == 0 and turn._blocked_redue
        assert turn.outbox.held == b'FQ\r' and not turn.outbox.inflight
        assert not turn.outbox.arq._outbuf
    turn.observe(RegisteredObservation(obs, Registered.ENRICHED, responds_to=LONG),
                 now=row['received_at_sample'])
    assert turn.outbox.arq.tx_acked_bytes == 3 and not turn.outbox.held
    return obs.stream_sample + n(.925)


def test_post_fq_packets_and_submitted_keys_are_not_a_link_close():
    # Rows 18–21/38: WS8EOC-80 12-16 14:56Z's idle controls are below
    # 48, not row 50's v29 or row 51's terminal v37.
    probe, _, submitted = recording()
    decoded = packets()
    assert [o.frame.status.byte for _, o in decoded if o.kind == Kind.BODY] == [0] * 4
    assert [(o.value, o.header) for _, o in decoded if o.kind == Kind.SHORT] == [
        (45, 'A'), (45, 'B'), (1, 'A'), (1, 'B'), (5, 'A'), (5, 'B'),
        (5, 'B'), (5, 'B'), (4, 'A'), (4, 'B'), (4, 'B'), (4, 'B')]
    rows = [e for e in probe['emissions'] if e['audio_start'] >= BODY]
    words = []
    for row in rows:
        at = row['output_enqueue_sample']
        if row['kind'] in (Kind.BODY, Kind.LONG):
            obs = decode(submitted, at, Kind(row['kind']))
            assert obs.frame.status.byte == row['status']
            assert obs.frame.data == b'FQ\r'.ljust(len(obs.frame.data), b'\x1e')
        elif row['kind'] == Kind.SHORT:
            decoded = p4oracle.robust_at(submitted[at - n(.1):at + n(.86)], FS, .1, 0.)
            assert (decoded['p4_value'], decoded['p4_hdr']) == (row['value'], row['header'])
        else:
            obs = read_word(submitted, at, 0.)
            assert obs.word == row['word'] and obs.score > .99
            words.append(obs.word)
    assert words == ['V27'] * 4 + ['X27', 'V27'] * 4 + ['T27', 'X27'] * 2 + ['X27'] * 5


@pytest.mark.parametrize('bad', [None, 'unassociated', 'weak', 'provisional'])
def test_request_to_the_fq_offer_settles_it_once_before_the_grant(bad):
    # Rows 22/43, WS8EOC-80 14:56Z 155.207: the empty 0x00 request
    # takes the offering FQ long just as a request containing bytes does.
    turn, queue = seed()
    row, obs = packets()[0]
    if bad is not None:
        obs = replace(obs, **{bad: True}) if bad != 'unassociated' else obs
    reg = RegisteredObservation(obs, Registered.ENRICHED,
                                responds_to=None if bad == 'unassociated' else LONG)
    turn.observe(reg, now=row['received_at_sample'])
    if bad is not None:
        assert queue.tx_acked_bytes == 0 and queue._buffer_raw == 3
        return
    assert queue.tx_acked_bytes == 3 and queue._buffer_raw == 0
    assert not queue._outbuf and not turn.outbox.inflight
    due = REQUEST + n(.925)
    grant = turn.decide(due - turn.lead)
    assert (grant.kind, grant.word, grant.stream_sample) == (Kind.WORD, 'V27', due)
    turn.keyed()
    for row, obs in packets()[1:4]:
        turn.observe(RegisteredObservation(obs, Registered.ENRICHED,
            responds_to=row['responds_to']), now=row['received_at_sample'])
        due = obs.stream_sample + n(.925)
        assert turn.decide(due - turn.lead).word == 'V27'
        turn.keyed()
    assert queue.tx_acked_bytes == 3 and queue._buffer_raw == 0


def test_fq_body_v27_still_resends_byte_zero_in_its_announced_long():
    # Row 14 / rule 7: WS8EOC-80 148.033 body, V27, v13/v60, 151.783
    # long. V27 opens the ladder and gives no byte credit for the body.
    probe, audio, _ = recording()
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(b'FQ\r')
    turn._heard = 'Y27'
    turn._data(BODY, kind=Kind.BODY)
    turn.keyed()
    for name in ('V27', 'X27', 'U27'):
        row = next(h for h in probe['heard'] if not h['provisional'] and h.get('word') == name
                   and h.get('responds_to') == turn.last.stream_sample)
        obs = replace(read_word(audio, row['onset_sample'], row['cfo_hz']),
                      stream_sample=row['onset_sample'])
        packet = heard(turn, obs, False)
        assert queue.tx_acked_bytes == 0
    assert (packet.kind, packet.stream_sample, packet.status, packet.payload) == (
        Kind.LONG, LONG, 0x42, b'FQ\r')


@cache
def stock_close_words():
    audio = k0003(1539., 1542.)
    result = []
    for at, name in ((1540.140, 'X27'), (1541.387, 'V27')):
        obs = read_word(audio, n(at - 1539.), 3.)
        assert obs.word == name and obs.score > .95
        result.append(obs)
    return result


@pytest.mark.parametrize('head', [False, True])
def test_drained_mail_closes_on_the_next_peer_packet_and_stock_confirms_the_end(head):
    # Rows 22/47–49/51, WS8EOC-80 14:56Z through v45/A 160.206.
    # The changed close's answers are the k0003 1540.140/1541.387 words;
    # this flight contains no gateway answer to a close we never keyed.
    turn, queue = seed()
    due = request(turn, head=head)
    client = SimpleNamespace(progress=None, session=SimpleNamespace(failure=None), done=True)
    assert onair._p4_mail_progress(client, turn, due - turn.lead, drained=queue._buffer_raw == 0)
    assert turn.app_done and not turn._closing_failure
    assert turn.decide(due - turn.lead).word == 'V27'
    turn.keyed()
    for row, obs in packets()[1:4]:
        turn.observe(RegisteredObservation(obs, Registered.ENRICHED,
            responds_to=row['responds_to']), now=row['received_at_sample'])
        due = obs.stream_sample + n(.925)
        assert turn.decide(due - turn.lead).word == 'V27'
        turn.keyed()
    row, obs = packets()[4]
    assert (obs.kind, obs.value, obs.header) == (Kind.SHORT, 45, 'A')
    turn.observe(RegisteredObservation(obs, Registered.CONFIRMED), now=row['received_at_sample'])
    due = obs.stream_sample + n(.925)
    close = turn.decide(due - turn.lead)
    assert (close.kind, close.status, close.stream_sample, close.state) == (
        Kind.BODY, 0x20, due, State.ISS_CLOSE)
    turn.keyed()
    taking, final = stock_close_words()
    turn.observe(RegisteredObservation(replace(taking, stream_sample=close.stream_sample + n(.925)),
        Registered.CONFIRMED, responds_to=close.stream_sample), now=close.stream_sample + n(1.17))
    turn.silence(due + n(1.25) - turn.lead)
    short = turn.keyed()
    assert (short.kind, short.value, short.stream_sample) == (Kind.SHORT, 37, due + n(1.25))
    turn.observe(RegisteredObservation(replace(final, stream_sample=short.stream_sample + n(.925)),
        Registered.CONFIRMED, responds_to=short.stream_sample), now=short.stream_sample + n(1.17))
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'
    assert queue.tx_acked_bytes == 3 and queue._buffer_raw == 0
    assert turn.decide(due + n(20)) is None


def test_nonterminal_request_keeps_the_gateway_idle_turn():
    # Rows 22/26/38: the same 14:56Z handover without terminal mail still
    # grants V27 then takes v45 with X27; idle controls alone never close.
    turn, queue = seed()
    due = request(turn)
    assert turn.decide(due - turn.lead).word == 'V27'
    turn.keyed()
    row, obs = packets()[4]
    turn.observe(RegisteredObservation(obs, Registered.CONFIRMED), now=row['received_at_sample'])
    due = obs.stream_sample + n(.925)
    turn.silence(due - turn.lead, answer_due=due)
    answer = turn.decide(due - turn.lead)
    assert (answer.kind, answer.word, answer.stream_sample) == (Kind.WORD, 'X27', due)
    assert not turn.app_done and turn.close_context is None
    assert queue.tx_acked_bytes == 3 and queue._buffer_raw == 0


def test_driver_drains_the_actual_fq_then_keys_the_complete_close():
    # Rows 22/47–49/51: WS8EOC-80 14:56Z through the first changed key;
    # k0003 supplies the close replies thereafter. The later flight's idle
    # rungs cannot answer a hypothetical 0x20/v37.
    probe, raw, _ = recording()
    first = next(e for e in probe['emissions'] if e['audio_start'] == LONG)
    audio = raw.copy()
    spans = [(e['audio_start'], e['audio_end']) for e in probe['emissions']]
    for left, right in spans:
        audio[left:right] = 0
    stream = Stream(audio)
    stream.pos = stream.wall = first['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1476, 128, 336
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [first.copy()]
    tx.p4_probe.values = (7, 38)
    for key, value in arms.preset().items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio) - stream.pos) / FS
    tx.p4_link_options.tx_timing_plan = TxTimingPlan(
        'ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)
    host = PtcHost(SimPeer(), mycall='W9SSJ')
    host.arq.state = arq.State.CONNECTED
    client = MailClient(B2FSession('W9SSJ', target='WS8EOC'), host.arq.on_host_data)
    client.session._state = _DONE
    host.app = client
    tx.p4_link_host, tx.p4_link_mail = host, client
    rx, take = tx.sessrx.p4, stream.take_until

    def feed(end):
        start = stream.pos
        part = take(end)
        for left, right in spans:
            if start < right and stream.pos > left:
                rx.note_gap(max(left, start), min(right, stream.pos))
        return part

    stream.take_until = feed
    for method, cost in (('read_partial', .003), ('read_window', .004)):
        reader = getattr(rx, method)

        def timed(*args, _reader=reader, _cost=cost, **kwargs):
            result = _reader(*args, **kwargs)
            stream.wall = stream.sample_now() + n(_cost)
            return result

        setattr(rx, method, timed)
    machines = []

    def opening(turn, *args, **kwargs):
        host.arq.on_host_data(b'FQ\r')
        turn._opening = turn._first_data = False
        turn.counter, turn._heard = 2, 'U27'
        turn._data(LONG)
        assert turn.keyed().payload == b'FQ\r'
        rx.emissions.clear()
        rx.note_emission(Emission(Kind.LONG, Role.ISS, LONG,
            (first['audio_end'] - LONG) / FS))
        machines.append(turn)

    stock = k0003(1539., 1542.)
    replies = {name: stock[obs.stream_sample:obs.stream_sample + n(.30)]
               for name, obs in zip(('X27', 'V27'), stock_close_words())}
    transmit = tx._tx

    def emit(pcm, what):
        turn = machines[0]
        # Rows 49/51: the peer answers the publication actually put on air.
        proposal = turn.decision_view._next
        transmit(pcm, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)
        if proposal.state == State.ISS_CLOSE:
            if proposal.kind == Kind.BODY:
                audio[proposal.stream_sample:] = 0
            reply = replies['X27' if proposal.kind == Kind.BODY else 'V27']
            at = proposal.stream_sample + n(.925)
            audio[at:at + len(reply)] = reply

    tx._tx = emit
    adapter = p4host.P4Host
    with ExitStack() as stack:
        arms.declared(stack, stream)
        stack.enter_context(patch.object(P4Turn, 'seed_opening', opening))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(LONG % n(1.25), n(1.25), 0,
            packet_n=36000, cs_n=12000, d_max_n=4800))
    turn = machines[0]
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    closing = [e for e in keys if e['state'] == State.ISS_CLOSE]
    # Rows 2/49/51: the final whole V27 arrives behind the next short's
    # decision, so one v37 repeat precedes the acknowledged end.
    assert [(e['kind'], e['status'], e['value']) for e in closing] == [
        (Kind.BODY, 0x20, None), (Kind.SHORT, 0, 37), (Kind.SHORT, 0, 37)]
    assert closing[0]['at'] == pytest.approx(packets()[4][1].stream_sample + n(.925), abs=n(.003))
    assert closing[1]['at'] - closing[0]['at'] == n(1.25)
    assert closing[2]['at'] - closing[1]['at'] == n(1.25)
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'
    assert host.arq.tx_acked_bytes == 3 and host._txbuf == 0
    assert client.done and not client.session.failure
    assert not [e for e in tx.p4_probe.link_events if e['event'] in ('slot-fault', 'Refused')]
