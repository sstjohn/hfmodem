# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress
from hfmodem.shrike.p4turn import Kind, P4Turn, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_flights_1211 import keyed
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import BASE, FS

pytestmark = pytest.mark.slow

NAME = 'ws8eoc-80-1213-0021'
CAPTURE = 'onair-20261213T002112040533Z-e3df51fc-942d-43d7-b9ea-558ddc6f2263-recovered'
MESSAGE = bytes.fromhex(
    '011c7c573953534a2050342073686f72742074657374'
    '20323134307a00300002a0beaab3000000ecfd7e1c7c'
    '6d67637dd5e9f9af37f7fcef270af73396e87b403e38'
    '583637962e377bda23005528ada9c0afb7b6f002ff2b'
    '02fdcff620148104b95d2a2fdfe6a55f1f17bef7d6a0'
    '1b9979e818b4d46fffed007f1ba91b3fb3bfa7eb99f3'
    '986cde3e3bdf197cf9d2643dd176504cf102f715d3b8'
    'd228f60fde354ba45027d3b00638e5efa8108f847dd2'
    '5874ad114a33ce58777e14b032a28b10a6900475')
CHUNKS = tuple(MESSAGE[i:i + 22] for i in range(0, len(MESSAGE), 22))


def host_stream():
    capture = OPERATOR_DATA / 'captures' / CAPTURE
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    proposal = b''.join(bytes.fromhex(e['payload']) for e in recorded['emissions']
                        if 91 < e['audio_start'] / FS < 94 and e.get('payload'))
    assert proposal == (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'
                        b'PR: 18642924\r; WS8EOC DE W9SSJ (EN63BC)\r'
                        b'FC EM L2IGZZ32BX6G 179 160 0\rF> 92\r')
    # The log's nine distinct Keyed chirp payloads at 174.988-234.988 are
    # one host write after FS Y; undo the source escapes before ARQ adds them.
    assert len(MESSAGE) == 196
    message = compress.Supervisor().feed(MESSAGE)
    assert compress.transparent(message) == MESSAGE
    return proposal, message


@cache
def flown(*, recorded_prefix=True):
    proposal, message = host_stream()
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    request = P4Turn._peer_request
    decide = P4Turn.decide
    observe = P4Turn.observe
    receive_y27 = getattr(P4Turn, '_receive_y27', None)
    answer_request = P4Turn._answer_peer_request

    def recorded_turn_prefix(machine, reg):
        # Class B / captured 90.359 request -> 91.287 data counter,
        # then unread 94.709: retain this flown prelude for the FS Y suffix.
        # The new row-25 V27 choice is pinned in test_p4_rolerule_1217.
        if any(abs(reg.observation.stream_sample-round(t*FS)) < FS//50
               for t in (90.3594375,94.7094375)):
            return
        return receive_y27(machine, reg) if receive_y27 is not None else None

    def recorded_counter(machine, due, sample, **kwargs):
        if abs(sample-round(90.3594375*FS)) < FS//50:
            # The flight numbered this body 0; the gateway's words answer it.
            with patch.object(P4Turn, '_next_number', lambda machine: 0):
                machine._begin_data_turn(due, State.ISS_DATA_ACK)
            machine._train_initial_data = False
            machine._next = replace(machine._next, state=State.ISS_DATA, current_slot=sample)
            assert machine._next.kind == Kind.BODY and machine._next.status == 0
            assert machine._next.payload == proposal[:31]
            assert due/FS == pytest.approx(91.28741666666667,abs=.0031)
            return
        return answer_request(machine,due,sample,**kwargs)

    def as_flown(machine, sample, word, incoming):
        # Row 22: the 94.709 Y27 body was unread; the flight held X27
        # at 95.634 instead of granting, then read the 95.959 body.
        if abs(sample - round(94.709 * FS)) < FS // 50:
            return False
        return request(machine, sample, word, incoming)

    def recorded_reads(machine, reg, **kwargs):
        # Rows 22/26: G2 now reads the grant at 160.908. The flown
        # reader was still waiting for the unread 160.308 long, so this
        # recorded-prefix replay takes its first grant at 168.408.
        obs = reg.observation
        if (obs.kind == Kind.WORD and obs.word == 'V27'
                and round(160.8 * FS) < obs.stream_sample < round(168.3 * FS)):
            return
        return observe(machine, reg, **kwargs)

    def deciding(machine, now, **kwargs):
        packet = decide(machine, now, **kwargs)
        # Row 43/rule 1: the flight's unread 160.308 long left the request
        # at 167.483, not 163.733; its V27 grant was at 168.408.
        if packet is not None and abs(packet.stream_sample - round(163.733 * FS)) < FS // 50:
            machine._next = packet = replace(packet,
                stream_sample=packet.stream_sample + round(3.75 * FS))
        return packet

    # The prompt queued the proposal before Y27 at 85.690; FS Y in the
    # 141.558 long queued the message before the request at 144.983.
    with patch.dict(flights.CAPTURES, {NAME: CAPTURE}), \
            patch.dict(owed.FLIGHTS, {NAME: 250}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}), \
            patch.object(P4Turn, '_peer_request', as_flown if recorded_prefix else request), \
            patch.object(P4Turn, '_receive_y27', recorded_turn_prefix, create=True), \
            patch.object(P4Turn, '_answer_peer_request', recorded_counter), \
            patch.object(P4Turn, 'observe', recorded_reads if recorded_prefix else observe), \
            patch.object(P4Turn, 'decide', deciding if recorded_prefix else decide):
        return owed.replay(NAME, BASE, queue=((85.5, proposal), (144.8, message)))


def payload(packet):
    return bytes.fromhex(packet.get('payload') or '').rstrip(b'\x1e')


def test_current_reader_takes_the_first_grant_and_walks_down_without_losing_source():
    # Rows 26/3: the current reader takes the checked 160.908 grant,
    # unlike the flown prefix; its V27 run walks v13 -> v49 -> v53.
    probe = flown(recorded_prefix=False)
    grant = next(h for h in probe.heard if h['kind'] == Kind.WORD and h.get('word') == 'V27'
                 and not h['provisional'] and 160.8 * FS < h['onset_sample'] < 161 * FS)
    sent = [(at, e) for at, e in keyed(probe) if at > grant['onset_sample'] / FS]
    assert [e['value'] for _, e in sent[:6]] == [13, 13, 49, 49, 53, 53]
    assert [e['header'] for _, e in sent[:6]] == ['A', 'B', 'A', 'B', 'A', 'B']
    assert sent[0][0] == pytest.approx(grant['onset_sample'] / FS + .325, abs=.003)
    assert sent[6][0] == pytest.approx(168.738, abs=.003)
    assert sent[6][1]['kind'] == Kind.CHIRP and payload(sent[6][1]) == CHUNKS[0]
    assert sent[6][1]['status'] & 3 == 1
    assert not any(payload(e) for _, e in sent[:6])
    # Later taped words answer the flown keys, not this earlier chirp.
    # The recorded-prefix tests below still require the whole message.
    assert not any(e['event'] == 'Refused' and e['at'] <= round(sent[6][0] * FS)
                   for e in probe.link_events)


def message_run(probe):
    sent = keyed(probe)
    first = next((i for i, (at, e) in enumerate(sent)
                  if at > 141 and e['kind'] == Kind.CHIRP and payload(e) == CHUNKS[0]), None)
    assert first is not None, (probe.reason, [(at, e['kind'], e.get('value'), e.get('status'))
                                            for at, e in sent[-12:]])
    assert sent[first][0] == pytest.approx(174.988, abs=.003)
    return sent[first:]


# Row 6/rule 3: after the first corrected key (178.738), taped words answer
# the flight's old keys. Pin only each local changed-word advance and the
# requested form, not the gateway's response to bytes it never heard.
# Policy: chirp -> SL2 extends row 9's long ladder; no chirp tape
# establishes it. The 185.908 T27 independently takes c2.
def test_row06_row09_each_changed_word_continues_the_message_in_the_requested_form():
    probe = flown()
    sent = message_run(probe)
    words = sorted((r['onset_sample'] / FS, r['word']) for r in probe.heard
                   if r['kind'] == Kind.WORD and not r['provisional'] and r.get('word'))
    checked = []
    for (_, previous), (at, word) in zip(words, words[1:]):
        if at < sent[0][0] or word == previous or word not in ('X27', 'V27', 'T27'):
            continue
        current_at, current = next((s, e) for s, e in reversed(sent) if s < at)
        if current['kind'] != Kind.CHIRP or payload(current) not in CHUNKS[:-1]:
            continue
        assert at - current_at == pytest.approx(3.425, abs=.02)
        following_at, following = next((s, e) for s, e in sent if s > at)
        assert following_at == pytest.approx(current_at + 3.75, abs=.003)
        assert following['kind'] == (Kind.LONG if word == 'T27' else Kind.CHIRP)
        if word == 'T27':
            assert following['level'] == 2
        assert following['status'] & 3 == (current['status'] + 1) & 3
        offset = 22 * (CHUNKS.index(payload(current)) + 1)
        assert payload(following) == MESSAGE[offset:offset + (40 if word == 'T27' else 22)]
        checked.append(at)
    assert any(abs(at - 178.408) < .02 for at in checked)
    assert any(abs(at - 185.908) < .02 for at in checked)


def test_rule6_the_message_run_ends_in_an_offering_long():
    # Class B, S2 63-86: the former T/T/opposite-plain takes and later
    # SL4/SL5 fill climb were our guess. These fixed gateway words now
    # reject trials; the chirp -> SL2 flight interpretation is inference.
    from hfmodem.tests.shrike.ledger import Packet, received
    probe = flown()
    sent = message_run(probe)
    packets = [Packet(e['at'], Kind(e['kind']), e['status'], payload(e)) for _, e in sent]
    wire, _ = received(packets)
    # Exact complete source remains required across same-counter re-cuts.
    assert wire == MESSAGE
    final = next(i for i, (_, e) in enumerate(sent)
                 if e['kind'] == Kind.LONG and payload(e) == MESSAGE[176:])
    packet = sent[final][1]
    assert (packet['level'], packet['status'], payload(packet)) == (2, 0x41, MESSAGE[176:])
    after = sent[final + 1:]
    assert [(e['kind'], e.get('level'), e['status'], payload(e)) for _, e in after] == [
        (Kind.LONG, 2, 0x41, MESSAGE[176:]),
        (Kind.CHIRP, None, 0x41, MESSAGE[176:]),
        (Kind.CHIRP, None, 0x42, b''),
        (Kind.CHIRP, None, 0x42, b''),
        (Kind.CHIRP, None, 0x42, b''),
    ]
    assert sent[final][0] == pytest.approx(231.238, abs=.003)
    assert after[-1][0] == pytest.approx(249.988, abs=.003)
    assert all(following['at'] - previous['at'] == round(3.75 * FS)
               for (_, previous), (_, following) in zip(sent[final:], after))
    words = [r for r in probe.heard if r['kind'] == Kind.WORD and not r['provisional']
             and packet['at'] < r['onset_sample'] < after[2][1]['at']]
    assert [r['word'] for r in words] == ['T27', 'V27', 'X27']
    assert [r['responds_to'] for r in words] == [e['at'] for _, e in sent[final:final+3]]
    assert after[0][1]['header'] == 'rq'
    assert after[1][1]['status'] & 3 == packet['status'] & 3
    assert after[2][1]['status'] & 3 == ((after[1][1]['status'] + 1) & 3)
