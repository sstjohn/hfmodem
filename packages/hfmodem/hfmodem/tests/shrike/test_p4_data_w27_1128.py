# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""WS8EOC 17:00Z: W27 acknowledges our break-in data body."""

import json
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4receiver import Expect
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input, require_one_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_client_turn_1125 import at, client, hear, hear_body, request_after_normal, answer
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import CAPTURES, replay
from hfmodem.tests.shrike.test_p4turn import FS, word


@pytest.mark.parametrize('count', [None, 0, 2])
def test_w27_replay_handles_missing_logs_but_rejects_ambiguous_logs(tmp_path, monkeypatch, count):
    directory = tmp_path / 'working' / CAPTURES['ws8eoc-data-w27']
    if count is not None:
        directory.mkdir(parents=True)
    for index in range(count or 0):
        (directory / f'pactor-{index}.log').write_text('')
    monkeypatch.setitem(globals(), 'OPERATOR_DATA', tmp_path)
    outcome = pytest.skip.Exception if not count else ValueError
    message = 'unavailable recording input' if not count else 'too many values to unpack'
    with pytest.raises(outcome, match=message):
        test_ws8eoc_w27_keys_the_next_normal_short_on_our_raster()


def test_ws8eoc_30347_is_a_peer_packet_read_after_the_grant():
    capture = OPERATOR_DATA / 'captures' / CAPTURES['ws8eoc-data-w27']
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    grant, = [e for e in recorded['heard'] if e['kind'] == 'body'
              and e['status'] == 0x40 and 27.8 < e['onset_sample'] / FS < 27.9]
    decision, = [e for e in recorded['link_events'] if e['event'] == 'Decision'
                 and e['at'] == grant['onset_sample'] + at(2.5)]
    assert abs(decision['at'] / FS - 30.347) < .001
    assert (decision['state'], decision['expected'], decision['proposed_at']) == (
        State.ISS_DATA_ACK, 'packet', None)
    assert not any(e['event'] == 'Keyed' and e['at'] == decision['at']
                   for e in recorded['link_events'])


def test_ws8eoc_w27_keys_the_next_normal_short_on_our_raster():
    capture = CAPTURES['ws8eoc-data-w27']
    log_path = require_one_input(OPERATOR_DATA / 'working' / capture, 'pactor*.log')
    lines = [line.split(': ', 2)[2] for line in require_input(log_path).read_text().splitlines()
             if line.startswith(('mail: we said: ', 'mail: we queued: '))]
    assert lines
    probe = replay('ws8eoc-data-w27', 32.10,
                   queued=(26.0, ('\r'.join(lines) + '\r').encode('ascii')),
                   unread_normal_at=at(24.760))
    recorded = json.loads(require_input(OPERATOR_DATA / 'captures' / capture /
                                        'p4-probe.json').read_text())
    def prefix(rows):
        return [(e.get('kind'), e.get('word'), e.get('status'), e.get('payload'))
                for e in rows if at(19) <= e['audio_start'] <= at(24)]
    assert prefix(probe.emissions) == prefix(recorded['emissions'])
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: c3's decoded
    # repeat and the following unread slot retain taking V27.
    held = [e for e in probe.emissions if at(24) < e['audio_start'] < at(26)]
    assert [e['word'] for e in held] == ['V27', 'V27']
    assert abs(held[-1]['audio_start'] / FS - 25.661) < .015
    assert [e['kind'] for e in probe.emissions if at(26) < e['audio_start'] < at(28.8)] == [
        Kind.BODY, Kind.BODY]
    # Class B, row 28 / K4MSU-40 12-17 14:27:18Z (567c21f32): our data
    # after the counter is still a request until 29.711's W27 takes it.
    data, = [e for e in tapes.keyed(probe, 28.7, 29.0)
             if e['kind'] == Kind.BODY and e['state'] == State.IRS_BREAKIN]
    assert abs(data['at'] / FS - 28.747) < .015
    assert bytes.fromhex(data['payload']).startswith(b';FW:')
    ack = [e for e in probe.link_events if e['event'] == 'IssAck'
           and e['word'] == 'W27' and abs(e['at'] / FS - 29.697) < .015]
    assert ack and ack[-1]['verdict'] == 'ack'
    next_data = [e for e in tapes.keyed(probe, 29.0, 30.5)
                 if e['kind'] == Kind.NORMAL and e.get('payload')]
    assert len(next_data) == 1
    assert next_data[0]['at'] == data['at'] + at(1.25)
    assert next_data[0]['state'] == State.ISS_DATA
    assert all(e['state'] != State.ISS_DATA_ACK or e['expected'] == 'word'
               for e in probe.link_events if e['event'] == 'Decision')
    assert all(e['proposed_at'] is None or e['proposed_at'] >= e['decision_at']
               for e in probe.link_events if e['event'] == 'Decision')


@pytest.mark.parametrize('ack_word', ['W27', 'V27'])
def test_body_ack_advances_and_keeps_the_word_raster(ack_word):
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = at(1460)
    hear_body(m, rx, grant, b'', 0x40)
    first = answer(m, rx, grant)
    # Class B, rows 13-15/28 / K4MSU-40 12-17 14:27:18Z (567c21f32): the
    # counter alone does not make us sender; a whole word taking this
    # body does (k0003 1461.861 V27, WS8EOC 18:35 W27).
    assert first.kind == Kind.BODY and first.state == State.IRS_BREAKIN
    onset = first.stream_sample + at(.924)
    hear(m, rx, word(ack_word, onset, extent=.245, responds_to=None).observation)
    proposal = m.decide(onset + at(.30))
    assert [e for e in m.link_events if e['event'] == 'IssAck'][-1]['verdict'] == 'ack'
    # k0003 1473.710, 1477.460: a body the ladder follows goes again in the
    # long; only the normal short's body is spent.
    assert a.tx_acked_bytes == (len(first.payload) if ack_word == 'W27' else 0)
    assert proposal is not None and proposal.stream_sample >= onset + at(.30)
    assert proposal.stream_sample == first.stream_sample + at(1.25)
    if ack_word == 'W27':
        assert (proposal.kind, proposal.state) == (Kind.NORMAL, State.ISS_DATA)
    else:
        assert (proposal.kind, proposal.state, proposal.value) == (
            Kind.SHORT, State.ISS_LADDER, 13)
    assert rx.clock.expects == Expect.WORD and rx.clock.cycle_s == 1.25


def test_late_data_decision_rolls_a_pending_key_forward():
    m, _, rx = client(data='body')
    request_after_normal(m, rx)
    grant = at(1460)
    hear_body(m, rx, grant, b'', 0x40)
    first = answer(m, rx, grant)
    # Class B, row 28 / K4MSU-40 12-17 14:27:18Z (567c21f32): only a
    # whole word takes the counter body and grants us the turn.
    hear(m, rx, word('W27', first.stream_sample + at(.924), extent=.245,
                     responds_to=None).observation)
    late_decision = first.stream_sample + at(5) - m.lead
    proposal = m.decide(late_decision)
    assert proposal is not None
    assert proposal.stream_sample >= late_decision + m.lead
    assert (proposal.stream_sample - first.stream_sample) % at(1.25) == 0


def test_weak_w27_does_not_commit_the_first_body():
    """Synthetic weak W27 exercises the same reliability gate as other weak ACKs."""
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = at(1460)
    hear_body(m, rx, grant, b'', 0x40)
    first = answer(m, rx, grant)
    onset = first.stream_sample + at(.924)
    weak = replace(word('W27', onset, responds_to=None).observation, weak=True)
    hear(m, rx, weak)
    assert [e for e in m.link_events if e['event'] == 'IssAck'][-1]['verdict'] == 'ambiguous'
    assert a.tx_acked_bytes == 0
    assert m._data_packet is not None and m._data_packet.payload == first.payload


def test_late_w27_after_speculative_short_commits_the_first_body():
    """Synthetic late W27 resolves a keyed v13 against saved ISS_DATA_ACK state."""
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = at(1460)
    hear_body(m, rx, grant, b'', 0x40)
    first = answer(m, rx, grant)
    onset = first.stream_sample + at(.924)
    provisional = word('V27', onset, partial=True, responds_to=first.stream_sample)
    m.observe(provisional, now=onset + at(.10))
    assert m._speculative and m._next.kind == Kind.SHORT
    due = m._next.stream_sample
    short = m.decide(due - m.lead)
    assert short.kind == Kind.SHORT and short.value == 13
    m.keyed(due)
    assert m.state == State.ISS_LADDER
    confirmed = word('W27', onset, outcome=Registered.CONTRADICTED,
                     replaced=provisional.observation, answered=first.stream_sample,
                     responds_to=first.stream_sample)
    m.observe(confirmed, now=due + at(.03))
    assert a.tx_acked_bytes == len(first.payload)
    assert m._next is not None
    assert (m._next.kind, m._next.state) == (Kind.NORMAL, State.ISS_DATA)
    assert m._next.payload != first.payload


def test_provisional_w27_waits_for_confirmation_then_selects_normal_data():
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = at(1460)
    hear_body(m, rx, grant, b'', 0x40)
    first = answer(m, rx, grant)
    onset = first.stream_sample + at(.924)
    # Class B, row 28 / K4MSU-40 12-17 14:27:18Z (567c21f32): a partial
    # word takes the counter body only once 20 of its 27 symbols are read.
    provisional = rx.register(replace(word('W27', onset, partial=True,
                                           responds_to=None).observation, symbols_read=20))
    m.observe(provisional, now=onset + at(.20))
    # WS8EOC 11-28 17:00Z 29.697 W27 -> normal at body +1.250:
    # 20fdd356e prepares that slot on the partial word, committing only
    # its confirmation, as for X27 to a first body (row 13).
    assert m._next.kind == Kind.NORMAL and m._next.state == State.ISS_DATA
    assert m._next.stream_sample == first.stream_sample + at(1.25)
    assert a.tx_acked_bytes == 0
    confirmed = rx.register(word('W27', onset, extent=.245, responds_to=None).observation)
    m.observe(confirmed, now=onset + at(.30))
    proposal = m.decide(onset + at(.30))
    assert proposal is not None and proposal.kind == Kind.NORMAL
    assert proposal.state == State.ISS_DATA
    assert a.tx_acked_bytes == len(first.payload)
