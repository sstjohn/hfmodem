# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""--p4-turn-entry ladder: after V27 answers our hand-back body, key the robust
short ladder every stock new ISS keyed in k0003 before any normal. WS8EOC 15:07Z,
04:45Z and 15:43Z answered V27 to everything, so the replays pin our emissions."""

import pytest

from hfmodem.shrike.p4receiver import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_irs_slot_fixes_1114 import FS, keyed
from hfmodem.tests.shrike.test_p4turn import body, machine, word

TURNS = {
    'ws8eoc-1507': ('onair-20261114T150708518858Z-af37855c-ce8b-43e8-8ab2-137f917eaccc', 10.679),
    'ws8eoc-0445': ('onair-20261114T044530343353Z-25ff7e62-51f2-43cd-a9fa-23fbcbb0467f', 39.435),
    'ws8eoc-1543': ('onair-20261114T154324127039Z-4e74eb4f-fd1b-4a53-b076-8d490bee9435', 16.928),
}


def turn(name, monkeypatch, **options):
    capture, body_at = TURNS[name]
    monkeypatch.setitem(tapes.CAPTURES, name, capture)
    probe = tapes.replay(name, **options)
    after = keyed(probe, body_at - .01, body_at + 45)
    hand_back = after[0]
    assert (hand_back['kind'], hand_back['state'], hand_back['status']) == ('body', 'ISS_HANDBACK', 0x40)
    assert round(hand_back['at'] / FS, 3) == body_at
    assert any(e['event'] == 'handback-seed' for e in probe.link_events)
    for a, b in zip(after, after[1:]):
        # Rule 1: the chirp's first sample includes its 242-sample onset;
        # later chirps keep the 3.750 s long-class raster.
        spacing = round((3.75 if a['kind'] in ('long', 'chirp') else 1.25) * FS)
        if a['kind'] == 'short' and b['kind'] == 'chirp':
            spacing += 242
        assert b['at'] - a['at'] == spacing
    return after[1:]


@pytest.mark.parametrize('name', TURNS)
def test_the_ladder_follows_the_hand_back_body_in_every_slot(name, monkeypatch):
    after = turn(name, monkeypatch, p4_turn_entry='ladder')
    # Rows 3/46: o0802 1716.160-1723.666, mon 4000.717-4008.223
    # walk down under unchanged V27; v53/A,B precede the chirp (mon).
    ladder = after[:6]
    assert [(e['kind'], e['value'], e['state']) for e in ladder] == [
        ('short', value, 'ISS_LADDER') for value in (13, 13, 49, 49, 53, 53)]
    assert [e['header'] for e in ladder] == ['A', 'B', 'A', 'B', 'A', 'B']
    # Class B / rows 18/26 (k0003 1488.061) and coordinator audit 4:
    # the old empty chirp-only suffix skipped the normal offer and its cap.
    # Its exact owned-slot cadence remains asserted by turn(). The empty
    # normal offer gets three copies; its descent goes behind announcing
    # shorts (rows 4/14/16, S1 92.100 Z27 -> v8 -> v59), and each V27, a
    # plain take of the announcer, announces again at the next counter.
    # WS8EOC never answered U27, so the walk reaches the chirp floor.
    packets = after[6:]
    assert len(packets) >= 14
    forms = [('normal', None)] * 3 + [
        ('short', value) for value in (8, 59, 63, 51, 55) for _ in 'AB'] + [('chirp', None)] * 30
    assert [(e['kind'], e.get('value')) for e in packets] == forms[:len(packets)]
    assert [e['header'] for e in packets[3:13]] == ['A', 'B'] * 5
    assert all((e['status'], e['payload'], e['purpose']) == (0x41 if e['kind'] == 'normal' else 0x43, '', 'fill')
               for e in packets if e['kind'] != 'short')
    assert all(e['state'] == {'normal': 'ISS_HOLD', 'short': 'ISS_LADDER'}.get(e['kind'], 'ISS_DATA')
               for e in packets)
    assert not any(e['state'] == 'ISS_CLOSE' for e in after)


@pytest.mark.parametrize('name', TURNS)
def test_the_default_keys_hold_idles_after_the_hand_back_body(name, monkeypatch):
    after = turn(name, monkeypatch)
    assert after and all(e['kind'] == 'normal' and e['state'] == 'ISS_HOLD' for e in after[:12])


def seeded(data, queued=b''):
    m, a = machine(role='irs', data=data, managed_application=True, turn_entry='ladder')
    m.observe(word('Y27', 0, extent=0.8))
    m.observe(body(0, b'RMS Trimode SID'))
    assert m.decide(round(.846 * FS)).word == 'X27'
    last = m.keyed()
    last = step(m, 'V27', last)
    assert (last.kind, last.status, last.state) == (Kind.BODY, 0x40, State.ISS_HANDBACK)
    if queued:
        a.on_host_data(queued)
    return m, step(m, 'V27', last)


def step(m, name, last):
    at = last.stream_sample + round(.93 * FS)
    m.observe(word(name, at, responds_to=last.stream_sample), now=at + round(.24 * FS))
    assert m.decide(at + round(.256 * FS)).stream_sample == last.stream_sample + round(1.25 * FS)
    return m.keyed()


def test_an_empty_turn_runs_the_sl5_ladder_and_offers_the_turn_back():
    # k0003 1482.730-1488.060: V27, 13 X27, 12 T27, 11 X27, 10, then SL5 c0 0x40.
    m, last = seeded('long')
    for value, answer in ((13, 'X27'), (12, 'T27'), (11, 'X27'), (10, 'V27')):
        assert (last.kind, last.value, last.header) == (Kind.SHORT, value, 'A')
        last = step(m, answer, last)
    assert (last.kind, last.status, last.state) == (Kind.NORMAL, 0x40, State.ISS_HOLD)
    assert m.ladder == (13, 60)


@pytest.mark.parametrize('heard', ['V27', None])
@pytest.mark.parametrize('queued', [b'', b'A' * 80])
def test_row3_unchanged_or_unheard_answers_walk_down_with_or_without_source(heard, queued):
    # Row 3, o0802 1716.160-1723.666: short A/B pairs step down
    # without spending thirty copies at each rung; mon repeats v53 on B.
    m, last = seeded('long', queued)
    for value, header in ((13, 'A'), (13, 'B'), (49, 'A'), (49, 'B'), (53, 'A'), (53, 'B')):
        assert (last.kind, last.value, last.header) == (Kind.SHORT, value, header)
        if heard is None:
            due = last.stream_sample + round(1.25 * FS)
            assert m.armed_repeat() == due
            m._repeat(due - m.lead, silent=True)
            assert m._next.stream_sample == due
            if header == 'A':
                assert m.armed_repeat() == due
            last = m.keyed()
        else:
            last = step(m, heard, last)
    # Class B / rows 18/26, k0003 1488.061: an empty sender offers
    # NORMAL after the ladder; the old empty-chirp assertion was local policy.
    assert last.kind == (Kind.CHIRP if queued else Kind.NORMAL)
    assert last.status == (0x61 if queued else 0x41)
    assert last.payload == queued[:22]
    if not queued:
        assert last.state == State.ISS_HOLD and last.purpose == 'fill'
    assert m.outbox.arq.tx_acked_bytes == 0


def test_queued_long_data_runs_13_60_and_keys_the_long_at_c2():
    # k0003 1473.708-1477.461 and 1524.906-1529.906: body c0, 13 X27, 60 U27, long c2.
    m, last = seeded('long', b'A' * 200)
    assert last.value == 13
    last = step(m, 'X27', last)
    assert last.value == 60
    last = step(m, 'U27', last)
    assert last.kind == Kind.LONG and last.status & 3 == 2 and last.payload
