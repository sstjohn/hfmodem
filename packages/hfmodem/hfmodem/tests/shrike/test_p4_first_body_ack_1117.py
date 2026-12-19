# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two held exchanges from the 11-16 and 11-17 mail arms.

Our first body of a turn drew V27 in every slot (WS8EOC 22:08Z, VE3KPG 22:15Z,
K4MSU 05:18Z), where KY2D's in k0003 drew V27 once and went on 13, 60 and its
long. Either turn entry now takes that V27 as the body's ack unless a V27 word
granted the turn; after a V27 grant only the ladder entry for a long does
(test_p4_ack_rule_1121).

As IRS a repeat retains its taking word (WS8EOC-80 12-17 14:14:47Z;
KB5LZK-80 12-16 05:33Z)."""

from hfmodem.shrike.p4receiver import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_irs_slot_fixes_1114 import FS, keyed
from hfmodem.tests.shrike.test_p4_turn_ladder_1114 import step
from hfmodem.tests.shrike.test_p4turn import ack_greeting, machine, propose_ack

REPLY = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'


def first_body(**options):
    m, a = machine(role='irs', data='long', managed_application=True, **options)
    a.on_host_data(REPLY + b'B' * 200)
    m._begin_data_turn(10 * FS, word_yield=True)
    assert m.decide(10 * FS - m.lead).status == 0
    last = m.keyed()
    assert (last.kind, last.state, last.payload) == (Kind.BODY, State.ISS_DATA, REPLY[:31])
    return m, step(m, 'V27', last)


def test_ladder_entry_takes_v27_to_the_first_body_and_keys_13_60_and_the_long():
    m, last = first_body(turn_entry='ladder')
    assert (last.kind, last.value, last.header) == (Kind.SHORT, 13, 'A')
    last = step(m, 'X27', last)
    assert last.value == 60
    last = step(m, 'U27', last)
    # k0003 1473.710, 1477.460: the long is c2, as v60 names it, and starts
    # again at the body's first byte.
    assert last.kind == Kind.LONG and last.status & 3 == 2 and last.payload[:31] == REPLY[:31]


def test_by_default_v27_to_the_first_body_also_goes_on_to_13():
    m, last = first_body()
    assert (last.kind, last.value) == (Kind.SHORT, 13)


def test_ladder_entry_takes_v27_to_a_word_yield_body():
    # w0913 493.456: V27 to the opening body, and the sender goes on.
    m, a = machine(role='irs', data='body', managed_application=True, turn_entry='ladder')
    a.on_host_data(REPLY + b'B' * 200)
    m._begin_data_turn(10 * FS, word_yield=True)
    m.decide(10 * FS - m.lead)
    last = step(m, 'V27', m.keyed())
    assert (last.kind, last.status & 3, last.payload) == (Kind.NORMAL, 1, b'B' * 40)


def answers(arm):
    m, _ = machine(role='irs')
    out = []
    for frame in ack_greeting(arm):
        p = propose_ack(m, frame)
        out.append((p.word, p.ack_reason))
        m.keyed()
    return out


def test_read_repeats_keep_their_taking_words():
    # Class B / rule 3, KB5LZK 05:33Z and WS8EOC-80 12-17
    # 14:14:47Z: five c0 copies, two c1 copies, then three c2 copies.
    assert answers('2200') == [('X27', None)] * 5 + [('V27', None)] * 2 + [('X27', None)] * 3


TAPES = {
    'ws8eoc-2208': 'onair-20261116T220806820479Z-13ef68ca-eb46-468b-81c3-bd1c32d02229',
    'k4msu-0518': 'onair-20261117T051845647451Z-926b324c-530b-4a5d-96ec-af4d5dc86288',
}
STOCK_TURN = dict(p4_turn_entry='ladder')


def replay(name, monkeypatch, **options):
    monkeypatch.setitem(tapes.CAPTURES, name, TAPES[name])
    return tapes.replay(name, **options)


def assert_body_faildown(keys):
    # Class B / row 16, B1 22:35.217 -> Z27 -> v53 -> chirp c1;
    # coordinator FAILDOWN gives BODY three copies, not seven. These fixed
    # gateway tapes cannot predict the peer's response past the changed cut.
    assert [(e['kind'], e['state']) for e in keys] == (
        [(Kind.BODY, State.ISS_DATA)] * 3
        + [(Kind.SHORT, State.ISS_LADDER)] * 2
        + [(Kind.CHIRP, State.ISS_DATA)])
    bodies, shorts, chirp = keys[:3], keys[3:5], keys[5]
    assert all((e['status'], e['payload']) == (0, REPLY.hex()) for e in bodies)
    assert [(e['value'], e['header']) for e in shorts] == [(53, 'A'), (53, 'B')]
    assert (chirp['status'], bytes.fromhex(chirp['payload'])) == (0x61, REPLY[:22])


def test_ws8eoc_2208_first_body_of_the_turn_goes_on_to_13_under_the_ladder_entry(monkeypatch):
    # The live turn: 0x40 break-in 100.675, turn 101.605, data body from 101.925,
    # and no hand-back; the lone V27 after our v50 answer is not a hand-over.
    probe = replay('ws8eoc-2208', monkeypatch, **STOCK_TURN)
    assert not [e for e in keyed(probe, 98.5, 101.9) if e['state'] == 'ISS_HANDBACK'
                or e['kind'] == 'normal' and not e['payload']]
    after = keyed(probe, 103.1, 105.)
    assert [(e['kind'], e['state'], e['status']) for e in after[:2]] == [
        ('body', 'ISS_DATA', 0), ('short', 'ISS_LADDER', 0)]
    assert round(after[0]['at'] / FS, 3) == 103.182
    assert after[0]['payload'] == REPLY.hex() and after[1]['value'] == 13
    assert any(e['event'] == 'IssAck' and e['word'] == 'V27' and e['verdict'] == 'ack'
               and 103.9 < e['at'] / FS < 104.4 for e in probe.link_events)
    default = keyed(replay('ws8eoc-2208', monkeypatch), 101.9, 111.)
    assert (default[0]['kind'], default[0]['state'], default[0]['status']) == (
        Kind.BODY, State.IRS_BREAKIN, 0x40)
    assert_body_faildown(default[1:])
    assert round(default[0]['at'] / FS, 3) == 101.932


def test_k4msu_0518_first_body_after_the_v27_grant_goes_on_to_13(monkeypatch):
    default = keyed(replay('k4msu-0518', monkeypatch), 64., 72.5)
    assert_body_faildown(default)
    after = keyed(replay('k4msu-0518', monkeypatch, **STOCK_TURN), 64., 72.5)
    # Row 3, mon 4000.717-4008.223: unchanged V27 takes nothing;
    # v53 must key A and B before the chirp, as v13 and v49 do.
    assert [(e['kind'], e['value'], e['header']) for e in after] == [
        ('body', None, 'A'), ('short', 13, 'A'), ('short', 13, 'B'), ('short', 49, 'A'),
        ('short', 49, 'B'), ('short', 53, 'A'), ('short', 53, 'B')]
