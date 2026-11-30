# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A link that upgraded to PACTOR-3 is not judged by PACTOR-1's rules.

WS8EOC 80 m 2026-11-25 13:18:38Z exchanged mail both ways in PACTOR-3, and its
summary called it a failure four times: the verdict and the held line said the
peer never alternated, the cadence line said a 3.75 s long cycle called the
peer at the wrong rate, and the entry line found no answer to an entry the
peer answered with a PACTOR-3 ACK at 19.78 s (log:256). The connect answer and
the grant are PACTOR-1 words, and their presence is what sent each line down
the PACTOR-1 branch.

The summary is replayed from the log's own listing of what it decoded, the
slots its bursts went out in and the counters it sent. The same replay of
PACTOR-1 sessions must print what they printed.
"""
import re

import pytest

from hfmodem.shrike import onair, spec
from hfmodem.shrike.ptc import Protocol
from hfmodem.shrike.rxfront import Event
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import arm_log

UPGRADED = '20261125T131838Z'

P3_ROW = re.compile(r'^ +(\d+\.\d\d)  (\S+)  \(PACTOR-3\)$')
P1_ROW = re.compile(r'^ +(\d+\.\d\d)  (\S+)$')
SLOT = re.compile(r'"event":"completed".*?"slot":(\d+)')


def _word(t: str, name: str, p3: bool) -> Event:
    if p3:
        return Event(float(t), "cs", "(0 bit errors, tracked)",
                     protocol=Protocol.PACTOR3, cs=spec.CS_NAMES.index(name))
    i = spec.P1_CS_NAMES.index(name)
    return Event(float(t), "cs" if i < 4 else "unassigned",
                 "at anchor (0 bit errors, PACTOR-1, shift normal)",
                 protocol=Protocol.PACTOR1, cs=i if i < 4 else None,
                 spare=i if i >= 4 else None, sense=0)


def replay(arm, capsys):
    """The logged summary block, the same block regenerated, and the words."""
    text = arm_log(arm).read_text(errors='replace')
    slots = [int(m[1]) for m in SLOT.finditer(text)]
    lines = text[text.index('-- session summary --'):].splitlines()
    first = next(i for i, ln in enumerate(lines) if ln.startswith('control signals decoded'))
    last = next(i for i, ln in enumerate(lines) if ln.startswith('verdict:'))
    logged = lines[first:last + 1]
    words, p3 = [], True
    for ln in logged:
        if ln.startswith('transmit cadence:'):
            p3 = False
        elif m := (P3_ROW if p3 else P1_ROW).match(ln):
            words.append(_word(m[1], m[2], p3))
        elif ln.startswith('packet counters sent: '):
            seq = [int(n) for n, k in re.findall(r'#(\d)(?: x(\d+))?', ln)
                   for _ in range(int(k or 1))]
    capsys.readouterr()
    onair._summary(words, slots, len(slots), [(s, 1.0) for s in slots],
                   spec.CYCLE_SHORT_S, seq, onair._ConnectEvidence(),
                   ended="under test")
    out = capsys.readouterr().out.splitlines()
    first = next(i for i, ln in enumerate(out) if ln.startswith('control signals decoded'))
    return logged, out[first:first + len(logged)], words


def test_the_upgraded_session_gets_the_pactor_3_verdict_and_no_cadence_charge(capsys):
    logged, said, _ = replay(UPGRADED, capsys)
    changed = {i for i, ln in enumerate(logged)
               if ln.startswith(('transmit cadence:', 'verdict:'))}
    assert [ln for i, ln in enumerate(said) if i not in changed] == \
        [ln for i, ln in enumerate(logged) if i not in changed]
    said = {ln.split(':')[0]: ln for i, ln in enumerate(said) if i in changed}
    assert said['verdict'] == ("verdict: the link ran in PACTOR-3 -- 36 control "
                               "signals decoded and our counter reached #1.")
    assert said['transmit cadence'] == (
        "transmit cadence: median slot increment 3 = 3.75 s, not judged: one "
        "slot is PACTOR-1's cadence and the link left it")


def test_the_held_line_counts_pactor_3_controls_after_the_setup_words(capsys):
    _, _, words = replay(UPGRADED, capsys)
    # In time order, and all but the connect answer: the CS4 at 11.13.
    held = sorted(words, key=lambda ev: ev.t)[1:]
    text = arm_log(UPGRADED).read_text(errors='replace')
    what = ("(0x59A/unassigned, ACK x16, BREAK-IN x5, CS4/100Bd x5, CYCLE-TOG x5, "
            "REQ x9, SPEED-UP)")
    assert f"the peer answered 42 held cycles {what} and never alternated" in text
    assert onair._held_answers(held) == (
        f"the peer answered 42 held cycles {what}, 36 of them PACTOR-3 controls "
        f"after 6 PACTOR-1 setup words")


def test_the_entry_answer_is_the_first_pactor_3_control_after_the_entry():
    # log:236-256: 0x59A at sample 894155 is 1070.0 ms past slot 14's
    # boundary, the entry keys at slot 15, the ACK is read at 19.78 s.
    grid = onair._MasterGrid(894155 - 51360 - 14 * 60000, 60000, 12000,
                             packet_n=48000, cs_n=5760, d_max_n=4800)
    grid.answer_unread_ms = 1070.0
    grid.entry_at, grid.entry_key_n = 14, grid.boundary(15)
    grid.note_peer_codeword(894155, grid.p1_cs_n, "0x59A/unassigned", "WS8EOC",
                            protocol=Protocol.PACTOR1)
    grid.cycles = 15
    grid.note_peer_codeword(grid.entry_key_n + 1000, grid.p1_cs_n, "CS1/ack",
                            "WS8EOC", protocol=Protocol.PACTOR1)
    ack = round(19.78 * onair.FS)
    grid.note_peer_codeword(ack, onair.P3_CS_N, "ACK", "WS8EOC",
                            protocol=Protocol.PACTOR3)
    grid.cycles = 16
    grid.note_peer_codeword(round(21.03 * onair.FS), onair.P3_CS_N, "BREAK-IN",
                            "WS8EOC", protocol=Protocol.PACTOR3)
    assert [(c, at) for c, at, _ in grid.entry_answers] == [(15, ack)]
    said = grid.entry_verdict()
    assert "NO TIMED ENTRY ANSWER RECORDED" not in said, said
    assert said.startswith("ENTRY ANSWER POSITION: 971.8 (tracked) ms after our "
                           "slot boundary over 1 cycle(s) (cycle 15)"), said


@pytest.mark.parametrize("arm", [
    '20261125T015601Z',                 # WS8EOC, 21 PACTOR-1 words, none alternating
    '20261125T040639Z',                 # VE3KPG, a grant and a CS4
])
def test_a_pactor_1_session_prints_what_it_printed(arm, capsys):
    logged, said, _ = replay(arm, capsys)
    assert said == logged


@pytest.mark.parametrize("arm, controls", [
    ('20261117T024534Z', 17), ('20261114T022356Z', 33),
])
def test_a_late_pactor_1_word_cannot_acknowledge_an_upgraded_link(arm, controls, capsys):
    _, said, _ = replay(arm, capsys)
    assert said[-1] == (f"verdict: the link ran in PACTOR-3 -- {controls} control "
                        "signals decoded and our counter reached #0.")


def test_later_pactor_1_words_are_not_called_setup_words(capsys):
    _, _, words = replay('20261114T153035Z', capsys)
    held = sorted(words, key=lambda ev: ev.t)[1:]
    setup = [ev for ev in held if ev.protocol == Protocol.PACTOR1 and ev.t < 17.28]
    assert any(ev.protocol == Protocol.PACTOR1 and ev.t == 46.13 for ev in held)
    assert len(setup) == 3
    said = onair._held_answers(held)
    assert said.endswith(f"after {len(setup)} PACTOR-1 setup words")


def test_a_pactor_1_only_acknowledgement_still_stands(capsys):
    words = [_word('1', 'CS1/ack', False), _word('2', 'CS2/ack', False)]
    onair._summary(words, [1, 2], 2, [], spec.CYCLE_SHORT_S,
                   [1, 2], onair._ConnectEvidence(), ended='test')
    assert 'verdict: ACKNOWLEDGED' in capsys.readouterr().out


def test_pactor_2_short_cycle_keeps_the_cadence_check(capsys):
    word = Event(2.0, 'cs', '', protocol=Protocol.PACTOR2, cs=0)
    onair._summary([word], [1, 2], 2, [], spec.CYCLE_SHORT_S,
                   [1, 2], onair._ConnectEvidence(), ended='test')
    assert ('transmit cadence: median slot increment 1 = 1.25 s, '
            'the one-slot cadence') in capsys.readouterr().out


@pytest.mark.parametrize('p1_counter_stop, acknowledged', [(1, False), (2, True)])
def test_only_a_pactor_1_counter_advance_can_support_its_alternation(
        p1_counter_stop, acknowledged, capsys):
    words = [_word('1', 'CS1/ack', False), _word('2', 'CS2/ack', False),
             _word('3', 'ACK', True)]
    onair._summary(words, [1, 2], 2, [], spec.CYCLE_SHORT_S,
                   [1, 2], onair._ConnectEvidence(), ended='test',
                   p1_counter_stop=p1_counter_stop)
    said = capsys.readouterr().out
    assert ('verdict: ACKNOWLEDGED' in said) == acknowledged
    assert ('verdict: the link ran in PACTOR-3' in said) != acknowledged


def test_counter_boundary_stays_at_the_first_upgrade(tmp_path):
    from types import SimpleNamespace

    tx = onair.RadioTx(transmit=False, outdir=tmp_path)
    tx.host = SimpleNamespace(protocol=Protocol.PACTOR1)
    tx._note_counter(1)
    tx.host.protocol = Protocol.PACTOR3
    tx._note_counter(2)
    tx.host.protocol = Protocol.PACTOR1
    tx._note_counter(3)
    assert tx.p1_counter_stop == 1


def test_a_late_alternation_cannot_use_an_earlier_counter_advance(capsys):
    words = [_word('1', 'CS1/ack', False), _word('3', 'CS2/ack', False),
             _word('2', 'ACK', True)]
    onair._summary(words, [1, 2], 2, [], spec.CYCLE_SHORT_S,
                   [1, 2], onair._ConnectEvidence(), ended='test',
                   p1_counter_stop=2)
    assert 'verdict: the link ran in PACTOR-3' in capsys.readouterr().out


@pytest.mark.parametrize('protocol', [Protocol.PACTOR2, Protocol.PACTOR3])
def test_first_higher_control_stops_the_pactor_1_counter_account(protocol, tmp_path):
    from hfmodem.shrike.ptc import PtcHost

    tx = onair.RadioTx(transmit=False, outdir=tmp_path)
    host = PtcHost(peer=tx, mycall='W9SSJ')
    rx = onair._SessionRx(host)
    tx._note_counter(1)
    rx._on(Event(2.0, 'cs', '', protocol=protocol, cs=0))
    tx._note_counter(2)
    assert tx.p1_counter_stop == 1
