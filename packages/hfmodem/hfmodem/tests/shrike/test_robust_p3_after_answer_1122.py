# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 11-21 15:39Z (tape F): a robust answer is not a P3 grant.

The gateway answered robust FSK entry 3 in slot 5, then sent P2 CS1 (entry 0)
at about 970 ms from slot 6 on while we keyed P3 SL1 entries.
"""
import re
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, pactor1, robust, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.evidence import OPERATOR_DATA
from hfmodem.tests.shrike import test_robust_first_answer_1117 as first
from hfmodem.tests.shrike.test_p3_offer import Keyed


def _tape(peer):
    """`first._tape`, failing rather than skipping where operator-data is here."""
    if not OPERATOR_DATA.is_dir():
        pytest.skip('no operator-data beside this checkout')
    capture = OPERATOR_DATA / 'captures' / first.TAPES[peer][0]
    for pattern in ('stream*.flac', 'submitted-tx-*.flac'):
        assert next(capture.glob(pattern), None), f'tape {peer} has no {pattern}: {capture}'
    return first._tape(peer)


@pytest.fixture(scope='module')
def tape_f(tmp_path_factory):
    _tape('F')
    with pytest.MonkeyPatch.context() as patch:
        return first._replay(tmp_path_factory.mktemp('f'), patch, 'F', 'p3', hold=12)


def test_robust_answer_opens_link_setup_without_claiming_a_grant(tape_f):
    calls, opening, log, _ = tape_f
    assert '[host] robust answer entry 3 -> link setup' in log
    # The gateway only repeated P2 CS1: our callsign was never taken.
    assert 'state CONNECTING -> CONNECTED' not in log
    assert "peer's grant" not in log
    assert '[host] robust answer entry 3 -> PACTOR-2 bridge at counter 1' in log
    assert 'link upgraded to PACTOR-3' not in log
    assert calls == list(range(6))
    assert opening[0][0] == 6 and opening[0][1].startswith('P2 ROBUST OPENING')
    assert [slot for slot, _ in opening[1:]] == list(range(7, 17))
    assert all(label.startswith('P2 ROBUST BRIDGE') for _, label in opening[1:])


def test_held_observer_names_p2_cs1_and_retires_on_the_bridge(tape_f):
    log = tape_f[2]
    named = re.findall(r'\[robust held\] slot=(\d+) held entry 3 unread; gateway answered '
                       r'P2 CS1 \(entry 0\) at (\d+\.\d) ms', log)
    assert [slot for slot, _ in named] == ['6'] and 960 <= float(named[0][1]) <= 975
    held = re.findall(r'\[robust held\] slot=(\d+) ', log)
    assert [int(slot) for slot in held] == [6, 7, 8, 9]
    ended, = [line for line in log.splitlines() if line.startswith('session ended:')]
    assert 'P2 bridge exhausted; receive-only observe window complete' in ended
    assert 'no P3 control decoded' in ended


def test_p2_read_is_exact_whole_and_unpadded():
    """Whole at P + 215 ms; in front of a key, every alignment at the longest
    prefix delivered from 17 bits, and nothing below 17."""
    tape = _tape('F')
    phase = round(.9853125 * first.FS)

    def cs1(slot, end_ms, **kw):
        at = slot * first.SLOT + phase
        got = robust.read_p2(tape[:slot * first.SLOT + round(end_ms * first.FS / 1000)], at, **kw)
        return got if got is None else [c for c in got if c.entry == 0]

    for slot in (6, *range(9, 18)):
        at = slot * first.SLOT + phase
        got = robust.read_p2(tape[:at + round(.215 * first.FS)], at)
        assert got and {c.entry for c in got} == {0}, slot
        assert all(.960 <= (c.at - slot * first.SLOT) / first.FS <= .975 for c in got), got
        assert got[0].bits == 20
        assert [c.bits for c in cs1(slot, 1176.0, bits=robust.P2_PREFIX_BITS)][:1] == [18], slot
        assert cs1(slot, 1176.0) is None, slot
        short = cs1(slot, 1163.3, bits=robust.P2_PREFIX_BITS)
        assert bool(short) == (slot in (10, 12, 17)), (slot, short)
        assert robust.read_p2(tape[:at + round(.150 * first.FS)], at,
                              bits=robust.P2_PREFIX_BITS) is None
    for slot in (7, 8):
        assert cs1(slot, 1200.0, bits=robust.P2_PREFIX_BITS) == [], slot
    held = _tape('D')
    for slot in range(20, 29):
        assert robust.read_p2(held, slot * first.SLOT + round(.985 * first.FS)) == [], slot


def test_gapped_unread_windows_retire_as_before(capsys):
    """Zeros in a window per slot, each 234 samples short of the next, at tape
    F's alignment. Every slot's held word and P2 crop sit whole in one window,
    so no join is needed (the next-window test below takes one); the P2 read
    never promotes a slot to heard, so retirement comes when it always did."""
    phase = 49215
    answer = p1rx.RobustAnswer(3, p1rx.ROBUST_CS_WORDS[3], 0, 20, 0, .985)
    observer = onair._RobustHeldObserver(answer, 0, phase, phase)
    tx = SimpleNamespace(robust_observer=observer)
    retired = []
    for slot in range(1, 20):
        onair._observe_robust_held(tx, np.zeros(first.SLOT - 234), slot * first.SLOT + 234)
        retired.append(observer.retired)
    assert retired.index(True) == 3
    assert capsys.readouterr().out.count('unread') == 4


def _robust_host(entry=3, **settings):
    host = PtcHost(peer=Keyed(), mycall='W9SSJ')
    for name, value in settings.items():
        setattr(host, name, value)
    host.arq.on_host_connect('W9SSJ', '%WS8EOC')
    host.arq.on_rx_robust_answer(entry)
    return host


def test_robust_answer_requires_bridge_grant_for_p3():
    host = _robust_host()
    host.take_robust_answer()
    assert host.protocol is spec.Protocol.PACTOR2
    assert host.robust_bridge_active and not host.arq.entry_pending
    assert not host.peer.p3
    assert host.take_bridge_grant()
    assert host.protocol is spec.Protocol.PACTOR3
    assert host.arq.entry_pending and host.arq.speed_level == 1 and host.arq.tx_seq == 2


def test_robust_answer_moves_no_link_out_of_pactor2():
    host = _robust_host()
    assert host.enter_robust_bridge()
    host.take_robust_answer()
    assert host.protocol is spec.Protocol.PACTOR2
    assert not host.arq.entry_pending
    assert not any('link upgraded' in line for line in host.log_lines)


@pytest.mark.parametrize('pactor2_only', [True, False])
def test_robust_answer_powers_only_the_p2_bridge(pactor2_only):
    powered = []
    host = _robust_host(pactor2_only=pactor2_only,
                        phase_power=SimpleNamespace(select=lambda p, why: powered.append(p)))
    host.take_robust_answer()
    assert host.protocol is spec.Protocol.PACTOR2 and powered == [spec.Protocol.PACTOR2]
    assert not host.arq.entry_pending and not host.peer.p3
    assert host.log_lines[-1] == 'robust answer entry 3 -> PACTOR-2 bridge at counter 1, level 1'


def test_a_p2_word_completed_by_the_next_window_is_not_that_windows_answer(capsys):
    tape, n, phase = _tape('F'), first.SLOT, round(.9853125 * first.FS)
    answer = p1rx.RobustAnswer(3, p1rx.ROBUST_CS_WORDS[3], 1, 20, 0, .985)
    observer = onair._RobustHeldObserver(answer, 5, 5 * n + phase, phase)
    tx = SimpleNamespace(robust_observer=observer)
    at = 12 * n + phase
    start, split, end = at - round(.5 * first.FS), at + round(.2 * first.FS), at + round(.23 * first.FS)
    assert onair._observe_robust_held(tx, tape[start:split], start) == [dict(slot=12, unread=True)]
    assert 'slot=12 held entry 3 unread' in capsys.readouterr().out
    assert onair._observe_robust_held(tx, tape[split:end], split) == []
    assert 'slot=12 gateway answered P2 CS1 (entry 0) at' in capsys.readouterr().out


def test_a_genuine_grant_after_a_retreat_is_reported_as_a_grant():
    host = _robust_host()
    host.arq.on_robust_callsign_taken()     # a P1 link, as the bridgeless arms take it
    host.take_robust_answer()
    host.fall_back('a retreat that rules nothing out', rule_out=False)
    assert host.protocol is spec.Protocol.PACTOR1 and not host._grant_taken
    host.tick()
    host._take_grant(SimpleNamespace(spare=pactor1.CS_59A, protocol=spec.Protocol.PACTOR1,
                                     cs=None, packet=None, t=12.443))
    assert host.protocol is spec.Protocol.PACTOR3
    upgrades = [line for line in host.log_lines if line.startswith('link upgraded')]
    assert upgrades[-1] == "link upgraded to PACTOR-3 at SL1 on the peer's grant", upgrades


@pytest.mark.parametrize('peer', ['F', 'E', 'B'])
def test_p2_bridge_replay_logs_no_more_observer_lines(tmp_path, monkeypatch, peer):
    """--after-robust p2 links: the observer logs a line for no more slots than
    it did when it read only the held word. Tape F is the one recording whose
    gateway sends P2 words where the held word was; WS8EOC arm E (11-21
    15:38Z) and VE3KPG 11-16 22:19Z hold the FSK word every slot."""
    _tape(peer)
    logs = []
    for real in (True, False):
        directory = tmp_path / str(real)
        directory.mkdir()
        with monkeypatch.context() as patch:
            if not real:
                patch.setattr(robust, 'read_p2', lambda *a, **kw: [])
            logs.append(first._replay(directory, patch, peer, 'p2', hold=12)[2])
    held = [re.findall(r'\[robust held\][^\n]*?slot=(\d+)', log) for log in logs]
    assert held[0] == held[1] and held[0], held
