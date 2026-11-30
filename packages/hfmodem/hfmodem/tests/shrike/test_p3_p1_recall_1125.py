# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A granted entry nobody reads ends in one fresh PACTOR-1 call.

WS8EOC 80 m 2026-11-25 01:56:01Z (arm 638cd04d). CS4 took the link to 100 Bd
(log:177) and the first 0x59A followed at 13.62 s, hold 5 (log:189). Every
grant decoded at zero bit errors; our twenty SL1 entries drew none of them
off. The fifteenth, at 38.62 s in hold 25 (log:496), spent the repeated-grant
budget (log:500), and the arm closed on a PACTOR-1 QRT (log:502) that the
gateway never answered: it was still granting at 43.62 s (log:538).

A stock gateway that has granted answers only 0x59A for 36 cycles from its
first grant and then times out (WS8EOC 2026-08-26 10:41: 48.351 -> 92.070 s),
signing off with a 20 WPM CW ID that ran 3.9 s, one cycle after its last word
(2026-09-27, 74.8 s -> 76.1-80.0 s). So the session keys nothing more and
calls once again announcing no upgrade: 120 s after that first grant by
default, or 41 cycles after it with `--p1-recall-after spec`.

The holds are replayed from the transcript: the grant each one decoded and
whether its entry reply window was truncated, in log order.
"""
import contextlib
import io
import re
import sys

import numpy as np
import pytest

from hfmodem.shrike import onair, pactor1, rxfront, spec
from hfmodem.shrike.arq import State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.p3_arq_support import Keyed, cs_event
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import arm_log

ARM = '20261125T015601Z'
RECALL = 'P3 entry unanswered; recalling as PACTOR-1'

GRANT = re.compile(r'HOLD RX\s+(\d+\.\d+)\s+unassigned 0x59A')
HOLD = re.compile(r'\[grid\] hold (\d+) slot')


def tape_b():
    """Holds 5-25: (hold, grant time or None, entry window truncated, line)."""
    lines = arm_log(ARM).read_text(errors='replace').splitlines()
    holds, t = [], None
    for line, text in enumerate(lines[184:501], 185):
        if m := GRANT.search(text):
            t = float(m[1])
        elif m := HOLD.search(text):
            holds.append([int(m[1]), t, False, line])
            t = None
        elif 'entry P1 reply window truncated' in text:
            holds[-1][2] = True
    return [tuple(h) for h in holds]


class Station(Keyed):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def connect_burst(self, mycall, dxcall):
        self.calls += 1


def grant(t):
    return rxfront.Event(t, 'unassigned', '0x59A', protocol=Protocol.PACTOR1,
                         spare=pactor1.CS_59A, sense=0)


def calling(*, recall, after=None):
    keyed = Station()
    host = PtcHost(peer=keyed, mycall='W9SSJ')
    host.p1_grant_only = host.no_p3_fallback = True
    host.p1_recall, host.p1_recall_after = recall, after
    host.log_lines = []
    host.log = host.log_lines.append
    host.arq.on_host_connect('W9SSJ', 'WS8EOC')
    host.on_rx_event(cs_event(pactor1.CS_SPEED))      # log:177, 100 Bd
    host.tick()
    return host, keyed


def fly(host, keyed, holds):
    """Each hold as flown; what was keyed in it, by hold."""
    keyed_in = {}
    for hold, t, truncated, _ in holds:
        before = (len(keyed.packets), len(keyed.cs))
        if t is not None:
            host.on_rx_event(grant(t))
        if truncated:
            host.arq.note_entry_window_truncated(True)
        host.tick()
        keyed_in[hold] = (len(keyed.packets) - before[0], len(keyed.cs) - before[1])
    return keyed_in


def test_tape_b_holds_are_the_ones_flown():
    holds = tape_b()
    assert [h for h, *_ in holds] == list(range(5, 26))
    grants = [(h, t, line) for h, t, _, line in holds if t is not None]
    assert len(grants) == 15
    assert grants[0] == (5, 13.62, 201) and grants[-1] == (25, 38.62, 497)
    assert [h for h, _, truncated, _ in holds if truncated] == [9, 10, 11]
    lines = arm_log(ARM).read_text(errors='replace').splitlines()
    assert 'entry retry budget exhausted' in lines[499]
    assert 'P1 QRT only' in lines[501] and 'P1 pkt#2 100Bd 8B QRT' in lines[508]


SPACINGS = [
    (None, 120, ' in 120 s (default)'),
    ('spec', 41 * spec.CYCLE_SHORT_S, ' in 51.2 s (spec: first grant + 41 cycles)'),
    (90.0, 90, ' in 90 s'),
    (45.5, 45.5, ' in 45.5 s'),
]


@pytest.mark.parametrize('after, delay, said', SPACINGS)
def test_the_fifteenth_grant_stops_keying_and_schedules_the_recall(after, delay, said):
    host, keyed = calling(recall=True, after=after)
    keyed_in = fly(host, keyed, tape_b())
    assert host.log_lines.count(RECALL + said) == 1, host.log_lines[-4:]
    exhausted = next(i for i, line in enumerate(host.log_lines)
                     if 'entry retry budget exhausted' in line)
    assert host.log_lines.index(RECALL + said) > exhausted
    assert keyed_in[24] == (1, 0)                   # TX[31], the last entry
    assert keyed_in[25] == (0, 0)                   # where log:509 keyed a QRT
    assert host.arq.state is State.DISCONNECTED
    assert host.arq.transfer_unconfirmed is None
    assert host.p1_recall_due == pytest.approx(13.62 + delay)   # the first grant, log:189
    assert not host.p1_recall


def test_no_p1_recall_ends_on_the_arm_s_own_lines():
    host, keyed = calling(recall=False)
    keyed_in = fly(host, keyed, tape_b())
    lines = arm_log(ARM).read_text(errors='replace').splitlines()
    flown = [lines[i].split('[host] ', 1)[1] for i in (499, 500)]
    assert flown[1] in host.log_lines and flown[1].endswith(' -> QRT')
    assert flown[0] in host.log_lines
    assert not any(RECALL in line for line in host.log_lines)
    assert host.p1_recall_due is None
    assert keyed_in[25] == (0, 0) and host.arq.state is State.DISCONNECTED


def test_only_one_recall_per_session():
    host, keyed = calling(recall=True)
    fly(host, keyed, tape_b())
    host.p1_recall_due = None                       # the driver has called again
    host.arq.on_host_connect('W9SSJ', '')
    host.on_rx_event(cs_event(pactor1.CS_SPEED))
    host.tick()
    assert keyed.calls == 2 and keyed.packets[-1] == (Protocol.PACTOR1, b'1w9ssj\r')
    fly(host, keyed, [(h, t and t + 60, False, line)
                      for h, t, _, line in tape_b()])
    assert sum(RECALL in line for line in host.log_lines) == 1
    assert host.p1_recall_due is None
    assert sum(line.endswith(' -> QRT') for line in host.log_lines) == 1


@pytest.mark.parametrize('closed_before', [21, 23, 24, 25])
@pytest.mark.parametrize('no_p3_fallback', [False, True])
def test_a_goodbye_already_owed_is_not_traded_for_a_recall(closed_before, no_p3_fallback):
    # The hold budget, the mail close or a P1 stall can ask for the QRT while
    # the entry still stands; the fifteenth grant must not abort that goodbye.
    host, keyed = calling(recall=True)
    host.no_p3_fallback = no_p3_fallback
    holds = tape_b()
    fly(host, keyed, [h for h in holds if h[0] < closed_before])
    host.arq.on_host_disconnect()
    fly(host, keyed, [h for h in holds if h[0] >= closed_before])
    assert not any(RECALL in line for line in host.log_lines)
    assert host.p1_recall_due is None and host.p1_recall


def test_a_closed_link_forgets_its_grant():
    host, keyed = calling(recall=False)
    fly(host, keyed, tape_b()[:1])
    assert host._grant_at == 13.62
    host.arq.on_host_abort()
    assert host._grant_at is None


def test_the_recall_is_on_by_default_and_off_by_flag():
    parser = onair.build_parser()
    assert parser.parse_args([]).p1_recall is True
    assert parser.parse_args(['--no-p1-recall']).p1_recall is False
    assert parser.parse_args([]).p1_recall_after is None
    assert parser.parse_args(['--p1-recall-after', 'spec']).p1_recall_after == 'spec'
    assert parser.parse_args(['--p1-recall-after', '45.5']).p1_recall_after == 45.5
    for bad in ('soon', '-1', 'nan'):
        with pytest.raises(SystemExit):
            parser.parse_args(['--p1-recall-after', bad])
    assert PtcHost().p1_recall is False             # hostmode keeps its client's call


# -- the whole session, against a scripted gateway -----------------------------

FS = rxfront.FS
SLOT_N = round(spec.CYCLE_SHORT_S * FS)
GRANT_FROM = 6
FIRST = 8.56
"""Where the scripted gateway's first grant reads: slot 6, a packet and 90 ms on."""


def gateway_wav(path, recalled):
    """On the caller's grid: CS4 to the call, acknowledgements, then 0x59A for
    36 cycles and silence, then CS4 every cycle from `recalled`, the slot the
    re-call is due in, as a gateway answering a fresh call at 100 Bd does."""
    slots = max(recalled, GRANT_FROM + 36) + 14
    out = np.zeros((slots + 2) * SLOT_N, np.float32)
    for k in range(slots):
        if k == 0 or k >= recalled:
            cs = pactor1.CS_SPEED
        elif k < GRANT_FROM:
            cs = pactor1.CS_ACK_A if k % 2 else pactor1.CS_ACK_B
        elif k < GRANT_FROM + 36:
            cs = pactor1.CS_59A
        else:
            continue
        rf = onair._trim_silence(np.asarray(pactor1.control_signal(cs, invert=k % 2),
                                            np.float32))
        at = k * SLOT_N + round((spec.P1_PACKET_S + .090) * FS)
        out[at:at + rf.size] += rf
    onair.session.write_wav(str(path), out)


def flown(tmp_path, monkeypatch, *flags, recalled=GRANT_FROM + 42):
    wav = tmp_path / 'gateway.wav'
    gateway_wav(wav, recalled)
    air = []
    tx, render = onair.RadioTx._tx, pactor1.packet_signal

    def keyed(self, audio, what, *a, **kw):
        air.append(('tx', what, self.boundary))
        return tx(self, audio, what, *a, **kw)

    def rendered(*a, **kw):
        air.append(('render', kw.get('bits45', 0)))
        return render(*a, **kw)

    monkeypatch.setattr(onair.RadioTx, '_tx', keyed)
    monkeypatch.setattr(pactor1, 'packet_signal', rendered)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(sys, 'argv', [
        'shrike.onair', '--replay', str(wav), '--hold', '24', '--max-cycles', '8',
        '--mycall', 'W9SSJ', '--dxcall', 'K7ABC', '--dial', '7100000',
        '--outdir', str(tmp_path / 'out'), '--message', 'TEST DE W9SSJ ' * 20,
        '--p1-grant-only', *flags])
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        onair.main()
    return log.getvalue(), air


def recalled(air):
    """The last entry's index in `air`, and the re-call's."""
    entries = [i for i, e in enumerate(air) if e[0] == 'tx' and 'ENTRY' in e[1]]
    return entries[-1], next(i for i, e in enumerate(air) if i > entries[-1]
                             and e[0] == 'tx' and e[1].startswith('connect->'))


@pytest.mark.parametrize('flags, delay, said', [
    ((), 120, ' in 120 s (default)'),
    (('--p1-recall-after', 'spec'), 41 * spec.CYCLE_SHORT_S,
     ' in 51.2 s (spec: first grant + 41 cycles)'),
    (('--p1-recall-after', '72.5'), 72.5, ' in 72.5 s'),
])
def test_a_session_recalls_once_after_the_wait_without_the_announcement(
        tmp_path, monkeypatch, flags, delay, said):
    due = (FIRST + delay) * FS
    log, air = flown(tmp_path, monkeypatch, *flags, recalled=-(-round(due) // SLOT_N))
    assert float(GRANT.search(log)[1]) == FIRST
    assert log.count(RECALL) == 1 and log.count(RECALL + said + '\n') == 1, log
    last, recall = recalled(air)
    # Nothing keyed between the last entry and the call, and the call is the
    # first boundary past the wait.
    assert [e for e in air[last + 1:recall] if e[0] == 'tx'] == []
    assert due <= air[recall][2] < due + SLOT_N, air[recall]
    later = [e for e in air[recall:] if e[0] == 'tx']
    assert any(e[1].startswith('P1 pkt') for e in later), later
    assert not any('ENTRY' in e[1] for e in later)
    bits = [e[1] for e in air[recall:] if e[0] == 'render']
    assert bits and set(bits) == {0}, bits
    assert 'bits 4-5 set' not in log.split(RECALL, 1)[1]


@pytest.mark.parametrize('after', ['5', '0'])
def test_a_wait_spent_before_the_close_recalls_right_after_it(tmp_path, monkeypatch, after):
    log, air = flown(tmp_path, monkeypatch, '--p1-recall-after', after)
    assert log.count(f'{RECALL} in {after} s\n') == 1, log
    last, recall = recalled(air)
    assert [e for e in air[last + 1:recall] if e[0] == 'tx'] == []
    # The 15th grant closes the link a cycle after the last entry; the call
    # keys on the next boundary that can still take it.
    assert air[last][2] < air[recall][2] <= air[last][2] + 3 * SLOT_N, (air[last], air[recall])


def test_no_p1_recall_keeps_one_call(tmp_path, monkeypatch):
    log, air = flown(tmp_path, monkeypatch, '--no-p1-recall')
    assert RECALL not in log
    assert 'entry retry budget exhausted' in log
    entries = [i for i, e in enumerate(air) if e[0] == 'tx' and 'ENTRY' in e[1]]
    assert not any(e[0] == 'tx' and e[1].startswith('connect->')
                   for e in air[entries[-1]:])
