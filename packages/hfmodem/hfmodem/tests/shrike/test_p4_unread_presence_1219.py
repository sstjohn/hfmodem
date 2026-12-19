# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Rows 34/42: a heard but unreadable long is a copy; silence is not.

k0078b 1606.288-1642.538: the V27 station repeated its word 30 times while
the granted sender keyed nothing (its slots despread at the noise floor), so
a due packet with nothing heard keeps the word. K4MSU-80 12-19 04:46Z: the
gateway keyed c2 on every cycle from 137.258 s, unread until 193.507 s.
"""
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.shrike import p4oracle, p4receiver, p4robustlongtx
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.shrike.test_p4_downfix_1218 import answer, irs, n, packet
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame

C1 = b'aining with K4MSU (EM56UO)\r'  # c1 0x61's head; ack_frame cuts 40-byte fields
# Full-support SF16 coherence of each unread slot, and whether the reader's
# partial head registered a provisional long there, as the 04:46Z log shows.
SLOTS = ((137.258, .218, True), (141.008, .196, False), (144.758, .199, False),
         (148.508, .121, False), (152.258, .099, False), (156.008, .160, False),
         (159.758, .300, True), (163.508, .233, True), (167.258, .193, True))


def k4msu_0446(knee):
    turn, _ = irs('T27')
    taken = ack_frame(n(133.508), C1, 0x61, Kind.LONG).observation.frame
    assert answer(turn, packet(133.508, sf8=False, frame=taken)).word == 'X27'
    words = {}
    for at, coherence, head in SLOTS:
        if coherence >= knee:
            obs = replace(packet(at, sf8=False), coherence=coherence)
        elif head:
            obs = replace(packet(at, sf8=False), placed=False, extent_s=None, duration_s=.85)
        else:
            continue
        words[at] = answer(turn, obs)
    return turn, words


def test_k4msu_0446_second_heard_copy_is_refused_by_141():
    turn, words = k4msu_0446(p4receiver.LONG_PRESENCE_KNEE)
    assert words[137.258].word == 'X27'
    refusal = words[141.008]
    assert refusal.word == 'Z27' and refusal.purpose == 'refuse-form'
    assert refusal.stream_sample == n(141.008+3.425)
    assert (refusal.ack_identity, refusal.current_slot_accepted) == (None, False)
    # Row 34: later slots repeat the register, now Z27.
    assert {words[at].word for at in words if at > 141.008} == {'Z27'}
    assert b''.join(turn.delivered) == C1


def test_k4msu_0446_head_knee_reproduces_the_session_that_never_refused():
    _, words = k4msu_0446(p4oracle.ROBUST_FRACTION_KNEE)
    assert [at for at in words] == [137.258, 159.758, 163.508, 167.258]
    assert {proposal.word for proposal in words.values()} == {'X27'}


def reader(monkeypatch):
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.expected = True
    rx.enable_hold()
    monkeypatch.setattr(rx, '_advance_long', lambda entry: None)
    return rx


def read(rx, at, signal, rng):
    window = signal + rng.normal(0, np.std(WAVE)*10**(18/20), signal.size)
    rx.clock = Clock(Expect.PACKET, n(at), .33, 3.75, 0.)
    return rx._packet(window, n(at)-n(.5), long_fallback=True)


WAVE = p4robustlongtx.robust_long(b' K4MSU >\r', 0x02, 3, fs=FS)


def test_unreadable_sl3_copies_at_session_coherence_draw_z27(monkeypatch):
    rx, rng = reader(monkeypatch), np.random.default_rng(1219)
    turn, _ = irs('X27')
    words = []
    for at in (10., 13.75):
        obs = read(rx, at, np.r_[np.zeros(n(.5)), WAVE, np.zeros(n(.5))], rng)
        assert obs is not None and obs.kind == Kind.LONG and obs.frame is None and obs.placed
        assert .15 < obs.coherence < .25
        words.append(answer(turn, obs).word)
    assert words == ['X27', 'Z27']


def test_noise_on_the_raster_registers_no_copy(monkeypatch):
    rx, rng = reader(monkeypatch), np.random.default_rng(1219)
    silence = np.zeros(n(.5)+len(WAVE)+n(.5))
    assert [read(rx, at, silence, rng) for at in (10., 13.75)] == [None, None]
    decodes = [e['coherence'] for e in rx.live_events if e['event'] == 'long decode']
    assert decodes and max(decodes) < p4receiver.LONG_PRESENCE_KNEE
