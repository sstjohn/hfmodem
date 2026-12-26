# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""KJ5XF's longpath PACTOR-4 contact with N1ZZZ, heard from either end.

14120 kHz, 2026-12-03 18:22:29Z, K9DXI Kiwi segment 4. The station being played
is silenced and its keys noted where it keyed them; the other must then be read
in the slot the receiver waits on. No recording holds a long or chirp keyed by a
caller, so the called station's answer to one is checked only as the rule.
"""

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from hfmodem.shrike.p4observation import Kind, P4Timing
from hfmodem.shrike.p4receiver import Emission, P4Receiver, Role
from hfmodem.tests.evidence import OPERATOR_DATA, require_input

FS = 48000
RATE = 11998.922348
TAPE = OPERATOR_DATA / 'working/safecomlink/survey-1203-14120-k9dxi/14120/seg-00004.wav'
CALLER, CALLED = 'KJ5XF', 'N1ZZZ'
W, S, N, C, B = Kind.WORD, Kind.SHORT, Kind.NORMAL, Kind.CHIRP, Kind.BODY
LENGTH_S = {W: .240, S: .760, N: .803, C: 3.3075, B: .800}

#: Who keyed, onset (s into the segment), what, and its word, value or status.
BURSTS = [
    (CALLER, 151.6350, S, 7),
    (CALLED, 152.5655, W, 'Z27'),
    (CALLER, 153.0377, N, 0x13),
    (CALLED, 153.9652, B, 0x10),
    (CALLER, 155.0382, W, 'Z27'),
    (CALLED, 155.3650, S, 53),
    (CALLER, 156.4382, W, 'U27'),
    (CALLED, 156.7700, C, 0x69),
    (CALLER, 160.6389, W, 'X27'),
    (CALLED, 160.9700, C, 0x12),
    (CALLER, 164.8379, W, 'U27'),
    (CALLED, 165.1650, S, 6),
    (CALLER, 166.2384, W, 'X27'),
    (CALLED, 166.5650, S, 5),
    (CALLER, 167.6374, W, 'T27'),
    (CALLED, 167.9650, S, 0),
    (CALLER, 169.0381, B, 0x10),
    (CALLED, 169.9654, B, 0x10),
    (CALLER, 171.0385, W, 'X27'),
    (CALLED, 171.3650, N, 0x11),
    (CALLER, 172.4374, W, 'X27'),
]
T0 = 150.


def timing(us):
    return P4Timing(cycle_s=1.4, calling=us == CALLER)


@pytest.fixture(scope='module')
def tape():
    with require_input(TAPE).open('rb') as stream:
        _, pcm = wavfile.read(stream)
    iq = pcm[round(T0 * RATE):round(174 * RATE)].astype(np.float64) / 32768
    z = iq[:, 0] + 1j * iq[:, 1]
    spectrum, f = np.fft.fft(z), np.fft.fftfreq(z.size, 1 / RATE)
    spectrum[(f < 70) | (f > 3500)] = 0
    audio = resample_poly(2 * np.fft.ifft(spectrum).real, 4, 1)
    # Four times the file's rate is 4.3 Hz short of 48 kHz.
    n = round(audio.size * FS / (4 * RATE))
    return np.interp(np.arange(n) * 4 * RATE / FS, np.arange(audio.size), audio)


def at(seconds):
    return round((seconds - T0) * FS)


@pytest.mark.parametrize('us', [CALLER, CALLED])
def test_each_station_answered_where_the_timing_puts_its_answer(us):
    t = timing(us)
    pairs = [(a, b) for a, b in zip(BURSTS, BURSTS[1:]) if a[0] != us and b[0] == us]
    assert len(pairs) == 10
    for (_, heard, kind, said), (_, keyed, reply, _) in pairs:
        if kind == W:
            continue
        assert keyed - heard == pytest.approx(t.ours(kind), abs=.008), (heard, kind, said)


@pytest.mark.parametrize('cycle_s', [1.25, 1.4])
def test_both_ends_agree_on_every_slot(cycle_s):
    caller, called = P4Timing(cycle_s, True), P4Timing(cycle_s, False)
    for kind in (S, B, N, C, Kind.LONG):
        # The caller's packets stand one period apart, answered from the packet;
        # its answers stand one period apart, whatever the called station keys.
        assert called.ours(kind) == (3.425 if kind in (C, Kind.LONG) else .925)
        assert caller.ours(kind) + .325 == pytest.approx(caller.period(kind))
        assert caller.period(kind) == called.period(kind)
    if cycle_s == 1.25:
        assert all(caller.ours(k) == called.ours(k) and caller.theirs(k) == called.theirs(k)
                   for k in (S, B, N, C, Kind.LONG))


@pytest.mark.parametrize('us', [CALLER, CALLED])
def test_the_receiver_waits_where_the_other_station_keys(tape, us):
    audio = tape.copy()
    for who, onset, kind, _ in BURSTS:
        if who == us:
            audio[at(onset - .02):at(onset + LENGTH_S[kind] + .02)] = 0
    rx = P4Receiver(FS, admitted=True, cfo_hz=4., chirp=True, breakin=True, timing=timing(us))
    rx.enable_hold()
    read = 0
    for i, (who, onset, kind, said) in enumerate(BURSTS):
        if who == us:
            role = Role.IRS if kind == W else Role.ISS
            heard = BURSTS[i - 1] if i else None
            rx.note_emission(Emission(
                kind, role, at(onset), LENGTH_S[kind], packet_reply=kind == B,
                current_slot=at(heard[1]) if heard and heard[2] != W else None,
                word=said if kind == W else 'Y27' if kind == B else None))
            continue
        if rx.clock is None:
            opening = rx.read_opening(audio[at(onset-.15):at(onset+.82)], at(onset-.15), at(onset))
            assert opening is not None and opening.observation.value == said
            continue
        assert abs(rx.clock.next_due - at(onset)) <= round(.035 * FS), (onset, kind, said)
        lo, hi = at(onset) - round(.15 * FS), at(onset + LENGTH_S[kind] + .06)
        rx.read_window(audio[lo:hi], lo, whole=True)
        rx.refine()
        found = [o for o in rx.observations
                 if abs(o.stream_sample - at(onset)) <= FS // 100 and not o.provisional]
        assert found and not any(o.unexpected for o in found), (onset, kind, said)
        last = found[-1]
        assert said in (last.word, last.value, last.frame and last.frame.status.byte), (onset, said)
        read += 1
    assert read == 10
