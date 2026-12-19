# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from functools import cache
from pathlib import Path
import sys
import wave
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import p4longtx, p4rx, p4short, p4shorttx, p4waveforms, session
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.evidence import CAPTURES, require_input

FS = 48000
S1 = Path('data/evidence/535b89503731555ccc19524b46e05d47029f6ceeeb340797cf0c7669cf2d3054/rx-000.wav')


def read(audio, origin, seconds, cfo):
    rx = P4Receiver(FS, admitted=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, round(seconds*FS), .33, 1.25, cfo)
    captured = {}

    def profiler(frame, event, arg):
        if event == 'return' and frame.f_code is p4short.short_scores.__code__:
            captured.update(frame.f_locals)

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        obs = rx._normal(audio, origin)
    finally:
        sys.setprofile(previous)
    assert obs is not None and obs.frame is not None
    indices = np.arange(-160, 0)
    windows = captured['start']+128+16*(indices[:, None]+np.arange(-5, 6))
    chips = (captured['matched'][windows] @ captured['inverse']) / captured['gain']
    return obs, chips


@cache
def s1():
    with wave.open(str(require_input(S1))) as source:
        assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (FS, 1, 2)
        origin, end = round(88.5*FS), round(89.65*FS)
        source.setpos(origin)
        audio = np.frombuffer(source.readframes(end-origin), '<i2').astype(float)/32768
    return read(audio, origin, 88.680, -4.2)


@cache
def flight(arm, seconds, cfo):
    source = require_input(CAPTURES / f'onair-0929-{arm}/stream.flac')
    audio = session.load_wav(str(source), FS)
    origin = round((seconds-.05)*FS)
    return read(audio[origin:round((seconds+.86)*FS)], origin, seconds, cfo)


def generated_header(frame, header):
    original = np.concatenate
    captured = []

    def concatenate(arrays, *args, **kwargs):
        if len(arrays) == 2 and np.shape(arrays[0]) == (160,):
            captured.append(np.array(arrays[0], copy=True))
        return original(arrays, *args, **kwargs)

    with patch.object(p4shorttx.np, 'concatenate', concatenate):
        audio = p4shorttx.short_packet(frame.data, frame.status.byte, header=header, speedlevel=6)
    assert len(captured) == 1
    return audio, captured[0]


def decisions(chips, template):
    spread = p4shorttx.HEADER_SPREAD.conj()
    heard = (chips.reshape(20, 8)*spread).mean(axis=1)
    expected = (template.reshape(20, 8)*spread).mean(axis=1)
    residual = heard*expected.conj()
    grid = np.array([1, 1j, -1, -1j])
    return abs(residual[:, None]-grid).argmin(axis=1), heard, expected


def test_s1_sl6_header_matches_all_twenty_recorded_symbols():
    # Row 1 / S1 88.680: VA3ZTF's first SL6 short is root 4,
    # status 0x10, CRC 0x1b2f; its training fixes the header's phase.
    obs, chips = s1()
    assert (obs.form, obs.header, len(obs.frame.data), obs.frame.status.byte, obs.frame.crc) == (
        'normal-short/SL6', 'A', 84, 0x10, 0x1b2f)
    audio, template = generated_header(obs.frame, 'A')
    assert len(audio) == 38569
    np.testing.assert_allclose(template, p4longtx.transition_header(4), rtol=0, atol=1e-13)
    picked, heard, expected = decisions(chips, template)
    np.testing.assert_array_equal(picked, np.zeros(20, int))
    assert np.sqrt(np.mean(abs(heard-expected)**2)) == pytest.approx(.293, abs=.015)
    steps = (heard[1:]*heard[:-1].conj()) * (expected[1:]*expected[:-1].conj()).conj()
    assert np.all(abs(np.angle(steps)) < np.pi/4)
    # The neighbouring SL5 first-copy word stays distinct on this SL6 tape.
    assert np.count_nonzero(decisions(chips, p4shorttx.HEADER)[0]) == 10
    key = p4waveforms.cache_key(Kind.NORMAL, payload=obs.frame.data,
                                status=obs.frame.status.byte, level=6)
    np.testing.assert_allclose(p4waveforms.render({}, key, FS), audio, rtol=0, atol=1e-13)


@pytest.mark.parametrize('arm,at,cfo,status,crc', [
    ('1859', 29.746, -4.3, 0, 0x8ce4),
    ('2045', 124.747, 4.3, 1, 0x84f0),
])
def test_stock_sl6_repeats_use_root_nine(arm, at, cfo, status, crc):
    # Row 2 / WS8EOC 09-29 18:59 and K4MSU 20:45: the 84-byte
    # A copy and its +1.250 B copy retain the exact field and counter.
    first, first_chips = flight(arm, at, cfo)
    repeated, chips = flight(arm, at+1.25, cfo)
    assert first.frame == repeated.frame
    assert (len(repeated.frame.data), repeated.frame.status.byte, repeated.frame.crc) == (84, status, crc)
    assert (first.header, repeated.header) == ('A', 'B')
    roots = np.array([p4longtx.transition_header(q) for q in range(19)])
    assert np.argmax(abs(roots.conj() @ first_chips)) == 4
    assert np.argmax(abs(roots.conj() @ chips)) == 9
    _, template = generated_header(repeated.frame, 'B')
    np.testing.assert_allclose(template, roots[9], rtol=0, atol=1e-13)
    assert abs(np.vdot(template, chips))/(np.linalg.norm(template)*np.linalg.norm(chips)) > .7
    assert np.count_nonzero(decisions(chips, template)[0]) == 0
    assert np.count_nonzero(decisions(chips, roots[4])[0]) > 0


@pytest.mark.parametrize('header', ['A', 'B'])
def test_recorded_sl6_field_round_trips_with_its_header(header):
    # S1 88.680 fixes the SL6 field; row 2's 09-29 repeats fix B/root 9.
    frame = s1()[0].frame
    audio, _ = generated_header(frame, header)
    obs, _ = read(np.r_[np.zeros(4800), audio, np.zeros(4800)], FS-4800, 1., 0.)
    assert (obs.frame, obs.header, obs.form) == (frame, header, 'normal-short/SL6')


@pytest.mark.parametrize('header,root', [('A', 5), ('B', 9)])
def test_sl5_templates_retain_the_recorded_phase_walk(header, root):
    # Rows 1/2 / the 158-copy SL5 consensus supports roots 5/9 with
    # the existing phase offsets.
    from hfmodem.tests.shrike.test_p4_normal_header_1208 import RECORDED, coherence
    template = p4shorttx.header_chips(header)
    assert coherence(template, p4longtx.transition_header(root)) > .995
    assert coherence(template, RECORDED[header]) >= .98
    np.testing.assert_allclose(template, p4shorttx.HEADER if header == 'A' else p4shorttx.HEADER_B,
                               rtol=0, atol=1e-13)
