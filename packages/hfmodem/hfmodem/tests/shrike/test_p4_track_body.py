# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Placed normal LONGs through fading and local interference."""
import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p4long, p4longdecode, p4longrates, p4longtx, p4rx, p4short, p4track
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input

FS, LEAD = 48000, 4800
START = LEAD * 28800 // FS + p4short.GEOM


def heard(payload, turn_hz, snr_db, seed):
    """Matched audio; the later path is 2 ms behind, SNR is per chip."""
    audio = p4longtx.long_packet(payload, 0x60, FS, speedlevel=5)
    z = p4rx.audio_to_baseband(np.pad(audio, (LEAD, 4800)), FS)
    later = np.r_[np.zeros(58), z[:-58]] * np.exp(2j * np.pi * turn_hz * np.arange(len(z)) / 28800)
    z = (z + later) / np.sqrt(2)
    matched = p4rx.matched_filter(z)
    body = matched[START + 128:START + 128 + 16 * p4long.LAYOUT.total_symbols:16]
    rng = np.random.default_rng(seed)
    hiss = p4rx.matched_filter(rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))
    scale = np.sqrt(np.mean(abs(body)**2) / np.mean(abs(hiss)**2) / 10**(snr_db / 10))
    return matched + scale * hiss


@pytest.mark.parametrize('turn_hz', [0., .3, 1.])
def test_a_body_is_read_while_its_paths_turn(turn_hz):
    for seed in range(3):
        payload = np.random.default_rng(seed).bytes(203)
        read = p4track.body(heard(payload, turn_hz, 2., seed), START)
        members = p4longrates.level_members(*read, (5,))
        frame = p4longdecode.LongSearch(tuple(members), policy='live').advance().frame
        assert frame is not None and frame.data == payload


def test_an_unfinished_or_silent_body_is_not_read():
    matched = heard(bytes(203), 0., 30., 1)
    assert p4track.body(matched[:START + 16 * p4long.LAYOUT.total_symbols], START) is None
    assert p4track.body(np.zeros(len(matched), complex), START) is None


def test_noise_over_last_eight_trainings():
    rng = np.random.default_rng(47)
    payload = rng.bytes(203)
    matched = heard(payload, .3, 2., 47)
    burst = p4rx.matched_filter(rng.normal(size=len(matched)) + 1j * rng.normal(size=len(matched)))
    burst = burst[:len(matched)]
    first = START + p4rx.MATCHED_DELAY
    boundary = first + 16 * (17 * 239 - 103)
    ratio = np.mean(abs(matched[first:boundary])**2) / np.mean(abs(burst)**2)
    matched[boundary:] += 6 * np.sqrt(ratio) * burst[boundary:]
    matched.flags.writeable = False
    symbols, noise = p4track.body(matched, START)
    # The equalizer windows at the transition contain samples from both sides.
    mid = 16 * 207 + 104
    np.testing.assert_allclose(symbols[mid - 1:mid + 2],
                               [-.41172663 + .05137882j, .38750251 - .03731125j,
                                1.58476643 - .08893720j], atol=1e-6, rtol=1e-6)
    assert np.median(noise[:16 * 207]) == pytest.approx(4.43348455, abs=1e-6)


def test_ordinary_fade_is_identical_to_unit_gains(monkeypatch):
    matched = heard(bytes(203), .3, 2., 47)
    actual = p4track.body(matched, START)
    monkeypatch.setattr(p4track, '_training_gains', lambda residual: np.ones(len(residual)))
    expected = p4track.body(matched, START)
    for result, unity in zip(actual, expected):
        np.testing.assert_array_equal(result, unity)


def test_k4msu_repeat_reads_alone():
    # Fix the placement independently of header acquisition and repeat history.
    capture = require_one_input(OPERATOR_DATA / 'captures', 'onair-20261128T165528*')
    onset, start, hz = 1848409, 5428, 5.562141
    path = require_one_input(capture, 'stream*.flac')
    audio = wav.read(path, FS, start=onset - LEAD, stop=onset + round(3.30 * FS))
    z = p4rx.audio_to_baseband(audio, FS)
    matched = p4rx.matched_filter(z * np.exp(-2j * np.pi * hz * np.arange(len(z)) / p4rx.SAMPLE_RATE))
    members = p4longrates.level_members(*p4track.body(matched, start), (5,))
    frame = p4longdecode.LongSearch(members, policy='live').advance().frame
    assert frame is not None and (frame.status.byte, frame.crc) == (0x02, 0x841c)
