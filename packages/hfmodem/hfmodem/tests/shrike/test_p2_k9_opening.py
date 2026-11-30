# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stock's fieldless k9..k0 opening, pinned to the K4MCK recording."""
from pathlib import Path

import numpy as np
import pytest

from hfmodem.shrike import p3acquire, pactor2, session

FS = 48000
LANES = (
    "31003210020202321120132000000120022002123122323031133001203322012213213332211201",
    "20001223000202213023023132033011331100031313100132210321300131013113011331332312",
)


def _quadrants(steps):
    return np.rint((np.degrees(steps) % 360 - 45) / 90).astype(int) % 4


def _walks(monkeypatch):
    captured = []

    def render(walks, tones, fs, leads):
        captured.extend(walks)
        return np.zeros(0)

    with monkeypatch.context() as patch:
        patch.setattr(pactor2, '_render', render)
        pactor2.k9_opening()
    return captured


def _phasors(audio, reference, tone, count, fs=FS):
    pulse = pactor2.tx_pulse(fs)
    half = len(pulse) // 2
    clock = np.arange(-half, half + 1)
    period = round(fs / 100)
    return np.array([
        np.sum(audio[at - half:at + half + 1] * pulse
               * np.exp(-2j * np.pi * tone * (at + clock) / fs))
        for at in reference + np.arange(count) * period
    ])


def test_countdown_steps(monkeypatch):
    walks = _walks(monkeypatch)
    assert len(walks) == 2
    for lane, steps in enumerate(walks):
        assert len(steps) == 81
        expected = np.concatenate([pactor2.marker_steps(k)[lane]
                                   for k in range(9, -1, -1)])
        np.testing.assert_array_equal(steps[:80], expected)
        assert ''.join(map(str, _quadrants(steps[:80]))) == LANES[lane]
        assert steps[80] == pytest.approx((3, 5)[lane] * np.pi / 4)
    assert pactor2.K9_OPENING_PERIOD_S == 1.25


@pytest.mark.parametrize('swapped', [False, True])
@pytest.mark.parametrize('fs,tones', [(48000, (1400., 1600.)),
                                    (9600, (1700., 1900.))])
def test_rendered_countdown(swapped, fs, tones):
    wave = pactor2.k9_opening(swapped=swapped, tones=tones, fs=fs)
    assert wave.ndim == 1 and np.isfinite(wave).all()
    assert np.max(np.abs(wave)) == pytest.approx(1.)
    expected_size = 82 * round(fs / 100) + len(pactor2.tx_pulse(fs)) - 1 + round(.005 * fs)
    assert len(wave) == expected_size
    pad = round(.1 * fs)
    audio = np.pad(wave, (pad, pad))
    for lane, tone in enumerate(tones[::-1] if swapped else tones):
        ref = pad + pactor2.pulse_lead(fs) + round(lane * .005 * fs)
        z = _phasors(audio, ref, tone, 85, fs)
        q = _quadrants(np.angle(z[1:] * z[:-1].conj()))
        assert ''.join(map(str, q[:80])) == LANES[lane]
        assert q[80] == (1, 2)[lane]
        scale = np.median(np.abs(z[10:70]))
        assert .85 < abs(z[81]) / scale < 1.15
        assert np.max(np.abs(z[82:85])) / scale < .08


def test_k4mck_upper_lane(monkeypatch):
    steps = _walks(monkeypatch)[1]
    path = Path(__file__).parent / 'fixtures/k4mck-0925-kiwi-robust-p3.wav'
    audio = p3acquire.compensate(session.load_wav(str(path), FS)[:round(2.3 * FS)], 82.)
    # Reference fixed by the independent k9cmp measurement, not fitted to the body.
    ref = 60000 + 972 + 240
    z = _phasors(audio, ref, 1600., 84)
    diffs = z[1:] * z[:-1].conj()
    observed = _quadrants(np.angle(diffs[:80]))
    matches = int(np.sum(observed == _quadrants(steps[:80])))
    assert matches >= 72, matches
    old_field = "20001223213330231313010221133302203230102220033022231301022011330222233310220200"
    old = np.array(list(old_field), dtype=int)
    old_body_matches = int(np.sum(observed[8:] == old[8:]))
    assert old_body_matches <= 16, old_body_matches
    residual = diffs[:80] / np.abs(diffs[:80]) * np.exp(-1j * steps[:80])
    rotation = np.angle(residual.sum())
    trailer_error = np.angle(diffs[80] * np.exp(-1j * (steps[80] + rotation)))
    assert abs(np.degrees(trailer_error)) < 20
    scale = np.median(np.abs(z[10:70]))
    assert .6 < abs(z[81]) / scale < 1.1
    assert abs(z[82]) / scale < .25
    assert abs(z[83]) / scale < .15
