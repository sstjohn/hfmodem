# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The keyed signal includes crest reduction, cyclic transitions and the final filter."""
import numpy as np
import pytest
from scipy.signal import welch

from hfmodem.besra.burst import discovery, waveform
from hfmodem.besra.burst.formats import BODY, GUARD, SAMPLE_RATE, SYMBOL, format_at
from hfmodem.besra.burst.receiver import BurstReceiver
from hfmodem.core.occupied import BURST_SPREAD_HZ
from .test_burst_frames import a_frame, read, through_air


def spans(frames):
    """Centred -26 dB widths, total outside power and peak-referenced density."""
    hz, density = welch(np.concatenate(frames), SAMPLE_RATE, nperseg=600,
                        nfft=SAMPLE_RATE, detrend=False)
    distance = np.abs(hz - 1500).astype(int)
    inside = np.bincount(distance, density).cumsum() / density.sum()
    limit = 10 ** -2.6
    return (2 * np.searchsorted(inside, 1 - limit),
            2 * distance[density > density.max() * limit].max())


def test_crossfade_preserves_the_fft_window_across_groups():
    audio = np.random.default_rng(2).normal(size=SYMBOL * 8)
    before = audio.copy()
    waveform.crossfade(audio, length=24)
    window = slice(GUARD - 24, GUARD - 24 + BODY)
    np.testing.assert_allclose(audio.reshape(-1, SYMBOL)[:, window],
                               before.reshape(-1, SYMBOL)[:, window], atol=1e-10)
    assert abs(audio[SYMBOL] - before[GUARD]) < .01


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_carrier_skirts_fall_at_every_width(width, monkeypatch):
    def frames():
        rng = np.random.default_rng(14)
        return [a_frame(5, width, 3, session, rng)[1] for session in range(300, 308)]
    after = spans(frames())
    monkeypatch.setattr(waveform, 'transitions', lambda audio, fmt: audio)
    before = spans(frames())
    assert all(a < b for a, b in zip(after, before))
    assert max(after) <= format_at(5, width).emission_hz < 2800


@pytest.mark.parametrize('width', [2000, 2400])
@pytest.mark.parametrize('fid', range(25, 32))
def test_wide_frames_are_confined_and_readable(width, fid):
    rng = np.random.default_rng(14)
    frames = [a_frame(fid, width, 6, session, rng) for session in range(300, 308)]
    assert max(spans([x for _, x in frames])) <= format_at(fid, width).emission_hz < 2800
    raw, samples = frames[0]
    assert len(samples) == format_at(fid, width).samples(6)
    events = read(BurstReceiver(width, 300), through_air(samples, rng, 23, offset=12))
    assert [w.body for what, _, ws in events if what == 'words' for w in ws] == raw


def test_short_offer_skirts():
    rng = np.random.default_rng(17)
    words = [rng.bytes(32) for _ in range(20)]
    def measure(shape):
        return spans([discovery.render(discovery.SPREAD, word, shape=shape) for word in words])
    assert max(measure(True)) <= BURST_SPREAD_HZ < 2800 < min(measure(False))
