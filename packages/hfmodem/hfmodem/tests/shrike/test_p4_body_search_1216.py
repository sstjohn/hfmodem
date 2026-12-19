# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Body timing search shares only immutable work inside its own input extent."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import p4breakin, p4oracle, p4rx


@pytest.mark.parametrize('name', ['ve3kpg-audio', 'kb5lzk-audio'])
def test_recorded_search_matches_independent_offsets(name, monkeypatch):
    fs, pcm = wavfile.read(Path(__file__).with_name('fixtures') / 'p4-breakin' / f'{name}.wav')
    audio = pcm.astype(float) / 32768
    head, = p4oracle.word_scan(audio, fs)
    z = p4rx.audio_to_baseband(audio, fs)
    original = z.copy()
    nominal = round(head.stream_sample * 28800 / fs) + 432 * 16
    expected = None
    for offset in range(-48, 49, 2):
        llr = p4breakin.body_scores(z, first_training_start=int(nominal + offset),
                                    frequency_offset=head.cfo_hz)
        if llr is not None:
            q = float(np.mean(abs(llr)))
            if expected is None or q > expected[1]:
                expected = offset, q, llr
    calls = []
    matched = p4rx.matched_filter

    def counted(values):
        calls.append(len(values))
        return matched(values)

    monkeypatch.setattr(p4rx, 'matched_filter', counted)
    actual = p4breakin.search_scores(z, nominal, head.cfo_hz)
    assert len(calls) == 1
    assert actual[0] == expected[0]
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual[2], expected[2], atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(z, original)
    assert p4breakin.search_scores(z[:100], nominal, head.cfo_hz) is None
    again = p4breakin.search_scores(z, nominal, head.cfo_hz + .5)
    independent = p4breakin.body_scores(z, first_training_start=int(nominal + again[0]),
                                       frequency_offset=head.cfo_hz + .5)
    np.testing.assert_allclose(again[2], independent, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('signal', [np.ones(30000), object()])
def test_expired_search_does_no_preparation(monkeypatch, signal):
    def forbidden(*args):
        pytest.fail('expired search prepared signal')

    monkeypatch.setattr(p4rx, 'matched_filter', forbidden)
    assert p4breakin.search_scores(signal, 0, 0., deadline=0.) is None
