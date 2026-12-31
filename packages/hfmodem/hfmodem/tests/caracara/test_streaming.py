# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stream the same speech as a draft, across arbitrary capture boundaries."""
import numpy as np
import pytest

from hfmodem.caracara import speech
from hfmodem.contact.audio import RATE
from hfmodem.contact.digital_voice import DigitalEar, MODES
from hfmodem.contact.streaming import Level
from hfmodem.contact.waveforms import select_waveform
from hfmodem.core.config import Voice
from .test_digital_voice import listen, pace_nets as pace_nets, said


def test_analysis_keeps_pitch_history_and_centred_windows():
    x = np.random.default_rng(0).normal(size=40 * 640)
    analysis = speech.Analysis()
    rows = [analysis.take(x[i:], 4, mel=True) for i in range(0, len(x), 640)]
    features, spectrum = map(np.concatenate, zip(*rows))
    np.testing.assert_allclose(features.reshape(-1, speech.ROW), speech.frames(x), atol=1e-5)
    np.testing.assert_allclose(spectrum, speech.spectrum(x), atol=1e-5)


@pytest.mark.parametrize('name', [*MODES, 'voice'])
def test_stream_against_whole_over(name, pace_nets, monkeypatch):
    monkeypatch.setattr("hfmodem.caracara.weights.pace_path", lambda: pace_nets)
    wave = select_waveform(name)
    options = dict(callsign='W9SSJ', grid='EN63bb')
    if name in MODES:
        wave.open_nets(Voice())
    x = said(8)[:-103].astype(np.float32)
    x *= .1 / x.std()
    x[16000:24000] = 0
    x *= .1 / x.std()
    draft = wave.condition(x, speech.RATE, .3, **(options if name in MODES else {}))
    tx = wave.transmitter(.3, compression='soft', **options)
    blocks = [tx.push(x[i:i + 497]) for i in range(0, len(x), 497)]
    assert sum(map(len, blocks)) > 7 * RATE
    y = np.concatenate([*blocks, tx.finish()])
    assert y.shape == draft.shape and y.dtype == np.float32
    assert abs(y).max() == pytest.approx(.3, abs=1e-5)
    assert np.corrcoef(y, draft)[0, 1] > .99
    if name in MODES:
        [over] = listen(DigitalEar({name: wave}, 240), np.pad(y, (0, 3 * RATE)), {name})
        assert over.signal['text'] == 'W9SSJ' and over.signal['ended']
        assert len(over.spectrum) > 700
        if name in ('norav2', 'pacev1'):
            assert over.signal['grid'] == 'EN63'


def test_gain_moves_slowly_and_holds_in_pauses():
    level = Level()
    for _ in range(100):
        old = level.gain
        level.apply(np.full(320, .02))
        assert old < level.gain < old + .06
    assert 3 < level.gain < 5
    before = level.gain
    for _ in range(100):
        level.apply(np.full(320, .001))
    assert level.gain == before


@pytest.mark.parametrize('name', ['norav2', 'pacev1'])
def test_same_reverse_context_across_capture_sizes(name, pace_nets, monkeypatch):
    monkeypatch.setattr("hfmodem.caracara.weights.pace_path", lambda: pace_nets)
    wave = select_waveform(name)
    wave.open_nets(Voice())
    x = said(3)[:-90] * .08
    x[10000:21000] = 0
    def send(step):
        tx = wave.transmitter(.4, callsign='W9SSJ', grid='EN63', compression='soft')
        parts = [tx.encode(x[i:i + step], False) for i in range(0, len(x), step)]
        return np.concatenate([*parts, tx.encode([], True)])
    np.testing.assert_allclose(send(320), send(7703), atol=2e-5)


@pytest.mark.parametrize('compression', ['off', 'soft', 'medium', 'strong'])
def test_ssb_peak_and_tail(compression):
    tx = select_waveform('voice').transmitter(.35, callsign='W9SSJ', grid='', compression=compression)
    x = said(1)[:-17] * .3
    out = np.concatenate([*[tx.push(x[i:i + 320]) for i in range(0, len(x), 320)], tx.finish()])
    assert len(out) == 3 * len(x)
    assert 0 < np.max(abs(out)) <= .350001
    assert np.allclose(out[[0, -1]], 0., atol=1e-6)
