# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Speech to spectrogram and back, and the WAV command around the nets."""
import json

import numpy as np
from scipy.io import wavfile

from hfmodem.caracara import __main__ as command
from hfmodem.caracara import speech
from hfmodem.caracara.receiver import Heard


def buzz(seconds=1.):
    t = np.arange(int(speech.RATE * seconds)) / speech.RATE
    return .1 * sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 20)) * (1 + np.sin(2 * np.pi * 3 * t))


def test_a_tone_lands_in_its_band():
    t = np.arange(speech.RATE) / speech.RATE
    rows = speech.spectrum(np.sin(2 * np.pi * 1000 * t))
    centre = np.argmax(speech.mel_bands()[:, 25])
    assert rows.shape == (100, speech.MELS) and np.all(rows[10:90].argmax(1) == centre)


def test_sound_keeps_the_spectrogram():
    rows = speech.spectrum(buzz())
    again = speech.spectrum(speech.sound(rows))
    loud = rows > rows.max() - 4
    assert np.abs(again - rows)[loud].mean() < .15


def test_the_sender_sees_whole_frames():
    assert speech.frames(buzz(1.03)).shape == (25, speech.ROW)
    assert speech.frames(np.zeros(100)).shape == (0, speech.ROW)


def test_the_sender_hears_band_shape_pitch_and_voicing():
    rows = speech.frames(buzz())[2:-2].reshape(-1, 20)
    assert np.abs(rows[:, 18] - np.log2(500 / 120)).max() < .03 and np.median(rows[:, 19]) > .35
    hiss = np.random.default_rng(0).normal(size=16000) * .01
    rows = speech.frames(hiss).reshape(-1, 20)
    assert np.median(rows[:, 19]) < .25
    louder = speech.frames(10 * hiss).reshape(-1, 20) - rows
    assert np.allclose(louder[:, 0], 2 * np.sqrt(18), atol=.05) and np.abs(louder[:, 1:18]).max() < .05


def test_the_receive_command_writes_speech_and_events(tmp_path, monkeypatch, capsys):
    rows = speech.spectrum(buzz())
    heard = Heard(.5, 1.5, 3., True, 12., 'W9SSJ', np.zeros((100, 20)), rows)
    monkeypatch.setattr(command, 'load', dict)
    monkeypatch.setattr(command.checks, 'code', lambda nets: None)
    monkeypatch.setattr(command, 'Receiver', lambda *nets: type('R', (), {'hear': lambda self, x: [heard]})())
    wavfile.write(tmp_path / 'in.wav', 8000, np.zeros(16000, np.int16))
    assert command.main(['rx', str(tmp_path / 'in.wav'), str(tmp_path / 'out.wav'), '--weights', '',
                         '--events', str(tmp_path / 'e.json')]) == 0
    rate, out = wavfile.read(tmp_path / 'out.wav')
    assert rate == 16000 and len(out) == 32000 and not out[:7900].any() and np.abs(out).max() > 20000
    assert json.loads((tmp_path / 'e.json').read_text()) == {
        'sync': [{'at_s': .5, 'in_sync': True}, {'at_s': 1.5, 'in_sync': False}], 'text': [{'at_s': 1.5, 'text': 'W9SSJ'}]}
    assert 'W9SSJ' in capsys.readouterr().out


def test_a_missing_file_is_named(tmp_path, capsys):
    assert command.main(['rx', str(tmp_path / 'none.wav'), 'x.wav', '--weights', 'w.npz']) == 2
    assert 'none.wav' in capsys.readouterr().err
