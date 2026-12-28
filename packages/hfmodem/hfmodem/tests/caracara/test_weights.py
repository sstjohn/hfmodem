# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Where the trained nets are looked for, and one file of them at work."""
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.caracara import __main__, weights
from hfmodem.core import paths


def test_named_nets_come_before_the_installed_ones(monkeypatch, tmp_path):
    import hfcaracara
    assert weights.place() == hfcaracara.path() and weights.place('/a/b.npz').as_posix() == '/a/b.npz'
    np.savez(tmp_path / 'mine.npz', a=np.arange(3))
    assert weights.load(weights.place(str(tmp_path / 'mine.npz')))['a'].tolist() == [0, 1, 2]


def test_missing_nets_are_told_in_a_sentence_with_the_command(monkeypatch):
    with pytest.raises(FileNotFoundError, match=r"none at /a/b\.npz: .* pip install 'hfmodem\[caracara\]'$"):
        weights.load(weights.place('/a/b.npz'))
    monkeypatch.setitem(sys.modules, 'hfcaracara', None)
    assert weights.place() is None
    with pytest.raises(FileNotFoundError, match=r"not installed: run pip install 'hfmodem\[caracara\]'$"):
        weights.load(weights.place())


def test_speech_and_a_call_sign_go_through_wav_files(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(paths, 'cache_dir', lambda: tmp_path)
    t = np.arange(8 * 16000) / 16000
    voice = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 20)) * (np.sin(5 * t) > -.5)
    wavfile.write(tmp_path / 'said.wav', 16000, (voice * 3000).astype(np.int16))
    said, sent, heard = (str(tmp_path / f'{name}.wav') for name in ('said', 'sent', 'heard'))
    assert __main__.main(['tx', said, sent, '--callsign', 'W9SSJ']) == 0
    assert __main__.main(['rx', sent, heard]) == 0
    assert capsys.readouterr().out.strip().endswith('W9SSJ')
    assert wavfile.read(heard)[1].any()
