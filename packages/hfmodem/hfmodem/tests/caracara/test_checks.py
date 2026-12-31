# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The text channel's checks, from the overs that ship with the modem."""
import numpy as np
import pytest

from hfmodem.caracara import checks, text, weights
from hfmodem.caracara.receiver import Receiver
from hfmodem.contact import digital_voice
from hfmodem.core import paths
from hfmodem.core.config import Voice
from hfmodem.core.recordings import flac

from .test_digital_voice import pace_nets as pace_nets
from .test_text import CODE, ROWS

MESSAGES = ['GOOD/MORNING/FROM/THE/QUIET/HILL', '0123456789ABCDEFGHIJKLMNOPQRSTUV', 'K5TMH/W9SSJ/VE3JQN/K8RVX/599/73',
            'PELICANS/AND/OWLS/AND/ONE/BEETLE', 'ZYXWVUTSRQPONMLKJIHGFEDCBA987654', '8/TINY/CLOUDS/OVER/2/BIG/ROCKS/9']


def coded(message):
    return text.encode(message, CODE).reshape(-1, text.BLOCK)[:, text._ORDER]


def test_the_checks_follow_from_what_was_sent():
    assert checks._solve(np.concatenate([coded(m) for m in MESSAGES])) == ROWS
    with pytest.raises(ValueError, match='do not determine check'):
        checks._solve(coded(MESSAGES[0]))


@pytest.mark.parametrize('skip', [0, 7, 400])
def test_an_over_shows_where_its_blocks_begin(skip, monkeypatch):
    sent = 5 - 10. * np.resize(text.encode(MESSAGES[0], CODE), 1000)[skip:skip + 460]
    monkeypatch.setattr(checks, 'flac', lambda data: (8000, np.zeros(1)))

    class Heard:
        text_bits = staticmethod(lambda samples: [sent])

    blocks = checks._blocks(Heard, b'')
    assert {bytes(b) for b in blocks} == {bytes(b) for b in coded(MESSAGES[0])}
    Heard.text_bits = staticmethod(lambda samples: [sent[:440]])
    with pytest.raises(ValueError, match='cannot be read'):
        checks._blocks(Heard, b'')


def test_a_damaged_recording_is_named(tmp_path, monkeypatch):
    data = bytearray((checks.RECORDINGS / 'walking.flac').read_bytes())
    data[len(data) // 2] ^= 1
    (tmp_path / 'walking.flac').write_bytes(data)
    monkeypatch.setattr(checks, 'RECORDINGS', tmp_path)
    monkeypatch.setattr(paths, 'cache_dir', lambda: tmp_path)
    with pytest.raises(ValueError, match='walking.flac: damaged FLAC samples'):
        checks.load({})


def test_the_shipped_overs_give_the_checks_and_say_something(tmp_path, monkeypatch):
    nets = weights.load(weights.place())
    monkeypatch.setattr(paths, 'cache_dir', lambda: tmp_path)
    rows = checks.load(nets)
    monkeypatch.setattr(checks, 'RECORDINGS', tmp_path / 'nothing')
    assert checks.load(nets) == rows            # kept from the first time
    receiver = Receiver(nets, checks.code(nets))
    [heard] = receiver.hear(flac((checks.Path(checks.__file__).with_name('assets') / 'walking.flac').read_bytes())[1] / 128.)
    assert heard.text == 'CARACARA/WALKS/WHERE/OTHERS/FLY'


def test_without_the_checks_a_station_goes_by_the_speech(monkeypatch, tmp_path, pace_nets):
    def damaged(nets):
        raise ValueError('walking.flac: damaged FLAC samples')

    monkeypatch.setattr(checks, 'load', damaged)
    monkeypatch.setattr(digital_voice, 'load', lambda path: {})
    monkeypatch.setattr('hfmodem.macagua.speech.Speech', lambda *_: None)
    monkeypatch.setattr(weights, 'pace_path', lambda: pace_nets)
    waveform = digital_voice.RadeV2Waveform()
    waveform.open_modem(Voice(), tmp_path)
    assert waveform.notice == 'walking.flac: damaged FLAC samples. Call signs come from the speech alone.'
    assert waveform.sender._code is waveform.receiver._code is None
