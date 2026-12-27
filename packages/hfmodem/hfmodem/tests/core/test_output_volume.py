# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('scalar, db', [(.098, -44), (.178, -37)])
def test_mac_codec(scalar, db):
    from hfmodem.core import volume
    assert volume.codec_db(scalar) == pytest.approx(db, abs=.05)


@pytest.mark.parametrize('pcm, db', [(21, -43), (41, -23)])
def test_alsa_uses_the_selected_cards_db(monkeypatch, pcm, db):
    from hfmodem.core import volume

    def run(command, **kwargs):
        assert command == ['amixer', '-c', '2', 'sget', 'PCM']
        line = f'Playback {pcm} [33%] [{db}.00dB] [on]'
        return SimpleNamespace(stdout=f'Front Left: {line}\nFront Right: {line}\n', returncode=0)
    monkeypatch.setattr(volume.subprocess, 'run', run)
    assert volume.alsa_db('USB AUDIO CODEC (hw:2,0)') == db


@pytest.mark.parametrize('text', ['Playback 21 [33%]', 'Playback 0 [-64dB] [off]',
                                  'Playback 2 [-62dB]\nPlayback 21 [-43dB]'])
def test_alsa_needs_an_unambiguous_audible_level(monkeypatch, text):
    from hfmodem.core import volume
    monkeypatch.setattr(volume.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=text, returncode=0))
    assert volume.alsa_db('hw:2,0') is None


def test_a_muted_output_is_called_muted(monkeypatch):
    from hfmodem.core import coexist, coreaudio, volume
    monkeypatch.setattr(coexist, 'test_run', lambda: False)
    monkeypatch.setattr(volume.sys, 'platform', 'linux')
    text = 'Playback 0 [-64dB] [off]'
    monkeypatch.setattr(volume.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=text, returncode=0))
    assert volume.unread('hw:2,0') == 'Output is muted'
    text = 'Playback 21 [33%]'
    assert volume.unread('hw:2,0') == 'Output volume unreadable'

    def read(device, address, size, value):
        value._obj.value = 1
        return 0, size
    monkeypatch.setattr(volume.sys, 'platform', 'darwin')
    monkeypatch.setattr(coreaudio, 'devices', lambda: [(2, 'Fixture DAC')])
    monkeypatch.setattr(coreaudio, 'streams', lambda device, scope: True)
    monkeypatch.setattr(coreaudio, '_get', read)
    assert coreaudio.output_db('Fixture DAC') is None
    assert volume.unread('Fixture DAC') == 'Output is muted'


@pytest.mark.parametrize('name, raw, db', [('USB AUDIO  CODEC', .178, -37), ('Fixture DAC', -12., -12)])
def test_coreaudio_reads_selected_device_without_writing(monkeypatch, name, raw, db):
    from hfmodem.core import coreaudio
    monkeypatch.setattr(coreaudio, 'devices', lambda: [(1, 'other'), (2, name)])
    monkeypatch.setattr(coreaudio, 'streams', lambda device, scope: scope == coreaudio.SCOPE_OUTPUT)
    def read(device, address, size, value):
        assert device == 2 and address.mScope == coreaudio.SCOPE_OUTPUT
        if address.mSelector == coreaudio._fourcc('mute'):
            return 1, 0
        expected = 'volm' if name.startswith('USB') else 'vold'
        assert address.mSelector == coreaudio._fourcc(expected)
        value._obj.value = raw
        return 0, size
    monkeypatch.setattr(coreaudio, '_get', read)
    assert coreaudio.output_db(name) == pytest.approx(db, abs=.05)
