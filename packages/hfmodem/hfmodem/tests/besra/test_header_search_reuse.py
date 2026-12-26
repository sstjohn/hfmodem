# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Overlapping windows search each stretch of audio once and report the same frames."""
from pathlib import Path

import numpy as np
import pytest

from hfmodem.besra.phy import demodulator
from hfmodem.besra.phy.modulator import render_frame
from hfmodem.besra.radio import RollingDecoder
from hfmodem.core.resample import to_card
from hfmodem.core.wav import read_pcm

FIXTURES = Path(__file__).with_name('fixtures')


class Forgetful(dict):
    def __setitem__(self, *_):
        pass


class Unaided(demodulator.Demodulator):
    """The same search, made afresh in every window."""

    def decode(self, samples, at=None):
        self._barren = {}
        return super().decode(samples, at)

    def __setattr__(self, name, value):
        super().__setattr__(name, Forgetful() if name == '_barren' else value)


def received(kind, audio, monkeypatch, block):
    estimates = 0
    estimate = demodulator.detect.estimate_leader_cfo

    def counted(samples):
        nonlocal estimates
        estimates += 1
        return estimate(samples)
    frames = []
    with monkeypatch.context() as patch:
        patch.setattr(demodulator.detect, 'estimate_leader_cfo', counted)
        receiver = RollingDecoder(kind(), None, on_observed=lambda pos, f: frames.append(
            (pos, f.type, f.session_id, f.ok, f.header_only, f.payload)))
        for start in range(0, len(audio), block):
            receiver.push(audio[start:start + block])
            receiver.pump()
        receiver.flush()
    return frames, receiver.funnel, estimates


def same_frames_for_less(audio, monkeypatch, block=4800):
    reused, counts, fewer = received(demodulator.Demodulator, audio, monkeypatch, block)
    afresh, every, more = received(Unaided, audio, monkeypatch, block)
    assert reused == afresh
    assert (counts.good_frame_types, counts.failed_frame_types) == (every.good_frame_types, every.failed_frame_types)
    assert fewer <= more
    return reused, fewer, more


@pytest.mark.parametrize('block', [4800, 4801])
def test_a_frame_in_noise_is_read_the_same(monkeypatch, block):
    rng = np.random.default_rng(5)
    frame = to_card(render_frame(0x4A, payload=b'reuse', session_id=0x51), 12000).astype(np.float64)
    frame *= 32768                      # int16 scale, as the noise is
    audio = rng.normal(0, 400, 8 * 48000 + len(frame))
    audio[5 * 48000:5 * 48000 + len(frame)] += frame
    frames, fewer, more = same_frames_for_less(audio.astype('<i2'), monkeypatch, block)
    assert b'reuse' in [f[-1] for f in frames if f[3]]
    if block == 4800:
        assert fewer < more


def test_noise_is_searched_once(monkeypatch):
    audio = np.random.default_rng(5).normal(0, 400, 12 * 48000)
    frames, fewer, more = same_frames_for_less(audio.astype('<i2'), monkeypatch)
    assert not frames and fewer < .6 * more


@pytest.mark.parametrize('name', ['offair_ke8lva_greeting.wav', 'offair_ke8lva_unread_acks.flac',
                                  'offair_w6ids_1216_greeting.flac', 'offair_w6ids_1216_break.flac'])
def test_a_recording_gives_the_same_frames(monkeypatch, name):
    if not (FIXTURES / name).exists():
        pytest.skip(f'{name} is not in this tree')
    params, pcm = read_pcm(FIXTURES / name)
    audio = np.frombuffer(pcm, '<i2')
    if params.framerate != 48000:
        audio = to_card(audio, params.framerate)
    same_frames_for_less(audio[:20 * 48000], monkeypatch)


@pytest.mark.parametrize('hz', (1420, 1430, 1450, 1460, 1480))
def test_a_stepping_carrier_is_not_read_as_data_at_every_offset(hz):
    """Eight tones 6.25 Hz apart, 160 ms each, spell a data header at any offset."""
    tones = np.repeat(np.random.default_rng(hz).integers(0, 8, 60), 1920)[:75000]
    audio = 3000 * np.sin(np.cumsum(2 * np.pi * (hz + 6.25 * tones) / 12000))
    audio += np.random.default_rng(0).normal(0, 600, len(audio))
    receiver = demodulator.Demodulator()
    assert not [frame for frame in receiver.decode(audio) if frame.ok]
    assert receiver._bodies < 60
