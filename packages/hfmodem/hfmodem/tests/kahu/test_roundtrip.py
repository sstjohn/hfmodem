# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.kahu import draft, ofdm, transmit
from hfmodem.kahu.receiver import Receiver
from hfmodem.kahu.transmit import Burst, seconds, wave


def _frame(size):
    frame = bytearray(size)
    frame[:8] = bytes(range(8))
    frame[-4:] = draft.crc32(frame[:-4]).to_bytes(4, 'little')
    return bytes(frame)


def _user(level):
    return level if level < 5 else level - 3


def _frequency(audio):
    phase = np.unwrap(np.angle(hilbert(audio)))
    slope = np.polyfit(np.arange(len(audio)), phase, 1)[0]
    return slope * draft.RATE / (2 * np.pi)


def _ofdm_symbol_power(audio, numerology, symbol):
    n, cp, _, a_ms, *_ = draft.NUMEROLOGY[numerology]
    taps = 1681 if numerology == 'Slice' else 481
    delay = (taps - 1) // 2
    a_samples = round(a_ms * 8) * 6
    symbol_samples = (n + cp) * 6
    start = delay + a_samples + symbol * symbol_samples
    return np.mean(audio[start:start + symbol_samples] ** 2)


@pytest.mark.parametrize('level', range(17))
def test_clean_round_trip(level):
    burst = Burst(level, _user(level), None, (_frame(draft.LEVELS[level].frame_bytes),))
    audio = wave(burst)
    heard, = Receiver().feed(audio)
    assert audio.dtype == np.float32
    assert len(audio) == round(seconds(burst) * draft.RATE)
    assert heard.level == level
    assert heard.user == burst.user
    assert heard.frames == burst.frames


@pytest.mark.parametrize('level', range(17))
def test_frequency_offset(level):
    burst = Burst(level, _user(level), None, (_frame(draft.LEVELS[level].frame_bytes),))
    audio = wave(burst)
    when = np.arange(len(audio))
    shifted = (hilbert(audio) * np.exp(2j * np.pi * 49 * when / draft.RATE)).real
    heard, = Receiver().feed(shifted)
    assert heard.frames == burst.frames


@pytest.mark.parametrize('level', [0, 1, 5, 7, 9])
def test_tiny_message(level):
    burst = Burst(level, 0x1234, 0xABCD, ())
    heard, = Receiver().feed(wave(burst))
    assert (heard.user, heard.extra, heard.frames) == (burst.user, burst.extra, ())


def test_r0_preamble_audio_frequencies():
    audio = wave(Burst(1, 0x1234, 0xABCD, ()))
    measured = []
    for symbol in range(3):
        start = symbol * 1344 + 384
        measured.append(_frequency(audio[start:start + 960]))
    assert measured == pytest.approx([375, 675, 1575], abs=1)


@pytest.mark.parametrize(('level', 'numerology'), [(9, 'Normal'), (7, 'Long'), (5, 'Slice')])
def test_ofdm_preamble_audio_levels(level, numerology):
    audio = wave(Burst(level, 0x1234, 0xABCD, ()))
    _, _, _, a_ms, *_ = draft.NUMEROLOGY[numerology]
    taps = 1681 if numerology == 'Slice' else 481
    delay = (taps - 1) // 2
    a_end = delay + round(a_ms * 8) * 6
    a_power = np.mean(audio[delay + taps:a_end - delay] ** 2)
    b_power = _ofdm_symbol_power(audio, numerology, 0)
    header_power = _ofdm_symbol_power(audio, numerology, 1)
    assert 10 * np.log10(a_power / header_power) == pytest.approx(3, abs=.75)
    assert 10 * np.log10(b_power / header_power) == pytest.approx(3, abs=.75)


def test_long_preamble_a_audio_carriers():
    audio = wave(Burst(7, 0x1234, 0xABCD, ()))
    sample = audio[1200:3120]
    when = np.arange(len(sample)) / draft.RATE

    def amplitude(frequency):
        return abs(sample @ np.exp(-2j * np.pi * frequency * when))

    expected = np.arange(375, 2626, 125)
    displaced = np.arange(300, 2676, 125)
    expected_levels = np.array([amplitude(frequency) for frequency in expected])
    displaced_levels = np.array([amplitude(frequency) for frequency in displaced])
    assert len(expected) == 19
    assert expected_levels.min() > displaced_levels.max() * 5
    assert np.array_equal(ofdm.preamble_carriers('Long', 'A')[0], np.arange(3, 94, 5))


@pytest.mark.parametrize(('level', 'header_only_length', 'data_length'), [
    (9, 13056, 66048),
    (7, 16416, 71616),
    (5, 52848, 280944),
])
def test_published_ofdm_audio_lengths(monkeypatch, level, header_only_length, data_length):
    assert len(wave(Burst(level, 0x1234, 0xABCD, ()))) == header_only_length
    monkeypatch.setattr(transmit, '_ofdm_coded_bits',
                        lambda burst: np.zeros(4320, np.uint8))
    frame = _frame(180)
    burst = Burst(level, _user(level), None, (frame,), ((0, 4320),))
    assert len(wave(burst)) == data_length
