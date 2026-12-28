# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import time

import numpy as np
import pytest
from scipy.signal import butter, firwin, hilbert, sosfilt

from hfmodem.kahu import draft, link, receiver
from hfmodem.kahu.receiver import Receiver
from hfmodem.kahu.transmit import Burst, wave


def _frame(size):
    frame = bytearray(size)
    frame[:8] = bytes(range(8))
    frame[-4:] = draft.crc32(frame[:-4]).to_bytes(4, 'little')
    return bytes(frame)


def _shift(audio, hz):
    when = np.arange(len(audio))
    return np.real(hilbert(audio) * np.exp(2j * np.pi * hz * when / draft.RATE)).astype(np.float32)


def _in_band_noise(random, count):
    sos = butter(6, (300, 2700), btype='bandpass', fs=draft.RATE, output='sos')
    return sosfilt(sos, random.standard_normal(count)).astype(np.float32)


def _feed_chunks(audio):
    receiver = Receiver()
    heard = []
    for first in range(0, len(audio), draft.RATE // 10):
        heard.extend(receiver.feed(audio[first:first + draft.RATE // 10]))
    return [one for one in heard if not one.partial]


@pytest.mark.parametrize('level', [0, 5, 7, 9])
def test_stream_with_leading_audio(level):
    frame = _frame(draft.LEVELS[level].frame_bytes)
    audio = np.r_[np.zeros(371, np.float32), wave(Burst(
        level, level if level < 5 else level - 3, None, (frame,)))]
    receiver = Receiver()
    heard = []
    for first in range(0, len(audio), 997):
        heard.extend(receiver.feed(audio[first:first + 997]))
    complete = [one for one in heard if not one.partial]
    assert len(complete) == 1
    assert complete[0].frames == (frame,)
    assert complete[0].start_s == pytest.approx(371 / draft.RATE, abs=480 / draft.RATE)


@pytest.mark.parametrize('level', [0, 5, 7, 9])
def test_header_report_precedes_end(level):
    frame = _frame(draft.LEVELS[level].frame_bytes)
    audio = wave(Burst(level, level if level < 5 else level - 3, None, (frame,)))
    receiver = Receiver()
    first = receiver.feed(audio[:-1000])
    partial, = [one for one in first if one.partial]
    assert partial.frames == ()
    assert partial.end_s == pytest.approx(len(audio) / draft.RATE, abs=16 / draft.RATE)
    final, = [one for one in receiver.feed(audio[-1000:]) if not one.partial]
    assert final.frames == (frame,)


def test_corrupt_audio_does_not_raise():
    receiver = Receiver()
    assert receiver.feed(np.full(40_000, np.nan, np.float32)) == []


def test_two_bursts_in_one_block():
    frame = _frame(180)
    first = wave(Burst(9, 6, None, (frame,)))
    second = wave(Burst(10, 7, None, (frame,)))
    heard = Receiver().feed(np.r_[first, np.zeros(1000), second])
    assert [one.frames for one in heard if not one.partial] == [(frame,), (frame,)]


@pytest.mark.parametrize(('level', 'offset_hz'), [(0, -50), (5, 37), (7, -43), (9, 50)])
def test_acquires_in_noise_at_sample_and_frequency_offset(level, offset_hz):
    random = np.random.default_rng(0x10 + level)
    frame = _frame(draft.LEVELS[level].frame_bytes)
    leading = random.integers(draft.RATE, 3 * draft.RATE)
    signal = wave(Burst(level, level if level < 5 else level - 3, None, (frame,)))
    audio = _in_band_noise(random, leading + len(signal)) * .01
    audio[leading:] += signal
    audio = _shift(audio, offset_hz)
    complete = _feed_chunks(audio)
    assert len(complete) == 1
    assert complete[0].frames == (frame,)
    assert complete[0].start_s == pytest.approx(leading / draft.RATE, abs=480 / draft.RATE)
    assert complete[0].freq_hz == pytest.approx(draft.CENTRE_HZ + offset_hz, abs=3)


def test_ofdm_control_frame_decodes():
    frame = _frame(32)
    audio = np.r_[np.zeros(12345, np.float32),
                  wave(Burst(9, 0x12FF, None, (), control=frame))]
    complete = _feed_chunks(audio)
    assert len(complete) == 1
    assert complete[0].user == 0x12FF
    assert complete[0].frames == (frame,)


@pytest.mark.parametrize('centre_hz', [700, 2300])
def test_slice_centres(centre_hz):
    frame = _frame(180)
    signal = _shift(wave(Burst(5, 2, None, (frame,))), centre_hz - draft.CENTRE_HZ)
    complete = _feed_chunks(signal)
    assert len(complete) == 1
    assert complete[0].frames == (frame,)
    assert complete[0].freq_hz == pytest.approx(centre_hz, abs=3)


@pytest.mark.wall_clock
@pytest.mark.parametrize('level', range(17))
def test_all_levels_stay_within_feed_budget(level):
    random = np.random.default_rng(0x1700 + level)
    frame = _frame(draft.LEVELS[level].frame_bytes)
    leading = int(random.integers(draft.RATE, 3 * draft.RATE))
    offset_hz = float(random.uniform(-50, 50))
    signal = wave(Burst(level, level if level < 5 else level - 3, None, (frame,)))
    audio = _in_band_noise(random, leading + len(signal)) * .01
    audio[leading:] += signal
    audio = _shift(audio, offset_hz)
    receiver = Receiver()
    heard = []
    elapsed = []
    for first in range(0, len(audio), draft.RATE // 10):
        started = time.perf_counter()
        heard.extend(receiver.feed(audio[first:first + draft.RATE // 10]))
        elapsed.append(time.perf_counter() - started)
    assert max(elapsed) < .1
    assert [one.frames for one in heard if not one.partial] == [(frame,)]


@pytest.mark.parametrize('level', [0, 1, 5, 9])
def test_a_tiny_message_is_read_as_the_card_hands_it_over(level):
    random = np.random.default_rng(level)
    signal = wave(Burst(level, link.user_word(level, 0x55, tiny=2), 0x1234, ()))
    read = 0
    for _ in range(6):
        leading = int(random.integers(draft.RATE // 4, draft.RATE))
        audio = random.normal(0, .01, leading + len(signal) + draft.RATE // 4).astype(np.float32)
        audio[leading:leading + len(signal)] += .2 * signal
        receiver, block = Receiver(), draft.RATE // 20
        heard = [one for at in range(0, len(audio), block) for one in receiver.feed(audio[at:at + block])]
        read += any(one.extra == 0x1234 and np.isfinite(one.snr_db) for one in heard if not one.partial)
    assert read == 6


def test_a_repeat_is_combined_across_our_own_answer():
    frame = link.data_frame(0, bytes(range(170)))
    random = np.random.default_rng(1)

    def hear(receiver, noise, **options):
        audio = np.r_[np.zeros(4000), wave(Burst(16, link.user_word(16, 0x55, **options.pop('user')),
                                                 None, (frame,), **options)), np.zeros(4000)]
        audio = (audio + random.normal(0, noise, len(audio))).astype(np.float32)
        return [one.frames for one in receiver.feed(audio) if not one.partial]

    receiver = Receiver()
    assert hear(receiver, .15, user=dict(burst=0)) == [(None,)]
    receiver = receiver.resumed()
    assert hear(receiver, .01, user=dict(burst=1, harq=2), spans=((1728, 192),)) == [(None,)]
    receiver = receiver.resumed()
    assert hear(receiver, .01, user=dict(burst=2, harq=2), spans=((1920, 240),)) == [(frame,)]


@pytest.mark.parametrize('level', [7, 8, 9, 11])
@pytest.mark.parametrize(('lead_s', 'taps'), [(.05, 481), (.13, 481), (.2, 1921), (.3, 1921)])
def test_a_burst_soon_after_silence_is_read_through_a_band_filter(level, lead_s, taps):
    frames = tuple(_frame(180) for _ in range(2))
    sent = Burst(level, link.user_word(level, 0x5a, burst=1), None, frames)
    audio = np.r_[np.zeros(round(lead_s * draft.RATE)), .1 * wave(sent), np.zeros(24000)]
    audio = np.convolve(audio, firwin(taps, (200, 2900), pass_zero=False, fs=draft.RATE))
    assert [one.frames for one in _feed_chunks(audio)] == [frames]


def test_overlapping_searches_measure_the_preambles_as_one_does():
    audio = _in_band_noise(np.random.default_rng(8), 3 * draft.RATE)
    call = wave(Burst(9, 9, None, (_frame(180),)))
    audio[60000:60000 + len(call)] += call
    whole = receiver._Strengths()(receiver._baseband(audio), 0)
    stream = receiver._Strengths()
    for first in range(0, len(audio) - 62400, 14400):
        part = stream(receiver._baseband(audio[first:first + 62400], first), first)
        for numerology, strength in part.items():
            at = first // 6 + np.arange(len(strength))
            # The low-pass filter wants 10 samples more at either end.
            inner = slice(11, -11)
            np.testing.assert_allclose(strength[inner], whole[numerology][at][inner], atol=1e-9)
