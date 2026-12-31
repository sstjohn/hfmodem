# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Reception as it arrives: when an over starts, when it ends, and what silence and noise do."""
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.caracara.live import Listener
from hfmodem.caracara.sender import confine
from hfmodem.caracara.waveform import RATE, modulate

from .simulated import Words

FRAMES_S = 100 / 4          # frame values a second


def noise(seconds, seed=0, size=.1):
    return size * np.random.default_rng(seed).normal(size=(round(seconds * RATE), 2)) @ np.array([1, 1j]) / 2 ** .5


def hear(signal, receiver=None, block=170):
    """Overs, with the times each was first noticed and given, and the signal reports on the way."""
    listener = Listener(receiver or Words())
    noticed, heard, reports = [], [], []
    for at in range(0, len(signal), block):
        before = listener.sounding
        ended = listener.feed(signal[at:at + block])
        if listener.sounding and not before:
            noticed.append(at / RATE)
        if listener.sounding:
            reports.append(listener.snr_db)
        heard += [((at + block) / RATE, over) for over in ended]
    return noticed, heard, reports, listener


def over(seconds=6., end=True):
    signal = confine(modulate(Words.values('one', round(seconds * FRAMES_S)), end))
    return signal / np.sqrt(np.mean(np.abs(signal) ** 2))


def among(*parts, size=.3):
    """The parts one after another, a number being seconds of nothing, through noise."""
    signal = np.concatenate([np.zeros(round(part * RATE)) if np.isscalar(part) else part for part in parts])
    return signal + noise(len(signal) / RATE, seed=1, size=size)[:len(signal)]


def test_an_over_is_noticed_at_once_and_ends_at_its_sign_off():
    signal = over()
    noticed, heard, reports, _ = hear(among(3, signal, 4))
    [(given, one)] = heard
    assert 3 < noticed[0] < 4 and one.ended
    assert given == pytest.approx(3 + len(signal) / RATE, abs=.5)
    assert one.start == pytest.approx(3, abs=.3) and one.end == pytest.approx(3 + len(signal) / RATE, abs=.4)
    truth = 10 * np.log10(1 / (.3 ** 2 * 3000 / RATE))
    assert one.snr_db == pytest.approx(truth, abs=1) and reports[-1] == pytest.approx(truth, abs=1.5)


@pytest.mark.parametrize('cut', ['missing', 'cut'])
def test_an_over_whose_end_is_lost_is_over_once_its_signal_is_gone(cut):
    signal = over(end=False) if cut == 'missing' else over()[:-round(.3 * RATE)]
    _, [(given, one)], _, listener = hear(among(3, signal, 8))
    assert not one.ended and not listener.sounding
    assert 1.5 < given - (3 + len(signal) / RATE) < 4


def test_a_fade_inside_an_over_does_not_end_it():
    signal = over(12)
    signal[4 * RATE:round(5.5 * RATE)] = 0
    _, heard, _, _ = hear(among(3, signal, 4))
    assert len(heard) == 1 and heard[0][1].ended


def test_overs_follow_each_other():
    _, heard, _, _ = hear(among(2, over(5), 1.5, over(4), 4))
    assert [one.ended for _, one in heard] == [True, True]


def test_an_unfinished_over_can_be_read_where_it_stands():
    _, heard, _, listener = hear(among(3, over()[:4 * RATE]))
    assert not heard and listener.sounding
    [one] = listener.finish()
    assert not one.ended and not listener.sounding and listener.finish() == []


def test_the_size_of_the_blocks_changes_nothing():
    signal = among(2, over(4), 4)
    a, b = (hear(signal, block=block)[1][0][1] for block in (64, 4000))
    assert (a.start, a.end, a.ended) == pytest.approx((b.start, b.end, b.ended), abs=.05)


def test_a_transmission_without_end_is_given_in_parts():
    listener = Listener(Words(), longest_s=5)
    assert len(listener.feed(among(1, over(12, end=False)))) == 2


@pytest.mark.parametrize('what', ['noise', 'carrier', 'silence', 'crackle'])
def test_what_is_not_an_over_starts_none(what):
    signal = noise(600, seed=2)
    t = np.arange(len(signal)) / RATE
    if what == 'carrier':
        signal += np.exp(2j * np.pi * 1500 * t)
    elif what == 'silence':
        signal[:] = 0
    elif what == 'crackle':
        signal *= np.repeat(np.random.default_rng(3).choice([.1, 1, 30], len(signal) // 400, p=[.5, .45, .05]), 400)
    assert hear(signal, block=4000)[:2] == ([], [])


@pytest.mark.parametrize('silence', [1., 1.7, 2.2])
def test_a_station_answering_a_lost_end_has_an_over_of_its_own(silence):
    # Sixty samples put the second station's symbols somewhere else, as chance would.
    first, second = over(6, end=False), over(5)
    signal = np.concatenate([first, np.zeros(round(silence * RATE / 160) * 160 + 60), second])
    _, heard, _, _ = hear(among(2, signal, 4))
    a, b = (one for _, one in heard)
    turn = 2 + len(first) / RATE
    assert not a.ended and b.ended
    assert a.end == pytest.approx(turn, abs=.7) and b.start == pytest.approx(turn + silence, abs=.4)
    assert b.start >= a.end - .1


def test_an_echo_that_takes_over_is_no_second_station():
    signal = over(6)
    late = np.pad(signal, (32, 0))[:len(signal)]
    swap = np.interp(np.arange(len(signal)) / RATE, [2.5, 2.8, 4, 4.3], [1, 0, 0, 1])
    _, heard, _, _ = hear(among(2, signal * swap + late * (1 - swap), 4))
    assert len(heard) == 1 and heard[0][1].ended


def test_a_strong_neighbour_does_not_hide_the_signal():
    signal = among(2, over(8), 4)
    t = np.arange(len(signal)) / RATE
    beside = sum(np.exp(2j * np.pi * (hz * t + hz % 7 / 7)) for hz in range(300, 2700, 23) if not 850 < hz < 2090)
    _, [(_, one)], reports, _ = hear(signal + beside)
    assert one.snr_db > -6 and np.median(reports) > -6


def test_two_names_in_one_reading_are_two_overs():
    class Named(Words):
        def hear(self, samples, **options):
            parts = super().hear(samples, **options)
            return [replace(part, text=name) for part, name in zip(parts, ('W1AW', 'K0PFX'))]
    signal = np.concatenate([over(6, end=False), np.zeros(round(2.2 * RATE / 160) * 160), over(5)])
    listener = Listener(Named())
    heard = listener.feed(among(2, signal))
    heard += listener.finish()
    assert [one.text for one in heard] == ['W1AW', 'K0PFX']
