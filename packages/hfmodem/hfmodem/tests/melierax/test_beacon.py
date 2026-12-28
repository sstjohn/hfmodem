# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The NCDXF beacons: the published schedule, and what is made of signals, noise and other Morse."""
import numpy as np
import pytest

from hfmodem.melierax import beacon

from . import beacon_signal as air

ROUND, RATE = air.ROUND, beacon.RATE


def slot_of(call, band_m=20):
    return next(at for at in range(ROUND, ROUND + beacon.CYCLE_S, beacon.SLOT_S)
                if beacon.on_air(band_m, at).call == call)


def one(call, snr_db, seed=0, *, late_s=0.1, extra=None, off_hz=0.0, checked=True, **path):
    """What is made of one turn of `call`, with `extra(rng)` added to the audio."""
    rng, at = np.random.default_rng(seed), slot_of(call)
    audio = air.band_audio(15.2, at - 3, {call: snr_db}, rng, late_s=late_s, hz=beacon.TONE_HZ + off_hz, **path)
    if extra:
        audio = audio + extra(rng)
    listener = beacon.Listener(20, checked=checked)
    [found] = [h for h in listener.push(audio, at + 12.2) if h.at == at]
    return found


def test_the_schedule_is_the_published_one():
    # ncdxf.org/beacon/beaconschedule.html: minutes and seconds into the hour of each station's first turn.
    first = {'4U1UN': ('00:00', '00:10', '00:20', '00:30', '00:40'),
             'VE8AT': ('00:10', '00:20', '00:30', '00:40', '00:50'),
             '4S7B': ('01:30', '01:40', '01:50', '02:00', '02:10'),
             'LU4AA': ('02:30', '02:40', '02:50', '00:00', '00:10'),
             'OA4B': ('02:40', '02:50', '00:00', '00:10', '00:20'),
             'YV5B': ('02:50', '00:00', '00:10', '00:20', '00:30')}
    hour = ROUND - ROUND % 3600
    for call, times in first.items():
        for band, time in zip(beacon.BANDS, times):
            at = hour + int(time[:2]) * 60 + int(time[3:])
            assert {beacon.on_air(band, at + s).call for s in (0, 9.9, 180, 3420)} == {call}
    assert list(beacon.BANDS.values()) == [14_100_000, 18_110_000, 21_150_000, 24_930_000, 28_200_000]
    assert len({s.call for s in beacon.STATIONS}) == 18


def test_every_station_fits_its_slot():
    assert all(7 < beacon.lasts(s.call) < beacon.SLOT_S for s in beacon.STATIONS)


@pytest.mark.parametrize('call', [s.call for s in beacon.STATIONS])
def test_every_station_is_read(call):
    found = one(call, 0)
    assert (found.grade, found.read, found.station.call) == ('heard', True, call)
    assert found.snr_db == pytest.approx(0, abs=3.5) and found.late_s == pytest.approx(0.1, abs=0.03)


@pytest.mark.parametrize('snr_db, lowest', [(20, 0.1), (0, 1.0), (-10, 10.0), (-17, 100.0)])
def test_the_lowest_power_heard_follows_the_signal(snr_db, lowest):
    found = one('W6WX', snr_db)
    assert found.grade == 'heard' and found.lowest_w == lowest
    heard = [db for db in found.steps if db is not None]
    assert heard == pytest.approx([snr_db - 10 * step for step in range(len(heard))], abs=4)


def test_a_beacon_that_sends_no_lower_powers_is_heard_at_100_w():
    assert one('CS3B', 10, steps=(100, 0, 0, 0)).lowest_w == 100


@pytest.mark.parametrize('off_hz', [-180, -37.4, 150])
def test_the_dial_may_be_off(off_hz):
    found = one('OH2B', -10, off_hz=off_hz)
    assert found.grade == 'heard' and found.hz == pytest.approx(beacon.TONE_HZ + off_hz, abs=1.5)


def test_weak_and_fading_beacons_are_mostly_heard():
    weak = [one(beacon.STATIONS[i % 18].call, -19, i, spread_hz=(0, 0.2, 1.0)[i % 3]).grade for i in range(24)]
    assert weak.count('heard') >= 17


def test_a_beacon_too_weak_for_one_round_is_heard_over_several():
    rng, at = np.random.default_rng(2), slot_of('ZS6DN')
    listener, grades = beacon.Listener(20, checked=True), []
    for turn in range(5):
        now = at + turn * beacon.CYCLE_S
        listener.tune(20)
        audio = air.band_audio(15.2, now - 3, {'ZS6DN': -25.5}, rng)
        grades += [h for h in listener.push(audio, now + 12.2) if h.at == now]
    assert grades[0].grade != 'heard'
    heard = next(h for h in grades if h.grade == 'heard')
    assert heard.rounds > 1 and heard.lowest_w == 100 and heard.snr_db == pytest.approx(-25.5, abs=3)


@pytest.mark.parametrize('late_s', [-1.8, 1.9])
def test_a_clock_two_seconds_off_is_worked_out_from_the_beacons(late_s):
    listener = beacon.Listener(20)
    audio = air.band_audio(75, ROUND - 5, dict.fromkeys(('4U1UN', 'VE8AT', 'W6WX', 'KH6RS'), -8),
                           np.random.default_rng(3), late_s=late_s)
    found = listener.push(audio, ROUND + 70)
    assert [h.grade for h in found[:4]] == ['heard'] * 4 and not any(h.grade == 'heard' for h in found[4:])
    assert [h.late_s for h in found[:4]] == pytest.approx([late_s] * 4, abs=0.05)
    assert listener.clock_off_s is None


@pytest.mark.parametrize('late_s', [-47.0, 5.0, 23.4])
def test_a_clock_further_off_is_told_and_nobody_is_misnamed(late_s):
    listener = beacon.Listener(20)
    everyone = {s.call: 0 for s in beacon.STATIONS}
    audio = air.band_audio(75, ROUND, everyone, np.random.default_rng(4), late_s=0)
    found = listener.push(audio, ROUND + 75 + late_s)
    assert not any(h.grade == 'heard' for h in found)
    assert listener.clock_off_s == pytest.approx(late_s, abs=0.1)


def test_a_missing_station_is_not_heard_and_the_rest_are():
    heard = {'4U1UN': -5, 'W6WX': -5}
    found = beacon.Listener(20, checked=True).push(
        air.band_audio(35, ROUND - 3, heard, np.random.default_rng(5)), ROUND + 32)
    assert {h.station.call: h.grade for h in found} == {'4U1UN': 'heard', 'VE8AT': '', 'W6WX': 'heard'}


def test_another_morse_signal_beside_a_beacon_is_no_trouble():
    def beside(rng):
        return air.morse_audio(15.2, 25, 5, rng, hz=beacon.TONE_HZ + 90)
    heard = [one(beacon.STATIONS[i].call, -10, i, extra=beside).grade for i in range(12)]
    assert heard.count('heard') >= 10


def heard_in(audio_of, slots, seed):
    """The grades of `slots` slots in a row without a beacon."""
    rng, listener, grades = np.random.default_rng(seed), beacon.Listener(20, checked=True), []
    for turn in range(slots + 2):
        grades += [h.grade for h in listener.push(audio_of(rng), ROUND + 10 * (turn + 1))]
    return grades


def test_other_morse_is_seldom_taken_for_a_beacon():
    def talk(rng):
        return rng.normal(0, air.NOISE, 10 * RATE) + air.morse_audio(
            10, rng.uniform(14, 30), rng.uniform(-15, 20), rng, hz=rng.uniform(1320, 1680))
    grades = heard_in(talk, 150, 6)
    assert len(grades) >= 150 and grades.count('heard') <= 6


def test_noise_is_seldom_taken_for_a_beacon():
    def noise(rng):
        audio = rng.normal(0, air.NOISE, 10 * RATE)
        for start in rng.integers(0, len(audio) - 300, rng.poisson(3)):
            audio[start:start + 300] += rng.normal(0, 10 * air.NOISE, 300) * np.exp(-np.arange(300) / 80)
        return audio
    grades = heard_in(noise, 400, 7)
    assert len(grades) >= 400 and grades.count('heard') <= 1 and grades.count('possible') <= 24


def test_a_gap_in_the_audio_costs_one_slot():
    listener, rng = beacon.Listener(20, checked=True), np.random.default_rng(8)
    audio = air.band_audio(43, ROUND - 3, dict.fromkeys(('4U1UN', 'VE8AT', 'W6WX'), 0), rng)
    audio[12 * RATE:20 * RATE] = 0
    grades = {h.station.call: h.grade for h in listener.push(audio, ROUND + 40)
              + listener.flush(ROUND + 40)}
    assert grades['4U1UN'] == grades['W6WX'] == 'heard'


@pytest.mark.parametrize('call', ['4U1UN', 'W6WX', 'JA2IGY'])
def test_a_recording_of_one_turn_and_no_more_is_enough(call):
    rng, at, listener = np.random.default_rng(10), slot_of(call), beacon.Listener(20)
    seconds = beacon.lasts(call) + 0.3
    listener.push(air.band_audio(seconds, at, {call: 0}, rng), at + seconds)
    [found] = listener.flush(at + seconds)
    assert (found.station.call, found.grade) == (call, 'heard')


def test_when_a_recording_began_is_read_from_it():
    audio = air.band_audio(60, ROUND + 63, {s.call: 0 for s in beacon.STATIONS}, np.random.default_rng(9), late_s=0)
    assert beacon.begins(audio, 20, 1300, 1700) == pytest.approx(63, abs=0.1)
    assert beacon.begins(np.random.default_rng(9).normal(0, air.NOISE, 60 * RATE), 20, 1300, 1700) is None
