# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Burst words whose cells are far below the noise. Levels are over the noise in 3000 Hz."""
import numpy as np
import pytest

from hfmodem.besra.burst import demod, wire
from hfmodem.besra.burst.acquire import _WHOLE, Heading, HeadingFinder, _whole
from hfmodem.besra.burst.demod import analytic, carriers_of, group_grid, interpolate
from hfmodem.besra.burst.formats import CALL_SLOW, SAMPLE_RATE, SYMBOL, format_at
from hfmodem.besra.burst.link import _Channel
from hfmodem.besra.burst.receiver import BurstReceiver, _noise, _peak, _Reader
from hfmodem.besra.burst.waveform import pilots
from .test_burst import fast_fading, vox_tone
from .test_burst_frames import a_frame, read as receive, through_air

SESSION, LEAD = 0x3a71, 6000


def heard(fid, width, snr, seed, *, hz=0., late=0, fade=0., vox=0.):
    rng = np.random.default_rng([fid, width, seed])
    raw, samples = a_frame(fid, width, 1, SESSION, rng)
    samples = samples / np.std(samples)
    if fade:
        samples = fast_fading(samples, fade, rng)
    x = np.concatenate((np.zeros(LEAD + late), samples, np.zeros(7200)))
    if vox:
        tone = vox_tone(samples, vox)
        x[LEAD + late - len(tone):LEAD + late] = tone
    z = analytic(x) * np.exp(2j * np.pi * hz * np.arange(len(x)) / SAMPLE_RATE)
    return raw, z.real + rng.normal(0, np.sqrt(2 / 10 ** (snr / 10)), len(x))


@pytest.mark.parametrize('fid,width,snr', [(23, 500, -12), (24, 1000, -13), (14, 2000, -4),
                                            (23, 2400, -14), (38, 2000, -9)])
def test_a_weak_frame_begins_at_its_heading_with_or_without_vox(fid, width, snr):
    for seconds in (0., .5):
        raw, audio = heard(fid, width, snr, 1, hz=17., late=731, vox=seconds)
        channel = _Channel(width)
        channel.feed(audio, 0)
        assert (channel.vox_at > 0) == bool(seconds)
        events = receive(BurstReceiver(width, SESSION), 6000 * audio, 1200)
        starts = [frame.start for what, frame, _ in events if what == 'begin']
        assert starts == pytest.approx([LEAD + 731], abs=48)
        assert [w.body for what, _, ws in events if what == 'words' for w in ws] == raw


@pytest.mark.parametrize('tones,expected', [((900, 1500), False), ((900, 1500, 2130), False),
                                            ((970, 1570, 2170), True)])
def test_vox_needs_three_tones_at_one_offset(tones, expected):
    t = np.arange(SAMPLE_RATE // 2) / SAMPLE_RATE
    audio = sum(np.sin(2 * np.pi * hz * t) for hz in tones)
    channel = _Channel(2000)
    channel.feed(audio, 0)
    assert (channel.vox_at > 0) == expected


def known_cells(fid, width, audio):
    fmt = format_at(fid, width)
    g = group_grid(fmt, 1)
    y = carriers_of(analytic(audio), fmt.carriers, g.rows, LEAD + fmt.head_symbols * SYMBOL)
    value = pilots(SESSION, fmt.carriers, fmt.head_symbols, g.rows)
    return y, g.pilot, value


# Half a decibel lower, 45 to 55 of the 64 read at 1000 Hz and wider.
@pytest.mark.parametrize('width,snr', [(2000, -14.5), (2400, -14.), (1000, -14.), (500, -13.)])
def test_a_long_control_word_reads_with_its_cells_far_below_the_noise(width, snr):
    fmt = format_at(23, width)
    read = 0
    for seed in range(64):
        raw, audio = heard(23, width, snr, seed, hz=.3)
        reader = _Reader(Heading(float(LEAD), 0., fmt, 23, 99.), SESSION, False)
        read += reader.step(6000 * audio, 0)[0].body == raw[0]
    assert read >= 58


def test_a_steady_path_is_found_by_adding_up_all_the_known_cells():
    _, audio = heard(23, 2000, -13, 1, hz=.4, late=5)
    y, known, value = known_cells(23, 2000, audio)
    turn, tilt = _peak(np.where(known, y * value.conj(), 0), known)
    assert abs(turn - .4) < .05 and abs(tilt - 5) < 2


@pytest.mark.parametrize('snr,fade', [(10, 0.), (-6, 4.)])
def test_strong_or_fading_cells_are_followed_as_before(snr, fade):
    _, audio = heard(23, 2000, snr, 1, fade=fade)
    y, known, value = known_cells(23, 2000, audio)
    assert _peak(np.where(known, y * value.conj(), 0), known) is None


def test_the_estimate_for_a_steady_path_is_closer_and_reports_are_made_from_the_other():
    _, audio = heard(23, 2000, -12, 2)
    _, clean = heard(23, 2000, 60, 2)
    (y, known, value), (true, _, _) = (known_cells(23, 2000, a) for a in (audio, clean))
    noise = _noise(np.where(known, y * value.conj(), 0), known)
    plain, plain_error, channel, error = interpolate(y, known, value, noise, steady=True)
    alone = interpolate(y, known, value, noise)
    assert np.array_equal(plain, alone[0]) and np.array_equal(plain_error, alone[1])
    path = np.mean(true[known] * value[known].conj())
    miss, plain_miss = (np.mean(np.abs(h - path) ** 2) for h in (channel, plain))
    assert miss < .2 * plain_miss and np.mean(error) < np.mean(plain_error)


@pytest.mark.parametrize('snr,fade', [(6, 1.), (20, 0.)])
def test_a_fading_path_and_cells_well_above_the_noise_keep_their_estimate(snr, fade):
    _, audio = heard(23, 2000, snr, 3, fade=fade)
    y, known, value = known_cells(23, 2000, audio)
    noise = _noise(np.where(known, y * value.conj(), 0), known)
    plain, _, channel, _ = interpolate(y, known, value, noise, steady=True)
    assert channel is plain


@pytest.mark.parametrize('fid,width,snr', [(23, 2000, -14.5), (21, 2400, -14.5), (23, 500, -13.),
                                            (24, 2000, -14.), (24, 1000, -14.)])
def test_a_long_heading_is_found_as_far_down_as_its_word_reads(fid, width, snr):
    session = wire.CALLING if fid == CALL_SLOW else SESSION
    read = 0
    for seed in range(6):
        rng = np.random.default_rng([fid, width, seed])
        raw, samples = a_frame(fid, width, 1, session, rng)
        audio = 6000 * through_air(samples, rng, snr, rng.uniform(-30, 30))
        events = receive(BurstReceiver(width, session, formats={fid}, synced=()), audio)
        read += [w.body for what, _, ws in events if what == 'words' for w in ws] == raw
    assert read >= 5


def test_noise_never_adds_up_to_a_long_heading():
    rng = np.random.default_rng(5)
    levels = [_whole(rng.normal(size=(24, 85)) + 1j * rng.normal(size=(24, 85)))[0]
              for _ in range(3000)]
    assert max(levels) < 20 < _WHOLE


def test_a_long_heading_gives_its_frequency_and_delay():
    cells = np.ones((24, 85)) * np.exp(2j * np.pi * (.7 * SYMBOL / SAMPLE_RATE * np.arange(24)[:, None]
                                                     - 9 * np.arange(85) / 512))
    rng = np.random.default_rng(6)
    level, turn, delay = _whole(.2 * cells + rng.normal(size=cells.shape) / np.sqrt(2)
                                + 1j * rng.normal(size=cells.shape) / np.sqrt(2))
    assert level > _WHOLE and abs(turn - .7) < .05 and delay == 9


def test_a_heading_that_carried_no_format_is_not_read_again(monkeypatch):
    """Every pair of symbols in a strong long heading looks like the start of a short one,
    which then waits two seconds for the longest heading it could be."""
    rng = np.random.default_rng(5)
    raw, samples = a_frame(23, 2000, 1, SESSION, rng)
    audio = through_air(samples, rng, 20.)
    looked = []
    cells = HeadingFinder._cells
    monkeypatch.setattr(HeadingFinder, '_cells',
                        lambda self, *a: looked.append(a[2:]) or cells(self, *a))
    events = receive(BurstReceiver(2000, SESSION), audio, 1200)
    assert [w.body for what, _, words in events if what == 'words' for w in words] == raw
    assert len(looked) < 250


@pytest.mark.parametrize('fid,width', [(18, 500), (16, 500), (17, 1000), (14, 2000)])
def test_a_signalled_heading_begins_where_its_frame_does(fid, width):
    for late in range(5):
        _, audio = heard(fid, width, 20, late, late=late)
        events = receive(BurstReceiver(width, SESSION), 6000 * audio, 1200)
        begun = [frame.start for what, frame, _ in events if what == 'begin']
        assert begun and abs(begun[0] - LEAD - late) < .6


@pytest.mark.parametrize('fid,width,snr', [(23, 2000, -11), (18, 2000, 3), (14, 2000, -3),
                                            (7, 1000, 20)])
def test_what_a_group_is_read_with_is_made_before_its_last_block_of_audio(fid, width, snr):
    tables = demod._weights, demod._steady_weights
    raw, audio = heard(fid, width, snr, 4)
    for table in tables:
        table.cache_clear()
    ear = BurstReceiver(width, SESSION)
    read = []
    for at in range(0, len(audio), 1200):
        made = sum(table.cache_info().misses for table in tables)
        words = [w.body for what, _, ws in ear.push(6000 * audio[at:at + 1200], at)
                 if what == 'words' for w in ws]
        assert not words or made == sum(table.cache_info().misses for table in tables)
        read += words
    assert read == raw
