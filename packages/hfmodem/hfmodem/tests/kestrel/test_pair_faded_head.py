# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A pair whose first frame has faded is never read as one whole frame."""
import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.rx import varahf2300, varatone
from hfmodem.tests.kestrel.receive_window_helpers import full_body
from hfmodem.tests.kestrel.test_receive_window_nonqam import _payload, _wave


def _pair(level):
    size = phy.body_size('2300', phy.level_key('2300', level))
    bodies = tuple(full_body(_payload(size - 1, i), 'W9SSJ', size, 0x99) for i in (1, 2))
    return bodies, _wave('2300', level, bodies)


def _head_scores(level, audio, at):
    if level > 4:
        rec = varatone.ROWS[2300, level]
        heard = varatone.Audio(audio)
        y = np.stack([heard.matched(c, 0.0, rec.pulse) for c in rec.centres])
        scores = varatone.band_scores(varatone.sample(y, rec, at), rec)
        return scores.min() / 0.5, scores.mean() / varatone._KEYED
    rec = varahf2300.RECORDS[phy.level_key('2300', level)]
    span = rec.ncols * rec.dw50
    mag = varahf2300._band_mag(audio[at:at + span], phy.level_key('2300', level), rec.ncols)
    hits = varahf2300._guard_scores(mag, phy.level_key('2300', level))[0][0]
    return hits / 16, hits / 10


@pytest.mark.parametrize('level', [2, 3, 5, 7, 9])
def test_a_faded_first_frame_is_read_or_reported_missing(level):
    bodies, clean = _pair(level)
    whole = phy.decode_level(clean, '2300', level)
    assert whole.frames == bodies
    half = (phy.burst_samples('2300', level, 2) - phy.burst_samples('2300', level))
    second = whole.end - half
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(len(clean)) * clean.std()
    noise[second:] = 0
    if level > 4:
        rec = varatone.ROWS[2300, level]
        head = varatone._read(varatone.Audio(clean), rec, 0.0).n0
        head -= half if head >= half else 0
    else:
        head = second - half
    seen = 0
    for gain in np.arange(0.5, 16, 0.25):
        audio = clean + gain * noise
        old, new = _head_scores(level, audio, head)
        if old < 1 <= new:
            seen += 1
            read = phy.decode_level(audio, '2300', level)
            assert read.located == 2, gain
            assert read.frames == (bodies[1:] if read.lost else bodies), gain
    assert seen


@pytest.mark.parametrize('level', [2, 5, 7, 9])
@pytest.mark.parametrize('ahead', ['noise', 'carrier', 'other'])
def test_a_single_frame_behind_other_audio_stays_whole(level, ahead):
    bodies, _ = _pair(level)
    x = _wave('2300', level, bodies[:1])
    n = phy.burst_samples('2300', level)
    rng = np.random.default_rng(5)
    before = {'noise': rng.standard_normal(n) * x.std(),
              'carrier': np.sin(2 * np.pi * 1500 * np.arange(n) / 48000) * x.std() * 1.4,
              'other': _wave('2300', 6, (bytes(phy.body_size(
                  '2300', phy.level_key('2300', 6))),))[-n:]}[ahead]
    read = phy.decode_level(np.concatenate([before, x, np.zeros(9600)]), '2300', level)
    assert read.frames == bodies[:1] and read.located == 1
