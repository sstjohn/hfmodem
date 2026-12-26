# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Checked, tracked excerpts used by the P4 recording pins."""
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

from hfmodem.core import wav
from hfmodem.shrike import p4rx
from hfmodem.tests import evidence

FIXTURES = Path(__file__).with_name('fixtures')
N9VC_NAMES = ('n9vc-0802-robust-shorts.wav', 'n9vc-0802-chirps.wav')


def n9vc_0802():
    """48 kHz PCM units, source samples 82416000:83260800 (t=1717.0 s)."""
    shorts, chirps = (
        evidence.checked_samples(FIXTURES / name, (FIXTURES / name).with_suffix('.json'))
        for name in N9VC_NAMES)
    rows = [evidence.manifest_rows((FIXTURES / name).with_suffix('.json'))[0]
            for name in N9VC_NAMES]
    assert [row['source_start'] for row in rows] == [82416000, 82723200]
    assert [row['rate'] for row in rows] == [48000, 48000]
    # Both slices contain 1723.4-1723.5 s; retain those samples only once.
    join = rows[1]['source_start'] - rows[0]['source_start']
    assert np.array_equal(shorts[join:], chirps[:4800]), 'N9VC fixture overlap differs'
    return 48000, np.concatenate((shorts[:join], chirps))


CHIRPS = 've3kpg-1218-chirps'
CHIRPS_CFO = -1.9
LONGS = 've3kpg-1216-normal-long'
#: Where `normal_longs` and `normal_shorts` put a packet's first training.
FIRST_TRAINING = 2880


def _npz(name):
    path = FIXTURES / f'{name}.npz'
    row = evidence.checked_record(path, path.with_suffix('.json'))
    with np.load(path, allow_pickle=False) as source:
        return row, source['audio'].astype(float) / 32768


def chirps():
    """Four chirp packets VE3KPG sent this station, one a row, and their notes.

    The rows hold both marker words in both carrier arrangements, `CHIRPS_CFO`
    off centre, each starting at the first sample of the packet."""
    row, audio = _npz(CHIRPS)
    return row['rate'], audio, row


def normal_longs():
    """Two consecutive SL5 normal longs from VE3KPG, as 28.8 kHz baseband."""
    row, audio = _npz(LONGS)
    return [p4rx.audio_to_baseband(x, row['rate']) for x in audio]


def normal_shorts():
    """Two SL5 normal shorts from N9VC, as 28.8 kHz baseband on frequency."""
    out = []
    for name, first, cfo in (('n9vc-normal', 7770, 1.146), ('n9vc-idle-normal', 8632, 1.246)):
        audio = wav.read(str(FIXTURES / 'p4-breakin' / f'{name}.wav'), 48000)
        z = p4rx.audio_to_baseband(np.r_[np.zeros(4800), audio, np.zeros(2400)], 48000)
        z *= np.exp(-2j * np.pi * cfo * np.arange(z.size) / p4rx.SAMPLE_RATE)
        out.append(z[first - FIRST_TRAINING:])
    return out


#: The robust shorts read as symbols: the recording, the packet's start in
#: seconds, its carrier offset, and the value and header it carries.
ROBUST_SHORTS = {
    'K6': ('nc3z-1211-robust-p4', 4.2535, 8., 6, 'A'),
    'K9': ('nc3z-1211-robust-p4', 5.5035, 8., 9, 'A'),
    'N53': ('n9vc-0802-robust-shorts', 5.41, 394., 53, 'A'),
}


def robust_short(name):
    """48 kHz audio of one recorded robust short with 50 ms of lead, on frequency."""
    recording, at, cfo, _, _ = ROBUST_SHORTS[name]
    start = round((at - .05) * 48000)
    audio = wav.read(str(FIXTURES / f'{recording}.wav'), 48000)[start:start + round(.85 * 48000)]
    return (hilbert(audio) * np.exp(-2j * np.pi * cfo * np.arange(audio.size) / 48000)).real
