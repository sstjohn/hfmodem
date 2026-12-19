# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from functools import cache
from pathlib import Path

import numpy as np

from hfmodem.shrike import onair, p4longtx, p4robustlongtx
from hfmodem.tests.evidence import require_input
from hfmodem.tests.shrike.test_p4turn import FS


@cache
def field(seconds):
    # Rule 3 / A11 IAB: packet identity includes status and the complete
    # data field, even when a later copy uses another header or form.
    rows = json.loads(require_input(Path(__file__).parent / 'fixtures/p4-ladder-1215.json').read_text())
    row = rows[str(seconds)]
    return bytes.fromhex(row['payload']), row['status']


@cache
def long_window(seconds, level, *, repeat=False, snr=None):
    data, status = field(seconds)
    pcm = (p4robustlongtx.robust_long(data, status, level, repeat=repeat, fs=FS)
           if level < 5 else p4longtx.long_packet(data, status, repeat=repeat,
                                                 fs=FS, speedlevel=level))
    pcm = onair._trim_silence(pcm)
    power = np.dot(pcm, pcm) / np.count_nonzero(pcm)
    pcm = pcm * (.12 / np.sqrt(power))
    audio = np.zeros(round(3.52 * FS))
    start = round(.12 * FS)
    audio[start:start + len(pcm)] = pcm
    if snr is not None:
        rng = np.random.default_rng(20261216 if snr == 15 else 20261215)
        audio += rng.normal(0, .12 * 10**(-snr / 20), len(audio))
    audio = audio.astype(np.float32)
    audio.flags.writeable = False
    return audio
