# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K9AJC BW500 level 3, session 20261216T054431152323Z, 05:55:44Z.

The fixture covers 05:55:37Z–05:55:45Z, concatenating the recorded samples
across a 720-sample capture gap as in the original receive-window replay.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core.wav import source
from hfmodem.kestrel.arq import phy
from hfmodem.tests.evidence import require_input


FIXTURE = (Path(__file__).with_name('fixtures')
           / 'k9ajc-20261216T055544Z-bw500-level3.flac')


def test_recorded_over_level_and_decode():
    rate, pcm = wavfile.read(source(require_input(FIXTURE)))
    assert rate == 48000 and pcm.ndim == 1 and pcm.dtype == np.int16
    assert len(pcm) == 383280
    audio = pcm.astype(np.float64) / 32768
    read = phy.decode_level(audio, '500', 3)
    assert read is not None and read.level == 3
    assert len(read.frames) == read.located == 1 and not read.lost
    assert phy.fit_hint(read.control) == 0
    assert phy.host_sn('500', 3, read.quality) == pytest.approx(6.8, abs=1.0)
    assert read.frames[0] == bytes.fromhex(
        '34203c56573e14f6000000000000000000000000000000000000000000000000000582')
