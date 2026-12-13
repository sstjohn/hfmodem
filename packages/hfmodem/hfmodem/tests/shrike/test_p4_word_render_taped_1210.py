# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`--p4-word-render stock` renders the Y27 head of a request body off the
body's carrier, as recorded bodies carry it: about +1.4 Hz, about +118 degrees
at the word's end, with the body itself unchanged. The default renders it on
the body's carrier; console `pactor --p4-mail --p4-word-render stock` flies
this for every word."""

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.shrike import p4breakintx

FS = 48000
WORD = round(.243 * FS)


def against_default(render):
    taped = hilbert(p4breakintx.changeover_packet(b'', 0x40, word_render=render))
    plain = hilbert(p4breakintx.changeover_packet(b'', 0x40))
    return taped * plain.conj()


def test_the_taped_render_offsets_the_head_and_leaves_the_body():
    z = against_default('stock')
    inner = slice(1000, WORD - 1000)
    phase = np.unwrap(np.angle(z[inner]))
    hz = np.polyfit(np.arange(WORD)[inner] / FS, phase, 1)[0] / (2 * np.pi)
    assert hz == pytest.approx(1.4, abs=.05)
    end = np.degrees(np.angle(z[WORD - 600:WORD - 100].mean()))
    assert 110 <= end <= 135
    assert abs(np.angle(z[WORD + 2000:WORD + 20000].mean())) < np.radians(1)

