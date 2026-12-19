# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

import numpy as np

from hfmodem.shrike import p4oracle
from hfmodem.tests.shrike.test_n9vc_links import _load
from hfmodem.tests.shrike.test_p1_robust_0926 import FS

HOLD_Y27, HOLD_CS1 = "kb5lzk-0926-1342-hold-y27", "ve3kpg-0926-1409-hold-cs1"


def _pieces(name):
    meta, x, fs = _load(name)
    return meta, np.split(x, len(meta["slots"])), fs


def test_a_word_behind_our_carrier_is_read_by_its_tail():
    """1342: KB5LZK keyed Y27 while we still keyed packet 1, and the hold's
    window past our mute holds only its tail, which the scan cannot see."""
    meta, pieces, fs = _pieces(HOLD_Y27)
    for piece in pieces:
        assert p4oracle.word_scan(piece, fs) == []
        hit, = p4oracle.word_tail(piece, fs)
        assert hit.word == "Y27" and hit.score > 0.99, hit
        onset = meta["cut_s"][0] + (hit.first_chip / FS)
        assert abs(onset - meta["onset_after_boundary_s"]) < 0.01, onset
    meta, x, fs = _load("ve3kpg-0926-1228-answers")
    for word in meta["words"]:
        at = round((word["at_s"] - 0.05) * fs)
        hit, = p4oracle.word_tail(x[at:at + round(0.35 * fs)], fs)
        assert hit.word == word["word"], (hit, word)
        assert abs((hit.first_chip / FS) - 0.05) < 0.01, hit


def test_the_tail_reader_names_nothing_in_repeat_requests():
    """1409: VE3KPG's CS1 in the same window, six holds of it."""
    _, pieces, fs = _pieces(HOLD_CS1)
    assert [p4oracle.word_tail(piece, fs) for piece in pieces] == [[]] * len(pieces)
    noise = np.random.default_rng(1409).standard_normal(20 * fs).astype(np.float32)
    assert all(p4oracle.word_tail(noise[a:a + round(0.3 * fs)], fs) == []
               for a in range(0, noise.size - fs, fs // 4))
