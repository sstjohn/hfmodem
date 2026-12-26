# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Exact sign and tone sequences of the draft."""
from hashlib import sha256

import numpy as np
import pytest

from hfmodem.kite import draft, patterns


def digest(rows):
    return sha256(np.asarray(rows, dtype=np.int8).tobytes()).hexdigest()


@pytest.mark.parametrize('air,first,modes,preambles,chips', [
    (draft.WIDE, 0, 14,
     '3dcbe54bdcff13464fb2c2b0191c704a94cd2d25e0e886382afda7b0962d1e4b',
     'ffc2f7f8e28d100bca7850876d1d094d9ad32eca5125f55618cca6229d12db2e'),
    (draft.NARROW, 3, 13,
     '0939845794d86beda145f0afa9fc5ff3805b478434342f1f91384c5edbeb6dc6',
     '06f67e83b9080ada898b303b81c1e3dfc0e61aafbb6683db42428e874dcbf045'),
], ids=['wide', 'narrow'])
def test_signs(air, first, modes, preambles, chips):
    assert digest([air.data_preamble, air.control_preamble]) == preambles
    assert air.chips.keys() == {(m, v) for m in range(first, modes) for v in range(4)}
    assert digest([air.chips[key] for key in sorted(air.chips)]) == chips


def test_pattern_search(monkeypatch):
    batches = 0

    class CountingGenerator(np.random.Generator):
        def permuted(self, *args, **kwargs):
            nonlocal batches
            batches += 1
            return super().permuted(*args, **kwargs)

    monkeypatch.setattr(np.random, 'Generator', CountingGenerator)
    rows = patterns.generate()
    assert batches == 15
    assert rows.shape == (37, 8)
    assert sha256(rows.tobytes()).hexdigest() == patterns._DIGEST


def test_pattern_sources(tmp_path, monkeypatch):
    rows = draft.PATTERNS
    assert rows.shape == (37, 8)
    assert digest(rows) == '16e8c0d20a21b2fda258e1531619410d30e66a5140ec20c3e194598c0be93e7c'
    packaged = tmp_path / 'patterns.bin'
    monkeypatch.setattr(patterns, '_PACKAGED', packaged)
    monkeypatch.setenv('HFMODEM_KITE_CACHE', str(tmp_path / 'cache'))
    monkeypatch.setattr(patterns, 'generate', lambda: rows.astype(np.int8))
    np.testing.assert_array_equal(patterns.load(), rows)
    monkeypatch.setattr(patterns, 'generate', lambda: pytest.fail('unexpected pattern search'))
    np.testing.assert_array_equal(patterns.load(), rows)
    packaged.write_bytes(rows.astype(np.int8).tobytes())
    monkeypatch.setenv('HFMODEM_KITE_CACHE', str(tmp_path / 'empty'))
    np.testing.assert_array_equal(patterns.load(), rows)
    packaged.write_bytes(b'incomplete')
    with pytest.raises(ValueError, match='digest'):
        patterns.load()
