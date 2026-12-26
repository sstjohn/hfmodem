# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.goshawk.codec import code
from hfmodem.goshawk.dictionary import load
from hfmodem.goshawk.modes import MODES, label_order, points
from hfmodem.goshawk.session import Session
from hfmodem.goshawk.transfer import supported


def test_ready_before_contact():
    assert all(supported(rec, 2) for rec in range(53))
    caches = (points, label_order, code, load)
    for fn in caches:
        fn.cache_clear()
    Session()
    misses = [fn.cache_info().misses for fn in caches]
    assert misses == [5, 7, 7, 1]
    for rec in (23, 25, 27, 28, 29, 38, 39):
        mode = MODES[rec]
        z = points(mode.alphabet)
        assert z.shape == (1 << mode.q,)
        assert np.mean(abs(z)**2) == pytest.approx(1., abs=3e-5)
        label_order(mode.alphabet, mode.k/mode.n)
        code(mode)
    load()
    assert [fn.cache_info().misses for fn in caches] == misses
