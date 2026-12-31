# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest

from hfmodem.modem73 import grid, polar, wave
from hfmodem.modem73.format import MODES, choices


def test_catalogue():
    assert len(MODES) == 102
    assert sum(m.size for m in MODES.values() if m.key.startswith("M")) == 144
    for m in MODES.values():
        if m.n:
            np.testing.assert_array_equal(np.sort(polar.gather(m.n)), np.arange(m.n))
            data = np.arange(m.size, dtype=np.uint8).tobytes()
            bits = polar.encode(data, m.n)
            word = polar.transform(bits[np.argsort(polar.gather(m.n))])
            assert np.count_nonzero(word) == np.count_nonzero(word[polar.positions(m.n, 8*m.size+32)])


@pytest.mark.parametrize("key", ["M3", "R12", "R8", "O144", "O16", "O32", "O48"])
def test_frame(key):
    mode = MODES[key]
    y = wave.encode(key, b"hello", "n0call")
    assert y.shape == (mode.samples,)
    assert np.max(abs(y)) <= 1
    if key.startswith("O"):
        tail = wave.encode(key, b"hello", "N0CALL", postamble=True)
        assert len(tail) == len(y) + 19520
        np.testing.assert_allclose(y[:-160], tail[:len(y)-160], atol=1e-6)


def test_station():
    assert grid.callsign(grid.station("k9a-1/b")) == "K9A-1/B"
    for invalid in ("", "----", "AA:", "1234567890"):
        with pytest.raises(ValueError):
            grid.station(invalid)


def test_choices():
    assert [m.key for m in choices("O17", long=True)] == ["O144", "O16", "O17", "O145"]
    assert [m.key for m in choices("R10")] == ["R12", "R11", "R10"]
    assert [m.key for m in choices("R3")] == ["R8", "R3"]


@pytest.mark.parametrize("native", ["0", "1"])
def test_list_recovery(monkeypatch, native):
    monkeypatch.setenv("HFMODEM_NATIVE", native)
    data = bytes(range(32))
    bits = polar.encode(data, 512)
    soft = 1 - 2.*bits
    soft[:30] *= -.3
    assert polar.decode(soft, len(data)) == data
    assert polar.decode(np.zeros(1024), len(data)) is None


def test_path_order():
    soft = np.random.default_rng(67).normal(size=256).astype(np.float32)
    frozen = np.ones(len(soft), bool)
    frozen[polar.positions(256, 72)] = False
    words, parents, costs = polar._paths(soft[None], frozen, np.zeros(1), 32)
    assert not parents.any()
    assert words.shape == (32, 256)
    if polar.polar_list:
        raw = polar.polar_list(soft, frozen.tobytes(), 32)
        assert words[costs.argsort()].tobytes() == raw


@pytest.mark.parametrize("key,length,prefix,reference", [
    ("R12", 26176, "c6426c566ac242a7edd00e61",
     [-.83486938, -.43922138, -.31571230, .76078188, -.33579057, .44157007, -.57284546]),
    ("M3", 211968, None,
     [.03041676, -.05625566, .07589916, .09889191, .12214420, .13703670, .17066346]),
    ("O16", 52480, "d2bab2a98f6b12d43b0f90d5",
     [-.11180340, -.50311530, .54594994, .86254865, -.53307945, -.44193491, -.48552847]),
])
def test_transmission(key, length, prefix, reference):
    m = MODES[key]
    data = b"test packet".ljust(m.size, b"\0")
    if prefix:
        word = np.packbits(polar.encode(data, m.n), bitorder="little")
        assert word[:12].tobytes() == bytes.fromhex(prefix)
    else:
        tones = wave.symbols(m, data, "")
        assert tones[:22].tolist() == [0, 31]*4 + [8, 24, 4, 0, 0, 0, 13, 0, 0, 0, 2, 0, 0, 0]
    y = wave.encode(key, data, "K9ABC")
    assert len(y) == length
    np.testing.assert_allclose(y[np.arange(1, 8)*length//8], reference, atol=4e-6)
