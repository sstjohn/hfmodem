# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""D5: marker bit 0 as stock keys it. HB9AK's SL3 traffic keys status parity;
K4MCK's SL2 entry keys 0 at status 0x19, which the bridge copies and ordinary
P2 does not. One SL2 field cannot tell level from entry from link, so the
ordinary path is left alone and the disagreement is held as a strict xfail."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import coding, onair, p2rx, p3acquire, pactor2, robust, session

FS = 48000
FIXTURES = Path(__file__).with_name("fixtures")
STOCK = {
    "hb9ak": (
        "hb9ak-055246-p2-cycle-14s.wav", 0.0, 1.2, 0.0, 5, 2,
        "82c1fa3c3c1e1e0f8f87c7c3e3e1f1f078783c3c1e1e0f8f87c7c3e3e1f1f07819f4df",
    ),
    "k4mck": (
        "k4mck-0925-kiwi-robust-p3.wav", 2.4, 3.5, 82.0, 2, 1,
        "0f0f2a3ab44512320f8f87c7c3e31958eb",
    ),
}


def _stock(name):
    filename, start, stop, offset, k, level, hex_field = STOCK[name]
    pcm = session.load_wav(str(FIXTURES / filename), FS)
    pcm = pcm[round(start * FS):round(stop * FS)]
    if offset:
        pcm = p3acquire.compensate(pcm, offset)
    got = p2rx.decode_expected_burst(pcm, FS)
    assert got is not None
    t, path, field, _bin = got
    marks = [m for m in p2rx.find_markers(pcm, FS, .90)
             if m[4] >= p2rx.MARKER_ARM]
    mark = max(marks, key=lambda m: m[4])
    assert abs(mark[0] - t) < 1 / p2rx.ACQ_RATE
    assert (mark[2], mark[5], path.level, path.n_symbols) == (k, True, level, 72)
    assert field == bytes.fromhex(hex_field)
    assert coding.crc16(field[:-2]) == int.from_bytes(field[-2:], "little")
    assert field[-3] == 0x19
    return path, field, k, mark[5]


@pytest.fixture(scope="module")
def stock():
    return {name: _stock(name) for name in STOCK}


def _marker(wave):
    pcm = np.pad(wave, (FS // 10, FS // 5))
    marks = [m for m in p2rx.find_markers(pcm, FS, .90)
             if m[4] >= p2rx.MARKER_ARM]
    assert len(marks) == 1
    return marks[0][2], marks[0][5]


def _ordinary(path, field, swapped):
    waves = []
    tx = SimpleNamespace(
        _note_counter=lambda status: None,
        _tx_p2=lambda wave, what, *, swapped: waves.append(wave),
        host=None, p4_probe=None, refused=False,
    )
    used = onair.RadioTx._p2_burst(tx, path, field[:-3], field[-3], swapped=swapped)
    assert used == path.crc_bytes - 3
    wave, = waves
    return wave


OPEN_BIT = {"hb9ak": 0, "k4mck": 1}
"""What ordinary P2 keys against each stock field, XOR the stock marker. The
K4MCK bit is the open D5 question; settling it changes this table."""


@pytest.mark.parametrize("tape", STOCK)
def test_data_burst_marker_matches_decoded_stock(stock, tape):
    path, field, k, swapped = stock[tape]
    assert _marker(pactor2.data_burst(field, path, swapped=swapped)) == (k ^ OPEN_BIT[tape], swapped)


@pytest.mark.parametrize("tape", STOCK)
def test_ordinary_tx_marker_matches_decoded_stock(stock, tape):
    path, field, k, swapped = stock[tape]
    assert _marker(_ordinary(path, field, swapped)) == (k ^ OPEN_BIT[tape], swapped)


def test_bridge_marker_matches_decoded_stock(stock):
    path, field, k, swapped = stock["k4mck"]
    bridge = robust.Bridge("K4MCK", 0)
    assert bridge.status == field[-3]
    bridge.prepare()
    wave, _ = bridge.packets[swapped]
    got = p2rx.decode_expected_burst(np.pad(wave, (FS // 10, FS // 5)), FS)
    assert got is not None and got[1:3] == (path, field)
    assert _marker(wave) == (k, swapped)


@pytest.mark.parametrize("swapped", [False, True])
def test_two_tx_paths_differ_only_in_bit0_on_the_callsign(stock, swapped):
    path, field, k, _ = stock["k4mck"]
    bridge = robust.Bridge("K4MCK", 0)
    bridge.prepare()
    wave, _ = bridge.packets[swapped]
    assert _marker(wave) == (k, swapped)
    assert _marker(_ordinary(path, field, swapped)) == (k ^ 1, swapped)
