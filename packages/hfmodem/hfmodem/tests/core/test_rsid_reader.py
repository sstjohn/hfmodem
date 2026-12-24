# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The RSID reader against our own bursts. SNR is in 3000 Hz."""
import numpy as np
import pytest

from hfmodem.core import cwid, rsid
from hfmodem.lanner import rtty
from hfmodem.core.rsid_reader import RsidReader

FS = 48000


def _noise(n, snr_db, seed=1, amplitude=0.5):
    rms = np.sqrt(amplitude ** 2 / 2 / 10 ** (snr_db / 10) * (FS / 2) / 3000)
    return np.random.default_rng(seed).normal(scale=rms, size=n)


def _air(*bursts, seconds=4.0, snr_db=20.0, seed=1):
    x = _noise(round(seconds * FS), snr_db, seed)
    for at, sent in bursts:
        lo = round(at * FS)
        x[lo:lo + len(sent)] += sent
    return x


def _read(x, chunk=4800, span=(200, 4000)):
    reader = RsidReader(FS, *span)
    out = [r for i in range(0, len(x), chunk) for r in reader.push(x[i:i + chunk])]
    return out + reader.flush()


@pytest.mark.parametrize("code, centre", [(1, 412.0), (39, 1501.7), (172, 1800.0), (263, 2944.3)])
def test_a_burst_is_named_and_placed(code, centre):
    [r] = _read(_air((1.0, rsid.audio(code, centre))))
    assert (r["modem"], r["protocol"], r["kind"], r["grade"]) == (
        "rsid", "RSID", rsid.MODES[code], "confirmed")
    assert r["t"] == pytest.approx(1.0, abs=0.02)
    assert r["centre_hz"] == pytest.approx(centre, abs=1.5)
    assert r["level_dbfs"] == pytest.approx(-9.0, abs=0.5)


@pytest.mark.parametrize("code", [450, 570, 1171, 2118])
def test_an_extended_code_is_read_once_and_nothing_beside_it(code):
    [r] = _read(_air((0.7, rsid.audio(code, 1500)), seconds=6))
    assert (r["kind"], r["grade"]) == (rsid.EXTENDED[code], "confirmed")
    assert r["t"] == pytest.approx(0.7, abs=0.02)


def test_an_escape_with_nothing_after_it_names_no_mode():
    sent = rsid.audio(450, 1500)[:round(15 * rsid.SYMBOL_S * FS)]
    [r] = _read(_air((0.7, sent), seconds=6))
    assert (r["kind"], r["grade"]) == ("ESCAPE", "tentative")


def test_arriving_a_little_at_a_time_no_part_of_a_burst_reads_as_another_code():
    for code in (*list(rsid.MODES)[::9], *list(rsid.EXTENDED)[::12]):
        rows = _read(_air((0.3, rsid.audio(code, 1500)), seconds=5), 960)
        assert [r["kind"] for r in rows] == [(rsid.MODES | rsid.EXTENDED)[code]]


def test_minus_14_db_reads():
    read = [_read(_air((1.0, rsid.audio(code, 900 + 100 * k)), snr_db=-14, seed=k))
            for k, code in enumerate((1, 39, 72, 137, 263))]
    assert [[r["kind"] for r in rows] for rows in read] == [
        ["BPSK31"], ["RTTY-45"], ["OLIVIA-8-500"], ["THOR-8"], ["END"]]


def test_three_lost_tones_do_not_lose_the_burst():
    sent = rsid.audio(39, 1500).copy()
    sent[round(4 * rsid.SYMBOL_S * FS):round(7 * rsid.SYMBOL_S * FS)] = 0
    [r] = _read(_air((1.0, sent)))
    assert r["kind"] == "RTTY-45" and "12 of 15" in r["detail"]


def test_two_bursts_at_once_are_both_read():
    rows = _read(_air((1.0, rsid.audio(1, 800)), (1.4, rsid.audio(39, 2200))))
    assert [(r["kind"], round(r["centre_hz"], -1)) for r in rows] == [
        ("BPSK31", 800), ("RTTY-45", 2200)]


@pytest.mark.parametrize("span, read", [((1420, 1580), []), ((1400, 1600), ["RTTY-45"]),
                                        ((300, 6000), ["RTTY-45"])])
def test_a_window_of_any_width(span, read):
    x = _air((1.0, rsid.audio(39, 1503)))
    assert [r["kind"] for r in _read(x, span=span)] == read


def test_a_burst_is_said_before_its_mode_begins():
    reader = RsidReader()
    x = _air((1.0, rsid.audio(39, 1500)))
    said = next(i for i in range(0, len(x), 480) if reader.push(x[i:i + 480]))
    assert said / FS < 1.0 + 20 * rsid.SYMBOL_S


def test_the_chunks_it_arrives_in_change_nothing():
    x = _air((1.0, rsid.audio(39, 1500)), snr_db=0)
    assert _read(x, 1000) == _read(x, 4801) == _read(x, len(x))


@pytest.mark.parametrize("sound", ["noise", "silence", "carrier", "cw", "rtty", "half"])
def test_what_is_not_a_burst_is_not_read(sound):
    n = 20 * FS
    if sound == "silence":
        x = np.zeros(n)
    else:
        x = _noise(n, 20)
        sent = {"noise": np.zeros(1),
                "carrier": 0.5 * np.sin(2 * np.pi * 1500 * np.arange(n) / FS),
                "cw": cwid.audio("CQ CQ DE W9SSJ W9SSJ K", tone_hz=1500),
                "rtty": rtty.modulate("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789 " * 2,
                                      mark_hz=1585, space_hz=1415),
                "half": rsid.audio(39, 1500)[:round(8 * rsid.SYMBOL_S * FS)]}[sound][:n]
        x[:len(sent)] += sent
    assert _read(x) == []
