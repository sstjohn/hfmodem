# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The Reed-Solomon identifier as it is sent."""
import numpy as np
import pytest

from hfmodem.core import rsid

FS = 48000
ALL = rsid.MODES | rsid.EXTENDED


@pytest.mark.parametrize("code, tones", [
    (1, "008a9a182b923b1"), (6, "002e4e62c84ca86"), (39, "097f06ee1898617"),
    (263, "8a3ecc5171e5837"), (2118, "fd67f544cede5c6")])
def test_codes_spell_the_tones_fldigi_sends(code, tones):
    assert "".join(f"{s:x}" for s in rsid.symbols(code)) == tones


def test_no_two_codes_share_more_than_two_tones():
    words = np.array([rsid.symbols(code) for code in range(4096)])
    for i in range(0, 4096, 97):
        assert np.sort((words == words[i]).sum(axis=1))[-2] <= 2


def test_every_assigned_code_has_one_name():
    assert not rsid.MODES.keys() & (rsid.EXTENDED.keys() | {0, rsid.ESCAPE})
    assert len(set(ALL.values())) == len(ALL)


def _tones(x, centre, count, fs=FS):
    """The strongest tone in each symbol, or None where there is silence."""
    out = []
    for k in range(count):
        lo, hi = round(k * rsid.SYMBOL_S * fs), round((k + 1) * rsid.SYMBOL_S * fs)
        t = np.arange(lo, hi) / fs
        hz = centre + (np.arange(16) - rsid.CENTRE_TONE) * rsid.SPACING_HZ
        p = np.abs(np.exp(-2j * np.pi * hz[:, None] * t) @ x[lo:hi])
        out.append(int(p.argmax()) if p.max() > 1 else None)
    return out


@pytest.mark.parametrize("fs", [9600, FS])
def test_the_burst_is_its_code_about_the_centre_and_then_silence(fs):
    x = rsid.audio(39, 1503.5, fs)
    assert len(x) == round(20 * rsid.SYMBOL_S * fs)
    assert _tones(x, 1503.5, 20, fs) == [*rsid.symbols(39), *[None] * 5]


def test_an_extended_code_follows_the_escape():
    x = rsid.audio(2118, 1500)
    assert _tones(x, 1500, 45) == [*rsid.symbols(rsid.ESCAPE), *[None] * 10,
                                   *rsid.symbols(2118), *[None] * 5]


def test_the_burst_has_no_clicks():
    x = rsid.audio(39, 1500, amplitude=1.0)[:round(rsid.SYMBOLS * rsid.SYMBOL_S * FS)]
    assert np.abs(x).max() <= 1
    assert abs(x[0]) < 1e-2 and abs(x[-1]) < 1e-2
    assert np.abs(np.diff(x)).max() < 2 * np.pi * 1600 / FS * 1.05


@pytest.mark.parametrize("code", [0, rsid.ESCAPE, 16, 4095])
def test_a_code_nobody_was_assigned_is_refused(code):
    with pytest.raises(ValueError):
        rsid.audio(code, 1500)
