# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The IRS answers a break-in T (SL5), S (SL3) or P (SL1) by its grade: the mean
phase error of the burst's 80 steps on both carriers, off the nearest quadrant
point after the common offset, plus 0.185 degrees per dB of carrier imbalance.
T needs 1.94 or less. Gateways answered our quasi-RRC changeovers P 348, S 44,
T 2 times; the stock station on monitor-20261218T161743Z drew T on 8 of 9.

The grade here demodulates with the stock pulse read off that monitor tape, at
0.1 T steps, independently of the pulse the renderer keys."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from hfmodem.shrike import modem, placement
from hfmodem.tests.evidence import require_input

FIXTURES = Path(__file__).parent / "fixtures"
FD, T, TONES = 12000, 0.01, (1080.0, 1920.0)
T_GRADE = 1.94
STOCK_PULSE = (1.0, .933, .728, .433, .184, .052, -.009, -.038, -.029, -.007,
               .004, .011, .014, .006, -.002, -.003, -.006, -.004, -.002, .001, 0.0)


def _stock(t):
    return np.interp(np.abs(t) / T * 10, np.arange(len(STOCK_PULSE)), STOCK_PULSE,
                     right=0.0)


def _fit(y, f, c, n):
    t = np.arange(len(y)) / FD
    cols = []
    for i in range(n):
        g = _stock(t - c - i * T)
        cols += [g * np.cos(2 * np.pi * f * t), -g * np.sin(2 * np.pi * f * t)]
    a = np.array(cols).T
    sol, *_ = np.linalg.lstsq(a, y, rcond=None)
    return sol[0::2] + 1j * sol[1::2], float(np.sum((y - a @ sol) ** 2))


def _carrier(y, f):
    """The carrier's pulses from its first, at the timing that explains most."""
    t = np.arange(len(y)) / FD
    env = np.abs(np.convolve(y * np.exp(-2j * np.pi * f * t), np.ones(120), "same"))
    onset = np.flatnonzero(env > 0.5 * np.percentile(env, 90))[0] / FD
    n = int(len(y) / FD / T) + 2
    grid = onset - 0.02 + np.arange(0, 0.02, 4 / FD)
    best = grid[np.argmin([_fit(y, f, c, n)[1] for c in grid])]
    fine = best + np.arange(-4, 5) / FD
    z, _ = _fit(y, f, fine[np.argmin([_fit(y, f, c, n)[1] for c in fine])], n)
    a = np.abs(z)
    first = int(np.flatnonzero(a > 0.5 * np.median(a[a > 0.3 * a.max()]))[0])
    return z[first:first + 81]


def grade(audio, fs):
    y = resample_poly(audio, FD, fs)
    zs = [_carrier(y, f) for f in TONES]
    steps = np.concatenate([np.angle(z[1:] / z[:-1]) for z in zs])
    bias = np.angle(np.sum(np.exp(4j * steps))) / 4
    err = np.degrees(np.abs(np.angle(np.exp(4j * (steps - bias))) / 4))
    level = [np.median(np.abs(z)) for z in zs]
    return float(err.mean() + 0.185 * abs(20 * np.log10(level[0] / level[1])))


def _render(cfg=None, swapped=False):
    audio = placement.changeover_packet(b"\x1e\x1e\x1e", 0x10, swapped=swapped, cfg=cfg)
    return np.concatenate([np.zeros(2400), audio, np.zeros(2400)])


def _wav(name):
    fs, x = wavfile.read(require_input(FIXTURES / name))
    return x.astype(float) / 32768, fs


@pytest.mark.parametrize("swapped", (False, True))
def test_changeover_render_grades_t(swapped):
    assert grade(_render(swapped=swapped), placement.spec.SAMPLE_RATE) <= T_GRADE / 2


def test_quasi_rrc_render_grades_past_t():
    # The render that drew P 348 times: no channel at all, and still past T.
    assert grade(_render(placement.protocol_config()), placement.spec.SAMPLE_RATE) > T_GRADE


def test_recorded_bad_burst_grades_worse_than_the_render():
    # K4MSU 2026-12-18 06:55Z TX[52], as handed to the transmitter; answered P.
    bad = grade(*_wav("k4msu-1218-tx52-breakin-p.wav"))
    assert bad > T_GRADE
    assert bad > 2 * grade(_render(), placement.spec.SAMPLE_RATE)


def test_stock_break_in_grades_t_on_tape():
    # Station A at 118.45 s on monitor-20261218T161743Z, resumed at SL5.
    assert grade(*_wav("monitor-1218-stock-breakin-118s.wav")) <= T_GRADE


def test_changeover_keys_its_pulse_reference_on_the_control_clock():
    """The changeover's pulse 0 sits where the control it replaces would have:
    the lead `_p3_breakin_audio` reserves is the narrow pulse's centre, and the
    stock pulse peaks at the same tap as the control's."""
    from hfmodem.shrike.staged_runtime import StagedPactorRuntime

    centre = int(np.argmax(placement.changeover_config().pulse()))
    assert centre == int(np.argmax(placement.protocol_config().pulse()))
    s = StagedPactorRuntime(mycall="W9SSJ")
    for swapped in (False, True):
        audio, lead = s.tx._p3_breakin_audio(b"\x1e\x1e\x1e", 0x10, swapped)
        assert lead == centre - placement.leading_trim(audio)
        t = np.arange(len(audio)) / 48000
        tone = TONES[1] if swapped else TONES[0]
        env = np.abs(np.convolve(audio * np.exp(-2j * np.pi * tone * t),
                                 np.ones(48), "same"))
        first = np.flatnonzero(env > 0.5 * env.max())[0]
        peak = first + int(np.argmax(env[first:first + 240]))
        assert peak - placement.leading_trim(audio) == pytest.approx(lead, abs=48)


def test_narrow_pulse_is_the_stock_shape():
    p = modem.narrow_pulse(480)
    c = int(np.argmax(p))
    for k, v in enumerate(STOCK_PULSE[:7]):
        assert p[c + 48 * k] == pytest.approx(v, abs=0.1)
