# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A WWV-style minute to send: carrier, ticks, tones, time code and a call in Morse."""
from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import numpy as np
from scipy import signal

from hfmodem.core import cwid
from hfmodem.melierax import frame

RATE = 12000
CARRIER_HZ = 1500.0
SPAN_HZ = (300.0, 2700.0)
CALL_AT_S = 46
LEAD_S, TAIL_S = 0.1, 0.25
_RAMP = RATE // 200
_LEVEL_S = {"hole": 0.0, "zero": 0.2, "one": 0.5, "mark": 0.8}
SECOND = dt.timedelta(seconds=1)


def minute(at: dt.datetime, *, station="WWV", call="", hour_hz: float | None = None,
           **code) -> np.ndarray:
    """One minute of programme audio, 1.0 at full modulation."""
    hz = frame.TICKS_HZ[station]
    t = np.arange(60 * RATE) / RATE
    whole, second = t.astype(int), t % 1
    x = 0.4 * np.sin(2 * np.pi * (600 if at.minute % 2 else 500) * t) * (t < 45)
    if call:
        morse = cwid.audio(call, fs=RATE, amplitude=0.4)[:(60 - CALL_AT_S) * RATE]
        x[CALL_AT_S * RATE:][:len(morse)] += morse
    on = np.array([_LEVEL_S[s] for s in frame.symbols(at, **code)])[whole]
    x += np.where(second < on, 0.18, 0.04) * np.sin(2 * np.pi * frame.CODE_HZ * t)
    x *= (second > 0.030) & (second < 0.990)
    dut1 = code.get("dut1", 0)
    doubled = range(1, 1 + dut1) if dut1 > 0 else range(9, 9 - dut1)
    tick = (second < frame.TICK_S) & ~np.isin(whole, (0, 29, 59))
    tick |= (second >= 0.1) & (second < 0.1 + frame.TICK_S) & np.isin(whole, list(doubled))
    x += tick * np.sin(2 * np.pi * hz * second)
    return x + (t < 0.8) * np.sin(2 * np.pi * (hz if at.minute else hour_hz or hz) * t)


def audio(start: dt.datetime, seconds: float, **kw) -> np.ndarray:
    first = start.replace(second=0, microsecond=0)
    skip = round((start - first).total_seconds() * RATE)
    count = round(seconds * RATE)
    x = [minute(first + dt.timedelta(minutes=k), **kw)
         for k in range(-(-(skip + count) // (60 * RATE)))]
    return np.concatenate(x)[skip:skip + count]


def usb(x: np.ndarray) -> np.ndarray:
    """Programme audio on a carrier, as the audio of a USB transmitter."""
    t = np.arange(len(x)) / RATE
    y = 0.5 * (1 + x) * np.cos(2 * np.pi * CARRIER_HZ * t)
    y = signal.fftconvolve(y, signal.firwin(401, SPAN_HZ, pass_zero=False, fs=RATE), "same")
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(_RAMP) / _RAMP)
    y[:_RAMP] *= ramp
    y[-_RAMP:] *= ramp[::-1]
    return y


def call_ends(call: str) -> int:
    return CALL_AT_S + int(np.ceil(cwid.duration(call))) if call else CALL_AT_S


def overs(start: dt.datetime, stop: dt.datetime, longest_s: float,
          call: str = "") -> Iterator[tuple[dt.datetime, float]]:
    """Whole seconds from `start` to `stop` in keyed stretches of at most `longest_s`.

    A stretch ends just after a short code pulse, never inside the call, so the
    radio unkeys and keys again before the next tick and no pulse is lost.
    """
    while start < stop:
        room = int(longest_s - LEAD_S - TAIL_S)
        if (stop - start).total_seconds() <= room:
            yield start, (stop - start).total_seconds()
            return
        for n in range(room, 0, -1):
            at = start + n * SECOND
            if (frame.symbols(at)[at.second] == "zero"
                    and not CALL_AT_S - 1 <= at.second < call_ends(call)):
                break
        else:
            n = max(room, 1)
        yield start, n + TAIL_S
        start += (n + 1) * SECOND


def over(start: dt.datetime, seconds: float, **kw) -> np.ndarray:
    """The transmitter audio of one stretch, `LEAD_S` of carrier ahead of `start`."""
    lead = dt.timedelta(seconds=LEAD_S)
    return usb(audio(start - lead, seconds + LEAD_S, **kw))
