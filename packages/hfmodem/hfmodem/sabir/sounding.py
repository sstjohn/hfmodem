# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Channel probes on the floor waveform: send one, read one, and measure the path it came by.

A decoded probe is a known signal, so the receiver can remodulate it and compare
each symbol with what arrived. That gives the signal-to-noise ratio in 3 kHz, how
deeply the path fades, and how fast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfmodem.sabir.arq import wire
from hfmodem.sabir.floor.mfsk import BASE_HZ, FS, GRID, SYM, FloorModem
from hfmodem.sabir.phy.modem import GUARD_HEAD, Phy

UNMEASURED, STEADY, SLOW, FAST = range(4)

_FLOOR = FloorModem()
_SYMBOLS = _FLOOR.n_symbols(wire.CONNECTIONLESS_BYTES)
#: One probe on the air, guards included.
DURATION_S = _FLOOR.duration_s(wire.CONNECTIONLESS_BYTES)
#: Symbols between the two looks at a tone that tell slow fading from fast: 0.26 s.
_APART = 12


@dataclass(frozen=True)
class Path:
    snr_db: float           # mean signal power over the noise in 3 kHz
    fade_db: float          # how far the weakest tenth of the probe falls below the mean
    #: Correlation of a tone with itself a quarter second later: near 1 when the path is slow.
    hold: float

    @property
    def fading(self) -> int:
        return STEADY if self.fade_db < 3 else SLOW if self.hold > 0.75 else FAST


def render(probe: wire.Probe) -> np.ndarray:
    """Real audio at 48 kHz."""
    return render_block(probe.pack())


def render_block(block: bytes) -> np.ndarray:
    if len(block) != wire.CONNECTIONLESS_BYTES:
        raise ValueError('expected one connectionless block')
    return Phy.to_audio(_FLOOR.transmit(block))


def hear(audio: np.ndarray) -> tuple[wire.Probe, Path, int] | None:
    """The probe in 48 kHz audio, the path it came by, and the sample after it."""
    found = hear_block(audio)
    if found and isinstance(found[0], wire.Probe):
        return found


def hear_block(audio: np.ndarray) -> tuple[wire.Probe | bytes, Path, int] | None:
    samples = Phy.from_audio(np.asarray(audio, dtype=np.float64))
    block, stats = _FLOOR.receive(samples, wire.CONNECTIONLESS_BYTES)
    if block is None:
        return None
    probe = block if block[0] == wire.GATEWAY else wire.Probe.unpack(block)
    if probe is None:
        return None
    start = stats["start"]
    end = start + _SYMBOLS * SYM
    return probe, _path(samples[start:end], _FLOOR.transmit(block)[GUARD_HEAD:][:_SYMBOLS * SYM], stats), end


def _path(heard, sent, stats) -> Path:
    t = np.arange(heard.size) / FS
    back = np.exp(-2j * np.pi * (stats["cfo_hz"] * t + 0.5 * stats["drift_hz_s"] * t ** 2))
    gain = np.mean((heard * back * sent.conj()).reshape(-1, SYM), axis=1)
    turn = np.angle(sent[SYM // 2 + 1::SYM] * sent[SYM // 2::SYM].conj()) * FS / (2 * np.pi)
    tone = np.round((turn - BASE_HZ) / GRID)
    noise = stats["noise"]                              # in one tone's bandwidth
    power = max(float(np.mean(np.abs(gain) ** 2)) - noise, 1e-3 * noise)
    level = np.convolve(np.abs(gain) ** 2, np.full(5, 0.2), mode="valid") - noise
    weakest = max(float(np.quantile(level, 0.1)), 0.01 * power)
    looks = [np.flatnonzero(tone[d:] == tone[:-d]) for d in (_APART - 1, _APART, _APART + 1)]
    pairs = np.concatenate([gain[i + d] * gain[i].conj() for i, d in zip(looks, (_APART - 1, _APART, _APART + 1))])
    hold = min(1., abs(np.mean(pairs)) / power) if pairs.size else 1.
    return Path(10 * np.log10(power / (noise * 3000 / GRID)), 10 * np.log10(power / weakest), hold)
