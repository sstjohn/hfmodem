# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Paths between two Aether HF stations, and short names for their frames."""
import numpy as np

from hfmodem.kite import draft, transmit
from hfmodem.kite.receiver import Receiver

KINDS = {kind.name: kind for kind in draft.TONE_KINDS}


def tone_wave(kind, payload, version=0, follows=0):
    return transmit._tone_wave(transmit.Frame(kind, payload, version), follows)


def ofdm_wave(air, mode, payload, version=0, follows=0):
    """`mode` None for a control frame."""
    kind = air.control if mode is None else air.modes[mode]
    return transmit.ofdm_wave(transmit.Frame(kind, payload, version, air), follows)


def frames(samples, *airs):
    """Everything in complex samples at 8 kHz."""
    receiver = Receiver(draft.RATE, airs=airs or tuple(draft.AIRS))
    return receiver.take(samples) + receiver.flush()


def tone_frames(samples):
    return [frame for frame in frames(samples) if frame.kind in KINDS]


def ofdm_frames(samples, width):
    return [frame for frame in frames(samples, width) if frame.kind not in KINDS]


def through(wave, snr_db, rng, *, lead=1500, tail=1500, offset_hz=0., rays=((1., 0),)):
    """A path's rays, offset and noise, the SNR as the draft states it."""
    out = np.zeros(lead + len(wave) + tail, complex)
    for gain, delay in rays:
        out[lead + delay:lead + delay + len(wave)] += gain * wave
    out *= np.exp(2j * np.pi * offset_hz * np.arange(len(out)) / draft.RATE)
    power = 10 ** (-snr_db / 10)
    scale = np.sqrt(power * draft.RATE / draft.SNR_BANDWIDTH_HZ / 2)
    return out + scale * (rng.normal(size=len(out)) + 1j * rng.normal(size=len(out)))


def audio(samples, rate, centre=draft.AUDIO_CENTRE_HZ):
    """Real audio at `rate` from the complex samples."""
    from scipy.signal import resample_poly
    up = rate // draft.RATE
    wide = resample_poly(samples, up, 1)
    return (wide * np.exp(2j * np.pi * centre * np.arange(len(wide)) / rate)).real
