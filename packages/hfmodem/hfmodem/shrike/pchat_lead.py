# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR chat message lead: a robust copy of a message or broadcast, keyed ahead of its P1 envelope.

A station sends a directed message or a broadcast first as this lead, as a
RUP beacon leads a beacon, and its P1 type-3 envelope `rup.GAP_S` after the
lead ends, each field once. The lead is the RUP construction on a
quarter-length chirp: 24-chip Chu chirps at 75 Bd centred on 1500 Hz, a
reference chirp and RUP's 64-symbol DBPSK prefix (its own bytes) ahead of a
frame K=9 tail-biting coded and interleaved one row per byte.

The frame carries a type-4 envelope: the type-3 one's sender and aux (`ALL`
for a broadcast, the called station for a message), its body raw UTF-8
rather than Base64, and a check over `4|sender|aux|body`. Whatever the
sender's buffer held pads it, then come the envelope's length, little-endian,
and a CRC-16/CCITT-FALSE over the rest. An envelope of up to 40 bytes goes in
a 44-byte frame as DBPSK, 769 symbols (10.25 s); one of up to 82 bytes in an
86-byte frame as Gray-coded DQPSK, 753 symbols (10.04 s). NC3Z sent both on
14120 kHz, 2026-12-19. A message too long for a lead keys its P1 envelope
alone.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from scipy import signal

from . import rup
from .coding import crc16
from .pchat_unproto import check_char, parse

CHIPS = 24
PREFIX = np.unpackbits(np.frombuffer(bytes.fromhex('121d12e2ede212e2'), np.uint8))
SIGNS = 1.0 - 2 * PREFIX
L = CHIPS * rup.RATE // 1800
#: Prefix decisions allowed wrong before a candidate goes to the decoder, as for RUP.
PREFIX_ERRORS = 12
#: Dibit per quadrant step of the differential phase.
GRAY = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}


@dataclass(frozen=True)
class Form:
    rows: int
    bits: int

    @property
    def symbols(self):
        return 1 + 64 + 16 * self.rows // self.bits

    @property
    def seconds(self):
        return self.symbols * L / rup.RATE


FORMS = (Form(44, 1), Form(86, 2))
SHORTEST = min(f.symbols for f in FORMS)


def frame(envelope: bytes, fill: bytes = b'') -> bytes:
    """The lead frame for a type-4 `envelope`, the smallest that holds it, padded with `fill` then zeros."""
    form = next((f for f in FORMS if 0 < len(envelope) <= f.rows - 4), None)
    if form is None:
        raise ValueError(f'a lead carries an envelope of 1-{FORMS[-1].rows - 4} bytes')
    data = (envelope + fill).ljust(form.rows - 4, b'\0')[:form.rows - 4]
    data += len(envelope).to_bytes(2, 'little')
    return data + crc16(data, 'ccitt-false').to_bytes(2, 'big')


def message_frame(data: bytes) -> bytes | None:
    """The lead frame that goes ahead of `data` when `data` is one checked type-3
    envelope whose type-4 form fits a lead."""
    message = parse(data, 0, 0)
    if message is None or message.type != b'3' or message.check_status != 'valid' or message.body is None:
        return None
    inner = b'|'.join((b'4', message.sender, message.fields[2], message.body))
    envelope = b'<' + inner + b'|' + check_char(inner) + b'>'
    return frame(envelope) if len(envelope) <= FORMS[-1].rows - 4 else None


def form_of(raw: bytes) -> Form:
    return next(f for f in FORMS if f.rows == len(raw))


def baseband(raw: bytes, fs: int) -> np.ndarray:
    form = form_of(raw)
    air = rup.air_bits(raw)
    if form.bits == 2:
        steps = np.exp(.5j * np.pi * np.array([GRAY[tuple(pair)] for pair in air.reshape(-1, 2)]))
    else:
        steps = 1. - 2 * air
    return rup.chirped(np.r_[1., np.cumprod(np.r_[SIGNS, steps])], fs, CHIPS)


def waveform(raw: bytes, fs: int = 48000) -> np.ndarray:
    """`raw` as USB audio centred on 1500 Hz; the keying path sets its level."""
    return rup.centred(baseband(raw, fs), fs)


@dataclass(frozen=True)
class Observation:
    raw: bytes
    first_sample: int
    end_sample: int
    snr_db: float
    source: str = ''
    epoch: int = 0

    @property
    def envelope(self) -> bytes | None:
        """The envelope the frame's length field names, when it is a whole type-4 one."""
        n = int.from_bytes(self.raw[-4:-2], 'little')
        data = self.raw[:n]
        return data if n <= len(self.raw) - 4 and re.fullmatch(rb'<4\|.*>', data, re.S) else None


def _symbols(c, at, n, tracked):
    """`n` matched symbols from `at`; `tracked` follows each symbol's peak by a
    nine-symbol running median, which rides a capture loss's step in time."""
    grid = at + np.arange(n) * L
    if not tracked:
        return c[grid]
    m = abs(c)
    lo = np.clip(grid - L // 2, 0, len(c) - L)
    offsets = np.array([int(np.argmax(m[i:i + L])) for i in lo]) + lo - grid
    smooth = np.array([np.median(offsets[max(0, k - 4):k + 5]) for k in range(n)]).astype(int)
    return c[np.clip(grid + smooth, 0, len(c) - 1)]


def _soft(symbols, form):
    products = symbols[1:] * symbols[:-1].conj()
    rotation = np.angle(np.sum(products[:64] * SIGNS))
    products = products * np.exp(-1j * rotation) / max(np.median(abs(products[:64])), 1e-20)
    prefix = np.real(products[:64])
    if form.bits == 1:
        return np.r_[prefix, np.real(products[64:])]
    body = products[64:] * np.exp(-.25j * np.pi)
    soft = np.empty(2 * len(body))
    soft[0::2], soft[1::2] = np.real(body), -np.imag(body)
    return np.r_[prefix, soft * np.sqrt(2)]


def observe(samples, fs=rup.FS, *, first_sample=0, source='', epoch=0, max_candidates=4):
    """Scan at most 16 seconds of audio, emitting only CRC-valid frames.

    Each symbol's chirp is matched, and adjacent matched symbols' products are
    correlated with the prefix's differential signs, so neither the carrier
    nor its phase need be known. Each form is read on the prefix's grid, then
    re-timed symbol by symbol when that fails."""
    x = np.asarray(samples, dtype=float)
    if fs not in (rup.FS, 48000) or x.ndim != 1 or len(x) > 16 * fs:
        raise ValueError('the lead reader expects up to 16 seconds of mono 12000 or 48000 Hz audio')
    if len(x) < SHORTEST * L * fs // rup.RATE or not np.all(np.isfinite(x)):
        return []
    z = rup._analytic(x, fs)
    c = signal.fftconvolve(z, rup._template(CHIPS).conj()[::-1], mode='valid')
    d = c[L:] * c[:-L].conj()
    kernel = np.zeros(63 * L + 1)
    kernel[::L] = SIGNS
    numerator = signal.fftconvolve(d, kernel[::-1], mode='valid')
    norm = signal.fftconvolve(abs(d), abs(kernel), mode='valid')
    quality = (abs(numerator) / np.maximum(norm, 1e-20))[:len(c) - (SHORTEST - 1) * L]
    peaks, _ = signal.find_peaks(np.r_[0, quality, 0], height=.3, distance=L)
    out, tried = [], []
    # Strongest first: digital silence correlates whatever leaks into it perfectly.
    for at in sorted(peaks - 1, key=lambda i: -abs(numerator[i])):
        if any(abs(at - t) < rup.RATE for t in tried):
            continue
        if len(tried) == max_candidates:
            break
        tried.append(at)
        prefix = _symbols(c, at, 65, False)
        products = prefix[1:] * prefix[:-1].conj()
        if np.count_nonzero((np.real(products * np.exp(-1j * np.angle(np.sum(products * SIGNS)))) < 0)
                            != PREFIX) > PREFIX_ERRORS:
            continue
        found = next(((form, blob) for form in FORMS if at + (form.symbols - 1) * L < len(c)
                      for tracked in (False, True)
                      if (blob := rup._body(np.clip(_soft(_symbols(c, at, form.symbols, tracked), form),
                                                    -6, 6), form.rows)) is not None), None)
        if found is None:
            continue
        form, blob = found
        coherence = float(np.clip(quality[at], 1e-6, 1 - 1e-6))
        begin = first_sample + round(at * fs / rup.RATE)
        out.append(Observation(blob, begin, begin + form.symbols * L * fs // rup.RATE,
                               float(10 * np.log10(coherence / (1 - coherence))), source, epoch))
    return sorted(out, key=lambda o: o.first_sample)
