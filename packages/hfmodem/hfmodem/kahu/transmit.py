# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF bursts into 48 kHz audio."""
from math import ceil
from typing import NamedTuple

import numpy as np
from scipy.signal import firwin, hilbert

from . import draft, fec, mfsk, ofdm

class Burst(NamedTuple):
    level: int
    user: int
    extra: int | None
    frames: tuple[bytes, ...]
    spans: tuple[tuple[int, int], ...] = ()
    control: bytes | None = None


def seconds(burst: Burst) -> float:
    """The burst's duration without synthesising it."""
    _validate(burst)
    if len(burst.frames) == 1 and not burst.spans:
        return draft.LEVELS[burst.level].seconds
    if burst.level < 5:
        symbol = .028 if burst.level == 0 else .014
        count = 48 if burst.extra is not None else 64
        count += sum(draft.GF_SYMBOLS[draft.LEVELS[burst.level].rate] for _ in burst.frames)
        return .448 + count * symbol + .001
    numerology = draft.LEVELS[burst.level].waveform
    n, cp, _, a_ms, header_symbols, *_ = draft.NUMEROLOGY[numerology]
    header_symbols *= 2 if burst.extra is not None else 1
    data = _ofdm_data_symbols(burst)
    taps = 1681 if numerology == 'Slice' else 481
    base = round(a_ms * 8) + (1 + header_symbols + data) * (n + cp) + 16
    return (base * 6 + taps - 1) / draft.RATE


def wave(burst: Burst, slice=0) -> np.ndarray:
    """A burst as float32 audio at 48 kHz, a slice waveform where the receiver wants it."""
    _validate(burst)
    out = _mfsk_wave(burst) if burst.level < 5 else _ofdm_wave(burst)
    if slice and draft.LEVELS[burst.level].waveform == 'Slice':
        out = _place_slice(out, slice)
    peak = np.max(np.abs(out), initial=1)
    return (out * (.92 / max(peak, .92))).astype(np.float32)


def _place_slice(audio, token):
    shift = (0, -800, 800)[token]
    return np.real(hilbert(audio) * np.exp(2j * np.pi * shift * np.arange(len(audio)) / draft.RATE))


def _validate(burst):
    if not 0 <= burst.level < len(draft.LEVELS):
        raise ValueError('level must be 0..16')
    if not 0 <= burst.user <= 0xFFFF:
        raise ValueError('user must be a 16-bit word')
    if burst.extra is not None and not 0 <= burst.extra <= 0xFFFF:
        raise ValueError('extra must be a 16-bit word or None')
    expected = draft.LEVELS[burst.level].frame_bytes
    if burst.extra is not None and (burst.frames or burst.control is not None):
        raise ValueError('a tiny message has no data')
    if burst.control is not None:
        if burst.frames:
            raise ValueError('a control burst has no frames')
        if len(burst.control) != 32:
            raise ValueError('a control frame is 32 bytes')
        if burst.level < 5:
            raise ValueError('a control burst uses OFDM')
    if any(len(frame) != expected for frame in burst.frames):
        raise ValueError(f'level {burst.level} frames are {expected} bytes')
    if burst.spans:
        if burst.level < 5:
            raise ValueError('HARQ spans use OFDM')
        if len(burst.spans) != len(burst.frames):
            raise ValueError('need one HARQ span per frame')
        if any(not 0 <= first < 5760 or not 0 < count <= 5760
               for first, count in burst.spans):
            raise ValueError('HARQ spans must lie in the 5760-bit mother code')
    if not burst.frames and burst.extra is None and burst.control is None:
        raise ValueError('a burst needs data or a tiny message')


def _tone_symbols(burst):
    level = draft.LEVELS[burst.level]
    mode = level.waveform
    count = 48 if burst.extra is not None else 64
    header = mfsk.header_values(mode, burst.user,
                                extra=burst.extra,
                                data_bits=None if burst.extra is not None else
                                sum(draft.GF_SYMBOLS[level.rate] * 5 for _ in burst.frames))
    yield from zip(mfsk.preamble(), [48] * 16)
    yield from zip(mfsk.bins(header, 0, 48 if mode == 'R0' else 32),
                   [48 if mode == 'R0' else 32] * count)
    at = count
    for frame in burst.frames:
        values = mfsk.data_values(fec.gf_encode(fec.frame_symbols(frame), level.rate))
        bins = mfsk.bins(values, at, 48 if mode == 'R0' else 32)
        yield from zip(bins, [48 if mode == 'R0' else 32] * len(bins))
        at += len(values)


def _mfsk_wave(burst):
    mode = draft.LEVELS[burst.level].waveform
    sizes = [1344] * 16 + [1344 if mode == 'R0' else 672] * (
        (48 if burst.extra is not None else 64)
        + len(burst.frames) * draft.GF_SYMBOLS[draft.LEVELS[burst.level].rate])
    symbols = list(_tone_symbols(burst))
    frequencies = [
        draft.CENTRE_HZ + (tone - (count - 1) / 2) * (
            50 if at < 16 or mode == 'R0' else draft.RATE / size)
        for at, ((tone, count), size) in enumerate(zip(symbols, sizes))
    ]
    hz = np.concatenate([np.full(size, frequency) for frequency, size in zip(frequencies, sizes)])
    edge = 0
    glide = 48
    for before, after, size in zip(frequencies, frequencies[1:], sizes):
        edge += size
        ramp = (1 - np.cos(np.pi * (np.arange(glide) + .5) / glide)) / 2
        hz[edge:edge + glide] = before + (after - before) * ramp
    phase = 2 * np.pi * np.cumsum(hz) / draft.RATE
    out = np.cos(phase)
    tail = np.cos(phase[-1] + 2 * np.pi * frequencies[-1] * np.arange(1, 49) / draft.RATE)
    tail *= (1 + np.cos(np.pi * (np.arange(48) + .5) / 48)) / 2
    return np.concatenate([out, tail])


def _ofdm_data_symbols(burst):
    if not burst.frames and burst.control is None:
        return 0
    numerology = draft.LEVELS[burst.level].waveform
    cells = len(ofdm.data_cells(numerology, 1 + draft.NUMEROLOGY[numerology][4]))
    modulation = 'QPSK' if burst.control is not None else draft.LEVELS[burst.level].modulation
    return ceil(len(_ofdm_coded_bits(burst)) / (cells * draft.BITS_PER_CELL[modulation]))


def _ofdm_coded_bits(burst):
    if burst.control is not None:
        information = np.unpackbits(np.frombuffer(burst.control, np.uint8))
        return fec.binary_code(16).encode(information)
    level = draft.LEVELS[burst.level]
    words = [fec.binary_code().encode_word(
        np.unpackbits(np.frombuffer(frame, np.uint8))).reshape(66, 90)[2:].ravel()
             for frame in burst.frames]
    if not burst.spans:
        return np.concatenate([word[:draft.CODED_BITS[level.rate]] for word in words])
    return np.concatenate([
        word[(first + np.arange(count)) % len(word)]
        for word, (first, count) in zip(words, burst.spans)
    ])


def _symbol(grid, n, cp):
    carriers = len(grid)
    bins = np.zeros(n, complex)
    first = -(carriers - 1) // 2
    bins[np.arange(first, first + carriers) % n] = grid
    useful = np.fft.ifft(bins) * n
    return np.concatenate([useful[-cp:], useful])


def _a_wave(numerology):
    n, _, carriers, a_ms, *_ = draft.NUMEROLOGY[numerology]
    indexes, values = ofdm.preamble_carriers(numerology, 'A')
    frequency = (indexes - (carriers - 1) / 2) * draft.BASE_RATE / n
    when = np.arange(round(a_ms * 8))
    out = np.exp(2j * np.pi * np.outer(when, frequency) / draft.BASE_RATE) @ values
    out /= np.sqrt(len(indexes))
    ramp = (1 - np.cos(np.pi * (np.arange(16) + .5) / 16)) / 2
    out[:16] *= ramp
    return np.sqrt(2 * carriers) * out


def _ofdm_wave(burst):
    level = draft.LEVELS[burst.level]
    numerology = level.waveform
    n, cp, carriers, _, header_count, *_ = draft.NUMEROLOGY[numerology]
    output = [_a_wave(numerology)]
    indexes, values = ofdm.preamble_carriers(numerology, 'B')
    b = np.zeros(carriers, complex)
    b[indexes] = values
    output.append(np.sqrt(2) * _symbol(b, n, cp))

    data_count = _ofdm_data_symbols(burst)
    modulation = 'QPSK' if burst.control is not None else level.modulation
    constellation = ('QPSK', '8PSK', '16QAM', '64QAM').index(modulation)
    gain = 3 if modulation == 'QPSK' else 2 if modulation == '8PSK' else 0
    header = ofdm.header_bits(numerology, constellation, data_count, burst.user,
                              burst.level <= 12 or burst.control is not None,
                              gain, extra=burst.extra)
    header_count *= 2 if burst.extra is not None else 1
    at = 0
    for symbol_number in range(1, 1 + header_count):
        grid = ofdm.pilots(numerology, symbol_number)
        cells = np.flatnonzero(grid == 0)
        labels = header[at:at + 2 * len(cells)].reshape(-1, 2) @ np.array([2, 1])
        grid[cells] = draft.constellation('QPSK')[labels]
        output.append(_symbol(grid, n, cp))
        at += 2 * len(cells)

    if burst.frames or burst.control is not None:
        coded = _ofdm_coded_bits(burst)
        cells_per_symbol = len(ofdm.data_cells(numerology, 1 + draft.NUMEROLOGY[numerology][4]))
        labels = ofdm.data_labels(coded, modulation, cells_per_symbol)
        points = draft.constellation(modulation)[labels]
        at = 0
        for symbol_number in range(1 + draft.NUMEROLOGY[numerology][4],
                                   1 + draft.NUMEROLOGY[numerology][4] + data_count):
            grid = ofdm.pilots(numerology, symbol_number)
            cells = np.flatnonzero(grid == 0)
            one = points[at:at + len(cells)]
            if burst.level <= 12 or burst.control is not None:
                one = np.fft.fft(one) / np.sqrt(len(one))
            grid[cells] = one * 10 ** ((2.25 if modulation == 'QPSK' else 1.5) / 20)
            output.append(_symbol(grid, n, cp))
            at += len(cells)
    base = np.concatenate([*output, output[-1][-16:]])
    taps = firwin(1681 if numerology == 'Slice' else 481,
                  370 if numerology == 'Slice' else 1600, window='blackman', fs=draft.RATE)
    raised = np.zeros(len(base) * 6, complex)
    raised[::6] = base
    raised = np.convolve(raised, taps, 'full') * 6
    when = np.arange(len(raised))
    return (raised * np.exp(2j * np.pi * draft.CENTRE_HZ * when / draft.RATE)).real
