# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF OFDM bit and carrier mapping."""
from math import ceil

import numpy as np

from . import draft

_HEADER_GENERATORS = tuple(int(value, 8) for value in
                           ('14623', '10771', '17567', '10433', '13351', '17265', '15237', '17221'))
_HEADER_XOR = {
    ('Normal', False): 0x0000, ('Normal', True): 0xB7E1,
    ('Long', False): 0x5A0F, ('Long', True): 0xE45B,
    ('Slice', False): 0x6E3A, ('Slice', True): 0x1BC7,
}


def pilots(numerology, grid_symbol):
    _, _, carriers, _, _, step, shift, period = draft.NUMEROLOGY[numerology]
    indexes = np.arange(carriers)
    used = (indexes % step == shift * (grid_symbol % period)) | (indexes == carriers - 1)
    values = np.zeros(carriers, complex)
    key = ((grid_symbol * carriers + indexes).astype(np.uint32) ^ np.uint32(0x5EED1E75))
    values[used] = np.where(draft.m32(key[used]) & 1, -4 / 3, 4 / 3)
    return values


def data_cells(numerology, grid_symbol):
    return np.flatnonzero(pilots(numerology, grid_symbol) == 0)


def data_labels(bits, modulation, cells=44):
    bits = np.asarray(bits, np.uint8)
    width = draft.BITS_PER_CELL[modulation]
    size = ceil(len(bits) / (cells * width)) * cells * width
    source = np.pad(bits, (0, size - len(bits)))
    indexes = np.arange(size, dtype=np.uint32)
    source ^= ((draft.m32(indexes * np.uint32(0x9E3779B9) ^ np.uint32(0x4865726D)) >> 7) & 1).astype(np.uint8)
    sent = np.empty(size, np.uint8)
    sent[(draft.golden(size) * np.arange(size)) % size] = source
    return (sent.reshape(-1, width) @ (1 << np.arange(width)[::-1])).astype(np.uint8)


def recover_bits(labels, modulation, bit_count):
    width = draft.BITS_PER_CELL[modulation]
    labels = np.asarray(labels)
    sent = ((labels[:, None] >> np.arange(width)[::-1]) & 1).astype(np.uint8).ravel()
    source = sent[(draft.golden(len(sent)) * np.arange(len(sent))) % len(sent)]
    indexes = np.arange(len(source), dtype=np.uint32)
    source ^= ((draft.m32(indexes * np.uint32(0x9E3779B9) ^ np.uint32(0x4865726D)) >> 7) & 1).astype(np.uint8)
    return source[:bit_count]


def recover_llr(points, modulation, bit_count, noise=1.):
    width = draft.BITS_PER_CELL[modulation]
    constellation = draft.constellation(modulation)
    labels = np.arange(len(constellation))
    noise = np.maximum(np.asarray(noise, float), 1e-12)
    distance = np.abs(np.asarray(points)[:, None] - constellation[None, :]) ** 2 / noise[..., None]
    sent = np.empty((len(points), width))
    for bit in range(width):
        one = (labels >> (width - 1 - bit)) & 1 == 1
        sent[:, bit] = distance[:, one].min(1) - distance[:, ~one].min(1)
    sent = sent.ravel()
    indexes = np.arange(len(sent), dtype=np.uint32)
    source = sent[(draft.golden(len(sent)) * np.arange(len(sent))) % len(sent)]
    scramble = ((draft.m32(indexes * np.uint32(0x9E3779B9)
                            ^ np.uint32(0x4865726D)) >> 7) & 1).astype(bool)
    source[scramble] *= -1
    return source[:bit_count]


def _convolution(bits, generators, constraint):
    bits = np.asarray(bits, np.uint8)
    register = sum(int(bit) << (constraint - 2 - at) for at, bit in enumerate(bits[-(constraint - 1):]))
    out = np.empty((len(bits), len(generators)), np.uint8)
    for at, bit in enumerate(bits):
        register = ((register << 1) | int(bit)) & ((1 << constraint) - 1)
        out[at] = [(register & generator).bit_count() & 1 for generator in generators]
    return out


def header_bits(numerology, constellation, symbols, user, dft_spread, gain, sparse=False, extra=None):
    header_only = extra is not None
    if header_only:
        information = (extra >> 4) << 20 | user << 4 | extra & 15
    else:
        information = ((constellation << 30) | (symbols << 20) | (user << 4)
                       | (int(dft_spread) << 3) | (gain << 1) | int(sparse))
    raw = information.to_bytes(4, 'big')
    check = draft.crc16(raw) ^ _HEADER_XOR[numerology, header_only]
    bits = np.unpackbits(np.frombuffer(raw + check.to_bytes(2, 'big'), np.uint8))
    coded = _convolution(bits, _HEADER_GENERATORS, 13).T.ravel()
    slots = 360 if numerology == 'Slice' else 352
    copies = 2 if header_only else 1
    out = np.empty(copies * slots, np.uint8)
    for copy in range(copies):
        start = copy * slots
        positions = np.arange(start, start + slots)
        values = coded[positions % len(coded)]
        values ^= ((draft.m32(positions.astype(np.uint32) * np.uint32(0x9E3779B9)
                              ^ np.uint32(0x65734844)) >> 7) & 1).astype(np.uint8)
        out[start + (draft.golden(slots) * np.arange(slots)) % slots] = values
    return out


def preamble_carriers(numerology, which):
    _, _, carriers, _, _, *_ = draft.NUMEROLOGY[numerology]
    if which == 'B':
        indexes = np.arange(carriers)
        return indexes, np.exp(1j * np.pi * indexes ** 2 / carriers)
    q = {'Normal': 4, 'Long': 5, 'Slice': 2}[numerology]
    centered = np.arange(carriers) - (carriers - 1) // 2
    indexes = np.flatnonzero(centered % q == 0)
    return indexes, np.exp(1j * np.pi * np.arange(len(indexes)) ** 2 / len(indexes))
