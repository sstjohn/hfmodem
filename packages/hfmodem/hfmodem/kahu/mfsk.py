# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF MFSK coding and tone mapping."""
import numpy as np

from . import draft
from .ofdm import _convolution

_GENERATORS = tuple(int(value, 8) for value in ('42101', '77127', '60225', '42073', '64667'))
_INITIAL = {
    ('R0', True): 0xFFFF, ('R0', False): 0x1D0F,
    ('R1', True): 0xB4C8, ('R1', False): 0x6A39,
}


def preamble():
    return np.array([3 * pow(3, index, 17) - 2 for index in range(16)])


def header_values(mode, user, data_bits=None, extra=None):
    header_only = extra is not None
    body = user.to_bytes(2, 'big')
    if header_only:
        body += extra.to_bytes(2, 'big')
    else:
        body += b'\0\0' + (0x8000 | data_bits).to_bytes(2, 'big')
    body += draft.crc16(body, _INITIAL[(mode, header_only)]).to_bytes(2, 'big')
    coded = _convolution(np.unpackbits(np.frombuffer(body, np.uint8)), _GENERATORS, 15)
    values = coded @ (1 << np.arange(5))
    sent = np.empty(len(values), np.uint8)
    sent[(draft.golden(len(values), True) * np.arange(len(values))) % len(values)] = values
    return sent


def data_values(symbols):
    symbols = np.asarray(symbols, np.uint8)
    indexes = np.arange(len(symbols), dtype=np.uint64)
    values = symbols ^ (draft.m64(indexes ^ np.uint64(0x53594D425343524D)) % np.uint64(32)).astype(np.uint8)
    sent = np.empty(len(values), np.uint8)
    sent[(draft.golden(len(values), True) * np.arange(len(values))) % len(values)] = values
    return sent


def recover_likelihood(energy):
    """Return source-symbol likelihoods from hopped, interleaved tone energies."""
    energy = np.asarray(energy, float)
    count, tones = energy.shape
    indexes = np.arange(count, dtype=np.uint64)
    hops = (draft.m64(indexes ^ np.uint64(0x4D46534B484F5000)) % np.uint64(tones)).astype(int)
    values = energy[np.arange(count)[:, None], (hops[:, None] + np.arange(32)) % tones]
    source = values[(draft.golden(count, True) * np.arange(count)) % count]
    scramble = (draft.m64(np.arange(count, dtype=np.uint64)
                           ^ np.uint64(0x53594D425343524D)) % np.uint64(32)).astype(int)
    return source[np.arange(count)[:, None], np.arange(32) ^ scramble[:, None]]


def bins(values, first_symbol, count):
    indexes = np.arange(first_symbol, first_symbol + len(values), dtype=np.uint64)
    hops = (draft.m64(indexes ^ np.uint64(0x4D46534B484F5000)) % np.uint64(count)).astype(int)
    return (hops + values) % count
