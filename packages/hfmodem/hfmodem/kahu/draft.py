# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF's 0.1.0-beta.1 air interface as numbers."""
from math import gcd
from typing import NamedTuple

import numpy as np

RATE = 48_000
BASE_RATE = 8_000
CENTRE_HZ = 1500
SNR_BANDWIDTH_HZ = 2400


class Level(NamedTuple):
    waveform: str
    modulation: str
    rate: str
    frame_bytes: int
    payload_bytes: int
    seconds: float
    entry_snr_db: float


LEVELS = (
    Level('R0', 'MFSK', '1/4', 32, 22, 7.981, -12.0),
    Level('R1', 'MFSK', '1/4', 32, 22, 4.215, -9.0),
    Level('R1', 'MFSK', '1/3', 32, 22, 3.529, -8.0),
    Level('R1', 'MFSK', '1/2', 32, 22, 2.801, -6.5),
    Level('R1', 'MFSK', '2/3', 32, 22, 2.437, -4.5),
    Level('Slice', 'QPSK', '1/3', 180, 170, 5.853, -3.0),
    Level('Slice', 'QPSK', '1/2', 180, 170, 4.125, -0.5),
    Level('Long', 'QPSK', '1/4', 180, 170, 1.892, 2.0),
    Level('Long', 'QPSK', '1/2', 180, 170, 1.092, 6.5),
    Level('Normal', 'QPSK', '1/3', 180, 170, 1.376, 2.5),
    Level('Normal', 'QPSK', '1/2', 180, 170, .968, 5.5),
    Level('Normal', 'QPSK', '2/3', 180, 170, .776, 8.0),
    Level('Normal', '8PSK', '2/3', 180, 170, .584, 12.0),
    Level('Normal', '16QAM', '2/3', 180, 170, .488, 13.5),
    Level('Normal', '16QAM', '3/4', 180, 170, .440, 15.5),
    Level('Normal', '64QAM', '3/4', 180, 170, .368, 20.5),
    Level('Normal', '64QAM', '5/6', 180, 170, .344, 23.5),
)

NUMEROLOGY = {
    'Normal': (160, 32, 49, 44, 4, 12, 3, 4),
    'Long': (320, 80, 97, 80, 2, 12, 3, 4),
    'Slice': (160, 32, 13, 176, 18, 6, 3, 2),
}
CODED_BITS = {'5/6': 1728, '3/4': 1920, '2/3': 2160, '1/2': 2880, '1/3': 4320, '1/4': 5760}
GF_SYMBOLS = {'1/4': 205, '1/3': 156, '1/2': 104, '2/3': 78}
BITS_PER_CELL = {'QPSK': 2, '8PSK': 3, '16QAM': 4, '64QAM': 6}


def m32(value):
    value = np.asarray(value, dtype=np.uint32)
    with np.errstate(over='ignore'):
        value ^= value >> np.uint32(16)
        value *= np.uint32(0x7FEB352D)
        value ^= value >> np.uint32(15)
        value *= np.uint32(0x846CA68B)
    return value ^ (value >> np.uint32(16))


def m64(value):
    with np.errstate(over='ignore'):
        value = np.asarray(value, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


class SplitMix:
    def __init__(self, state):
        self.state = state

    def next(self):
        value = int(m64(self.state))
        self.state = (self.state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        return value


def golden(size, symmetric=False):
    target = round(.61803398875 * size)
    if not symmetric:
        while gcd(target, size) != 1:
            target += 1
        return target
    for distance in range(size):
        for candidate in ((target + distance,) if distance == 0 else (target + distance, target - distance)):
            if 0 < candidate < size and gcd(candidate, size) == 1:
                return candidate
    raise ValueError(size)


def crc16(data, initial=0xFFFF):
    remainder = initial
    for byte in bytes(data):
        remainder ^= byte << 8
        for _ in range(8):
            remainder = ((remainder << 1) ^ (0x1021 if remainder & 0x8000 else 0)) & 0xFFFF
    return remainder


def crc32(data):
    remainder = 0xFFFFFFFF
    for byte in bytes(data):
        remainder ^= byte
        for _ in range(8):
            remainder = (remainder >> 1) ^ (0xEDB88320 if remainder & 1 else 0)
    return remainder ^ 0xFFFFFFFF


def constellation(name):
    bits = BITS_PER_CELL[name]
    labels = np.arange(1 << bits)
    if name == 'QPSK':
        return ((1 - 2 * (labels >> 1)) + 1j * (1 - 2 * (labels & 1))) / np.sqrt(2)
    if name == '8PSK':
        order = np.array([0, 1, 3, 2, 6, 7, 5, 4])
        phase = np.empty(8)
        phase[order] = np.arange(8)
        return np.exp(1j * (np.pi / 8 + phase * np.pi / 4))
    half = bits // 2
    axis_labels = np.arange(1 << half)
    binary = np.array([next(p for p in range(1 << half) if p ^ (p >> 1) == label)
                       for label in axis_labels])
    axis = 2 * binary - ((1 << half) - 1)
    scale = np.sqrt(10 if bits == 4 else 42)
    return (axis[labels >> half] + 1j * axis[labels & ((1 << half) - 1)]) / scale
