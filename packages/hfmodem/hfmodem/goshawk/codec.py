# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Codeword interface. Soft bits are log odds in favour of zero."""
from functools import cache
from binascii import crc_hqx
from zlib import crc32

import numpy as np

from .binary import Parity, Polar
from .symbols import Symbols
from .modes import bits


def crc(data, width, poly, initial):
    reg = initial
    for value in data:
        top = (reg >> (width-1)) ^ int(value)
        reg = ((reg << 1) & ((1 << width)-1)) ^ (poly if top else 0)
    return reg


def unpack(payload):
    return np.unpackbits(np.frombuffer(payload, 'B'))


def checksum(payload, width):
    if width == 32:
        return crc32(payload)
    if width == 16:
        return crc_hqx(payload, 65535)
    return crc(unpack(payload), 24, 0xb2b117, 0xffffff)


@cache
def scramble(position):
    state = 1 + position*2654435761 % 511
    seq = np.empty(3200, 'B')
    for i in range(len(seq)):
        seq[i] = value = ((state >> 8) ^ (state >> 4)) & 1
        state = (state*2 + value) & 511
    return seq


@cache
def code(mode):
    return {'parity': Parity, 'tone': Symbols, 'polar': Polar}[mode.code](mode)


def encode(mode, payload, mask=0, position=0, version=0):
    if len(payload) > mode.size:
        raise ValueError('Payload too large')
    payload = payload.ljust(mode.size, b'\0')
    data = np.zeros(mode.k, 'B')
    data[:8*mode.size] = unpack(payload)
    data[8*mode.size:8*mode.size+mode.check] = bits(mask ^ checksum(payload, mode.check), mode.check)
    return code(mode).encode(data ^ scramble(position)[:mode.k], version)


def decode(mode, observation, position=0):
    data = code(mode).decode(observation) ^ scramble(position)[:mode.k]
    raw = np.packbits(data).tobytes()
    payload = raw[:mode.size]
    check = int.from_bytes(raw[mode.size:mode.size+mode.check//8], 'big')
    return payload, check ^ checksum(payload, mode.check)
