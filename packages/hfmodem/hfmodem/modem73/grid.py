# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Carrier labels, pilot signs and frame metadata."""
from functools import cache

import numpy as np

from hfmodem.core.fec import ConvCode, Puncture

CONV = ConvCode(7, (0x79, 0x5B))
PUNCTURE = Puncture(((1, 1, 0), (1, 0, 1)))
REVERSE = np.array([int(f"{i:07b}"[::-1], 2) for i in range(128)])
ALPHABET = " - /0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TAIL = 0xf0f0f0f0f0f0


def station(call):
    if not call.isascii() or not 1 <= len(call) <= 9 or not call.strip(" -"):
        raise ValueError("invalid call")
    value = 0
    for ch in call.upper():
        value = value * 40 + ALPHABET.index(ch)
    return value


def callsign(value):
    return "".join(ALPHABET[value // 40**i % 40] for i in range(8, -1, -1)).lstrip()


@cache
def signs(poly, seed, count):
    shift = poly.bit_length() - 2
    out = np.empty(count, np.int8)
    for i in range(count):
        bit = seed >> shift
        out[i] = 1 - 2 * bit
        seed = (seed << 1) ^ (poly * bit)
    return out


@cache
def anchors(width):
    rotation = np.exp(1j * np.pi * np.arange(width)**2 / width)
    return tuple(rotation * signs(0x331, s, width) for s in (1, 214, 97))


@cache
def pilots(width):
    return signs(0x163, 89 if width == 8 else 1, 343 * width).reshape(-1, width)


SYNC = signs(0x331, 214, 320)
PILOTS = signs(0x43, 1, 89 * 64).reshape(-1, 64)
WALSH = np.array([[(-1)**(s & t).bit_count() for t in range(64, 128)] for s in range(128)])
MASKS = np.stack([signs(0x163, s, 256) for s in range(128)])


@cache
def bins(row):
    pilot = np.arange(64) * 5 + (4 + row * 3) % 5
    return pilot, np.delete(np.arange(320), pilot)


@cache
def alphabet(width):
    labels = np.arange(1 << width)[:, None] >> np.arange(width)[::-1] & 1
    a, b, c, d = (1 - 2 * np.pad(labels, ((0, 0), (0, 4 - width)))).T
    angle = (2 - a) * np.pi / 8
    points = (a, (a + 1j*b)/np.sqrt(2), b*np.cos(angle) + 1j*c*np.sin(angle),
              (a*(2+c) + 1j*b*(2+d))/np.sqrt(10))
    return labels, points[width - 1]


@cache
def packing(width, count):
    if width != 3:
        return [(width, slice(None), np.arange(count*width).reshape(-1, width))]
    widths = np.full(count, 3)
    widths[10::11] = 2
    offsets = widths.cumsum() - widths
    return [(w, widths == w, offsets[widths == w, None] + np.arange(w)) for w in (3, 2)]
