# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Single-carrier bursts at 2,400 and 400 baud."""
from functools import cache
from zlib import crc32

import numpy as np
from scipy.signal import firwin, upfirdn

from hfmodem.core.rates import CARD_RATE_HZ
from . import fec
from .air import Beacon, Header
from .format import GEARS, crc24, pack

BAUD = (2400, 400)
FRONT = (1056, 1232)
UW = (32, 16)
_RINGS = {
    4: ((4, 12), (1, 2.85), (0, 1, 3, 2)),
    5: ((4, 12, 16), (1, 2.72, 4.87), (3, 0, 1, 5, 2, 6, 7, 4)),
    6: ((4, 12, 20, 28), (1, 2.65, 4.35, 6.10),
        (0, 4, 8, 10, 14, 2, 3, 11, 15, 6, 7, 1, 9, 13, 12, 5)),
    7: ((8, 16, 24, 32, 48), (1, 2.15, 3.35, 4.65, 6.20),
        (9, 21, 1, 25, 31, 5, 3, 11, 10, 8, 24, 20, 7, 15, 14, 13, 12, 28, 30, 29,
         23, 22, 6, 4, 0, 16, 17, 19, 18, 26, 27, 2)),
}


@cache
def points(bits):
    if bits == 1:
        return np.array([1., -1.], complex)
    if bits == 2:
        return np.array([-1-1j, -1+1j, 1-1j, 1+1j]) / np.sqrt(2)
    out = np.empty(1 << bits, complex)
    if bits == 3:
        k = np.arange(8)
        out[k ^ (k >> 1)] = np.exp(1j * np.pi * (2*k + 1) / 8)
        return out
    counts, radii, labels = _RINGS[bits]
    quadrant = np.concatenate([r * np.exp(2j*np.pi * (np.arange(c//4) + .5) / c)
                               for c, r in zip(counts, radii)])
    out.reshape(4, -1)[:, labels] = [quadrant, -quadrant.conj(), quadrant.conj(), -quadrant]
    return out / np.sqrt(np.mean(abs(out)**2))


def symbols(bits, width):
    labels = bits.reshape(-1, width) @ (1 << np.arange(width)[::-1])
    z = points(width)[labels]
    if width == 1:
        z[1::2] *= 1j
    return z


@cache
def preamble(narrow):
    state, mask = (0x5a, 0x71) if narrow else (0xa5, 0x1d)
    out = np.empty(256, complex)
    for i in range(out.size):
        out[i] = (1j ** (i % 4)) * (-1 if state & 1 else 1)
        state = state >> 1 | ((state & mask).bit_count() & 1) << 7
    return out


@cache
def unique(narrow):
    n = UW[narrow]
    return np.exp(-5j * np.pi * np.arange(n)**2 / n)


def _blocks(z, width, narrow):
    data = z.reshape(-1, width)
    return np.hstack((data, np.broadcast_to(unique(narrow), (len(data), UW[narrow])))).ravel()


def _bits(raw):
    return np.unpackbits(np.frombuffer(raw, np.uint8))


def header_bits(head, narrow):
    return fec.encode(_bits(pack(head, narrow))[None, :]).ravel()[fec.order(576, 0)]


def payload_bits(g, rv, payload):
    raw = _bits(payload + crc32(payload).to_bytes(4, 'big'))
    info = np.pad(raw, (0, -len(raw) % g.k)).reshape(-1, g.k)
    sent = fec.encode(info, rv).ravel()
    fill = -len(sent) % (g.bits * g.data)
    return np.concatenate((sent[fec.order(len(sent), rv + 1)], fec.filler(rv)[:fill]))


def train(head, narrow, payload=None):
    prefix = symbols(header_bits(head, narrow), 1)
    parts = [preamble(narrow), unique(narrow), _blocks(prefix, 24 if narrow else 96, narrow)]
    if payload is not None:
        g = GEARS[head.gear]
        data = symbols(payload_bits(g, head.rv, payload), g.bits)
        parts.append(_blocks(data, g.data, narrow))
    return np.concatenate(parts)


def acknowledgement(body9, robust):
    if len(body9) != 9 or body9[0] & 0xf0 != 0xa0:
        raise ValueError('invalid short acknowledgement')
    body = bytes([(body9[0] & ~4) | (4 if robust else 0)]) + body9[1:]
    k = 384 if robust else 288
    info = np.pad(_bits(body + crc24(body)), (0, k - 96))
    word = fec.encode(info[None, :])[0]
    sent = np.concatenate((word[:96], word[k:]))
    z = symbols(sent[fec.order(len(sent), 0)], 1 if robust else 2)
    return np.concatenate((preamble(True), unique(True), _blocks(z, 24, True)))


@cache
def pulse(narrow, sps):
    """Unit-energy root raised cosine, including the two removable singularities."""
    a = .18 if narrow else .15
    t = np.arange(-12*sps, 12*sps + 1) / sps
    h = (1-a) * np.sinc((1-a)*t) + 4*a / np.pi * np.cos(np.pi*(1+a)*t)
    den = 1 - (4*a*t)**2
    edge = np.isclose(den, 0)
    h[~edge] /= den[~edge]
    phase = np.pi / (4*a)
    h[edge] = a/np.sqrt(2) * ((1+2/np.pi)*np.sin(phase) + (1-2/np.pi)*np.cos(phase))
    return h / np.linalg.norm(h)


_LOWPASS = firwin(121, .18, window=('kaiser', 8.))


def modulate(z, narrow, hz, peak_dbfs=-1.5):
    sps = 19200 // BAUD[narrow]
    base = upfirdn(pulse(narrow, sps), z, up=sps)
    count = (len(z) + 24) * (CARD_RATE_HZ // BAUD[narrow])
    envelope = upfirdn(_LOWPASS, np.pad(base, (0, sps - 1)), up=5, down=2)[30:30 + count]
    samples = (envelope * np.exp((2j*np.pi*hz/CARD_RATE_HZ) * np.arange(count))).real
    return (samples * (10**(peak_dbfs/20) / np.max(abs(samples)))).astype(np.float32)


def capacity(gear, blocks):
    """Bytes that fit in this many blocks of a full codeword transmission."""
    g = GEARS[gear]
    return max(0, min(blocks, 255) * g.bits * g.data // 576 * (g.k // 8) - 4)


def _size(g, rv, length):
    blocks = g.blocks(length, rv)
    if blocks > 255:
        raise ValueError('more than 255 blocks')
    return blocks


def seconds(gear, rv, length):
    g = GEARS[gear]
    count = FRONT[g.narrow] + (g.data + UW[g.narrow]) * _size(g, rv, length)
    return count / BAUD[g.narrow]


def burst(call, gear, rv, sequence, payload, *, hz=1500.):
    g = GEARS[gear]
    if not 0 <= sequence <= 65535:
        raise ValueError('invalid sequence')
    head = Header(call, gear, rv, sequence, len(payload), _size(g, rv, len(payload)))
    return modulate(train(head, g.narrow, payload), g.narrow, hz)


def beacon(call, count, flags, dbm, grid, *, narrow, hz=1500.):
    head = Beacon(call, count, flags, dbm, grid)
    return modulate(train(head, narrow), narrow, hz)


def short_ack(body9: bytes, *, robust, hz=1500.):
    return modulate(acknowledgement(body9, robust), True, hz)
