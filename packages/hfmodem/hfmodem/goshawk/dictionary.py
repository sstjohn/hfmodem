# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Raw deflate with a constellation of three-letter matches."""
from functools import cache
from pathlib import Path
from struct import pack
import zlib

import numpy as np

SIZE, WIDTH = 4096, 729
PICTURE = Path(__file__).with_name('dictionary.png')
ALPHABET = b' etioansrlhducmpygfwv.b,k\nSCATIx"M2\'0BDFPRWq-HOjz(15:ELNUY!#$%&)*+/346789GJKQVXZ'
LETTERS = np.frombuffer(ALPHABET, np.uint8)
RANK = np.full(256, 80, np.intp)
RANK[LETTERS] = np.arange(80)
SIGNATURE = b'\x89PNG\r\n\x1a\n'
HEADER = pack('>IIBBBBB', WIDTH, WIDTH, 8, 2, 0, 0, 0)


def layout():
    y, x = np.divmod(np.arange(81), 9)
    cells = np.lexsort((np.arctan2(y-4, x-4), (y-4)**2 + (x-4)**2))
    b, c = np.divmod(np.arange(81**2), 81)
    pixels = np.argsort((b-40)**2 + (c-40)**2, kind='stable')
    pairs = np.argsort((b+1)*(c+1), kind='stable')
    return cells, pixels[np.argsort(pairs)]


def _check(ok):
    if not ok:
        raise ValueError('Damaged Data2G dictionary picture')


def _dots(data):
    _check(data.startswith(SIGNATURE))
    i = len(SIGNATURE)
    for name in (b'IHDR', b'tEXt', b'IDAT', b'IEND'):
        end = i+8+int.from_bytes(data[i:i+4], 'big')
        _check(end+4 <= len(data) and data[i+4:i+8] == name)
        _check(zlib.crc32(data[i+4:end]) == int.from_bytes(data[end:end+4], 'big'))
        body, i = data[i+8:end], end+4
        if name == b'IHDR':
            _check(body == HEADER)
        elif name == b'IDAT':
            length = WIDTH*(3*WIDTH+1)
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(body, length+1)
            except zlib.error as error:
                raise ValueError('Damaged Data2G dictionary picture') from error
            _check(decoder.eof and not decoder.unused_data and len(raw) == length)
    _check(i == len(data) and not body)
    rows = np.frombuffer(raw, np.uint8).reshape(WIDTH, -1)
    _check(not rows[:, 0].any())
    r, g, b = rows[:, 1:].reshape(WIDTH, WIDTH, 3).transpose(2, 0, 1)
    y, x = np.nonzero((r | g | b) != 0)
    cells, pixels = layout()
    first = np.argsort(cells)[y//81*9 + x//81]
    pair = np.argsort(pixels)[y%81*81 + x%81]
    dots = np.column_stack((first, pair//81, pair%81)).astype(np.uint8)
    red, green, blue = (plane[y, x].astype(np.int16) for plane in (r, g, b))
    starts = np.column_stack((red*16 + (green >> 4), (green & 15)*256 + blue)) - 1
    _check((starts[:, 0] >= 0).all() and (starts <= SIZE-3).all())
    return dots, starts


@cache
def load():
    dots, starts = _dots(PICTURE.read_bytes())
    # A position points to one coordinate of a dot. Rank 80 is a wildcard.
    _check(len(dots) <= SIZE)
    dot, slot = np.nonzero(starts >= 0)
    row, axis = np.nonzero(dots[dot] != 80)
    pos = starts[dot[row], slot[row]] + axis
    refs = dot[row]*3 + axis
    at = np.full(SIZE, -1, np.int16)
    at[pos] = refs
    coords = dots.ravel()
    _check((at >= 0).all() and np.array_equal(coords[at[pos]], coords[refs]))

    exact = (dots != 80).all(axis=1)
    a, b, c = dots[exact].T.astype(np.int32)
    prefix = np.unique(a*81+b)
    rows = np.zeros(81**2, np.int32)
    rows[prefix] = np.arange(1, len(prefix)+1)*81
    lookup = np.full((len(prefix)+1)*81, -1, np.int16)
    lookup[rows[a*81+b] + c] = np.flatnonzero(exact)

    # Adjacent indexed triples are already matched in parallel. Walk only gaps.
    gap = np.ones(SIZE, bool)
    gap[starts[exact]] = False
    gap[-2:] = False
    left = np.where(gap, at, -1).astype(np.intp)
    right = np.where(np.roll(gap, 2), at, -1)
    edges = ((-1, -1, left), (3, 1, np.append(right, -1)))
    return np.append(coords, np.uint8(81)), at, rows, lookup, starts, edges


_LOW = bytes(range(256))*16
_TAG = bytes((i + 1 + (i >> 8)) & 255 for i in range(SIZE))


def expand(data, history=b''):
    """Two different bytes identify a dictionary copy, even through repeats."""
    history = history[-SIZE:]

    def inflate(standin):
        decoder = zlib.decompressobj(-15, zdict=standin+history)
        try:
            result = decoder.decompress(data, 65537)
        except zlib.error as error:
            raise ValueError('Invalid Data2G deflate stream') from error
        if not decoder.eof or len(result) > 65536 or any(decoder.unused_data):
            raise ValueError('Invalid Data2G deflate length')
        return np.frombuffer(result, np.uint8)

    out = inflate(_LOW).copy()
    delta = inflate(_TAG) - out
    copied = np.flatnonzero(delta)
    if len(copied):
        coords, at, *_ = load()
        pos = (delta[copied].astype(np.int16)-1)*256 + out[copied]
        out[copied] = LETTERS[coords[at[pos]]]
    return out.tobytes()


def _partial(data, fill):
    coords, _, rows, lookup, starts, edges = load()
    # Indices -1 and len(data) share a padding byte outside the alphabet.
    msg = np.frombuffer(data+b'\0', np.uint8)
    rank = RANK[msg]
    dots = lookup[rows[rank[:-3]*81 + rank[1:-2]] + rank[2:-1]]
    i, = np.nonzero(dots >= 0)
    if not len(i):
        return bytes([fill])*SIZE
    p, q = starts[dots[i]].T
    second, = np.nonzero(q >= 0)
    i = np.concatenate((i, i[second]))
    p = np.concatenate((p, q[second]), dtype=np.intp)
    part = np.full(SIZE, fill, np.uint8)
    for j in range(3):
        part[p+j] = msg[i+j]
    for offset, step, refs in edges:
        x, y = i+offset, p+offset
        while True:
            same = (rank[x] == coords[refs[y]]).nonzero()[0]
            if not len(same):
                break
            x, y = x[same], y[same]
            part[y] = msg[x]
            x, y = x+step, y+step
    return part.tobytes()


def shrink(data, history=b''):
    """Return raw deflate, or None when no safe filler exists."""
    history = history[-SIZE:]
    fill = next((i for i in range(256) if i not in data and i not in history), None)
    if fill is None:
        return None
    encoder = zlib.compressobj(6, wbits=-15, zdict=_partial(data, fill)+history)
    return encoder.compress(data)+encoder.flush()
