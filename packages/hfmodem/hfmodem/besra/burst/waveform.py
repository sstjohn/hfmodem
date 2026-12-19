# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A besra-only OFDM placeholder; receive boundaries come from the sim harness.

There is deliberately no rolling RF acquisition hook yet. The published grid
is retained; header placement, training and framing are local constructions.
"""
import struct
import zlib
from dataclasses import dataclass

import numpy as np

from .code import control_code, data_code

SAMPLE_RATE = 12000
FFT = 512
GUARD = 60
CENTER = 1500
CARRIERS = {500: 19, 1000: 41, 2000: 85, 2400: 101}
MAX_WORDS = 64
HEADER = struct.Struct('>4sBIQB')
MAGIC = b'bsb1'


def checked_bits(body, code, context=b''):
    size = code.k // 8
    if len(body) > size - 4:
        raise ValueError('word payload too long')
    padded = body.ljust(size - 4, b'\0')
    # WHY: word-check packing is unknown; our CRC32 binds the padded word to its stream.
    check = struct.pack('>I', zlib.crc32(context + padded))
    bits = np.unpackbits(np.frombuffer(padded + check, dtype=np.uint8))
    return code.encode(np.pad(bits, (0, code.k - len(bits))))


def checked_body(llr, code, context=b''):
    decoded = code.decode(llr)
    if decoded is None:
        return None
    if np.any(decoded[(code.k // 8) * 8:]):
        return None
    raw = np.packbits(decoded[:(code.k // 8) * 8]).tobytes()
    if zlib.crc32(context + raw[:-4]) != int.from_bytes(raw[-4:], 'big'):
        return None
    return raw[:-4]


class PlaceholderGray:
    # WHY: labels are unpublished; independent Gray labels define this QPSK seam.
    @staticmethod
    def map(bits):
        pair = np.asarray(bits).reshape(-1, 2).astype(float)
        return ((1 - 2 * pair[:, 0]) + 1j * (1 - 2 * pair[:, 1])) / np.sqrt(2)

    @staticmethod
    def soft(cells, variance):
        return (2 * np.sqrt(2) / variance *
                np.column_stack((cells.real, cells.imag))).ravel()


def placeholder_pilots(count):
    # WHY: pilot locations are unknown; every twelfth local carrier is our pattern.
    return np.arange(count) % 12 == 0


@dataclass
class Packet:
    kind: int
    number: int
    mask: int
    rate: int
    words: list
    snr: float


class Waveform:
    def __init__(self, bandwidth, labels=PlaceholderGray, pilots=placeholder_pilots):
        count = CARRIERS[bandwidth]
        self.bins = np.arange(64 - count // 2, 65 + count // 2)
        self.pilots = pilots(count)
        self.data = ~self.pilots
        self.cells = int(self.data.sum())
        self.labels = labels
        self.training = np.where(np.arange(count) % 2, -1., 1.)

    def _symbols(self, bits):
        count = (len(bits) + 2 * self.cells - 1) // (2 * self.cells)
        bits = np.pad(bits, (0, count * 2 * self.cells - len(bits)))
        cells = np.ones((count, len(self.bins)), dtype=complex)
        cells[:, self.data] = self.labels.map(bits).reshape(count, self.cells)
        return cells

    def render(self, kind, number, mask, rate, words, context=b''):
        if not 0 <= rate < 4 or not 1 <= len(words) <= MAX_WORDS:
            raise ValueError('invalid transmission')
        if kind == 2 and mask.bit_count() != len(words):
            raise ValueError('word map differs from transmission')
        header = HEADER.pack(MAGIC, kind, number, mask, rate)
        # WHY: the signal-symbol packing is unknown; our header spans enough QPSK symbols.
        cells = [np.tile(self.training, (2, 1)),
                 self._symbols(checked_bits(header, control_code(), context))]
        for bits in words:
            expected = 704 if kind == 3 else 6480
            if np.shape(bits) != (expected,):
                raise ValueError('wrong coded word size')
            cells.append(self._symbols(bits))
        cells = np.concatenate(cells)
        spectrum = np.zeros((len(cells), FFT // 2 + 1), dtype=complex)
        spectrum[:, self.bins] = cells
        wave = np.fft.irfft(spectrum, n=FFT)
        wave = np.concatenate((wave[:, -GUARD:], wave), axis=1).ravel()
        return np.rint(wave * (24000 / max(abs(wave)))).astype('<i2')

    def read(self, samples, context=b''):
        n = FFT + GUARD
        header_symbols = (704 + 2 * self.cells - 1) // (2 * self.cells)
        max_symbols = 2 + header_symbols + MAX_WORDS * (
            (6480 + 2 * self.cells - 1) // (2 * self.cells))
        if (np.ndim(samples) != 1 or len(samples) % n
                or not n * (2 + header_symbols) <= len(samples) <= n * max_symbols
                or not np.all(np.isfinite(samples))):
            return None
        blocks = np.asarray(samples, dtype=float).reshape(-1, n)[:, GUARD:]
        cells = np.fft.rfft(blocks, n=FFT)[:, self.bins]
        gain = np.mean(cells[:2], axis=0) / self.training
        if np.min(abs(gain)) < 1e-9:
            return None
        cells = cells[2:] / gain
        phase = np.angle(np.mean(cells[:, self.pilots], axis=1))
        cells *= np.exp(-1j * phase[:, None])
        variance = max(float(np.mean(abs(cells[:, self.pilots] - 1) ** 2)), .001)
        def soft(start, length):
            size = (length + 2 * self.cells - 1) // (2 * self.cells)
            return self.labels.soft(cells[start:start + size, self.data].ravel(), variance)[:length]
        body = checked_body(soft(0, 704), control_code(), context)
        if body is None:
            return None
        magic, kind, number, mask, rate = HEADER.unpack(body)
        if magic != MAGIC or kind not in range(4) or rate not in range(4):
            return None
        count = mask.bit_count() if kind == 2 else 1
        length = 704 if kind == 3 else 6480
        size = (length + 2 * self.cells - 1) // (2 * self.cells)
        if not 1 <= count <= MAX_WORDS or len(cells) != header_symbols + count * size:
            return None
        words = [soft(header_symbols + i * size, length) for i in range(count)]
        return Packet(kind, number, mask, rate, words, -10 * np.log10(variance))


def capacity(rate):
    return data_code(rate).k // 8 - 10


def word_bits(position, payload, rate, stream):
    if not payload or len(payload) > capacity(rate):
        raise ValueError('invalid data word length')
    return checked_bits(struct.pack('>IH', position, len(payload)) + payload,
                        data_code(rate), stream)


def word_body(soft, rate, stream):
    body = checked_body(soft, data_code(rate), stream)
    if body is None:
        return None
    position, length = struct.unpack('>IH', body[:6])
    if not 0 < length <= capacity(rate) or any(body[6 + length:]):
        return None
    return position, body[6:6 + length]
