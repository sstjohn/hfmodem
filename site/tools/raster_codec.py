# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Lossless unsigned-byte rasters: optional preceding-row prediction and zlib."""
import base64
import zlib


def pack(raw, bins):
    import numpy as np
    image = np.frombuffer(raw, np.uint8).reshape(-1, bins)
    delta = image.copy()
    np.subtract(image[1:], image[:-1], out=delta[1:])
    choices = [(zlib.compress(raw, 9), 'none'), (zlib.compress(delta.tobytes(), 9), 'previous-row')]
    compressed, predictor = min(choices, key=lambda item: len(item[0]))
    return dict(codec='zlib-u8-v1', predictor=predictor, bins=bins,
                bytes=len(raw), data=base64.b64encode(compressed).decode())


def unpack(value):
    if value['codec'] != 'zlib-u8-v1' or value['predictor'] not in ('none', 'previous-row'):
        raise ValueError('Unknown raster encoding')
    raw = bytearray(zlib.decompress(base64.b64decode(value['data'], validate=True)))
    bins = value['bins']
    if bins <= 0 or len(raw) != value['bytes'] or len(raw) % bins:
        raise ValueError('Invalid raster dimensions')
    if value['predictor'] == 'previous-row':
        for i in range(bins, len(raw)):
            raw[i] = (raw[i] + raw[i-bins]) & 255
    return bytes(raw)
