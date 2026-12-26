# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Record framing and bounded raw-deflate expansion."""
from .dictionary import expand


def records(data):
    return b''.join(bytes([len(chunk)])+chunk for i in range(0, len(data), 255) if (chunk := data[i:i+255]))


class Reader:
    def __init__(self):
        self.history = b''
        self.left = 0

    def feed(self, data, compressed=False):
        if compressed:
            data = expand(data, self.history)
        self.history = (self.history+data)[-4096:]
        result = bytearray()
        i = 0
        while i < len(data):
            if not self.left:
                self.left = data[i]
                i += 1
            count = min(self.left, len(data)-i)
            result += data[i:i+count]
            self.left -= count
            i += count
        return bytes(result)
