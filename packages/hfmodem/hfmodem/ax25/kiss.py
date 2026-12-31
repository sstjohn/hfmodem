# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Incremental KISS framing, with bounded recovery at FEND."""
from __future__ import annotations

from hfmodem.core.crc import reflected_crc_ccitt_table

from .frame import callsign, parse

FEND, FESC, TFEND, TFESC = 0xC0, 0xDB, 0xDC, 0xDD
MAX_FRAME = 2048
SMACK, FLEXNET = 0x80, 0x20
_FLEX = [entry ^ 0x0F87 for entry in reflected_crc_ccitt_table()]


def _checksum(head: int, payload: bytes) -> bytes:
    data = bytes([head]) + payload
    if head == SMACK:
        crc = 0
        for byte in data:
            crc ^= byte
            for _ in range(8):
                crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
        return crc.to_bytes(2, 'little')
    # FlexNet shifts left but indexes a reflected CCITT table.
    crc = 0xFFFF
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _FLEX[(crc >> 8) ^ byte]
    return crc.to_bytes(2, 'big')


class AirChecksums:
    """Infer a missing KISS type only until the source sends plain AX.25."""

    def __init__(self):
        self._plain = set()

    def strip(self, raw: bytes) -> bytes:
        try:
            frame = parse(raw)
        except ValueError:
            return raw
        peer = callsign(frame.addresses[1])
        if peer in self._plain:
            return raw
        if len(frame.info) >= 2:
            for head in (SMACK, FLEXNET):
                if _checksum(head, raw[:-2]) == raw[-2:]:
                    return raw[:-2]
        self._plain.add(peer)
        return raw


def encode(payload: bytes, command: int = 0, port: int = 0) -> bytes:
    if not 0 <= command <= 15 or not 0 <= port <= 15:
        raise ValueError("KISS command and port must be four-bit values")
    if len(payload) > MAX_FRAME:
        raise ValueError("KISS frame exceeds 2048 bytes")
    wire = bytes([port << 4 | command]) + payload
    return bytes([FEND]) + wire.replace(bytes([FESC]), bytes([FESC, TFESC])).replace(
        bytes([FEND]), bytes([FESC, TFEND])) + bytes([FEND])


class Parser:
    def __init__(self, *, checksums: bool = False) -> None:
        self._checksums = checksums
        self._data = bytearray()
        self._active = False
        self._escape = False
        self.dropped = 0

    def feed(self, data: bytes) -> list[tuple[int, int, bytes]]:
        """Return (port, command, payload), including commands for the host to apply."""
        out = []
        for b in data:
            if b == FEND:
                if self._active and self._data and not self._escape:
                    head = self._data[0]
                    payload = bytes(self._data[1:])
                    if not self._checked:
                        out.append((head >> 4, head & 15, payload))
                    elif len(payload) > 2 and _checksum(head, payload[:-2]) == payload[-2:]:
                        out.append((0, 0, payload[:-2]))
                    else:
                        self.dropped += 1
                elif self._escape:
                    self.dropped += 1
                self._data.clear()
                self._active, self._escape = True, False
                continue
            if not self._active:
                continue
            if self._escape:
                self._escape = False
                if b not in (TFEND, TFESC):
                    self._active = False
                    self._data.clear()
                    self.dropped += 1
                    continue
                b = FEND if b == TFEND else FESC
            elif b == FESC:
                self._escape = True
                continue
            if not self._data:
                self._checked = self._checksums and b in (SMACK, FLEXNET)
                self._limit = MAX_FRAME + (3 if self._checked else 1)
            self._data.append(b)
            if len(self._data) > self._limit:
                self._active = False
                self._data.clear()
                self.dropped += 1
        return out
