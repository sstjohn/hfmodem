# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive-only PACTOR chat connected bytes; the wire grammar is still provisional.

Use one parser per transport direction. Neither a field boundary, a closing tag,
nor the advertised count proves a record boundary. We wait for another apparent
count prefix or an explicit boundary, retaining the evidence and the boundary's
quality. In particular, ``~#`` is NEVER stripped as an application delimiter.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

# A prefix is plausible at stream start, after a control, or after a line break.
# Numbers in ordinary prose ("Running 4 watts") are not separators. A prefix in
# prose at one of these positions remains ambiguous; record boundaries say so.
_PREFIX = re.compile(rb'(?:(?<=\n)|(?<=\r)|(?<=>)|\A)([0-9]{1,9}) (?=\S)')
_TAG = re.compile(rb'<[^<>\r\n]*>')
_CALL = re.compile(rb'(?i)(?<![A-Z0-9/])de ([A-Z0-9]+(?:/[A-Z0-9]+)*(?:-[0-9]+)?)(?=[\s<]|$)')
_KNOWN = re.compile(rb'<(?:S:[^<>]*|AWQ|TL|LHR|QSYD|QSYR|R[+-][0-9]{2})>')


@dataclass(frozen=True)
class Record:
    raw: bytes
    first_heard: float
    last_heard: float
    direction: str
    boundary: str
    interrupted: bool

    @property
    def declared_count(self) -> int | None:
        m = _PREFIX.match(self.raw)
        return int(m[1]) if m else None

    @property
    def body(self) -> bytes:
        m = _PREFIX.match(self.raw)
        return self.raw[m.end():] if m else self.raw

    @property
    def count_check(self) -> str:
        """Byte-count hypothesis only, even when a boundary is interrupted."""
        if self.declared_count is None:
            return 'unframed'
        return 'match' if self.declared_count == len(self.body) + 2 else 'mismatch'

    @property
    def tags(self) -> tuple[bytes, ...]:
        return tuple(m[0] for m in _TAG.finditer(self.body))

    @property
    def unknown_controls(self) -> tuple[bytes, ...]:
        return tuple(tag for tag in self.tags if not _KNOWN.fullmatch(tag))

    @property
    def callsigns(self) -> tuple[str, ...]:
        # A syntactic ID, not authenticated station ownership or a service claim.
        return tuple(dict.fromkeys(m[1].decode('ascii').upper() for m in _CALL.finditer(self.body)
                                   if any(48 <= c <= 57 for c in m[1])
                                   and any(65 <= c <= 90 or 97 <= c <= 122 for c in m[1])))

    @property
    def readable_text(self) -> bytes:
        text = _CALL.sub(b'', _TAG.sub(b'', self.body))
        text = text.strip()
        return text if sum(chr(c).isalpha() for c in text) >= 2 else b''


class Parser:
    """Bounded bytes and sample-clock deadline, isolated by caller-owned direction.

    ``feed`` never uses the count to truncate a body or synthesize missing bytes.
    ``boundary`` always drains pending bytes; loss/repeats must use it before
    feeding more input. The returned record can therefore be an incomplete tag.
    Bounds are also enforced for unframed/unknown text and enormous counts.
    """

    def __init__(self, direction: str, *, max_bytes: int = 4096, timeout: float = 30):
        if not direction or max_bytes < 16 or timeout <= 0:
            raise ValueError('invalid connected stream limits')
        self.direction, self.max_bytes, self.timeout = direction, max_bytes, timeout
        self._buf = bytearray()
        self._times: list[float] = []

    def _take(self, n: int, reason: str, interrupted: bool) -> Record:
        record = Record(bytes(self._buf[:n]), self._times[0], self._times[n-1],
                        self.direction, reason, interrupted)
        del self._buf[:n]
        del self._times[:n]
        return record

    def boundary(self, reason: str, *, interrupted: bool = True) -> list[Record]:
        return [self._take(len(self._buf), reason, interrupted)] if self._buf else []

    def complete(self) -> list[Record]:
        """The pending bytes as a record once they hold exactly their declared count
        and close with ``~#``. On a calling dial a lone record such as ``7 <AWQ>~#``
        can be the last thing sent before a QSY, with no next prefix to end it."""
        m = _PREFIX.match(self._buf)
        if m and self._buf.endswith(b'~#') and len(self._buf) - m.end() == int(m[1]):
            return [self._take(len(self._buf), 'declared count', False)]
        return []

    def advance(self, now: float) -> list[Record]:
        if self._times and (now < self._times[-1] or now - self._times[0] >= self.timeout):
            return self.boundary('clock reset' if now < self._times[-1] else 'expiry')
        return []

    def feed(self, data: bytes, now: float) -> list[Record]:
        out = self.advance(now)
        # Bounded even for a single very large feed. A byte-at-a-time scan keeps
        # output independent of packet seams (including a split decimal prefix).
        for c in data:
            if len(self._buf) == self.max_bytes:
                out.extend(self.boundary('overflow'))
            self._buf.append(c)
            self._times.append(now)
            # A new prefix becomes recognizable on its first body character.
            if len(self._buf) > 2 and self._buf[-2] == 32 and c > 32:
                matches = list(_PREFIX.finditer(self._buf))
                if matches:
                    start = matches[-1].start()
                    if start:
                        out.append(self._take(start, 'apparent next prefix', False))
        return out
