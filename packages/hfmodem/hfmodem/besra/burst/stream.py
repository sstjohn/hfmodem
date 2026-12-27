# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Whose turn it is, what to resend, how fast to go and how to stop."""
from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .cipher import OFF, LinkCipher, Terms, answers, name
from .formats import CONTROL_STEPS, Format, format_at
from .receiver import Frame, Word, combine
from .wire import (ABORT, ANSWERING, CLOSED, CLOSING, POLL, Control, DataWord, pack_control,
                   pack_data, unpack_data)

_POSITIONS = 1 << 24

# The reported signal-to-noise ratio, in dB, that each format needs at 2000 Hz.
_READS_AT_DB = {
    0: -2.5, 1: -1.2, 2: 1.1, 3: 3.1, 4: 4.7, 5: 6.1, 6: 7.9, 7: 9.2, 8: 11.5, 9: 13.3,
    10: 15.3, 11: 18.2, 12: 20.3, 13: 22.7, 14: -5.7, 15: -7.5, 19: -10.9, 24: -13.3,
    50: -2.0, 51: -.9, 52: 1.1, 54: 4.7, 55: 6.3, 56: 8.1, 57: 9.5, 58: 12.1, 59: 13.9,
    60: 15.5, 61: 18.7, 62: 20.9, 63: 22.8, 16: -1.8, 17: -4.8, 18: -6.5, 22: -10.2,
    23: -13.1, 32: -7.5, 33: -5.5, 34: -4.5, 35: -3.5, 36: -2.5, 37: -7.5, 39: -6.2, 40: -4.8,
    41: -3.2,
}
_MARGIN, _LEAST_MARGIN, _MOST_MARGIN = 3., 1.5, 15.
_CONTROL_MARGIN = 9.
# The most that is reported of a transmission without data, above its format's
# need: of one whose words could not be read, and of one whose words were empty.
_UNREAD_DB, _EMPTY_DB = 1., -4.
# Every keying ends inside a 30 s transmitter watchdog. Only format 42 is longer, where
# the station allows it.
KEYING_S = 23.
_OPENING_GAP_S = 1.
_TURN_S = 1.5
_IDLE_POLLS_S = (.5, .7, 1., 1.4, 2.2, 3.2)
# How late an answer may begin, and how much later one in a slow control format.
_REPLY_S, _SLOW_REPLY_S = 4., 2.4
# The longest keying to expect of a peer, on a path below -7 dB.
_PEER_KEYING_S = 47.
# The longest from each level up.
_KEYINGS_S = (0., KEYING_S), (-7., 28.)
# A quiet longer than any gap inside a keying shows that the keying has ended. The holder
# joins nothing to a poll, so a shorter one will do where the peer has the turn.
ENDED_S, _POLLED_S = 2., 1.
# After a loss that is more than one fade, a carrier transmission lasts no longer.
_PROBE_S = 10.
# While the peer answers nothing its last report is stale. Fast fading may be the
# cause, and only formats that read at this level get a few words through that.
_UNANSWERED_NEEDS_DB = 0.
# Tone transmissions sent, at most, before carriers are tried again.
_MOST_TONES = 8
_TONE_LOSS_DB = 6.
# The fewest host bytes encrypted at a time.
_SEALED = 64
# How long after a transmission an answer to it may still begin.
_LATE_S = 2.
_DRAIN_S = .5
_CLOSE_ATTEMPTS = 6


def reads_at(fmt: Format) -> float:
    if fmt.id == 42:
        return 0. if fmt.tone else -4.5
    fid = fmt.id - 21 if 25 <= fmt.id <= 31 else fmt.id
    return _READS_AT_DB[fid] + 10 * np.log10(format_at(fid, 2000).repeat / fmt.repeat)


def _signed(difference: int, modulus: int) -> int:
    return (difference + modulus // 2) % modulus - modulus // 2


@dataclass
class Segment:
    position: int
    payload: bytes
    arrived: bool = False
    sent: bool = False

    @property
    def end(self) -> int:
        return self.position + len(self.payload)


@dataclass
class Heard:
    control: Control | None = None
    frame: Frame | None = None
    data: bool = False
    last: bool = False
    empty: bool = False
    again: bool = False
    failed: list[np.ndarray] = field(default_factory=list)
    levels: list[float] = field(default_factory=list)


Part = tuple[Format, int, list[bytes]] | float


class Stream:
    def __init__(self, width: int, session: int, outbound: bytearray, *, caller: bool,
                 snr: float | None, deliver: Callable[[bytes], None],
                 confirm: Callable[[int], None], now: float = 0.,
                 longest: float = KEYING_S, cipher: LinkCipher | None = None,
                 settled: Callable[[int], None] = lambda theirs: None) -> None:
        self.width, self.session, self.caller = width, session, caller
        self._outbound, self._longest = outbound, longest
        self._beyond = max(0., longest - KEYING_S)
        self._deliver, self._confirm = deliver, confirm
        # Until both stations' modes are known, no data goes to the peer or to the host.
        self._cipher, self._tell = cipher, settled
        self._terms: Terms | None = cipher.terms if cipher is not None else None
        self._mode = self._terms.mode if self._terms is not None else OFF
        self.refusal = self._terms.refusal if self._terms is not None else None
        self._settled = cipher is None or self._terms is not None and not self._mode
        self._theirs: int | None = OFF if self._settled else None
        self._sealing = self.encrypted = self._announced = False
        self._held = bytearray()
        # With a cipher `_outbound` is our stream on the air and `_plain` the host's queue,
        # of which the first `_taken` bytes are encrypted and not yet confirmed.
        self._plain = bytearray()
        self._taken = self._asked_for = 0
        self._sealed: deque[tuple[int, int]] = deque()
        self._blocked = False
        self.controls = [format_at(f, width) for f in CONTROL_STEPS]
        # The peer may key a whole transmission that is not heard here, wait for the answer
        # and poll. Only a longer silence shows that neither end holds the channel. The
        # answerer's count may have begun an answer earlier, and it leaves the caller time
        # to poll, so that the two never break a silence together.
        control = max(f.seconds(1) for f in self.controls)
        self._wakes_s = (_TURN_S + max(_PEER_KEYING_S, longest)
                         + control + _REPLY_S + _SLOW_REPLY_S + control)
        self._later_s = 0. if caller else 2 * (_TURN_S + control)
        self._wakes_s += self._later_s
        ids = [*range(14), 14, 15, 19, 24] + ([42] if width == 500 else [])
        self._full = [format_at(f, width) for f in ids]
        self._short = [format_at(f, width) for f in (*range(50, 53), *range(54, 64))]
        self._robust = [format_at(f, width) for f in ((42, 24) if width == 500 else (24,))]

        self._tones = format_at(42, width) if width >= 2000 else None
        if self._tones is not None and self._tones.seconds(1) > longest:
            self._tones = None
        self._tones_proven = self._tones_crossed = False
        self._tones_left, self._tones_next = 0, 1
        self._whole = False
        self._carriers_lost = 0
        self._unanswered = False

        self.base = self.sent = 0
        self._segments: list[Segment] = []
        self._flight: list[Segment] = []
        self._flight_fmt: Format | None = None
        self._robust_sent: tuple[int, list[tuple[int, bytes]]] | None = None
        self.counter = 0
        self._failures = 0
        # The share of the last transmission that arrived, and the most demanding format
        # that has got any through.
        self._share = 0.
        self._reached_db = -np.inf
        self.margin = _MARGIN
        self.path = self._best = self._told = snr
        self._understates: bool | None = None       # the peer's reports; None if unknown
        self._trial, self._lower = False, 0
        self._tx_hash = hashlib.sha256()

        self.in_order = 0
        self._parts: dict[int, bytes] = {}
        # `heard` is our best reading of the peer's transmission number and `_reached` one
        # that it has certainly come to. Only where they agree does the map answer a poll.
        self.heard = self._reached = 0
        self._map = 0
        self._new = False
        self._now_hearing = Heard()
        self._kept: tuple[int, list[np.ndarray]] = (-1, [])
        self.level = snr
        self._measured = False
        self._rx_hash = hashlib.sha256()

        self.holder = caller
        #: Bytes in the data last built, where they begin in the stream, and the attempt it is.
        self.carried, self.position, self.attempt = 0, 0, 1
        self.repeated = self.new_from = 0
        #: Of the parts repeated, those that the last transmission carried too.
        self.again = 0
        self._spans: list[tuple[int, int]] = []
        #: Bytes the peer has behind a gap, which are confirmed once the gap is filled.
        self.ahead = 0
        self.started = False
        self.finished = False
        self.cancelled = False
        self.outcome: str | None = None
        self.matched = True
        self._owe = False
        self.answering = False
        self._last = True
        self._expecting = False
        self._deadline: float | None = None
        self._silent = True
        self._misses = 0
        self._polls = 0
        self._next_poll = now
        self._quiet = now
        # When a control word that could not be read ended; -1 if that is not yet known.
        self._unread: float | None = None
        self._closing = 0
        self._peer_closing = False
        self.peer_finished = False
        self.peer_waiting = False
        self._peer_short = False
        self._step = 1 if width < 2000 else 0
        if snr is not None and snr < 8:
            self._step = max(2, self._wanted())

    def begins(self, frame: Frame) -> None:
        self._silent = False
        fmt, heard = frame.fmt, self._now_hearing
        # A frame that was given up leaves nothing to the next one. Only a control word
        # belongs to the data behind it, and one that begins with tones or has a faint heading
        # may be interference until it is read.
        if not (fmt.control and (fmt.synced or frame.faint)):
            self._now_hearing = Heard() if fmt.control else Heard(heard.control, heard.frame)
        if fmt.control or fmt.long_word:
            return
        value = frame.value
        after = self._reached + 1
        self.heard, self._map, self._new = after + ((value >> 11 & 3) - after) % 4, 0, True
        self._hears(bool(value >> 16 & 1), value >> 13 & 7)
        if not value >> 17 & 1:
            self._kept = (-1, [])

    def _hears(self, last: bool, step: int) -> None:
        self._now_hearing.data, self._now_hearing.last = True, last
        self._ask(step)

    def _numbered(self, number: int, modulus: int) -> None:
        """A checked word gave the peer's transmission number."""
        number = self._reached + _signed(number - self._reached, modulus)
        if not number == self.heard == self._reached:
            self._map = 0
        self.heard = self._reached = number

    def words(self, frame: Frame, words: list[Word]) -> None:
        fmt, heard = frame.fmt, self._now_hearing
        if fmt.control:
            for w in words:
                if w.body is not None:
                    if fmt.synced or frame.faint:
                        self._now_hearing = heard = Heard()
                    heard.control, heard.frame = Control.unpack(w.body[:18]), frame
                    if heard.control.kind != ABORT:
                        self._hear_mode(heard.control.encryption)
                    if np.isfinite(frame.path_snr):
                        self.level, self._measured = float(frame.path_snr), False
                else:
                    self._unread = -1.
            return
        for w in words:
            body = w.body if w.body is not None else self._combine(fmt, w)
            if body is None:
                heard.failed.append(w.llr)
                continue
            word = unpack_data(fmt, body)
            if word is None:
                heard.empty = True
                continue
            index = w.index
            if fmt.long_word:
                self._numbered(word.transmission, 256)
                self._hears(word.last, word.step)
                index = word.index
                # A word that is sent again keeps its place and count, but not its company.
                heard.again |= index != w.index or bool(self._map) and not heard.levels
                if heard.again and len(frame.words) < word.count:
                    frame.count = None
                elif word.count >= len(frame.words):
                    frame.count = word.count
            elif self._new:
                self._reached, self._new = self._reached + 1, False
            self._map |= 1 << index
            heard.levels.append(float(frame.path_snr))
            self._store(word)

    def _combine(self, fmt: Format, word: Word) -> bytes | None:
        fid, kept = self._kept
        return combine(kept, fmt, word, self.session) if fid == fmt.id else None

    def _store(self, word: DataWord) -> None:
        offset = _signed(word.position - self.in_order, _POSITIONS)
        position = self.in_order + offset
        if offset + len(word.payload) <= 0:
            return
        if len(word.payload) > len(self._parts.get(position, b'')):
            self._parts[position] = word.payload
        while True:
            for start, payload in self._parts.items():
                if start <= self.in_order < start + len(payload):
                    break
            else:
                break
            blob = payload[self.in_order - start:]
            self.in_order += len(blob)
            self._rx_hash.update(blob)
            for start in [p for p, b in self._parts.items() if p + len(b) <= self.in_order]:
                del self._parts[start]
            self._receive(blob)

    def _take_terms(self) -> None:
        """What we announce, once the provider has said it."""
        terms = self._cipher.terms
        if terms is None:
            return
        self._terms, self._mode, self.refusal = terms, terms.mode, terms.refusal
        if self.refusal is None and self._mode and self._theirs is not None:
            self._agree()
        elif self.refusal is None and not self._mode:
            self._in_the_clear(self._theirs or OFF)

    def _hear_mode(self, theirs: int) -> None:
        if self.refusal is not None:
            return
        if not self._settled:
            self._theirs = self._theirs or theirs
            if self._terms is not None:
                self._agree()
        elif self._sealing and theirs != self._mode:
            self.refusal = (f'the peer announced {name(theirs)} on a link encrypted with '
                            f'{name(self._mode)}')
        elif not self._sealing and theirs and not self._theirs:
            self._theirs = theirs
            self._tell(theirs)

    def _agree(self) -> None:
        if self._theirs == self._mode:
            self._settled = self._sealing = True
            self._cipher.open()
        elif self._terms.required:
            self.refusal = (f'encryption is required: we announced {name(self._mode)}, '
                            f'the peer {name(self._theirs)}')
            self._mode = OFF
        else:
            self._in_the_clear(self._theirs)
            return
        held, self._held = self._held, bytearray()
        if held:
            self._receive(bytes(held))

    def _in_the_clear(self, theirs: int) -> None:
        self._settled, self._theirs, self._mode = True, theirs, OFF
        self._tell(theirs)
        held, self._held = self._held, bytearray()
        if held:
            self._deliver(bytes(held))

    def _receive(self, blob: bytes) -> None:
        if self._theirs is None and not self._announced:
            # A station that wants encryption sends no data before it has heard our mode.
            self._hear_mode(OFF)
        if self.refusal is not None:
            return
        if not self._settled:
            self._held += blob
        elif self._sealing:
            self._cipher.decrypt(blob)
        else:
            self._deliver(blob)

    def collect(self) -> None:
        """Take what the cipher has finished since the last time."""
        if self._cipher is None or self.refusal is not None:
            return
        if self._terms is None:
            self._cipher.wait()
            self._take_terms()
        if not self._sealing:
            return
        for kind, data in self._cipher.poll():
            if kind == 'opened':
                self.encrypted = True
                self._plain, self._outbound = self._outbound, bytearray(data)
                self._tell(self._theirs)
            elif kind == 'plain':
                self._blocked = False
                if data:
                    self._deliver(data)
            elif kind == 'sealed':
                self._outbound += data
                self._taken += self._asked_for
                self._sealed.append((self.base + len(self._outbound), self._asked_for))
                self._asked_for = 0
            elif kind == 'blocked':
                self._blocked, self._asked_for = True, 0
            else:
                self.refusal = data

    def _seal(self, size: int) -> None:
        """Have host bytes encrypted until our stream has ``size`` unconfirmed ones, or no
        more come. What takes too long goes into a later transmission."""
        self.collect()
        while (self.encrypted and self.refusal is None and not self._blocked
               and not self._asked_for and self._unsealed and len(self._outbound) < size):
            self._asked_for = min(self._unsealed, max(size - len(self._outbound), _SEALED))
            self._cipher.encrypt(bytes(self._plain[self._taken:self._taken + self._asked_for]))
            self.collect()

    def over(self, frame: Frame, now: float) -> None:
        self.collect()
        if self.refusal is not None:
            return
        heard, self._now_hearing = self._now_hearing, Heard()
        self._quiet = now
        self._silent = False
        control = heard.control
        if (control is None and frame.fmt.long_word and not frame.good
                and self._deadline is not None):
            # It may not have been the peer's, and our own data still wants an answer.
            self._kept = (frame.fmt.id, heard.failed)
            self._deadline = min(self._deadline, now + .5)
            return
        if heard.levels:
            self.level, self._measured = float(np.mean(heard.levels)), True
        elif not frame.fmt.control and np.isfinite(frame.path_snr):
            most = reads_at(frame.fmt) + (_EMPTY_DB if heard.empty else _UNREAD_DB)
            self.level, self._measured = min(float(frame.path_snr), most), False
        heard.data |= not frame.fmt.control
        if self._closing and not (heard.levels or heard.empty or control and control.joined):
            # A heading alone may be noise, which must not turn a goodbye into waiting.
            heard.data = False
        if heard.data:
            self._kept = (frame.fmt.id, heard.failed)
        elif control is None:
            if self._deadline is not None:
                self._deadline = min(self._deadline, now + .5)
            return
        self.started = True
        self._unread = None
        self._misses = 0
        if control is not None:
            self._take(control, heard.data)
        if heard.data:
            self._last = heard.last
            if not self.cancelled:
                self._closing = 0
        elif control.kind == POLL:
            self._last = True
        if control is not None and control.joined and not heard.data:
            self.holder, self._deadline = False, None
        elif heard.data or control.kind in (POLL, CLOSING):
            self._share = 0.
            self.holder, self._owe = False, True
            self._deadline = None
            self._polls = 0
        elif self.holder:
            self._deadline = None

    def _ask(self, step: int) -> None:
        self._step = {5: 4, 6: 5, 7: 4}.get(step, step)

    def received(self, answer: Control) -> int:
        """How many parts of our last transmission the peer has, by its map or its position."""
        upto = self.base + _signed(answer.in_order - self.base, _POSITIONS)
        return sum(s.arrived or bool(answer.arrived >> i & 1) or s.end <= upto
                   for i, s in enumerate(self._flight))

    def _take(self, c: Control, with_data: bool) -> None:
        if not with_data:
            self._ask(c.step)
        self.peer_finished |= c.finished
        self.peer_waiting = c.waiting > 0
        self._peer_short |= c.short
        self._unanswered = False
        if c.snr is not None:
            old = self.path
            self._told = c.snr
            self._best = c.snr if self._best is None else max(self._best, c.snr)
            # Reports scatter by 2 or 3 dB and the lost words weigh on them, so a better one
            # counts for more than a worse one. The margin answers for the losses.
            self.path = (c.snr if old is None else
                         old + (c.snr - old) * (.6 if c.snr > old else .2) if c.measured
                         else min(old, c.snr + 6))
        if c.kind == ABORT:
            self.outcome = 'aborted'
            return
        if c.kind == POLL:
            self._numbered(c.transmission, 1 << 16)
        ahead = _signed(c.in_order - self.base, _POSITIONS)
        if self._flight and c.kind in (ANSWERING, POLL):
            if c.kind == ANSWERING and c.transmission == self.counter & 0xffff:
                for i, segment in enumerate(self._flight):
                    segment.arrived |= bool(c.arrived >> i & 1)
                got = sum(s.arrived or s.end <= self.base + ahead for s in self._flight)
                self._learn(got / len(self._flight))
            elif ahead <= 0 and self._deadline is not None:
                # A poll may have crossed the tones once. A peer that polls through
                # them again does not hear them.
                if self._flight_fmt is self._tones and not self._tones_proven:
                    if self._tones_crossed:
                        self._drop_tones()
                    self._tones_crossed = True
                self._learn(0.)
        # A peer that misread our number must not find a later transmission under it.
        if c.kind == ANSWERING and 0 < (past := _signed(c.transmission - self.counter, 1 << 16)) < 4:
            self.counter += past
        if 0 < ahead <= self.sent - self.base:
            for segment in self._segments:
                segment.arrived |= segment.end <= self.base + ahead
        self._settle()
        if c.kind in (CLOSING, CLOSED):
            self.matched = (c.sent_digest == self._rx_hash.digest()[:4]
                            and c.received_digest in (None, self._tx_hash.digest()[:4]))
            self._peer_closing = True
            if c.kind == CLOSED:
                self.outcome = 'closed'
            elif not c.finished:
                self.cancel()

    def _learn(self, share: float) -> None:
        flight, self._flight = self._flight, []
        self._share = 0.
        if flight and self._flight_fmt.tone:
            self._learn_tones(share)
            return
        self._share = share
        if share:
            self._carriers_lost, self._tones_next = 0, 1
            if flight:
                self._reached_db = max(self._reached_db, reads_at(self._flight_fmt))
        elif flight and not self._whole:
            self._carriers_lost += 1
        self._whole = share == 1
        if self._carriers_lost > 1 and self._tones_may_be_read():
            self._tones_left = self._tones_next
            self._tones_next = min(_MOST_TONES, 2 * self._tones_next)
        if share == 1:
            self._failures = 0
            self._compare()
            self.margin = max(_LEAST_MARGIN, min(self.margin - 1., _MARGIN))
            return
        if self._trial:
            self._trial = self._understates = False
            self._flight_fmt = None             # its words are cut again to what was reported
            return
        self._failures += 1
        if self._failures > 1:
            self._understates = False
        self.margin = (min(_MOST_MARGIN, self.margin + 3.) if share < .5
                       else max(_MARGIN, self.margin - 1.))

    def _tones_may_be_read(self) -> bool:
        # Fast fading, which only tones survive, drags down the ratio measured on
        # carriers, so the best report counts and not the latest.
        return self._tones is not None and (
            self._best is None or self._best >= reads_at(self._tones) + _MARGIN)

    def _drop_tones(self) -> None:
        self._tones, self._tones_left = None, 0

    def _learn_tones(self, share: float) -> None:
        if share:
            self._tones_proven = True
            self._tones_left -= 1
            self._carriers_lost = 1
        else:
            # The latest report may be of carriers in fast fading, so where tones
            # have worked one loss does not rule them out.
            self._tones_left = 0
            self._best = (max(self._told, self._best - _TONE_LOSS_DB) if self._tones_proven
                          else self._told)

    def _compare(self) -> None:
        """Some receivers report a weak signal up to 4 dB low: one trial keying tells."""
        if self.path is None or self._understates is not None:
            return
        short = reads_at(self._flight_fmt) - self.path
        if self._trial:
            self._understates = short > 0 or None
        elif self.level is not None:
            low = short > 1 or self.path < min(3., self.level - 2)
            self._lower = self._lower + 1 if low else 0
            self._trial = self._lower > 2

    def _settle(self) -> None:
        self._segments.sort(key=lambda s: s.position)
        done = self.base
        for segment in self._segments:
            if not segment.arrived or segment.position > done:
                break
            done = max(done, segment.end)
        self._segments = [s for s in self._segments if s.end > done]
        self.ahead = 0 if self.encrypted else sum(len(s.payload) for s in self._segments if s.arrived)
        if done > self.base:
            count = done - self.base
            self._tx_hash.update(self._outbound[:count])
            self.base = done
            if self.encrypted:
                del self._outbound[:count]
                count = 0
                while self._sealed and self._sealed[0][0] <= done:
                    count += self._sealed.popleft()[1]
                self._taken -= count
            if self.cancelled:
                if not self.encrypted:
                    del self._outbound[:count]
            else:
                self._confirm(count)

    def cancel(self) -> None:
        """Keep only the transmitted prefix for the closing digest. A late answer
        can settle that prefix without crediting a discarded host queue."""
        if not self.cancelled:
            self.cancelled = True
            self._outbound = self._outbound[:self.sent - self.base]

    @property
    def _unsealed(self) -> int:
        return len(self._plain) - self._taken

    @property
    def waiting(self) -> int:
        """Bytes that may go out now; none of the host's while the cipher is not ready."""
        if self.cancelled or not self._settled or self._sealing and not self.encrypted:
            return 0
        return len(self._outbound) + (0 if self._blocked else self._unsealed)

    @property
    def _ready(self) -> bool:
        """Whether some of it can go out in a transmission that begins now."""
        return self.waiting > 0 and len(self._outbound) > 0

    @property
    def _unsent(self) -> bool:
        """Whether host bytes still wait to be encrypted."""
        return self._sealing and bool(self._unsealed if self.encrypted else self._outbound)

    @property
    def unread(self) -> bool:
        """Whether the cipher still has bytes of the peer's."""
        return self._sealing and self._cipher.decrypting

    def drain(self) -> None:
        """Give a cipher that is still at work a last moment, once the link has ended."""
        if self._sealing:
            self._cipher.wait(_DRAIN_S)
            self.collect()

    @property
    def in_flight(self) -> int:
        """Host bytes that can no longer be withdrawn."""
        return self._taken + self._asked_for if self.encrypted else self.sent - self.base

    @property
    def _mode_unknown(self) -> bool:
        return self._terms is None and answers(self._cipher.link, self._cipher.answer)

    def awaiting(self, now: float) -> bool:
        return self._deadline is not None and now < self._deadline

    def answer_by(self, now: float) -> float:
        """When the answer to our last keying is no longer waited for."""
        return self._deadline if self.awaiting(now) else now

    @property
    def misses(self) -> int:
        """Keyings in a row that nothing readable has answered."""
        return self._misses

    @property
    def patience_s(self) -> float:
        """How long a peer that has the turn may stay unheard. A poll after its longest keying
        falls into the wait that follows it."""
        if self._new and not self._map:
            # With no words decoded, allow time for an unheard retry and the peer's poll.
            return self._wakes_s
        for least, seconds in _KEYINGS_S:
            if self.level is not None and self.level >= least:
                return min(self._wakes_s,
                           _TURN_S + max(seconds, self._longest) + 1 + self._later_s)
        return self._wakes_s

    def next(self, now: float, quiet: float | None = None) -> list[Part] | None:
        """What to key now. ``quiet`` is how long the channel has been quiet since a control
        word that could not be read, where that can be measured."""
        if self.outcome is not None or self.refusal is not None:
            return None
        heard = self._now_hearing
        if heard.control is not None:
            # The heading of the data joined to it may be lost in a fade.
            self._now_hearing = Heard(heard.control)
            self.over(heard.frame, now)
        self.collect()
        if self._unread is not None and self._unread < 0:
            self._unread = self._quiet = now
        goodbye_due = self._closing and self._deadline is not None and now >= self._deadline
        if self._unread is not None and quiet is not None and not goodbye_due:
            # Data may be joined to the word, so only the quiet after it says that the peer
            # waits, or that the longest data it can have joined has ended.
            if (quiet < (ENDED_S if self.holder or not self.started else _POLLED_S)
                    and now - self._unread < self.patience_s):
                return None
            self._unread = None
            if self._deadline is not None:
                self._deadline = now
            elif not self.holder:
                # The answer tells what arrived and carries no data of ours.
                self._owe, self._last = True, False
        if self._cipher is not None and not self.cancelled:
            if not self.awaiting(now):
                # Whether the cipher is ready shows only when it is asked.
                self._seal(self.sent - self.base + 1)
            if self.refusal is not None:
                return None
            if self._mode_unknown:
                # What we announce may not be put off to a later word, so none is keyed. The
                # peer asks again where our answer would now come too late.
                self._owe &= now - self._quiet < _LATE_S
                return None
        if self.cancelled:
            if self._peer_closing:
                self.outcome = 'closed'
                return [self._control(CLOSED)]
            if self.awaiting(now) or not (self._owe or self.holder
                                          or now - self._quiet >= self.patience_s):
                return None
            self.holder, self._owe = True, False
            if self._deadline is not None:
                self._misses += 1
            return self._offer_close()
        self.answering = self._owe
        if self.answering:
            return self._answer(now)
        if self._deadline is not None:
            if now < self._deadline:
                return None
            self._deadline = None
            # A station of an older version does not hear format 42 at all.
            if (self._flight and self._flight_fmt is self._tones and self._silent
                    and not self._polls and not self._tones_proven):
                self._drop_tones()
            self._misses += 1
            if self._closing:
                return self._offer_close()
            if self._flight and self._misses % 3 or not self._ready:
                return self._poll()
            self._unanswered = True
            self._learn(0.)
        if not self.holder:
            if now - self._quiet < self.patience_s:
                return None
            self.holder, self._quiet = True, now
            return self._poll()
        if self._ready:
            if not self.started:
                first = self._control(ANSWERING, transmission=0xffff)
                return [first, _OPENING_GAP_S,
                        self._data(self._longest - _OPENING_GAP_S - first[0].seconds(1))]
            return [self._data(self._longest)]
        if ((self.finished or self.peer_finished) and self.started
                and not (self._unsent or self.unread)):
            return self._offer_close()
        return self._poll() if now >= self._next_poll else None

    def keyed(self, now: float) -> None:
        if self.outcome is not None:
            return
        if self._expecting:
            reply = self.controls[self._wanted()].seconds(1)
            self._deadline = now + reply + _REPLY_S + min(self._misses, 5)
            if self._wanted() >= 3:
                self._deadline += _SLOW_REPLY_S
        self._quiet, self._silent = now, True
        self._unread = None
        self._next_poll = now + _IDLE_POLLS_S[min(self._polls, len(_IDLE_POLLS_S) - 1)]

    def _answer(self, now: float) -> list[Part]:
        self._owe = False
        if not self._settled and self._theirs is None and self._mode:
            # Data came without the control word before it: ask for another.
            return self._poll()
        if self._peer_closing and not self.waiting and not self.unread and (
                self._blocked or not self._unsent):
            self._expecting = False
            self.outcome = 'closed'
            return [self._control(CLOSED)]
        joined = self._ready and self._may_send()
        answer = self._control(ANSWERING, joined=joined)
        self._expecting = False
        return [answer, self._data(self._longest - answer[0].seconds(1))] if joined else [answer]

    def _may_send(self) -> bool:
        return self._peer_closing or self._last and not self._parts

    def _offer_close(self) -> list[Part]:
        if self._closing >= _CLOSE_ATTEMPTS:
            self.outcome = 'lost'
            return [self._control(ABORT)]
        self._closing += 1
        if self.cancelled and self._flight and self.base < self.sent:
            # Only the peer knows how much of the last transmission to include
            # in the digest. End without a digest if it never answers.
            if self._closing == _CLOSE_ATTEMPTS:
                self.outcome = 'lost'
                return [self._control(ABORT)]
            return self._poll()
        self._expecting = True
        return [self._control(CLOSING)]

    def _poll(self) -> list[Part]:
        self._polls += 1
        self._expecting = True
        return [self._control(POLL)]

    def abort(self) -> list[Part]:
        self.outcome = 'aborted'
        return [self._control(ABORT)]

    def _wanted(self) -> int:
        level = (self.level if self.level is not None else 0.) - 3 * min(self._misses, 4)
        if self._tones_left > 0:
            return 5
        for step, fmt in enumerate(self.controls[:5]):
            if level >= reads_at(fmt) + _CONTROL_MARGIN:
                return step
        return 4

    def _asked(self) -> int:
        step = self._wanted()
        return 6 if step == 5 else step

    def _control(self, kind: int, transmission: int | None = None, *,
                 joined: bool = False) -> Part:
        self._announced = True
        closing = kind in (CLOSING, CLOSED)
        if transmission is None:
            own = kind == POLL
            transmission = self.counter if own else self.heard
        # CLOSING without FINISHED asks the peer to answer before sending any more data.
        finished = (self.finished or closing) and not (self.cancelled and kind == CLOSING)
        body = Control(
            kind, transmission, 0 if closing else self._map, self.in_order, self.waiting,
            self._asked(), bool(self.waiting or self._parts), finished,
            self.level, self._measured, short=self.width >= 2000,
            joined=joined, encryption=self._mode, sent_digest=self._tx_hash.digest()[:4],
            received_digest=(self._rx_hash.digest()[:4]
                             if kind == CLOSED or self.peer_finished else None)).pack()
        # The step the peer asked for may be out of date once answers fail to come.
        fmt = self.controls[min(5, self._step + self._misses // 2)]
        return fmt, fmt.id, [pack_control(body, self.session)]

    def _data(self, room: float) -> Part:
        missing = sorted((s for s in self._segments if not s.arrived),
                         key=lambda s: s.position)
        fmt = self._flight_fmt
        again = bool(missing)
        too_long = fmt is not None and fmt.seconds(1) > room - self._beyond
        unsent = fmt is None or not any(s.sent for s in missing)
        unproven = fmt is not None and self._failures and reads_at(fmt) > self._reached_db
        if missing and (unsent or too_long or fmt.tone or self._failures > 1
                        or self._carriers_lost or unproven):
            chosen = self._choose(sum(len(s.payload) for s in missing), room)
            if (unsent or too_long or chosen.tone != fmt.tone
                    or reads_at(chosen) < reads_at(fmt)):
                fmt, again = chosen, False
                missing = self._recut(missing, fmt)
        elif not missing:
            fmt = self._choose(self.base + self.waiting - self.sent, room)
        most = self._most(fmt, room - self._beyond)
        words = missing[:most]
        self.repeated, self.new_from = len(words), self.sent
        while len(words) < most:
            at = self.sent - self.base
            self._seal(at + fmt.payload * (most - len(words)))
            blob = bytes(self._outbound[at:at + fmt.payload])
            if not blob:
                break
            segment = Segment(self.sent, blob)
            self.sent = segment.end
            self._segments.append(segment)
            words.append(segment)
        self.again = sum(any(start < s.end and s.position < end for start, end in self._spans)
                         for s in words[:self.repeated])
        self._spans = [(s.position, s.end) for s in words]
        for segment in words:
            segment.sent = True
        last = self.sent == self.base + self.waiting
        # A robust word is always word 0, so only the same word may keep its number:
        # under a used one the peer's map would vouch for a word it never had.
        content = fmt.id, [(s.position, s.payload) for s in words]
        if not fmt.long_word or content != self._robust_sent:
            self.counter += 1
        same = self._robust_sent is not None and content[1] == self._robust_sent[1]
        self._robust_sent = content
        self._flight, self._flight_fmt = words, fmt
        self.carried, self.position = sum(len(s.payload) for s in words), words[0].position
        self.attempt = self.attempt + 1 if same else 1
        self.holder, self._expecting, self._polls = True, True, 0
        step = self._asked()
        packed = [pack_data(fmt, DataWord(s.position % _POSITIONS, s.payload, self.counter & 0xff,
                                          i, len(words), step, last), self.session)
                  for i, s in enumerate(words)]
        if fmt.long_word:
            return fmt, 0, packed
        value = ((fmt.id - 50 if fmt.short else fmt.id) | len(words) - 1 << 5
                 | (self.counter & 3) << 11 | step << 13 | last << 16 | again << 17)
        return fmt, value, packed

    def _recut(self, missing: list[Segment], fmt: Format) -> list[Segment]:
        runs: list[list[int]] = []
        for s in missing:
            if runs and runs[-1][1] == s.position:
                runs[-1][1] = s.end
            else:
                runs.append([s.position, s.end])
        self._segments = [s for s in self._segments if s.arrived]
        out = []
        for start, end in runs:
            for at in range(start, end, fmt.payload):
                stop = min(at + fmt.payload, end)
                out.append(Segment(at, bytes(self._outbound[at - self.base:stop - self.base])))
        self._segments += out
        return out

    def _most(self, fmt: Format, room: float) -> int:
        if fmt.long_word:
            return 1
        limit = min(room, _PROBE_S) if self._carriers_lost else room
        most = 1
        while most < 64 and fmt.seconds(most + 1) <= limit:
            most += 1
        return most

    def _choose(self, size: int, room: float) -> Format:
        tones = self._tones
        if self._tones_left > 0 and tones.seconds(1) <= room:
            return tones
        room -= self._beyond
        path = self.path if self.path is not None else 3.
        if self._understates or self._trial:
            path += float(np.clip((7 - path) * .4, 0, 3.6))
        best, rate = min(self._full, key=lambda f: (max(room, f.seconds(1)), reads_at(f))), 0.
        best = next((f for f in self._robust if f.seconds(1) <= room), best)
        formats = self._full + (self._short if self._peer_short else [])

        def speed(fmt: Format) -> float:
            words = min(-(-size // fmt.payload), self._most(fmt, room))
            return min(size, words * fmt.payload) / (fmt.seconds(words) + _TURN_S)

        if self._share and self._flight_fmt is not None:
            # A format that could carry less than the last one did, losses and all, is no
            # step to safety.
            least = self._share * speed(self._flight_fmt)
            formats = [f for f in formats if f.seconds(1) <= room and speed(f) >= least]
            best = min(formats, key=reads_at, default=best)
        for fmt in formats:
            if reads_at(fmt) + self.margin > path or fmt.seconds(1) > room:
                continue
            if (self._carriers_lost and self._unanswered
                    and reads_at(fmt) > _UNANSWERED_NEEDS_DB):
                continue
            if (fast := speed(fmt)) > rate:
                best, rate = fmt, fast
        return best
