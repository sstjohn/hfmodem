# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Following other stations' Burst links by ear."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import chain, permutations

import numpy as np

from .. import crc
from . import cipher, wire
from .discovery import Discovery, DiscoveryReceiver, samples
from .formats import CALL, CALL_SLOW, CARRIERS, SAMPLE_RATE, SYMBOL, format_ids
from .midway import Midway, Sighting, solve
from .receiver import BurstReceiver, Frame, Word, combine

_POSITIONS = 1 << 24
# How long an answer to an offer may take, and a link stay silent.
_ANSWER_S, _SILENT_S = 30., 120.
_CLOSED_S = 15.
_REPLY_S = 1.2
# The longest pause of a station that holds the channel and has nothing to send.
_IDLE_S = 4.
# A link is read from its first frame, and that may be a word of 29 s after its heading.
_RECENT_S = 40
# Two stations this far apart in frequency are told apart by it. One reads the same to 1 Hz.
_APART_HZ = 2.
# As many stations are tried in pairs for the names of a link.
_STATIONS = 100
_TAIL = 1 << 16
_KINDS = {wire.ANSWERING: 'ack', wire.POLL: 'poll', wire.CLOSING: 'closing',
          wire.CLOSED: 'closed', wire.ABORT: 'abort'}
# Frames sent in one go follow each other within this.
_JOINED_S = .25
_MODULATION = {2: 'QPSK', 4: '16QAM', 6: '64QAM', 8: '256QAM'}


def _ahead(position: int, of: int) -> int:
    return (position - of + _POSITIONS // 2) % _POSITIONS - _POSITIONS // 2


def describe(frame: Frame) -> str:
    """The waveform of a frame and how well it was heard."""
    fmt = frame.fmt
    form = f'{fmt.tones}-tone' if fmt.tone else _MODULATION[fmt.bits]
    heard = '' if np.isnan(frame.snr) else f', S/N {frame.snr:.0f} dB'
    return f'{form} {fmt.width} Hz, format {fmt.id}{heard}'


@dataclass(frozen=True)
class Link:
    """What is remembered of a link, to know its stations again after a silence."""
    pair: tuple[str, str] = ('', '')
    #: The frequency each was heard at, the caller's first if ``placed``.
    hz: tuple[float | None, float | None] = (None, None)
    placed: bool = True


@dataclass(frozen=True)
class Told:
    """One thing heard: ``text`` is its line, and the fields are what the line says.

    ``kind`` is offer, link, midway, unread, mode, data, encrypted, missed, closed or
    aborted. ``sender`` is empty where the stations are not told apart.
    """
    at: int
    kind: str
    text: str
    caller: str = ''
    called: str = ''
    sender: str = ''
    data: bytes = b''
    detail: str = ''
    hz: float = 0.
    session: int = 0
    link: Link = Link()


@dataclass(frozen=True)
class Heard:
    """One transmission, from its first preamble to the end of its last word.

    ``kind`` is offer, accept, ack, poll, closing, closed, abort or data, and control where a
    control word could not be read. ``whole`` says that every word passed its check.
    """
    start: int
    end: int | None
    kind: str
    format: int | None
    whole: bool
    hz: float
    snr: float
    caller: str = ''
    called: str = ''
    sender: str = ''
    #: callsign, answer, frequency, byte counts or turn.
    sender_from: str = ''
    session: int | None = None
    words: tuple[wire.DataWord, ...] = ()
    #: How many words it held; None while no word of it told.
    count: int | None = None
    encryption: int = 0


@dataclass
class _Offer:
    pair: tuple[str, str]
    caller: bytes
    session: int
    width: int
    hz: float
    until: float
    ears: list[BurstReceiver | DiscoveryReceiver]


class _Side:
    """One station's byte stream, as far as it was heard."""

    def __init__(self, known: bool = True) -> None:
        # The bytes before ``end``, as many as a repeated word may be compared with.
        self.end, self.tail = 0, bytearray()
        self.known = known
        self.later: dict[int, bytes] = {}
        self.mode: int | None = None
        self.cipher: cipher.StreamCipher | None = None
        self.unread = False
        self.missed = not known
        self.heard = 0
        self.hz: float | None = None

    def distance(self, word: wire.DataWord) -> int:
        """How badly a word fits as this station's next one."""
        if not self.known:
            return 0
        ahead = _ahead(word.position, self.end)
        at = len(self.tail) + ahead
        if at >= 0 and self.tail[at:at + len(word.payload)] == word.payload:
            return 0
        return abs(ahead)

    def begin(self, position: int) -> None:
        """The first byte heard of a stream that began earlier."""
        if not self.known:
            self.end, self.known = position, True

    def skip(self, count: int) -> None:
        self._extend(bytes(min(count, _TAIL)))
        self.end += max(0, count - _TAIL)
        self.missed = True

    def _extend(self, data: bytes) -> None:
        self.tail += data
        self.end += len(data)
        del self.tail[:-_TAIL]

    def add(self, word: wire.DataWord) -> None:
        self.begin(word.position)
        at = self.end + _ahead(word.position, self.end)
        if at + len(word.payload) > self.end:
            self.later[at] = max(self.later.get(at, b''), word.payload, key=len)

    def take(self) -> bytes:
        """The bytes that have come to be in order."""
        got = bytearray()
        for at in sorted(self.later):
            if at > self.end:
                break
            new = self.later.pop(at)[self.end - at:]
            self._extend(new)
            got += new
        self.heard += len(got)
        return bytes(got)


class BurstMonitor:
    """``feed`` takes audio at 12 kHz and returns what it ``Told``.

    A link is followed from its call on, or from any later frame. The call holds the names of
    its stations and nothing after it does, so ``stations`` lists some to try them with.
    ``links`` are those of another monitor, by session value. ``on_heard`` is given every
    transmission ``Heard``, repeats and bare acknowledgements too.
    """

    def __init__(self, widths=tuple(CARRIERS), stations=(), links=(), on_heard=None) -> None:
        self._at = 0
        self._on_heard = on_heard
        self._keyed: list[Frame] = []
        self._opening: tuple[int, str] = -SAMPLE_RATE, ''
        self._calls: dict[int, tuple[str, str]] = {}
        self._requests: list[int] = []
        self._stations = OrderedDict.fromkeys([*stations][-_STATIONS:])
        self._hunting = [BurstReceiver(w, wire.CALLING, formats={CALL, CALL_SLOW}, synced=(38,))
                         for w in widths]
        if max(widths) >= 2000:
            self._hunting.append(DiscoveryReceiver())
        self._midway = Midway(widths)
        self._expected: dict[int, tuple[str, str]] = {}
        self._sighted: OrderedDict[int, float] = OrderedDict()
        self._headings: dict[int, Frame] = {}
        self._offer: _Offer | None = None
        self._hunted = 0
        self._pair = '', ''
        # The session values of the link last followed, and of the one last closed.
        self._value = self._closed = 0
        self._links = OrderedDict(links)
        self._stream: BurstReceiver | None = None
        self._until, self._hz = 0., 0.
        self._recent = np.empty(0, dtype=np.float32)
        self._lines: list[Told] = []

    def called(self, caller: str, target: str, at: int | None = None) -> None:
        """An ARDOP connect request, whose stations a short Burst offer does not name."""
        self._calls[crc.session_id(caller, target)] = caller, target
        # A file's requests may all be known before its first Burst frame.
        if at is not None and at > self._at:
            heappush(self._requests, at)
        else:
            self._shorten(self._at if at is None else at)
        self.on_dial(caller)
        self.on_dial(target)

    def _shorten(self, at: float) -> None:
        if self._stream is not None and at > self._heard:
            self._until = min(self._until, at + _CLOSED_S * SAMPLE_RATE)

    def on_dial(self, station: str) -> None:
        """A station that is on this dial, and may be one of a link's."""
        self._stations[station] = None
        self._stations.move_to_end(station)
        while len(self._stations) > _STATIONS:
            self._stations.popitem(last=False)

    def feed(self, audio: np.ndarray) -> list[Told]:
        for start in range(0, len(audio), SAMPLE_RATE):
            self._hear(audio[start:start + SAMPLE_RATE])
        lines, self._lines = self._lines, []
        return lines

    def skip(self, count: int) -> None:
        """Audio that will not be heard."""
        self._at += count
        self._recent = self._recent[:0]

    def _hear(self, audio: np.ndarray) -> None:
        at, self._at = self._at, self._at + len(audio)
        self._recent = np.concatenate((self._recent, audio))[-_RECENT_S * SAMPLE_RATE:]
        if self._stream is not None and self._at > self._until:
            self._finish()
            self._stream = None
        if self._stream is not None:
            for what, frame, words in self._stream.push(audio, at):
                self._follow(what, frame, words)
        self._hunt()
        if self._stream is None or self._value == self._closed:
            for sighting in self._midway.push(audio, at):
                self._sight(sighting)
                if self._stream is not None and self._value != self._closed:
                    break
        while self._requests and self._requests[0] <= self._at:
            self._shorten(heappop(self._requests))

    def close(self) -> None:
        """The end of the audio: report a transmission still waiting for what may follow it."""
        self._keyed_out()

    def _heard_opening(self, kind: str, event, *, end: float | None = None, **facts) -> None:
        """An offer or its answer, which more than one of the receivers may read."""
        start = int(event.start)
        before, self._opening = self._opening, (start, kind)
        if self._on_heard is None or before[1] == kind and abs(start - before[0]) < SYMBOL:
            return
        found = isinstance(event, Discovery)
        self._on_heard(Heard(start, event.start + samples(event.mode) if found else int(end or event.end),
                             kind, None if found else event.fmt.id, True, event.hz, event.snr,
                             count=1, **facts))

    def _keyed_out(self, sender: str = '', sender_from: str = '') -> None:
        frames, self._keyed = self._keyed, []
        if self._on_heard is None or not frames:
            return
        controls = [f for f in frames if f.fmt.control]
        data = [f for f in frames if not f.fmt.control]
        control = next((wire.Control.unpack(w.body[:18]) for f in controls for w in f.words
                        if w.body is not None), None)
        words = tuple(word for f in data for w in f.words if w.body is not None
                      and (word := wire.unpack_data(f.fmt, w.body)) is not None)
        count = None if any(f.count is None for f in frames) else sum(f.count for f in data or frames)
        kind = 'data' if data else _KINDS.get(control.kind, 'control') if control else 'control'
        told = (data or frames)[0]
        self._on_heard(Heard(
            int(frames[0].start), int(frames[-1].end), kind, told.fmt.id,
            all(f.good == len(f.words) == f.count for f in frames), told.hz, told.snr,
            *self._pair, sender, sender_from, self._value, words, count, self._mode() or 0))

    def _hunt(self) -> None:
        # A good frame accounts for its own audio. Keep the gap before the next
        # one so that even the first offer in a pause is heard from its start.
        if self._stream is not None:
            self._hunted = max(self._hunted, int(self._heard))
            wait = _CLOSED_S if self._stream.busy else _REPLY_S
            if self._offer is None and self._at - self._heard < wait * SAMPLE_RATE:
                return
        base = self._at - len(self._recent)
        at = max(base, self._hunted)
        # Catch up a second at a time if a long word could not be read.
        self._hunted = min(self._at, at + 2 * SAMPLE_RATE)
        audio = self._recent[at - base:self._hunted - base]
        if self._offer is not None and at > self._offer.until:
            self._offer = None
        for ear in self._hunting:
            for event in ear.push(audio, at):
                self._hear_offer(ear, event)
        if self._offer is not None:
            for ear in self._offer.ears:
                for event in ear.push(audio, at):
                    self._hear_answer(event)

    def _say(self, kind: str, text: str, at: float, *, sender: str = '', data: bytes = b'',
             detail: str = '') -> None:
        self._lines.append(Told(int(at), kind, text, *self._pair, sender, data, detail,
                                self._hz, self._value,
                                self._links.get(self._value, Link())))

    @property
    def _both(self) -> str:
        return ' > '.join(self._pair) if self._pair[0] else 'unnamed stations'

    def _hear_offer(self, ear, event) -> None:
        if isinstance(event, Discovery):
            calls, at = self._calls.get(event.session), event.start
            offer = wire.Capsule.unpack(event.capsule)
            width = 2000 if offer is None or offer.limited else 2400
            if offer is not None and offer.step in (wire.OFFER, wire.ANSWER):
                side = offer.step == wire.ANSWER
                self._heard_opening('accept' if side else 'offer', event, session=event.session,
                                    **(dict(caller=calls[0], called=calls[1], sender=calls[side],
                                            sender_from='answer' if side else 'session')
                                       if calls else {}))
        else:
            what, frame, words = event
            if what != 'words':
                return
            if words[0].body is None:
                if solved := solve(frame.fmt, words[0].llr):
                    self._sight(Sighting(ear.width, solved[0], frame, solved[1]))
                return
            call = wire.unpack_burst_call(words[0].body[:18])
            if call is None:
                return
            calls, offer, at, width = call[:2], call[2], frame.start, ear.width
            self._heard_opening('offer', frame, caller=calls[0], called=calls[1], sender=calls[0],
                                sender_from='callsign')
        pending = self._offer
        if offer is not None and offer.step == wire.ANSWER and isinstance(event, Discovery):
            if (self._stream is None and (pending is None or event.session != pending.session
                                          or offer.caller != pending.caller)):
                self._expect(offer, width, session=event.session)
            return
        if (calls is None or offer is None or offer.step != wire.OFFER
                or not wire.marked(offer.caller)):
            return
        if self._stream is not None and calls == self._pair and offer.caller == self._caller:
            return
        self._shorten(at)
        until = self._hunted + _ANSWER_S * SAMPLE_RATE
        if pending and calls == pending.pair and offer.caller == pending.caller:
            pending.until = until
            return
        hz = event.hz if isinstance(event, Discovery) else frame.hz
        session = crc.session_id(*calls)
        reply = wire.reply_value(session, *calls)
        widths = (2400, 2000) if width == 2400 else (width,)
        ears = [BurstReceiver(w, reply, formats={18, CALL_SLOW, 23}, synced=(38,))
                for w in widths]
        if width >= 2000:
            ears.append(DiscoveryReceiver())
        self._offer = _Offer(calls, offer.caller, session, width, hz, until, ears)
        self._lines.append(Told(int(at), 'offer', f'{calls[0]} > {calls[1]}  offers Burst',
                                *calls, hz=hz))

    def _hear_answer(self, event) -> None:
        offer = self._offer
        if offer is None:
            return
        if isinstance(event, Discovery):
            raw = event.capsule if event.session == offer.session else b''
            start, end = event.start, event.start + samples(event.mode)
        else:
            what, frame, words = event
            start, end = frame.start, int(frame.end)
            raw = (words[0].body or b'')[:18] if what == 'words' else b''
        answer = wire.Capsule.unpack(raw)
        if (answer is None or answer.step != wire.ANSWER or answer.caller != offer.caller
                or not wire.marked(answer.answerer)):
            return
        self._heard_opening('accept', event if isinstance(event, Discovery) else frame, end=end,
                            caller=offer.pair[0], called=offer.pair[1], sender=offer.pair[1],
                            sender_from='answer')
        if self._stream is not None:
            self._finish()
        self._offer = None
        self._pair, self._width = offer.pair, 2000 if answer.limited else offer.width
        name = wire.stream_name(answer, min(self._width, 2000), offer.session, *self._pair)
        self._begin(wire.session_value(name), end)
        self._caller = answer.caller
        self._sides[0].hz = offer.hz
        self._hz = self._sides[1].hz = event.hz if isinstance(event, Discovery) else frame.hz
        self._remember()
        self._say('link', f'{self._both}  Burst link, {self._width} Hz', start,
                  detail=f'{self._width} Hz')
        self._catch_up(end)

    def _begin(self, value: int, end: float, *, midway: bool = False) -> None:
        self._value = value
        self._caller = None
        self._heard = end
        self._stream = BurstReceiver(self._width, value,
                                     formats=set(format_ids(self._width)) - {CALL, CALL_SLOW})
        self._until = self._at + _SILENT_S * SAMPLE_RATE
        self._sides = _Side(not midway), _Side(not midway)
        self._sender: int | None = None
        self._unanswered, self._began, self._ended = False, 0., end
        # Whether this transmission held data of which nothing was read, and whether the
        # one before did, so that whose turn it is now cannot be told.
        self._lost = self._unsure = False
        self._control: wire.Control | None = None
        self._data: list[wire.DataWord] = []
        self._carrier: Frame | None = None
        self._last: Frame | None = None
        # Soft copies of words that could not be read, for the same words sent again.
        self._kept: tuple[int, list[np.ndarray]] = -1, []
        # What a link heard midway carried before a control word gave its encryption mode.
        self._held: list[tuple[int, bytes, Frame, Frame]] | None = [] if midway else None
        self._told_mode: int | None = None
        # Whether the sender is certain, and whether the two streams are each one station's.
        self._named = self._apart = True
        # Whether the first of the sides is known to be the caller.
        self._placed = not midway or not self._pair[0]

    def _catch_up(self, since: float) -> None:
        kept = self._at - len(self._recent)
        since = max(int(since), kept)
        for event in self._stream.push(self._recent[since - kept:], since):
            self._follow(*event)

    def _expect(self, answer: wire.Capsule, width: int, *, session: int | None = None,
                reply: int | None = None) -> None:
        """An answer whose offer was not heard. It has all that names the link but the two
        callsigns, and those that fit it are kept until a frame of the link confirms them."""
        self._expected.clear()
        if not (wire.marked(answer.caller) and wire.marked(answer.answerer)):
            return
        for pair in dict.fromkeys(chain(self._calls.values(), permutations(self._stations, 2))):
            number = crc.session_id(*pair)
            if (session in (None, number)
                    and (reply is None or wire.reply_value(number, *pair) == reply)):
                name = wire.stream_name(answer, min(width, 2000), number, *pair)
                self._expected[wire.session_value(name)] = pair

    def _sight(self, seen: Sighting) -> None:
        """A frame of a link that is not being followed."""
        value, frame, body = seen.session, seen.frame, seen.body
        if value in (self._closed, wire.CALLING):
            return
        if self._stream is not None and (self._value != self._closed or body is None):
            return
        pair = self._expected.get(value, self._links.get(value, Link()).pair)
        if body is None:
            before = self._sighted.get(value)
            self._sighted[value] = frame.start if before != -1. else before
            if before == -1.:
                self._heard_heading(value, frame, pair)
            elif before is None:
                self._headings[value] = frame
            # Two headings with the same 16 bits are no accident.
            if before is not None and 0 <= before < frame.start - SYMBOL:
                self._sighted[value], self._value = -1., value
                self._pair, self._hz = pair, frame.hz
                self._say('unread', f'Burst, {describe(frame)}: heard, not read', frame.start,
                          detail=describe(frame))
                for one in (self._headings.pop(value), frame):
                    self._heard_heading(value, one, pair)
            while len(self._sighted) > 16:
                self._headings.pop(self._sighted.popitem(last=False)[0], None)
            return
        if frame.fmt.control and wire.marked(body[2:10]):
            if (answer := wire.Capsule.unpack(body[:18])) and answer.step == wire.ANSWER:
                self._heard_opening('accept', frame)
                self._expect(answer, seen.width, reply=value)
            return
        self._keyed_out()
        self._pair, self._width, self._hz = pair, seen.width, frame.hz
        self._begin(value, frame.start, midway=True)
        if value in self._links:
            before = self._links[value]
            self._sides[0].hz, self._sides[1].hz = before.hz
            self._placed = before.placed and (None not in before.hz or not pair[0])
            self._catch_up(frame.start - SYMBOL)
            return
        self._say('midway', (f'{self._both}  Burst link heard midway, {seen.width} Hz' if pair[0] else
                             f'Burst link heard midway, {seen.width} Hz: only its call names the '
                             'stations'), frame.start, detail=describe(frame))
        self._catch_up(frame.start - SYMBOL)

    def _heard_heading(self, value: int, frame: Frame, pair: tuple[str, str]) -> None:
        if self._on_heard is not None:
            self._on_heard(Heard(int(frame.start), None, 'control' if frame.fmt.control else 'data',
                                 frame.fmt.id, False, frame.hz, frame.snr, *pair, session=value))

    def _follow(self, what: str, frame: Frame, words: list[Word]) -> None:
        if what == 'begin' and self._keyed and (
                frame.start - self._keyed[-1].end > _JOINED_S * SAMPLE_RATE):
            self._keyed_out()
        if what == 'end' and frame.words:
            self._keyed.append(frame)
        if what == 'begin' and self._control is None and not self._data:
            self._began = frame.start
        data = not (frame.fmt.control or frame.fmt.long_word)
        if what == 'begin' and data and not frame.value >> 17 & 1:
            self._kept = -1, []
        if what == 'end' and data:
            self._kept = frame.fmt.id, [w.llr for w in frame.words if w.body is None]
            self._lost = not any(w.body for w in frame.words)
        if what == 'over':
            self._over(frame)
        if what != 'words':
            return
        for w in words:
            if w.body is None and data and self._kept[0] == frame.fmt.id:
                w.body = combine(self._kept[1], frame.fmt, w, self._value)
            if w.body is None:
                continue
            # A good control word can be followed by a data word longer than the short watch.
            self._heard = frame.end
            self._until = self._at + _SILENT_S * SAMPLE_RATE
            self._hz = frame.hz
            if frame.fmt.control:
                self._control = wire.Control.unpack(w.body[:18])
            elif (word := wire.unpack_data(frame.fmt, w.body)) is not None:
                self._data.append(word)
                self._carrier = frame
                if frame.fmt.long_word:
                    frame.count = max(word.count, len(frame.words))

    def _over(self, frame: Frame) -> None:
        control, self._control = self._control, None
        data, self._data = self._data, []
        first = self._sender is None
        if control is None and not data:
            self._unsure |= self._lost
            self._lost = False
            self._keyed_out()
            return
        likely, sure = self._likely(control, bool(data))
        sure &= not self._unsure
        self._unsure, self._lost = self._lost, False
        opening = (first and control is not None and control.kind == wire.ANSWERING
                   and control.transmission == 0xffff)
        if first and not self._sides[0].known:
            self._placed |= opening
            likely = 0

        def misfit(sender: int) -> tuple[int, bool]:
            # Neither station names itself. Its data goes on from its own last, and what
            # it has received is what the other one has sent.
            off = sum(self._sides[sender].distance(word) for word in data[:1])
            if control is not None:
                other = self._sides[1 - sender]
                off += abs(_ahead(control.in_order, other.end)) if other.known else 0
            return off, sender != likely
        tuned = self._tuned()
        self._sender = sender = min((0, 1), key=misfit) if tuned is None else tuned
        # What was missed adds the same to both sums, or more to the wrong one, so with
        # both numbers a better fit is certain, unless the two streams may have been taken
        # for each other before.
        fits_better = misfit(sender)[0] < misfit(1 - sender)[0]
        if tuned is not None:
            self._named = self._apart = True
        elif fits_better and data and control is not None:
            self._named = self._apart
        else:
            self._named &= sure and sender == likely
        heard = [side.end for side in self._sides]
        # The caller pauses after its opening word before sending its data.
        self._unanswered = (bool(data) or control.kind in (wire.POLL, wire.CLOSING)
                            or opening and not control.joined)
        self._ended, self._last = frame.end, frame
        side = self._sides[sender]
        if self._named:
            side.hz = self._hz
        self._remember()
        sure = self._sure(sender) if self._pair[0] else ''
        how = ('frequency' if tuned is not None else
               'byte counts' if fits_better and data and control is not None else 'turn')
        self._keyed_out(sure, how if sure else '')
        if control is not None:
            if control.kind != wire.ABORT:
                side.mode = control.encryption
                self._release()
                self._tell_mode(frame)
            self._missed(1 - sender, control.in_order, frame)
        for word in data:
            side.add(word)
        if blob := side.take():
            self._tell(sender, blob, frame)
        if heard != [side.end for side in self._sides]:
            self._apart &= self._named
        if control is not None and control.kind in (wire.CLOSED, wire.ABORT):
            self._finish()
            kind = 'closed' if control.kind == wire.CLOSED else 'aborted'
            ways = (', '.join(f'{side.heard} B from {self._label(n)}'
                              for n, side in enumerate(self._sides))
                    if self._named and self._placed else
                    f'{sum(side.heard for side in self._sides)} B')
            self._say(kind, f'{self._both}  Burst link {kind}', frame.start, detail=f'heard {ways}')
            self._until, self._closed = self._at + _CLOSED_S * SAMPLE_RATE, self._value

    def _remember(self) -> None:
        self._links[self._value] = Link(self._pair, tuple(s.hz for s in self._sides), self._placed)
        self._links.move_to_end(self._value)
        while len(self._links) > 16:
            self._links.popitem(last=False)

    def _tuned(self) -> int | None:
        """Who sent this, by its frequency, where that tells the two stations apart."""
        off = [None if side.hz is None else abs(self._hz - side.hz) for side in self._sides]
        if None in off:
            # Only one of them was heard so far, and this is not the one.
            [near] = [n for n, by in enumerate(off) if by is not None] or [None]
            return None if near is None or off[near] < _APART_HZ else 1 - near
        apart = abs(self._sides[0].hz - self._sides[1].hz)
        return None if apart < _APART_HZ or min(off) > apart / 3 else off.index(min(off))

    def _likely(self, control: wire.Control | None, data: bool) -> tuple[int, bool]:
        """Who sent this, by whose turn it was, and whether that is sure."""
        answers = control is not None and control.kind in (wire.ANSWERING, wire.CLOSED)
        last = self._sender
        # After a silence, others may have gone out that were not heard here.
        silent = (self._began - self._ended) / SAMPLE_RATE
        if last is None:
            # Only a caller's first transmission answers none.
            return int(answers and control.transmission != 0xffff), silent < _IDLE_S
        if self._unanswered:
            late = silent > _REPLY_S
            return (last if late or not answers else 1 - last), not late
        return (last if answers else 1 - last), silent < (_REPLY_S if answers else _IDLE_S)

    def _call(self, sender: int) -> str:
        if self._named and self._placed:
            return self._label(sender)
        return ' or '.join(self._pair) if self._pair[0] else 'one of the stations'

    def _label(self, side: int) -> str:
        return self._pair[side] or f'station {"AB"[side]}'

    def _mode(self) -> int | None:
        """The link's mode once both have announced one; a single one while that is all."""
        ours, theirs = (side.mode for side in self._sides)
        if ours is None or theirs is None:
            return ours if theirs is None else theirs
        return ours if ours == theirs else cipher.OFF

    def _tell_mode(self, frame: Frame) -> None:
        mode = self._mode()
        if None in (side.mode for side in self._sides) or mode == self._told_mode:
            return
        self._told_mode = mode
        state = f'encrypted ({cipher.name(mode)})' if mode else 'in the clear'
        self._say('mode', f'{self._both}  link is {state}', frame.start, detail=state)

    def _missed(self, sender: int, received: int, frame: Frame) -> None:
        """The other station has bytes of this one that were not heard here."""
        side = self._sides[sender]
        side.begin(received)
        while (gap := _ahead(received, side.end)) > 0:
            self._pass_over(sender, min([gap, *(at - side.end for at in side.later)]), frame)

    def _pass_over(self, sender: int, gap: int, frame: Frame) -> None:
        side = self._sides[sender]
        side.skip(gap)
        self._say('missed', f'{self._call(sender)}: {gap} B not heard', frame.start,
                  sender=self._sure(sender), detail=f'{gap} B')
        if blob := side.take():
            self._tell(sender, blob, frame)

    def _finish(self) -> None:
        """Tell what still waits for bytes before it, once none can come."""
        self._keyed_out()
        self._release()
        for sender, side in enumerate(self._sides):
            while side.later:
                self._pass_over(sender, min(side.later) - side.end, self._last)

    def _tell(self, sender: int, blob: bytes, frame: Frame) -> None:
        carrier = self._carrier or frame
        if self._held is not None:
            self._held.append((sender, blob, frame, carrier))
        else:
            self._tell_of(sender, blob, frame, carrier)

    def _release(self) -> None:
        held, self._held = self._held, None
        for told in held or ():
            self._tell_of(*told)

    def _tell_of(self, sender: int, blob: bytes, frame: Frame, carrier: Frame) -> None:
        call, mode = self._call(sender), self._mode()
        speed = 8 * len(blob) / max((carrier.end - carrier.start) / SAMPLE_RATE, 1e-3)
        said = dict(sender=self._sure(sender), detail=f'{describe(carrier)}, {speed:.0f} bit/s')
        if mode:
            plain = self._read(self._sides[sender], mode, blob)
            if plain is None:
                self._say('encrypted', f'{call}: {len(blob)} B encrypted ({cipher.name(mode)})',
                          frame.start, **said)
                return
            if not plain:
                return
            blob = plain
        self._say('data', f"{call}: {blob.decode('utf-8', 'replace')!r}", frame.start,
                  data=blob, **said)

    def _sure(self, sender: int) -> str:
        return self._label(sender) if self._named and self._placed else ''

    def _read(self, side: _Side, mode: int, blob: bytes) -> bytes | None:
        """The bytes of an encrypted stream, or None where the provider cannot read them."""
        provider = cipher.provider()
        side.unread |= side.missed or provider is None
        if side.unread:
            return None
        try:
            if side.cipher is None:
                side.cipher = provider.open(mode, cipher.LinkContext(*self._pair, False, True))
            if side.cipher is not None:
                return bytes(side.cipher.decrypt(blob))
        except Exception:
            pass
        side.unread = True
        return None
