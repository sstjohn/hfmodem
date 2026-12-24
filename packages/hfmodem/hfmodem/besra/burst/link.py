# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Agreeing on Burst with the far station, and running the stream."""
from __future__ import annotations

import logging
import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .. import crc
from . import discovery, wire
from .code import discovery_code, interleaver, stream_code
from .formats import (CALL, CALL_SLOW, CALL_SYNCED, CONTROL_STEPS, SAMPLE_RATE, format_at,
                      format_ids)
from .receiver import BurstReceiver, Frame
from .stream import Part, Stream
from .waveform import render

log = logging.getLogger(__name__)

WIDTHS = (500, 1000, 2000)
_PEAK = 30000.

_OFFER_LIFE_S = {2000: 17., 1000: 22., 500: 22.}
_AGREED_LIFE_S = 90.
_CALLED_LIFE_S = 30.
_LINGER_S = 12.
_CLOSE_GRACE_S = 60.
_ANSWERS = {CALL: (18, .2), CALL_SLOW: (23, .6), CALL_SYNCED: (38, .6)}
_GAP_S = .1
# How long a link goes on past the session's timeout while data waits or answers are missed,
# and how many of these in a row end it there.
_GRACE_S, _UNANSWERED = 60., 4

_building = threading.Lock()


def _build_codes() -> None:
    with _building:
        discovery_code()
        for width in WIDTHS:
            for fid in format_ids(width):
                fmt = format_at(fid, width)
                stream_code(fmt.k, fmt.n)
                interleaver(fmt.n)


class _Channel:
    """Tells how long the channel has been quiet since a frame, by its level during it."""
    BLOCK = SAMPLE_RATE // 5
    MEMORY = 300
    LEAST_DB = -5.

    def __init__(self, width: int) -> None:
        hz = np.fft.rfftfreq(self.BLOCK, 1 / SAMPLE_RATE)
        self._inside = np.abs(hz - 1500) < width / 2
        self._x = np.empty(0, dtype=np.float32)
        self._at = 0
        self._levels: deque[tuple[int, float]] = deque(maxlen=self.MEMORY)
        self._bar: float | None = None
        self._since = 0

    def feed(self, audio: np.ndarray, at: int) -> None:
        if at != self._at + len(self._x):
            self._x, self._at = self._x[:0], at
        self._x = np.concatenate((self._x, audio))
        while len(self._x) >= self.BLOCK:
            block, self._x = self._x[:self.BLOCK], self._x[self.BLOCK:]
            self._at += self.BLOCK
            level = np.mean(np.abs(np.fft.rfft(block)[self._inside]) ** 2)
            self._levels.append((self._at, float(level)))
            self._look(3)

    def _look(self, blocks: int) -> None:
        """A quiet starts afresh where the latest blocks hold more than noise."""
        latest = [v for at, v in list(self._levels)[-blocks:] if at - self.BLOCK >= self._since]
        if self._bar is not None and latest and np.mean(latest) > self._bar:
            self._since = self._at

    def mark(self, frame: Frame) -> None:
        during = [v for at, v in self._levels
                  if frame.start <= at - self.BLOCK and at <= frame.end]
        self._bar = None
        if during and frame.snr >= self.LEAST_DB:
            # Half way, in dB, from the level with the frame to that of the noise alone.
            self._bar = np.mean(during) / np.sqrt(1 + 10 ** (frame.snr / 10))
            self._since = int(frame.end)

    @property
    def quiet(self) -> float | None:
        return None if self._bar is None else (self._at - self._since) / SAMPLE_RATE


@dataclass
class _Ear:
    receiver: BurstReceiver | discovery.DiscoveryReceiver
    hear: Callable


class BurstLink:
    def __init__(self, modem) -> None:
        self.modem = modem
        self.caller = False
        self.width = 0
        self._at = 0
        self._linger: tuple[_Ear, np.ndarray, float] | None = None
        self._coming = None
        self.stream: Stream | None = None
        self.name = b''
        self.reset()
        threading.Thread(target=_build_codes, name='besra-burst-codes', daemon=True).start()

    def reset(self) -> None:
        self.phase = 'legacy'
        self.stream = None
        self._channel: _Channel | None = None
        self._ears: list[_Ear] | None = None
        self._offer: wire.Capsule | None = None
        self._answer: wire.Capsule | None = None
        self._due: tuple[float, np.ndarray, str] | None = None
        self._deadline = self._next = self._closing_by = 0.
        self._attempt = self._budget = 0
        self._called = self._keyed_zero = False
        self._heard_snr: float | None = None

    @property
    def session(self):
        return self.modem._session

    @property
    def owns(self) -> bool:
        return self.phase in ('calling', 'open')

    @property
    def keys_next(self) -> bool:
        return self.owns or self._due is not None

    @property
    def busy(self) -> bool:
        return any(e.receiver.busy for e in self._ears or ())

    @property
    def in_flight(self) -> int:
        return self.stream.in_flight if self.stream is not None else 0

    def _now(self) -> float:
        return self.session._now

    def established(self, remote: str, bandwidth: int) -> None:
        if self.phase != 'legacy':
            return
        self._linger = None
        if (bandwidth not in WIDTHS or self.session.bandwidth_forced
                or not self.fits(*self._calls())):
            return
        self.width = self._widest(bandwidth)
        if not self.caller:
            self._phase('armed')
            return
        self._offer = self._fresh_offer(0x85 if bandwidth == 2000 else 0x6f)
        self._phase('offering')
        self._deadline = self._now() + _OFFER_LIFE_S[bandwidth]
        self._next = self._now() + _GAP_S
        self._status(f'PROBING {uuid.UUID(int=0)}')

    def _widest(self, bandwidth: int) -> int:
        return 2400 if bandwidth == 2000 and self.session.burst_wide else bandwidth

    def _widths(self) -> tuple[int, ...]:
        return (2400, 2000) if self.width >= 2000 else (self.width,)

    def _fresh_offer(self, kind: int) -> wire.Capsule:
        return wire.Capsule(wire.OFFER, wire.fresh_mark(), kind=kind, limited=self.width == 2000)

    def _phase(self, phase: str) -> None:
        self.phase = phase
        self._ears = None

    def _status(self, text: str) -> None:
        self.session._obs.status(f'BURST-SELECTION {text}')

    def _calls(self) -> tuple[str, str]:
        s = self.session
        return (s.canonical_mycall, s._remote) if self.caller else (s._remote, s._target)

    def _session_id(self) -> int:
        return crc.session_id(*self._calls())

    def _reply_value(self) -> int:
        return wire.reply_value(self._session_id(), *self._calls())

    def call(self, repeats: int) -> None:
        self._linger = None
        if self.session._session_bw not in WIDTHS or self.session.bandwidth_forced:
            raise ValueError('a Burst call needs a MAX bandwidth of 500 Hz or more')
        self.width = self._widest(self.session._session_bw)
        self.caller = True
        self._offer = self._fresh_offer(0x6f)
        self._attempt, self._budget = 0, repeats
        self._phase('calling')
        self._next = self._now()

    @staticmethod
    def fits(*calls: str) -> bool:
        return all(wire.pack_call(call) is not None for call in calls)

    def _call_words(self, attempt: int) -> bytes | None:
        caller, target = self._calls()
        offer = self._offer
        return wire.pack_burst_call(caller, target, offer.caller[:4], 0x6f,
                                    limited=offer.limited, attempt=attempt)

    def _place_call(self, now: float) -> None:
        if self._attempt >= self._budget:
            s = self.session
            s._obs.status(f'CONNECT TO {s._remote} FAILED!')
            s._teardown(notify=False)
            return
        fid = CALL if not self._attempt else (CALL_SLOW, CALL_SYNCED)[self._attempt % 2 - 1]
        end = now + self._key([self._word(fid, self._call_words(self._attempt), wire.CALLING)],
                              wire.CALLING, 'BurstReq')
        answer, delay = _ANSWERS[fid]
        self._attempt += 1
        self._next = end + delay + format_at(answer, self.width).seconds(1) + 1.2

    def _word(self, fid: int, body: bytes, session: int) -> Part:
        return format_at(fid, self.width), fid, [wire.pack_control(body, session)]

    def _send_offer(self, now: float) -> None:
        first, self._attempt = not self._attempt, 1
        if self.width >= 2000 and first:
            word = discovery.pack(discovery.SPREAD, self._session_id(), self._offer.pack())
            seconds = self._key([self._shape(discovery.render(discovery.SPREAD, word))],
                                wire.CALLING, 'BurstProbe')
        else:
            seconds = self._key([self._word(CALL_SLOW, self._call_words(0), wire.CALLING)],
                                wire.CALLING, 'BurstProbe')
        self._next = now + 2 * seconds + 2.

    def _hear_answer(self, event) -> None:
        got = self._capsule(event)
        offer = self._offer
        if (got is None or offer is None or got.step != wire.ANSWER or got.caller != offer.caller
                or got.kind not in {offer.kind, 0x6f} or offer.limited and not got.limited
                or not wire.marked(got.answerer)):
            return
        self._answer = got
        if got.limited:
            self.width = 2000
        self._agree(got)
        self._open()

    def _capsule(self, event) -> wire.Capsule | None:
        if isinstance(event, discovery.Discovery):
            if event.session != self._session_id():
                return None
            self._heard_snr = event.snr
            return wire.Capsule.unpack(event.capsule)
        what, frame, words = event
        if what != 'words' or words[0].body is None:
            return None
        self._heard_snr = float(frame.path_snr)
        return wire.Capsule.unpack(words[0].body[:18])

    def _hear_offer(self, event) -> None:
        if isinstance(event, discovery.Discovery):
            offer, form = self._capsule(event), None
        else:
            call = self._read_call(event)
            if call is None or call[:2] != self._calls() or call[3]:
                return
            offer, form = call[2], CALL_SLOW
        if (offer is None or offer.step != wire.OFFER or not wire.marked(offer.caller)
                or offer.limited and self.width < 2000):
            return
        self._accept(offer, form, _GAP_S, _AGREED_LIFE_S)

    def _read_call(self, event):
        what, frame, words = event
        if what != 'words' or words[0].body is None:
            return None
        self._heard_snr = float(frame.path_snr)
        return wire.unpack_burst_call(words[0].body[:18])

    def _hear_call(self, event) -> None:
        what, frame, _ = event
        call = self._read_call(event)
        s = self.session
        if what == 'begin':
            self._coming = frame
            s._obs.pending()
        elif what == 'end' and frame is self._coming:
            self._coming = None
            s._obs.pending(cancel=True)
        if call is None or not s.idle or not s.listen:
            return
        caller, target, offer, _ = call
        if not wire.marked(offer.caller) or offer.limited and self.width < 2000:
            return
        if target not in (s.mycall, *s.myaux) or not self.modem.may_answer():
            return
        self._coming = None
        s._obs.target(target)
        self.caller = False
        s.burst_called(caller, target, s.bandwidth)
        self._accept(offer, *_ANSWERS[event[1].fmt.id], _CALLED_LIFE_S)

    def _hear_repeat(self, event) -> None:
        call = self._read_call(event)
        if call is not None and call[:2] == self._calls():
            self._accept(call[2], *_ANSWERS[event[1].fmt.id], _CALLED_LIFE_S)

    def _accept(self, offer: wire.Capsule, form: int | None, delay: float, life: float) -> None:
        if self._offer != offer:
            self._offer = offer
            self.width = self._widest(self.session._session_bw)
            if offer.limited:
                self.width = 2000
            self.name = b'\0\0'
            while self.name[:2] == b'\0\0':
                self._answer = wire.Capsule(wire.ANSWER, offer.caller, wire.fresh_mark(),
                                            offer.kind, self.width == 2000)
                self._agree(self._answer)
        body = self._answer.pack()
        if form is None:
            word = discovery.pack(discovery.SPREAD, self._session_id(), body)
            part = self._shape(discovery.render(discovery.SPREAD, word))
        else:
            part = self._word(form, body, self._reply_value())
        now = self._now()
        self._due = now + delay, self._render([part], self._reply_value()), 'BurstAck'
        self._deadline = now + life
        self._called = life == _CALLED_LIFE_S
        self._phase('agreed')
        self._status(f'ARMED {uuid.UUID(int=0)}')

    def _agree(self, agreed: wire.Capsule) -> None:
        caller, target = self._calls()
        self.name = wire.stream_name(agreed, min(self.width, 2000), self._session_id(), caller,
                                     target)

    def _open(self) -> None:
        s = self.session
        self.stream = Stream(
            self.width, wire.session_value(self.name), s._outbound, caller=self.caller,
            snr=self._heard_snr, deliver=s.receive_burst_data, confirm=s.burst_confirmed,
            now=s._now, longest=self.modem.longest_key_s)
        self._channel = _Channel(self.width)
        self._phase('open')
        # A host picks its mode at CONNECTED, so a caller names Burst before it.
        if self.caller:
            self._status(f'BURST {self._uuid()}')
        s.burst_opened(self.caller)
        if not self.caller:
            self._status(f'BURST {self._uuid()}')
        self.modem._observer.modem_width(self.width)
        s._obs.status(f'BURST-STREAM CONNECTED {self._uuid()}')
        self._closing_by = 0.

    def _uuid(self) -> str:
        return str(uuid.UUID(bytes_le=self.name)).upper()

    def _listeners(self) -> list[_Ear]:
        s = self.session

        def words(session, formats, hear, *, synced=(38,), width=self.width):
            return _Ear(BurstReceiver(width, session, formats=formats, synced=synced), hear)

        def offers(formats, hear, *, synced=(38,)):
            wide, *other = self._widths()
            return [words(wire.CALLING, formats, hear, synced=synced, width=wide),
                    *(words(wire.CALLING, formats, hear, synced=(), width=w) for w in other)]

        def answers(formats, *, synced=(38,)):
            return [words(self._reply_value(), formats, self._hear_answer, synced=synced, width=w)
                    for w in ((2400, 2000) if self.width == 2400 else (self.width,))]
        if self.phase == 'legacy':
            self.width = s.bandwidth if s is not None else 0
            if not self._answering():
                return []
            return offers({CALL, CALL_SLOW}, self._hear_call)
        if self.phase in ('leaving', 'left'):
            return []
        if self.phase == 'offering':
            ears = answers({CALL_SLOW}, synced=())
            if self.width >= 2000:
                ears.append(_Ear(discovery.DiscoveryReceiver(), self._hear_answer))
            return ears
        if self.phase == 'calling':
            return answers({18, CALL_SLOW})
        ears = []
        if self.phase == 'agreed' and self._called:
            ears = offers({CALL, CALL_SLOW}, self._hear_repeat)
        elif self.phase in ('armed', 'agreed'):
            ears = offers({CALL_SLOW}, self._hear_offer, synced=())
            if self.width >= 2000:
                ears.append(_Ear(discovery.DiscoveryReceiver(), self._hear_offer))
        if self.phase == 'armed':
            return ears
        return [*ears, words(wire.session_value(self.name),
                             set(format_ids(self.width)) - {CALL, CALL_SLOW}, self._hear_stream,
                             synced=None)]

    def feed(self, audio: np.ndarray) -> bool:
        at, self._at = self._at, self._at + len(audio)
        if self._ears is None or self.phase == 'legacy' and self._stale():
            if self._coming is not None and self.session.idle:
                self.session._obs.pending(cancel=True)
            self._coming = None
            self._ears = self._listeners()
        if self._channel is not None:
            self._channel.feed(audio, at)
        used = False
        ears = list(self._ears)
        if self._linger is not None:
            ears.append(self._linger[0])
        for ear in ears:
            for event in ear.receiver.push(audio, at):
                used = True
                ear.hear(event)
        return used

    def _stale(self) -> bool:
        wanted = self._answering()
        return wanted != bool(self._ears) or wanted and self.session.bandwidth != self.width

    def _answering(self) -> bool:
        s = self.session
        return (s is not None and s.idle and s.listen and s.bandwidth in WIDTHS
                and not s.bandwidth_forced and self.modem._fec is None)

    def _hear_stream(self, event) -> None:
        what, frame, words = event
        if self.phase == 'agreed':
            if what != 'words' or not any(w.body for w in words):
                return
            receiver = self._ears[-1]
            self._open()
            self._ears = [receiver]
            self.stream.begins(frame)
        stream = self.stream
        if stream is None:
            return
        if what == 'begin':
            stream.begins(frame)
        elif what == 'words':
            stream.words(frame, words)
            if frame.fmt.control and not frame.good:
                self._channel.mark(frame)
        elif what == 'end':
            log.info('RX Burst.%dx%d ok=%d snr=%.0f path=%.0f', frame.fmt.id,
                     len(frame.words), frame.good, frame.snr, frame.path_snr)
        elif what == 'over':
            stream.over(frame, self._now())

    def _hear_close(self, event) -> None:
        what, _, words = event
        if what == 'words' and words[0].body is not None and self._linger is not None:
            control = wire.Control.unpack(words[0].body[:18])
            if control.kind == wire.CLOSING and self.modem.may_answer():
                self._due = self._now() + _GAP_S, self._linger[1], 'BurstEnd'
                # An owed ID keeps the station ours until the goodbye has gone out.
                self.modem._identify_on_close('peer_disc')

    def tick(self, now: float) -> bool:
        if self._linger is not None and now > self._linger[2]:
            self._linger = None
        if self.busy:
            return self.phase in ('offering', 'calling', 'open')
        if self._due is not None:
            due, samples, label = self._due
            if now < due:
                return True
            self._due = None
            self._emit(samples, label=label)
            if label == 'BurstEnd':
                self.modem._identify_on_close('peer_disc')
            return True
        if self.phase == 'offering':
            if now >= self._deadline:
                self._withdraw()
                return True
            if now >= self._next and now < self._deadline - 5:
                self._send_offer(now)
            return True
        if self.phase == 'leaving':
            self._phase('left')
            if self.session._outbound:
                self.session._send_data()
                return True
            return False
        if self.phase == 'calling':
            if now >= self._next:
                self._place_call(now)
            return True
        if self.phase == 'agreed' and now >= self._deadline:
            if not self._called:
                self._phase('armed')
                return False
            s = self.session
            s._obs.pending(cancel=True)
            s._teardown(notify=False)
            return True
        if self.phase == 'open':
            self._drive(now)
            return True
        return False

    def interrupted(self) -> None:
        """The peer took a legacy turn before our first."""
        if self.phase == 'offering':
            self._status('NOT ANSWERED')
        self._phase('left')

    def _withdraw(self) -> None:
        # Our first legacy turn waits for the next tick, which looks for the peer's before it.
        self._phase('leaving')
        self._status('NOT ANSWERED')
        s = self.session
        s._progress()
        s._next_chirp = s._now

    def _given_up(self, now: float) -> bool:
        s, stream = self.session, self.stream
        late = now - s._last_progress - s._timeout_s
        if late <= 0 or stream.awaiting(now):
            return False
        wanted = stream.misses or stream.waiting or stream.peer_waiting
        return late > _GRACE_S or stream.misses >= _UNANSWERED or not wanted

    def _drive(self, now: float) -> None:
        s, stream = self.session, self.stream
        if self._given_up(now):
            s._obs.status(f'ARQ Timeout from Protocol State: {s.state}')
            self._abandon('timeout')
            return
        if s._close_requested:
            stream.finished = True
            self._closing_by = self._closing_by or now + _CLOSE_GRACE_S
            if now > self._closing_by:
                self._abandon('disc_timeout')
                return
        if stream.outcome is None:
            parts = stream.next(now, self._channel.quiet)
            if parts is not None:
                if self.modem._id_due():
                    now += self.modem._send_identification(
                        self.modem._mycall, self.modem._gridsquare, self.modem._cwid)
                samples = self._render(parts, self._sending_key())
                now += self._emit(samples, label=self._label(parts))
                if self.stream is not stream:
                    return
                stream.keyed(now)
                if stream.outcome == 'closed':
                    self._leave_ear(samples, now)
                    self._finish('peer_disc')
                    return
        if stream.outcome == 'closed':
            self._finish('peer_end')
        elif stream.outcome == 'aborted':
            self._finish('peer_abort')
        elif stream.outcome == 'lost':
            s._obs.status(f'END NOT RECEIVED CLOSING ARQ SESSION WITH {s._remote}')
            self._finish('disc_timeout')

    def _sending_key(self) -> int:
        stream = self.stream
        # An answerer may listen on key 0 for a name that starts with two zero bytes.
        if self.name[:2] == b'\0\0' and self.caller and not stream.started:
            self._keyed_zero = not self._keyed_zero
            return int(not self._keyed_zero)
        return stream.session

    @staticmethod
    def _label(parts: list[Part]) -> str:
        frames = [p for p in parts if not isinstance(p, float)]
        return 'Burst.' + '+'.join(
            f'{fmt.id}' if fmt.control else f'{fmt.id}x{len(words)}' for fmt, _, words in frames)

    def _leave_ear(self, samples: np.ndarray, now: float) -> None:
        receiver = BurstReceiver(self.width, self.stream.session, formats=set(CONTROL_STEPS[:5]))
        self._linger = _Ear(receiver, self._hear_close), samples, now + _LINGER_S

    def _abandon(self, reason: str) -> None:
        s, stream = self.session, self.stream
        try:
            self._key(stream.abort(), stream.session, 'BurstAbort')
        finally:
            s._end_contact(reason)

    def _finish(self, reason: str) -> None:
        s, stream = self.session, self.stream
        if not stream.matched:
            self.modem._observer.modem_fault('BURST DIGEST MISMATCH')
        s._obs.status(f'BURST-STREAM CLOSED ACK={stream.base} RX={stream.in_order}'
                      + ('' if stream.matched else ' DIGEST MISMATCH'))
        s._end_contact(reason)

    def _render(self, parts: list[Part | np.ndarray], session: int) -> np.ndarray:
        out = []
        for part in parts:
            if isinstance(part, float):
                part = np.zeros(int(part * SAMPLE_RATE), dtype='<i2')
            elif not isinstance(part, np.ndarray):
                fmt, value, words = part
                part = self._shape(render(fmt, session, value,
                                          [wire.word_bits(w) for w in words], shape=True))
            out.append(part)
        return np.concatenate(out)

    @staticmethod
    def _shape(audio: np.ndarray) -> np.ndarray:
        return np.rint(audio * (_PEAK / np.abs(audio).max())).astype('<i2')

    def _key(self, parts: list[Part | np.ndarray], session: int, label: str) -> float:
        return self._emit(self._render(parts, session), label=label)

    def _emit(self, samples: np.ndarray, *, label: str) -> float:
        self.modem._tx_bandwidth = self.width
        try:
            return self.modem._emit_samples(samples, label=label)
        finally:
            self.modem._tx_bandwidth = None
