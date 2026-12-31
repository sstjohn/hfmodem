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

from hfmodem.core import mark
from hfmodem.core.occupied import BURST_OFDM_HZ, BURST_SPREAD_HZ

from .. import crc
from ..refused import TransmitRefused
from . import cipher, discovery, wire
from .acquire import REACH_HZ
from .code import discovery_code, interleaver, stream_code
from .demod import analytic
from .formats import (CALL, CALL_SLOW, CALL_SYNCED, CONTROL_STEPS, SAMPLE_RATE, Format, format_at,
                      format_ids)
from .receiver import BurstReceiver, Frame
from .stream import ENDED_S, VOX_S, Part, Stream
from .waveform import envelope_limited, render

log = logging.getLogger(__name__)

WIDTHS = (500, 1000, 2000)
_PEAK = 30000.
# No sample, and nothing between two samples, exceeds the envelope, so it may fill 16 bits.
_ENVELOPE_PEAK = 32700.

_SHORT_WINDOW_S = discovery.samples(discovery.SPREAD) / SAMPLE_RATE + 5.
# Leave 13.4 seconds for the long offer and its answer at either wide setting.
_OFFER_LIFE_S = {2000: _SHORT_WINDOW_S + 13.4, 1000: 22., 500: 22.}
_KNOWN_OFFERS = 5
_EXTRA_OFFER_S = 40.
_AGREED_LIFE_S = 90.
_CALLED_LIFE_S = 30.
_LINGER_S = 12.
# How long after a host's abort the peer may still come back to the link: its longest
# transmission, and the wait before it asks for the answer.
_ABORTED_S = 60.
# The latest that an abort still waiting is sent, however many words could not be read.
_ABORT_LIMIT_S = 120.
# The channel is taken to be in use for this long after it was last heard above its noise.
_HEARD_S = .5
_CLOSE_GRACE_S = 60.
# Allow a slow control word, the reply allowance and five seconds of backoff.
_CLOSE_QUIET_S = 17.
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
    """Tells how long the channel has been quiet since a frame, by its level during it, and
    how long ago it last held more than its own noise."""
    BLOCK = SAMPLE_RATE // 5
    # All three VOX tones have the same tuning error. Look over 200 and 400 ms.
    _BIN = SAMPLE_RATE / (4 * BLOCK)
    _REACH = int(REACH_HZ / _BIN)
    _VOX = (np.array([900, 1500, 2100])[:, None] / _BIN).astype(int) + np.arange(-_REACH, _REACH + 1)
    # A block advances the phase by a quarter turn per bin.
    _TURN = (1j ** (_VOX % 4)).astype(np.complex64)
    MEMORY = 300
    LEAST_DB = -5.
    # The most above the noise during the frame that still passes for noise.
    RISE = 1.6
    FLOOR_MEMORY = 600
    AUDIBLE = 10 ** .25

    def __init__(self, width: int) -> None:
        self.width = width
        hz = np.fft.rfftfreq(self.BLOCK, 1 / SAMPLE_RATE)
        self._inside = np.abs(hz - 1500) < width / 2
        self._x = np.empty(0, dtype=np.float32)
        self._at = 0
        self._levels: deque[tuple[int, float]] = deque(maxlen=self.MEMORY)
        self._bar: float | None = None
        self._since = 0
        self._unmuted: deque[float] = deque(maxlen=self.FLOOR_MEMORY)
        self._recent: deque[float] = deque(maxlen=3)
        self.audible: int | None = None
        self.vox_at = -SAMPLE_RATE
        self._previous = None

    def feed(self, audio: np.ndarray, at: int) -> None:
        if at != self._at + len(self._x):
            self._x, self._at = self._x[:0], at
            self._previous = None
        self._x = np.concatenate((self._x, audio))
        while len(self._x) >= self.BLOCK:
            block, self._x = self._x[:self.BLOCK], self._x[self.BLOCK:]
            self._at += self.BLOCK
            spectrum = np.fft.rfft(block, 4 * self.BLOCK)
            level = np.mean(np.abs(spectrum[::4][self._inside]) ** 2)
            tones = spectrum[self._VOX]
            if self._vox(tones) or (self._previous is not None and self._vox(self._previous + tones)):
                self.vox_at = self._at
            self._previous = tones * self._TURN
            self._levels.append((self._at, float(level)))
            self._look(3)
            self._listen(block, float(level))

    @staticmethod
    def _vox(tones: np.ndarray) -> bool:
        # Limit each peak so that even two strong carriers cannot stand in for three.
        power = np.abs(tones) ** 2
        level = power.mean()
        return np.minimum(power, 9 * level).sum(axis=0).max() > 21 * level

    def _listen(self, block: np.ndarray, level: float) -> None:
        if np.count_nonzero(block) < .99 * len(block):
            self._recent.clear()            # muted while we keyed
            return
        self._unmuted.append(level)
        self._recent.append(level)
        if np.mean(self._recent) > self.AUDIBLE * np.percentile(self._unmuted, 3):
            self.audible = self._at

    def in_use(self, seconds: float = _HEARD_S) -> bool:
        return self.audible is not None and self._at - self.audible < seconds * SAMPLE_RATE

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
            # Half way, in dB, from the level with the frame to that of the noise alone. After
            # a strong frame a fade of the data behind it would fall below that.
            ratio = 1 + 10 ** (frame.snr / 10)
            self._bar = np.mean(during) / ratio * min(np.sqrt(ratio), self.RISE)
            self._since = int(frame.end)

    @property
    def quiet(self) -> float | None:
        return None if self._bar is None else (self._at - self._since) / SAMPLE_RATE


@dataclass
class _Ear:
    receiver: BurstReceiver | discovery.DiscoveryReceiver
    hear: Callable


@dataclass
class _Transmission:
    audio: np.ndarray
    hz: int
    envelope: bool = False      # every part of it is keyed by its envelope


@dataclass
class _Linger:
    """What a peer that comes back to an ended link is told."""
    ear: _Ear
    samples: _Transmission
    until: float
    # From when an abort that has not gone out yet may be sent.
    due: float | None = None
    # How long the peer may go on after a word of it that could not be read.
    patience: float = 0.
    latest: float = 0.
    # Until the closer identifies or leaves a whole retry interval quiet.
    wait_for_id: float | None = None


class BurstLink:
    def __init__(self, modem) -> None:
        self.modem = modem
        self.caller = False
        self.width = 0
        self._at = 0
        self._linger: _Linger | None = None
        # Set from any thread; the one that owns the link acts on it.
        self.silenced = False
        self._ended_as = None
        self._coming = None
        self.stream: Stream | None = None
        self.name = b''
        # Outlives the link, whose peer may still be calling.
        self._channel: _Channel | None = None
        self.reset()
        threading.Thread(target=_build_codes, name='besra-burst-codes', daemon=True).start()

    def reset(self) -> None:
        if self.stream is not None and self.modem.burst_known is not None:
            self.modem.burst_known.keep(self.session._remote)
        self.phase = 'legacy'
        self.stream = None
        self._ears: list[_Ear] | None = None
        self._offer: wire.Capsule | None = None
        self._answer: wire.Capsule | None = None
        self._due: tuple[float, _Transmission, str, str] | None = None
        self._deadline = self._next = self._closing_by = 0.
        self._attempt = self._budget = 0
        self._called = self._keyed_zero = False
        self._heard_snr: float | None = None
        self._fading = False
        self._vox = False
        self._opening = np.empty(0, dtype=np.float32)
        self._recognized = False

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

    @property
    def ahead(self) -> int:
        return self.stream.ahead if self.stream is not None else 0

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
        if not self.modem.permits_burst(BURST_OFDM_HZ[self.width]):
            return
        if not self.caller:
            self._phase('armed')
            return
        self._offer = self._fresh_offer(0x85 if bandwidth == 2000 else 0x6f)
        self._phase('offering')
        self._deadline = self._now() + _OFFER_LIFE_S[bandwidth]
        self._listed = self.modem.burst_known is not None and remote in self.modem.burst_known
        if self._listed or self.session._try_burst_more:
            self._budget = _KNOWN_OFFERS
            self._deadline += _EXTRA_OFFER_S
        self._next = self._now() + _GAP_S
        self._status(f'PROBING {uuid.UUID(int=0)}')

    def _widest(self, bandwidth: int) -> int:
        if bandwidth == 2000 and self.session.burst_wide and self.modem.permits_burst(BURST_OFDM_HZ[2400]):
            return 2400
        return bandwidth

    def _widths(self) -> tuple[int, ...]:
        return (2400, 2000) if self.width >= 2000 else (self.width,)

    def _fresh_offer(self, kind: int) -> wire.Capsule:
        return wire.Capsule(wire.OFFER, wire.fresh_mark(), kind=kind, limited=self.width == 2000)

    def _phase(self, phase: str) -> None:
        self.phase = phase
        self._ears = self._linger = None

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
        if self.session._session_bw not in WIDTHS or self.session.bandwidth_forced:
            raise ValueError('a Burst call needs a MAX bandwidth of 500 Hz or more')
        self.width = self._widest(self.session._session_bw)
        if not self.modem.permits_burst(BURST_OFDM_HZ[self.width]):
            raise ValueError('Burst does not fit the transmit passband or emission profile')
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
            self.session.burst_unanswered()
            return
        fid = CALL if not self._attempt else (CALL_SLOW, CALL_SYNCED)[self._attempt % 2 - 1]
        if fid == CALL_SYNCED and not self.modem.permits_burst(format_at(fid, self.width).emission_hz):
            fid = CALL_SLOW
        end = now + self._key([self._word(fid, self._call_words(self._attempt), wire.CALLING)],
                              wire.CALLING, 'BurstReq', identifies=self._calls()[0], form=self._form(fid, self._attempt + 1))
        answer, delay = _ANSWERS[fid]
        self._attempt += 1
        self._next = end + delay + format_at(answer, self.width).seconds(1) + 1.2

    def _form(self, fid: int | str, attempt: int = 0) -> str:
        tries = f' try={attempt}/{self._budget}' if attempt and self._budget else ''
        return f'form={fid}/{self.width}{tries}'

    def _word(self, fid: int, body: bytes, session: int) -> Part:
        return format_at(fid, self.width), fid, [wire.pack_control(body, session)]

    def _send_offer(self, now: float) -> None:
        short = (self.width >= 2000 and self._attempt % 2 == 0
                 and self.modem.permits_burst(BURST_SPREAD_HZ))
        if short:
            self._next = now + _SHORT_WINDOW_S
        else:
            window = 2 * format_at(CALL_SLOW, self.width).seconds(1) + 2.
            if self._budget and self._attempt:
                # Each long retry gets at least the ordinary second offer's window.
                first = _SHORT_WINDOW_S if self.width >= 2000 else window
                window = max(window, _OFFER_LIFE_S[min(self.width, 2000)] - first)
            self._next = now + window
        if self._budget and self._next > self._deadline:
            self._withdraw()
            return
        self._attempt += 1
        if self._budget and self._attempt > 1:
            retry = 'RETRY' if self._listed else 'RETRY-UNLISTED'
            self._status(f'{retry} {self.session._remote} {self._attempt} {self._budget}')
        if self._attempt == self._budget:
            self._deadline = self._next
        if short:
            word = discovery.pack(discovery.SPREAD, self._session_id(), self._offer.pack())
            part = self._shape(discovery.render(discovery.SPREAD, word))
        else:
            part = self._word(CALL_SLOW, self._call_words(0), wire.CALLING)
        self._key([part], wire.CALLING, 'BurstProbe', identifies=None if short else self._calls()[0],
                  form=self._form('spread' if short else CALL_SLOW, self._attempt))

    def _hear_answer(self, event) -> None:
        got = self._capsule(event)
        offer = self._offer
        if (got is None or offer is None or got.step != wire.ANSWER or got.caller != offer.caller
                or got.kind not in {offer.kind, 0x6f} or offer.limited and not got.limited
                or not wire.marked(got.answerer)):
            return
        self._recognize(event, self._reply_value())
        self._answer = got
        self.modem.burst_heard('BurstAck')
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
        if form is None and not self.modem.permits_burst(BURST_SPREAD_HZ):
            return
        self._recognize(event, wire.CALLING)
        self.modem.burst_heard('BurstProbe')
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
        if (target not in (s.mycall, *s.myaux) or not s.accept_caller(caller, target)
                or not self.modem.may_answer()):
            return
        if not self._can_answer(frame.fmt.id):
            return
        self._recognize(event, wire.CALLING)
        self._vox = self._channel.vox_at >= frame.start - VOX_S * SAMPLE_RATE
        self._coming = None
        s._obs.target(target)
        self.caller = False
        s.burst_called(caller, target, s.bandwidth)
        self._accept(offer, *_ANSWERS[event[1].fmt.id], _CALLED_LIFE_S)

    def _can_answer(self, fid: int) -> bool:
        answer, _ = _ANSWERS[fid]
        return (self.modem.permits_burst(BURST_OFDM_HZ[self.width])
                and (answer != CALL_SYNCED or
                     self.modem.permits_burst(format_at(answer, self.width).emission_hz)))

    def _hear_repeat(self, event) -> None:
        call = self._read_call(event)
        if call is not None and call[:2] == self._calls() and self._can_answer(event[1].fmt.id):
            self._recognize(event, wire.CALLING)
            self._accept(call[2], *_ANSWERS[event[1].fmt.id], _CALLED_LIFE_S)

    def _recognize(self, event, session: int) -> None:
        self._fading = not isinstance(event, discovery.Discovery) and event[1].fading
        self._recognized = False
        if not self._opening.size:
            return
        if isinstance(event, discovery.Discovery):
            word = discovery.pack(event.mode, event.session, event.capsule)
            sent = discovery.render(event.mode, word)
            start = event.start
        else:
            _, frame, words = event
            sent = render(frame.fmt, session, frame.value, [wire.word_bits(words[0].body)], shape=True)
            start = round(frame.start)
        # Bound the path fit to the first second of this decoded opening.
        at = start - self._at + len(self._opening)
        heard = self._opening[max(0, at - 120):at + SAMPLE_RATE + 120]
        self._recognized = mark.look(heard, sent[:SAMPLE_RATE], SAMPLE_RATE) >= mark.FOUND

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
        self._due = now + delay, self._render([part], self._reply_value()), 'BurstAck', \
            self._form('spread' if form is None else form)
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
            now=s._now, longest=self.modem.longest_key_s, cipher=s.cipher,
            settled=self._settled, wide=self._recognized and self.modem.wide,
            fading=self._fading, permits=self.modem.permits_burst)
        self._opening = np.empty(0, dtype=np.float32)
        self._phase('open')
        # A host picks its mode at CONNECTED, so a caller names Burst before it.
        if self.caller:
            self._status(f'BURST {self._uuid()}')
        s.burst_opened(self.caller)
        if not self.caller:
            self._status(f'BURST {self._uuid()}')
        self.modem._observer.modem_width(self.width)
        s._obs.status(f'BURST-STREAM CONNECTED {self._uuid()}')
        terms = s.cipher_terms()
        if terms is not None and not terms.mode and terms.refusal is None:
            self._settled(cipher.OFF)
        self._closing_by = 0.

    def _settled(self, theirs: int) -> None:
        s, terms = self.session, self.session.cipher_terms()
        if self.stream.encrypted:
            self.modem._observer.modem_encrypted()
        s._obs.status(cipher.NOTICE + terms.settled(theirs))
        if self.stream.encrypted and s.regulatory == 'part97':
            s._obs.status(cipher.NOTICE + cipher.part97_notice(theirs, terms.peer))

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
        self._heed_silence()
        at, self._at = self._at, self._at + len(audio)
        if self._ears is None or self.phase == 'legacy' and self._stale():
            if self._coming is not None and self.session.idle:
                self.session._obs.pending(cancel=True)
            self._coming = None
            self._ears = self._listeners()
        if self.width:
            if self._channel is None or (self._linger is None
                                         and self._channel.width != self.width):
                self._channel = _Channel(self.width)
            self._channel.feed(audio, at)
            if self.phase != 'legacy' and self._channel.vox_at > at:
                self._vox = True
        if (self.width >= 2000 and self.modem.marked and self.modem.wide and self._ears
                and self.phase != 'open'):
            self._opening = np.concatenate((self._opening, audio))[-8 * SAMPLE_RATE:]
        used = False
        ears = list(self._ears)
        if self._linger is not None:
            ears.append(self._linger.ear)
        for ear in ears:
            for event in ear.receiver.push(audio, at):
                used = True
                ear.hear(event)
        if self._vox and self.stream is not None:
            self.stream.allow_vox()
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
        elif what == 'end' and frame.words:
            name = self._name(frame.fmt, [w.body for w in frame.words]) if frame.good else ''
            heard = stream._now_hearing
            answer = heard.control
            received = reports = receipt = ''
            if answer is not None and answer.snr is not None and heard.frame is frame:
                reports = f' reports={answer.snr:.0f}' + ('' if answer.measured else '?')
            if (heard.frame is frame and answer is not None and answer.kind == wire.ANSWERING
                    and stream._flight and answer.transmission == stream.counter & 0xffff):
                received = f' received={stream.received(answer)}'
                receipt = stream.peer_receipt(answer, self.session.link_confirmed)
            log.info('RX Burst.%dx%d ok=%d snr=%.0f path=%.0f%s%s%s', frame.fmt.id,
                     len(frame.words), frame.good, frame.snr, frame.path_snr,
                     f' says={name.partition(" ")[2]}' if ' ' in name else '', received, reports + receipt)
            if frame.good:
                self.session.heard += 1
            if name:
                self._report(frame)
                self.modem.burst_heard(name + receipt)
        elif what == 'over':
            stream.over(frame, self._now())

    def _report(self, frame) -> None:
        fmt, words = frame.fmt, [wire.unpack_data(frame.fmt, w.body) for w in frame.words
                                 if w.body is not None and not frame.fmt.control]
        size = sum(len(w.payload) for w in words if w is not None)
        if size:
            self._speed(fmt, size, 'RX')
            if not fmt.tone:
                self.modem._observer.modem_sn(fmt.sn_3k(frame.path_snr))

    def _speed(self, fmt: Format, size: int, way: str) -> None:
        width = -(-fmt.occupied // 100) * 100
        self.modem._observer.modem_speed(
            f'{fmt.bits}/{"S" if fmt.short else "N"}/{width:.0f} {way} BURST {fmt.modulation}'
            f' | {size} B PAYLOAD | {fmt.coding}')

    def _hear_close(self, event) -> None:
        what, _, words = event
        if (what != 'words' or words[0].body is None or not self.session.idle
                or not self.answering_close or self._now() > self._linger.until):
            return
        control = wire.Control.unpack(words[0].body[:18])
        if control.kind == wire.CLOSING and not control.joined and self.modem.may_answer():
            self._due = self._now() + _GAP_S, self._linger.samples, 'BurstEnd', ''

    @property
    def answering_close(self) -> bool:
        return self._linger is not None and self._linger.wait_for_id is not None

    def identified(self, call: str) -> None:
        if self.answering_close and call == self.session._remote:
            self._linger.wait_for_id = 0.

    def forget_close(self) -> None:
        if self.answering_close:
            self._linger = None
        if self._due is not None and self._due[2] == 'BurstEnd':
            self._due = None

    def hang_up(self) -> None:
        """Tell the peer that the host has ended the link: now if the channel is free and no
        answer is due, and again if the peer goes on. A second abort ends that too, once the
        peer has been told."""
        if self._linger is not None and self._linger.due is not None:
            return
        self._linger = None
        if self.phase != 'open' or self.stream.outcome is not None:
            return
        now = self._now()
        due = self.stream.answer_by(now)
        ears = self._ears or self._listeners()
        samples = self._render(self.stream.abort(), self.stream.session)
        self._linger = _Linger(_Ear(ears[-1].receiver, self._hear_aborted), samples,
                               now + _ABORTED_S, due, self.stream.patience_s,
                               now + _ABORT_LIMIT_S)
        self.silenced = False
        self._ended_as = self.modem._identity
        if due <= now and not (self.busy or self._channel.in_use()):
            self._tell_aborted()

    def _tell_aborted(self) -> None:
        self._linger.due = None
        try:
            self._emit(self._linger.samples, label='BurstAbort')
            self.modem._owe_identification(_LINGER_S, self._ended_as)
        except BaseException:
            self._linger = None
            raise

    def _heed_silence(self) -> None:
        if self.silenced:
            self.forget_close()
            self.silenced, self._linger = False, None

    @property
    def abort_waits(self) -> bool:
        """Whether the peer of an aborted link is still to be told, once it stops sending."""
        return self._linger is not None and self._linger.due is not None

    def clear_for_id(self, now: float, due: float, limit: float) -> bool:
        """Whether an ID owed since ``due`` would go over nobody: neither a peer still to be
        told goodbye, before ``limit``, nor a new caller."""
        if (self.phase != 'legacy' or self._due is not None or self.busy
                or self.abort_waits and now < limit):
            return False
        if self.answering_close:
            return (now >= min(self._linger.wait_for_id, self._linger.until, limit)
                    and not self._linger.ear.receiver.busy and not self._channel.in_use())
        return (now > due + _LINGER_S or self._channel is None
                or not self._channel.in_use(ENDED_S))

    def peer_lingers(self, now: float) -> bool:
        """Whether a peer whose link has ended is owed a goodbye or may be calling: it repeats
        one whose answer it missed."""
        if self._due is not None or self.abort_waits:
            return True
        if self._linger is None or now > self._linger.until:
            return False
        return self._linger.ear.receiver.busy or self._channel.in_use()

    def _hear_aborted(self, event) -> None:
        what, frame, words = event
        if self._linger is None or not self.session.idle:
            self._linger = None
            return
        if what == 'words' and frame.fmt.control and words[0].body is not None and (
                wire.Control.unpack(words[0].body[:18]).kind in (wire.ABORT, wire.CLOSED)):
            self._linger = None
        elif what == 'over' and frame.good and self.modem.may_answer():
            self._tell_aborted()
        elif what == 'over' and self._linger.due is not None:
            # Data may be joined to a word that could not be read.
            self._linger.due = due = self._now() + self._linger.patience
            if due <= self._linger.latest:
                self._linger.until = max(self._linger.until, due + _LINGER_S)

    def tick(self, now: float) -> bool:
        self._heed_silence()
        if self._linger is not None and not self._linger.ear.receiver.busy:
            if now > self._linger.until:
                # The closer's final ID may still be on the air after its last retry.
                if not (self.answering_close and self.modem.owes_identification
                        and self._channel.in_use()):
                    self._linger = None
            elif self._linger.due is not None and not self.session.idle:
                self._linger = None
            elif (self._linger.due is not None and now >= self._linger.due
                    and not self._channel.in_use(ENDED_S) and self.modem.may_answer()):
                self._tell_aborted()
                return True
        if self.busy:
            return self.phase in ('offering', 'calling', 'open')
        if self._due is not None:
            due, samples, label, form = self._due
            if now < due:
                return True
            self._due = None
            self._emit(samples, label=label, form=form)
            if label == 'BurstEnd' and self.answering_close:
                self._linger.wait_for_id = now + _CLOSE_QUIET_S
            return True
        if self.phase == 'offering':
            if now >= self._deadline:
                if self._budget or self.session._outbound or self.session._close_requested:
                    self._withdraw()
                else:
                    # The peer takes no turn before our first IDLE, and with nothing of ours
                    # waiting there is time to ask once more.
                    self._budget, self._deadline = self._attempt + 1, np.inf
                    self._send_offer(now)
                return True
            if now >= self._next and (self._budget or now < self._deadline - 5):
                self._send_offer(now)
            return True
        if self.phase == 'leaving':
            self._phase('left')
            if self.session._outbound:
                self.session._send_data()
                return True
            return False
        if self.phase == 'calling':
            if now >= self._next + (VOX_S if self._vox and self._attempt else 0.):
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

    def asks_again(self, now: float) -> bool:
        return (self.phase == 'offering' and self._attempt > 0
                and now >= min(self._next, self._deadline))

    def cancel_offer(self) -> float:
        """The next probe slot leaves room for the BurstAck already invited."""
        self.interrupted()
        return self._next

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
        if not stream.cancelled and self._given_up(now):
            s._obs.status(f'ARQ Timeout from Protocol State: {s.state}')
            self._abandon('timeout')
            return
        if s._close_requested and not stream.cancelled:
            stream.finished = True
            self._closing_by = self._closing_by or now + _CLOSE_GRACE_S
            if now > self._closing_by:
                self._abandon('disc_timeout')
                return
        if stream.outcome is None:
            parts = stream.next(now, self._channel.quiet, in_use=self._channel.in_use())
            if parts is not None and stream.refusal is None:
                data = [p[0] for p in parts if not isinstance(p, float) and not p[0].control]
                # A late answer can collide with the peer's retry, even when we join data to it.
                if data and not stream.answering and self.modem._id_due():
                    now += self.modem._send_identification(
                        self.modem._mycall, self.modem._gridsquare, 'FALSE')
                samples = self._render(parts, self._sending_key())
                label = self._label(parts)
                for fmt in data:
                    self._speed(fmt, stream.carried, 'TX')
                now += self._emit(samples, label=label, **(
                    dict(payload_bytes=stream.carried, attempt=stream.attempt,
                         position=stream.position) if data else {}))
                if self.stream is not stream:
                    return
                stream.keyed(now)
                if not stream.holder:
                    # A short answer may end while the poll still counts as audible.
                    self._channel.audible = None
                if stream.outcome == 'closed':
                    self._leave_ear(samples, now)
                    self._finish('peer_disc')
                    return
        if stream.refusal is not None:
            s._obs.status(f'{cipher.NOTICE}ending the link with {s._remote}: {stream.refusal}')
            self._abandon('encryption')
        elif stream.outcome == 'closed':
            self._finish('peer_end')
        elif stream.outcome == 'aborted':
            s._obs.status(f'{s._remote} ended the link')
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
        return 'Burst.' + '+'.join(BurstLink._name(fmt, words) for fmt, _, words in frames)

    @staticmethod
    def _name(fmt: Format, words: list[bytes | None]) -> str:
        if not fmt.control:
            return f'{fmt.id}x{len(words)}'
        kind = wire.Control.unpack(words[0][:18]).kind if words and words[0] else None
        return f'{fmt.id} {wire.CONTROL_NAMES.get(kind, "control")}'

    def _leave_ear(self, samples: _Transmission, now: float) -> None:
        receiver = BurstReceiver(self.width, self.stream.session,
                                 formats=set(CONTROL_STEPS) - {CALL_SYNCED}, synced=(CALL_SYNCED,))
        self._linger = _Linger(_Ear(receiver, self._hear_close), samples, now + _CLOSE_GRACE_S,
                               wait_for_id=now + _CLOSE_QUIET_S)

    def _abandon(self, reason: str) -> None:
        s, stream = self.session, self.stream
        try:
            self._key(stream.abort(), stream.session, 'BurstAbort')
        finally:
            s._end_contact(reason)

    def _finish(self, reason: str) -> None:
        s, stream = self.session, self.stream
        stream.drain()
        if stream.refusal is not None or stream.unread:
            s._obs.status(f'{cipher.NOTICE}the end of what {s._remote} sent was not decrypted')
        if not stream.matched:
            self.modem._observer.modem_fault('BURST DIGEST MISMATCH')
        s._obs.status(f'BURST-STREAM CLOSED ACK={stream.base} RX={stream.in_order}'
                      + ('' if stream.matched else ' DIGEST MISMATCH'))
        s._end_contact(reason)

    def _render(self, parts: list[Part | np.ndarray], session: int) -> _Transmission:
        out, hz, envelope = [], 0, []
        for part in parts:
            if isinstance(part, float):
                part = np.zeros(int(part * SAMPLE_RATE), dtype='<i2')
            elif isinstance(part, np.ndarray):
                hz = max(hz, BURST_SPREAD_HZ)
                envelope.append(False)
            else:
                fmt, value, words = part
                hz = max(hz, fmt.emission_hz)
                envelope.append(envelope_limited(fmt))
                part = self._shape(render(fmt, session, value,
                                          [wire.word_bits(w) for w in words], shape=True),
                                   envelope[-1])
            out.append(part)
        return _Transmission(np.concatenate(out), hz, bool(envelope) and all(envelope))

    @staticmethod
    def _shape(audio: np.ndarray, envelope: bool = False) -> np.ndarray:
        scale = _ENVELOPE_PEAK / np.abs(analytic(audio)).max() if envelope \
            else _PEAK / np.abs(audio).max()
        return np.rint(audio * scale).astype('<i2')

    def _key(self, parts: list[Part | np.ndarray], session: int, label: str, **carried) -> float:
        return self._emit(self._render(parts, session), label=label, **carried)

    def _emit(self, samples: _Transmission, *, label: str, **carried) -> float:
        if not self.modem.permits_burst(samples.hz):
            raise TransmitRefused(f'Burst at {samples.hz} Hz exceeds the transmit passband or emission profile')
        audio = samples.audio
        if self.modem.marked and self.width >= 2000 and label in ('BurstReq', 'BurstProbe', 'BurstAck'):
            audio = self._shape(mark.put(audio, SAMPLE_RATE), samples.envelope)
        self.modem._tx_bandwidth = samples.hz
        try:
            return self.modem._emit_samples(audio, label=label, **carried)
        finally:
            self.modem._tx_bandwidth = None
