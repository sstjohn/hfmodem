# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One station's clockless side of an Ion HF point-to-point contact."""
from collections import deque
from dataclasses import dataclass, replace
from math import isfinite
import random
from typing import NamedTuple

from . import draft, fec, link, transmit

TURNAROUND_S = .3
LOSS_S = 120.
FLOOR_S = 45.
TURN_REQUEST_S = 20.
IDLE_CHECK_S = 10.
#: How long a wait for an answer outlasts a receiver that has fallen behind the clock.
BEHIND_S = 3.
CALLS = 8
DISCONNECT_TRIES = 3
#: How long past its due time a repeated close may still arrive.
CLOSE_SLACK_S = 1.
MAX_FRAMES = 64
MAX_DATA_SYMBOLS = 1023
NORMAL_BURST_S = 8.
#: How much stronger a tone burst is than an OFDM burst of the same peak.
TONE_GAIN_DB = 8.
MARGIN_DB = 3.
MOST_MARGIN_DB = 15.

_ONE_FRAME_S = tuple(level.seconds for level in draft.LEVELS)


class Transmission(NamedTuple):
    burst: transmit.Burst
    at: float
    latest: float | None = None


@dataclass
class Peer:
    call: str
    mine: str
    session: int
    highest: int
    channel: int = 0
    slice: int = 0


@dataclass
class _Closed:
    """A link we confirmed the close of, whose other station may not have heard us."""
    session: int
    slice: int
    until: float
    answers: int = DISCONNECT_TRIES - 1


@dataclass
class _Pending:
    offset: int
    body: bytes
    frame: bytes
    sent_bits: int = 0


def _window(level, turn=False):
    return TURNAROUND_S + max(_ONE_FRAME_S[0 if level == 0 else level], 1.8) + 2 + (8 if turn else 0)


def choose_level(snr_db, channel=0, highest=16, margin_db=MARGIN_DB, measured_on=16):
    """The highest baseline level allowed by report, class, and local ceiling.

    `measured_on` is the level of the burst the report is about."""
    room = snr_db - margin_db
    if measured_on > 4:
        room += TONE_GAIN_DB
    if channel & 2:
        allowed = range(0, min(4, highest) + 1)
    elif channel & 1:
        allowed = tuple(range(0, min(4, highest) + 1)) + tuple(
            level for level in (7, 8) if level <= highest)
    else:
        allowed = range(0, highest + 1)
    return max((level for level in allowed
                if link.ENTRY_SNR[level] <= room - (TONE_GAIN_DB if level > 4 else 0)), default=0)


class Session:
    IDLE, CALLING, ANSWERING, UP, LEAVING = 'idle', 'calling', 'answering', 'up', 'leaving'

    def __init__(self, *, calls=(), listening=False, highest=16, longest_s=35.,
                 snr_db=20., channel=0, slice=0, rng=None, lead_s=0.):
        self.calls = tuple(call.upper() for call in calls)
        self.listening = listening
        self.highest = min(16, max(0, highest))
        self.longest_s = longest_s
        #: From asking for a transmission to its first sample.
        self.lead_s = lead_s
        self.snr_db, self.channel, self.slice = snr_db, channel, slice
        self.rng = rng or random.Random()
        self.events = deque()
        self.read, self.size = [], 0
        self.lost, self.ended = 0, None
        self.confirmed = self.ahead = 0
        self.peer_closed = None
        self._seed = self.rng.randrange(256)
        self._reset()

    def _reset(self):
        self.state, self.peer = self.IDLE, None
        self.opening = None
        self._closed = None
        self.peer_closed = None
        self.leads = self._owns = False
        self.level = self._sent_level = 0
        self._report, self._margin_db = (self.snr_db, 0, 0), MARGIN_DB
        self._queue = bytearray()
        self._outstanding = []
        self._next_offset = self._delivered_by_peer = 0
        self._receive_at, self._held = 0, {}
        self._burst = 0
        self._last_peer_burst = None
        self._last_acked_burst = None
        self._last_ack = None
        self._peer_idle = False
        self._retained_count = 0
        self._last_data = ()
        self._sent_data_level = 0
        self._last_spans = ()
        self._plan = self._sending = None
        self._busy_until = self._next = 0.
        self._awaiting = None
        self._last_progress = self._last_alive = 0.
        self.heard_snr_db = self.snr_db
        self._last_sent = 0.
        self._turn_asked = None
        self._unsolicited = float('-inf')
        self._request_after = 4.
        self._call_try = self._disc_try = self._turn_try = 0
        self._closing_after_answer = None
        self._want_close = self._we_close = False

    @property
    def active(self):
        return self.state != self.IDLE

    @property
    def connected(self):
        return self.state in (self.UP, self.LEAVING)

    @property
    def waiting(self):
        return len(self._queue)

    @property
    def peer_slice(self):
        """Where the station we answer wants a slice waveform."""
        return (self.peer or self._closed or Peer('', '', 0, 0)).slice

    @property
    def queued(self):
        return self.waiting + sum(len(one.body) for one in self._outstanding)

    def call(self, mine, called):
        if self.active:
            raise ValueError('a session is already under way')
        mine, called = mine.upper(), called.upper()
        mine.encode('ascii'), called.encode('ascii')
        if not mine or not called or ' ' in mine or ' ' in called:
            raise ValueError('callsigns are nonempty ASCII words')
        self._reset()
        self._seed = (self._seed + 97) & 255
        self.peer = Peer(called, mine, self._seed, self.highest)
        self.state, self.leads, self._owns = self.CALLING, True, True

    def write(self, data):
        if not self.active:
            return
        if data:
            self._queue += bytes(data)
            self.events.append(('queued', self.queued))

    def purge(self):
        self._queue.clear()
        self.events.append(('queued', self.queued))

    def disconnect(self):
        if self.state == self.CALLING:
            return self._over('the call was given up')
        if self.state == self.ANSWERING:
            return self._over('the call was not taken')
        if self.connected:
            self._leave()

    def _leave(self):
        self._we_close = self._we_close or not self._want_close
        self._want_close = True
        self.state = self.LEAVING

    def abort(self):
        if not self.active:
            return
        if self.connected and self._owns:
            self._queue.clear()
            self._outstanding.clear()
            self._leave()
        else:
            self._over('aborted')

    def _connected(self, now):
        self.state = self.UP
        self.confirmed = self.ahead = 0
        self._last_progress = self._last_alive = now
        self.events.append(('connected', self.peer, self.leads))

    def _over(self, why, *, peer_closed=None, closed=None):
        """The session has ended here; the station is still owed to `closed` until its time."""
        was = self.state
        peer = self.peer
        self.lost = self.queued
        if peer is not None:
            self.ended = peer.call, self._we_close
        self._reset()
        self.peer_closed, self._closed = peer_closed, closed
        event = 'failed' if was == self.CALLING else 'withdrawn' if was == self.ANSWERING else 'disconnected'
        self.events.append((event, why, closed.until) if closed else (event, why))

    def _schedule(self, burst, end, latest=None, purpose=None):
        at = max(end + TURNAROUND_S, self._busy_until + TURNAROUND_S)
        self._plan = Transmission(burst, at, latest)
        self._purpose = purpose

    def heard(self, heard, origin=0.):
        """Consume a receiver `Heard`, whose times count from `origin`."""
        user = link.read_user(heard.user)
        end = origin + heard.end_s
        heard = heard._replace(start_s=origin + heard.start_s, end_s=end)
        self._busy_until = max(self._busy_until, end)
        ours = self.peer is not None and user.session == self.peer.session
        if ours or not self.active:
            self._request_after = end + 4
        if heard.partial:
            return
        if not self.active and self._closes_again(heard, user):
            return
        frames = tuple(None if raw is None else self._read(raw) for raw in heard.frames)
        control = next((frame for frame in frames if frame and frame.kind in (link.REQUEST, link.FULL_ACK)), None)
        if control is not None and control.kind == link.REQUEST and not ours:
            return self._incoming_call(heard, user, control)
        if not ours:
            return
        self._last_alive = max(self._last_alive, end)
        if isfinite(heard.snr_db):
            self.heard_snr_db = heard.snr_db
        if heard.extra is not None:
            return self._tiny(heard, user)
        if self.state == self.CALLING:
            return
        if control is not None and control.kind == link.REQUEST:
            return self._repeat_answer(heard)
        if control is None and user.code == 15:
            return
        if self.state == self.ANSWERING:
            self._connected(end)
        if control is not None:
            self._ack_heard(link.read_full_ack(control), end)
        else:
            self._data_heard(heard, user, frames)

    def _closes_again(self, heard, user):
        closed = self._closed
        if (closed is None or user.session != closed.session or heard.extra is None or user.tiny != link.DISCONNECT
                or heard.end_s > closed.until or not closed.answers):
            return False
        closed.answers -= 1
        closed.until = self._close_until(heard)
        self._confirm_close(heard, closed.session)
        self.events.append(('lingering', closed.until))
        return True

    @staticmethod
    def _close_until(heard):
        """When the other station's next close would be over, had it not heard our answer to this one."""
        return heard.end_s + _window(heard.level) + transmit.seconds(
            transmit.Burst(0, link.user_word(0, 0, tiny=link.DISCONNECT), 0, ())) + CLOSE_SLACK_S

    def _confirm_close(self, heard, session):
        burst = transmit.Burst(heard.level, link.user_word(heard.level, session, tiny=link.DISCONNECT_ACK), 0, ())
        self._schedule(burst, heard.end_s, heard.end_s + _window(heard.level), 'disconnect-answer')

    @staticmethod
    def _read(raw):
        try:
            return link.read(raw)
        except ValueError:
            return None

    def _incoming_call(self, heard, user, frame):
        if not self.listening or self.state == self.CALLING:
            return
        try:
            caller, called, highest = link.read_call(frame)
        except ValueError:
            return
        mine = next((mine for mine in self.calls if mine.casefold() == called.casefold()), None)
        if mine is None:
            return
        if self.active:
            if caller != self.peer.call:
                return
            self._over(f'{caller} called again')
        self._reset()
        self._last_alive = heard.end_s
        if isfinite(heard.snr_db):
            self.heard_snr_db = heard.snr_db
        self.state, self.peer = self.ANSWERING, Peer(caller, mine, user.session, min(highest, self.highest))
        self.leads = self._owns = False
        self.events.append(('calling', caller, mine))
        self._repeat_answer(heard)

    def _repeat_answer(self, heard):
        if self.state != self.ANSWERING:
            return
        self.opening = heard
        report = link.Answer(round(heard.snr_db), self.channel, False, self.slice, 0)
        burst = transmit.Burst(heard.level, link.user_word(
            heard.level, self.peer.session, tiny=2), link.answer(report), ())
        self._schedule(burst, heard.end_s, heard.end_s + _window(heard.level), 'answer')

    def _tiny(self, heard, user):
        kind = user.tiny
        if kind == 2 and self.state == self.CALLING:
            try:
                answer = link.read_answer(heard.extra)
            except ValueError:
                return
            self.opening = heard
            self.peer.channel, self.peer.slice = answer.channel, answer.slice
            self._report = answer.snr_db, answer.channel, self._sent_level
            self._choose()
            self._connected(heard.end_s)
            self._owns = True
            self._next = heard.end_s + TURNAROUND_S
            return
        if self.state == self.ANSWERING:
            self._connected(heard.end_s)
        if not self.connected:
            return
        if kind in link.ACK_REPORTS:
            self._ack_heard(link.read_tiny_ack(kind, heard.extra), heard.end_s)
        elif kind == link.POLL:
            self._schedule(self._current_ack(heard.level), heard.end_s,
                           heard.end_s + _window(heard.level), 'ack')
        elif kind == link.TURN:
            self._owns = True
            self._awaiting = None
            self._last_progress = heard.end_s
            if heard.extra & 0x40:
                self._report = (heard.extra & 63) - 24, self._report[1], self._sent_level
                self._choose()
            self._next = heard.end_s + TURNAROUND_S
            if not self.queued and not self._want_close:
                burst = self._tiny_burst(link.IDLE, 0, heard.level)
                self._schedule(burst, heard.end_s, heard.end_s + _window(heard.level), 'idle')
        elif kind == link.IDLE:
            self._last_progress = heard.end_s
            if self._awaiting == 'turn':
                self._awaiting = None
            self._schedule(self._current_ack(heard.level), heard.end_s,
                           heard.end_s + _window(heard.level), 'idle-answer')
        elif kind == link.DISCONNECT:
            self._closing_after_answer = self._close_until(heard)
            self._confirm_close(heard, self.peer.session)
        elif kind == link.DISCONNECT_ACK and self.state == self.LEAVING:
            self._over('disconnected', peer_closed=False)

    def _tiny_burst(self, kind, extra=0, level=None):
        level = self.level if level is None else level
        return transmit.Burst(level, link.user_word(level, self.peer.session, tiny=kind), extra, ())

    def _data_heard(self, heard, user, frames):
        self._awaiting = None
        if user.burst == self._last_peer_burst and self._last_ack is not None:
            self._schedule(self._current_ack(heard.level), heard.end_s,
                           heard.end_s + _window(heard.level), 'ack')
            return
        bitmap = 0
        retained = False
        expected_harq = 0 if not self._retained_count else 1 + self._retained_count % 3
        # An increment on frames we no longer keep tells us nothing.
        lost_place = user.harq != expected_harq and bool(user.harq)
        if user.harq != expected_harq:
            self._retained_count = 0
        for number, frame in enumerate(frames):
            if frame is None or frame.kind != link.DATA:
                retained |= heard.level >= 5 and not lost_place
                continue
            bitmap |= 1 << number
            offset = link.widen(frame.field, self._receive_at)
            if offset + len(frame.payload) <= self._receive_at:
                continue
            self._held[offset] = frame.payload
        data = bytearray()
        while (offset := next((at for at in self._held if at <= self._receive_at), None)) is not None:
            part = self._held.pop(offset)[self._receive_at - offset:]
            data += part
            self._receive_at += len(part)
        if data:
            self.size += len(data)
            self.events.append(('data', bytes(data)))
            self._last_progress = heard.end_s
        self._retained_count = sum(frame is None for frame in frames) if retained else 0
        ack = link.Ack(user.burst, bitmap, round(heard.snr_db), retained=retained,
                       channel=self.channel, slice=self.slice, delivered=self._receive_at,
                       effective_snr_db=round(heard.snr_db),
                       spread_ms=heard.spread_ms, doppler_hz=heard.doppler_hz)
        self._last_peer_burst, self._last_ack = user.burst, (ack, len(frames), heard.level)
        self._schedule(self._current_ack(), heard.end_s, heard.end_s + _window(heard.level), 'ack')

    def _current_ack(self, level=None):
        """Our last acknowledgement, with what we want now, at `level` or that of the burst it is for."""
        ack, count, data_level = self._last_ack or (link.Ack(0, 0, 0), 0, self.level)
        level = data_level if level is None else level
        ack = replace(ack, snr_db=round(self.heard_snr_db), turn=bool(self.queued or self._want_close),
                      disconnect=self._want_close)
        if count > 6 and ack.bitmap != (1 << count) - 1:
            raw = link.full_ack(ack, self.peer.session)
            user = link.control_user(self.peer.session)
            return (transmit.Burst(level, user, None, (), control=raw) if level >= 5
                    else transmit.Burst(level, user, None, (raw,)))
        kind, extra = link.tiny_ack(replace(ack, bitmap=0x3f) if count > 6 else ack)
        return self._tiny_burst(kind, extra, level)

    def _ack_heard(self, ack, now):
        self._next = max(self._next, now + TURNAROUND_S)
        if self._awaiting == 'idle':
            self._awaiting = None
            self._last_progress = now
            self._next = now + TURNAROUND_S
            if not ack.turn and not self._peer_idle:
                self._peer_idle = True
                self.events.append(('idle',))
        self.peer.slice = ack.slice
        if ack.disconnect:
            self._want_close = True
            self.state = self.LEAVING
        if ack.turn:
            if self._turn_asked is None:
                self._turn_asked = now
            if self._awaiting == 'turn':        # a peer that had heard our Turn would not ask
                self._next = now + TURNAROUND_S
        if self._awaiting not in ('ack', 'poll'):
            return
        if ack.burst != self._burst:
            if self._awaiting == 'poll':        # the peer never heard that burst
                self._awaiting = None
                self._next = now + TURNAROUND_S
            return
        self._delivered_by_peer = ack.delivered if ack.delivered is not None else self._delivered_by_peer
        kept = []
        got = 0
        bitmap = ack.bitmap
        if ack.delivered is None and bitmap == 0x3f and len(self._last_data) > 6:
            bitmap = (1 << len(self._last_data)) - 1
        for number, pending in enumerate(self._last_data):
            if bitmap >> number & 1:
                got += 1
                continue
            if ack.retained and self._sent_data_level >= 5:
                pending.sent_bits += self._last_spans[number][1]
            else:
                pending.sent_bits = 0
            if pending.sent_bits >= 11520:
                pending.sent_bits = 0
            pending = self._trim_pending(pending)
            if pending is not None:
                kept.append(pending)
        sent = set(id(one) for one in self._last_data)
        self._outstanding = [one for one in self._outstanding if id(one) not in sent] + kept
        self.confirmed = min((one.offset for one in self._outstanding), default=self._next_offset)
        self.ahead = self._next_offset - self.confirmed - sum(len(one.body) for one in self._outstanding)
        self._last_acked_burst = ack.burst
        self._awaiting = None
        self._next = now + TURNAROUND_S
        if got:
            self._last_progress = now
            self.events.append(('queued', self.queued))
        if got * 2 < len(self._last_data):
            self._back_off()
        elif got == len(self._last_data):
            self._margin_db = max(MARGIN_DB, self._margin_db - .5)
        self._report = (ack.effective_snr_db if ack.effective_snr_db is not None else ack.snr_db,
                        ack.channel, self._sent_data_level)
        self._choose()

    def _back_off(self):
        self._margin_db = min(MOST_MARGIN_DB, self._margin_db + 2)

    def _choose(self):
        """The level for what we send next, by the peer's last report and how our bursts have fared."""
        snr_db, channel, measured_on = self._report
        self.level = choose_level(snr_db, channel, self.peer.highest, self._margin_db, measured_on)

    def _trim_pending(self, pending):
        trim = max(0, self._delivered_by_peer - pending.offset)
        if trim >= len(pending.body):
            return None
        if not trim:
            return pending
        body = pending.body[trim:]
        offset = pending.offset + trim
        return _Pending(offset, body, link.data_frame(offset, body, size=len(pending.frame)),
                        pending.sent_bits)

    def _reframe_outstanding(self, level):
        size = draft.LEVELS[level].frame_bytes
        capacity = link.PAYLOAD_SIZES[size]
        pending = [one for one in (
            self._trim_pending(one) for one in sorted(
                self._outstanding, key=lambda one: one.offset)) if one is not None]
        if all(len(one.frame) == size for one in pending):
            self._outstanding = pending
            return
        runs = []
        for one in pending:
            if runs and runs[-1][0] + len(runs[-1][1]) == one.offset:
                runs[-1][1].extend(one.body)
            else:
                runs.append([one.offset, bytearray(one.body)])
        reframed = []
        for offset, data in runs:
            for at in range(0, len(data), capacity):
                body = bytes(data[at:at + capacity])
                here = offset + at
                reframed.append(_Pending(
                    here, body, link.data_frame(here, body, size=size)))
        self._outstanding = reframed

    def _turn_extra(self):
        return max(0, min(63, round(self.heard_snr_db) + 24)) | 0x40

    def _compose_data(self):
        level = draft.LEVELS[self.level]
        size = level.frame_bytes
        capacity = link.PAYLOAD_SIZES[size]
        if any(len(one.frame) != size for one in self._outstanding):
            self._reframe_outstanding(self.level)
        ofdm = self.level >= 5
        coded_bits = draft.CODED_BITS[level.rate] if ofdm else 0
        # The peer reads an increment on every frame it still keeps, in the order it lost them.
        retained = [one for one in self._outstanding if one.sent_bits and ofdm]
        pending = retained + [one for one in self._outstanding if one not in retained]
        limit_s = min(self.longest_s, NORMAL_BURST_S)
        if retained and self._too_long(self._data_burst(retained, coded_bits), limit_s):
            for one in retained:
                one.sent_bits = 0
            retained = []
        most = min(MAX_FRAMES, len(retained) + max(1, int(limit_s / level.seconds)))
        pending = pending[:most]
        while self._queue and len(pending) < most:
            body = bytes(self._queue[:capacity])
            del self._queue[:len(body)]
            one = _Pending(self._next_offset, body, link.data_frame(self._next_offset, body, size=size))
            self._next_offset += len(body)
            self._outstanding.append(one)
            pending.append(one)
        if not pending:
            return None
        self._burst = (self._burst + 1) & 3
        if self._burst == self._last_acked_burst:
            self._burst = (self._burst + 1) & 3
        while self._too_long(burst := self._data_burst(pending, coded_bits), limit_s):
            if len(pending) == 1:
                raise ValueError('the host transmission limit is shorter than one frame')
            pending.pop()
        self._last_data = tuple(pending)
        self._last_spans = self._spans(pending, coded_bits)
        self._sent_data_level = self.level
        return burst

    def _spans(self, pending, coded_bits):
        return tuple(fec.harq_span(one.sent_bits, draft.LEVELS[self.level].rate) if one.sent_bits
                     else (0, coded_bits) for one in pending)

    def _data_burst(self, pending, coded_bits):
        retained = sum(bool(one.sent_bits) for one in pending) if coded_bits else 0
        user = link.user_word(self.level, self.peer.session, burst=self._burst,
                              harq=1 + retained % 3 if retained else 0)
        return transmit.Burst(self.level, user, None, tuple(one.frame for one in pending),
                              self._spans(pending, coded_bits) if retained else ())

    def _too_long(self, burst, limit_s):
        return transmit.seconds(burst) > limit_s or (
            self.level >= 5 and transmit._ofdm_data_symbols(burst) > MAX_DATA_SYMBOLS)

    def due(self, now, listened=None, receiving=False):
        """The next transmission to put on air, if one is due.

        `listened` is how far the receiver has read, if that is behind, and `receiving` whether
        a burst may have begun that it cannot yet name. Neither holds back an answer of ours."""
        if self._sending is not None or now < self._busy_until:
            return None
        self._expire(now)
        if not self.active and (self._plan is None or receiving):
            return None
        at = now + self.lead_s
        if self._plan is not None:
            if at < self._plan.at:
                return None
            turn, self._plan = self._plan, None
            if turn.latest is not None and at > turn.latest:
                return None
            if self._purpose in ('ack', 'idle-answer'):     # the host may have written since
                turn = turn._replace(burst=self._current_ack(turn.burst.level))
            self._sending, self._sent_level = self._purpose, turn.burst.level
            return turn._replace(at=max(at, turn.at))
        behind = listened is not None and listened < min(now, self._next) and now - listened < BEHIND_S
        waits = receiving or behind
        if self.state == self.CALLING:
            if at < self._next or waits:
                return None
            if self._call_try >= CALLS:
                self._over('no answer')
                return None
            levels = (0, 0, 1, 0, 0, 0, 0, 0)
            level = levels[self._call_try]
            raw = link.call_frame(self.peer.mine, self.peer.call, self.highest, self.peer.session)
            burst = transmit.Burst(level, link.control_user(self.peer.session), None, (raw,))
            self._call_try += 1
            return self._send('call', burst, at)
        if not self.connected:
            return None
        if self._awaiting == 'turn':
            if at < self._next or waits:
                return None
            return self._give_turn(at)
        if not self._owns:
            if (waits or not (self.queued or self._want_close)
                    or at < self._request_after or at - self._unsolicited < 10):
                return None
            self._unsolicited = at
            return self._send('unsolicited', self._current_ack(), at)
        if at < self._next or waits and (self._awaiting or self._disc_try):
            return None
        if self._awaiting == 'ack':
            self._awaiting = 'poll'
            return self._send('poll', self._tiny_burst(link.POLL), at)
        if self._awaiting == 'poll':
            # Which of our increments the peer combined is not known, so whole frames go again.
            for one in self._outstanding:
                one.sent_bits = 0
            self._awaiting = None
            self._back_off()
            self._choose()
        if self._awaiting == 'idle':
            return self._send('idle-check', self._tiny_burst(link.IDLE), at)
        if self._want_close and not self.queued:
            if self._disc_try >= DISCONNECT_TRIES:
                self._over('disconnected without the other station\'s answer', peer_closed=False)
                return None
            level = (self.level, min(self.level, 1), 0)[self._disc_try]
            self._disc_try += 1
            return self._send('disconnect', self._tiny_burst(link.DISCONNECT, level=level), at)
        if self._turn_asked is not None and (
                not self.queued or self._want_close or at - self._turn_asked >= TURN_REQUEST_S):
            return self._give_turn(at, fresh=True)
        if burst := self._compose_data():
            return self._send('data', burst, at)
        if at - self._last_sent >= IDLE_CHECK_S:
            return self._send('idle-check', self._tiny_burst(link.IDLE), at)
        if self.leads and self._last_progress and self._last_progress == self._last_alive:
            return self._give_turn(at, fresh=True)
        return None

    def _give_turn(self, at, fresh=False):
        """The turn for the peer, on a sturdier waveform each time it goes unanswered."""
        self._turn_try = 0 if fresh else self._turn_try + 1
        level = (self.level, min(self.level, 7), 0)[min(self._turn_try, 2)]
        return self._send('turn', self._tiny_burst(link.TURN, self._turn_extra(), level), at)

    def _send(self, purpose, burst, at):
        self._sending, self._sent_level = purpose, burst.level
        return Transmission(burst, at)

    def sent(self, start, end):
        purpose, self._sending = self._sending, None
        self._last_sent = end
        self._request_after = end + 4
        if purpose == 'call':
            self._next = start + _ONE_FRAME_S[0] + _window(0)
        elif purpose == 'data':
            self._awaiting = 'ack'
            self._next = end + _window(self.level)
        elif purpose == 'poll':
            self._next = end + _window(self.level)
        elif purpose in ('idle', 'idle-check'):
            self._awaiting = 'idle'
            self._next = end + _window(self.level)
        elif purpose == 'idle-answer':
            self._last_progress = end
        elif purpose == 'turn':
            self._owns = False
            self._turn_asked = None
            self._awaiting = 'turn'
            self._next = end + _window(self._sent_level, True)
        elif purpose == 'disconnect':
            self._next = end + _window(self.level)
        elif purpose == 'disconnect-answer' and self._closing_after_answer:
            self._over('disconnected', peer_closed=True, closed=_Closed(
                self.peer.session, self.peer.slice, self._closing_after_answer))

    def missed(self, now):
        self._sending = None
        self._next = max(self._next, now + 1)

    def _expire(self, now):
        if self.state == self.ANSWERING and self._last_alive and now - self._last_alive >= LOSS_S:
            self._over('the caller went no further')
            return
        if not self.connected:
            return
        if now - self._last_progress >= LOSS_S:
            self._over('link timeout')
        elif now - self._last_progress >= FLOOR_S:
            self.level = 0
