# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

import math
import logging
import queue
from collections import deque
import threading
import time
import weakref
from dataclasses import dataclass, field
from contextlib import contextmanager, nullcontext
from typing import Callable

import numpy as np

from hfmodem.contact.chat_channels import CARRIERS
from hfmodem.core import cwid, levels, quiet, resample
from hfmodem.core.audio import BurstInvalidated, StreamLane
from hfmodem.core.identification import IDENT_WAIT_S, ID_QUIET_S, identifies
from hfmodem.core.keying import longest_burst_s
from hfmodem.core.operations import LeaseTimeout
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Emission
from hfmodem.core.rig import Rig, RigError
from hfhost.waits import join, sleep_until

#: Priorities. Two is enough; a third would need a reason.
LIVE = 0
ERRAND = 1

# Burst can wait for an abort reply until 590 s, 50 s past ARDOP's 540 s interval.
_ARDOP_CLOSING_ID_S = 50.0
# How long an owed ID waits for a retune to let go of the transmitter.
_ID_TURN_S = 3.0

_log = logging.getLogger(__name__)


class Refused(Exception):
    """The burst was not transmitted, and the message says why.

    `submit` can also raise `BurstInvalidated` — the burst was keyed and what went
    out is not what was composed. It is deliberately not a `Refused`, because the
    two need different responses: one is retry, the other is find out why.
    """


class RadioAway(Refused):
    """The radio's USB connection went away under this transmission."""


class _IdentificationDue(Refused):
    pass


class MissedIndex(Refused):
    """The request's card index passed before it could be armed; nothing keyed.

    A producer on a raster gives up that slot, not its contact. `shortfall` is
    how many samples late the request was, always positive.
    """

    def __init__(self, message, shortfall):
        super().__init__(message)
        self.shortfall = shortfall


class RequestState:
    def __init__(self):
        self._lock = threading.Lock()
        self._value = "waiting"

    @property
    def value(self):
        with self._lock:
            return self._value

    def cancel(self):
        with self._lock:
            if self._value != "waiting":
                return False
            self._value = "cancelled"
            return True

    def commit(self):
        with self._lock:
            if self._value != "waiting":
                return False
            self._value = "committed"
            return True


@dataclass(frozen=True)
class TxResult:
    outcome: str
    state: str
    end: int | None = None
    reason: str = ""
    displacement: int = 0
    key_index: int | None = None
    keyed_s: float = 0.0
    emission_start: int | None = None
    emission_end: int | None = None
    unkey_confirmed: bool | None = None


@dataclass(frozen=True)
class TransmitHistory:
    """A coherent receive freshness barrier between transmit requests."""

    sequence: int = 0
    end: int = 0
    receive_floor: int = field(default=0, compare=False)
    emission_start: int | None = field(default=None, compare=False)
    # Contact callbacks retain their birth history, so a strong request would chain contacts.
    request_ref: weakref.ReferenceType[TxRequest | TxLease] | None = field(
        default=None, compare=False, repr=False)

    @property
    def capture_floor(self):
        """Receive retirement may outlive an interrupted physical emission."""
        return max(self.end, self.receive_floor)


@dataclass(order=True)
class TxRequest:
    priority: int
    seq: int = field(compare=True)
    protocol: str = field(compare=False, default="")
    audio: np.ndarray = field(compare=False, default_factory=lambda: np.zeros(0))
    rate: int = field(compare=False, default=48000)
    emission: Emission | None = field(compare=False, default=None)
    #: Scheduled on-air capture index; finite placement subtracts TX latency.
    at: int | None = field(compare=False, default=None)
    settle_s: float = field(compare=False, default=0.0)
    #: True when this answers an interrogation from a station under local control.
    responding: bool = field(compare=False, default=False)
    state: RequestState | None = field(compare=False, default=None)
    eligible: Callable[[], bool] | None = field(compare=False, default=None)
    lead_s: float | None = field(compare=False, default=None)
    expires: float | None = field(compare=False, default=None)
    authority: tuple[str, int] | None = field(compare=False, default=None)
    created: float = field(compare=False, default_factory=time.monotonic)
    on_ptt: Callable[[bool], None] | None = field(compare=False, default=None)
    marks: object = field(compare=False, default=None)
    gain: float = field(compare=False, default=1.0)
    admit: Callable[[], None] | None = field(compare=False, default=None)
    owner_poll: Callable[[], None] | None = field(compare=False, default=None)
    control_fence: Callable[[], bool] | None = field(compare=False, default=None)
    #: What the burst is, in its modem's own terms, for the operator's display.
    about: dict | None = field(compare=False, default=None)
    identifies: bool = field(compare=False, default=False)
    contact_token: object | None = field(compare=False, default=None)
    #: The longest key-down of a slow beacon mode, in place of the rig's `max_key_s`.
    key_limit_s: float | None = field(compare=False, default=None)
    #: How long it may wait for received audio the computer is late in reading.
    wait_s: float = field(compare=False, default=math.inf)
    #: Whether a short gap in the audio leaves this transmission good.
    gaps_ok: bool = field(compare=False, default=False)
    connectionless: bool = field(compare=False, default=False)
    #: Bind a key receipt to its final check before crediting this transmission.
    on_attempt: Callable | None = field(compare=False, default=None)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.rate if self.rate else 0.0


class _IdChannel(StreamLane):
    """Keep hearing retries even when the modem host has stopped."""

    def __init__(self, max_key_s):
        super().__init__(CARD_RATE_HZ)
        self.max_key_s = max_key_s
        self._lock = threading.Lock()
        self._segments = None
        self._start = self._last = -math.inf

    def last_heard(self, *, since=None):
        with self._lock:
            for chunk in self.poll():
                if self._segments is None or chunk.faults:
                    from hfmodem.kestrel.monitor import Segmenter
                    self._segments = Segmenter(max_s=max(12., self.max_key_s + 1))
                    self._origin = chunk.at
                bursts = self._segments.push(chunk.samples)
                if self._segments.inb:
                    self._start = self._origin + self._segments.start
                    self._last = chunk.at + len(chunk.samples)
                elif bursts:
                    start, samples = bursts[-1]
                    self._start = self._origin + start
                    self._last = self._start + len(samples)
            if since is not None and self._start < since:
                # A disconnect can still be in the gate when the decoder releases the link.
                if self._last < since + round(IDENT_WAIT_S * CARD_RATE_HZ):
                    return -math.inf
            return self._last if self._last > self._flush_before else -math.inf


class _ChannelHold:
    def __init__(self, channel, protocol, released, peer_closed=None):
        self.peer_closed = peer_closed
        self.released = released
        self.finish = None
        self.channel, self.protocol = channel, protocol
        grace = _ARDOP_CLOSING_ID_S if protocol == 'ardop' else 0
        self.cap = released + round((grace + IDENT_WAIT_S) * CARD_RATE_HZ)

    @property
    def deadline(self):
        if self.peer_closed:
            return self.finish or self.cap + round(self.channel.max_key_s * CARD_RATE_HZ)
        return self.cap

    def place(self):
        if self.peer_closed is False:
            return self.released, None
        if self.peer_closed:
            last = self.channel.last_heard(since=self.released)
            if self.finish is None:
                if last <= self.released:
                    return self.cap, None
                self.finish = min(last, self.cap) + round(self.channel.max_key_s * CARD_RATE_HZ)
            return min(self.finish, last + round(ID_QUIET_S * CARD_RATE_HZ)), None
        from hfmodem.besra.burst.stream import ENDED_S
        from hfmodem.kestrel.vara.vara_arq import RETRY_CYCLE_S
        gap = ENDED_S if self.protocol == 'ardop' else RETRY_CYCLE_S
        return min(self.cap, self.channel.last_heard() + round(gap * CARD_RATE_HZ)), None


class Identity:
    """When the callsign is next owed, and whether it may be deferred.

    The station leaves the gaps between bursts to the peer. An ID
    requested during a contact waits until the link ends.

    Nothing is owed until something unidentified goes out: an idle station, or
    one whose last emission named it, keys no ID. An attended session keys the
    ID its own transmissions owe; anything else the station sent is the
    station's to identify, attended session or not.
    """

    def __init__(self, mycall: str, *, interval_s: float = 540.0,
                 mode: str = "mode", tone_hz: float = cwid.TONE_HZ,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.mycall = mycall
        self.interval_s = interval_s
        self.mode = mode
        self.tone_hz = tone_hz
        self._last = self._clock()
        self._unidentified = False
        self._station_owes = False
        self._ardop_until = -math.inf
        self._in_communication = False
        self.contact_owes = False
        #: When the first emission not yet identified went out.
        self._since = self._last
        #: A contact began ahead of an owed ID.
        self.carried = False
        #: Where an owed end-of-contact ID may key, or None for at once.
        self.hold = None

    def note_sent(self) -> None:
        # `due` clears before its hold does: the producer reads both unlocked.
        self._unidentified = self._station_owes = self.contact_owes = False
        self._ardop_until = -math.inf
        self._last = self._clock()
        self.hold = None
        self.carried = False

    def note_transmitted(self, *, attended=False) -> None:
        """An emission that did not identify the station went out. The interval
        runs from the first of them, not from an ID long before."""
        if not self._unidentified:
            self._last = self._since = self._clock()
        if self.carried:
            self.hold = None
        self._unidentified = True
        self._station_owes |= not attended
        self.contact_owes |= self._in_communication and not attended

    def begin(self) -> None:
        self._in_communication = True

    def await_ardop_id(self, *, hold=None) -> None:
        self.hold = hold
        self._ardop_until = self._clock() + _ARDOP_CLOSING_ID_S
        self.carried = False
        self.cancel()

    def cancel(self) -> None:
        """Resume the interval without bringing an earlier ID forward."""
        self._in_communication = self.contact_owes = False

    def carry(self, *, keep_hold=False) -> None:
        """Keep the original interval for a contact that goes ahead of an ID.
        A contact that calls `begin` defers even an overdue ID until it ends."""
        self.carried, self._last = True, self._since
        if not keep_hold:
            self.hold = None

    def end(self, *, identified=False, hold=None) -> None:
        """A communication ended, so an identification is owed now.

        The configured schedule includes a callsign at session end, so this
        makes one due rather than merely noting the session closed. `hold`
        places that ID; it is published before the ID becomes due, because the
        producer reads both without a lock.
        """
        if identified:
            self.note_sent()
        else:
            now = self._clock()
            if not self._unidentified:
                self._since = now
            self.hold = hold
            self._ardop_until = -math.inf
            self._last = now - self.interval_s
            self._unidentified = self._station_owes = True
            self.carried = False
        self.cancel()

    @property
    def owed(self) -> bool:
        """Something has gone out since the station last named itself."""
        return self.mode != "none" and self._unidentified

    @property
    def ardop_wait_s(self):
        return max(0., self._ardop_until - self._clock())

    @property
    def due(self) -> bool:
        if self._in_communication or not self.owed:
            return False
        if self._ardop_until != -math.inf:
            return self._clock() >= self._ardop_until
        return self._clock() - self._last >= self.interval_s

    @property
    def unnamed(self) -> bool:
        """Something went out since the station last named itself, due yet or not."""
        return self._unidentified

    @property
    def station_owes(self) -> bool:
        """Due, for something the station sent rather than an attended session."""
        return self.due and self._station_owes

    def burst(self, rate: int = 48000) -> np.ndarray:
        return cwid.audio(self.mycall, fs=rate, tone_hz=self.tone_hz)


class _Flight:
    def __init__(self, request):
        self.request = request
        self.token = self.confirm = None
        self.key_started = None
        self.key_done = threading.Event()
        self.done = threading.Event()
        self.drained = threading.Event()
        self.stop = threading.Event()
        self.finish = threading.Event()
        self.cut = None
        self.reason = ""
        self.truncation = ""
        self.error = None
        self.end = None
        self.worker = None
        self.containment_start_failures = 0
        self.takeover = False
        self.emission_start = None
        self.receive_end = None
        self.keyed_s = 0.0
        self.unkey_confirmed = None
        self.ptt_lock = threading.Lock()
        self.ptt_announced = False


class TxArbiter:
    def __init__(self, audio, rig: Rig, *, identity: Identity | None = None,
                 drive: float = levels.TX_DRIVE, settle_s: float = 0.0,
                 attended=None, defer_identification=False,
                 answer_before_id=False,
                 voice_max_key_s=None, tune_max_key_s=None) -> None:
        self.audio, self.rig, self.identity = audio, rig, identity
        self.voice_max_key_s = (voice_max_key_s if voice_max_key_s is not None
                                else getattr(rig, "voice_max_key_s", 180.0))
        self.tune_max_key_s = (tune_max_key_s if tune_max_key_s is not None
                               else getattr(rig, "tune_max_key_s", 20.0))
        self.defer_identification = defer_identification
        #: Whether a contact may begin while the last one's closing ID is still owed.
        self.answer_before_id = answer_before_id
        self.drive, self.settle_s = drive, settle_s
        self._admit = threading.Condition(threading.Lock())
        self._owner = None
        self._lease_epoch = 0
        self._inflight = None
        self._flight = None
        self._revocations = {}
        self._closed = False
        self._revoked_at = 0.0
        self._wake = threading.Event()
        self._supervisor = None
        self._errand = None
        self._attended = attended or (lambda session: False)
        self.records = queue.SimpleQueue()
        #: The attended chat's `station.bursts.Bursts`, or None.
        self.bursts = None
        self.sent = self.dropped_late = self.refused = 0
        self._active_protocols = lambda: ()
        self.disabled = set()
        #: Protocols whose chat is parked: refused like a disabled one, and a scanner
        #: hold one of them takes only keeps it from calls, so the rig stays with the rest.
        self.parked = set()
        #: Protocols listening before they key on a dial they have just moved to with their link.
        self.hushed = set()
        self.last_sent = {}
        self._history = TransmitHistory()
        self._polling = threading.local()
        self._accounting_lock = threading.Lock()
        self._scan_hold = None
        self._contact_lock = threading.RLock()
        self._contact = None
        self._contact_authority = None
        self._contact_fence = None
        self.id_channel = None
        #: The last contact, if the peer ended it, and when it was released.
        self._closed_by_peer = None
        self._receive_boundary = (0, int(getattr(audio, "samples", 0)))
        #: (epoch, contact) for each recent boundary; contact names a contact's own held retune.
        self._boundary_causes = deque(maxlen=8)
        if getattr(rig, "asynchronous", False):
            rig.stop_audio = self._stop_generation

    def _stop_generation(self, token):
        acquired = self._admit.acquire(blocking=False)
        try:
            flight = self._flight
            if flight is None or flight.key_started is None or flight.done.is_set():
                return
            if flight.token is not None and flight.token.seq != token.seq:
                return
            if flight.token is None and token.seq != self.rig._seq:
                return
            if acquired:
                self._halt_locked(flight, self.rig.attempt_failed(token) or "CAT key truncated")
            else:
                # A signal can interrupt this thread while it owns admission.
                flight.stop.set()
        finally:
            if acquired:
                self._admit.release()
            self._wake.set()

    def _account_cat(self, req, token, end):
        attempt = self.rig.attempts.get(token.seq)
        if attempt is None:
            return
        lock = threading.Lock()
        accounted = False

        def completed(_receipt):
            nonlocal accounted
            with lock:
                if accounted:
                    return
                receipts = (attempt.on, attempt.off)
                failed = bool(attempt.failure) or any(
                    r is not None and r.done and r.state != 'accepted' for r in receipts)
                if not failed and not all(r is not None and r.done for r in receipts):
                    return
                accounted = True
                if not failed:
                    with self._accounting_lock:
                        self.sent += 1
                self.records.put(dict(protocol=req.protocol, authority=req.authority,
                    generation=token.seq, outcome='accounting failed' if failed else 'accounting accepted',
                    end=end, rf_state='unknown', reason=attempt.failure))

        self.records.put(dict(protocol=req.protocol, authority=req.authority,
            generation=token.seq, outcome='accounting pending', end=end, rf_state='unknown'))
        for receipt in (attempt.on, attempt.off):
            if receipt is not None:
                receipt.add_done_callback(completed)

    def _contact_authorized(self, authority, fence):
        if self._closed or fence is not None and not fence():
            return False
        return (authority is None or
                authority[1] == self._revocations.get(authority[0], (0, 0))[0])

    def set_idle_drive(self, drive):
        """A contact or a hold acquired during a volume read keeps its original drive."""
        from hfmodem.core.vox import VoxPtt
        with self._admit, self._contact_lock:
            if self._owner is None and self._contact is None and not self._closed:
                self.drive = drive
                if isinstance(getattr(self.rig, "ptt", None), VoxPtt):
                    self.rig.ptt.level = drive

    def claim_contact(self, protocol, token=None, *, receive_epoch=None,
                      authority=None, fence=None):
        """Reserve acquisition through terminal RF output, without retaining a mutex.

        A new receiver cannot enter while a transmission or retune is underway.
        An existing owner's token remains valid inside its own keyed callbacks.
        """
        if not isinstance(protocol, str) or not protocol or protocol == 'ident':
            raise ValueError('contact requires a protocol')
        # Legacy modem callbacks can renew their unbound token while already
        # holding admission. Authority-bound sessions always use the validated
        # admission/contact lock order below, including token reuse.
        if token is not None and authority is None and fence is None:
            with self._contact_lock:
                if self._contact != (protocol, token):
                    raise ValueError('contact token is stale or belongs to another owner')
                if self._contact_authority is None and self._contact_fence is None:
                    if (receive_epoch is not None
                            and receive_epoch != self._receive_boundary[0]):
                        return None
                    return token
        if not self._admit.acquire(blocking=False):
            return None
        try:
            with self._contact_lock:
                if not self._contact_authorized(authority, fence):
                    return None
                if protocol in self.disabled or protocol in self.parked:
                    return None
                if receive_epoch is not None and receive_epoch != self._receive_boundary[0]:
                    return None
                if token is not None:
                    if self._contact != (protocol, token):
                        raise ValueError('contact token is stale or belongs to another owner')
                    if authority != self._contact_authority or fence is not self._contact_fence:
                        return None
                    return token
                if (receive_epoch is not None and receive_epoch != self._receive_boundary[0]
                        or self._closed or self._owner is not None
                        or self._contact is not None or self._scan_blocks()
                        or protocol in self.disabled
                        or set(self.active_protocols()) - {protocol}
                        or self.id_first
                        and not (authority is not None and self._attended(authority[0]))):
                    return None
                if (self.id_channel is None and protocol != 'pactor' and self.identity is not None
                        and identifies(self.identity.mode) and hasattr(self.audio, 'subscribe')):
                    self.id_channel = _IdChannel(self.rig.max_key_s)
                    self.audio.subscribe(self.id_channel)
                token = object()
                self._contact = (protocol, token)
                self._contact_authority, self._contact_fence = authority, fence
                if self.identity is not None and protocol != 'ardop':
                    self.identity._ardop_until = -math.inf
                if self.identity is not None and (protocol == 'pactor' or not self.contact_attended):
                    if self.identity.due:
                        self.identity.carry(keep_hold=protocol != 'pactor')
                    self.identity.begin()
                return token
        finally:
            self._admit.release()

    @property
    def contact_attended(self):
        with self._contact_lock:
            authority = self._contact_authority
            return authority is not None and self._attended(authority[0])

    def release_contact(self, protocol, token, *, ardop_pending=False, peer_closed=None):
        with self._contact_lock:
            if token is None or self._contact != (protocol, token):
                raise ValueError('contact token is stale or belongs to another owner')
            self._contact = None
            self._contact_authority = self._contact_fence = None
            identity = self.identity
            if identity is None:
                return
            self._closed_by_peer = (protocol, self.audio.samples) if peer_closed else None
            # ARDOP's closing ID can follow the release. PACTOR places its own.
            if protocol != 'pactor' and (identity.contact_owes or
                    identity.unnamed and not identity.carried and (peer_closed is not None or ardop_pending)):
                hold = (_ChannelHold(self.id_channel, protocol, self.audio.samples, peer_closed)
                        if self.id_channel is not None else None)
                if protocol == 'ardop' and (identity.contact_owes or ardop_pending):
                    identity.await_ardop_id(hold=hold)
                elif identity.contact_owes:
                    identity.end(hold=hold)
                else:
                    identity.hold = hold
                    identity.cancel()
            elif identity.carried:
                identity.end(hold=identity.hold)
            else:
                identity.cancel()

    @property
    def id_first(self):
        """A caller may go ahead of an ID that is still listening."""
        if (self.identity is None or not self.identity.due or self.answer_before_id
                or self._contact is not None):
            return False
        hold = self.identity.hold
        return not isinstance(hold, _ChannelHold) or self.audio.samples >= hold.place()[0]

    @property
    def contact(self):
        """The (protocol, token) that has the station, or None; each contact's token is its own."""
        with self._contact_lock:
            return self._contact

    @property
    def contact_protocol(self):
        with self._contact_lock:
            return self._contact[0] if self._contact else None

    @property
    def last_contact_protocol(self):
        """`contact_protocol` for the capture callback, which must not wait for a lock."""
        contact = self._contact
        return contact[0] if contact else None

    @property
    def idle(self):
        """No key, lease or retune hold is in hand."""
        return self._owner is None

    @property
    def scan_held(self):
        return self._scan_hold is not None

    def _scan_blocks(self):
        return self._scan_hold is not None and self._scan_hold[0] not in self.parked

    def park(self, protocol):
        with self._admit:
            self.parked.add(protocol)

    def hush(self, protocol):
        with self._admit:
            self.hushed.add(protocol)

    def speak(self, protocol):
        with self._admit:
            self.hushed.discard(protocol)

    def unpark(self, protocol):
        with self._admit:
            self.parked.discard(protocol)

    @property
    def receive_boundary(self):
        """Channel generation and first potentially usable capture sample."""
        with self._contact_lock:
            return self._receive_boundary

    def _retire_receive(self, contact=None):
        # Called with key/retune ownership. Publish a new immutable boundary
        # before admission can resume; owners reset their decoders themselves.
        with self._contact_lock:
            epoch, floor = self._receive_boundary
            self._receive_boundary = (epoch+1, max(floor, int(getattr(self.audio, 'samples', 0))))
            self._boundary_causes.append((epoch+1, contact))

    def contact_retune_boundary(self, protocol, token, since):
        """The current boundary when every one published after `since` came from
        this contact's own held retunes, else None."""
        with self._contact_lock:
            epoch = self._receive_boundary[0]
            causes = [cause for at, cause in self._boundary_causes if at > since]
            if (token is not None and epoch > since and len(causes) == epoch - since
                    and all(cause == (protocol, token) for cause in causes)):
                return self._receive_boundary
            return None

    def holds_contact(self, protocol, token):
        """Whether this contact's own held retune owns the station now."""
        return token is not None and getattr(self._flight, 'contact', None) == (protocol, token)

    def acquire_scan_hold(self, protocol, *, eligible):
        """Grant a retune lease only between keyings and with every lane idle.

        The opaque token blocks all transmissions, including identification,
        until its owner releases it. No mutex is retained across host polling.
        Eligibility runs in a nontransmitting scope under the key lock.
        """
        if (not isinstance(protocol, str) or not protocol or protocol == 'ident'
                or not callable(eligible)):
            raise ValueError('scanner requires a protocol and eligibility predicate')
        if not self._admit.acquire(blocking=False):
            return None
        try:
            if (self._closed or self._owner is not None or self._scan_hold is not None
                    or self.contact_protocol is not None or tuple(self.active_protocols())):
                return None
            if not self.run_owner_poll(eligible) or tuple(self.active_protocols()):
                return None
            token = object()
            self._scan_hold = (protocol, token)
            if protocol not in self.parked:
                self._retire_receive()
            return token
        finally:
            self._admit.release()

    def release_scan_hold(self, token):
        with self._admit:
            if self._scan_hold is None or self._scan_hold[1] is not token:
                raise ValueError('scanner lease does not belong to this token')
            if self._scan_hold[0] not in self.parked:
                self._retire_receive()
            self._scan_hold = None

    @property
    def active_protocols(self):
        def active():
            protocols = set(self._active_protocols())
            owner = self._owner
            if isinstance(owner, TxLease):
                protocols.add(owner.protocol)
            return tuple(sorted(protocols))
        return active

    @active_protocols.setter
    def active_protocols(self, provider):
        self._active_protocols = provider

    def authority(self, session_id="station"):
        with self._admit:
            return session_id, self._revocations.setdefault(session_id, (0, 0))[0]

    def _validate(self, request, *, committed=False):
        self._check_scan_hold(request)
        if self._closed:
            raise Refused("arbiter closed")
        fence = getattr(request, 'control_fence', None)
        if fence is not None and not fence():
            raise Refused('stopped: control fence revoked')
        if request.created < self._revoked_at:
            raise Refused("stopped: station authority revoked")
        if request.authority is None:
            epoch, since = self._revocations.get("station", (0, 0))
            if request.created < since:
                raise Refused("stopped: authority revoked")
            request.authority = ("station", epoch)
        session, epoch = request.authority
        if epoch != self._revocations.get(session, (0, 0))[0]:
            raise Refused("stopped: authority revoked")
        if committed:
            return
        if request.protocol in self.disabled:
            raise Refused(f"{request.protocol} is disabled on this station")
        if request.protocol in self.parked:
            raise Refused(f"{request.protocol} is parked")
        if request.protocol in self.hushed:
            raise Refused(f"{request.protocol} is listening before it keys")
        if request.expires is not None and time.monotonic() >= request.expires:
            raise Refused("request expired")
        if isinstance(request.state, RequestState) and request.state.value == "cancelled":
            raise Refused("cancelled")

    def _acquire(self, request, *, wait):
        self._not_from_owner_poll()
        with self._admit:
            epoch = self._lease_epoch
            while True:
                self._validate(request)
                if epoch != self._lease_epoch:
                    raise Refused("an intervening lease overtook this request")
                if isinstance(self._owner, TxLease):
                    raise Refused(f"transmitter leased by {self._owner.protocol}")
                if self._owner is None:
                    self._owner = request
                    if isinstance(request, TxLease):
                        self._lease_epoch += 1
                    self._flight = _Flight(request)
                    self._ensure_supervisor()
                    return self._flight
                if not wait:
                    raise Refused("transmitter busy")
                self._admit.wait(0.02)

    def _ensure_supervisor(self):
        if self._supervisor is None:
            self._supervisor = threading.Thread(target=self._supervise,
                                                name="tx-supervisor", daemon=True)
            self._supervisor.start()

    def _release(self, flight):
        with self._admit:
            if self._flight is flight:
                self._owner = self._flight = self._inflight = None
                self._admit.notify_all()
        self._wake.set()

    @contextmanager
    def try_hold(self, *, scan_token=None, protocol=None):
        """Reserve a retune through the same owner as finite and leased TX;
        a parked `protocol` gets none."""
        self._not_from_owner_poll()
        flight = None
        with self._admit:
            if (not self._closed and self._owner is None and protocol not in self.parked
                    and self.contact_protocol is None and not tuple(self.active_protocols())
                    and (not self._scan_blocks() or self._scan_hold[1] is scan_token)):
                self._owner = TxRequest(ERRAND, -1, protocol="hold")
                self._flight = flight = _Flight(self._owner)
                self._retire_receive()
        try:
            yield flight is not None
        finally:
            if flight is not None:
                with self._admit:
                    self._retire_receive()
                self._release(flight)

    @contextmanager
    def try_contact_hold(self, protocol, token, *, authority, fence, paused):
        """Hold a paused contact across retuning without surrendering its token.

        ``paused`` and ``fence`` are lock-free observations supplied by the
        runtime and lifecycle owner. They must describe this captured session.
        The PACTOR runtime admits its contacts unbound and so holds without an
        ``authority``.
        """
        self._not_from_owner_poll()
        flight = None
        with self._admit, self._contact_lock:
            if (protocol in CARRIERS and token is not None
                    and (authority is not None or protocol == 'pactor')
                    and callable(fence) and callable(paused)
                    and self._contact == (protocol, token)
                    and ((self._contact_authority == authority and self._contact_fence is fence)
                         or protocol == 'pactor' and self._contact_authority is None
                         and self._contact_fence is None)
                    and self._contact_authorized(authority, fence) and paused()
                    and self._owner is None and self._flight is None
                    and not self._scan_blocks() and protocol not in self.disabled | self.parked
                    and not (set(self.active_protocols()) - {protocol})
                    and (not self.rig.keyed if getattr(self.rig, 'asynchronous', False)
                         else getattr(self.rig, 'line_state', None) == 'low')):
                self._owner = TxRequest(ERRAND, -1, protocol='hold', authority=authority,
                                        control_fence=fence)
                self._flight = flight = _Flight(self._owner)
                flight.runtime_hold = True
                flight.contact = (protocol, token)
                self._retire_receive((protocol, token))
        try:
            yield flight is not None
        finally:
            if flight is not None:
                with self._admit:
                    self._retire_receive((protocol, token))
                self._release(flight)

    @contextmanager
    def standby(self, timeout):
        """Keep every transmission and retune off, in a contact or not, once the one in hand has drained."""
        flight, deadline = None, time.monotonic() + timeout
        with self._admit:
            while self._owner is not None and not self._closed and time.monotonic() < deadline:
                self._admit.wait(0.02)
            if self._owner is None and not self._closed:
                self._owner = TxRequest(ERRAND, -1, protocol="hold", authority=("station", 0))
                self._flight = flight = _Flight(self._owner)
                flight.runtime_hold = True
        try:
            yield flight is not None
        finally:
            if flight is not None:
                self._release(flight)

    def transmit_history(self):
        return self._history

    def submit(self, req):
        if req.state is not None or req.eligible is not None or req.lead_s is not None:
            raise ValueError("stateful requests use submit_result")
        flight = self._acquire(req, wait=req.priority == LIVE or (req.protocol == 'ident' and req.expires is not None))
        try:
            return self._send(req, flight)
        finally:
            self._release_when_safe(flight)

    def submit_result(self, req):
        if req.state is None:
            req.state = RequestState()
        flight = None
        try:
            flight = self._acquire(req, wait=True)
            if req.eligible is not None and not req.eligible():
                return TxResult("deferred", req.state.value)
            with self._admit:
                self._validate(req)
            end = self._send(req, flight)
            return TxResult("sent", req.state.value, end=end,
                            key_index=flight.token.card_index, keyed_s=flight.keyed_s,
                            emission_start=flight.emission_start, emission_end=end,
                            unkey_confirmed=flight.unkey_confirmed)
        except _IdentificationDue as exc:
            return TxResult("deferred" if self.defer_identification else "refused",
                            req.state.value, reason=str(exc))
        except Refused as exc:
            return TxResult("refused", req.state.value, reason=str(exc),
                            unkey_confirmed=flight and flight.unkey_confirmed)
        except BurstInvalidated as exc:
            return TxResult("invalidated", req.state.value, reason=str(exc),
                            displacement=getattr(exc, "displacement", 0),
                            unkey_confirmed=flight and flight.unkey_confirmed)
        except Exception as exc:
            return TxResult("error", req.state.value, reason=str(exc),
                            unkey_confirmed=flight and flight.unkey_confirmed)
        finally:
            if flight is not None:
                self._release_when_safe(flight)

    def _not_from_owner_poll(self):
        if getattr(self._polling, 'active', False):
            raise Refused('an owner I/O poll cannot submit a transmission')

    def run_owner_poll(self, action):
        """Service bounded owner I/O, including outside a transmit wait.

        The scope forbids this owner from acquiring the key recursively. It
        does not create a worker, acquire ownership or advance a modem clock.
        """
        previous = getattr(self._polling, 'active', False)
        self._polling.active = True
        try:
            return action()
        finally:
            self._polling.active = previous

    def _release_when_safe(self, flight):
        if flight.key_started is None or flight.drained.is_set():
            self._release(flight)

    def _policy(self, req):
        self._check_scan_hold(req)
        self._check_active_protocols(req)
        if not 0 <= getattr(req, 'gain', 1.0) <= 1:
            raise Refused('host output gain must be finite and within 0..1')
        if getattr(req, 'owner_poll', None) is not None and not callable(req.owner_poll):
            raise Refused('owner I/O poll must be callable')
        if req.emission is None:
            raise Refused(f"{req.protocol}: no emission described")
        session = req.authority[0]
        if (self.identity is not None and self.identity.due and self._contact is None
                and req.protocol != "ident" and not self._attended(session)):
            raise _IdentificationDue(f"{req.protocol}: identification is due")

    def _check_active_protocols(self, req):
        active = set(self.active_protocols())
        owners = active - {req.protocol}
        contact = self.contact_protocol
        if req.protocol == "sabir":
            token = getattr(req, "contact_token", None)
            if getattr(req, "connectionless", False):
                if token is not None or contact == "sabir" or "sabir" in active:
                    raise Refused("sabir: contact in progress")
            elif token is None or self.contact != ("sabir", token):
                raise Refused("sabir: no matching contact")
        if req.protocol == "ident":
            owners.intersection_update({"sabir"})
            if contact == "pactor" and self.identity is not None and not self.identity._in_communication:
                contact = None
        if contact is not None and contact != req.protocol:
            owners.add(contact)
        if owners:
            raise Refused(f"{req.protocol}: station link active on {', '.join(sorted(owners))}")

    def _catch_up(self, req, flight):
        """Key nothing on received audio that is out of date, and nothing late for having waited."""
        catch_up = getattr(self.audio, "catch_up", None)
        if catch_up is None:
            return
        wait = req.wait_s
        if req.at is not None:
            wait = min(wait, (req.at - self.audio.sample_now()) / CARD_RATE_HZ - max(req.settle_s, req.lead_s or 0))
        began = time.monotonic()
        if not catch_up(wait, lambda: self._cancelled(flight)):
            self.dropped_late += 1
            raise MissedIndex(f"{req.protocol}: the computer was late reading the sound card",
                              round((time.monotonic() - began) * CARD_RATE_HZ))

    def _send(self, req, flight):
        self._catch_up(req, flight)
        self._policy(req)
        now = self.audio.sample_now()
        if req.at is not None and req.at < now:
            self.dropped_late += 1
            raise MissedIndex(f"{req.protocol}: scheduled index has passed",
                              int(now) - req.at)
        lead = max(req.settle_s, req.lead_s or 0)
        duration = req.duration_s + (0.1 if req.lead_s is not None else 0)
        if req.key_limit_s is not None:
            if lead + duration > req.key_limit_s:
                self.refused += 1
                raise Refused(f"{req.protocol}: the transmission is longer than its mode's own limit")
        elif duration > longest_burst_s(self.rig.max_key_s, lead) and not getattr(self.rig, "asynchronous", False):
            self.refused += 1
            raise Refused("complete keyed interval exceeds max_key_s. Refused rather than truncated")
        self.audio.alive()
        return self._transmit(req, flight, lead, duration)

    def _cancelled(self, flight):
        return flight.stop.is_set() or (flight.request.state is not None
                                       and flight.request.state.value == "cancelled")

    def _commit(self, req, flight):
        with self._admit:
            self._validate(req)
            if flight.stop.is_set():
                raise BurstInvalidated("stopped")
            if req.state is not None and not req.state.commit():
                raise BurstInvalidated("cancelled")

    def _key(self, req, flight, **kwargs):
        if getattr(req, 'admit', None) is not None:
            req.admit()
        with self._admit:
            self._check_scan_hold(req)
            self._check_active_protocols(req)
            self._validate(req)
            if flight.stop.is_set():
                raise BurstInvalidated("stopped")
            if self._audio_fault() is not None:
                self.audio.alive()
            flight.key_started = time.monotonic()
        self._wake.set()
        try:
            token = self.rig.key(req.emission, why=f"{req.protocol} transmit",
                                 responding=req.responding,
                                 attended=self._attended(req.authority[0]),
                                 sample_now=self.audio.sample_now, **kwargs)
            if getattr(req, 'on_attempt', None) is not None:
                flight.confirm = req.on_attempt(self.rig.attempts[token.seq])
            with flight.ptt_lock:
                self._notify_ptt(req, True)
                flight.ptt_announced = True
            if (bursts := self.bursts) is not None:
                bursts.put('key', protocol=req.protocol, about=getattr(req, 'about', None) or {})
            with self._admit:
                flight.token = token
                if getattr(self.rig, "asynchronous", False):
                    failure = self.rig.attempt_failed(token)
                    if not self.rig.owns_key(token):
                        failure = failure or "an unkey overtook this CAT key"
                    if failure:
                        self._halt_locked(flight, failure)
                try:
                    # Takeover accepts the already committed over, STOP does not.
                    if not flight.takeover:
                        self._validate(req, committed=True)
                except Refused:
                    self._halt_locked(flight, "stopped")
                if not flight.stop.is_set():
                    self._inflight = (req, token)
        except BaseException as exc:
            with self._admit:
                stopped = flight.stop.is_set()
                self._halt_locked(flight, "key-up failed")
            self._cancel_audio(flight)
            if not (stopped and isinstance(exc, RigError)):
                raise
        finally:
            flight.key_done.set()
            self._wake.set()
        if flight.stop.is_set():
            self._await_finish(flight)
            raise BurstInvalidated("overtaken" if isinstance(req, TxLease) else "stopped")
        return token

    @staticmethod
    def _notify_ptt(req, on):
        if getattr(req, 'on_ptt', None) is not None:
            try:
                req.on_ptt(on)
            except Exception:
                # Host notification cannot strand the station's physical key.
                logging.getLogger(__name__).exception('PTT host notification failed')

    def _check_scan_hold(self, req):
        if self._scan_blocks():
            raise Refused(f'{req.protocol}: scanner lease held by {self._scan_hold[0]}')

    def _wait_dac(self, frame, *, request=None, **kwargs):
        if request is not None and getattr(request, 'owner_poll', None) is not None:
            cancelled = kwargs.get('cancelled')
            def poll():
                request.owner_poll()
                return bool(cancelled is not None and cancelled())
            kwargs['cancelled'] = lambda: self.run_owner_poll(poll)

        wait = getattr(self.audio, "wait_until_dac", None)
        if wait is None:
            # ReplayAudio's expanded transmit surface lands in U14.
            if kwargs.get("cancelled", lambda: False)():
                raise BurstInvalidated("stopped")
            self.audio.wait_until(frame, **kwargs)
        else:
            wait(frame, **kwargs)

    def _transmit(self, req, flight, lead, duration):
        waveform = levels.at_drive(resample.for_card(req.audio, req.rate), self.drive * getattr(req, 'gain', 1.0))
        if (getattr(self.rig, "asynchronous", False) and req.key_limit_s is None
                and lead + duration > self.rig.max_key_s):
            tail = .1 if req.lead_s is not None else 0
            permitted = max(0, int((self.rig.max_key_s - lead - tail) * CARD_RATE_HZ))
            waveform = waveform[:permitted]
            flight.truncation = f"finite key reached its {self.rig.max_key_s:g} s limit; transmission truncated"
            self.rig.advisories.append(flight.truncation)
        loop_lat = getattr(self.audio, "loop_lat", 0)
        tx_latency = self.audio.tx_latency_n
        dac_lat = loop_lat - tx_latency
        settle = round(lead * CARD_RATE_HZ)
        deadline = time.monotonic() + lead + duration + 2
        quiet = None
        if getattr(self.rig, "asynchronous", False):
            submission = (req.at - loop_lat - settle if req.at is not None
                          else int(self.audio.sample_now()))
            quiet = self.rig.cat.protect(int(self.rig.cat.clock()) +
                                        submission - int(self.audio.sample_now()), None)
        try:
            # The card plays whatever is armed; a refusal inside key() arrives too late.
            if hasattr(self.rig, "permit"):
                self.rig.permit(req.emission, responding=req.responding)
            hold = self.rig.hold() if hasattr(self.rig, "hold") else nullcontext(True)
            with hold as held:
                if not held:
                    if getattr(self.rig, "asynchronous", False):
                        self.rig.advisories.append("CAT hold busy; ON queued; scheduled audio index unchanged, queue delay possible")
                    else:
                        raise Refused("CAT hold missed the key deadline")
                if req.lead_s is None:
                    if req.at is None:
                        frame_at = getattr(self.audio, "dac_frame_at", None)
                        want = (math.ceil(frame_at(time.monotonic() + lead)) + dac_lat
                                if frame_at else int(self.audio.sample_now()) + settle)
                    else:
                        want = req.at - tx_latency
                    at = self.audio.arm_burst(waveform, at=want, **(dict(gaps_ok=True) if req.gaps_ok else {}))
                    if req.at is not None and at != want:
                        self.dropped_late += 1
                        raise MissedIndex(f'{req.protocol}: output cannot meet card index {req.at}',
                                          at - want)
                    flight.emission_start = at + tx_latency
                    flight.receive_end = flight.emission_start + len(waveform)
                    frame = at - dac_lat
                    deadline += max(0, (at - self.audio.sample_now()) / CARD_RATE_HZ)
                    self._wait_dac(frame - settle, request=req, deadline=deadline, healthy=True,
                                   cancelled=lambda: self._cancelled(flight))
                elif req.at is not None:
                    self.audio.wait_until(req.at, deadline=deadline,
                                          cancelled=lambda: self._cancelled(flight))
                self._commit(req, flight)
                token = self._key(req, flight, duration_s=duration, settle_s=lead,
                                  **({} if req.key_limit_s is None else dict(beacon_limit_s=req.key_limit_s)))
                if req.lead_s is not None:
                    if token.card_index is None or token.card_deadline is None:
                        raise BurstInvalidated("key did not report its card interval")
                    want = token.card_index + settle + tx_latency
                    at = self.audio.reserve_burst(waveform, want, token.card_deadline)
                    flight.emission_start = at
                    flight.receive_end = at + len(waveform)
                    frame = at - loop_lat
            if req.marks is not None:
                offsets, callback = req.marks
                for k, offset in enumerate(offsets):
                    if (getattr(self.rig, "asynchronous", False)
                            and offset * CARD_RATE_HZ / req.rate >= len(waveform)):
                        break
                    self._wait_dac(frame + round(offset * CARD_RATE_HZ / req.rate),
                                   request=req, deadline=deadline, healthy=True,
                                   cancelled=lambda: self._cancelled(flight))
                    callback(k)
            self._wait_dac(frame + len(waveform), request=req, deadline=deadline, healthy=True,
                           cancelled=lambda: self._cancelled(flight))
            flight.finish.set()
            self._wake.set()
            end = self._await_finish(flight)
            if flight.confirm:
                flight.confirm()
            with self._admit:
                if flight.stop.is_set():
                    raise BurstInvalidated("stopped")
                if self.rig.retired:
                    raise BurstInvalidated("rig retired during burst")
                if getattr(self.rig, "asynchronous", False):
                    if flight.truncation:
                        self.rig.record_truncation(token, flight.truncation)
                    failure = self.rig.attempt_failed(token)
                    if failure:
                        raise Refused(failure)
                if getattr(self.rig, "asynchronous", False):
                    self._account_cat(req, token, end)
                else:
                    self.sent += 1
                self.last_sent[req.protocol] = end
                if self.identity is not None:
                    if req.protocol == 'ident' or (req.identifies and not flight.truncation
                                                   and req.gain and self.drive):
                        self.identity.note_sent()
                    elif not (req.protocol == 'ardop' and (req.about or {}).get('closing_repeat')):
                        self.identity.note_transmitted(attended=self._attended(req.authority[0]))
            return end
        except BaseException as exc:
            stopped = flight.stop.is_set()
            if flight.key_started is not None:
                if self.identity is not None:
                    # Cut short or not, it went out and named nobody.
                    self.identity.note_transmitted(attended=self._attended(req.authority[0]))
                with self._admit:
                    self._halt_locked(flight, "stopped" if stopped else str(exc))
                self._await_finish(flight)
            else:
                self.audio.cancel_burst()
            if isinstance(exc, RigError):
                self.refused += 1
                raise Refused(str(exc)) from exc
            if stopped and isinstance(exc, BurstInvalidated):
                raise BurstInvalidated("stopped") from exc
            raise
        finally:
            if quiet is not None:
                self.rig.cat.unprotect(quiet)

    def _audio_fault(self):
        """A latched WASAPI stream fault, or None; no other audio has one."""
        fault = getattr(self.audio, "fault", None)
        return fault and fault()

    def _halt_locked(self, flight, why):
        if flight.done.is_set() or flight.stop.is_set():
            return
        flight.cut = int(getattr(self.audio, "cut_now", self.audio.sample_now)())
        flight.reason = why
        flight.stop.set()
        if isinstance(flight.request, TxLease):
            flight.request.state_name = "halted"
        report = ""
        if why == "ceiling" and isinstance(flight.request, TxLease):
            owner = flight.request
            kind = f"attended {owner.key_kind}" if self._attended(owner.authority[0]) else "finite"
            report = f"{kind} key reached its {owner.ceiling_s:g} s limit; transmission truncated"
            flight.truncation = report
        self.records.put(dict(protocol=flight.request.protocol,
                              authority=flight.request.authority, outcome=why, reason=report or why,
                              end=flight.cut, cut=flight.cut,
                              key_index=getattr(flight.token, "card_index", None)))
        self._wake.set()

    def _revoke(self, session):
        epoch = self._revocations.get(session, (0, 0))[0]
        self._revocations[session] = epoch + 1, time.monotonic()
        self._admit.notify_all()

    def stop(self, session_id="station", why="stopped"):
        if session_id is None:
            self.revoke()
            return
        with self._admit:
            self._revoke(session_id)
            flight = self._flight
            if flight is not None and (session_id is None or
                    flight.request.authority[0] == session_id):
                self._halt_locked(flight, why)
        self._wake.set()

    def revoke(self):
        with self._admit:
            self._revoked_at = time.monotonic()
            for session in {"station", *self._revocations}:
                self._revoke(session)
            if self._flight is not None:
                self._halt_locked(self._flight, "stopped")

    def takeover(self, session_id):
        with self._admit:
            self._revoke(session_id)
            flight = self._flight
            if flight is not None and flight.request.authority[0] == session_id:
                flight.takeover = True
                if flight.key_started is None:
                    self._halt_locked(flight, "superseded")
        self._wake.set()

    def _supervise(self):
        while True:
            self._wake.wait(0.02)
            self._wake.clear()
            flight = self._flight
            if flight is None:
                with self._admit:
                    if self._flight is None:
                        self._supervisor = None
                        return
                continue
            worker_exited = False
            try:
                owner = flight.request
                if getattr(flight, 'runtime_hold', False):
                    # No RF was submitted. Only the paused runtime can finish
                    # this CAT operation and release its retune ownership.
                    continue
                if flight.done.is_set():
                    continue
                if flight.worker is not None and not flight.worker.is_alive():
                    with self._admit:
                        if (self._flight is not flight or flight.done.is_set()
                                or flight.drained.is_set()):
                            continue
                    # It may have left an unkey thread running. Never replace
                    # an exited containment worker; escalate on this pass.
                    worker_exited = True
                    raise flight.error or RuntimeError("transmit containment worker exited")
                why = None
                if not flight.stop.is_set():
                    fault = self._audio_fault() if flight.key_started is not None else None
                    if fault is not None:
                        why = str(fault)
                    elif (flight.key_started is not None and not flight.key_done.is_set()
                            and time.monotonic() - flight.key_started >= 1):
                        why = "key-up timeout"
                    elif isinstance(owner, TxLease) and flight.key_done.is_set():
                        why = owner._fault()
                        if (flight.takeover and owner.state_name != "keying"
                                and not owner._taking_over):
                            owner._taking_over = True
                            threading.Thread(target=owner._drain_takeover,
                                             name="tx-takeover", daemon=True).start()
                if why:
                    with self._admit:
                        self._revoke(owner.authority[0])
                        self._halt_locked(flight, why)
                if (flight.stop.is_set() or flight.finish.is_set()) and flight.worker is None:
                    try:
                        worker = threading.Thread(target=self._contain_guarded, args=(flight,),
                                                  name="tx-containment", daemon=True)
                        worker.start()
                    except Exception:
                        flight.containment_start_failures += 1
                        raise
                    flight.worker = worker
            except Exception as exc:
                if not self._recover_supervisor(flight, exc, worker_exited=worker_exited):
                    return

    def _recover_supervisor(self, flight, exc, *, worker_exited=False):
        # One retry for containment starts, independently of the inspection
        # exception that initiated recovery. An exited containment worker or
        # broken halt escalates immediately; neither may kill supervision.
        halt_failed = False
        with self._admit:
            flight.error = exc
            self._revoke(flight.request.authority[0])
            try:
                self._halt_locked(flight, str(exc))
            except Exception:
                halt_failed = True
                flight.reason = str(exc)
                flight.stop.set()
                if isinstance(flight.request, TxLease):
                    flight.request.state_name = "halted"
        _log.exception("transmit supervisor failed; containing current flight")
        if flight.containment_start_failures < 2 and not worker_exited and not halt_failed:
            return True

        # No new thread can be relied on here. Enter the rig's bounded panic
        # ladder directly, then hand off to fatal even if panic itself raises
        # (for example because its own Thread.start fails). Without fatal, or
        # if a test fatal returns, fail closed and retain undrained ownership.
        why = "transmit supervisor recovery failed"
        with self._admit:
            self._closed = True
            flight.error = LeaseTimeout(why)
            self._admit.notify_all()
        try:
            self.rig.panic_unkey(why)
        except BaseException:
            _log.exception("transmit supervisor panic failed")
        finally:
            try:
                fatal = getattr(self.rig, "fatal", None)
                if fatal is not None:
                    fatal(why)
            finally:
                flight.done.set()
        return False

    def _contain_guarded(self, flight):
        try:
            self._contain(flight)
        except Exception as exc:
            # The supervisor detects this worker's exit and applies the same
            # bounded recovery policy as a failure in the guard itself.
            with self._admit:
                flight.error = exc
            self._wake.set()

    def _cancel_audio(self, flight):
        lock = (flight.request._stream_lock if isinstance(flight.request, TxLease)
                else nullcontext())
        with lock:
            self.audio.cancel_burst()

    def _contain(self, flight):
        asynchronous = getattr(self.rig, "asynchronous", False)
        returned = threading.Event()
        unkeyed = threading.Event()
        settled_low = threading.Event()
        errors = []

        def unkey():
            self.rig.unkey(flight.token)
            with flight.ptt_lock:
                if flight.ptt_announced:
                    self._notify_ptt(flight.request, False)
                    flight.ptt_announced = False
            unkeyed.set()
            flight.keyed_s = time.monotonic() - flight.key_started

        def drop():
            try:
                if flight.stop.is_set():
                    if self._audio_fault() is None:
                        self._cancel_audio(flight)
                    else:
                        # Nothing that takes a lock stands between a fault and the unkey.
                        self.audio.disarm()
                if flight.key_started is not None:
                    pending = not flight.key_done.is_set()
                    unkey()
                    if pending:
                        flight.key_done.wait()
                        unkey()
                    if getattr(self.rig, "line_state", None) == "low":
                        settled_low.set()
                if flight.stop.is_set():
                    self._cancel_audio(flight)
                    self.audio.finish_burst()
                    flight.end = flight.cut
                else:
                    end = self.audio.finish_burst()
                    if flight.end is None:
                        flight.end = end
            except BaseException as exc:
                errors.append(exc)
            finally:
                returned.set()

        worker = threading.Thread(target=drop, name="tx-unkey", daemon=True)
        worker.start()
        sleep_until(returned.is_set, time.monotonic() + 1.0)
        confirmed = unkeyed.is_set() and getattr(self.rig, "line_state", None) == "low"
        pending_key = flight.key_started is not None and not flight.key_done.is_set()
        if flight.key_started is not None:
            # Only the unkey after the key finished can confirm; until it reads low, say no.
            flight.unkey_confirmed = None if asynchronous else settled_low.is_set()
        # A key the rig refused has been unkeyed and fenced already: that refuses
        # this transmission, not the station, so an unconfirmed low here is not a panic.
        fenced = (not asynchronous and returned.is_set() and flight.token is None and not pending_key and not errors
                  and getattr(self.rig, "keyed", True) is False
                  and getattr(self.rig, "retired", True) is False
                  and getattr(self.rig, "line_state", None) == "unconfirmed")
        # The refusal may have said so already; a repeated warning beats a missing one.
        if fenced and flight.key_started is not None:
            self.rig.advisories.append("*** PTT OFF NOT CONFIRMED — the keying line was not "
                                       "confirmed low; transmission refused ***")
        if getattr(self.rig, "adrift", False) and returned.is_set() and not pending_key:
            flight.error = RadioAway(self.rig.retired_why)
        elif not returned.is_set() or (not asynchronous and flight.key_started is not None and not fenced and
                                                 (not confirmed or pending_key)):
            try:
                self.rig.panic_unkey(flight.reason or "unkey unconfirmed or blocked")
                flight.error = errors[0] if errors else BurstInvalidated(
                    "rig retired during transmit containment")
            except BaseException as exc:
                flight.error = exc
            if not returned.is_set() or pending_key:
                flight.error = LeaseTimeout("transmit containment did not drain")
                fatal = getattr(self.rig, "fatal", None)
                if fatal is not None:
                    fatal(str(flight.error))
                else:
                    with self._admit:
                        self._halt_locked(flight, str(flight.error))
                    # Complete the caller with LeaseTimeout, but retain ownership
                    # until the old worker can no longer touch PTT or audio.
                    flight.done.set()
                # Ownership cannot pass a worker or ioctl still able to touch PTT.
                returned.wait()
        if flight.key_started is not None:
            flight.unkey_confirmed = None if asynchronous else settled_low.is_set()
        if errors and flight.error is None:
            flight.error = errors[0]
        if flight.error is not None:
            with self._admit:
                self._halt_locked(flight, str(flight.error))
        if flight.key_started is not None:
            self._history = TransmitHistory(self._history.sequence + 1,
                flight.end or int(self.audio.sample_now()), flight.receive_end or 0,
                flight.emission_start, weakref.ref(flight.request))
        if (bursts := self.bursts) is not None and flight.key_started is not None:
            bursts.put('unkey', protocol=flight.request.protocol,
                       about=getattr(flight.request, 'about', None) or {},
                       seconds=round(flight.keyed_s, 2), cut=flight.stop.is_set(),
                       unkeyed=flight.unkey_confirmed, key=getattr(flight.token, 'card_index', None))
        if not flight.stop.is_set():
            self.records.put(dict(protocol=flight.request.protocol,
                                  authority=flight.request.authority,
                                  outcome="released", end=flight.end,
                                  key_index=getattr(flight.token, "card_index", None),
                                  keyed_s=flight.keyed_s, emission_start=flight.emission_start,
                                  emission_end=flight.end,
                                  cut=None))
        if flight.truncation:
            _log.warning(flight.truncation)
        if isinstance(flight.request, TxLease):
            flight.request.state_name = "halted" if flight.stop.is_set() else "released"
            flight.request._unpin()
        flight.drained.set()
        flight.done.set()
        if isinstance(flight.request, TxLease) or flight.error is not None:
            self._release(flight)

    def _await_finish(self, flight):
        while not flight.done.wait(0.02):
            if flight.error is not None:
                raise flight.error
        if flight.error is not None:
            raise flight.error
        return flight.end

    def closing_hold(self):
        """Where the last ID before shutdown may key: the station that ended a contact goes first."""
        if self._closed_by_peer is None or self.id_channel is None:
            return None
        protocol, released = self._closed_by_peer
        return _ChannelHold(self.id_channel, protocol, max(released, *self.last_sent.values()), True)

    def lease(self, *, protocol, emission, settle_s=0.0, idle="fault",
              authority=None, capacity=CARD_RATE_HZ):
        return TxLease(self, protocol, emission, settle_s, idle, authority, capacity)

    def identify(self, emission, *, at=None):
        self._not_from_owner_poll()
        if self.identity is None:
            raise Refused("no identity configured")
        if self._attended(None):
            raise Refused("attended session holds the rig")
        request = TxRequest(ERRAND, -1, protocol="ident", audio=self.identity.burst(),
                            emission=emission, at=at, settle_s=self.settle_s)
        end = self.submit(request)
        self.identity.note_sent()
        return end

    def identify_if_free(self, emission, *, at=None, done=lambda failure: None):
        """Send the ID on the errand thread, one at a time; `done` hears how it went, there.

        `emission` may be a callable the errand resolves once admitted.
        """
        self._not_from_owner_poll()
        if self.identity is None or not (self.identity.station_owes if self._attended(None)
                                         else self.identity.due):
            return False

        def contact_blocks():
            # PACTOR can wait for its placed closing ID before releasing the channel.
            with self._contact_lock:
                if self._contact is not None and (
                        self._contact[0] != 'pactor' or self.identity.hold is None):
                    return True
                held = self._contact_authority
            return held is not None and self._attended(held[0])

        def admit():
            # One can begin before the errand has the transmitter, and none after.
            if not self.identity.due or self.identity.hold is not hold:
                raise Refused("identification deferred or replaced before keying")
            if contact_blocks():
                raise Refused("a contact began before the identification keyed")
            if isinstance(hold, _ChannelHold) and self.audio.samples < hold.place()[0]:
                raise Refused("the channel became busy before the identification keyed")
            request.expires = None
            if callable(emission):
                # A scan may have retuned while this waited its turn.
                request.emission = emission()
        if contact_blocks():
            return False
        with self._admit:
            if not self.identity.due or self._owner is not None or self._closed or (
                    self._errand is not None and self._errand.is_alive()):
                return False
            hold = self.identity.hold
            request = TxRequest(ERRAND, -1, protocol="ident",
                                emission=emission, at=at, settle_s=self.settle_s, admit=admit)
            def identify():
                try:
                    if callable(emission):
                        request.emission = emission()
                    request.audio = self.identity.burst()
                    request.expires = time.monotonic() + _ID_TURN_S
                    self.submit(request)
                    self.identity.note_sent()
                except Exception as exc:            # noqa: BLE001  done hears every failure, a dial read's too
                    done(exc)
                else:
                    done(None)
            self._errand = threading.Thread(target=identify, name="tx-ident", daemon=True)
            self._errand.start()
            return True

    def disable(self, protocol, why):
        with self._admit:
            self.disabled.add(protocol)
            self._admit.notify_all()

    def close(self, timeout=5.0):
        self.revoke()
        with self._admit:
            self._closed = True
            self._admit.notify_all()
        deadline = time.monotonic() + timeout
        while self._owner is not None:
            if time.monotonic() >= deadline:
                raise LeaseTimeout("transmitter owner did not drain")
            time.sleep(0.01)
        for thread in (self._supervisor, self._errand):
            if thread is not None:
                if not join(thread, deadline):
                    raise LeaseTimeout("arbiter thread did not stop")


class QuietArbiter(TxArbiter):
    """Lends the rig for a retune and admits nothing that would key it."""

    def _acquire(self, request, *, wait):
        self.refused += 1
        raise Refused(quiet.REFUSED)

    def identify(self, emission, *, at=None):
        raise Refused(quiet.REFUSED)

    def identify_if_free(self, emission, *, at=None, done=lambda failure: None):
        return False


class TxLease:
    def __init__(self, arbiter, protocol, emission, settle_s, idle, authority, capacity):
        if idle not in ("fault", "silence") or capacity <= 0 or settle_s < 0:
            raise ValueError("invalid lease policy")
        self.arbiter = arbiter
        self.protocol, self.emission = protocol, emission
        self.settle_s, self.idle, self.capacity = settle_s, idle, capacity
        self.authority = authority
        self.created = time.monotonic()
        self.expires = None
        self.responding = False
        self.state_name = "acquiring"
        self.ceiling_s = None
        self.heartbeat_s = 1.0
        self.key_index = None
        self._flight = None
        self._raw = None
        self._stream_lock = threading.Lock()
        self._completion_lock = threading.RLock()
        self._touched = self.created
        self._progress_at = self.created
        self._progress = None
        self._starved_since = None
        self._taking_over = False
        self._proxy = _LeaseStream(self)
        self._dial_pin = None
        self._dial_pin_lock = threading.Lock()

    def _unpin(self):
        with self._dial_pin_lock:
            pin, self._dial_pin = self._dial_pin, None
        if pin is not None:
            pin.__exit__(None, None, None)

    @property
    def state(self):
        return self.state_name

    def __enter__(self):
        if self._flight is not None:
            raise Refused("lease already entered")
        arb = self.arbiter
        self._flight = flight = arb._acquire(self, wait=True)
        try:
            arb._policy(self)
            if getattr(arb.rig, "asynchronous", False):
                pin = arb.rig.pin_dial()
                pin.__enter__()
                with self._dial_pin_lock:
                    self._dial_pin = pin
            attended = arb._attended(self.authority[0])
            self.key_kind = "tune" if self.protocol == "tune" else "voice"
            self.ceiling_s = (arb.tune_max_key_s if self.key_kind == "tune"
                              else arb.voice_max_key_s) if attended else arb.rig.max_key_s
            # The 5 s attended client acknowledgement belongs to the control
            # session; every lease holder/pump must still touch within 1 s.
            self.heartbeat_s = 1.0
            self.state_name = "keying"
            token = arb._key(self, flight, open=True, key_limit_s=self.ceiling_s,
                             key_kind=self.key_kind)
            self.key_index = token.card_index
            if self.key_index is None:
                raise BurstInvalidated("key did not report its card index")
            self.touch()
            self.state_name = "filling"
            return self
        except BaseException:
            self._unpin()
            if flight.key_started is not None:
                self.halt("key-up failed")
                arb._await_finish(flight)
            arb._release_when_safe(flight)
            raise

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self.halt(str(value))
            self.arbiter._await_finish(self._flight)
        elif not self._flight.done.is_set():
            self.end()

    def touch(self):
        self._touched = time.monotonic()

    @property
    def keyed_s(self):
        flight = self._flight
        return 0.0 if flight is None or flight.key_started is None else (
            time.monotonic() - flight.key_started)

    def _check(self, *, writing=False):
        flight = self._flight
        if flight is None:
            raise Refused("lease has not been entered")
        if flight.stop.is_set() or flight.done.is_set():
            raise BurstInvalidated(flight.reason or "lease released")
        if writing and flight.takeover:
            raise Refused("superseded")
        self.touch()

    def stream(self):
        self._check(writing=True)
        with self._stream_lock:
            self._check(writing=True)
            if self._raw is None:
                self._raw = self.arbiter.audio.arm_stream(
                    at=self.key_index + round(self.settle_s * CARD_RATE_HZ),
                    capacity=self.capacity)
                self._raw.idle = self.idle
        return self._proxy

    def _deadline(self):
        audio = self.arbiter.audio
        raw = self._raw
        at = raw.at if raw is not None else self.key_index + round(self.settle_s * CARD_RATE_HZ)
        queued = raw.queued if raw is not None else 0
        latency = getattr(getattr(audio, "_stream", None), "latency", 0)
        if isinstance(latency, tuple):
            latency = latency[1]
        return (time.monotonic() + max(0, at - audio.sample_now() + queued) / CARD_RATE_HZ
                + getattr(audio, "loop_lat", 0) / CARD_RATE_HZ + latency + 1)

    def _waiting(self):
        self._check()
        self.touch()
        raw = self._raw
        progress = raw.progress if raw is not None else None
        if progress != self._progress:
            self._progress, self._progress_at = progress, time.monotonic()
        self.arbiter.audio.check_callbacks()

    def complete(self, written):
        with self._completion_lock:
            self._check()
            raw = self._raw
            if written < 0 or written > (raw.written if raw is not None else 0):
                raise ValueError("completion position was not written")
            draining = self.state_name == "draining"
            if not draining:
                self.state_name = "waiting_card"
            self._progress_at = time.monotonic()
            deadline = self._deadline()
            try:
                while True:
                    self._waiting()
                    endpoint = (self.key_index + round(self.settle_s * CARD_RATE_HZ)
                                if written == 0 else raw.progress.card_end(written))
                    if endpoint is not None and self.arbiter.audio.sample_now() >= endpoint:
                        return endpoint
                    if time.monotonic() >= deadline:
                        raise BurstInvalidated("completion deadline expired")
                    time.sleep(0.002)
            except BaseException as exc:
                self.halt(str(exc))
                raise
            finally:
                if self.state_name == "waiting_card":
                    self.state_name = "filling"

    def end(self):
        with self._completion_lock:
            if self._flight.done.is_set():
                return self.arbiter._await_finish(self._flight)
            self._check()
            self.state_name = "draining"
            with self._stream_lock:
                if self._raw is not None:
                    self._raw.close()
            try:
                endpoint = self.complete(self._raw.written if self._raw is not None else 0)
                self._flight.end = endpoint
                self._flight.finish.set()
                self.arbiter._wake.set()
                self.arbiter._await_finish(self._flight)
                return endpoint
            except BaseException as exc:
                self.halt(str(exc))
                self.arbiter._await_finish(self._flight)
                raise

    def halt(self, why="stopped"):
        arb = self.arbiter
        with arb._admit:
            if (self._flight is not None and not self._flight.stop.is_set()
                    and not self._flight.done.is_set()):
                arb._revoke(self.authority[0])
                arb._halt_locked(self._flight, why)

    def _drain_takeover(self):
        try:
            self.end()
        except BaseException as exc:
            self.halt(str(exc))

    def _fault(self):
        if self._flight.stop.is_set() or self._flight.finish.is_set():
            return None
        now = time.monotonic()
        if self.ceiling_s is not None and self.keyed_s >= self.ceiling_s:
            return "ceiling"
        if now - self._touched >= self.heartbeat_s:
            return "holder heartbeat expired"
        try:
            self.arbiter.audio.check_callbacks()
        except Exception as exc:
            return str(exc)
        raw = self._raw
        if raw is not None:
            progress = raw.progress
            if progress != self._progress:
                self._progress, self._progress_at = progress, now
            if (self.state_name in ("waiting_card", "draining") and raw.queued
                    and now - self._progress_at >= 1):
                return "card progress stalled"
            if raw.starved_at is not None and self.idle == "fault":
                if self._starved_since is None:
                    self._starved_since = now
                elif now - self._starved_since >= 1:
                    return "stream starved"
            else:
                self._starved_since = None
        return None


class _LeaseStream:
    def __init__(self, lease):
        self._lease = lease

    def write(self, samples):
        lease = self._lease
        samples = np.asarray(samples, np.float32)
        with lease.arbiter._admit:
            lease._check(writing=True)
            lease.arbiter._validate(lease)
            lease._raw.write(samples)

    def write_blocking(self, samples):
        lease = self._lease
        samples = np.asarray(samples, np.float32)
        if len(samples) > lease.capacity:
            raise ValueError("write exceeds stream capacity")
        lease._check(writing=True)
        lease.state_name = "waiting_card"
        lease._progress_at = time.monotonic()
        deadline = lease._deadline()
        try:
            while lease._raw.queued + len(samples) > lease.capacity:
                lease._check(writing=True)
                lease._waiting()
                if time.monotonic() >= deadline:
                    raise BurstInvalidated("write deadline expired")
                time.sleep(0.002)
            self.write(samples)
        except BurstInvalidated as exc:
            lease.halt(str(exc))
            raise
        finally:
            if lease.state_name == "waiting_card":
                lease.state_name = "filling"

    def close(self):
        lease = self._lease
        with lease.arbiter._admit:
            lease._check(writing=True)
            lease._raw.close()

    def __getattr__(self, name):
        if name not in {"at", "capacity", "written", "queued", "emitted", "progress",
                        "end", "closed", "drained", "starved_at"}:
            raise AttributeError(name)
        self._lease._check()
        return getattr(self._lease._raw, name)
