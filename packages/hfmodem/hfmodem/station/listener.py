# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
import threading
import time
from types import SimpleNamespace
from typing import Callable, Iterable

import numpy as np

from hfmodem.besra.host.server import MAX_AUX_CALLS
from hfmodem.contact.chat_geometry import AUDIO_CENTRE_HZ, FORMS, modem_caps, placement
from hfmodem.contact.chat_heard import MonitorHeard
from hfmodem.contact.chat_state import Observation
from hfmodem.contact.vchat import BEACON_TEXT, Heard, callsign
from hfmodem.core import busy
from hfmodem.core.config import Listener as ListenerConfig
from hfmodem.core.audio import StreamLane
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Emission
from hfmodem.shrike.pactor1 import CALL_B_CHARS as PACTOR_CALL_CHARS
from hfmodem.shrike.pchat_unproto import Envelope, Parser, safe_text
from .arbiter import ERRAND, Refused, TxRequest
from .tuning import tune

MODES = ('vara', 'pactor', 'ardop')


@dataclass(frozen=True)
class Host:
    """An attached host's command and receive operations, on its owning thread.

    Receive yields ('line', text), ('data', bytes), ('fec', bytes),
    ('heard', Heard), or ('monitor', record). Retune runs work at the modem owner's boundary.
    """
    command: Callable[[str], object]
    receive: Callable[[], Iterable[tuple[str, object]]]
    retune: Callable[[Callable], object] = lambda work: work()
    retuned: Callable[[], None] = lambda: None
    write: Callable[[bytes], object] | None = None
    #: `write` for the contact that is up. A modem whose `write` also takes data
    #: ahead of a link would hand what is written as one drops to the next caller.
    reply: Callable[[bytes], object] | None = None
    drained: Callable[[], bool] = lambda: True
    clear: Callable[[], object] = lambda: None
    #: A contact is up or being set up in the modem: its identity and answering are left alone.
    engaged: Callable[[], bool] = lambda: False


@dataclass(frozen=True)
class Burst:
    """Keyed samples composed by the client, at their native sample rate."""
    samples: np.ndarray
    rate: int


@dataclass(frozen=True)
class HostSend:
    """Submit to a station modem host after listener admission.

    The host's runtime submits its frames to the station's existing arbiter.
    """
    submit: Callable[[], object]


@dataclass(frozen=True)
class SendResult:
    end: int | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class Answer:
    calls: frozenset[str]
    modes: frozenset[str]
    speaks_first: bool
    claims: Callable[[bytes], bool]

    def __post_init__(self):
        object.__setattr__(self, 'calls', frozenset(callsign(call) for call in self.calls))
        object.__setattr__(self, 'modes', frozenset(mode.lower() for mode in self.modes))
        if not self.modes <= set(MODES):
            raise ValueError('unknown answer mode')


@dataclass(eq=False, frozen=True)
class Registration:
    answer: Answer
    connected: Callable[[Incoming], None]
    poll: Callable[[], None] = lambda: None
    #: Read on every poll, per mode: while False, that modem answers no call for this client.
    answers: Callable[[str], bool] = lambda mode: True


@dataclass
class Incoming:
    mode: str
    caller: str
    called: str
    bandwidth: int | None
    host: Host = field(repr=False)
    answer: Answer | None = None
    data: bytearray = field(default_factory=bytearray, repr=False)
    closed: bool = False

    def read(self):
        data = bytes(self.data)
        self.data.clear()
        return data

    def write(self, data):
        if self.closed:
            raise ConnectionError('incoming link is closed')
        if self.host.write is None:
            raise RuntimeError('host has no data writer')
        return (self.host.reply or self.host.write)(bytes(data))


@dataclass
class _Pending:
    link: Incoming
    candidates: tuple[Registration, ...]
    deadline: float


class Listener:
    def __init__(self, station, hosts: dict[str, Host], *, warn=print,
                 clock=time.monotonic, authority=None, fence=None, vara_bandwidth=None):
        self.station, self.hosts = station, dict(hosts)
        if not self.hosts or not self.hosts.keys() <= station.lanes.keys() or not self.hosts.keys() <= set(MODES):
            raise ValueError('listener needs a live lane behind every host, and one host at least')
        self.warn, self.clock = warn, clock
        for mode in MODES:
            if mode not in self.hosts:
                warn(f'{mode}: not running; receiving {", ".join(self.hosts)} only')
        self.authority, self.fence = authority, fence
        self.vara_bandwidth = vara_bandwidth
        self.config = getattr(station.cfg, 'listener', ListenerConfig())
        self._answers = []
        self.incoming = {}
        #: Hosts whose receive failed, by mode, with the failure; they have left the listener.
        self.failed = {}
        self._pending = {}
        self._targets = {}
        self._armed_calls = {}
        #: Whether each modem was last told to answer.
        self._armed = {}
        self._unarmable = {}
        self._refused = {}
        self.channel = self.dial_hz = None
        self.heard = []
        self.caps = {}
        self._monitor = MonitorHeard()
        self._monitor_book = SimpleNamespace(heard=self.heard, client=self,
                                             say=lambda text: None, listing=lambda entry: entry.call)
        self._lock = threading.RLock()
        self._samples = np.zeros(0, np.float32)
        self._sample_end = None
        self._capture = station.audio.subscribe(StreamLane(CARD_RATE_HZ), removable=True)
        self._answer_calls()

    def drop(self, mode):
        """A host that stopped: its mode leaves the listener, whose others carry on."""
        with self._lock:
            self.hosts.pop(mode, None)
            for book in (self._armed_calls, self._armed, self._pending, self._targets, self.caps):
                book.pop(mode, None)
            link = self.incoming.pop(mode, None)
            if link is not None:
                link.closed = True

    def close(self):
        for mode in self.hosts:
            self._listening(mode, False)
        for link in self.incoming.values():
            link.closed = True
        self._pending.clear()
        self.station.audio.unsubscribe(self._capture)

    def _warnings(self, messages):
        for message in messages:
            self.warn(message)

    def _retuned(self):
        self._samples = np.zeros(0, np.float32)
        self._sample_end = None
        self._capture.flush_to(int(self.station.audio.samples))
        for host in self.hosts.values():
            host.retuned()

    def _tune(self, dial, width, *, hold=None, at_owner=False, lane='vara'):
        width = max(width, self.vara_bandwidth or 0)
        def move():
            with (hold() if hold is not None else self.station.arbiter.try_hold()) as held:
                if not held:
                    raise Refused('station is busy; retune deferred')
                tune(self.station, dial, deadline=time.monotonic() + 8,
                     bandwidth=width, say=self.warn, retuned=self._retuned,
                     lane=self.station.lanes.get(lane))
        if at_owner or 'vara' not in self.hosts:
            move()
        else:
            self.hosts['vara'].retune(move)
        self.dial_hz = dial

    def add(self, mode, host):
        """A restarted host rejoins on the current channel, its ceiling set and its calls armed."""
        with self._lock:
            self.failed.pop(mode, None)
            self.hosts[mode] = host
            if self.channel is not None:
                self._warnings(self._ceilings(self.channel, (mode,)))
            self._answer_calls()

    def enter(self, channel):
        with self._lock:
            self._tune(channel.calling_hz or channel.dial_hz, channel.slot_width_hz)
            self.channel = channel
            self.caps = {}
            warnings = self._ceilings(channel, tuple(self.hosts))
            self._warnings(warnings)
            return tuple(warnings)

    def _ceilings(self, channel, modes):
        warnings = []
        for mode, cap in modem_caps(channel, vara_bandwidth=self.vara_bandwidth).items():
            if mode not in modes:
                continue
            if mode == 'pactor' and cap == 4:
                cap = 3  # The served host's own level; robust answers and P4 calls go past it per contact.
            if cap is None:
                warnings.append(f'{mode}: no host ceiling for {cap!r} on {channel.id}; setting unchanged')
                self.caps[mode] = None
                continue
            command = (cap if mode == 'vara' else f'ARQBW {cap}' if mode == 'ardop'
                       else f'MYLEVEL {cap}')
            self.hosts[mode].command(command)
            self.caps[mode] = cap
        return warnings

    def _capture_audio(self):
        for chunk in self._capture.poll():
            if chunk.at != self._sample_end or chunk.faults:
                self._samples = np.zeros(0, np.float32)
            self._samples = np.concatenate((self._samples, chunk.samples))[-int(
                busy.POUNCE_WINDOW_S * CARD_RATE_HZ):]
            self._sample_end = chunk.at + len(chunk.samples)
        if self._sample_end != int(self.station.audio.samples):
            return np.zeros(0, np.float32)
        return self._samples

    def occupied(self, form):
        """The margin in dB by which `form`'s audio extent reads busy or unverified, or None."""
        with self._lock:
            extent = tuple(AUDIO_CENTRE_HZ + edge for edge in form.extent_hz)
            occupied, _, margin = busy.is_busy(self._capture_audio(), CARD_RATE_HZ, band=extent)
            return margin if occupied else None

    def send(self, form, channel, slot, payload: Burst | HostSend, *, override=False, admit=None):
        """`admit` runs with the transmitter in hand, just before a burst keys, and may refuse it."""
        if isinstance(form, str):
            form = FORMS[form]
        dial = (int(slot[3:]) if isinstance(slot, str) and slot.startswith('hz:') else
                (channel.calling_hz or channel.dial_hz) if slot in (None, 0)
                else dict(channel.slot_dials)[slot])
        with self._lock:
            placement_warnings = placement(channel, form, dial)
            self._warnings(placement_warnings)
            warnings = list(placement_warnings)
            if self.channel != channel:
                self.enter(channel)
            if self.dial_hz != dial:
                self._tune(dial, channel.slot_width_hz)
            extent = tuple(AUDIO_CENTRE_HZ + edge for edge in form.extent_hz)
            margin = self.occupied(form)
            if margin is not None:
                warnings.append(f'clear: {form.name} extent {extent} Hz is busy or unverified '
                                f'(margin {margin:g} dB)')
            contact = self.station.arbiter.contact_protocol
            if contact is not None and contact != form.protocol and form.protocol != 'ident':
                warnings.append(f'clear: {contact} holds the station contact')
            self._warnings(warnings[len(placement_warnings):])
            if warnings and not override:
                return SendResult(None, tuple(warnings))

            if isinstance(payload, HostSend):
                payload.submit()
                return SendResult(None, tuple(warnings))

            def ready():
                if self.station.rig.dial() != dial:
                    raise Refused('station moved before the burst keyed; retry on the new dial')
                if admit is not None:
                    admit()

            request = TxRequest(ERRAND, 0, protocol=form.protocol,
                audio=np.asarray(payload.samples), rate=payload.rate,
                emission=Emission(dial, *extent, technique=form.protocol,
                                  power_w=self.station.cfg.declared_power_w),
                authority=self.authority, control_fence=self.fence, admit=ready)
            return SendResult(self.station.arbiter.submit(request), tuple(warnings))

    def hear(self, mode, entry):
        if self.channel is None:
            return
        now, channel = self.clock(), self.channel
        observation = entry.observation
        if observation is None:
            observation = Observation(entry.observation_id, entry.revision, mode, channel.id,
                channel.profile_for(mode), self.dial_hz, 'USB dial', mode, 0, now, now,
                'beacon' if entry.beacon else 'cq', '', 'host decode', False,
                peer=entry.call, bandwidth_hz=entry.bw, channel_revision=channel.revision)
        entry = replace(entry, n=len(self.heard) + 1, at=now, band=channel.band,
                        observation=observation)
        self.heard.append(entry)
        return entry

    def receive(self, mode, kind, payload):
        self._expire()
        if mode == 'ardop' and kind == 'fec':
            return self._fec(bytes(payload))
        if kind == 'data':
            return self._data(mode, bytes(payload))
        if kind == 'heard':
            return self.hear(mode, payload)
        if kind == 'monitor' and self.channel is not None:
            # MonitorHeard also accepts a receive-only book without a chat flow.
            return self._monitor.ingest(self._monitor_book, payload, channel=self.channel.id,
                                        band=self.channel.band, dial_hz=self.dial_hz)
        if kind == 'line' and mode == 'vara' and payload.startswith('CQFRAME '):
            return self.hear(mode, Heard.parse(0, payload, None, self.clock()))
        if kind == 'line':
            return self._line(mode, payload)

    def _fec(self, payload):
        try:
            text = payload.decode('ascii').strip()
            if BEACON_TEXT.fullmatch(text):
                entry = Heard.advanced(0, text, None, self.clock())
            elif re.fullmatch(r'CQFRAME [A-Z0-9/-]+ (?:200|500|2300|2750)', text):
                entry = Heard.parse(0, text, None, self.clock())
            else:
                messages = Parser().feed(payload, self.clock(), source='ardop')
                if len(messages) != 1 or not isinstance(messages[0], Envelope):
                    return
                message = messages[0]
                if message.check_status != 'valid' or message.type not in (b'1', b'2'):
                    return
                entry = Heard.parse(0, f'CQFRAME {safe_text(message.sender)} 500', None, self.clock())
                entry.beacon = message.type == b'1'
                entry.grid = message.locator or ''
                entry.status = safe_text(message.fields[2])
            callsign(entry.call)
        except (UnicodeError, ValueError):
            return
        entry = self.hear('ardop', entry)
        if entry is not None:
            entry.observation = replace(entry.observation, actionable=True,
                                        validation='FEC decoded', evidence=payload.hex())
        return entry

    def _listening(self, mode, on):
        # A PTC answers in standby whatever LISTEN says, and LISTEN 0 stops the
        # heard text; CONType 0 is the setting that takes no calls.
        self.hosts[mode].command(f'CONTYPE {3 if on else 0}' if mode == 'pactor' else
                                 f'LISTEN {"ON" if on else "OFF"}' if mode == 'vara' else
                                 f'LISTEN {str(on).upper()}')
        self._armed[mode] = on

    def _calls(self, mode, *, answered=False):
        return sorted({call for registration in self._answers if mode in registration.answer.modes
                       and (not answered or registration.answers(mode)) for call in registration.answer.calls})

    @property
    def answered(self):
        """Every call the running modems answer for some client."""
        return sorted({call for mode in self.hosts for call in self._calls(mode, answered=True)})

    def placing(self, mode, mycall):
        """Before `mode` places a call: ARDOP and PACTOR call under their primary MYCALL."""
        with self._lock:
            if mode == 'vara' or mode not in self.hosts or self._armed_calls.get(mode, ())[:1] == (mycall,):
                return
            self._listening(mode, False)
            self.hosts[mode].command('MYCALL ' + mycall)
            self._armed_calls[mode] = (mycall,)

    def _answer_calls(self):
        for mode in self.hosts:
            self._arm(mode)

    def _arm(self, mode):
        """Tell `mode`'s modem which calls it answers now. One with a contact is told once that is over."""
        answered = self._calls(mode, answered=True)
        # With nothing answered the modem keeps its identity, for the calls we place.
        calls = answered or self._calls(mode)
        if mode == 'pactor':
            unarmable = [call for call in calls if len(call) > PACTOR_CALL_CHARS]
            calls = [call for call in calls if call not in unarmable]
            reason = f'callsigns are at most {PACTOR_CALL_CHARS} characters'
        else:
            limit = 5 if mode == 'vara' else MAX_AUX_CALLS + 1
            calls, unarmable = calls[:limit], calls[limit:]
            reason = 'at most five MYCALLs' if mode == 'vara' else f'at most {MAX_AUX_CALLS} MYAUX calls'
        if unarmable and self._unarmable.get(mode) != unarmable:
            self.warn(f'{mode}: {reason}; {", ".join(unarmable)} cannot be armed')
        self._unarmable[mode] = unarmable
        on = bool(answered and calls)
        armed = self._armed_calls.get(mode) == tuple(calls)
        if armed and self._armed.get(mode) is on or self.hosts[mode].engaged():
            return
        if not on:
            self._listening(mode, False)
        if armed or not calls:
            self._armed_calls[mode] = tuple(calls)
            if on:
                self._listening(mode, True)
            return
        if mode == 'vara':
            self.hosts[mode].command('MYCALL ' + ' '.join(calls))
        else:
            self.hosts[mode].command('MYCALL ' + calls[0])
            self.hosts[mode].command('MYAUX ' + (','.join(calls[1:]) or ','))
        if on:
            self._listening(mode, True)
        self._armed_calls[mode] = tuple(calls)

    def refresh(self):
        """Apply what the clients answer now; a modem that refuses is asked again on the next poll."""
        with self._lock:
            for mode in self.hosts:
                try:
                    self._arm(mode)
                except Exception as error:
                    if self._refused.get(mode) != str(error):
                        self.warn(f'{mode}: the modem did not take the calls to answer: {error}; asking again')
                    self._refused[mode] = str(error)
                else:
                    self._refused.pop(mode, None)

    def register(self, answer, connected, *, poll=lambda: None, answers=lambda mode: True):
        with self._lock:
            for registration in self._answers:
                calls = answer.calls & registration.answer.calls
                modes = answer.modes & registration.answer.modes
                if calls and modes:
                    self.warn(f'{", ".join(sorted(calls))} is answered by more than one client on '
                              f'{", ".join(sorted(modes))}: incoming links wait '
                              f'{self.config.answer_wait_s:g} s for caller bytes, then go to the '
                              'client that speaks first')
            registration = Registration(answer, connected, poll, answers)
            self._answers.append(registration)
            self._answer_calls()
            return registration

    def unregister(self, registration):
        with self._lock:
            self._answers.remove(registration)
            for mode, pending in list(self._pending.items()):
                pending.candidates = tuple(r for r in pending.candidates if r is not registration)
                if not pending.candidates:
                    self._unclaimed(mode)
                elif len(pending.candidates) == 1:
                    self._deliver(pending.link, pending.candidates[0])
            self._answer_calls()

    def _deliver(self, link, registration):
        self._pending.pop(link.mode, None)
        link.answer = registration.answer
        registration.connected(link)
        return link

    def _connected(self, mode, caller, called, bandwidth=None):
        previous = self.incoming.pop(mode, None)
        if previous is not None:
            previous.closed = True
        self._pending.pop(mode, None)
        candidates = tuple(r for r in self._answers
                           if mode in r.answer.modes and called.upper() in r.answer.calls)
        # A client that stopped answering while this call was being set up still gets
        # it when nobody else would: the link is up.
        candidates = tuple(r for r in candidates if r.answers(mode)) or candidates
        if not candidates:
            return
        link = Incoming(mode, caller.upper(), called.upper(), bandwidth, self.hosts[mode])
        self.incoming[mode] = link
        if len(candidates) == 1:
            return self._deliver(link, candidates[0])
        self._pending[mode] = _Pending(link, candidates, self.clock() + self.config.answer_wait_s)
        self._expire()
        return link

    def _data(self, mode, data):
        link = self.incoming.get(mode)
        if link is None or link.closed or not data:
            return
        link.data.extend(data)
        pending = self._pending.get(mode)
        if pending is not None:
            claimants = [r for r in pending.candidates if r.answer.claims(bytes(link.data))]
            if claimants:
                if len(claimants) > 1:
                    self.warn(f'{mode}: several clients claim caller bytes; using the first registered')
                return self._deliver(link, claimants[0])

    def _unclaimed(self, mode):
        self._pending.pop(mode, None)
        link = self.incoming.pop(mode, None)
        if link is not None:
            link.closed = True
            self.hosts[mode].command('DISCONNECT' if mode != 'pactor' else 'D')

    def _expire(self):
        for mode, pending in list(self._pending.items()):
            if self.clock() < pending.deadline:
                continue
            speakers = [r for r in pending.candidates if r.answer.speaks_first]
            if not pending.link.data and speakers:
                if len(speakers) > 1:
                    self.warn(f'{mode}: several speaks_first clients; using the first registered')
                self._deliver(pending.link, speakers[0])
            else:
                self._unclaimed(mode)

    def _line(self, mode, line):
        words = line.split()
        if not words:
            return
        ptc_down = mode == 'pactor' and re.match(r'\(\d+\) (?:DISCONNECTED fm|LINK FAILURE with) ', line)
        if words[0] in ('DISCONNECTED', 'CANCELPENDING') or ptc_down:
            self._targets.pop(mode, None)
            self._pending.pop(mode, None)
            link = self.incoming.pop(mode, None)
            if link is not None:
                link.closed = True
        elif mode in ('vara', 'pactor') and words[0] == 'CONNECTED' and len(words) == 4:
            return self._connected(mode, words[1], words[2], int(words[3]))
        elif mode == 'ardop':
            if words[0] == 'TARGET' and len(words) == 2:
                self._targets[mode] = words[1]
            elif words[0] == 'CONNECTED' and len(words) == 3:
                target = self._targets.pop(mode, None)
                if target is not None:
                    return self._connected(mode, words[1], target, int(words[2]))
        elif mode == 'pactor':
            match = re.fullmatch(r'\(\d+\) CONNECTED to ([A-Z0-9/-]+)(?: via ([A-Z0-9/-]+))?', line, re.I)
            if match:
                calls = self._armed_calls.get(mode) or self._calls(mode)
                called = match[2] or (calls[0] if len(calls) == 1 else None)
                if called is not None:
                    return self._connected(mode, match[1], called)
                self.warn('pactor: CONNECTED has no called call; waiting for PTC via CALL support')

    def poll(self):
        with self._lock:
            self._capture_audio()
            for mode, host in tuple(self.hosts.items()):
                try:
                    events = list(host.receive())
                except Exception as error:
                    # Whichever session polled, the failure is this host's alone.
                    self.failed[mode] = error
                    self.drop(mode)
                    continue
                for kind, payload in events:
                    self.receive(mode, kind, payload)
                    for registration in tuple(self._answers):
                        registration.poll()
            self.refresh()
            self._expire()
            for registration in tuple(self._answers):
                registration.poll()
