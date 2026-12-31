# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import re
import threading
import time
from types import SimpleNamespace
from typing import Callable, Iterable

import numpy as np

from hfmodem.besra.host.server import MAX_AUX_CALLS
from hfmodem.contact.chat_channels import MODES
from hfmodem.contact.chat_geometry import AUDIO_CENTRE_HZ, FORMS, audio_span, modem_caps, placement
from hfmodem.contact.chat_heard import MonitorHeard, fec_heard
from hfmodem.contact.chat_state import Observation
from hfmodem.contact.vchat import Heard, base_call, vara_answer_limit, vara_width
from hfmodem.core import busy
from hfmodem.core.config import Listener as ListenerConfig
from hfmodem.core.audio import StreamLane
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Emission
from hfmodem.core.session_transcript import one_line
from hfmodem.shrike.pactor1 import CALL_B_CHARS as PACTOR_CALL_CHARS
from .arbiter import ERRAND, MissedIndex, Refused, TxRequest
from .tuning import tune

#: Modes whose host speaks VARA's commands.
VARA_HOSTS = tuple(m for m, c in MODES.items() if c.vara_host)
#: Modes that carry AX.25, whose calls go out under the primary MYCALL.
PACKET = tuple(m for m, c in MODES.items() if c.packet)
#: How long a caller of the plain call has to speak before the station does. A
#: caller seen to hold the turn with nothing to send is greeted at once; these
#: cover the one who is not, and the longest frame one can be in the middle of.
ANSWER_WAIT_S = {m: c.wait_s for m, c in MODES.items()}
#: How much longer than the others a mode's link may be quiet: a JS8 answer is minutes away.
PATIENCE = {'js8': 4}
#: Modes that carry typed characters alone, so no mail.
TYPED = tuple(m for m, c in MODES.items() if c.typed)
#: How long a repeated packet beacon is taken for a digipeater's copy of the first.
BEACON_COPY_S = 60.
_LINE_MAX = 512
_LINE = re.compile(rb'([^\r\n]*)[\r\n]')
_MAIL_LINE = re.compile(rb'\s*(?:\[[^][]*-[^][-]*B2[^][-]*\]|;FW:.*)\s*', re.I)
#: What a mail program may send ahead of its SID, or a person may not mean as text.
_MAIL_TALK = re.compile(rb'\s*(?:[;\[*].*|F[FQ]\s*|F[ABCD] [A-Z]{1,2} \S+ \d.*)?')


def _utc():
    return datetime.now(timezone.utc).isoformat()


def chat_record(data):
    """Whether `data` opens with a whole counted chat record."""
    match = re.match(rb'\s*([0-9]{1,9}) (.*)', data, re.S)
    if match is None:
        return False
    size = int(match[1])
    if not 0 < size <= 1_000_000 or len(match[2]) < size:
        return False
    record = match[2][:size]
    return record.endswith(b'~#') or re.search(rb'<[A-Z][A-Z0-9]*(?:[:+-][^<>]*)?>', record) is not None


def _record_arriving(data):
    match = re.match(rb'\s*([0-9]{1,9}) (.*)', data, re.S)
    return match is not None and len(match[2]) < int(match[1])


def evidence(data, *, late=False):
    """What a caller's first bytes ask for: 'chat', 'mail', 'text', 'blank' for an
    empty line, or None while they could still be more than one thing. `late` takes
    a line for what it says rather than wait out the record it may be opening."""
    if chat_record(data):
        return 'chat'
    lines = _LINE.findall(data)
    if any(_MAIL_LINE.fullmatch(line) for line in lines):
        return 'mail'
    if _record_arriving(data) and not late:
        return None
    # A mail program may put comments ahead of its SID.
    if any(line.strip() and (late or not line.lstrip().startswith(b';')) for line in lines):
        return 'text'
    return 'blank' if lines and not data.strip() else None


@dataclass(frozen=True)
class Host:
    """An attached host's command and receive operations, on its owning thread.

    Receive yields ('line', text), ('data', bytes), ('fec', bytes),
    ('heard', Heard or its fields), ('ui', (call, digipeaters, text)), ('monitor', record), or ('idle', None) when a linked peer
    holds the turn with nothing to send. Retune runs work at the modem owner's boundary.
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
    #: How many more bytes `write` will take now; every host's queue is bounded.
    room: Callable[[], int] = lambda: 65536
    #: Take back what the peer has not been sent, whichever end holds the turn or has asked for it.
    clear: Callable[[], object] = lambda: None
    #: Whether a frame from the peer is arriving now, where the modem can say.
    receiving: Callable[[], bool] = lambda: False
    #: Whether the modem hears other stations in contact, which the busy check can miss.
    others_on: Callable[[], bool] = lambda: False
    #: A contact is up or being set up in the modem: its identity and answering are left alone.
    engaged: Callable[[], bool] = lambda: False
    #: Payload counts for the screen. Neither reader may wait for the modem.
    confirmed: Callable[[], int | None] = lambda: None
    in_flight: Callable[[], int] = lambda: 0
    ahead: Callable[[], int] = lambda: 0
    routed: Callable[[str], None] = lambda service: None
    #: Original bytes accepted less discards (including host queues), and peer-confirmed.
    payload_counts: Callable[[], tuple[int, int]] | None = None
    #: A separate mail stream for the introduction to a silent caller.
    mail_banner: Callable[[bytes], None] | None = None
    collective: Callable | None = None


@dataclass(frozen=True)
class Burst:
    """Keyed samples composed by the client, at their native sample rate."""
    samples: np.ndarray
    rate: int
    #: What it is, for the display of bursts.
    what: str = ''
    at: int | None = None
    identifies: bool = False
    settle_s: float = 0.


@dataclass(frozen=True)
class HostSend:
    """Submit to a station modem host after listener admission.

    The host's runtime submits its frames to the station's existing arbiter.
    """
    submit: Callable[[], object]
    #: What it does, for the operator: `calling`, or `sending`.
    doing: str = 'sending'
    #: The sender waits for a clear channel and says so itself.
    waits: bool = False


@dataclass(frozen=True)
class SendResult:
    end: int | None
    warnings: tuple[str, ...]
    #: What holds the channel, where that alone kept it from being sent.
    busy: str | None = None


@dataclass(eq=False, frozen=True)
class Service:
    """One of the station's services, by the name `[listener.services]` gives it.

    `connected` takes a link and `released` gives it up, still up, to another
    service. `sensed` says whether a caller who did not ask by SSID may be brought
    here, and `introduce` is this service's part of the greeting to one who is silent.
    `opened` recognises first bytes that only this service's callers send, or is
    None while there are too few of them to tell.
    """
    name: str
    connected: Callable[[Incoming], None]
    released: Callable[[Incoming], None] = lambda link: None
    poll: Callable[[], None] = lambda: None
    sensed: Callable[[], bool] = lambda: True
    introduce: Callable[[Incoming], bytes] = lambda link: b''
    opened: Callable[[bytes], bool | None] = lambda data: False
    #: Read on every poll, per mode: while False, that modem answers no call for this client.
    answers: Callable[[str], bool] = lambda mode: True
    accepts_call: Callable[[str], bool] = lambda call: True
    busy: Callable[[], bool] = lambda: False


@dataclass
class Incoming:
    mode: str
    caller: str
    called: str
    bandwidth: int | None
    host: Host = field(repr=False)
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    #: The service that has the link; None while the station works out which.
    service: str | None = None
    #: The caller did not ask for a service by SSID.
    sensed: bool = False
    #: The station has spoken first, with every service's introduction.
    greeted: bool = False
    data: bytearray = field(default_factory=bytearray, repr=False)
    closed: bool = False
    #: When a silent caller is greeted.
    deadline: float = 0.
    #: The line still arriving, kept to know a request for another service by.
    line: bytes = field(default=b'', repr=False)
    #: The caller's first bytes, until they are known to open no service's own protocol.
    head: bytes | None = field(default=None, repr=False)
    #: When the link last carried anything, either way.
    active: float = 0.
    #: The end of what the caller has sent, for a display.
    tail: bytes = field(default=b'', repr=False)
    #: This contact as the station's log has it.
    record: dict = field(default_factory=dict, repr=False)
    #: Bytes the modem last reported it still holds for the peer.
    queued: int = 0
    #: The modem's count of acknowledged bytes when the link came up, where it has one.
    confirmed_at_start: int | None = None
    #: Bytes every service has given this link.
    written: int = 0
    up_at: float = 0.

    @property
    def sending(self):
        return self.queued > 0 or not self.host.drained()

    def read(self):
        data = bytes(self.data)
        self.data.clear()
        return data

    def write(self, data):
        if self.closed:
            raise ConnectionError('incoming link is closed')
        if self.host.write is None:
            raise RuntimeError('host has no data writer')
        self.active = self.clock()
        self.written += len(data)
        return (self.host.reply or self.host.write)(bytes(data))


def mounted_lane(name):
    carrier = MODES.get(name)
    return carrier.lane if carrier and carrier.mount else None


class Listener:
    def __init__(self, station, hosts: dict[str, Host], *, mycall, warn=print,
                 clock=time.monotonic, authority=None, fence=None, vara_bandwidth=None,
                 log=lambda contact: None, starting=()):
        self.station, self.hosts = station, dict(hosts)
        if not self.hosts or not self.hosts.keys() <= station.lanes.keys() or not self.hosts.keys() <= MODES.keys():
            raise ValueError('listener needs a live lane behind every host, and one host at least')
        self.warn, self.clock = warn, clock
        for mode in MODES:
            if mode in station.lanes and mode not in self.hosts and mode not in starting:
                warn(f'{mode}: not running; receiving {", ".join(self.hosts)} only')
        self.authority, self.fence = authority, fence
        self.vara_bandwidth = vara_bandwidth
        self._vara_call = self.vara_call_width = self.vara_answer_max = None
        self.config = getattr(station.cfg, 'listener', ListenerConfig())
        self.mycall = base_call(mycall)
        #: The one place a caller is routed: each call answered, and its service.
        self.table = {self.mycall: 'sense', **{f'{self.mycall}-{ssid}': service
                                               for ssid, service in self.config.services.items()}}
        self.services = {}
        #: Told of each contact as it begins, changes service and ends; `contacts` counts them.
        self.log, self.contacts = log, 0
        self.incoming = {}
        #: Hosts whose receive failed, by mode, with the failure; they have left the listener.
        self.failed = {}
        #: Modes the operator has stopped answering in; they still receive.
        self.off = set()
        self.suspended = self.away = False
        self.expected = None
        self.pending = set()
        self.mail_lock = None
        self._targets = {}
        self._armed_calls = {}
        #: Whether each modem was last told to answer.
        self._armed = {}
        self._unarmable = {}
        self._refused = {}
        self._too_wide = set()
        self.channel = self.dial_hz = None
        #: When the dial came to rest there, in Unix time.
        self.dialled_at = 0.0
        self.heard = []
        self.caps = {}
        self._monitor = MonitorHeard()
        self.broadcast = None
        self._monitor_book = SimpleNamespace(heard=self.heard, client=self,
                                             say=lambda text: None, listing=lambda entry: entry.call)
        #: When each unconnected packet frame was last heard, by call and text.
        self._beacons = {}
        self._lock = threading.RLock()
        self._samples = np.zeros(0, np.float32)
        self._sample_end = None
        self._capture = station.audio.subscribe(StreamLane(CARD_RATE_HZ), removable=True)
        self._answer_calls()

    def drop(self, mode):
        """A host that stopped: its mode leaves the listener, whose others carry on."""
        with self._lock:
            self.hosts.pop(mode, None)
            self.pending.discard(mode)
            for book in (self._armed_calls, self._armed, self._targets, self.caps):
                book.pop(mode, None)
            self._ended(mode, 'the modem stopped')

    def close(self):
        for mode in self.hosts:
            self._listening(mode, False)
        for mode in tuple(self.incoming):
            self._ended(mode, 'the station stopped answering')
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

    def _tune(self, dial, width, *, hold=None, at_owner=False, lane='vara', entering=False):
        width = max(width, self.vara_bandwidth or 0)
        def move():
            with (hold() if hold is not None else self.station.arbiter.try_hold()) as held:
                if not held:
                    raise Refused('station is busy; retune deferred')
                self.verified, self.passband_hz = False, None
                readback = tune(self.station, dial, deadline=time.monotonic() + 8,
                                bandwidth=width, say=self.warn, retuned=self._retuned,
                                lane=self.station.lanes.get(lane),
                                report_filter=lambda width: setattr(self, 'passband_hz', width))
                self.verified = bool(readback and readback['verified'])
        if at_owner or 'vara' not in self.hosts:
            move()
        else:
            self.hosts['vara'].retune(move)
        self.dial_hz, self.dialled_at = dial, time.time()
        if not entering and not at_owner and 'vara' in self.hosts and self._vara_call is not None:
            self.set_vara_width(self._vara_call, retune=True)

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
            self._tune(channel.calling_hz or channel.dial_hz, channel.slot_width_hz, entering=True)
            self.channel = channel
            self.caps = {}
            warnings = self._ceilings(channel, tuple(self.hosts))
            if self.config.answer_bw is not None:
                self._answer_calls()
            self._warnings(warnings)
            return tuple(warnings)

    def _ceilings(self, channel, modes):
        warnings = []
        ardop = getattr(self.station.cfg, 'protocols', {}).get('ardop')
        limit = getattr(ardop, 'arqbw', '') or '2000MAX'
        caps = modem_caps(channel, vara_bandwidth=self.vara_bandwidth,
                          answer_bw=self.config.answer_bw, protocols=getattr(self.station.cfg, 'protocols', {}),
                          ardop_bandwidth=int(limit.removesuffix('MAX').removesuffix('FORCED')))
        for mode, cap in caps.items():
            if mode not in modes:
                continue
            if MODES[mode].split_width:
                self.set_vara_width(int((cap or 'BW500')[2:]), warnings.append)
                self.caps[mode] = f'BW{self.vara_call_width}'
                continue
            if cap is None and self.config.answer_bw is not None:
                if mode not in self._too_wide:
                    self._too_wide.add(mode)
                    warnings.append(f'{MODES[mode].name} cannot fit on {channel.id}. It will not answer.')
                self.caps[mode] = None
                continue
            self._too_wide.discard(mode)
            if MODES[mode].fixed_width:
                self.caps[mode] = cap       # the one width there is; no host ceiling to set
                continue
            if cap is None:
                warnings.append(f'{mode}: no host ceiling for {cap!r} on {channel.id}; setting unchanged')
                self.caps[mode] = None
                continue
            command = MODES[mode].cap_command.format(cap)
            self.hosts[mode].command(command)
            self.caps[mode] = cap
        return warnings

    def set_vara_width(self, call, warn=None, *, retune=False):
        limit = vara_answer_limit(self.station.cfg, self.dial_hz)
        if retune and limit == self.vara_answer_max:
            return
        self.vara_call_width = vara_width(self.hosts['vara'].command, call, limit, warn or self.warn,
                                          cfg=self.station.cfg)
        self._vara_call, self.vara_answer_max = call, limit

    def _capture_audio(self):
        for chunk in self._capture.poll():
            gap = chunk.at != self._sample_end or chunk.faults
            if (host := self.hosts.get('sitor')) and host.collective:
                host.collective(chunk.at, chunk.samples, gap)
            if gap:
                self._samples = np.zeros(0, np.float32)
            self._samples = np.concatenate((self._samples, chunk.samples))[-int(
                busy.POUNCE_WINDOW_S * CARD_RATE_HZ):]
            self._sample_end = chunk.at + len(chunk.samples)
        if self._sample_end != int(self.station.audio.samples):
            return np.zeros(0, np.float32)
        return self._samples

    def occupied(self, form):
        """The margin in dB by which `form`'s audio extent reads busy or unmeasured, or None."""
        return self._busy(form)[0]

    def _busy(self, form):
        """`occupied`, what was measured in words, and what holds the channel."""
        with self._lock:
            extent, samples = tuple(AUDIO_CENTRE_HZ + edge for edge in form.extent_hz), self._capture_audio()
            occupied, _, margin = busy.is_busy(samples, CARD_RATE_HZ, band=extent)
            span = audio_span(form)
            if any(host.others_on() for host in self.hosts.values()):
                return max(margin, 0.), 'other stations are in contact here', 'other stations are in contact here'
            if not occupied:
                return None, '', None
            if margin:
                return (margin, f'heard something on {span}, {margin:.0f} dB over the busy level',
                        f'a signal at {span}')
            if len(samples) < busy.MIN_LIVE_S * CARD_RATE_HZ:
                return margin, f"haven't listened on {span} long enough yet", 'not listened to long enough yet'
            return margin, f'the receiver is silent, so {span} was not measured', 'the receiver is silent'

    def send(self, form, channel, slot, payload: Burst | HostSend, *, override=False, admit=None):
        """`admit` runs with the transmitter in hand, just before a burst keys, and may refuse it."""
        if isinstance(form, str):
            form = FORMS[form]
        dial = (int(slot[3:]) if isinstance(slot, str) and slot.startswith('hz:') else
                (channel.calling_hz or channel.dial_hz) if slot in (None, 0)
                else dict(channel.slot_dials)[slot])
        with self._lock:
            if form.protocol == 'ident' and (self.channel != channel or self.dial_hz != dial):
                raise Refused('station moved before identification')
            doing = payload.doing if isinstance(payload, HostSend) else 'sending'
            then = f'{doing} anyway' if override else 'not sent'
            placement_warnings = [f'{warning}; {then}' for warning in placement(channel, form, dial)]
            self._warnings(placement_warnings)
            warnings = list(placement_warnings)
            if self.channel != channel:
                self.enter(channel)
            if self.dial_hz != dial:
                self._tune(dial, channel.slot_width_hz)
            extent = tuple(AUDIO_CENTRE_HZ + edge for edge in form.extent_hz)
            margin, measured, holder = self._busy(form)
            if margin is not None:
                warnings.append(f'{measured}; {then}')
            contact = self.station.arbiter.contact_protocol
            if contact is not None and contact != form.protocol and form.protocol != 'ident':
                warnings.append(f'the station is in a contact in {contact.upper()}; {then}')
            if warnings and not override:
                held = holder if margin is not None and len(warnings) == 1 else None
                if held is None or not (isinstance(payload, HostSend) and payload.waits):
                    self._warnings(warnings[len(placement_warnings):])
                return SendResult(None, tuple(warnings), held)
            self._warnings(warnings[len(placement_warnings):])

            if isinstance(payload, HostSend):
                payload.submit()
                return SendResult(None, tuple(warnings))

            def ready():
                if self.station.rig.dial() != dial:
                    raise Refused('station moved before the burst keyed; retry on the new dial')
                if admit is not None:
                    admit()

            ptt = None
            if form.protocol == 'js8' and payload.at is not None:
                due = time.time() + (payload.at - self.station.audio.sample_now()) / CARD_RATE_HZ

                def ptt(on):
                    if on:
                        self.station.slot_key(payload.at, due)

            request = TxRequest(ERRAND, 0, protocol=form.protocol, connectionless=True,
                audio=np.asarray(payload.samples), rate=payload.rate, at=payload.at,
                identifies=payload.identifies, settle_s=payload.settle_s,
                on_ptt=ptt,
                emission=Emission(dial, *extent, technique=form.protocol,
                                  power_w=self.station.cfg.declared_power_w),
                authority=self.authority, control_fence=self.fence, admit=ready,
                about=dict(packet_kind=payload.what) if payload.what else None)
            try:
                return SendResult(self.station.arbiter.submit(request), tuple(warnings))
            except MissedIndex as exc:
                if form.protocol != 'js8':
                    raise
                raise MissedIndex(f"JS8 computer too late by {1000 * exc.shortfall / CARD_RATE_HZ:.0f} ms",
                                  exc.shortfall) from exc

    def hear(self, mode, entry):
        if self.channel is None:
            return
        now, channel = self.clock(), self.channel
        observation, slot = entry.observation, entry.slot
        if observation is None:
            slot, dial = channel.listens(slot, self.dial_hz)
            observation = Observation(entry.observation_id, entry.revision, mode, channel.id,
                channel.profile_for(mode), dial, 'USB dial', mode, 0, now, now,
                'beacon' if entry.beacon else 'cq', '', 'host decode', False,
                peer=entry.call, bandwidth_hz=entry.bw, channel_revision=channel.revision)
        entry = replace(entry, n=len(self.heard) + 1, at=now, band=channel.band, slot=slot,
                        observation=observation)
        self.heard.append(entry)
        return entry

    def receive(self, mode, kind, payload):
        if kind == 'data':
            return self._data(mode, bytes(payload))
        self._expire()
        if kind == 'fec' and MODES[mode].heard:
            return self._fec(mode, bytes(payload))
        if kind == 'idle':
            return self._idle(mode)
        if kind == 'beacon':
            entry = self.hear(mode, Heard(0, **payload))
            if entry is not None:
                entry.observation = replace(entry.observation, actionable=True, validation='frame decoded')
            return entry
        if kind == 'heard':
            return self.hear(mode, payload if isinstance(payload, Heard) else Heard(0, **payload))
        if kind == 'ui':
            return self._unproto(mode, *payload)
        if kind == 'monitor' and self.channel is not None:
            # MonitorHeard also accepts a receive-only book without a chat flow.
            return self._monitor.ingest(self._monitor_book, payload, channel=self.channel.id,
                                        band=self.channel.band, dial_hz=self.dial_hz)
        if kind == 'line' and mode in VARA_HOSTS and payload.startswith('CQFRAME '):
            return self.hear(mode, Heard.parse(0, payload, None, self.clock()))
        if kind == 'line':
            return self._line(mode, payload)

    def _fec(self, mode, payload):
        entry = fec_heard(payload, self.clock(), source=mode)
        if not isinstance(entry, Heard):
            if entry is not None and self.broadcast:
                self.broadcast(mode, entry)
            return
        entry = self.hear(mode, entry)
        if entry is not None:
            entry.observation = replace(entry.observation, actionable=True,
                                        validation='FEC decoded', evidence=payload.hex())
        return entry

    def _unproto(self, mode, call, via, text):
        """An unconnected packet frame. A digipeater's copy within the minute is not another beacon."""
        now = self.clock()
        self._beacons = {key: at for key, at in self._beacons.items() if now - at < BEACON_COPY_S}
        copy = (call, text) in self._beacons
        self._beacons[call, text] = now
        if copy:
            return None
        entry = self.hear(mode, Heard(0, call, None, 500, None, now, beacon=True, via=via))
        if entry is not None:
            entry.observation = replace(entry.observation, actionable=True, validation='CRC good',
                                        form=(f'via {via}: ' if via else '') + text, evidence=text)
        return entry

    def _listening(self, mode, on):
        # A PTC answers in standby whatever LISTEN says, and LISTEN 0 stops the
        # heard text; CONType 0 is the setting that takes no calls.
        self.hosts[mode].command(f'CONTYPE {3 if on else 0}' if MODES[mode].levels else
                                 'LISTEN CQ' if mode == 'ohf2800' and on else
                                 f'LISTEN {"ON" if on else "OFF"}' if mode in VARA_HOSTS else
                                 f'LISTEN {str(on).upper()}')
        self._armed[mode] = on

    @property
    def calls(self):
        """The calls whose service is running, the plain one first."""
        return [call for call, service in self.table.items()
                if (service in self.services and self.services[service].accepts_call(call)
                    or service == 'sense' and self.services)]

    def _calls(self, mode):
        """The calls `mode` answers now. A caller to the plain one is the operator's, wherever a chat runs."""
        if mode in self.off or (MODES[mode].mount or self.config.answer_bw is not None) and not self.caps.get(mode):
            return []
        taking = {name for name, service in self.services.items() if service.answers(mode)}
        return [call for call in self.calls
                if ('chat' in taking or 'chat' not in self.services and taking
                    if self.table[call] == 'sense' else self.table[call] in taking)]

    @property
    def answered(self):
        """Every call the running modems answer now."""
        taken = {call for mode in self.hosts for call in self._calls(mode)}
        return [call for call in self.calls if call in taken]

    def placing(self, mode, mycall):
        """Before `mode` places a call: ARDOP, PACTOR and packet call under their primary MYCALL."""
        with self._lock:
            if (mode in VARA_HOSTS and mode not in PACKET or mode not in self.hosts
                    or self._armed_calls.get(mode, ())[:1] == (mycall,)):
                return
            self._listening(mode, False)
            self.hosts[mode].command('MYCALL ' + mycall)
            self._armed_calls[mode] = (mycall,)

    def answer(self, on, *modes):
        """Answer callers in `modes`, or in every one, or stop. A contact already up goes on."""
        with self._lock:
            modes = modes or tuple(MODES)
            self.off = self.off.difference(modes) if on else self.off.union(modes)
            self.refresh()

    def answering(self):
        """Each mode's part in the station now, for a display on any thread."""
        contact, state = self.station.arbiter.contact_protocol, {}
        for mode in dict.fromkeys((*MODES, *self.hosts, *self.failed)):
            link = self.incoming.get(mode)
            state[mode] = dict(
                state='contact' if link is not None or contact == mode else 'failed' if mode in self.failed else
                      'stopped' if mode not in self.hosts else 'off' if not self._calls(mode) else
                      'resting' if contact is not None else 'listening',
                calls=list(self._armed_calls.get(mode, ())) if self._armed.get(mode) else [])
            if mode in self.failed:
                state[mode]['reason'] = str(self.failed[mode])
            if link is not None:
                state[mode].update(caller=link.caller, called=link.called, service=link.service,
                                   last='' if link.service == 'radiopost' else link.tail.decode('utf-8', 'replace'))
        return state

    def _answer_calls(self):
        for mode in self.hosts:
            self._arm(mode)

    def _arm(self, mode):
        """Tell `mode`'s modem which calls it answers now. One with a contact is told once that is over."""
        if self.suspended:
            return
        answered = self._calls(mode)
        # With nothing answered the modem keeps its identity, for the calls we place.
        calls = answered or ([self.mycall] if self.services else [])
        if MODES[mode].levels or mode == 'sabir':
            limit = PACTOR_CALL_CHARS
            if mode == 'sabir':
                from ..sabir.arq.wire import STATION_BYTES
                limit = STATION_BYTES
            unarmable = [call for call in calls if len(call) > limit]
            calls = [call for call in calls if call not in unarmable]
            reason = f'callsigns are at most {limit} characters'
        elif mode in TYPED:
            calls, unarmable, reason = calls[:1], calls[1:], 'one callsign, without an SSID'
        else:
            limit = 5 if mode in VARA_HOSTS else MAX_AUX_CALLS + 1
            calls, unarmable = calls[:limit], calls[limit:]
            reason = 'at most five MYCALLs' if mode in VARA_HOSTS else f'at most {MAX_AUX_CALLS} MYAUX calls'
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
        if mode in VARA_HOSTS or MODES[mode].mount:
            self.hosts[mode].command('MYCALL ' + ' '.join(calls))
        else:
            self.hosts[mode].command('MYCALL ' + calls[0])
            self.hosts[mode].command('MYAUX ' + (','.join(calls[1:]) or ','))
        if on:
            self._listening(mode, True)
        self._armed_calls[mode] = tuple(calls)

    def suspend(self, busy):
        """Give a scheduled scan the dial only after draining calls across LISTEN OFF."""
        def occupied():
            return (self.incoming or self.pending or busy() or any(s.busy() for s in self.services.values())
                    or self.station.arbiter.contact_protocol
                    or any(host.engaged() or host.receiving() or not host.drained()
                           or self.station.lanes[mode].active or self.station.lanes[mode].hearing
                           for mode, host in self.hosts.items()))

        with self._lock:
            self.poll()
            if occupied():
                return False
            self.suspended = True
            try:
                for mode in self.hosts:
                    if self._armed.get(mode):
                        self._listening(mode, False)
                self.poll()
                if not occupied():
                    arbiter = self.station.arbiter
                    lease = arbiter.acquire_scan_hold('ale', eligible=lambda: not any(
                        self.station.lanes[m].hearing for m in self.hosts))
                    if lease is not None:
                        try:
                            for mode in self.hosts:
                                arbiter.park(mode)
                        finally:
                            arbiter.release_scan_hold(lease)
                        self.away = True
                        return True
            except BaseException:
                self.resume()
                raise
            self.resume()
            return False

    def resume(self):
        with self._lock:
            if self.away:
                for mode in self.hosts:
                    self.station.arbiter.unpark(mode)
            self.suspended = self.away = False
            self.refresh()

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

    def register(self, service):
        with self._lock:
            if service.name in self.services:
                raise ValueError(f'{service.name} is already answering')
            self.services[service.name] = service
            self._answer_calls()
            return service

    def unregister(self, service):
        with self._lock:
            del self.services[service.name]
            self._answer_calls()

    def _place(self, wanted):
        """The running service for `wanted`: 'chat', 'mail', or 'text', which is
        anything else a caller types and belongs to the BBS, or to the operator."""
        names = {'text': ('bbs', 'chat', 'mail')}.get(wanted, (wanted, 'bbs', 'chat', 'mail'))
        return next((name for name in names if name in self.services and self.services[name].sensed()), None)

    def route(self, link, name):
        """Hand `link`, with whatever it has not read, to the service `name`."""
        if name is None:
            return link
        if (previous := self.services.get(link.service)) is not None:
            self.warn(f'{link.mode}: {one_line(link.caller)} goes from {link.service} to {name}')
            previous.released(link)
        link.service, link.line = name, b''
        link.record['service'] = name
        link.host.routed(name)
        self.log({**link.record, 'ended_utc': None, 'line': None})
        self.services[name].connected(link)
        self._reconsider(link, bytes(link.data))
        return link

    def accepted_width(self, mode, bandwidth):
        if not (MODES[mode].split_width or MODES[mode].levels) and (width := getattr(self.station, 'rx_width', None)):
            width.connected(mode, bandwidth)

    def _connected(self, mode, caller, called, bandwidth=None):
        self._ended(mode, 'another call was answered')
        called = called.upper()
        name = self.table.get(called)
        if called not in self.calls:
            return
        now = self.clock()
        link = Incoming(mode, caller.upper(), called, bandwidth, self.hosts[mode], sensed=name == 'sense',
                        active=now, up_at=now, clock=self.clock, head=b'' if name == 'sense' else None)
        try:
            link.confirmed_at_start = link.host.confirmed()
        except Exception:
            pass  # A missing reading leaves this link without byte confirmations.
        self.incoming[mode] = link
        self.accepted_width(mode, bandwidth)
        self.contacts += 1
        link.record = dict(n=self.contacts, protocol=mode, peer=link.caller, called=called, how='incoming',
                           service=None, dial_hz=self.dial_hz, bandwidth_hz=bandwidth, started_utc=_utc())
        self.log({**link.record, 'ended_utc': None, 'line': None})
        if not link.sensed:
            return self.route(link, name)
        offered = [service for service in self.services.values() if service.sensed()]
        if self.on_calling_frequency and 'chat' in self.services and self.services['chat'].sensed():
            # Chat callers wait here for a chat tag, which has to come first.
            return self.route(link, 'chat')
        if len(offered) < 2:
            return self.route(link, offered[0].name if offered else next(iter(self.services)))
        wait = self.config.answer_wait_s
        link.deadline = self.clock() + (ANSWER_WAIT_S.get(mode, 30.) if wait is None else wait)
        self.warn(f'{mode}: {one_line(link.caller)} called {called}; listening for what they want')
        self._expire()
        return link

    def _ended(self, mode, line):
        if not MODES[mode].split_width and (width := getattr(self.station, 'rx_width', None)):
            width.restore(mode)
        link = self.incoming.pop(mode, None)
        if link is not None:
            link.closed = True
            self.log({**link.record, 'ended_utc': _utc(), 'line': line})

    @property
    def on_calling_frequency(self):
        return self.channel is not None and self.channel.is_calling(self.dial_hz)

    def _data(self, mode, data):
        link = self.incoming.get(mode)
        if link is None or link.closed or not data:
            return
        link.tail = (link.tail + data)[-_LINE_MAX:]
        link.active = self.clock()
        if link.head is not None:
            # Chat on a calling frequency, or a greeting, may already have the link.
            data = link.head = link.head + data
            opened = {service.name: service.opened(data) for service in self.services.values()}
            if (name := next((name for name, sure in opened.items() if sure), None)) is not None:
                link.head = None
                link.data[:] = data
                return self.route(link, name)
            if None in opened.values():
                return link
            link.head = None
        link.data.extend(data)
        if link.service is not None:
            return self._reconsider(link, data)
        wait = self.config.answer_wait_s
        link.deadline = max(link.deadline, self.clock() + (ANSWER_WAIT_S.get(mode, 30.) if wait is None else wait))
        wanted = evidence(bytes(link.data))
        if wanted == 'blank':
            link.data.clear()
            self._greet(link)
        elif wanted is not None:
            self.route(link, self._place(wanted))
        return link

    def end(self, mode):
        """Close the link on `mode` once what is queued for it has gone."""
        self.hosts[mode].command('D' if MODES[mode].levels else 'DISCONNECT')

    def _reconsider(self, link, data):
        """Move a link whose caller asks for another service than the one that has it.

        A mail program's opening lines go to mail from anywhere, and plain text
        leaves mail until the caller's own opening lines have come."""
        if link.line is None:
            return
        text, start = link.line + data, 0
        lines = []
        for match in _LINE.finditer(text):
            lines.append((match.start(), match[1]))
            start = match.end()
        link.line = text[start:][-_LINE_MAX:]
        mail = next((at for at, line in lines if _MAIL_LINE.fullmatch(line)), None)
        if link.service == 'mail':
            if mail is not None:
                link.line = None            # what follows is the exchange, some of it binary
            elif (at := next((at for at, line in lines if not _MAIL_TALK.fullmatch(line)), None)) is not None:
                if (name := self._place('text')) != 'mail':
                    self._reroute(link, name, text[at:])
        elif mail is not None and 'mail' in self.services:
            self._reroute(link, 'mail', text[mail:])

    def _reroute(self, link, name, data):
        link.data[:] = data
        self.route(link, name)

    def _idle(self, mode):
        link = self.incoming.get(mode)
        if link is not None and link.service is None and not link.data and not link.head:
            self._greet(link)

    def _greet(self, link):
        """Speak first, for every service at once, and leave the link with the one
        that takes plain text; what the caller answers may still move it."""
        name = self._place('text')
        words = b''.join(service.introduce(link) for service in self.services.values() if service.sensed())
        ask = 'BBS. Type H for help.' if name == 'bbs' else 'chat. Type a line.'
        link.greeted = True
        end = '\n' if link.host.mail_banner else '\r'
        link.write(words + f'{self.mycall} {ask}{end}{self.mycall}>{end}'.encode('ascii'))
        self.route(link, name)

    def _expire(self):
        for link in list(self.incoming.values()):
            idle_s = self.config.idle_s * PATIENCE.get(link.mode, 1)
            if idle_s and self.clock() - link.active >= idle_s:
                self.warn(f'{link.mode}: {one_line(link.caller)} and the station have sent nothing for '
                          f'{idle_s / 60:g} minutes; ending the link')
                link.active = self.clock()
                self.end(link.mode)
            if link.service is not None or link.head or self.clock() < link.deadline or link.host.receiving():
                continue
            wanted = evidence(bytes(link.data), late=True)
            if wanted in (None, 'blank'):
                self._greet(link)
            else:
                self.route(link, self._place(wanted))

    def _line(self, mode, line):
        words = line.split()
        if not words:
            return
        if words[0] == 'PENDING':
            self.pending.add(mode)
        elif words[0] in ('CANCELPENDING', 'DISCONNECTED', 'CONNECTED'):
            self.pending.discard(mode)
        if words[0] == 'BUFFER' and mode in self.incoming:
            # A long over drains for minutes with nothing else to show for it.
            self.incoming[mode].active = self.clock()
            if len(words) == 2 and words[1].isdigit():
                self.incoming[mode].queued = int(words[1])
        ptc_down = MODES[mode].levels and re.match(r'\(\d+\) (?:DISCONNECTED fm|LINK FAILURE with) ', line)
        if words[0] in ('DISCONNECTED', 'CANCELPENDING') or ptc_down:
            self._targets.pop(mode, None)
            self._ended(mode, line)
        elif words[0] == 'CONNECTED' and len(words) == 4:
            return self._connected(mode, words[1], words[2], int(words[3]))
        elif MODES[mode].burst:
            if words[0] == 'BW' and len(words) == 2 and words[1].isdigit():
                if mode in self.incoming:
                    self.incoming[mode].bandwidth = int(words[1])
                self.warn(f'ARDOP Burst at {words[1]} Hz')
            elif words[0] == 'TARGET' and len(words) == 2:
                self._targets[mode] = words[1]
            elif words[0] == 'CONNECTED' and len(words) == 3:
                target = self._targets.pop(mode, None)
                if target is not None:
                    return self._connected(mode, words[1], target, int(words[2]))
        elif MODES[mode].levels:
            match = re.fullmatch(r'\(\d+\) CONNECTED to ([A-Z0-9/-]+)(?: via ([A-Z0-9/-]+))?', line, re.I)
            if match:
                return self._connected(mode, match[1], match[2] or (self._armed_calls.get(mode) or (self.mycall,))[0])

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
                    for service in tuple(self.services.values()):
                        service.poll()
            self.refresh()
            self._expire()
            for service in tuple(self.services.values()):
                service.poll()
