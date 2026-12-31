# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Chat sessions on one station, on a Listener all live, on a bare Station exactly one unparked.

On a `Listener` every receiver stays live and nothing parks: a move retunes the
one dial and every session arrives there. `/cq [MODE]`, `/beacon [now|force]
[MODE]` and `/call CALL [MODE]` send in the mode named, else the mode CALL was
last heard in, else the channel's. `/all` broadcasts in the mode named first
(`/all pactor TEXT`) or after a keyword (`/all cf pactor`), else the last one
named, else the only one running; with several running and none named it sends
nothing and says how to name one. A protocol that stops is dropped and the
others carry the session. Given its `runtimes`, Roam restarts a protocol that
stopped on a failure after a short wait, once the keying line reads low and the
capture runs, with its beacon and hop place back; `RESTART_LIMIT` failures
within `RESTART_WINDOW_S` end that until `/monitor MODE on`. `/monitor MODE off` stops one
for good.

On a bare Station, `Roam` routes the composer to the active session and makes
every move: the active session leaves as `/band` would, Roam parks it, retunes
under the arbiter's retune lease with readback, and unparks the target there. A parked
session keys nothing: its protocol is parked at the arbiter, VARA listens to
nothing and PACTOR's PTC sits in its scanner hold [%W0].

Every session writes one heard book, numbered once. `/answer N` and `/call CALL`
go where the row, or CALL, was heard, and the session there validates. They
share the operator too: `/away`, `/back`, `/auto` and `/verbose` hold for every
protocol, parked or not, and `/power` goes to whichever session has the rig's
CAT. One VMail parking store serves every session on a mailbox, since only one
handle may hold its lock.

`/beacon hop BANDS [MODE] [every N]` walks the channels of those bands,
narrow then wide within each band. The listener uses each running mode
that fits, or just the one named.
`hop auto` lets `hop_score` pick. Each step is a
readback-confirmed move and beacons once the channel is clear, then listening
until the next step. Operator commands act at once and hold the hop until the
contact they start is over.

On a listener, `/home HZ` names the station's home dial, off the calling
frequencies, and `/advertise BANDS [MODE ...] [every N] [dwell S]` turns the hop
into advertising trips. Every N minutes, once nothing is linked, pending, keyed
or typed, a trip leaves home and visits each band's calling channels. At each
stop every mode beacons through the automatic beacon's admission; each mode whose
beacon went out then broadcasts where the home dial is, and the station listens
for the dwell before it moves on. A stop that stays busy is skipped. The trip
ends at home. A caller during a trip is answered where it called; once its link
has settled on the calling dial it is invited home, or off the calling dial to a
free slot where home is on another band, and the trip ends home after the contact.
"""
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace
import re
import time
from types import SimpleNamespace
from typing import Callable

from hfhost.ptc import PtcError

from ..core import quiet
from ..core.rig import RigBusy, RigError
from ..core.regulatory import Emission, NotPermitted
from . import chat_help, hop_score
from . import mail_carriers
from .beacon_hop import DEFAULT_DWELL_MINUTES, LEAST_INTERVAL_MINUTES, band_number, hop_words
from .chat_channels import (CALLING_HZ, PCHAT_HZ, JS8_HZ, MODES as CARRIED, CARRIERS, REPORTS, Channel,
                            js8_channel, pchat_channel, vara_channel, widths)
from .chat_geometry import AUDIO_CENTRE_HZ, FORMS
from .chat_heard import validate as validate_heard
from .chat_names import OLD, current
from .peer import DIALECTS
from .quiet_session import refuses
from .report_talk import ReportTalk
from .vchat import (AGAIN_S, HEARD_STALE_S, QSY_INVITE_S, SLOT_WAIT_S, HostError, Session, Unlent, base_call,
                    call_options, callsign, khz)

SEPARATE_HZ = {40: 7_099_000, 30: 10_139_300, 15: 21_098_000, 10: 28_130_000}
PREFIX = {'vara': 'vchat', 'pactor': 'pchat'}
#: Default calling plans for a session running just one mode.
NAMED = PREFIX | {'js8': 'js8', 'ion': 'pchat', 'modem73': 'pchat'}
#: Every name the operator may give a protocol.
PROTOCOLS = {mode: mode for mode in CARRIED}
for _mode, _one in CARRIED.items():
    PROTOCOLS.setdefault(_one.profile, _mode)
PROTOCOLS |= {old: PROTOCOLS[new] for old, new in OLD.items() if new in PROTOCOLS}
#: Said wherever one of the two is typed and might mean the other.
PACKETS = 'packet is HF packet at 300 baud, and rpr is Robust Packet'
#: Heard rows a snapshot carries; `/answer N` reaches the older ones.
HEARD_SHOWN = 40
_BEACONS = '|'.join(mode for mode, one in CARRIED.items() if one.beacons)
_BROADCASTS = '|'.join(mode for mode, one in CARRIED.items() if one.broadcasts)
#: PACTOR's own decoders, a finer choice under it.
DECODERS = ('p1', 'p2', 'p3', 'p4', 'robust')
MONITOR_USAGE = ('/monitor MODE on|off, /monitor MODES only or /monitor all; MODE is '
                 f'{", ".join(CARRIED)}, or one of PACTOR\'s decoders {", ".join(DECODERS)}')
#: This many losses of received audio within the window mean that the computer runs too many modes,
#: which is said this often at most.
OVERLOAD_LOSSES = 3
OVERLOAD_WINDOW_S = 300
OVERLOAD_AGAIN_S = 900
MODE_USAGE = (f'/mode [{"|".join(CARRIED)}]: the mode /cq, /beacon and /call use when none is named; '
              '/mode MODES on|off|only chooses the ones that listen and answer')
HOP_USAGE = f'/beacon hop [auto] BANDS [{_BEACONS}] [every MINUTES], bands named once'
#: The `/all` keywords that may take the mode last, as `/beacon now pactor` does.
ALL_KEYWORDS = (['cf'], ['force'], ['status'], ['off'], ['clear'], ['yes'], ['no'])
ADVERTISE_USAGE = (f'/advertise BANDS [{_BEACONS} ...] [every MINUTES] [dwell SECONDS], '
                   f'/advertise mail on|off (carriers {", ".join(REPORTS)}), /advertise names on|off, '
                   '/advertise text TEXT|default, /advertise off|status; /home [HZ] sets or shows the home dial')
#: Minutes between advertising trips when none are named.
ADVERTISE_MINUTES = 30
#: How long a trip stop waits for a clear channel for each beacon and broadcast before it gives up.
CLEAR_WAIT_S = 60
#: How long a trip waits for a transmission that has ended to be read. PACTOR is read in windows of 11 s.
READ_WAIT_S = 12
#: How soon a trip that found every calling frequency busy goes again.
BUSY_TRIP_S = 300
#: How long a trip that may not start, or a return home that failed, waits before it tries again.
TRIP_RETRY_S = 60
#: PSKReporter's name for each protocol's chat.
MODES = {'VARAC': 'vara', 'SAFECOM': 'pactor'}
#: Operator commands that change shared state, and /quit, so they act with every session parked too.
OPERATOR = (['/away'], ['/back'], ['/auto'], ['/verbose'], ['/power'], ['/services'], ['/monitor'], ['/report'], ['/quit'])
TUNE_S = 8
#: Seconds before each automatic restart of a protocol that failed; the last repeats.
RESTART_BACKOFF_S = (2, 5, 15)
#: This many failures of one protocol within the window end its automatic restarts.
RESTART_LIMIT = 5
RESTART_WINDOW_S = 600
#: How long a station that asked us to another dial is waited for there.
FOLLOW_S = 45
#: How long after a contact its station may still ask us to another dial: two probes, each after a
#: wait for the other to go first and for a clear frequency.
PARTED_S = 60
#: A link that has carried nothing for this long may be one that the other station has left.
SILENT_S = 10
#: How often a restart waiting for the station to be ready looks again.
READY_POLL_S = 1


def builtin(ident):
    """`vchatBAND`, `pchatBAND` or `js8BAND`: the calling channel of that protocol on that band."""
    ident = current(ident)
    for prefix, factory, dials in (('vchat', vara_channel, CALLING_HZ), ('pchat', pchat_channel, PCHAT_HZ),
                                   ('js8', js8_channel, JS8_HZ)):
        suffix = ident.removeprefix(prefix)
        if suffix != ident and suffix.isdigit() and int(suffix) in dials:
            return replace(factory(int(suffix)), id=ident)
    raise ValueError(f'no channel {ident}')


def bands():
    """Every band with a built-in chat channel, longest wavelength first."""
    return tuple(sorted({*CALLING_HZ, *PCHAT_HZ}, reverse=True))


def home_channel(dial, band=None, *, width=500):
    """A channel on the USB dial `dial` alone, with no calling frequency or slots."""
    from ..core.band import AMATEUR_HF_BANDS
    band = band or next((m for lo, hi, m in AMATEUR_HF_BANDS if lo * 1e6 <= dial <= hi * 1e6), None)
    if band is None:
        raise ValueError(f'{khz(dial)} kHz is outside the amateur HF bands')
    if dial == JS8_HZ.get(band):
        return js8_channel(band)
    # With no neighbouring slots, a wide form has the whole passband.
    return Channel(f'dial:{band}:{dial}', 'vara', band, dial, None, 'vchat',
                   slot_width_hz=width, spacing_hz=750 if width <= 500 else 3000)


def _packet(word):
    """Whether WORD names a packet mode, or was meant to."""
    return bool(re.match('rpr?$|robust|(hf-?)?packet|aprs', word.lower()))


def beaconing(modes):
    """Refuse the first of `modes` that has no beacon."""
    if without := [mode for mode in modes if not CARRIED[mode].beacons]:
        raise ValueError(f'{CARRIED[without[0]].name} has no beacon; /cq calls instead')


def advertise_words(words, lookup=None):
    """`BANDS [MODE ...] [every N] [dwell S]` as (bands, modes, minutes, dwell seconds), with
    the band spellings `/beacon hop` takes."""
    words = [w for word in words for w in word.split(',') if w]
    units = {'every': ('min', 'minutes'), 'dwell': ('s', 'sec', 'seconds')}
    bands, modes, numbers = [], [], {}
    at = 0
    while at < len(words):
        word = words[at].lower()
        value = words[at + 1].lower() if at + 1 < len(words) else ''
        for unit in units.get(word, ()):
            value = value.removesuffix(unit)
        if word in units and value.isdigit():
            numbers[word] = int(value)
            at += 2
            if at < len(words) and words[at].lower() in units[word]:
                at += 1
            continue
        if word in PROTOCOLS or (lookup and word in REPORTS):
            modes.append(PROTOCOLS.get(word, word))
        elif (band := band_number(word)) is not None and band not in bands:
            bands.append(band)
        elif not (word == 'm' and at and band_number(words[at - 1]) is not None):
            if not lookup:
                raise ValueError(f"didn't understand {words[at]!r}; use {ADVERTISE_USAGE}")
            channel = lookup(words[at])
            if channel.calling_hz is None:
                raise ValueError(f'{channel.id} has no calling frequency')
            bands.append(channel)
        at += 1
    return bands, tuple(dict.fromkeys(modes)), numbers.get('every'), numbers.get('dwell')


def carrier_dials(home_band, named):
    from .mailgate import band
    selected = {home_band}
    for item in named:
        metres = item.band if isinstance(item, Channel) else item
        if metres >= 1000000:
            metres = band(metres)
        if metres not in CALLING_HZ:
            raise ValueError(f'no CHAT calling frequency for {item}')
        selected.add(metres)
    if len(selected) == 1:
        selected.update((80, 40, 30, 20))
    return tuple(dial for metres, calling in CALLING_HZ.items() if metres in selected
                 for dial in (calling, SEPARATE_HZ.get(metres)) if dial)


@dataclass
class Hop:
    """The `/beacon hop` schedule and the evidence `hop auto` scores."""
    channels: tuple = ()
    auto: bool = False
    #: The selected mode, or None for every running mode that fits.
    protocol: str | None = None
    pending: list = field(default_factory=list)
    minutes: int = DEFAULT_DWELL_MINUTES
    due: float | None = None
    index: int = 0
    #: Held by an operator command until the contact it started is over.
    held: bool = False
    paused: str | None = None
    evidence: list = field(default_factory=list)
    visits: dict = field(default_factory=dict)
    beacons: dict = field(default_factory=dict)
    #: With advertising on, each step is a trip from home and back.
    advert: 'Advert | None' = None


@dataclass
class Advert:
    """The advertising trips a Hop makes, and the one under way."""
    #: The modes the operator named, or () for every one that is on and has a beacon.
    modes: tuple = ()
    dwell: float = SLOT_WAIT_S
    #: The stops still ahead, the stop the trip is at, and what it is doing there; None at home.
    stops: list = field(default_factory=list)
    stop: Channel | None = None
    stage: str | None = None
    #: When the stage's wait gives up.
    until: float = 0.
    started: float = 0.
    #: Each mode's last beacon time on arrival, so a beacon that went out shows.
    before: dict = field(default_factory=dict)
    #: When a signal was last being received at a stop ready to be left, and the rows heard by then.
    hearing: tuple | None = None
    sending: list = field(default_factory=list)
    listening: bool = False
    transmission: mail_carriers.Transmission | None = None
    clear_since: float | None = None
    frame: int = 0
    due: float | None = None
    broadcasting: str | None = None
    broadcast: list = field(default_factory=list)
    #: What each stop of this trip came to, and the last trip's account and end.
    report: list = field(default_factory=list)
    #: Whether a stop of this trip was skipped as busy, and whether any was beaconed or answered on.
    busy: bool = False
    reached: bool = False
    last: str | None = None
    ended: float | None = None
    #: Why a due trip waits, as last said.
    waiting: str | None = None
    linked_since: float | None = None
    invited: object = None


#: What a trip is doing at a stop, as /advertise status says it.
STAGES = {'announce': 'announcing mail', 'beacon': 'beaconing', 'broadcast': 'broadcasting', 'dwell': 'listening',
          'answering': 'answering a caller', 'home': 'returning home'}


def broadcast_args(line):
    """`/all [MODE] REST` or `/all KEYWORD MODE`: the protocol named, or None, and the rest for the session."""
    words = line.split()[1:]
    if words and words[0].lower() in PROTOCOLS:
        return PROTOCOLS[words[0].lower()], ' '.join(line.split(None, 2)[2:])
    if len(words) > 1 and words[-1].lower() in PROTOCOLS and (
            words[:-1] in ALL_KEYWORDS or len(words) == 3 and words[0] == 'slot'):
        return PROTOCOLS[words[-1].lower()], ' '.join(words[:-1])
    return None, ' '.join(line.split(None, 1)[1:])


def shorthand(words):
    """`/stop MODE`, `/restart MODE` and `/mode MODES on|off|only` as the `/monitor` command they stand for."""
    if words[0] == '/mode' and len(words) > 2 and words[-1].lower() in ('on', 'off', 'only') and all(
            name.lower() in PROTOCOLS for word in words[1:-1] for name in word.split(',') if name):
        return ['/monitor', *words[1:]]
    action = {'/stop': 'off', '/restart': 'on'}.get(words[0]) if len(words) == 2 else None
    return ['/monitor', words[1], action] if action and words[1].lower() in PROTOCOLS else words


def _refused(check, text):
    try:
        check(text)
    except ValueError:
        return True
    return False


class Stopped(Exception):
    """No protocol is left running, so the console ends."""


class NotYet(HostError):
    """A protocol is starting, and is to be asked again."""


@dataclass
class Restart:
    """A protocol on its way back after a failure."""
    due: float
    #: Whether it is the console's first start of it, not yet complete.
    first: bool = False
    #: Why the station is not ready for it, as last said.
    waiting: str | None = None


@dataclass
class Stack:
    protocol: str
    session: Session
    #: The PTC under a PACTOR session: its scanner hold keeps it from calls while parked.
    ptc: object = None
    #: Tells the lane's receiver that the rig moved.
    retuned: Callable[[], None] = lambda: None
    #: Runs a retune where `retuned` may reset the receiver: VARA's audio owner
    #: thread. It raises ConnectionAbortedError once that owner has stopped.
    owner: Callable = lambda work: work()


class Roam:
    def __init__(self, station, stacks, channel, *, say, log=lambda text: None, lookup=builtin, clock=time.time,
                 beacon_min=DEFAULT_DWELL_MINUTES, runtimes=None, home=None):
        from ..station.listener import Listener
        self.scanner = self.announcer = None
        self.advert_mail = self.advert_names = False
        self.last_mail_trip = float('-inf')
        self.mail_sent = {}
        self.listener = station if isinstance(station, Listener) else None
        if self.listener is not None:
            station = self.listener.station
        if channel.protocol not in (PROTOCOLS.values() if self.listener is not None else PREFIX):
            raise ValueError(f'{channel.id}: Roam carries {" and ".join(PREFIX)} channels only')
        self.station, self.say, self.lookup = station, say, lookup
        #: The session's record alone, not the screen: the operator's own command lines.
        self.log = log
        self.air = getattr(runtimes, 'air', None)
        if self.air is not None:
            self.say = self.air.notice
        self.report_talk = ReportTalk(self.say)
        self.stacks = {stack.protocol: stack for stack in stacks}
        self.heard = self.listener.heard if self.listener is not None else []
        self.operator = next(iter(self.stacks.values())).session.operator
        stores = {}
        for stack in sorted(self.stacks.values(), key=lambda s: not s.session.parking.store.available):
            session = stack.session
            session.heard, session.operator = self.heard, self.operator
            store = stores.setdefault(session.parking.store.path, session.parking.store)
            if session.parking.store is not store:
                session.parking.store.close()
                session.parking.store = store
        self._mail_modes()
        self.active = None
        #: The operator's `/mode` on a listener; None follows the channel.
        self.mode = None
        self._last = channel
        #: Why every stack is parked, when nothing is confirmed to listen on.
        self.paused = None
        #: Where Roam goes once the arbiter lends the rig; tried on every tick.
        self.waiting = None
        self.clock = clock
        #: The least time between automatic beacons on one channel.
        self.beacon_min = beacon_min
        #: Bands whose readback failed; they leave the hop until the operator names them again.
        self.failed_bands = set()
        self.hop = Hop()
        #: PSKReporter sightings, appended from the SpotWatch thread.
        self.spots = deque()
        self._listening = None
        self._booked = 0
        self._linked = False
        self._arrival = False
        self._deferred = None
        self._bandwidth_notices = set()
        self._missing_beacons = set()
        #: The protocol `/all` last named; its session holds the broadcast.
        self.broadcast_mode = None
        #: Starts, retires and vouches for each protocol's stack (listener_chat.open_chat), or None.
        self.runtimes = runtimes
        self.restarts = {protocol: Restart(self.clock(), first=True) for protocol in runtimes.starting} if runtimes else {}
        #: Recent failure times, and what each stopped protocol had, by protocol.
        self.failures, self.kept = {}, {}
        #: The modes this station can run, and those that turn off once the contact in progress ends.
        self.available, self.leaving = tuple(CARRIED), set()
        #: Told of each stack that joins later.
        self.joined = lambda stack: None
        #: When received audio was lost lately, the card's counts by then, and when that was last said.
        self._losses, self._loss_counts, self._overload_said = deque(), None, None
        self._quitting = False
        #: Wall time at zero on each protocol's clock, for the heard list a display shows.
        self._epochs = {}
        #: The dial advertising trips leave from and return to.
        self.home = home
        #: The trip broadcast set by /advertise text; None builds one from the home dial and the board.
        self.advert_text = None
        #: Whether a line is half typed at the console, which sets it.
        self.typing = lambda: False
        #: Channel probes on the listener, where they run.
        self.prober = None
        #: Whether to tell other hfmodem stations by mark and probe, and to change modem with them.
        self.recognize = self.upgrade = False
        #: While a station is waited for that asked us to another dial: its call, the channel
        #: there, the one to return to, and until when.
        self.following = None
        self._expect_pactor = False
        #: The station of the last contact, without its SSID, and when it was last linked.
        self._parted = None, 0
        self._change_blocked = False
        #: What the last link with each station did not deliver, the latest last: the lines (None where this end
        #: closed it), whether the station reads them bare, and when.
        self._unsent = {}
        #: The station whose link was dropped to answer it, and until when its call is waited for.
        self._dropped = None, 0
        #: Told when that starts, so that a call of our own gives way.
        self.led = lambda: None
        if self.listener is not None:
            self.move(channel)
            return
        for stack in list(self.stacks.values()):
            try:
                self._park(stack, channel.id)
            except PtcError as error:
                self._drop(stack.protocol, error)
        if channel.protocol in self.stacks:
            self.move(channel)
        else:
            self.lost(channel.protocol, 'it did not start')

    @property
    def channel(self):
        """Where the active session is, though it moved on its own; with every
        session parked, where one last was."""
        if self.listener is not None:
            return self.listener.channel or self._last
        if self.active is None:
            return self._last
        flow = self.active.session.flow
        try:
            return self.lookup(NAMED[self.active.protocol] + str(flow.band))
        except ValueError:
            return flow.channel_plan

    def _js8(self, text):
        """`/js8`: a line to any station or group, or a setting of the JS8 station."""
        if 'js8' not in self.stacks:
            raise HostError('JS8 is not running')
        host = self.stacks['js8'].session.client.bridge.native
        word, _, value = text.partition(' ')
        settings = {'auto': ('on', 'off'), 'speed': ('slow', 'normal', 'fast', 'turbo', 'ultra')}
        if word.lower() == 'speed' and value.lower() in settings['speed'] and value.lower() not in host.speeds():
            self.say(host.too_long(value.lower()))
        elif word.lower() in settings and value.lower() in settings[word.lower()]:
            host.command(f'{word.upper()} {value.upper()}')
            self.say(f'JS8 {word.lower()}: {value.lower()}')
        elif word.lower() == 'heartbeat' and re.fullmatch(r'[0-9]+|off', value.lower()):
            minutes = 0 if value.lower() == 'off' else int(value)
            host.command(f'HEARTBEAT {minutes}')
            self.say(f'JS8 heartbeat every {minutes} minutes' if minutes else 'JS8 heartbeat off')
        elif word.lower() in ('info', 'status') and value:
            host.command(f'{word.upper()} {value}')
        elif text.lower() == 'inbox':
            for m in host.station.inbox.messages or ():
                self.say(f'{m["id"]}: {m["sender"]} to {m["to"]}: {m["text"]}'
                         + (' (delivered)' if m['delivered'] else ''))
            if not host.station.inbox.messages:
                self.say('JS8 inbox: empty')
        elif text:
            self._finish_ids()
            host.command('SEND ' + text)
        else:
            self.say('/js8 CALL TEXT sends one line; /js8 auto on|off, heartbeat MINUTES|off, '
                     f'speed {"|".join(host.speeds())}, info TEXT, status TEXT, inbox')
    def snapshot(self):
        """The channel, the contact and the heard list, for a display beside the terminal."""
        stack = next((s for s in self.stacks.values() if s.session.client.connected), self.active)
        channel = self.channel
        contact = stack.session.snapshot() if stack is not None else {}
        if stack is not None and CARRIED[stack.protocol].levels and contact['linked']:
            level = getattr(getattr(getattr(stack.session, 'host_bridge', None), 'link', None), 'level', None)
            contact['speed'] = f'P{level}' if level else None
        for name, s in self.stacks.items():
            self._epochs.setdefault(name, time.time() - s.session.client.clock())
        heard = []
        for entry in self.heard[-HEARD_SHOWN:]:
            mode = entry.observation.protocol if entry.observation is not None else 'vara'
            if mode in self._epochs and not self._is_off(mode):
                heard.append(dict(n=entry.n, call=entry.call, mode=mode, band=entry.band, grid=entry.grid, snr=entry.sn,
                                  dial_hz=entry.observation.dial_hz if entry.observation is not None else None,
                                  beacon=entry.beacon, at=round(self._epochs[mode] + entry.at)))
        return dict(contact, quiet=quiet.on(), mode=stack.protocol if stack is not None else channel.protocol,
                    channel=channel.id, band=channel.band,
                    dial_hz=stack.session.flow.dial if stack is not None else channel.dial_hz,
                    calling_hz=channel.calling_hz, slots=channel.slot_dials,
                    slot_width_hz=channel.slot_width_hz,
                    modes=list(self.stacks), paused=self.paused, away=bool(self.operator.away), heard=heard)

    def _on_air(self):
        """The contact as the status line and the burst lines tell it."""
        stack = next((s for s in self.stacks.values() if s.session.client.connected), self.active)
        if stack is None:
            return dict(head='paused' if self.paused else '')
        return self.air.describe(stack.session, stack.protocol, self.channel.slot_dials, self.channel.calling_hz)

    def status_line(self):
        return self.air.line() if self.air is not None else ''

    def draft_session(self):
        """The draft that still owns input between links, before any chat lines are kept."""
        return next((stack.session for stack in self.stacks.values() if stack.session.drafting), None)

    def command(self, line):
        """One operator line; False ends the session."""
        try:
            return self._command(line)
        finally:
            if self.air is not None:
                self.air.refresh(self._on_air)

    def _command(self, line):
        if self.scanner and self.listener.away:
            if line.strip() == '/quit':
                return False
            self.say('ALE has the dial. Wait for the listener to return or use /quit.')
            return True
        words = line.split()
        if refuses(line):
            self.say(quiet.REFUSED)
            return True
        if not line.startswith('/') and not self.contact_up():
            if (session := self.draft_session()) is not None:
                return session.command(line)
            if words and self._keep(line):
                return True
        if self.listener is not None:
            self.active = next((stack for stack in self.stacks.values() if stack.session.client.connected), self.active)
            if self.active is not None and not (self.active.session.stoppable or self.active.session.beacon_pending):
                self.active = self.stacks.get(self.default_mode, self.active)
        if words[:1] and words[0].startswith('/'):
            self.log(f'operator: {line.strip()}')
        if words[:1] == ['/help'] and self.listener is not None:
            for said in chat_help.lines(words[1:], multimode=True):
                self.say(said)
            if words[1:] and words[1].lower().lstrip('/') in ('cq', 'call', 'beacon', 'all', 'mode', 'advertise') and (
                    any(map(self._is_off, self.available))):
                self.say(f'  On now: {self._on_now()}.')
            return True
        if self.runtimes is not None and words:
            words = shorthand(words)
        try:
            if words[:1] == ['/monitor'] and self.listener is not None:
                self.monitor(words[1:])
                return True
            if words[:1] == ['/report']:
                self.report_talk.line(line.strip()[7:].strip())
                return True
            if not self.stacks:
                if words[:1] == ['/quit']:
                    return False
                if words in (['/auto', 'on'], ['/auto', 'off']):
                    # What restarts reads it.
                    self.operator.auto = words[1] == 'on'
                    self.say(f'auto-answer {words[1]}')
                    return True
                raise HostError(self._nothing_running())
            if self.listener is not None and (words == ['/stop'] or words[:1] == ['/bye']
                                              or words[:1] == ['/follow'] and len(words) == 2):
                self._finish_ids()
            if words[:1] == ['/js8']:
                self._js8(line.strip()[len('/js8'):].strip())
                return True
            if words[:1] == ['/mode'] and self.listener is not None:
                self.set_mode(words[1:])
                return True
            if words[:1] == ['/channel'] and len(words) == 2:
                target = self.lookup(words[1])
                self.mode = None
                self._named(target)
                return True
            if words[:1] == ['/band'] and len(words) in (2, 3) and band_number(words[1]) is not None:
                protocol = PROTOCOLS.get(words[2].lower()) if len(words) == 3 else self.channel.protocol
                if protocol is None:
                    raise ValueError(f"didn't understand {words[2]!r}; use /band N [vara|pactor|js8]")
                if protocol not in NAMED:
                    raise ValueError(f'{protocol} has no built-in chat channels; use /band N [vara|pactor|js8]')
                self._end_broadcast_hold('the band change')
                if len(words) == 3:
                    self.mode = None
                self._named(self.lookup(NAMED[protocol] + str(band_number(words[1]))))
                return True
            if self.listener is not None and words[:1] in (['/band'], ['/channel']):
                raise ValueError('use /band N [MODE] or /channel ID')
            if words == ['/beacon', 'hop', 'status']:
                self.hop_status()
                return True
            if words[:2] == ['/beacon', 'hop']:
                self.set_hop(words[2:])
                return True
            if words[:1] == ['/home']:
                self.set_home(words[1:])
                return True
            if words[:1] == ['/advertise']:
                self.advertise(words[1:], line)
                return True
            if words == ['/beacon', 'off']:
                self._hop_off()
                if self.active is None:
                    return True
            if self.listener is not None and words[:1] == ['/call'] and len(call_options(words)[0]) < 2:
                raise ValueError('use /call CALL [MODE]')
            if words[:1] in (['/answer'], ['/call']) and self._stepping():
                arriving = (list(self.stacks.values()) if self.listener is not None else [self.active])
                if any(stack.session.steps is not None for stack in arriving):
                    self._deferred = line
                    self.say(f'{words[0]} goes once the hop\'s arrival beacon is out')
                    return True
                # Still waiting for a clear channel: the operator goes first.
                for stack in arriving:
                    if stack.session.beacon_pending:
                        stack.session.stop()
                self.hop.pending.clear()
                self._arrival = False
            if self.listener is not None and self._send_command(words, line):
                return True
            if words[:1] == ['/all']:
                mode, rest = broadcast_args(line)
                if mode is not None and (self.active is None or mode != self.active.protocol):
                    raise HostError(f'/all {mode} needs {mode} active. Use /band N {mode}')
                line = f'/all {rest}'.rstrip()
            placing, level, variant, type4 = call_options(words)
            if placing[:1] == ['/answer'] and len(placing) == 2 and placing[1].isdigit():
                self.answer(int(placing[1]), level, variant, type4)
                self._hold_hop()
                return True
            if (placing[:1] == ['/call'] and len(placing) in (2, 3)
                    and not (len(placing) == 3 and (placing[2].isdigit() or placing[2].lower() == 'cf'))):
                self.call(placing[1], placing[2] if len(placing) == 3 else None, level, variant, type4)
                self._hold_hop()
                return True
            if self.listener is not None and placing[:1] == ['/call'] and len(placing) == 3:
                callsign(placing[1])
                self._finish_ids()
            if self.active is None and words[:1] not in OPERATOR:
                raise HostError(self.paused)
            if words[:1] == ['/beacon'] and len(words) == 3 and words[1] == 'min' and words[2].isdigit():
                self.beacon_min = self._minutes(int(words[2]))
            elif words[:1] == ['/beacon'] and len(words) <= 2 and words[1:2] not in (['now'], ['force'], ['off']):
                if words[1:]:
                    self.beacon_min = min(self.beacon_min, self._minutes(int(words[1])))
                self._hop_off()
        except (ValueError, HostError, TimeoutError, OSError, RigError) as error:
            self.say(f'error: {error}')
            return True
        except PtcError as error:
            self.lost('pactor', error)
            return True
        stack = self.active or next(iter(self.stacks.values()))
        if words == ['/stop'] and (held := self.stacks.get(self.broadcast_mode)) is not None and (
                held.session.broadcast.active or held.session.broadcast.waiting is not None):
            stack = held
        if words == ['/stop'] and self._stop_beacons(stack) and not stack.session.stoppable:
            return True
        if words == ['/status'] and self.listener is not None:
            self.mode_status()
        if words[:1] == ['/power']:
            stack = next((s for s in self.stacks.values() if s.session.power is not None), stack)
        if words[:1] in (['/follow'], ['/slots']):
            stack = next((s for s in self.stacks.values() if s.session.slots is not None), stack)
        if words[:1] == ['/monitor']:
            stack = next((s for s in self.stacks.values() if s.session.calling_monitor is not None), stack)
        try:
            going = stack.session.command(line)
        except PtcError as error:
            self.lost(stack.protocol, error)
            return True
        if words[:1] in (['/cq'], ['/call'], ['/answer']) or words[:2] in (['/beacon', 'now'], ['/beacon', 'force']):
            self._hold_hop()
        if words[:1] == ['/auto'] or words == ['/status']:
            self._other_answers()
        if words == ['/status'] and stack.session.slots is None:
            other = next((s for s in self.stacks.values() if s.session.slots is not None), None)
            if other is not None and (watching := other.session.watch_status()) is not None:
                self.say(watching)
        if words == ['/status'] and self.hop.advert is not None:
            self.advert_status()
        return going

    def _other_answers(self):
        """With auto-answer off, the calls another service on the listener still answers."""
        if self.listener is not None and not self.operator.auto:
            calls = [call for call in self.listener.answered if self.listener.table[call] == 'mail']
            if calls:
                self.say(f'P2P mail still answers {", ".join(calls)}')

    def _stop_beacons(self, stopping):
        """Cancel every mode's beacon; `/stop` itself ends one STOPPING has in progress. True when any was."""
        due, self.hop.pending[:] = bool(self.hop.pending), []
        if due:
            self.say(f'arrival beacons still due on {self.channel.id} cancelled')
        found = due
        for stack in self.stacks.values():
            session = stack.session
            found |= session.cancel_beacon()
            if stack is not stopping and session.intent == 'beacon' and session.steps is not None:
                session.stop()
                found = True
        return found

    @property
    def default_mode(self):
        """What `/cq`, `/beacon` and `/call` use when no mode is named."""
        if self.mode in self.on:
            return self.mode
        protocol = self.channel.protocol
        return next(iter(self.on), protocol) if self._is_off(protocol) else protocol

    @property
    def on(self):
        """The modes that run and are to go on."""
        return [mode for mode in self.stacks if mode not in self.leaving]

    def _on_now(self):
        return ', '.join(self.on) or 'none'

    def _is_off(self, mode):
        """Whether the operator has MODE off, which one that failed or is still starting is not."""
        return self.runtimes is not None and (mode in self.leaving or not (
            mode in self.stacks or mode in self.restarts or self.failures.get(mode)))

    def monitor(self, words):
        """`/monitor`: show the modes that listen and answer, turn some on or off, or leave only those."""
        words = [word.lower() for text in words for word in text.split(',') if word]
        if words == ['all']:
            self._decoders().set('all')
            self.choose(self.available, 'on') if self.runtimes is not None else self.monitor_status()
            return
        action = words.pop() if words[-1:] and words[-1] in ('on', 'off', 'only') else None
        if words and all(word in DECODERS for word in words):
            if 'pactor' not in self.on:
                raise HostError(f'pactor is off; /mode pactor on turns it on. On now: {self._on_now()}')
            switches = self._decoders()
            for n, word in enumerate(words):
                switches.set(word, 'on' if action == 'only' and n else action)
        elif words and action and all(word in PROTOCOLS for word in words):
            self.choose(tuple(dict.fromkeys(PROTOCOLS[word] for word in words)), action)
            return
        elif words or action:
            raise ValueError('use ' + MONITOR_USAGE + (f'; {PACKETS}' if any(map(_packet, words)) else ''))
        self.monitor_status()

    def _decoders(self):
        """The switches of PACTOR's calling monitor; with none, some that switch nothing."""
        stack = self.stacks.get('pactor')
        monitor = getattr(stack.session, 'calling_monitor', None) if stack is not None else None
        return monitor.switches if monitor is not None else SimpleNamespace(set=lambda *args: None, status=None)

    def monitor_status(self):
        off = [mode for mode in self.available if self._is_off(mode) and mode not in self.leaving]
        stopped = [mode for mode in self.available
                   if mode not in self.stacks and mode not in self.restarts and self.failures.get(mode)]
        said = f'Listening {"and answering " if self.operator.auto and not quiet.on() else ""}in {self._on_now()}'
        for what, modes in (('starting', self.restarts), ('off after this contact', sorted(self.leaving)),
                            ('stopped after failures', stopped), ('off', off)):
            if modes:
                said += f'; {what}: {", ".join(modes)}'
        self.say(said)
        if 'pactor' in self.on and (status := self._decoders().status) is not None:
            self.say('PACTOR decoders: ' + status().removeprefix('decoding '))

    def choose(self, modes, action):
        """Turn MODES on or off, or leave them alone on. A contact in progress is never cut: a mode turned off
        meanwhile goes once it ends."""
        if self.runtimes is None:
            raise HostError('the modes of this session are fixed')
        if missing := [mode for mode in modes if mode not in self.available]:
            raise HostError(f'{missing[0]} cannot run in this session')
        before = self.default_mode
        if action != 'off':
            for mode in modes:
                self._turn_on(mode)
            self._supervise()
        for mode in modes if action == 'off' else [m for m in self.available if m not in modes] * (action == 'only'):
            self._turn_off(mode)
        self.monitor_status()
        self._sending_in(before)

    def _sending_in(self, before):
        if self._is_off(before) and self.on:
            self.say(f'{before} is off; you now send in {self.default_mode}')

    def _mail_modes(self):
        takes = [carrier.name for name, carrier in CARRIED.items()
                 if name in self.stacks and self.stacks[name].session.link.profile.takes_mail]
        self.operator.vmail_on = None
        if 0 < len(takes) < len(self.stacks):
            self.operator.vmail_on = ' and '.join(filter(None, (', '.join(takes[:-1]), takes[-1])))

    def _turn_on(self, mode):
        if mode in self.leaving:
            self.leaving.discard(mode)
            self.listener.answer(True, mode)
        elif mode not in self.stacks:
            self.failures.pop(mode, None)
            self.restarts[mode] = Restart(self.clock(), first=True)

    def _turn_off(self, mode):
        self.failures.pop(mode, None)
        if self.restarts.pop(mode, None) is not None or mode not in self.stacks or mode in self.leaving:
            return
        session = self.stacks[mode].session
        self.hop.pending[:] = [other for other in self.hop.pending if other != mode]
        if session.beacon_pending:
            session.cancel_beacon()
        if session.contact is None and not session.client.connected and session.steps is not None and not (
                session._identifying):
            session.stop()
        if not self._busy():
            self._turned_off(mode)
            return
        self.leaving.add(mode)
        self.listener.answer(False, mode)
        peer = next((s.session.peer for s in self.stacks.values()
                     if s.session.contact is not None and s.session.peer), None)
        self.say(f'{mode} turns off when ' + (f'the contact with {peer} ends' if peer else
                                              'the call or transmission in progress is over'))

    def _turned_off(self, mode):
        self.leaving.discard(mode)
        if self.hop.protocol == mode:
            self._hop_off()
        self.mode = None if self.mode == mode else self.mode
        self.broadcast_mode = None if self.broadcast_mode == mode else self.broadcast_mode
        if mode in self.stacks:
            self._leave(mode)
        self.listener.answer(True, mode)
        self.runtimes.retire(mode, quit=True)

    def _finish_leaving(self):
        if self.leaving and not self._busy():
            before = self.default_mode if self.mode is None else self.mode
            for mode in sorted(self.leaving):
                self._turned_off(mode)
                self.say(f'{mode} is off')
            self._sending_in(before)

    def _overload(self):
        """Say when the card keeps losing received audio, and which modes to turn off for it."""
        audio, now = self.station.audio, self.clock()
        counts = tuple(getattr(audio, name, 0) for name in ('overflows', 'lost', 'air_lost'))
        if self._loss_counts not in (None, counts):
            self._losses.append(now)
        self._loss_counts = counts
        while self._losses and now - self._losses[0] > OVERLOAD_WINDOW_S:
            self._losses.popleft()
        if (len(self._losses) < OVERLOAD_LOSSES or len(self.on) < 2
                or self._overload_said is not None and now - self._overload_said < OVERLOAD_AGAIN_S):
            return
        self._overload_said = now
        heard = {entry.observation.protocol for entry in self.heard if entry.observation is not None}
        idle = [mode for mode in self.on if mode not in heard and mode != self.default_mode
                and self.stacks[mode].session.contact is None]
        self.say(f"This computer can't keep up with {len(self.on)} modes: received audio is being lost. "
                 + (f'Not heard so far: {", ".join(idle)}; /mode {",".join(idle)} off turns them off' if idle else
                    '/mode MODE off turns one off'))

    def set_mode(self, args):
        if args:
            mode = PROTOCOLS.get(args[0].lower()) if len(args) == 1 else None
            if mode is None:
                raise ValueError('use ' + MODE_USAGE + (f'; {PACKETS}' if _packet(args[0]) else ''))
            self._running(mode)
            self.mode = mode
        self.mode_status(asked=not args)
        if args and _packet(mode):
            self.say(PACKETS)

    def _running(self, mode):
        if self._is_off(mode) and mode in self.available:
            raise HostError(f'{mode} is off; /mode {mode} on turns it on. On now: {self._on_now()}')
        if mode not in self.stacks:
            raise HostError(f'{mode} is not running in this session; name one of {", ".join(self.stacks)}'
                            + (f'; {PACKETS}' if _packet(mode) else ''))

    def mode_status(self, *, asked=True):
        others = ', '.join(mode for mode in self.on if mode != self.default_mode)
        mode = (f'Default mode: {self.default_mode}'
                + (f', from {self.channel.id}' if not self.mode and self.default_mode == self.channel.protocol else '')
                + (f'; also receiving {others}; /mode changes it' if others else ''))
        if asked:
            self.say(mode)
        if asked or self.recognize or self.upgrade:
            self.say(f'Recognizing hfmodem stations: {"on" if self.recognize else "off"}; '
                     f'changing modem with them: {"on" if self.upgrade else "off"}')
        if not asked:
            self.say(mode)

    def _mode(self, name=None, call=None):
        """The session that sends: the mode named, else the one CALL was last heard in, else the default."""
        if name is not None:
            mode = PROTOCOLS[name.lower()]
        else:
            entry = next((e for e in reversed(self.heard) if call and base_call(e.call) == base_call(call)
                          and e.observation is not None and not self._is_off(e.observation.protocol)), None)
            mode = entry.observation.protocol if entry is not None else self.default_mode
        self._running(mode)
        self.active = self.stacks[mode]
        return self.active.session

    def _send_command(self, words, line):
        """`/cq`, `/beacon`, `/call CALL MODE` and `/all` on a listener, sent in their own mode without a move."""
        if not words:
            return False
        verb, args = words[0], words[1:]
        if verb == '/all':
            self._broadcast(*broadcast_args(line))
            return True
        if verb == '/call':
            placing, level, variant, type4 = call_options(words)
            via = ()
            if (len(placing) > 4 and (mode := PROTOCOLS.get(placing[2].lower()))
                    and placing[3].lower() == (CARRIED[mode].route or 'via')):
                via = tuple(callsign(call) for word in placing[4:] for call in word.split(',') if call)
                del placing[3:]
            dialect = placing.pop().lower() if placing[-1].lower() in DIALECTS else None
            wide = {}
            if len(placing) == 4 and placing[3].isdigit() and (named := PROTOCOLS.get(placing[2].lower())):
                if int(placing[3]) not in (offered := widths(named)):
                    raise ValueError(f'{named} is not called at {placing[3]} Hz'
                                     + (f'; name {" or ".join(map(str, offered))}' if offered else ''))
                wide = {'bandwidth': int(placing.pop())}
            if len(placing) != 3 or placing[2].lower() not in PROTOCOLS:
                if len(placing) == 3 and _packet(placing[2]):
                    raise ValueError(f'{placing[2]} is not a mode; {PACKETS}')
                return False
            call = callsign(placing[1])
            session = self._mode(placing[2])
            self._finish_ids()
            session.operator_send = True
            session.call(call, level=level, variant=variant, type4=type4,
                         dialect=dialect, **({'via': via} if via else {}), **wide)
            self._hold_hop()
            return True
        if verb not in ('/cq', '/beacon') or args[:1] in (['hop'], ['min']):
            return False
        mode = PROTOCOLS.get(args[-1].lower()) if args else None
        if mode is not None:
            args = args[:-1]
        if args == ['off']:
            on = [s.session for s in self.stacks.values() if s.session.beacon or s.session.beacon_pending]
            for session in on or [self._mode(mode)]:
                session.set_beacon(None)
            return True
        operator = verb == '/cq' or args in (['now'], ['force'])
        if not operator:
            if args:
                if not args[0].isdigit():
                    raise ValueError(f'use /beacon [MINUTES|now|force|off] [{_BEACONS}], or /beacon hop')
                self.beacon_min = min(self.beacon_min, self._minutes(int(args[0])))
            self._hop_off()
        session = self._mode(mode)
        self._finish_ids()
        session.operator_send = operator
        session.command(' '.join([verb, *args]))
        if operator:
            self._hold_hop()
        return True

    def _broadcast(self, named, rest):
        if named is None and rest in ('', 'help'):
            for said in chat_help.explain('all', multimode=True):
                self.say(said)
            return
        mode = named or self.broadcast_mode or self.mode or (next(iter(self.stacks)) if len(self.stacks) == 1 else None)
        if mode is None:
            example = 'pactor' if 'pactor' in self.stacks else next(iter(self.stacks))
            raise HostError(f'{", ".join(self.stacks)} are running; name the mode, e.g. /all {example} TEXT; '
                            'nothing sent')
        session = self._mode(mode)
        self.broadcast_mode = mode
        session.broadcast.polite = False
        if rest:
            self._finish_ids()
            session.command(f'/all {rest}')
        else:
            self.say(f'/all sends in {mode} until another mode is named')

    def _named(self, target):
        self.failed_bands.discard(target.band)
        advert = self.hop.advert
        self.move(target)
        if self._is_off(target.protocol) and self.on:
            self.say(f'{target.protocol} is off; you send in {self.default_mode}')
        if advert is not None and advert.stage is not None:
            advert.report.append(f'ended on {target.id} by /channel or /band')
            self._trip_over(self.clock())
        if self.hop.paused and self.active is not None:
            self.hop.paused = None
            self.hop.due = self.clock() + self.hop.minutes * 60
            self.say('beacon hopping resumes here')

    def answer(self, n, level=None, variant=None, type4=False):
        """Go to the channel row N was heard on, then answer it there if it holds."""
        entry = next((e for e in self.heard if e.n == n), None)
        if entry is None:
            raise ValueError('nothing heard yet' if not self.heard else f'/answer N: N is 1 to {len(self.heard)}')
        if self.listener is not None:
            target = self._heard_on(entry)
            mode = entry.observation.protocol if entry.observation is not None else self.channel.protocol
            session = self._mode(mode)
            session.check_call_options(level, variant, type4)
            if target is not None and target != self.channel:
                self.move(target)
                session = self._mode(mode)
            self._finish_ids()
            session.operator_send = True
            session.answer(n, level=level, variant=variant, type4=type4)
            return
        self._check_options(self._heard_on(entry), level, variant, type4)
        def holds():
            # What a move cannot change is checked before the rig moves; the
            # session there checks the rest against its plan.
            obs = entry.observation
            if obs.protocol not in self.stacks:
                raise HostError(f'{obs.protocol} is not running in this session')
            validate_heard(entry, protocol=obs.protocol, profile=obs.profile, band=entry.band,
                           now=self.stacks[obs.protocol].session.client.clock(), max_age=HEARD_STALE_S)
        if self._go(self._heard_on(entry), holds):
            self.active.session.answer(n, level=level, variant=variant, type4=type4)

    def call(self, call, ident=None, level=None, variant=None, type4=False):
        """`/call CALL [ID]`: on channel ID, else where CALL was last heard within
        15 min, else here."""
        call = callsign(call)
        if self.listener is not None:
            if ident is not None:
                self.move(self.lookup(ident))
            session = self._mode(call=call)
            self._finish_ids()
            session.operator_send = True
            session.call(call, level=level, variant=variant, type4=type4)
            return
        target = self.lookup(ident) if ident is not None else self._last_heard(base_call(call))
        self._check_options(target, level, variant, type4)
        if self._go(target):
            self.active.session.call(call, level=level, variant=variant, type4=type4)

    def _check_options(self, target, level, variant, type4):
        """Refused options are refused before the rig moves."""
        stack = self.stacks.get((target or self.channel).protocol)
        if stack is not None:
            stack.session.check_call_options(level, variant, type4)

    def _heard_on(self, entry):
        obs = entry.observation
        if obs is None or entry.band is None:
            return None
        if self.listener is not None:
            for channel in (self.home, *self.hop.channels):
                if channel and channel.id == obs.channel:
                    return channel
            return self.lookup(obs.channel)
        return self.lookup(NAMED[obs.protocol] + str(entry.band))

    def _last_heard(self, call):
        entry = next((e for e in reversed(self.heard) if e.call == call), None)
        if entry is None or entry.observation is None or entry.observation.protocol not in self.stacks:
            return None
        clock = self.stacks[entry.observation.protocol].session.client.clock
        return self._heard_on(entry) if clock() - entry.at <= HEARD_STALE_S else None

    def _go(self, target, holds=lambda: None):
        """Move to `target` unless there already, never from a link and only once
        `holds` passes; whether a session now listens there."""
        if target is not None and (target.protocol, target.band) != (self.channel.protocol, self.channel.band):
            if self.active is not None:
                session = self.active.session
                if session.client.connected or session.contact is not None:
                    raise HostError(f'linked with {session.peer}; /bye first')
                if session.steps is not None or not session.idle:
                    raise HostError('something is going out or a link is being set up; /stop first')
            holds()
            self.move(target)
            return self.active is not None and self.active.protocol == target.protocol
        if self.active is None:
            raise HostError(self.paused)
        return True

    def _finish_ids(self):
        for stack in self.stacks.values():
            session = stack.session
            if (session.owed and session.contact is None and session.idle
                    and (session.steps is None or session._identifying)):
                session.finish_id_now()

    def move(self, target):
        """Put the rig on `target`, confirmed by readback, and the target's session there."""
        if self.listener is not None:
            self.listener.poll()
            if self._mail_busy():
                raise HostError('a call or transfer is in progress')
            if any(not link.closed for link in self.listener.incoming.values()):
                raise HostError('a contact is active; close it before moving')
            for stack in self.stacks.values():
                session = stack.session
                if hasattr(session.client, 'bridge'):
                    session.client.poll(0)
                if (session.client.connected or session.contact is not None or not session.idle
                        or session.steps is not None and not (session.owed and session._identifying)):
                    raise HostError('a contact or send is active; /stop or /bye first')
            self._finish_ids()
            if self.prober is not None and (target.calling_hz or target.dial_hz) != self.listener.dial_hz:
                self.prober.identify()
            self._left()
            if self.listener.channel != target:
                self.listener.enter(target)
            for stack in self.stacks.values():
                self._arrive(stack, target)
            if 'vara' in self.stacks and target.id not in self._bandwidth_notices:
                width = self.listener.vara_bandwidth
                if width is None and (cap := self.listener.caps.get('vara')):
                    self.say(f'VARA call width {cap[2:]} Hz on {target.id} '
                             f'(slot width {target.slot_width_hz} Hz)')
                elif width is not None and width > target.slot_width_hz:
                    self.say(f'warning: --bw {width} Hz exceeds {target.id} slot width {target.slot_width_hz} Hz')
                self._bandwidth_notices.add(target.id)
            self.hop.pending.clear()
            self.active = self.stacks.get(target.protocol) or next(iter(self.stacks.values()))
            self._last, self.paused, self.waiting = target, None, None
            self._listening = self.clock()
            self.say(f'on {target.id}: {khz(self.listener.dial_hz)} kHz')
            return
        stack = self.stacks.get(target.protocol)
        if stack is None:
            raise HostError(f'{target.protocol} is not running in this session')
        if stack is self.active and target.id == self.channel.id:
            self.say(f'already on {target.id}')
            return
        old, previous = self.active, self.channel if self.active is not None else None
        if old is not None:
            try:
                old.session.vacate()
                self._park(old, target.id)
            except PtcError as error:
                self.lost(old.protocol, error)
                if target.protocol in self.stacks and self.channel.id != target.id:
                    self.move(target)
                return
            self.active, self._last = None, previous
            self._left()
        try:
            self._tune(target, stack)
        except ConnectionAbortedError as error:
            self.lost(target.protocol, error)
            return
        except Unlent as error:
            # The rig never moved: a dead stack's last keying or another holder
            # still has it, and the move goes once it is lent.
            self._wait(previous or target, error)
            return
        except (HostError, OSError, RigError) as error:
            self.failed_bands.add(target.band)
            self.say(f'not transmitting: {error}; {target.band} m leaves the hop until named again')
            self._return(previous)
            return
        if self._unpark(stack, target):
            self.say(f'on {target.id}: {khz(target.calling_hz or target.dial_hz)} kHz {target.protocol}')

    def at(self, dial, width):
        """The channel on `dial`: a calling channel where there is one, else a plain dial `width` Hz wide."""
        for protocol, dials in (('vara', CALLING_HZ), ('pactor', PCHAT_HZ)):
            for band, calling in dials.items():
                if dial == calling:
                    return self.lookup(f'{PREFIX[protocol]}{band}')
        return home_channel(dial, width=width)

    def can_change_modem(self, call):
        return (not (self.parted(call) and self._change_blocked)
                and all(stack.session.can_change_modem for stack in self.stacks.values()))

    def declines(self, call, modes, dial_hz):
        """Why not to go to `dial_hz` for a call from `call` in `modes`, or None."""
        if not self.parted(call):
            return 'no contact with it just now'
        if self.following is not None:
            return f'waiting for {self.following[0]}'
        if self.typing():
            return 'you are typing'
        if not self.can_change_modem(call):
            return 'an exchange is in progress'
        if not modes:
            return 'its modem is not known here'
        for mode in modes:
            one = CARRIED[mode]
            low, high = max((FORMS[name] for name, _ in one.ceilings if FORMS[name].nominal_hz <= one.slot_width_hz),
                            key=lambda form: form.nominal_hz).extent_hz
            emission = Emission(dial_hz, AUDIO_CENTRE_HZ + low, AUDIO_CENTRE_HZ + high,
                                power_w=self.station.cfg.declared_power_w, technique=mode)
            if not self.channel.contains_span(min(dial_hz, round(emission.span[0])), round(emission.span[1])):
                return 'outside this band'
            try:
                self.station.rig.profile.check(emission, control=self.station.rig.control)
            except NotPermitted:
                return "outside this station's limits"
        return None

    def _wait_here(self, peer, names):
        self.led()
        if names is not None:
            self.say(f'Moving to {" or ".join(name.upper() for name in names) or "another modem"}...')
        self._expect_pactor = names is not None and (not names or 'pactor' in names)
        self.following = peer, self.channel, self.channel, self.clock() + FOLLOW_S
        self._hold_ids()

    def _follow(self):
        """Go where a station asked us to wait for its call, and return if it does not come."""
        if self.following is not None:
            peer, there, back, until = self.following
            if self.channel != there or any(s.session.contact is not None for s in self.stacks.values()):
                self.following = None
            elif self.clock() >= until and not self._busy():
                self.following = None
                if (self._expect_pactor and 'pactor' in self.stacks
                        and self.stacks['pactor'].session._end_unreported_link()):
                    self.say(f'PACTOR did not connect with {peer}')
                else:
                    self.say(f'{peer} did not call')
                for line in self._unsent.get(base_call(peer), (None,))[0] or ():
                    self.say(f'did not get through: {line}')
                if there != back:
                    self.move(back)
        elif self.prober is not None and self.prober.invited is not None:
            (peer, names, dial), self.prober.invited = self.prober.invited, None
            if self.typing():
                self.say(f'{peer} asks you to {khz(dial)} kHz; staying here: you are typing')
                return
            self.led()
            back = self.channel
            there = self.at(dial, max((CARRIED[name].slot_width_hz for name in names), default=500))
            self.say(f'{peer} asks you to {khz(dial)} kHz; going there to wait for its call')
            self.move(there)
            self._expect_pactor = 'pactor' in names
            self.following = peer, there, back, self.clock() + FOLLOW_S
            self._hold_ids()

    def _id_readback(self):
        try:
            return self.station.rig.dial()
        except RigError as error:
            raise HostError(str(error)) from error

    def _id_free(self, session):
        return (not any(not link.closed for link in self.listener.incoming.values())
                and all(s.session is session or (s.session.idle and s.session.contact is None
                        and s.session.steps is None) for s in self.stacks.values()))

    def _arrive(self, stack, target):
        from ..station.listener_chat import plan
        mode, session = stack.protocol, stack.session
        cap = self.listener.caps.get(mode)
        if isinstance(cap, str):
            session.bandwidth = session.client.bandwidth = int(cap.removeprefix('BW').removesuffix('MAX'))
        session.id_free = lambda: self._id_free(session)
        session.id_readback = self._id_readback
        session._arrive(target.band, self.listener.dial_hz, plan(target, mode))

    def _wait(self, target, error):
        if self.waiting != target:
            self.paused = f'every session is parked: {error}; {target.id} follows once it is lent'
            self.say(self.paused)
        self.waiting = target

    def _return(self, previous):
        if previous is not None:
            stack = self.stacks[previous.protocol]
            try:
                self._tune(previous, stack)
            except ConnectionAbortedError as error:
                self.lost(previous.protocol, error)
                return
            except Unlent as error:
                self._wait(previous, error)
                return
            except (HostError, OSError, RigError) as error:
                self.say(f'the way back to {previous.id} failed too: {error}')
            else:
                if self._unpark(stack, previous):
                    self.say(f'back on {previous.id}, listening')
                return
        self.paused = 'every session is parked with the rig unconfirmed; /band or /channel retries'
        self.say(self.paused)
        if self.hop.channels:
            self.hop.paused = self.paused

    def _tune(self, target, stack):
        from ..station.tuning import tune
        dial = target.calling_hz or target.dial_hz
        with self.station.arbiter.try_hold() as held:
            if not held:
                raise Unlent('the station would not lend the rig for tuning')
            try:
                tuned = stack.owner(lambda: tune(
                    self.station, dial, deadline=time.monotonic() + TUNE_S, say=self.say,
                    bandwidth=stack.session.client.bandwidth, lane=self.station.lanes.get(target.protocol),
                    retuned=stack.retuned, error=HostError))
            except RigBusy as error:
                raise Unlent(str(error)) from None
        if not tuned['verified']:
            raise HostError(f'the rig did not confirm {khz(dial)} kHz and its mode')

    def _park(self, stack, channel_id):
        arbiter = self.station.arbiter
        arbiter.park(stack.protocol)
        # Parked at the arbiter, nothing new can claim a contact; one that landed
        # first keeps its link and the move is off.
        if (arbiter.contact_protocol == stack.protocol or stack.protocol in arbiter.active_protocols()
                or stack.session.contact is not None or not stack.session.idle):
            arbiter.unpark(stack.protocol)
            stack.session.arm(True)
            raise HostError('a call landed while leaving; move cancelled')
        stack.session.park(channel_id)
        if stack.ptc is not None and not stack.ptc.hold_calls():
            self.say('the PTC did not confirm its scanner hold; the arbiter still refuses its keying')

    def _unpark(self, stack, channel):
        try:
            stack.session.unpark(channel)
            if stack.ptc is not None:
                stack.ptc.release_calls()
        except PtcError as error:
            self.lost(stack.protocol, error)
            return False
        except (ValueError, HostError, TimeoutError, OSError) as error:
            with suppress(ValueError, HostError, TimeoutError, OSError):
                stack.session.park(channel.id)
            self.paused = f'{stack.protocol} did not start listening on {channel.id} ({error}); /band or /channel retries'
            self.say(self.paused)
            return False
        self.station.arbiter.unpark(stack.protocol)
        self.active, self._last, self.paused, self.waiting = stack, channel, None, None
        self._listening = self.clock()
        return True

    def tick(self, timeout=.1):
        advert = self.hop.advert
        travelling = self.advert_mail and advert and advert.stage
        if travelling == 'dwell' and self.announcer.network:
            # A call can use the dial during a long listening stop. The scanner restores it.
            travelling = not self.listener.away and self._scan_due(self.clock())
        if self.scanner and not travelling and self.scanner.tick(self):
            if timeout:
                time.sleep(min(timeout, .05))
            return
        self.report_talk.tick()
        if self.air is not None:
            self.air.tick(self._on_air)
        if self.listener is not None:
            self.listener.poll()
        if self.prober is not None:
            self.prober.poll()
            # Hold the ID before a closing session gets its next turn.
            if self.prober.invited is not None and self.prober.invited[2] == self.listener.dial_hz:
                (peer, names, _), self.prober.invited = self.prober.invited, None
                self._wait_here(peer, names)
        for stack in list(self.stacks.values()):
            if self.stacks.get(stack.protocol) is not stack:
                continue
            try:
                session = stack.session
                # Disconnect retires transfers before a MOVE can be answered.
                if self.prober is not None and session.contact is not None and not session._dropped:
                    self._change_blocked = not session.can_change_modem
                session.tick(timeout if stack is self.active else 0)
                if self.listener is not None and stack.session.steps is None and not stack.session.beacon_pending:
                    stack.session.operator_send = False
            except Exception as error:
                self.lost(stack.protocol, error)
        if self.listener is not None:
            for protocol in list(self.listener.failed):
                self.lost(protocol, self.listener.failed.pop(protocol))
        if self.runtimes is not None:
            self._supervise()
            self._finish_leaving()
            self._overload()
        if self.active is None and self.waiting is not None and self.waiting.protocol in self.stacks:
            try:
                self.move(self.waiting)
            except (ValueError, HostError, OSError, RigError) as error:
                self.say(f'error: {error}')
            except PtcError as error:
                self.lost('pactor', error)
        for stack in self.stacks.values():
            if stack.session.contact is not None and stack.session.peer:
                self._parted = base_call(stack.session.peer), self.clock()
                self._send_again(stack.session)
            elif stack.session.unsent is not None:
                (call, lines, bare), stack.session.unsent = stack.session.unsent, None
                before = (self._unsent.pop(call, None) or (None,))[0]
                kept = None if lines is before is None else [*(before or ()), *(lines or ())]
                self._unsent[call] = kept, bare, self.clock()
        for call in [call for call, (_, _, at) in self._unsent.items() if self.clock() - at >= AGAIN_S]:
            self._give_up(call)
        if self.listener is not None:
            try:
                self._follow()
            except (ValueError, HostError, OSError, RigError) as error:
                self.say(f'not following: {error}')
        if self.air is not None:
            self.air.refresh(self._on_air)
        self._observe()
        if self._deferred is not None and not self._stepping():
            line, self._deferred = self._deferred, None
            self.command(line)
        try:
            if self.following is None:
                self._hop_tick()
        except (ValueError, HostError, TimeoutError, OSError, RigError) as error:
            self.say(f'hop step cancelled: {error}')
        except PtcError as error:
            self.lost('pactor', error)

    def _send_again(self, session):
        """The other station is back, by whatever modem: give it what it did not get."""
        if session.drafting or (left := self._unsent.pop(base_call(session.peer), None)) is None:
            return
        lines, bare, _ = left
        session.client.terminal_seen |= bare
        for line in lines or ():
            self.say(f'sending again: {line}')
            self.command(line)

    def _give_up(self, call):
        """Say what was kept for a station that has not come back."""
        for line in self._unsent.pop(call)[0] or ():
            self.say(f'not sent to {call}: {line}')

    def _keep(self, line):
        """Keep a line typed after the link was lost, for a station that is likely to be back."""
        call = next(reversed(self._unsent), None)
        if call is None:
            return False
        lines = self._unsent[call][0]
        if lines is None or not (lines or call == self.awaited() or self.parted(call) and self._knows(call)):
            return False
        lines.append(line)
        self.say(f'not linked; kept for {call}, if it is back within {AGAIN_S // 60} min')
        return True

    def contact_up(self, *, other_than=None):
        """Whether a contact is still open, optionally excluding one station."""
        peer = base_call(other_than) if other_than is not None else None
        for stack in self.stacks.values():
            session = stack.session
            if session.contact is not None and (peer is None or not session.peer or base_call(session.peer) != peer):
                return True
        return False

    def _knows(self, call):
        """Whether the station is known to run hfmodem."""
        peers = getattr(next(iter(self.stacks.values())).session, 'peers', None)
        return peers is not None and ((peer := peers.get(call)).probes or peer.marked)

    def parted(self, call):
        """Whether the last contact was with this station, up to a minute ago."""
        peer, at = self._parted
        return base_call(call) == peer and self.clock() - at <= PARTED_S

    def can_decline_move(self, call):
        """Whether we can ask the last peer to call back with auto-answer off."""
        return (self.parted(call) and not self._quitting and not quiet.on()
                and all(stack.session.transmit_refusal is None for stack in self.stacks.values()))

    def _silent(self):
        """The session whose hfmodem station has sent and taken nothing for a while. PACTOR hears from its
        station every cycle, or ends the link itself."""
        return next((s for mode, s in ((mode, stack.session) for mode, stack in self.stacks.items())
                     if CARRIED[mode].drop_silent and s.contact is not None and s.client.connected and s.steps is None
                     and s.client.clock() - s.client.active_at >= SILENT_S and self._knows(s.peer)), None)

    def silent(self):
        return base_call(session.peer) if (session := self._silent()) is not None else None

    def drop(self):
        """End the silent link here: its station calls us by a probe, so it has left it."""
        session = self._silent()
        self._dropped = base_call(session.peer), self.clock() + SILENT_S
        self._hold_ids()
        session.drop()

    def awaited(self):
        """The station whose call is due, or None."""
        if (following := self.following) is not None:
            return base_call(following[0]) if self.clock() < following[-1] else None
        call, until = self._dropped
        return call if self.clock() < until else None

    def _hold_ids(self):
        for stack in self.stacks.values():
            stack.session.awaited = self.awaited

    def quit(self):
        """Every session closes, a linked one first so the IDs the others owe do not key over its
        contact, and the active one last; the first failure is raised."""
        self._quitting = True
        for call in list(self._unsent):
            self._give_up(call)
        self.restarts.clear()
        failure = None
        for stack in sorted(self.stacks.values(),
                            key=lambda s: (not s.session.client.connected, s is self.active)):
            try:
                stack.session.quit()
            except BaseException as error:
                failure = failure or error
        if self.air is not None:
            self.air.finish()
        if failure is not None:
            raise failure

    # -- beacon hopping ---------------------------------------------------------

    @staticmethod
    def _minutes(minutes):
        if minutes < LEAST_INTERVAL_MINUTES:
            raise ValueError(f'beacons are at least {LEAST_INTERVAL_MINUTES} min apart')
        return minutes

    def set_hop(self, words):
        """`/beacon hop [auto] [BANDS] [MODE] [every N]`."""
        auto, named, protocol, minutes = hop_words(words, HOP_USAGE, PROTOCOLS)
        if not (named or auto):
            raise ValueError(f'name the bands: {HOP_USAGE}')
        if minutes is not None:
            self._minutes(minutes)
        for mode, carrier in CARRIED.items():
            if (self.listener is not None and carrier.shared_beacon
                    and protocol in (None, mode) and mode not in self.stacks):
                if mode not in self._missing_beacons:
                    self.say(f'{mode} is not running; hopping continues with the other protocols')
                    self._missing_beacons.add(mode)
                protocol = None
        if protocol is not None and protocol not in self.stacks:
            raise ValueError(f'{protocol} is not running')
        shared = self._shared(protocol)
        running = [p for p in PREFIX if shared or p in self.stacks and protocol in (None, p)]
        if protocol is not None:
            beaconing((protocol,))
        channels = []
        for band in named or bands():
            here = [c for c in (self._channel(p, band) for p in running) if c is not None]
            if not here and named:
                raise ValueError(f'no running chat has a channel on {band} m')
            channels += here
        if not channels:
            raise ValueError('no running chat has a channel on those bands')
        if minutes is not None:
            self.beacon_min = min(self.beacon_min, minutes)
        self.failed_bands -= set(named)
        if self.listener is not None:
            self._finish_ids()
        self._end_broadcast_hold('the hop')
        hop = self.hop
        hop.channels, hop.auto, hop.protocol = tuple(channels), auto, protocol
        hop.minutes = minutes or max(DEFAULT_DWELL_MINUTES, self.beacon_min)
        hop.index, hop.held, hop.paused, hop.due = 0, False, None, self.clock()
        hop.pending.clear()
        if self.active is not None and self.active.session.beacon:
            self.active.session.set_beacon(None)
        hop.advert = None
        self.say(f'beacon hopping {self._hop_kind()}: {", ".join(c.id for c in channels)}, '
                 f'every {hop.minutes} min; beacons on arrival once the channel is clear; /beacon off stops')

    def _end_broadcast_hold(self, purpose):
        for stack in self.stacks.values():
            stack.session.end_broadcast_hold(purpose)

    def _hop_kind(self):
        kind = 'auto' if self.hop.auto else 'rotation'
        return kind if self.hop.protocol is None else f'{kind}, {self.hop.protocol} only'

    def _channel(self, protocol, band):
        try:
            return self.lookup(PREFIX[protocol] + str(band))
        except ValueError:
            return None

    def _hop_off(self):
        hop = self.hop
        hop.pending.clear()
        if not hop.channels:
            return
        advert, hop.advert = hop.advert, None
        hop.channels, hop.paused = (), None
        if advert is None:
            self.say('beacon hopping off')
            return
        self.say('advertising off')
        if advert.stage is not None and self.channel != self.home:
            for session in self._trip_sessions(advert):
                if session.beacon_pending:
                    session.stop()
                session.end_broadcast_hold('advertising off')
            try:
                self.move(self.home)
            except (ValueError, HostError, OSError, RigError) as error:
                self.say(f'staying on {self.channel.id}: {error}')

    def _hold_hop(self):
        """An operator command that left the session busy holds the hop until it is over."""
        if self.hop.channels and self.active is not None and self._busy(pending=True):
            self.hop.held = True
            self.hop.pending.clear()

    def _stepping(self):
        """The hop's arrival beacon is waiting for a clear channel or going out."""
        if self._arrival and self.active is not None:
            stacks = self.stacks.values() if self.listener is not None else [self.active]
            self._arrival = bool(self.hop.pending) or any(
                stack.session.beacon_pending or stack.session.intent == 'beacon' for stack in stacks)
        else:
            self._arrival = False
        return self._arrival

    def _shared(self, protocol):
        return [m for m in self.stacks if protocol in (None, m)
                and (CARRIED[m].shared_beacon or self.listener is not None and CARRIED[m].beacons)]

    def _candidates(self):
        shared = self._shared(self.hop.protocol)
        return [c for c in self.hop.channels if (c.protocol in self.stacks or shared)
                and c.band not in self.failed_bands]

    def _busy(self, *, pending=False):
        """Linked, calling, keyed or with an ID owed on the dial of the last contact;
        with `pending`, also a beacon still waiting to go."""
        if self.listener is not None:
            return any(not link.closed for link in self.listener.incoming.values()) or any(
                       s.session.client.connected or s.session.contact is not None
                       or s.session.steps is not None or s.session._closing_dial is not None or not s.session.idle
                       or s.session.line_state() is True or pending and s.session.beacon_pending
                       for s in self.stacks.values())
        session = self.active.session
        return (session.client.connected or session.contact is not None or session.steps is not None
                or not session.idle or session.line_state() is True or pending and session.beacon_pending)

    def _hop_tick(self):
        hop, now = self.hop, self.clock()
        if not hop.channels or hop.paused or self.active is None:
            return
        if hop.advert is not None and hop.advert.stage is not None:
            self._trip_tick(now)
            return
        if hop.held:
            if not self._busy(pending=True):
                hop.held, hop.due = False, now + hop.minutes * 60
            return
        if hop.advert is not None:
            self._trip_start(now)
            return
        if hop.pending:
            self._hop_beacon()
            return
        if now < hop.due:
            return
        hop.due = now + hop.minutes * 60
        if self._busy():
            self.say(f'hop step deferred {hop.minutes} min: a link, call or transmission is up')
            return
        candidates = self._candidates()
        if not candidates:
            hop.paused = 'no hop channel is left; /beacon hop names them again'
            self.say(hop.paused)
            return
        target, why = self._pick(candidates, now)
        self.say(f'hop to {target.id}: {why}')
        if target.id != self.channel.id:
            self.move(target)
            if self.active is None or self.channel.id != target.id:
                return
        if now - hop.beacons.get(target.id, float('-inf')) >= self.beacon_min * 60:
            shared = self._shared(hop.protocol)
            if self.listener is None:
                hop.pending = [target.protocol]
            else:
                hop.pending = sorted(shared, key=lambda mode: mode != target.protocol)
            self._hop_beacon()
            hop.beacons[target.id] = now
            hop.evidence.append(hop_score.Evidence(now, target.id, 'beacon'))
            self._arrival = True

    def _hop_beacon(self):
        if self._busy(pending=True):
            return
        mode = self.hop.pending.pop(0) if self.hop.pending else None
        if mode not in self.stacks:
            return
        session = self.stacks[mode].session
        if CARRIED[mode].rendered_beacon:
            from .chat_geometry import fits
            if not any(fits(self.channel, item.form) for item in CARRIED[mode].announcements):
                self.say(f'{mode} scheduled beacon skipped on {self.channel.id}: no form fits')
                return
        if CARRIED[mode].shared_beacon:
            from .chat_geometry import placement
            warnings = placement(self.channel, CARRIED[mode].calling_form, session.flow.dial)
            if warnings:
                self.say(f'{mode} scheduled beacon skipped on {self.channel.id}: {"; ".join(warnings)}')
                return
        if self.listener is not None:
            session.operator_send = False
        session.beacon_now()

    def _pick(self, candidates, now):
        hop = self.hop
        if not hop.auto:
            ids = [c.id for c in hop.channels]
            for _ in ids:
                channel = hop.channels[hop.index % len(ids)]
                hop.index += 1
                if channel in candidates:
                    return channel, 'next in rotation'
        choice = hop_score.choose(candidates, self._evidence(now), now, self._visits(now), current=self.channel.id)
        return next(c for c in candidates if c.id == choice.channel), choice.reason

    def _evidence(self, now):
        hop = self.hop
        while self.spots:
            hop.evidence += hop_score.spotted(self.spots.popleft(),
                                              lambda mode, band: getattr(self._channel(MODES[mode], band), 'id', None))
        ongoing = ([hop_score.Evidence(self._listening, self.channel.id, 'listen', seconds=now - self._listening)]
                   if self._listening is not None and self.active is not None else [])
        return hop.evidence + ongoing

    def _visits(self, now):
        return {**self.hop.visits, **({self.channel.id: now} if self.active is not None else {})}

    def hop_status(self):
        hop, now = self.hop, self.clock()
        if hop.advert is not None:
            self.advert_status()
            return
        if not hop.channels:
            self.say('Beacon hopping: off')
            return
        state = (f'paused: {hop.paused}' if hop.paused else 'held by an operator contact' if hop.held
                 else f'next step in {max(0, hop.due - now):.0f} s')
        self.say(f'Beacon hopping {self._hop_kind()} every {hop.minutes} min: {state}')
        candidates = self._candidates()
        if hop.auto and candidates:
            choice = hop_score.choose(candidates, self._evidence(now), now, self._visits(now), current=self.channel.id)
            for rating in choice.ratings:
                self.say(f'  {rating.channel}: {rating.reason}')
            self.say(f'  pick {choice.channel}: {choice.reason}')
        for channel in hop.channels:
            if channel not in candidates:
                self.say(f'  {channel.id}: out of the hop until named again')

    # -- home and advertising trips ---------------------------------------------

    def _calling_dials(self):
        return {c.calling_hz for band in bands() for p in PREFIX if (c := self._channel(p, band)) is not None}

    def _home_text(self):
        return f'{khz(self.home.dial_hz)} kHz USB ({self.home.band} m)'

    def set_home(self, words):
        """`/home [HZ]`: name the home dial, and go there unless a trip or contact holds the station."""
        if not words:
            self.say(f'home {self._home_text()}' if self.home is not None else 'no home dial; /home HZ names one')
            return
        if len(words) != 1 or not words[0].isdigit():
            raise ValueError('/home [HZ]: the home USB dial in Hz')
        dial = int(words[0])
        if dial in self._calling_dials():
            raise ValueError(f'{khz(dial)} kHz is a calling frequency; home is a dial off them')
        self.home = home_channel(dial)
        self.say(f'home {self._home_text()}')
        advert = self.hop.advert
        if self.listener is not None and (advert is None or advert.stage is None) and self.channel != self.home:
            try:
                self.move(self.home)
            except HostError as error:
                self.say(f'staying here for now: {error}')

    def _mail_channel(self, dial, *, calling=False):
        from .mailgate import band
        metres = band(dial)
        if calling and dial == CALLING_HZ.get(metres):
            return builtin(f'vchat{metres}')
        channel = replace(self.home, id=f'mail-{dial}', band=metres, dial_hz=dial, calling_hz=dial,
                          slots=(), saved_slots=(), spacing_hz=3000, slot_width_hz=3000)
        return replace(channel, saved_slots=tuple((n, hz) for n, hz in channel.slot_dials
                                                  if channel.contains_span(hz, hz + 3000)))

    def advertise(self, words, line):
        """`/advertise BANDS [MODE ...] [every N] [dwell S]`, `text TEXT|default`, `off` or `status`."""
        if self.listener is None:
            raise HostError('advertising trips run on the multimode listener')
        if words is None:
            words = ['sabir']
        if words in ([], ['status']):
            self.advert_status()
            return
        if words == ['off']:
            if self.hop.advert is None:
                self.say('advertising is off')
            self._hop_off()
            return
        if words[:1] in (['mail'], ['names']):
            if words[1:] not in (['on'], ['off']):
                raise ValueError('/advertise mail on|off or /advertise names on|off')
            if self.hop.advert and self.hop.advert.stage:
                raise ValueError('stop the advertising trip first with /advertise off')
            on = words[1] == 'on'
            if on:
                if not self.announcer:
                    raise ValueError('start the listener with mail answering')
                self.announcer.check()
            if words[0] == 'mail':
                if self.advert_mail and not on and self.hop.advert:
                    self._hop_off()
                self.advert_mail = on
                if not on:
                    self.advert_names = False
            else:
                if on and not self.advert_mail:
                    raise ValueError('use /advertise mail on first')
                self.advert_names = on
            self.say(f'advertising {words[0]} {words[1]}')
            return
        if words[:1] == ['text']:
            text = line.split(None, 2)[2].strip() if len(words) > 1 else ''
            if not text:
                self.say(f'advertising text: {self.advert_text or "the default"}')
            elif text == 'default':
                self.advert_text = None
                self.say('advertising text: the default, built from the home dial and the board')
            elif '<GW:' in text or '<GWM:' in text:
                raise ValueError('GW and GWM tags are reserved for /advertise mail')
            elif not text.isprintable():
                raise ValueError('the advertising text is one printable line')
            else:
                self.advert_text = text
                self.say(f'advertising text: {text}')
            return
        named, chosen, minutes, dwell = advertise_words(words, self.lookup if self.advert_mail else None)
        if self.home is None:
            raise HostError('advertising needs a home dial: /home HZ, or launch with --dial')
        network = self.announcer.network if self.advert_mail else None
        if network:
            dials = network.dials or carrier_dials(self.home.band, named)
            named = [self._mail_channel(dial, calling=not network.dials) for dial in dials]
            chosen = tuple(dict.fromkeys(('sabir', *chosen)))
            minutes = minutes or 30
        elif self.advert_mail:
            named = [self._mail_channel(d) if isinstance(d, int) and d >= 1000000 else d for d in named]
        if not named:
            raise ValueError(f'name the bands: {ADVERTISE_USAGE}')
        if self.advert_mail:
            for mode in chosen:
                if mode not in REPORTS:
                    raise ValueError(f'{mode} has no mail announcement frame')
        else:
            for mode in chosen:
                self._running(mode)
            beaconing(chosen)
        modes = self._advert_modes(chosen)
        if not modes:
            raise HostError(f'no mode that is on has a beacon; on now: {self._on_now()}')
        visited, channels = self._visited(modes), []
        for band in named:
            if isinstance(band, Channel):
                channels.append(band)
                continue
            here = [c for c in (self._channel(p, band) for p in PREFIX) if c is not None]
            if not any(c.protocol in visited for c in here):
                raise ValueError(f'no calling channel on {band} m for {", ".join(visited)}')
            channels += here
        if self.advert_mail:
            channels = list({c.calling_hz: c for c in channels}.values())
        stops = [c for c in channels if self.advert_mail or c.protocol in visited]
        minutes = self._minutes(minutes) if minutes is not None else ADVERTISE_MINUTES
        self.beacon_min = min(self.beacon_min, minutes)
        self.failed_bands -= {c.band for c in channels}
        self._finish_ids()
        self._end_broadcast_hold('advertising')
        hop = self.hop
        last, ended = (hop.advert.last, hop.advert.ended) if hop.advert is not None else (None, None)
        under_way = hop.advert if hop.advert is not None and hop.advert.stage is not None else None
        if under_way is None:
            hop.pending.clear()
        else:
            self.say('the trip under way goes on; the new stops start with the next trip')
        hop.advert = under_way or Advert()
        hop.advert.modes, hop.advert.dwell = chosen, SLOT_WAIT_S if dwell is None else dwell
        hop.advert.last, hop.advert.ended = last, ended
        hop.channels, hop.auto, hop.protocol, hop.minutes = tuple(channels), False, None, minutes
        if network:
            network.trip_dials = dials
        hop.index, hop.held, hop.paused = 0, False, None
        if under_way is None:
            hop.due = self.clock()
        self.say(f'advertising from home {self._home_text()} every {minutes} min: '
                 f'{", ".join(c.id for c in stops)} in {", ".join(modes)}, listening {hop.advert.dwell:.0f} s '
                 'at each stop; trips go once nothing is linked, pending or typed; /advertise off stops')

    def _advert_modes(self, chosen):
        """The modes a trip sends in now: those the operator chose for it, or every one, that are on."""
        if self.advert_mail:
            if chosen:
                return list(chosen)
            return [m for m in self.on if m in REPORTS and CARRIED[m].broadcasts]
        return [mode for mode in chosen or CARRIED if mode in self.on and CARRIED[mode].beacons]

    def _visited(self, modes):
        if self.advert_mail:
            return list(PREFIX)
        return [p for p in PREFIX if p in modes] or list(PREFIX)

    def advert_status(self):
        hop, advert, now = self.hop, self.hop.advert, self.clock()
        home = f'home {self._home_text()}' if self.home is not None else 'no home dial (/home HZ)'
        if self.advert_mail:
            self.say('Mail announcements on, waiting calls ' + ('on' if self.advert_names else 'off'))
        if advert is None:
            self.say(f'Advertising: off; {home}')
            return
        state = (f'paused: {hop.paused}' if hop.paused else
                 f'on a trip, {STAGES[advert.stage]} on {advert.stop.id if advert.stop else self.channel.id}'
                 if advert.stage is not None else
                 f'next trip in {max(0., hop.due - now) / 60:.0f} min'
                 + (f', waiting while {advert.waiting}' if advert.waiting else ''))
        modes = self._advert_modes(advert.modes)
        stops = [c.id for c in hop.channels if self.advert_mail or c.protocol in self._visited(modes)]
        self.say(f'Advertising every {hop.minutes} min from {home}: {", ".join(stops)} '
                 f'in {", ".join(modes) or "no mode, for none that is on has a beacon"}; {state}')
        self.say('  last trip: ' + (f'{(now - advert.ended) / 60:.0f} min ago: {advert.last}'
                                    if advert.last is not None else 'none yet'))

    def _mail_busy(self):
        return self.listener.pending or any(s.busy() for s in self.listener.services.values())

    def _scan_due(self, now):
        return self.advert_mail and int(now // 60) % 60 in self.announcer.scans

    def _trip_blocked(self):
        """Why a due trip may not leave home now, or None."""
        if self._mail_busy():
            return 'a call or transfer is in progress'
        if self.typing():
            return 'a line is half typed at the console'
        if self._busy(pending=True):
            return 'a link, call or transmission is up'
        if any(s.session.broadcast.active or s.session.broadcast.waiting is not None
               or getattr(s.session.broadcast, 'selected', None) is not None for s in self.stacks.values()):
            return 'a broadcast is under way'
        if self._deferred is not None or self.waiting is not None or self.restarts:
            return 'a command or restart is waiting'
        if not self._advert_modes(self.hop.advert.modes):
            return 'no mode that is on has a beacon'
        return None

    def _trip_start(self, now):
        hop, advert = self.hop, self.hop.advert
        network = self.announcer.network if self.advert_mail else None
        listen_only = now < hop.due
        if listen_only and (not network or not network.away(now, self.announcer.scans)):
            return
        why = self._trip_blocked()
        if self.advert_mail and not why:
            minimum = self.station.cfg.beacon.min_interval_min * 60
            if not listen_only and now < self.last_mail_trip + minimum:
                hop.due = self.last_mail_trip + minimum
                return
            if self._scan_due(now):
                why = 'ALE is scheduled'
            elif not network and self.home.dial_hz in self._calling_dials() | {c.calling_hz for c in hop.channels}:
                why = 'choose a home dial off the calling frequencies'
            else:
                why = self.announcer.prepare(self.home, self.on, self.advert_names, listening=listen_only)
        if why is not None:
            if why != advert.waiting:
                self.say(f'advertising trip waits: {why}')
            advert.waiting = why
            if not listen_only:
                hop.due = now + TRIP_RETRY_S
            return
        visited = self._visited(self._advert_modes(advert.modes))
        if network:
            stops = hop.channels
            advert.listening = listen_only
        elif self.advert_mail:
            stops = [c for c in hop.channels if c.band not in self.failed_bands and self._permitted_modes(c)]
        else:
            stops = [c for c in self._candidates() if c.protocol in visited]
        if not stops:
            hop.paused = 'no stop is left; /advertise names the bands again'
            self.say(hop.paused)
            return
        if self.advert_mail and not listen_only:
            self.last_mail_trip = now
        advert.waiting, advert.started, advert.report, advert.stops = None, now, [], list(stops)
        advert.busy = advert.reached = False
        if not listen_only:
            hop.due = now + (network.interval * hop.minutes / 30 if network else hop.minutes * 60)
        self.say(f'advertising trip: {", ".join(c.id for c in stops)}, then home')
        self._next_stop(now)

    def _permitted_modes(self, stop):
        modes = self._advert_modes(self.hop.advert.modes)
        if self.advert_mail:
            network = self.announcer.network
            if not network or network.dials:
                return modes

            def fits(channel, mode):
                return mail_carriers.fits(self.station.cfg, channel, mode,
                                          identity=self.station.arbiter.identity, call=self.listener.mycall)

            calling = vara_channel(stop.band) if stop.calling_hz == SEPARATE_HZ.get(stop.band) else None
            return [mode for mode in modes if fits(stop, mode) and not (calling and fits(calling, mode))]
        return modes

    def _trip_tick(self, now):
        hop, advert = self.hop, self.hop.advert
        network = self.announcer.network if self.advert_mail else None
        time_up = network and (now >= hop.due or advert.listening and not network.away(now, self.announcer.scans))
        if self._mail_busy():
            advert.clear_since = None
            return
        if (time_up or self._scan_due(now) or self.advert_mail and not self.announcer.current(self.home, self.on)) and (
                advert.stage in ('announce', 'beacon', 'broadcast', 'dwell') and not self._caller()):
            if self._busy(pending=True) or any(s.broadcast.active for s in self._trip_sessions(advert)):
                return
            for session in self._trip_sessions(advert):
                session.broadcast.polite = False
                session.end_broadcast_hold('the return home')
            hop.pending.clear()
            if not time_up:
                advert.report.append('returning for ALE' if self._scan_due(now) else 'mail answering changed')
            self._trip_over(now, home=True)
            return
        if hop.held:
            if self._busy(pending=True):
                return
            hop.held = False
            advert.report.append(f'{advert.stop.id}: cut short by a command at the console')
            self._next_stop(now)
            return
        if advert.stage == 'answering' or advert.stage != 'home' and self._caller():
            self._answering(now)
            return
        if self.typing():
            advert.clear_since = None
            return
        if advert.stage == 'announce':
            self._trip_announce(now)
        elif advert.stage == 'beacon':
            self._trip_beacons(now)
        elif advert.stage == 'broadcast':
            self._trip_broadcasts(now)
        elif advert.stage == 'dwell' and now >= advert.until and not self._hearing(now):
            self._next_stop(now)
        elif advert.stage == 'home':
            self._trip_home(now)

    def _hearing(self, now):
        """Whether a transmission is being received here, or has just ended and may still be read."""
        advert = self.hop.advert
        if self.air is None or self.air.failed or now - advert.until >= CLEAR_WAIT_S:
            return False
        if self.air.receiving is not None:
            if advert.hearing is None:
                self.say(f'staying on {advert.stop.id} until the signal there ends')
            advert.hearing = now, len(self.heard)
            return True
        if advert.hearing is None:
            return False
        ended, rows = advert.hearing
        return now - ended < READ_WAIT_S and len(self.heard) == rows

    def _trip_sessions(self, advert):
        return [self.stacks[m].session for m in self._advert_modes(advert.modes) if m in self.stacks]

    def _beacon_time(self, mode):
        session = self.stacks[mode].session
        return getattr(session, 'hopping', None) and session.hopping.last_tx.get(session.flow.band)

    def _caller(self):
        return any(not link.closed for link in self.listener.incoming.values()) or any(
            s.session.contact is not None or s.session.client.connected for s in self.stacks.values())

    def _next_stop(self, now):
        hop, advert = self.hop, self.hop.advert
        while advert.stops:
            stop = advert.stops.pop(0)
            try:
                self.move(stop)
            except (ValueError, HostError, OSError, RigError) as error:
                advert.report.append(f'{stop.id}: not reached ({error})')
                continue
            modes = [] if advert.listening else self._permitted_modes(stop)
            if self.advert_mail:
                advert.stop, advert.stage, advert.until = stop, 'announce', now + CLEAR_WAIT_S
                advert.sending, advert.broadcast = modes, []
                advert.transmission = advert.clear_since = None
                return
            modes.sort(key=lambda mode: mode != stop.protocol)
            advert.stop, advert.stage, advert.until = stop, 'beacon', now + CLEAR_WAIT_S
            advert.before = {mode: self._beacon_time(mode) for mode in modes}
            advert.sending, advert.broadcast, advert.broadcasting, advert.hearing = [], [], None, None
            hop.pending[:] = modes
            hop.beacons[stop.id] = now
            self._arrival = True
            return
        self._trip_over(now, home=True)

    def _trip_announce(self, now):
        from ..station.arbiter import BurstInvalidated, Refused
        from .vchat import BEACON_CLEAR_S

        advert = self.hop.advert
        stop, listener = advert.stop, self.listener
        if self._busy(pending=True) or (self.prober and self.prober.pending()):
            advert.clear_since = None
            return
        if not advert.sending:
            advert.report.append(f'{stop.id}: mail {", ".join(advert.broadcast) or "not sent"}')
            dwell = advert.dwell if advert.broadcast else 0
            if network := self.announcer.network:
                stops = len(advert.stops) + 1
                if network.away(now, self.announcer.scans):
                    dwell = network.remaining(now, self.announcer.scans) / stops
                dwell = min(dwell, (self.hop.due - now) / stops)
            advert.stage, advert.until = 'dwell', now + dwell
            return
        mode = advert.sending[0]
        key = (stop.calling_hz, mode)
        minimum = self.station.cfg.beacon.min_interval_min * 60

        def finish(reason=None):
            if reason:
                self.say(f'{mode} mail announcement skipped on {stop.id}: {reason}')
            else:
                advert.broadcast.append(mode)
                advert.reached = True
            advert.sending.pop(0)
            advert.transmission = advert.clear_since = None
            advert.until = self.clock() + CLEAR_WAIT_S

        if advert.transmission is None:
            last = self._beacon_time(mode) if mode in self.stacks else None
            if (last is not None and last < advert.started and now < last + minimum
                    or now < self.mail_sent.get(key, float('-inf')) + minimum):
                return finish('sent recently')
            advert.transmission = CARRIERS[mode].prepare(listener, stop, self.announcer.notice)
            advert.frame, advert.due = 0, None
        tx = advert.transmission
        if not tx or not mail_carriers.in_filter(listener, tx.form):
            return finish('no form fits the channel, filter and key limit')
        if not advert.frame and now >= advert.until:
            advert.busy = True
            return finish('channel stayed busy')
        if advert.frame and advert.due - now > .65:
            return
        if listener.occupied(tx.form) is not None:
            advert.clear_since = advert.due = None
            if advert.frame:
                finish('busy between frames')
            return
        if advert.clear_since is None:
            advert.clear_since = now
        if not advert.frame and now - advert.clear_since < BEACON_CLEAR_S:
            return
        if tx.slot_s:
            if advert.due is None:
                advert.due = ((now + .3 - tx.start_s) // tx.slot_s + 1) * tx.slot_s + tx.start_s
            if advert.due - now > .65:
                return
            if advert.due - now < .2:
                return finish('missed the next slot')
        end = (advert.due or now) + tx.duration - advert.frame * tx.slot_s
        if self.announcer.network and end > self.hop.due:
            return finish('not enough time before the next trip')
        if any(m % 60 in self.announcer.scans for m in range(int(now // 60), int(end // 60) + 1)):
            return finish('ALE is due')

        def admit():
            if (self.hop.advert is not advert or advert.stage != 'announce' or not self.advert_mail
                    or self._caller() or self._mail_busy() or self._scan_due(self.clock())
                    or quiet.on() or self._quitting or (self.prober and self.prober.pending())
                    or not mail_carriers.in_filter(listener, tx.form)
                    or not self.announcer.current(self.home, self.on) or self.typing()
                    or listener.dial_hz != stop.calling_hz or listener.channel != stop
                    or any(getattr(s.session, 'transmit_refusal', None) or getattr(s.session, '_band_fault', False)
                           for s in self.stacks.values())
                    or not mail_carriers.allowed(self.station.cfg, stop, tx.form)):
                raise Refused('station or channel changed')

        try:
            admit()
            if not mail_carriers.send(listener, stop, tx, advert.frame, advert.due, admit, self.clock):
                if advert.frame:
                    finish('channel changed between frames')
                advert.clear_since = advert.due = None
                return
        except (Refused, BurstInvalidated, RigError, OSError) as error:
            return finish(str(error))
        self.mail_sent[key] = self.clock()
        if mode in self.stacks and (hopping := getattr(self.stacks[mode].session, 'hopping', None)):
            hopping.last_tx[stop.band] = self.mail_sent[key]
        advert.frame += 1
        if advert.frame == len(tx.frames):
            self.say(f'{stop.id}: {mode} mail announcement sent ({tx.seconds:.1f} s)')
            finish()
        else:
            advert.due += tx.slot_s

    def _trip_beacons(self, now):
        """One mode's beacon at a time, each once the channel is clear; a stop that stays busy is skipped."""
        hop, advert = self.hop, self.hop.advert
        waiting = [s for s in self._trip_sessions(advert) if s.beacon_pending]
        if waiting and now >= advert.until:
            for session in waiting:
                session.stop()
            hop.pending.clear()
            advert.report.append(f'{advert.stop.id}: busy for {CLEAR_WAIT_S} s, skipped')
            advert.busy = True
            self.say(f'{advert.stop.id} stayed busy; moving on')
            self._next_stop(now)
            return
        if waiting or self._busy(pending=True):
            return
        if hop.pending:
            mode = hop.pending[0]
            advert.until = now + CLEAR_WAIT_S
            try:
                self._hop_beacon()
            except (ValueError, HostError) as error:
                self.say(f'{mode} beacon not sent on {advert.stop.id}: {error}')
            return
        sent = [mode for mode, before in advert.before.items()
                if mode in self.stacks and self._beacon_time(mode) != before]
        if not sent:
            advert.report.append(f'{advert.stop.id}: no beacon went out, skipped')
            advert.stage, advert.until = 'dwell', now
            return
        advert.sending = [mode for mode in sent if CARRIED[mode].broadcasts]
        advert.stage, advert.reached = 'broadcast', True
        self._trip_broadcasts(now)

    def advert_texts(self):
        """The trip broadcast's forms, longest first; each mode sends the first its frame carries."""
        sessions = [stack.session for stack in self.stacks.values()]
        core = next((s.bbs.core for s in sessions if getattr(getattr(s, 'bbs', None), 'core', None) is not None), None)
        if core is not None and not getattr(core, 'available', True):
            return []
        title = core.config.title if core is not None else 'BBS'
        games = ' '.join(name for _, name in core._available()) if core is not None else ''
        where = f'{self.home.dial_hz / 1000:.1f} USB'
        modes = ' '.join(mode.upper() for mode in self.stacks)
        board = f'{title} on {where}' + (f' · {games}' if games else '') + f' · {modes}'
        call = base_call(sessions[0].client.mycall)
        named = re.search(rf'(?<![A-Z0-9]){re.escape(call)}(?![A-Z0-9])', title.upper())
        forms = [board if named else f'{call} {board}', board, f'{title} {where} {modes}', f'{title} {where}']
        return ([self.advert_text] if self.advert_text else []) + forms

    def _trip_broadcasts(self, now):
        """After the beacons, each mode whose beacon went out broadcasts the home dial, one at a time."""
        advert = self.hop.advert
        if advert.broadcasting is not None:
            mode, advert.broadcasting = advert.broadcasting, None
            session = self.stacks[mode].session if mode in self.stacks else None
            if session is not None:
                broadcast = session.broadcast
                if broadcast.waiting is not None and now >= advert.until:
                    session.stop()
                    self.say(f'{mode} broadcast dropped on {advert.stop.id}: the channel stayed busy')
                elif broadcast.active or broadcast.waiting is not None or session.steps is not None:
                    advert.broadcasting = mode
                    return
                if broadcast.outcome == 'complete':
                    advert.broadcast.append(mode)
                broadcast.polite = False
                session.end_broadcast_hold('the advertising trip')
        if self._busy(pending=True):
            return
        if not advert.sending:
            sent = [mode for mode, before in advert.before.items()
                    if mode in self.stacks and self._beacon_time(mode) != before]
            advert.report.append(f'{advert.stop.id}: beacon {", ".join(sent)}; '
                                 f'broadcast {", ".join(advert.broadcast) or "none"}')
            advert.stage, advert.until = 'dwell', now + advert.dwell
            self.say(f'listening on {advert.stop.id} for {advert.dwell:.0f} s')
            return
        mode = advert.sending.pop(0)
        if mode not in self.on:
            return
        session = self.stacks[mode].session
        check = session.client.check_broadcast
        text = next((form for form in self.advert_texts() if not _refused(check, form)), None)
        if text is None:
            self.say(f'{mode} broadcast skipped: no form of the text fits its frame')
            return
        session.command('/all cf')
        session.broadcast.polite = True
        session.command(f'/all {text}')
        advert.broadcasting, advert.until = mode, now + CLEAR_WAIT_S

    def _answering(self, now):
        """A caller during a trip is answered where it called, then invited home; the trip ends after it."""
        hop, advert = self.hop, self.hop.advert
        linked = next((s.session for s in self.stacks.values()
                       if s.session.contact is not None and s.session.client.connected), None)
        if advert.stage != 'answering':
            hop.pending.clear()
            peer = getattr(linked, 'peer', None) or 'a caller'
            advert.stage, advert.linked_since, advert.invited, advert.reached = 'answering', now, None, True
            advert.report.append(f'{advert.stop.id}: answered {peer}')
            self.say(f'advertising trip: {peer} linked on {advert.stop.id}; answering here, then home')
        if linked is not None:
            generation = linked.client.link_generation
            if advert.invited == generation:
                return
            if (linked.steps is not None or linked.flow.qsy_phase is not None or linked.flow.qsy_receiving
                    or not linked.on_calling_channel()):
                # The link is still opening, or the caller's own QSY moves it first.
                advert.linked_since = now
                return
            if now - advert.linked_since < QSY_INVITE_S:
                return
            advert.invited = generation
            home = self.home.dial_hz if self.home.band == advert.stop.band else None
            try:
                linked.take_home(home)
            except HostError as error:
                self.say(f'{linked.peer} stays on {advert.stop.id}: {error}')
            return
        if self._caller() or self._busy(pending=True):
            return
        self._trip_over(now, home=True)

    def _trip_over(self, now, *, home=False):
        hop, advert = self.hop, self.hop.advert
        advert.last, advert.ended = '; '.join(advert.report) or 'nothing visited', now
        # The next trip is due N minutes after this one left, and never straight after it.
        if not (self.advert_mail and self.announcer.network) and advert.started + hop.minutes * 60 <= now:
            hop.due = now + hop.minutes * 60
        if advert.busy and not advert.reached:
            hop.due = min(hop.due, now + BUSY_TRIP_S)
        if home:
            advert.stage, advert.until = 'home', now
            self._trip_home(now)
            return
        advert.stage = advert.stop = None

    def _trip_home(self, now):
        hop, advert = self.hop, self.hop.advert
        if now < advert.until or self._busy(pending=True):
            return
        try:
            self.move(self.home)
        except (ValueError, HostError, OSError, RigError) as error:
            self.say(f'the way home failed: {error}; it is tried again in {TRIP_RETRY_S} s')
            advert.until = now + TRIP_RETRY_S
            return
        advert.stage = advert.stop = None
        self._arrival = False
        self.say(f'advertising trip over, home on {self._home_text()}: {advert.last}; '
                 f'next trip in {max(0., hop.due - now) / 60:.0f} min')

    def _left(self):
        """The listening span on the channel just left counts as evidence."""
        if self._listening is not None:
            now = self.clock()
            self.hop.evidence.append(hop_score.Evidence(self._listening, self._last.id, 'listen',
                                                        seconds=now - self._listening))
            self.hop.visits[self._last.id] = now
            self._listening = None

    def _observe(self):
        """Stations heard on our own dial, and links opened here, as hop evidence."""
        now = self.clock()
        for entry in self.heard[self._booked:]:
            obs = entry.observation
            if (self.announcer and self.announcer.network and obs and entry.live
                    and obs.frame_kind in ('beacon', 'rup-beacon')):
                self.announcer.network.beacon(obs.dial_hz)
            if obs is not None and obs.actionable and (channel := self._heard_on(entry)) is not None:
                self.hop.evidence.append(hop_score.Evidence(now, channel.id, 'heard', entry.call))
        self._booked = len(self.heard)
        linked = self.active is not None and self.active.session.contact is not None
        if linked and not self._linked:
            self.hop.evidence.append(hop_score.Evidence(now, self.channel.id, 'answer'))
        self._linked = linked

    def _leave(self, protocol):
        """`protocol` leaves the listener and the session; what it had is kept for its return."""
        stack = self.stacks.pop(protocol)
        self._mail_modes()
        session = stack.session
        self.kept[protocol] = dict(beacon=session.beacon, beacon_last=getattr(session, '_beacon_last', None),
                                   store=session.parking.store, hop=self.hop.protocol == protocol and CARRIED[protocol].shared_beacon)
        self.listener.drop(protocol)
        if self.kept[protocol]['hop']:
            self.hop.protocol = None
        if stack is self.active:
            self.active = self.stacks.get(self.channel.protocol) or next(iter(self.stacks.values()), None)
        return stack

    def _drop(self, protocol, why):
        if self.listener is not None:
            if protocol not in self.stacks:
                return None, None
            stack = self._leave(protocol)
            if not self.stacks:
                raise Stopped(f'{protocol} stopped ({why}) and no other protocol is running')
            self.say(f'{protocol} stopped: {why}; the session continues on {", ".join(self.stacks)}')
            return stack, None
        stack = self.stacks.pop(protocol, None)
        was_active = stack is not None and stack is self.active
        if stack is not None:
            self.station.arbiter.park(protocol)
        if was_active:
            self._left()
            self.active = None
        if not self.stacks:
            raise Stopped(f'{protocol} stopped ({why}) and no other protocol is running')
        other, = self.stacks
        self.say(f'{protocol} stopped: {why}; its channels leave the hop and the session continues on {other} alone')
        return stack, other

    def lost(self, protocol, why):
        """A stack that did not start, or whose owner stopped: the others carry the
        session, and with `runtimes` it comes back once the station is ready."""
        if self.runtimes is not None and self.listener is not None:
            if protocol in self.leaving and not self._quitting:
                self._turned_off(protocol)
                self.say(f'{protocol} is off')
            elif protocol in self.stacks and not self._quitting:
                self._leave(protocol)
                self.runtimes.retire(protocol)
                self._failed(protocol, why)
            return
        _, other = self._drop(protocol, why)
        if other is not None and self.active is None:
            band = self.channel.band
            try:
                self.move(self.lookup(PREFIX[other] + str(band)))
            except (ValueError, HostError, OSError, RigError) as error:
                self.paused = f'{other} has no channel on {band} m ({error}); /band or /channel moves'
                self.say(self.paused)

    # -- runtime supervision ------------------------------------------------------

    def _carrying(self):
        return (f'the session continues on {", ".join(self.stacks)}' if self.stacks
                else 'nothing receives meanwhile')

    def _nothing_running(self):
        if self.restarts:
            return f'no protocol is running; {", ".join(self.restarts)} restarts on its own'
        return f'no protocol is running; /mode {next(iter(self.kept), "vara")} on starts one'

    def _failed(self, protocol, why):
        """Count a failure of `protocol` and schedule its restart, unless it has failed too often."""
        now = self.clock()
        history = self.failures.setdefault(protocol, [])
        history[:] = [at for at in history if now - at < RESTART_WINDOW_S] + [now]
        if len(history) >= RESTART_LIMIT:
            self.say(f'{protocol} stopped: {why}; {len(history)} failures in {RESTART_WINDOW_S // 60} min, '
                     f'so it is not restarted again; /mode {protocol} on tries once more; {self._carrying()}')
            return
        delay = RESTART_BACKOFF_S[min(len(history), len(RESTART_BACKOFF_S)) - 1]
        self.restarts[protocol] = Restart(now + delay)
        self.say(f'{protocol} stopped: {why}; it restarts in {delay} s; {self._carrying()}')

    def _supervise(self):
        """Restart each protocol that is due, once nothing it might key is unsafe."""
        for protocol, restart in list(self.restarts.items()):
            now = self.clock()
            if now < restart.due:
                continue
            if restart.waiting == 'contact' and self._busy():
                continue
            unready = self.runtimes.unready()
            if unready is not None:
                if restart.waiting != unready:
                    restart.waiting = unready
                    self.say(f'{protocol} joins once the station is ready ({unready})' if restart.first else
                             f'{protocol} is not restarted yet: the station is not ready ({unready}); '
                             'nothing keys until it is, and the restart follows on its own')
                restart.due = now + READY_POLL_S
                continue
            if self._busy():
                # A modem that starts takes processor time from the one with the link.
                if restart.waiting != 'contact':
                    restart.waiting = 'contact'
                    self.say(f'{protocol} starts once the contact or call in progress is over')
                continue
            del self.restarts[protocol]
            try:
                stack = self.runtimes.start(protocol)
            except NotYet:
                restart.due = now + READY_POLL_S
                self.restarts[protocol] = restart
                continue
            except Exception as error:
                self._failed(protocol, f'{"it did not start" if restart.first else "its restart failed"} ({error})')
                continue
            self._rejoin(stack, first=restart.first)

    def _rejoin(self, stack, first=False):
        """A restarted stack takes the place, store, beacon and hop share its protocol had."""
        protocol, session = stack.protocol, stack.session
        kept = self.kept.pop(protocol, {})
        session.heard, session.operator = self.heard, self.operator
        store = kept.get('store')
        if store is not None and store is not session.parking.store and store.path == session.parking.store.path:
            session.parking.store.close()
            session.parking.store = store
        self.stacks[protocol] = stack
        self._mail_modes()
        order = list(dict.fromkeys(PROTOCOLS.values()))
        self.stacks = dict(sorted(self.stacks.items(), key=lambda item: order.index(item[0])))
        self._arrive(stack, self.channel)
        if self.active is None:
            self.active = self.stacks.get(self.channel.protocol) or stack
        if kept.get('hop') and self.hop.channels and self.hop.protocol is None:
            self.hop.protocol = protocol
        self.joined(stack)
        self.say(f'{protocol} {"started" if first else "restarted"} on {self.channel.id}; receiving {", ".join(self.stacks)}')
        if kept.get('beacon'):
            # Its cadence carries on from the last beacon it sent.
            session._beacon_last = kept['beacon_last']
            session.set_beacon(kept['beacon'])
