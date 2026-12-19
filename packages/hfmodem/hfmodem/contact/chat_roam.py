# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Chat sessions on one station, on a Listener all live, on a bare Station exactly one unparked.

On a `Listener` every receiver stays live and nothing parks: a move retunes the
one dial and every session arrives there. `/cq [MODE]`, `/beacon [now|force]
[MODE]` and `/call CALL [MODE]` send in the mode named, else the mode CALL was
last heard in, else the channel's. A protocol that stops is dropped and the
others carry the session. Given its `runtimes`, Roam restarts a protocol that
stopped on a failure after a short wait, once the keying line reads low and the
capture runs, with its beacon and hop place back; `RESTART_LIMIT` failures
within `RESTART_WINDOW_S` end that until `/restart MODE`. `/stop MODE` stops one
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

`/beacon hop BANDS [vara|pactor|ardop] [every N]` walks the channels of those bands,
VARA chat then PACTOR chat within each band. With no protocol named, ARDOP also
beacons wherever its FEC form fits; `ardop` alone visits both sets of channels.
`hop auto` lets `hop_score` pick. Each step is a
readback-confirmed move and beacons once the channel is clear, then listening
until the next step. Operator commands act at once and hold the hop until the
contact they start is over.
"""
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace
import time
from typing import Callable

from hfhost.ptc import PtcError

from ..core.rig import RigError
from . import hop_score
from .beacon_hop import DEFAULT_DWELL_MINUTES, LEAST_INTERVAL_MINUTES, band_number, hop_words
from .chat_channels import Channel, pchat_channel, vara_channel
from .chat_heard import validate as validate_heard
from .chat_names import OLD, current
from .vchat import HEARD_STALE_S, HostError, Session, base_call, call_options, callsign, khz

PREFIX = {'vara': 'vchat', 'pactor': 'pchat'}
#: Every name the operator may give a protocol.
PROTOCOLS = {'vara': 'vara', 'vchat': 'vara', 'pactor': 'pactor', 'pchat': 'pactor', 'ardop': 'ardop'}
PROTOCOLS |= {old: PROTOCOLS[new] for old, new in OLD.items() if new in PROTOCOLS}
HOP_USAGE = '/beacon hop [auto] BANDS [vara|pactor|ardop] [every MINUTES], bands named once'
#: PSKReporter's name for each protocol's chat.
MODES = {'VARAC': 'vara', 'SAFECOM': 'pactor'}
#: Operator commands that change shared state, and /quit, so they act with every session parked too.
OPERATOR = (['/away'], ['/back'], ['/auto'], ['/verbose'], ['/power'], ['/quit'])
TUNE_S = 8
#: Seconds before each automatic restart of a protocol that failed; the last repeats.
RESTART_BACKOFF_S = (2, 5, 15)
#: This many failures of one protocol within the window end its automatic restarts.
RESTART_LIMIT = 5
RESTART_WINDOW_S = 600
#: How often a restart waiting for the station to be ready looks again.
READY_POLL_S = 1


def builtin(ident):
    """`vchatBAND` or `pchatBAND`: the calling channel of that protocol on that band."""
    from .pchat import CALLING_HZ as PCHAT_HZ
    from .vchat import CALLING_HZ
    ident = current(ident)
    protocol = next((p for p, prefix in PREFIX.items()
                     if ident.startswith(prefix) and ident[len(prefix):].isdigit()), None)
    band = protocol and int(ident[len(PREFIX[protocol]):])
    if protocol == 'vara' and band in CALLING_HZ:
        return replace(vara_channel(band), id=ident)
    if protocol == 'pactor' and band in PCHAT_HZ:
        return replace(pchat_channel(band), id=ident)
    raise ValueError(f'no channel {ident}')


def bands():
    """Every band with a built-in chat channel, longest wavelength first."""
    from .pchat import CALLING_HZ as PCHAT_HZ
    from .vchat import CALLING_HZ
    return tuple(sorted({*CALLING_HZ, *PCHAT_HZ}, reverse=True))


@dataclass
class Hop:
    """The `/beacon hop` schedule and the evidence `hop auto` scores."""
    channels: tuple = ()
    auto: bool = False
    #: The selected beacon protocol, or None for each channel's mode plus ARDOP.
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


class Stopped(Exception):
    """No protocol is left running, so the console ends."""


@dataclass
class Restart:
    """A protocol on its way back after a failure."""
    due: float
    #: Why the station is not ready for it, as last said.
    waiting: str | None = None


class Unlent(HostError):
    """The arbiter is keying or holding for someone: the rig is fine, the move waits."""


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
                 beacon_min=DEFAULT_DWELL_MINUTES, runtimes=None):
        from ..station.listener import Listener
        self.listener = station if isinstance(station, Listener) else None
        if self.listener is not None:
            station = self.listener.station
        if channel.protocol not in (PROTOCOLS.values() if self.listener is not None else PREFIX):
            raise ValueError(f'{channel.id}: Roam carries {" and ".join(PREFIX)} channels only')
        self.station, self.say, self.lookup = station, say, lookup
        #: The session's record alone, not the screen: the operator's own command lines.
        self.log = log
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
        takes = [name for protocol, name in (('vara', 'VARA'), ('pactor', 'PACTOR'))
                 if protocol in self.stacks and 'mail' in self.stacks[protocol].session.link.profile.verified_services]
        if 0 < len(takes) < len(self.stacks):
            self.operator.vmail_on = ' and '.join(takes)
        self.active = None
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
        self._ardop_missing = False
        #: Starts, retires and vouches for each protocol's stack (listener_chat.open_chat), or None.
        self.runtimes = runtimes
        self.restarts = {}
        #: Recent failure times, and what each stopped protocol had, by protocol.
        self.failures, self.kept = {}, {}
        self._quitting = False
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
            return self.lookup(PREFIX[self.active.protocol] + str(flow.band))
        except ValueError:
            return flow.channel_plan

    def command(self, line):
        """One operator line; False ends the session."""
        words = line.split()
        if self.listener is not None:
            self.active = next((stack for stack in self.stacks.values() if stack.session.client.connected), self.active)
        if words[:1] and words[0].startswith('/'):
            self.log(f'operator: {line.strip()}')
        try:
            if (self.runtimes is not None and words[:1] in (['/stop'], ['/restart']) and len(words) == 2
                    and words[1].lower() in PROTOCOLS):
                protocol = PROTOCOLS[words[1].lower()]
                (self.stop if words[0] == '/stop' else self.restart)(protocol)
                return True
            if not self.stacks:
                if words[:1] == ['/quit']:
                    return False
                raise HostError(self._nothing_running())
            if words[:1] == ['/channel'] and len(words) == 2:
                self._named(self.lookup(words[1]))
                return True
            if words[:1] == ['/band'] and len(words) in (2, 3) and band_number(words[1]) is not None:
                protocol = PROTOCOLS.get(words[2].lower()) if len(words) == 3 else self.channel.protocol
                if protocol is None:
                    raise ValueError(f"didn't understand {words[2]!r}; use /band N [vara|pactor]")
                if protocol not in PREFIX:
                    raise ValueError(f'{protocol} has no built-in chat channels; use /band N [vara|pactor]')
                self._end_broadcast_hold('the band change')
                self._named(self.lookup(PREFIX[protocol] + str(band_number(words[1]))))
                return True
            if words == ['/beacon', 'hop', 'status']:
                self.hop_status()
                return True
            if words[:2] == ['/beacon', 'hop']:
                self.set_hop(words[2:])
                return True
            if words == ['/beacon', 'off']:
                self._hop_off()
                if self.active is None:
                    return True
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
            if self.listener is not None and self._send_command(words):
                return True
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
        if words == ['/help'] and self.listener is not None:
            self.say(HOP_USAGE)
        if words[:1] == ['/power']:
            stack = next((s for s in self.stacks.values() if s.session.power is not None), stack)
        try:
            going = stack.session.command(line)
        except PtcError as error:
            self.lost(stack.protocol, error)
            return True
        if words[:1] in (['/cq'], ['/call'], ['/answer']) or words[:2] in (['/beacon', 'now'], ['/beacon', 'force']):
            self._hold_hop()
        return going

    def _mode(self, name=None, call=None):
        """The session that sends: the mode named, else the one CALL was last heard in, else the channel's."""
        if name is not None:
            mode = PROTOCOLS[name.lower()]
        else:
            entry = next((e for e in reversed(self.heard) if call and base_call(e.call) == base_call(call)
                          and e.observation is not None), None)
            mode = entry.observation.protocol if entry is not None else self.channel.protocol
        if mode not in self.stacks:
            raise HostError(f'{mode} is not running in this session; name one of {", ".join(self.stacks)}')
        self.active = self.stacks[mode]
        return self.active.session

    def _send_command(self, words):
        """`/cq`, `/beacon` and `/call CALL MODE` on a listener, sent in their own mode without a move."""
        if not words:
            return False
        verb, args = words[0], words[1:]
        if verb == '/call':
            placing, level, variant, type4 = call_options(words)
            if len(placing) != 3 or placing[2].lower() not in PROTOCOLS:
                return False
            session = self._mode(placing[2])
            session.operator_send = True
            session.call(callsign(placing[1]), level=level, variant=variant, type4=type4)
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
                self.beacon_min = min(self.beacon_min, self._minutes(int(args[0])))
            self._hop_off()
        session = self._mode(mode)
        session.operator_send = operator
        session.command(' '.join([verb, *args]))
        if operator:
            self._hold_hop()
        return True

    def _named(self, target):
        self.failed_bands.discard(target.band)
        self.move(target)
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
            session.operator_send = True
            session.answer(n, revisit=True, level=level, variant=variant, type4=type4)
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
            self.active.session.answer(n, revisit=True, level=level, variant=variant, type4=type4)

    def call(self, call, ident=None, level=None, variant=None, type4=False):
        """`/call CALL [ID]`: on channel ID, else where CALL was last heard within
        15 min, else here."""
        call = callsign(call)
        if self.listener is not None:
            if ident is not None:
                self.move(self.lookup(ident))
            session = self._mode(call=call)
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
            return self.lookup(obs.channel)
        return self.lookup(PREFIX[obs.protocol] + str(entry.band))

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

    def move(self, target):
        """Put the rig on `target`, confirmed by readback, and the target's session there."""
        if self.listener is not None:
            self.listener.poll()
            if any(not link.closed for link in self.listener.incoming.values()):
                raise HostError('a contact is active; close it before moving')
            for stack in self.stacks.values():
                session = stack.session
                if hasattr(session.client, 'bridge'):
                    session.client.poll(0)
                if session.client.connected or session.contact is not None or not session.idle or session.steps is not None:
                    raise HostError('a contact or send is active; /stop or /bye first')
                if session.owed:
                    session.client.finish(session._identify_steps())
                    if session.owed:
                        raise HostError('identification is still owed on this dial')
            self._left()
            if self.listener.channel != target:
                self.listener.enter(target)
            for stack in self.stacks.values():
                self._arrive(stack, target)
            if 'vara' in self.stacks and target.id not in self._bandwidth_notices:
                width = self.listener.vara_bandwidth
                if width is None and (cap := self.listener.caps.get('vara')):
                    self.say(f'VARA bandwidth cap {cap[2:]} Hz on {target.id} '
                             f'(slot width {target.slot_width_hz} Hz)')
                elif width is not None and width > target.slot_width_hz:
                    self.say(f'warning: --bw {width} Hz exceeds {target.id} slot width {target.slot_width_hz} Hz')
                self._bandwidth_notices.add(target.id)
            self.hop.pending.clear()
            self.active = self.stacks.get(target.protocol) or next(iter(self.stacks.values()))
            self._last, self.paused, self.waiting = target, None, None
            self._listening = self.clock()
            self.say(f'on {target.id}: {khz(self.listener.dial_hz)} kHz; receiving {", ".join(self.stacks)}')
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

    def _arrive(self, stack, target):
        from ..station.listener_chat import plan
        mode, session = stack.protocol, stack.session
        cap = self.listener.caps.get(mode)
        if mode == 'vara' and cap:
            session.bandwidth = session.client.bandwidth = int(cap[2:])
        elif mode == 'ardop' and cap:
            session.bandwidth = session.client.bandwidth = int(cap[:-3])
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
            tuned = stack.owner(lambda: tune(
                self.station, dial, deadline=time.monotonic() + TUNE_S, say=self.say,
                bandwidth=stack.session.client.bandwidth, lane=self.station.lanes.get(target.protocol),
                retuned=stack.retuned, error=HostError))
        if not tuned['verified']:
            raise HostError(f'the rig could not be read back on {khz(dial)} kHz')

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
        if self.listener is not None:
            self.listener.poll()
        for stack in list(self.stacks.values()):
            if self.stacks.get(stack.protocol) is not stack:
                continue
            try:
                stack.session.tick(timeout if stack is self.active else 0)
                if self.listener is not None and stack.session.steps is None and not stack.session.beacon_pending:
                    stack.session.operator_send = False
            except Exception as error:
                self.lost(stack.protocol, error)
        if self.listener is not None:
            for protocol in list(self.listener.failed):
                self.lost(protocol, self.listener.failed.pop(protocol))
        if self.runtimes is not None:
            self._supervise()
        if self.active is None and self.waiting is not None and self.waiting.protocol in self.stacks:
            try:
                self.move(self.waiting)
            except (ValueError, HostError, OSError, RigError) as error:
                self.say(f'error: {error}')
            except PtcError as error:
                self.lost('pactor', error)
        self._observe()
        if self._deferred is not None and not self._stepping():
            line, self._deferred = self._deferred, None
            self.command(line)
        try:
            self._hop_tick()
        except (ValueError, HostError, TimeoutError, OSError, RigError) as error:
            self.say(f'hop step cancelled: {error}')
        except PtcError as error:
            self.lost('pactor', error)

    def quit(self):
        """Every session closes, the active one last; the first failure is raised."""
        self._quitting = True
        self.restarts.clear()
        failure = None
        for stack in sorted(self.stacks.values(), key=lambda s: s is self.active):
            try:
                stack.session.quit()
            except BaseException as error:
                failure = failure or error
        if failure is not None:
            raise failure

    # -- beacon hopping ---------------------------------------------------------

    @staticmethod
    def _minutes(minutes):
        if minutes < LEAST_INTERVAL_MINUTES:
            raise ValueError(f'beacons are at least {LEAST_INTERVAL_MINUTES} min apart')
        return minutes

    def set_hop(self, words):
        """`/beacon hop [auto] [BANDS] [vara|pactor|ardop] [every N]`."""
        auto, named, protocol, minutes = hop_words(words, HOP_USAGE, PROTOCOLS)
        if not (named or auto):
            raise ValueError(f'name the bands: {HOP_USAGE}')
        if minutes is not None:
            self._minutes(minutes)
        if self.listener is not None and protocol in (None, 'ardop') and 'ardop' not in self.stacks:
            if not self._ardop_missing:
                self.say('ardop is not running; hopping continues with the other protocols')
                self._ardop_missing = True
            protocol = None
        if protocol is not None and protocol != 'ardop' and protocol not in self.stacks:
            raise ValueError(f'{protocol} is not running')
        ardop_channels = 'ardop' in self.stacks and protocol in (None, 'ardop')
        running = [p for p in PREFIX if (p in self.stacks or ardop_channels) and protocol in (None, p, 'ardop')]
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
        self._end_broadcast_hold('the hop')
        hop = self.hop
        hop.channels, hop.auto, hop.protocol = tuple(channels), auto, protocol
        hop.minutes = minutes or max(DEFAULT_DWELL_MINUTES, self.beacon_min)
        hop.index, hop.held, hop.paused, hop.due = 0, False, None, self.clock()
        hop.pending.clear()
        if self.active is not None and self.active.session.beacon:
            self.active.session.set_beacon(None)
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
        self.hop.pending.clear()
        if self.hop.channels:
            self.hop.channels, self.hop.paused = (), None
            self.say('beacon hopping off')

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

    def _candidates(self):
        ardop_channels = 'ardop' in self.stacks and self.hop.protocol in (None, 'ardop')
        return [c for c in self.hop.channels if (c.protocol in self.stacks or ardop_channels)
                and c.band not in self.failed_bands]

    def _busy(self, *, pending=False):
        """Linked, calling or keyed; with `pending`, also a beacon still waiting to go."""
        if self.listener is not None:
            return any(not link.closed for link in self.listener.incoming.values()) or any(
                       s.session.client.connected or s.session.contact is not None
                       or s.session.steps is not None or not s.session.idle
                       or s.session.line_state() is True or pending and s.session.beacon_pending
                       for s in self.stacks.values())
        session = self.active.session
        return (session.client.connected or session.contact is not None or session.steps is not None
                or not session.idle or session.line_state() is True or pending and session.beacon_pending)

    def _hop_tick(self):
        hop, now = self.hop, self.clock()
        if not hop.channels or hop.paused or self.active is None:
            return
        if hop.held:
            if not self._busy(pending=True):
                hop.held, hop.due = False, now + hop.minutes * 60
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
            hop.pending = ([target.protocol] if hop.protocol != 'ardop' else [])
            if self.listener is not None and hop.protocol in (None, 'ardop') and 'ardop' in self.stacks:
                hop.pending.append('ardop')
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
        if mode == 'ardop':
            from .chat_geometry import placement
            warnings = placement(self.channel, '4FSK.500.100', session.flow.dial)
            if warnings:
                self.say(f'ardop scheduled beacon skipped on {self.channel.id}: {"; ".join(warnings)}')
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
        session = stack.session
        self.kept[protocol] = dict(beacon=session.beacon, beacon_last=getattr(session, '_beacon_last', None),
                                   store=session.parking.store, hop=self.hop.protocol == protocol == 'ardop')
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
            if protocol in self.stacks and not self._quitting:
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
        return f'no protocol is running; /restart {next(iter(self.kept), "vara")} starts one'

    def _failed(self, protocol, why):
        """Count a failure of `protocol` and schedule its restart, unless it has failed too often."""
        now = self.clock()
        history = self.failures.setdefault(protocol, [])
        history[:] = [at for at in history if now - at < RESTART_WINDOW_S] + [now]
        if len(history) >= RESTART_LIMIT:
            self.say(f'{protocol} stopped: {why}; {len(history)} failures in {RESTART_WINDOW_S // 60} min, '
                     f'so it is not restarted again; /restart {protocol} tries once more; {self._carrying()}')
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
            unready = self.runtimes.unready()
            if unready is not None:
                if restart.waiting != unready:
                    restart.waiting = unready
                    self.say(f'{protocol} is not restarted yet: the station is not ready ({unready}); '
                             'nothing keys until it is, and the restart follows on its own')
                restart.due = now + READY_POLL_S
                continue
            del self.restarts[protocol]
            try:
                stack = self.runtimes.start(protocol)
            except Exception as error:
                self._failed(protocol, f'its restart failed ({error})')
                continue
            self._rejoin(stack)

    def _rejoin(self, stack):
        """A restarted stack takes the place, store, beacon and hop share its protocol had."""
        protocol, session = stack.protocol, stack.session
        kept = self.kept.pop(protocol, {})
        session.heard, session.operator = self.heard, self.operator
        store = kept.get('store')
        if store is not None and store is not session.parking.store and store.path == session.parking.store.path:
            session.parking.store.close()
            session.parking.store = store
        self.stacks[protocol] = stack
        order = list(dict.fromkeys(PROTOCOLS.values()))
        self.stacks = dict(sorted(self.stacks.items(), key=lambda item: order.index(item[0])))
        self._arrive(stack, self.channel)
        if self.active is None:
            self.active = self.stacks.get(self.channel.protocol) or stack
        if kept.get('hop') and self.hop.channels and self.hop.protocol is None:
            self.hop.protocol = 'ardop'
        self.say(f'{protocol} restarted on {self.channel.id}; receiving {", ".join(self.stacks)}')
        if kept.get('beacon'):
            # Its cadence carries on from the last beacon it sent.
            session._beacon_last = kept['beacon_last']
            session.set_beacon(kept['beacon'])

    def restart(self, protocol):
        """`/restart MODE`: start a stopped protocol again, as soon as the station is ready."""
        if protocol in self.stacks:
            raise HostError(f'{protocol} is running')
        self.failures.pop(protocol, None)
        self.restarts[protocol] = Restart(self.clock())
        self._supervise()

    def stop(self, protocol):
        """`/stop MODE`: stop a protocol, or its pending restart, until `/restart MODE`."""
        if self.restarts.pop(protocol, None) is not None:
            self.say(f'{protocol} stays stopped; /restart {protocol} starts it')
            return
        stack = self.stacks.get(protocol)
        if stack is None:
            raise HostError(f'{protocol} is not running')
        session = stack.session
        if session.client.connected or session.contact is not None:
            raise HostError(f'{protocol} is linked; /bye first')
        self._leave(protocol)
        self.runtimes.retire(protocol, quit=True)
        self.say(f'{protocol} stopped by the operator; /restart {protocol} starts it again; {self._carrying()}')
