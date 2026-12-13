# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA chat and PACTOR chat sessions on one Station, exactly one of them unparked.

`Roam` routes the composer to the active session and makes every move: the
active session leaves as `/band` would, Roam parks it, retunes under the
arbiter's retune lease with readback, and unparks the target there. A parked
session keys nothing: its protocol is parked at the arbiter, VARA listens to
nothing and PACTOR's PTC sits in its scanner hold [%W0].

Both sessions write one heard book, numbered once. `/answer N` and `/call CALL`
go where the row, or CALL, was heard, and the session there validates. They
share the operator too: `/away`, `/back`, `/auto` and `/verbose` hold for every
protocol, parked or not, and `/power` goes to whichever session has the rig's
CAT. One VMail parking store serves every session on a mailbox, since only one
handle may hold its lock.

`/beacon hop BANDS [vara|pactor] [every N]` walks the channels of those bands,
VARA chat then PACTOR chat within each band, or one protocol's alone; `hop auto`
lets `hop_score` pick. Each step is a
readback-confirmed move and one beacon once the channel is clear, then listening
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
from .chat_channels import Channel, vara_channel
from .chat_heard import validate as validate_heard
from .chat_names import OLD, current
from .vchat import HEARD_STALE_S, HostError, Session, base_call, call_options, callsign, khz

PREFIX = {'vara': 'vchat', 'pactor': 'pchat'}
#: Every name the operator may give a protocol.
PROTOCOLS = {'vara': 'vara', 'vchat': 'vara', 'pactor': 'pactor', 'pchat': 'pactor'}
PROTOCOLS |= {old: PROTOCOLS[new] for old, new in OLD.items() if new in PROTOCOLS}
HOP_USAGE = '/beacon hop [auto] BANDS [vara|pactor] [every MINUTES], bands named once'
#: PSKReporter's name for each protocol's chat.
MODES = {'VARAC': 'vara', 'SAFECOM': 'pactor'}
#: Operator commands that change shared state, and /quit, so they act with every session parked too.
OPERATOR = (['/away'], ['/back'], ['/auto'], ['/verbose'], ['/power'], ['/quit'])
TUNE_S = 8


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
        return Channel(ident, 'pactor', band, PCHAT_HZ[band], PCHAT_HZ[band], 'pchat')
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
    #: One protocol's channels only, or None for both.
    protocol: str | None = None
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
                 beacon_min=DEFAULT_DWELL_MINUTES):
        if channel.protocol not in PREFIX:
            raise ValueError(f'{channel.id}: Roam carries {" and ".join(PREFIX)} channels only')
        self.station, self.say, self.lookup = station, say, lookup
        #: The session's record alone, not the screen: the operator's own command lines.
        self.log = log
        self.stacks = {stack.protocol: stack for stack in stacks}
        self.heard = []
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
        if words[:1] and words[0].startswith('/'):
            self.log(f'operator: {line.strip()}')
        try:
            if words[:1] == ['/channel'] and len(words) == 2:
                self._named(self.lookup(words[1]))
                return True
            if words[:1] == ['/band'] and len(words) in (2, 3) and band_number(words[1]) is not None:
                protocol = PROTOCOLS.get(words[2].lower()) if len(words) == 3 else self.channel.protocol
                if protocol is None:
                    raise ValueError(f"didn't understand {words[2]!r}; use /band N [vara|pactor]")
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
                if self.active.session.steps is not None:
                    self._deferred = line
                    self.say(f'{words[0]} goes once the hop\'s arrival beacon is out')
                    return True
                # Still waiting for a clear channel: the operator goes first.
                self.active.session.stop()
                self._arrival = False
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
        for stack in list(self.stacks.values()):
            try:
                stack.session.tick(timeout if stack is self.active else 0)
            except Exception as error:
                self.lost(stack.protocol, error)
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
        """`/beacon hop [auto] [BANDS] [vara|pactor] [every N]`."""
        auto, named, protocol, minutes = hop_words(words, HOP_USAGE, PROTOCOLS)
        if not (named or auto):
            raise ValueError(f'name the bands: {HOP_USAGE}')
        if minutes is not None:
            self._minutes(minutes)
        if protocol is not None and protocol not in self.stacks:
            raise ValueError(f'{protocol} is not running')
        running = [p for p in PREFIX if p in self.stacks and protocol in (None, p)]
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
        hop = self.hop
        hop.channels, hop.auto, hop.protocol = tuple(channels), auto, protocol
        hop.minutes = minutes or max(DEFAULT_DWELL_MINUTES, self.beacon_min)
        hop.index, hop.held, hop.paused, hop.due = 0, False, None, self.clock()
        if self.active is not None and self.active.session.beacon:
            self.active.session.set_beacon(None)
        self.say(f'beacon hopping {self._hop_kind()}: {", ".join(c.id for c in channels)}, '
                 f'every {hop.minutes} min; one beacon on arrival once the channel is clear; /beacon off stops')

    def _hop_kind(self):
        kind = 'auto' if self.hop.auto else 'rotation'
        return kind if self.hop.protocol is None else f'{kind}, {self.hop.protocol} only'

    def _channel(self, protocol, band):
        try:
            return self.lookup(PREFIX[protocol] + str(band))
        except ValueError:
            return None

    def _hop_off(self):
        if self.hop.channels:
            self.hop.channels, self.hop.paused = (), None
            self.say('beacon hopping off')

    def _hold_hop(self):
        """An operator command that left the session busy holds the hop until it is over."""
        if self.hop.channels and self.active is not None and self._busy(pending=True):
            self.hop.held = True

    def _stepping(self):
        """The hop's arrival beacon is waiting for a clear channel or going out."""
        if self._arrival and self.active is not None:
            session = self.active.session
            self._arrival = session.beacon_pending or session.intent == 'beacon'
        else:
            self._arrival = False
        return self._arrival

    def _candidates(self):
        return [c for c in self.hop.channels if c.protocol in self.stacks and c.band not in self.failed_bands]

    def _busy(self, *, pending=False):
        """Linked, calling or keyed; with `pending`, also a beacon still waiting to go."""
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
        if (target.protocol, target.band) != (self.channel.protocol, self.channel.band):
            self.move(target)
            if self.active is None or self.channel.id != target.id:
                return
        if now - hop.beacons.get(target.id, float('-inf')) >= self.beacon_min * 60:
            self.active.session.beacon_now()
            hop.beacons[target.id] = now
            hop.evidence.append(hop_score.Evidence(now, target.id, 'beacon'))
            self._arrival = True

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

    def _drop(self, protocol, why):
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
        """A stack that did not start, or whose owner stopped: the other carries the session."""
        _, other = self._drop(protocol, why)
        if self.active is None:
            band = self.channel.band
            try:
                self.move(self.lookup(PREFIX[other] + str(band)))
            except (ValueError, HostError, OSError, RigError) as error:
                self.paused = f'{other} has no channel on {band} m ({error}); /band or /channel moves'
                self.say(self.paused)
