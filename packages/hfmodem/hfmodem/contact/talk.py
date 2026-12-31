# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One conversation with one station, on whichever way of reaching it answers.

`Talk` sits in front of a chat `Roam`: it places the first call, offers the next
way when one goes unanswered, and leaves when the operator says goodbye. Each
call after the first waits for the operator.

Asked to find the station, a call starts by finding where the two hear each other:
it probes each dial in turn, and the modem is chosen from what the answer and the
probe's own report measured. While the roam recognizes hfmodem stations, one known
by its mark alone is probed first too; while it upgrades, any known one is, and the
modem may change during the contact.
"""
from collections import deque
from dataclasses import dataclass, replace

from .chat_channels import MODES, widths
from .chat_roam import FOLLOW_S, SILENT_S
from .choose import MODEMS, SLOW, SPARE_DB, bits, choose
from .peer import DIALECTS
from .vchat import HostError, base_call, khz

#: Modes whose calls name one of several bandwidths.
WIDTHS = tuple(mode for mode in MODES if len(widths(mode)) > 1)
#: Dials looked at for one call, and probes sent on each.
DIALS, PROBES = 4, 2
#: How long a dial may take to read clear before the search goes on without it.
CLEAR_S = 8
#: A station asked to another dial is back by this long after the probe: it may answer late,
#: identifies before each move, and waits there.
RETURN_S = FOLLOW_S + 22
#: Two stations that call each other in step never hear each other. The one whose call sorts
#: first waits this long before it does, and this long once it has answered the other's probe.
YIELD_S, CALLED_S = 8, 30
#: A change of modem takes a disconnect, a probe each way and the new call.
MOVE_S = 60
#: A talk is left alone this long after a line before the modem changes.
PAUSE_S = 6


@dataclass(frozen=True)
class Way:
    """How to reach a station. A bandwidth or dialect of None is left to the session."""
    mode: str
    dial_hz: int
    bandwidth_hz: int | None = None
    dialect: str | None = None

    def __str__(self):
        width = f' {self.bandwidth_hz}' if self.bandwidth_hz else ''
        return f'{self.mode.upper()}{width} on {khz(self.dial_hz)} kHz'

    def within(self, limit):
        """Keep a saved call width if it fits, else use the widest shared setting."""
        offered = widths(self.mode)
        if offered:
            ceiling = min(self.bandwidth_hz, limit) if self.bandwidth_hz in offered else limit
            return replace(self, bandwidth_hz=max(width for width in offered if width <= ceiling))
        return replace(self, bandwidth_hz=min(MODES[self.mode].slot_width_hz, limit))

    def word(self):
        return ','.join(str(v or '') for v in (self.mode, self.dial_hz, self.bandwidth_hz, self.dialect))

    @classmethod
    def parse(cls, word):
        mode, dial, width, dialect = word.split(',')
        if mode not in MODES or dialect and dialect not in DIALECTS:
            raise ValueError(f'not a way to call: {word}')
        return cls(mode, int(dial), int(width) if width else None, dialect or None)


def sought(peer, recognize, upgrade):
    """Whether a call to `peer` starts with a probe nobody asked for: to learn whether a mark was
    one, or to pick the modem."""
    return upgrade if peer.probes else recognize and peer.marked


class Talk:
    def __init__(self, roam, call, ways, *, say, find=False):
        self.roam, self.call, self.say = roam, call, say
        #: `find` is whether the next call starts with a probe, and `_named` whether that was asked for.
        self.prober, self.find, self._named = roam.prober, find, find
        self.now = (roam.prober or roam).clock
        #: When the call or move in progress began.
        self._since = 0
        #: When the other station was last asked to another dial.
        self._asked_at = None
        self._agreed_at = self._call_limit = None
        roam.led = self._end_search
        #: The search in progress, and the way to go back to if a move fails.
        self._finding = self._back = None
        #: Whether the station we move with can be asked to another dial by a probe.
        self._along = False
        #: The book entry behind a probe can have an SSID which the probe leaves out.
        self._probing, self._probed, self._silent = call, 0, set()
        self._answered_before = False
        self._peer_width = {}
        self._declined = set()
        #: Until when the other station may still keep the link we left, whose modem hears no other call.
        self._holds_until = 0
        #: The seconds a change of modem must save for this talk to make it on its own.
        self._worth = MOVE_S
        #: Whether this end called, so that one end alone decides; lines heard, when the last one
        #: came or went, and whether it came; the S/N and fading of the last probe.
        self._caller, self._rounds, self._active, self._our_turn, self._path = False, 0, 0, False, (None, 0)
        self.ways, self.tried = deque(ways), []
        #: The session whose call has not been answered yet.
        self.calling = None
        self.linked = self.leaving = self.finished = self.moving = False
        #: Lines a lost link did not deliver, which Enter sends on the next one.
        self.kept = []
        #: Lines typed while no link was up, which the next one carries, and the bytes that asked for a change.
        self.held, self._text = [], 0
        for stack in roam.stacks.values():
            stack.session.talking = True
        book = self._book()
        self.find = find or book is not None and sought(book.get(call), roam.recognize, roam.upgrade)
        self._warn_upgrade()

    def _warn_upgrade(self):
        if self.roam.upgrade and not self.roam.recognize:
            self.say('upgrade is on but recognize is off. Only /move can change modem during a contact.')

    def __getattr__(self, name):
        return getattr(self.roam, name)

    def place(self):
        """Call, after finding the channel where that can be done."""
        self._since = self.now()
        if self._back is None:
            self._probing = self.call
        if not self.ways:
            self.ways.extend(self.tried)
            self.tried.clear()
        if self.find and self.prober is not None:
            self._go(self._find(list(dict.fromkeys(way.dial_hz for way in self.ways))[:DIALS]))
        elif self._back is not None:
            along = self._along and self.ways[0].dial_hz != self.roam.listener.dial_hz
            self._go(self._take_along() if along else self._call_back())
        else:
            self._call()

    def _go(self, steps):
        """Start `steps` as the work in progress; `tick` takes it on."""
        self._finding = steps
        self._step()

    def _step(self):
        steps = self._finding
        if next(steps, self) is self and self._finding is steps:
            self._finding = None

    def _goes_first(self):
        return base_call(self._mycall()) > base_call(self.call)

    def _mycall(self):
        return next(iter(self.roam.stacks.values())).session.client.mycall

    def _end_search(self):
        """A link or an invitation takes the place of any search in progress."""
        self._finding = self._back = self._call_limit = None
        self.find = self._named = False

    def _give_way(self, again=True):
        """Wait while the other station may be calling us, before calling it `again`."""
        until, said = self.now() + (YIELD_S if again and not self._goes_first() else 0), False
        while True:
            at = self.prober.answered(self.call) if self.prober is not None else None
            called = at is not None and at >= self._since and self.now() < at + CALLED_S
            if not called and self.now() >= until:
                return
            if called and not said:
                self.say(f'{self.call} is looking for you too; waiting for its call')
                said = True
            yield

    def _call_back(self):
        yield from self._give_way()
        yield from self._parted()
        self._call()

    def _parted(self):
        """Go on once the last link is down at the other end too, and its operator knows what comes. An answered
        probe does both; without one the longest hold of the other end has to run out."""
        held = self.now() < self._holds_until
        if (self.prober is not None and not self._probed and base_call(self.call) not in self._silent
                and (held or self._along)):
            way = self.ways[0]
            self.say(f'asking {self.call} to change to {way.mode.upper()}')
            same_dial = way.dial_hz == self.roam.listener.dial_hz
            try:
                answer = yield from (self._ask_move(bits([way.mode]), way.dial_hz)
                                     if same_dial else self._ask(self.prober.call))
            except (ValueError, HostError, OSError, RuntimeError) as error:
                self.say(f'cannot ask here: {error}')
            else:
                if answer is None:
                    self._unanswered()
                elif same_dial and self._back is not None:
                    probe = answer[0]
                    self._peer_width[way.dial_hz] = probe.width_hz
                    modem = MODEMS[way.mode]
                    local = self._channel(way).slot_width_hz
                    room = min(local, probe.width_hz or local)
                    sized = modem.need_db is not None or way.mode in ('sabir', 'ohf2800', 'modem73')
                    if not probe.modems & modem.bit or sized and modem.width_hz > room:
                        self._stay()
                    elif sized:
                        self.ways[0] = way.within(room)
        if (left := self._holds_until - self.now()) > 0:
            self.say(f'{self.call} may still hold the last link; calling in {left:.0f} s, /stop to give up')
        while self.now() < self._holds_until:
            yield

    def _unanswered(self):
        """A known station gets a second chance during a move."""
        if self._back is not None and self._answered_before and self._probed < PROBES:
            return
        self._silent.add(base_call(self._probing))
        if (book := self._book()) is not None:
            book.mark(self._probing, False)
            if self.call != self._probing:
                book.mark(self.call, False)

    def _stay(self):
        """An answer offering no modem declines the change, even for a named modem."""
        self._declined.add(base_call(self.call))
        self.say(f'{self.call} stays on {self._back.mode.upper()}')
        self._restore()

    def _restore(self):
        way, self._back = self._back, None
        self._asked_at = None
        self.ways = deque([way, *(one for one in self.ways if one != way)])

    def _return(self, *, failed=False):
        """Call by the way that worked, once the other station is back there too."""
        way, asked = self._back, self._asked_at
        self._restore()
        confirm = failed and self._agreed_at is not None
        wait = FOLLOW_S + CLEAR_S if confirm else RETURN_S
        if asked is not None and (left := asked + wait - self.now()) > 0:
            self.say(f'No answer yet. Calling again on {khz(way.dial_hz)} kHz in up to {left:.0f} s; /stop to give up.')
            while self.now() < asked + wait:
                yield
        self.say('going back to what worked')
        if not confirm:
            yield from self._call_back()
            return
        yield from self._reconnect(way)

    def _reconnect(self, way):
        """A fresh MOVE answer confirms release of the failed call and starts another wait."""
        ready_by = self._agreed_at + RETURN_S
        self.say(f'waiting for {self.call} on {way.mode.upper()}. /stop gives up')
        for attempt in range(PROBES):
            if attempt:
                while self.now() < ready_by:
                    yield
            until = self.now() + CLEAR_S
            while not self.prober.quiet() and self.now() < until:
                yield
            if not self.prober.quiet():
                continue
            try:
                channel = self._channel(way)
                if channel != self.roam.channel:
                    self.roam.move(channel)
                answer = yield from self._ask(self.prober.move, bits([way.mode]), way.dial_hz)
            except (ValueError, HostError, OSError, RuntimeError) as error:
                self.say(f'cannot ask here: {error}')
                continue
            if answer is not None:
                break
        else:
            self._not_back(way)
            return
        # The far end starts its timer before we hear the answer.
        until = self._agreed_at + FOLLOW_S
        for limit in ((self.now() + until) / 2, until):
            if self.now() >= until:
                break
            self._call_limit = limit
            self._call(returning=True)
            if self.calling is not None:
                yield
                self.calling = None
            self._call_limit = None
            if limit < until:
                self.say(f'no answer on {way.mode.upper()}. Trying once more')
                again = self.now() + 2
                while self.now() < until and (self.now() < again or not self.prober.quiet()):
                    yield
        self._not_back(way)

    def _not_back(self, way):
        self.say(f'Could not get back to {self.call} by {way}. Enter tries again, /bye leaves'
                 + ('. Unsent text kept' if self.kept or self.held else ''))

    def _find(self, dials):
        """Probe `dials` until the station answers on one, then call it there."""
        peer = book.get(self._probing) if (book := self._book()) is not None else None
        once = self._back is not None or not self._named or peer is not None and peer.marked and not peer.probes
        self._probed = 0
        for dial in dials[:1] if once else dials:
            way = next(way for way in self.ways if way.dial_hz == dial)
            for n in range(1 if once else PROBES):
                try:
                    if self._back is None and (channel := self._channel(way)) != self.roam.channel:
                        self.roam.move(channel)
                    yield from self._give_way(n > 0 or self._back is not None)
                    self.say(f'looking for {self.call} on {khz(dial)} kHz')
                    if self._back is None:
                        answer = yield from self._ask(self.prober.call)
                    else:
                        answer = yield from self._ask_move(0, dial)
                except (ValueError, HostError, OSError, RuntimeError) as error:
                    self.say(f'cannot look on {khz(dial)} kHz: {error}')
                    break
                if answer is not None:
                    if not self._answered(dial, *answer) and self._back is not None:
                        yield from self._return()
                    return
        self.find = self._named = False
        if self._probed:
            self.say(f'{self.call} was not found by a probe')
            self._unanswered()
        if self._back is not None:
            yield from self._return()
        elif once:
            self._call()
        else:
            self.say(f'Enter calls by {self.ways[0]} without one, /bye leaves')

    def _ask_move(self, modems, dial):
        for n in range(PROBES if self._named and self._answered_before else 1):
            if n:
                yield from self._give_way()
            answer = yield from self._ask(self.prober.move, modems, dial)
            if answer is not None:
                return answer

    def _ask(self, send, *told):
        """Send a probe once the dial is clear; the answer, or None."""
        until = self.now() + CLEAR_S
        while self.prober.busy():
            if self.now() >= until:
                raise HostError('the frequency is in use')
            yield
        send(self.call, *told)
        self._probed += 1
        sent = self.now()
        self._asked_at = sent if told and told[-1] != self.roam.listener.dial_hz else None
        until = self.now() + self.prober.answer_s
        while self.prober.answer is None and self.now() < until:
            yield
        if self.prober.answer is not None:
            if told:
                self._agreed_at = sent
            self._holds_until = 0
            self._silent.discard(base_call(self.prober.answer[0].source))
        return self.prober.answer

    def _take_along(self):
        """Ask the other station, still on this dial, to wait for our call on the new one."""
        way = self.ways[0]
        for _ in range(PROBES):
            yield from self._give_way()
            self.say(f'asking {self.call} to {khz(way.dial_hz)} kHz')
            try:
                answer = yield from self._ask(self.prober.move, bits([way.mode]), way.dial_hz)
            except (ValueError, HostError, OSError, RuntimeError) as error:
                self.say(f'cannot ask here: {error}')
                break
            if answer is not None:
                self._call()
                return
        # A station can decline a frequency change in silence.
        yield from self._return()

    def _room(self):
        local = self.roam.channel.slot_width_hz
        return min(local, self._peer_width.get(self.roam.listener.dial_hz) or local)

    def _answered(self, dial, probe, path):
        self._peer_width[dial] = probe.width_hz
        named = self._named
        self.find = self._named = False
        if self._back is not None and not probe.modems:
            self._stay()
            self._call()
            return True
        there = path.snr_db if probe.snr_db is None else probe.snr_db
        self._path = min(there, path.snr_db), max(probe.fading, path.fading)
        if not probe.modems or not (named or self.roam.upgrade or self._back is not None):
            way = next(way for way in self.ways if way.dial_hz == dial)
            self.ways = deque([way, *(one for one in self.ways if one != way)])
            self.say(f'{self.call} runs hfmodem and hears you')
            self._call()
            return True
        chosen = choose(self.roam.stacks, probe.modems, *self._path, self._room(), self._text)
        if chosen is None:
            self.say(f'{self.call} answered, but no modem runs at both ends')
            return False
        # Its modems answer to the call it signed with, whatever form of it was asked for.
        self.call = probe.source
        mode, why = chosen
        known = next((way for way in self.ways if (way.mode, way.dial_hz) == (mode, dial)), Way(mode, dial))
        self.ways = deque([known.within(self._room()), *(way for way in self.ways if way != known)])
        label = 'OHF 2800' if mode == 'ohf2800' else mode.upper()
        self.say(f'{self.call} hears you; {label} chosen: {why}')
        self._call()
        return True

    def move(self, target, *, automatic=False):
        """End this link and call back at once by `target`, or by the modem a probe picks if None."""
        session = self._contact()
        if session is None:
            raise HostError('not linked')
        if not self._ours(session):
            self._peer_width.clear()
            self.call = session.peer
            self.ways.clear()
            self._drop()
        mode = next(mode for mode, stack in self.roam.stacks.items() if stack.session is session)
        peer = session.client.peer
        dialect = peer.dialect if peer is not None else None
        self._probing = session.peer
        self._answered_before = self.probes(answered=True)
        self._named = not automatic
        self._back = Way(mode, session.flow.dial, session.client.width if mode in WIDTHS else None,
                         dialect or None)
        self.ways = deque([target or self._back, *(way for way in self.ways if way not in (target, self._back))])
        self.tried.clear()
        self.find, self.moving = target is None, True
        self._asked_at = self._agreed_at = None
        self._text = self._probed = 0
        self._along = self.prober is not None and self.probes() and (
            target is None or self._channel(target).band == self.roam.channel.band)
        if target is not None and target.dial_hz != self._back.dial_hz and not self._along:
            self.say(f'{self.call} has to tune to {khz(target.dial_hz)} kHz too, and may not')
        self.roam._finish_ids()
        session.bye(None)

    def _call(self, *, returning=False):
        """Move to the first way's dial and call there."""
        way = self.ways[0]
        stack = self.roam.stacks.get(way.mode)
        try:
            if stack is None:
                raise HostError(f'{way.mode.upper()} is not running')
            channel = self._channel(way)
            if channel != self.roam.channel:
                self.roam.move(channel)
        except (ValueError, HostError, OSError, RuntimeError) as error:
            self.say(f'cannot call by {way}: {error}')
            if not returning:
                self._failed_call()
            return
        self.say(f'calling {self.call}: {way}')
        width = str(way.bandwidth_hz) if way.bandwidth_hz in widths(way.mode) else None
        self.roam.command(' '.join(filter(None, ('/call', self.call, way.mode, width, way.dialect))))
        if self._quiet():
            self.say('the call did not go out')
            if not returning:
                self._failed_call()
        else:
            self.calling = stack.session

    def _failed_call(self):
        if self._back is not None:
            self._go(self._return(failed=True))
        else:
            self._next()

    def _channel(self, way):
        return self.roam.at(way.dial_hz, way.bandwidth_hz or MODES[way.mode].slot_width_hz)

    def _next(self):
        """The way just used goes last; say what Enter would do."""
        self.tried.append(self.ways.popleft())
        if self.ways:
            self.say(f'{self.call} can also be reached by {self.ways[0]}. Enter calls there, /bye leaves')
        else:
            self.say(f'Enter calls {self.call} again by {self.tried[0]}, /bye leaves')

    def _quiet(self):
        return all(s.session.steps is None and s.session.idle for s in self.roam.stacks.values())

    def _contact(self):
        return next((s.session for s in self.roam.stacks.values() if s.session.contact is not None), None)

    def _ours(self, session):
        """Whether `session` is with the station this talk is for, not another that called in."""
        return session is not None and base_call(session.peer) == base_call(self.call)

    def command(self, line):
        words = line.split()
        contact = self._contact()
        if contact is None:
            self._settle()
        if words[:2] == ['/move', 'auto']:
            if words[2:] in (['on'], ['off']):
                self.roam.upgrade = words[2] == 'on'
                self.find &= self.roam.upgrade or self._named
            self.say('changes modem on its own: ' + ('on' if self.roam.upgrade else 'off'))
            if words[2:] == ['on']:
                self._warn_upgrade()
            return True
        if not line.startswith('/'):
            if contact is None and (draft := self.roam.draft_session()) is not None:
                return draft.command(line)
            if words and self._holds(contact, line):
                return True
        elif words[:1] == ['/quit'] or words == ['/bye'] and contact is None and self.calling is None:
            self._drop()
        if not line.startswith('/'):
            self._active, self._our_turn = self.now(), False
        if words[:1] == ['/move']:
            try:
                self.move(self._target(words[1:]))
            except (ValueError, HostError) as error:
                self.say(f'error: {error}')
            return True
        if self._ours(contact) and not words and self.kept:
            return self._resend()
        if contact is not None or self.calling is not None:
            if self.calling is not None and words[:1] in (['/stop'], ['/bye']):
                self._end_search()
            self.leaving |= words[:1] == ['/bye']
        elif self._finding is not None:
            if words[:1] not in (['/stop'], ['/bye']):
                self.say(f'still looking for {self.call}; /stop ends the search')
                return True
            self._finding = None
            if words == ['/stop']:
                self.say(f'Enter looks for {self.call} again, /bye leaves')
                return True
            return False
        elif not words:
            self.place()
            return True
        elif words == ['/bye']:
            return False
        return self.roam.command(line)

    def _target(self, words):
        """`/move [MODE [KHZ]]` as a way, or None to let a probe pick."""
        if not words:
            if self.prober is None:
                raise HostError('no probes here; name a modem: /move ardop')
            if not self.probes():
                self.say(f'{self.call} has not answered a probe before; trying one')
            return None
        mode = words[0].lower()
        if mode not in self.roam.stacks or len(words) > 2:
            raise ValueError('use /move [' + '|'.join(self.roam.stacks) + ' [KHZ]]')
        if len(words) == 1:
            return Way(mode, self.roam.listener.dial_hz)
        try:
            way = Way(mode, round(float(words[1]) * 1000))
        except (ValueError, OverflowError):
            raise ValueError(f'{words[1]} is not a frequency in kHz') from None
        self._channel(way)
        return way

    def probes(self, *, answered=False):
        session = self._contact()
        if not self._ours(session) or base_call(session.peer) in self._silent:
            return False
        peer = session.client.peer
        if peer is None and (book := self._book()) is not None:
            peer = book.get(session.peer)
        return peer is not None and (peer.probes or not answered and peer.marked)

    def _book(self):
        return getattr(next(iter(self.roam.stacks.values())).session, 'peers', None)

    def _improve(self, session):
        """Change modem when that saves more time than it takes, or when this one no longer reads."""
        client = session.client
        heard = client.lines_heard
        if base_call(session.peer) in self._declined and (client.waiting or self.roam.typing()):
            self._active = self.now()
        if heard != self._rounds:
            self._rounds, self._active, self._our_turn = heard, self.now(), True
        # After a line of ours, the other operator may be typing the answer.
        if (self._our_turn and not client.waiting and not self.roam.typing() and self.now() >= self._active + PAUSE_S
                and (better := self._better(session))):
            self.say(f'{better.upper()} suits this path better; changing over. /move auto off keeps the modem')
            self._change()

    def _holds(self, session, line):
        """Keep a typed line for the next link, if none is up or a faster modem is worth changing to for it."""
        changing = self.moving or self._finding is not None or self.calling is not None
        if session is not None and not self._ours(session):
            return False
        if session is not None and not changing:
            # Lines go to the modem as they are typed, so a long message shows in what it still holds.
            text = session.client.waiting + len(line.encode())
            better = self._better(session, text)
            if better is None:
                return False
            self.say(f'{better.upper()} carries this sooner; changing over, then sending it. '
                     '/move auto off keeps the modem')
            self._change(text)
        elif not changing:
            self.say(f'not linked; kept for the next link. Enter calls {self.call}, /bye leaves')
        elif not self.held:
            self.say('kept; it goes out once the link is up')
        self.held.append(line)
        return True

    def _drop(self):
        """Say what was typed and never went."""
        for line in self.kept + self.held:
            self.say(f'not sent: {line}')
        self.kept, self.held = [], []

    def _change(self, text=0):
        self._worth *= 2
        self.move(None, automatic=True)
        self._text = text

    def _better(self, session, text=0):
        """The modem worth changing to for this contact, or for `text` bytes to be sent on it, if one is."""
        client = session.client
        peer, (snr, fading) = client.peer, self._path
        snr = client.snr if client.snr is not None else snr
        if not (self.roam.recognize and self.roam.upgrade and self._caller):
            return None
        if snr is None or peer is None or not peer.probes or peer.speaks.prompts or not session.can_change_modem:
            return None
        call = base_call(session.peer)
        if call in self._silent:
            return None
        if call in self._declined:
            if client.waiting or self.now() - self._active < SILENT_S:
                return None
            self._declined.remove(call)
        now = next(mode for mode, stack in self.roam.stacks.items() if stack.session is session)
        better = choose(self.roam.stacks, peer.modems, snr, fading, self._room(), text)
        if better is None or better[0] == now:
            return None
        here, there = MODEMS[now], MODEMS[better[0]]
        if here.need_db is None or there.need_db is None:
            return None
        spare, there_spare = (snr - modem.need_db[fading or SLOW] for modem in (here, there))
        if text:
            worth = here.seconds(spare, text, fading) - there.seconds(there_spare, text, fading) > self._worth
        else:
            # A talk that has gone on this long is taken to go on as long again.
            worth = (client.lines_heard * (here.turn_s - there.turn_s) > self._worth
                     or spare < 0 and there_spare >= SPARE_DB)
        return better[0] if worth else None

    def _settle(self):
        """A link not ended to move or leave is gone: keep what it did not deliver, before a new call can
        take its place."""
        if not self.linked or self.moving or self.leaving:
            return
        self.linked = False
        if self._ours(self._last):
            self.kept += self._last.client.resend
        self.say(f'Enter calls {self.call}, /bye leaves'
                 + (' without sending the rest' if self.kept or self.held else ''))

    def _send_held(self):
        """Send what was typed for this link, or offer it after what the last one did not deliver."""
        held, self.held, self._text = self.held, [], 0
        if self.kept:
            self.kept += held
            self.say('Enter sends what did not get through')
            return
        for line in held:
            self.roam.command(line)

    def _resend(self):
        kept, self.kept = self.kept, []
        for line in kept:
            self.say(f'sending: {line}')
            self.roam.command(line)
        return True

    def tick(self, timeout=.1):
        self.roam.tick(timeout)
        contact = self._contact()
        if contact is not None:
            if not self.linked:
                if self._ours(contact):
                    self._send_held()
                self._caller = contact.outgoing
                self._rounds, self._active, self._our_turn = 0, self.now(), False
            self.linked, self.calling = True, None
            if not self.moving:
                self._end_search()
            self._last = contact
            if self._ours(contact) and not self.moving:
                self._improve(contact)
            return
        if not self._quiet():
            if self._call_limit is not None and self.now() >= self._call_limit and self.calling is not None:
                self._call_limit = None
                self.calling.stop()
            return
        if self._finding is not None:
            self._step()
            return
        if self.leaving:
            self._drop()
            self.finished = not any(s.session.owed for s in self.roam.stacks.values())
        elif self.linked and self.moving:
            self.linked = self.moving = False
            client, mode = self._last.client, self._back.mode
            carrier = MODES[mode]
            self._holds_until = 0 if carrier.close_confirmed and client.close_answered else self.now() + carrier.hold_s
            self.held = client.resend + self.held
            self.place()
            return
        elif self.linked:
            self._settle()
        elif self.calling is not None:
            self.say(f'{self.call} was not reached')
            self.calling = None
            self._failed_call()
            return
        self.linked, self.calling = False, None
