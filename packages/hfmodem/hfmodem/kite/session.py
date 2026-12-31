# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Aether HF link (§7.2 of the draft): one station's side of a session.

Nothing here touches audio or a clock. `heard` takes each received frame and
when it began, in seconds on the receive clock; `due` gives the transmission that
has to be composed now, if one has, and `sent` or `missed` says what became of
it. What the host should know waits in `events`.

The caller leads: it alone starts a transmission of its own accord, and each of
its transmissions grants the called station one slot to answer in.
"""
from collections import deque
from dataclasses import dataclass, field
import random
from typing import NamedTuple
import zlib

from hfmodem.core.contact_end import CallAnswer
from . import draft, link, transmit
from .draft import (DECODE_S, FRAMES, GUARD_S, KEY_S, LEVELS_S, LINK_TIMER_S, REPEAT_WINDOW, SILENT_SLOTS, SLACK_S,
                    TONE_KINDS)
from .transmit import Frame

FLOOR = TONE_KINDS[0]
_TONE_NAMES = {kind.name for kind in TONE_KINDS}
#: The order a frame's copies go in, so that the second decodes alone too.
_VERSIONS = (0, 0, 2, 3)
#: How far over an ordinary control frame's threshold it is trusted, and a call answered in it.
_CLEAR_DB, _CALL_CLEAR_DB = 3., 6.
#: How long the caller holds its next transmission for its program's reply, and after the reply's last piece.
_REPLY_S, _REPLY_GAP_S = .35, .1
_IDLE_S = 10.
_DISCS = 3
#: A leaving station gives up on what is still queued after this, or after this long without progress.
_LEAVE_S, _STUCK_S = 60., 20.
#: The two parts of a try made in both families follow each other this closely.
_TOGETHER_S = .5
#: How far behind a receiver may be and still be waited for.
_BEHIND_S = 5.


class Transmission(NamedTuple):
    frames: tuple
    #: When its first sample goes out, and the latest that is of use; None when any time will do.
    at: float
    latest: float | None = None


def _seconds(kind, air=None):
    return transmit.samples(kind, air) / draft.RATE


def _data_s(tones):
    """Every data frame of a family is as long as the others."""
    return _seconds(TONE_KINDS[1]) if tones else _seconds(draft.WIDE.modes[0], draft.WIDE)


def _control_s(tones):
    return _seconds(FLOOR) if tones else _seconds(draft.WIDE.control, draft.WIDE)


# -- rate

class Rate:
    """The rung our data goes at, from how the peer reads us and what it acknowledged."""

    #: In hand at first; what each frame lost and each acknowledged is worth.
    START_DB, LOST_DB, GOT_DB = 3., 1.5, -.3
    LEAST_DB, MOST_DB = -2., 14.

    def __init__(self, width):
        self.ladder = draft.LADDERS[width]
        self.margin, self.snr = self.START_DB, None

    def report(self, snr_db):
        if snr_db is not None:
            self.snr = snr_db if self.snr is None else .5 * self.snr + .5 * snr_db

    def outcome(self, rung, got):
        # A frame above the choice says nothing of the choice when it is lost.
        if got or rung <= self.choice():
            self.margin = min(self.MOST_DB, max(self.LEAST_DB, self.margin + (self.GOT_DB if got else self.LOST_DB)))

    def silent(self):
        self.margin = min(self.MOST_DB, self.margin + 2 * self.LOST_DB)

    def choice(self):
        if self.snr is None:
            return 0
        room = self.snr - self.margin
        return max((number for number, (_, threshold) in enumerate(self.ladder) if threshold <= room), default=0)

    def kind(self, rung):
        return self.ladder[rung][0]

    def tones(self, rung):
        return self.kind(rung) in TONE_KINDS


# -- the two directions of data

@dataclass
class Block:
    seq: int
    body: bytes
    rung: int
    copies: int = 0
    #: (offset, size) of each piece, once the body no longer fits the rungs in use.
    pieces: list = field(default_factory=list)
    turn: int = 0
    first: int = 0


class Outbox:
    """What we send: bytes, cut into numbered blocks and kept until acknowledged."""

    def __init__(self, rate, air, compress):
        self.rate, self.air = rate, air
        #: As written, and as it goes on the air. It is compressed only when its turn comes, so that it can be dropped.
        self._plain, self._ready = bytearray(), bytearray()
        self.blocks = {}
        self.next = self.base = 0
        self._squeeze = zlib.compressobj(9, zlib.DEFLATED, -15) if compress else None
        self._written, self._cuts = 0, deque()
        # Read each new block once to know the original byte position even inside a compression cut.
        self._count = zlib.decompressobj(-15) if compress else None
        self.wire_confirmed = 0
        self._assigned = self.confirmed = self.ahead = 0
        #: (block's number, rung) of each data frame in the last transmission.
        self.last = []

    def write(self, data):
        self._plain += data

    def _draw(self, size):
        """Have `size` bytes ready to be cut into frames, if that much was written."""
        while self._plain and len(self._ready) < size:
            part = bytes(self._plain[:max(size - len(self._ready), 256 if self._squeeze else 1)])
            del self._plain[:len(part)]
            data = part
            if self._squeeze is not None:
                data = self._squeeze.compress(part) + self._squeeze.flush(zlib.Z_SYNC_FLUSH)
            self._ready += data
            self._written += len(data)
            self._cuts.append((self._written, len(part)))

    def drop(self):
        """Forget what has yet to go; compressed bytes the peer needs to read the rest still go."""
        self._plain.clear()
        if self._squeeze is None:
            self._ready.clear()

    @property
    def waiting(self):
        """Bytes no frame has carried yet, as they stand."""
        return len(self._plain) + len(self._ready)

    @property
    def empty(self):
        return not self.waiting and not self.blocks

    @property
    def queued(self):
        """The bytes given to `write` that the peer has yet to acknowledge."""
        gone = self._written - len(self._ready) - sum(len(block.body) for block in self.blocks.values())
        while self._cuts and self._cuts[0][0] <= gone:
            self._cuts.popleft()
        return len(self._plain) + sum(size for _, size in self._cuts)

    @property
    def wanted(self):
        """Data frames it would take to empty this."""
        capacity = self.rate.kind(self.rate.choice()).payload - link.FULL
        return len(self.blocks) + -(-self.waiting // capacity)

    def tones(self):
        """The family the next data goes in: the oldest block's, or the choice's."""
        first = next(iter(self.blocks.values()), None)
        if first is None:
            return self.rate.tones(self.rate.choice())
        self._recut(first)
        return self.rate.tones(first.rung)

    def _recut(self, block):
        """Bring a block that is not getting through down to a rung in use."""
        choice = self.rate.choice()
        if block.rung <= choice or block.pieces and block.turn < 2 * len(block.pieces):
            return
        down = self.rate.tones(choice) and not self.rate.tones(block.rung)
        if block.copies < (2 if down else 4):
            return
        family = [rung for rung in range(choice + 1) if self.rate.tones(rung) == self.rate.tones(choice)]
        fits = [rung for rung in family if link.carries(len(block.body), self.rate.kind(rung).payload)]
        block.copies, block.turn, block.pieces = 0, 0, []
        if fits:
            block.rung = fits[0]
            return

        def cuts(rung):
            at, pieces = 0, []
            while at < len(block.body):
                size = link.cut(len(block.body) - at, self.rate.kind(rung).payload, piece=True)
                pieces.append((at, size))
                at += size
            return pieces

        block.rung = min(family, key=lambda rung: (len(cuts(rung)), rung))
        block.pieces = cuts(block.rung)

    def _frame(self, block, session, piece=None):
        kind = self.rate.kind(block.rung)
        tones = self.rate.tones(block.rung)
        if piece is None:
            payload = link.data_frame('DATA', kind.payload, block.body, seq=block.seq, session=session)
        else:
            at, size = piece
            payload = link.data_frame('DATA', kind.payload, block.body[at:at + size], seq=block.seq, session=session,
                                      offset=at, last=at + size == len(block.body))
        version = _VERSIONS[block.copies % 4] if piece is None else 0
        self.last.append((block.seq, block.rung))
        return Frame(kind, payload, version, None if tones else self.air)

    def compose(self, session, most, seconds):
        """The next transmission's data frames: unacknowledged ones, then new ones, one family."""
        self.last = []
        tones = self.tones()
        most = min(most, FRAMES, int((seconds + 1e-6) / _data_s(tones)))
        frames = []
        for block in list(self.blocks.values()):
            if len(frames) >= most:
                return frames
            self._recut(block)
            if self.rate.tones(block.rung) != tones or block.pieces and frames:
                break
            if block.pieces:
                # Pieces go alone, each once before any again.
                for _ in range(min(most, len(block.pieces))):
                    frames.append(self._frame(block, session, block.pieces[block.turn % len(block.pieces)]))
                    block.turn += 1
                return frames
            frames.append(self._frame(block, session))
            block.copies += 1
        choice = self.rate.choice()
        if self.rate.tones(choice) != tones:
            return frames
        self._draw((most - len(frames)) * self.rate.kind(choice).payload)
        rung = self._thrifty(choice, most - len(frames))
        while self._ready and len(frames) < most and (self.next - self.base) % 256 < REPEAT_WINDOW:
            size = link.cut(len(self._ready), self.rate.kind(rung).payload)
            block = self.blocks[self.next] = Block(self.next, bytes(self._ready[:size]), rung, first=self._assigned)
            self._assigned += size if self._count is None else len(self._count.decompress(block.body))
            del self._ready[:size]
            self.next = (self.next + 1) % 256
            frames.append(self._frame(block, session))
            block.copies += 1
        return frames

    def _thrifty(self, choice, room):
        """The most robust rung that takes no more frames than `choice` for what goes now."""
        def frames(rung):
            left, count = len(self._ready), 0
            while left and count <= room:
                left -= link.cut(left, self.rate.kind(rung).payload)
                count += 1
            return count
        if frames(choice) > room:
            return choice
        return next(rung for rung in range(choice + 1)
                    if self.rate.tones(rung) == self.rate.tones(choice) and frames(rung) <= frames(choice))

    def acknowledged(self, base, bitmap):
        """Forget what the peer has; whether any of it was new."""
        ahead = (base - self.base) % 256
        if ahead > (self.next - self.base) % 256:
            return False
        have = [seq for seq in self.blocks if (seq - self.base) % 256 < ahead
                or bitmap >> ((seq - base) % 256) & 1 and (seq - base) % 256 < 16]
        for seq, rung in self.last:
            self.rate.outcome(rung, seq in have or seq not in self.blocks)
        self.last = []
        for seq in have:
            self.wire_confirmed += len(self.blocks[seq].body)
            del self.blocks[seq]
        oldest = next(iter(self.blocks.values()), None)
        self.confirmed = oldest.first if oldest else self._assigned
        if self._count is None:
            self.ahead = self._assigned - self.confirmed - sum(len(b.body) for b in self.blocks.values())
        self.base = base
        return bool(have)


class Inbox:
    """What we receive: blocks put back in order."""

    def __init__(self, compressed):
        self.wire_received = 0
        self.base, self._held, self._pieces = 0, {}, {}
        self._swell = zlib.decompressobj(-15) if compressed else None

    @property
    def bitmap(self):
        return sum(1 << (seq - self.base) % 256 for seq in self._held)

    def take(self, said):
        """The bytes a DATA container completes."""
        if (said.seq - self.base) % 256 >= REPEAT_WINDOW or said.seq in self._held:
            return b''
        body = said.body
        if 'offset' in said.fields:
            pieces = self._pieces.setdefault(said.seq, {})
            pieces[said.fields['offset']] = (body, said.fields['last'])
            if (body := self._whole(pieces)) is None:
                return b''
        self._pieces.pop(said.seq, None)
        self.wire_received += len(body)
        self._held[said.seq] = body
        data = b''
        while self.base in self._held:
            data += self._held.pop(self.base)
            self.base = (self.base + 1) % 256
        return self._swell.decompress(data) if self._swell is not None and data else data

    @staticmethod
    def _whole(pieces):
        body = b''
        for at in sorted(pieces):
            part, last = pieces[at]
            if at > len(body):
                return None
            body = body[:at] + part
            if last:
                return body
        return None


# -- the session

@dataclass
class Peer:
    call: str
    mine: str
    """Our callsign, as the call had it."""
    session: int
    width: int
    turnaround_s: float = 0.
    identifier_s: float = 0.
    compression: bool = False


@dataclass
class _Slot:
    """What our last transmission granted the peer."""
    level: int
    grant_s: float
    window: bool = False
    opens: float | None = None
    closes: float = 0.
    ends: float | None = None


class Session:
    IDLE, CALLING, ANSWERED, UP, LEAVING = 'idle', 'calling', 'answered', 'up', 'leaving'

    def __init__(self, *, width=2300, lead_s=.35, longest_s=60., turnaround_s=0., identifier_s=0., tries=12,
                 compress=True, rng=None):
        self.calls, self.listening = (), False
        #: Enough tries for a station that scans several channels to come round to this one more than once.
        self.width, self.tries, self.compress = width, tries, compress
        #: What the station takes from composing to its first sample, and its longest transmission.
        self.lead_s, self.longest_s = lead_s, longest_s
        self.turnaround_s, self.identifier_s = turnaround_s, identifier_s
        self.rng = rng or random.Random()
        self.events = deque()
        #: The bytes the last session ended without an acknowledgement for.
        self.lost = 0
        #: The gap level we need of the other station, and slots kept in a row.
        self.level, self._on_time = 0, 0
        self._heard_calls = {}
        #: What the peer's present transmission said, by frame, and the bytes it brought.
        self.read, self.size = [], 0
        #: The last contact's other station, and whether we closed it.
        self.ended = None
        #: A session left without the other station's word: (peer, base, bitmap, until).
        self._past = None
        self._spoke = float('-inf')
        self._sending = False
        self._reset()

    def _reset(self):
        self.state, self.peer, self.leads = self.IDLE, None, False
        self.opening = None
        self.outbox = self.inbox = self.rate = None
        self._plan = self._slot = None
        self._next = 0.
        self.peer_closed = None
        self._closing = False               # our DISC_ACK is the last we send

    # -- the host's side

    def call(self, mine, called, *, scan_s=0):
        """Call a station; ValueError when a callsign can't be sent."""
        if self.active:
            raise ValueError('a session is already under way')
        link.packed(mine), link.packed(called)
        self._reset()
        session = self.rng.randrange(1, 255)
        session += session == 128           # its low seven bits are never all zero
        self.state, self.leads = self.CALLING, True
        self.peer = Peer(called, mine, session, self.width)
        read = self._heard_calls.get(called)
        if read is None:
            self._forms = ['both'] * self.tries
        elif read >= draft.CONTROL_SNR_DB[self.width] + _CALL_CLEAR_DB:
            self._forms = ['quick'] * 3 + ['floor'] * (self.tries - 1)
        else:
            self._forms = ['floor'] * self.tries
        self._tried = 0
        self._scan_s, self._scan_until = scan_s, None

    def write(self, data):
        if self.connected and data:
            self.outbox.write(bytes(data))
            self._wrote = True
            self._tell_queue()

    def purge(self):
        """Drop what no frame has carried yet."""
        if self.connected:
            self.outbox.drop()
            self._tell_queue()

    def disconnect(self):
        """Leave once what was written has gone."""
        if self.state in (self.CALLING, self.ANSWERED):
            self._over('the call was given up', identify=self._spoke)
        elif self.connected:
            self._leaving = True

    def abort(self):
        """Leave now: a caller still says so, and a called station falls silent."""
        if self.connected and self.leads:
            self._leaving = self._aborting = True
        elif self.connected:
            self._leave_behind(self._alive)
            self._over('aborted', identify=self._spoke)
        else:
            self.disconnect()

    @property
    def active(self):
        return self.state != self.IDLE

    @property
    def connected(self):
        return self.state in (self.UP, self.LEAVING)

    def _tell_queue(self):
        if (queued := self.outbox.queued) != self._told_queue:
            self._told_queue = queued
            self.events.append(('queued', queued))

    # -- beginnings and ends

    def _begin(self, now):
        self.state = self.UP
        self.rate = Rate(self.peer.width)
        self.outbox = Outbox(self.rate, draft.AIRS[self.peer.width], self.peer.compression)
        self.inbox = Inbox(self.peer.compression)
        self._slot = None
        self._told_queue = 0
        self._wrote = self._delivered = False
        self._leaving = self._aborting = False
        self._asked_at, self._discs = None, 0
        #: The peer's last three readings of us, and whether each of our last four slots was used.
        self._reports, self._slots = deque(maxlen=3), deque(maxlen=4)
        self._reading = None                # how we hear the peer
        self._need_floor = self._peer_tones = self._floor = False
        #: What the peer has queued, and the gap levels it asks for and its silence calls for.
        self._peer_wants, self._peer_level, self._silence_level = 0, 0, 0
        self._peer_leaves = False
        self._quiet = self._good = self._idle_turns = 0
        #: Data frames read of the peer's last transmission, and how many it said there were.
        self._got, self._count = 0, None
        self._measured = None
        #: Called: the end of the caller's transmission, whether that is certain, and its header.
        self._anchor = self._grant = None
        self._hold = None
        self._alive = self._progress = self._last_word = now
        self._exchange_s = 0.
        self.events.append(('connected', self.peer, self.leads))

    def _over(self, why, *, identify=None):
        """The session has ended here. `identify` is when our identifier may go, None when none is owed."""
        event = {self.CALLING: 'failed', self.ANSWERED: 'withdrawn'}.get(self.state, 'disconnected')
        self.lost = self.outbox.queued if self.outbox is not None else 0
        peer_closed = self._closing if why == 'disconnected' else None
        if self.connected:
            self.ended = self.peer.call, self._leaving or self.leads and not self._peer_leaves
        self._reset()
        self.peer_closed = peer_closed
        self.events.append((event, why, identify))

    def _leave_behind(self, now):
        self._past = self.peer, self.inbox.base, self.inbox.bitmap, now + LINK_TIMER_S

    # -- receiving

    def heard(self, frame, start):
        """A frame that was read, and when it began."""
        try:
            said = link.read(frame)
        except ValueError:
            return
        tones, end = frame.kind in _TONE_NAMES, start + frame.length / draft.RATE
        if said.kind == 'CONNECT_REQ':
            return self._called(said, frame, tones, start, end)
        if said.kind == 'ACCEPT':
            return self._accepted(said, frame, end)
        if said.kind == 'DATAGRAM':
            self.events.append(('heard', said, frame.snr_db))
            return
        if said.kind in ('BEACON', 'IDENT', 'PROBE', 'PROBE_ACK'):
            return self._overheard(said, end, frame.snr_db)
        if said.kind not in ('HEADER', 'ANSWER', 'DISC', 'DISC_ACK', 'DATA', 'MEASURE'):
            return
        if not self.active:
            return self._heard_again(said, frame, tones, end)
        session = self.peer.session & 127 if frame.control else self.peer.session
        if self.state == self.CALLING or said.session != session or said.kind == (
                'HEADER' if self.leads else 'ANSWER'):
            return
        if self.state == self.ANSWERED:
            self._begin(end)
        self._reading = frame.snr_db if self._reading is None else .5 * self._reading + .5 * frame.snr_db
        self._alive = end
        self.read.append((said, frame))
        self.events.append(('snr', frame.snr_db))
        # An older frame than our last transmission still tells what it says, but not when a slot is.
        timely = start >= self._spoke
        if frame.control:
            self._control_heard(said, tones, end, timely)
        else:
            self._data_heard(said, tones, end, frame.follows if timely else None)

    def _overheard(self, said, end, snr_db):
        self._heard_calls[said.fields.get('call') or said.fields['source']] = snr_db
        self.events.append(('heard', said, snr_db))

    def _heard_again(self, said, frame, tones, end):
        """The other station of a session we left has not noticed yet."""
        if self._past is None or said.kind not in ('HEADER', 'DISC') or end > self._past[3]:
            return
        peer, base, bitmap, _ = self._past
        if said.session == peer.session & 127:
            kind = 'DISC_ACK' if said.kind == 'DISC' else 'DISC'
            at = self._slot_after(end + said.fields['count'] * _data_s(said.fields['tones']), said.fields['level'],
                                  peer.turnaround_s)
            self._plan = Transmission((self._control(tones, kind, peer, snr_db=frame.snr_db, base=base,
                                                     bitmap=bitmap),), at, at + SLACK_S)

    @staticmethod
    def _slot_after(end, level, turnaround_s):
        return end + max(DECODE_S + KEY_S, turnaround_s) + GUARD_S + LEVELS_S[level]

    def _data_heard(self, said, tones, end, follows):
        self._got += 1
        if said.kind == 'MEASURE':
            self._measured = (self._measured or 0) | 1 << said.seq % 6 + 1
        else:
            self._measured = None
            try:
                data = self.inbox.take(said)
            except zlib.error:
                return self._over('its compressed data cannot be read', identify=end)
            if data:
                self._delivered = True
                self.size += len(data)
                self.events.append(('data', data))
        if follows is not None:
            # Three may be more, which the header or a later frame tells.
            self._ends(end + follows * _data_s(tones), exact=follows < 3)

    def _control_heard(self, said, tones, end, timely):
        fields = said.fields
        self._reports.append(fields['snr_db'])
        self.rate.report(fields['snr_db'])
        # Bit 0 set makes it the report of a measurement, and an older DISC acknowledges nothing.
        if not fields['bitmap'] & 1 and (said.kind != 'DISC' or fields['flag']):
            if self.outbox.acknowledged(fields['base'], fields['bitmap']):
                self._progress = end
            self._tell_queue()
        if said.kind == 'DISC_ACK':
            return self._over('disconnected', identify=max(end, self._slot.closes if self._slot else end))
        if said.kind == 'DISC':
            at = self._slot_after(end, fields['level'], self.peer.turnaround_s)
            self._plan = Transmission((self._control(tones, 'DISC_ACK', self.peer, snr_db=self._reading,
                                                     base=self.inbox.base, bitmap=self.inbox.bitmap),),
                                      at, at + SLACK_S)
            self._closing = True
            return
        # An answer with no data still says what its next slot has to be long enough for.
        if fields['count'] or said.kind == 'ANSWER' and fields['n']:
            self._peer_tones = fields['tones']
        self._need_floor = fields['floor']
        self._count = fields['count']
        if fields['measure'] and self._measured is None:
            self._measured = 0
        if said.kind == 'HEADER':
            self._grant = fields | dict(floor_header=tones) if timely else None
            self._idle_turns = self._idle_turns + 1 if fields['flag'] and self.outbox.empty else 0
            # The first may come before the caller's program has had time to say anything.
            if self._idle_turns == 2:
                self.events.append(('idle',))
        else:
            self._peer_level, self._peer_wants, self._peer_leaves = fields['level'], fields['n'], fields['flag']
        if timely:
            self._ends(end + fields['count'] * _data_s(fields['tones']), exact=True)

    def _ends(self, when, *, exact):
        """The peer's transmission ends at `when`, or later if a count could not say."""
        if self.leads:
            if self._slot is not None:
                self._slot.ends = max(self._slot.ends or 0., when)
        else:
            known, sure = self._anchor or (0., False)
            self._anchor = max(known, when), exact if when >= known else sure or exact

    # -- calls

    def _called(self, said, frame, tones, start, end):
        snr_db, follows = frame.snr_db, frame.follows
        fields = said.fields
        caller, called = fields['caller'], fields['called']
        if called not in self.calls or not self.listening:
            return
        self._heard_calls[caller] = snr_db
        width = fields['bandwidth']
        if fields['version'] != draft.PROTOCOL:
            return self.events.append(('warning', f'{caller} calls with Aether link version {fields["version"]}; '
                                                  f'ours is {draft.PROTOCOL}, and the two cannot connect'))
        if width not in draft.AIRS or width > self.width:
            return self.events.append(('warning', f'{caller} calls on a width we do not answer on'
                                                  f'{f" ({width} Hz)" if width else ""}'))
        if self.state == self.CALLING:
            # Two stations call each other: the one whose callsign sorts higher goes on.
            if caller != self.peer.call or self.peer.mine > caller:
                return
            self._over(f'{caller} is calling us')
        same = self.active and (self.peer.call, self.peer.session) == (caller, said.session)
        if self.connected and not same and caller == self.peer.call:
            self._over(f'{caller} called again')
        if self.active and not (same and self.state == self.ANSWERED):
            return
        if not self.active:
            self._reset()
            self.state = self.ANSWERED
            self.peer = Peer(caller, called, said.session, width, fields.get('turnaround_s', 0.),
                             fields.get('identifier_s', 0.), self.compress and fields['compression'])
            self._answers, self._ordinary = 0, None
            self.events.append(('calling', caller, called))
        self.opening = frame
        self._last_try = end
        if tones:
            snr = self._ordinary[0] if self._ordinary and start - self._ordinary[1] < _TOGETHER_S else None
        else:
            snr, self._ordinary = snr_db, (snr_db, end)
        # An ordinary frame with nothing behind it can only be answered in its own family.
        quick = not tones and not follows
        floor = not quick and (snr is None or self._answers > 0
                               or snr < draft.CONTROL_SNR_DB[width] + _CALL_CLEAR_DB)
        payload = link.acceptance(said.session, caller, width, level=self.level, snr_db=snr_db,
                                  compression=self.compress, turnaround_s=self.turnaround_s,
                                  identifier_s=self.identifier_s)
        at = self._slot_after(end + (_data_s(True) if follows and not tones else 0), fields['level'],
                              self.peer.turnaround_s)
        self._plan = Transmission((_framed(floor, width, payload),), at, at + SLACK_S)

    def _accepted(self, said, frame, end):
        fields, peer, snr_db = said.fields, self.peer, frame.snr_db
        if (self.state != self.CALLING or said.session != peer.session
                or fields['caller_code'] != link.caller_code(peer.mine)):
            return
        if fields['version'] != draft.PROTOCOL or fields['bandwidth'] != peer.width:
            answer = CallAnswer(f'{peer.call} answered with Aether HF version {fields["version"]} '
                                f'at {fields["bandwidth"]} Hz. We called with version {draft.PROTOCOL} '
                                f'at {peer.width} Hz')
            return self.events.append(('warning', answer))
        peer.turnaround_s, peer.identifier_s = fields['turnaround_s'], fields['identifier_s']
        peer.compression = self.compress and fields['compression']
        self.opening = frame
        self._heard_calls[peer.call] = snr_db
        self._begin(end)
        self.read.append((said, frame))
        self._reading = snr_db
        self.events.append(('snr', snr_db))
        self._peer_level = fields['level']
        self._reports.append(fields['snr_db'])
        self.rate.report(fields['snr_db'])
        self._peer_wants = 2                # room for a station that greets its callers
        self._peer_tones = snr_db < draft.CONTROL_SNR_DB[peer.width] + _CALL_CLEAR_DB
        self._next = end + self._breath()

    def _try(self, now):
        if self._scan_until is None:
            self._scan_until = now + self._scan_s
        if not self._forms and now < self._scan_until:
            self._forms.append('both')
        if not self._forms:
            return self._over('no answer', identify=now)
        form, last = self._forms.pop(0), len(self._forms) == 0
        peer = self.peer
        level = 3 if last and self._tried else min(3, self._tried // 2)
        body = link.connect(peer.mine, peer.call, link.capabilities(peer.width, compression=self.compress, level=level),
                            turnaround_s=self.turnaround_s, identifier_s=self.identifier_s)
        frames = call_frames(peer.width, peer.session, body, form)
        self._tried += 1
        self._slot = _Slot(level, _control_s(form != 'quick'))
        return Transmission(frames, max(self._next, now + self.lead_s))

    # -- transmitting

    def due(self, now, listened=None, receiving=False):
        """The transmission to compose now, or None. `listened` is how far the receiver has read, if that is behind.

        A call is not repeated while the receiver is `receiving` a frame, ours or another contact's."""
        if self._sending:
            return None
        self._listened = now if listened is None else min(now, max(listened, now - _BEHIND_S))
        self._expire(now)
        if self._plan is not None:
            if now < self._plan.at - self.lead_s:
                return None
            plan, self._plan = self._plan, None
            turn = self._kept(plan, now)
            if turn is None and self._closing:
                self._over('disconnected', identify=now)
        elif self.state == self.CALLING:
            waits = self._slot is not None and (receiving or self._still_reading(self._slot))
            turn = self._try(now) if now >= self._next - self.lead_s and not waits else None
        elif self.connected:
            turn = self._lead(now) if self.leads else self._answer(now)
        else:
            return None
        self._sending = turn is not None
        return turn

    def sent(self, start, end):
        """The transmission `due` gave was on the air from `start` to `end`."""
        self._sending = False
        if self.connected and not self.leads:
            self._exchange_s = end - self._spoke
        self._spoke = end
        if self._closing:
            return self._over('disconnected', identify=end)
        if self.state == self.ANSWERED:
            self._answers += 1
        slot = self._slot
        if self.leads and slot is not None and slot.opens is None:
            slot.opens = self._slot_after(end, slot.level, self.turnaround_s)
            slot.closes = slot.opens + SLACK_S + slot.grant_s
            if self.state == self.CALLING:
                self._next = slot.closes + DECODE_S + GUARD_S
            else:
                self._exchange_s = slot.closes - start

    def missed(self, now):
        """The station did not send it, so its slot goes by."""
        self._sending = False
        if self._closing:
            return self._over('disconnected', identify=now)
        if self.leads:
            self._slot = None
            self._next = now + 1.

    def _kept(self, turn, now):
        """A slot kept, or forfeited: nothing goes later than its latest start."""
        at = max(turn.at, now + self.lead_s)
        if at > turn.latest:
            self.level, self._on_time = min(3, self.level + 1), 0
            self.events.append(('late', at - turn.latest))
            return None
        self._on_time += 1
        if self._on_time >= 6 and self.level:
            self.level, self._on_time = self.level - 1, 0
        return turn._replace(at=at)

    def _control(self, floor_frame, kind, peer, /, **fields):
        return _framed(floor_frame, peer.width, link.control_frame(kind, peer.session, **fields))

    def _wants_floor(self):
        """Whether we read the peer too weakly for its ordinary control frames."""
        return self._reading is None or self._reading < draft.CONTROL_SNR_DB[self.peer.width] + _CLEAR_DB

    def _clear(self):
        """Whether our ordinary control frames can be trusted to arrive."""
        least = draft.CONTROL_SNR_DB[self.peer.width] + _CLEAR_DB
        return (not self._need_floor and all(self._slots) and bool(self._reports)
                and all(snr is not None and snr >= least for snr in self._reports))

    def _breath(self):
        """What the peer needs between its last frame's end and our next."""
        return max(DECODE_S, self.peer.turnaround_s - KEY_S) + GUARD_S

    def _state_fields(self):
        """What a header and an answer say of the peer's data."""
        return dict(snr_db=self._reading, base=self.inbox.base,
                    bitmap=self.inbox.bitmap if self._measured is None else self._measured | 1,
                    missed=7 if self._count is None else max(0, self._count - self._got))

    # The caller's turns

    def _lead(self, now):
        slot = self._slot
        if slot is not None:
            self._next = slot.closes + DECODE_S + GUARD_S if slot.ends is None else slot.ends + self._breath()
        if now < self._next - self.lead_s or slot is not None and (
                self._still_reading(slot) or self._waits_for_reply(now)):
            return None
        if slot is not None:
            self._slot_over(slot)
            if self._quiet > SILENT_SLOTS:
                self._leave_behind(now)
                return self._over('no response', identify=now)
        if self._leaves_now(now):
            return self._disc(now)
        level = max(self._peer_level, self._silence_level)
        clear = self._clear()
        data = self.outbox.compose(self.peer.session, FRAMES, self.longest_s - _control_s(not clear))
        grant = min(FRAMES, self._peer_wants)
        window = not data and not grant and self.outbox.empty and now - self._last_word < _IDLE_S
        if data and not self.outbox.waiting and not grant:
            grant, level = 1, max(level, 1)         # room for the peer's program to reply
        answer_floor = self._wants_floor() or bool(grant) and self._peer_tones
        size = min(1, self._idle_turns)
        self._idle_turns = self._idle_turns + 1 if window else 0
        header = self._control(not clear, 'HEADER', self.peer, count=len(data), tones=self.outbox.tones(), level=level,
                               floor=answer_floor, flag=window, slot_tones=self._peer_tones,
                               n=size if window else grant, **self._state_fields())
        self._slot = _Slot(level, draft.WINDOW_S[not clear] * (1 + size) if window
                           else _control_s(answer_floor) + grant * _data_s(self._peer_tones), window)
        self._got, self._count, self._hold = 0, None, None
        self._delivered = self._wrote = False
        return Transmission((header, *data), max(self._next, now + self.lead_s))

    def _still_reading(self, slot):
        """Whether an answer, or the last of its data, may yet be read."""
        if slot.ends is None:
            return self._listened < slot.closes + DECODE_S - self.lead_s
        return self._got < (self._count or 0) and self._listened < slot.ends + DECODE_S

    def _waits_for_reply(self, now):
        """The moment our program takes to answer what was just delivered to it."""
        if self._hold is None:
            waits = self._delivered and self.outbox.empty and not self._peer_wants and not self._leaving
            self._hold = self._next + _REPLY_S if waits else 0.
        elif self._wrote:
            self._hold = min(self._hold, now + self.lead_s + _REPLY_GAP_S)
        self._wrote = False
        return now < self._hold - self.lead_s

    def _slot_over(self, slot):
        self._slot = None
        heard = slot.ends is not None
        self._slots.append(heard or slot.window)
        if heard:
            self._quiet, self._good = 0, self._good + 1
            self._last_word = slot.ends
            if self._good >= 4 and self._silence_level:
                self._silence_level, self._good = self._silence_level - 1, 0
            self._peer_wants = max(0, self._peer_wants - self._got)
        elif not slot.window:
            self._quiet, self._good = self._quiet + 1, 0
            self.rate.silent()
            self._peer_wants = max(1, self._peer_wants)
            if self._quiet >= 2:
                self._silence_level = min(3, self._silence_level + 1)
                self._need_floor = self._peer_tones = True

    def _leaves_now(self, now):
        if self._discs or self._aborting or self._peer_leaves and not self._peer_wants:
            return True
        if not self._leaving:
            return False
        self._asked_at = self._asked_at or now
        return (self.outbox.empty and not self._peer_wants or now - self._asked_at > _LEAVE_S
                or now - max(self._progress, self._asked_at) > max(_STUCK_S, 2 * self._exchange_s))

    def _disc(self, now):
        if self._discs >= _DISCS:
            self._leave_behind(now)
            return self._over('disconnected without the other station\'s word', identify=now)
        if not self.outbox.empty and not self._discs:
            self.events.append(('warning', f'{self.outbox.queued} bytes were not delivered'))
        self._discs += 1
        self.state = self.LEAVING
        level = max(self._peer_level, self._silence_level)
        floor = self._aborting or not self._clear()
        self._slot = _Slot(level, _control_s(floor) + self.peer.identifier_s)
        self._hold = 0.
        return Transmission((self._control(
            floor, 'DISC', self.peer, level=level, floor=floor, flag=True, measure=self.peer.identifier_s > 0,
            snr_db=self._reading, base=self.inbox.base, bitmap=self.inbox.bitmap),),
            max(self._next, now + self.lead_s))

    # The called station's

    def _answer(self, now):
        if self._anchor is None:
            return None
        (ends, exact), grant = self._anchor, self._grant
        at = self._slot_after(ends, grant['level'] if grant else 0, self.peer.turnaround_s)
        if now < at - self.lead_s:
            return None
        if grant is None and not exact:
            return self._forget()           # nothing says where the slot is
        # Without the header, an answer alone in the family last used.
        floor = self._floor = grant['floor'] if grant else self._floor
        latest = at + SLACK_S
        unread = self._got < (self._count or 0) and self._listened < ends + DECODE_S
        if unread and now < latest - self.lead_s - _REPLY_GAP_S:
            return None                    # the rest of its data may yet be read
        room = _data_s(grant['slot_tones']) * grant['n'] if grant else 0.
        if grant and grant['flag']:
            closes = latest + draft.WINDOW_S[grant['floor_header']] * (1 + min(1, grant['n']))
            if self.outbox.empty and not self._leaving:
                return self._forget() if now > closes else None
            at, latest = max(at, now + self.lead_s), closes - _control_s(floor)
            room = latest - at
            if room < 0:
                return self._forget()
        if unread:
            self.level, self._on_time = min(3, self.level + 1), 0
        wanted = self.outbox.wanted
        data = self.outbox.compose(self.peer.session, FRAMES, min(room, self.longest_s - _control_s(floor)))
        answer = self._control(floor, 'ANSWER', self.peer, count=len(data), tones=self.outbox.tones(), level=self.level,
                               floor=self._wants_floor(), flag=self._leaving, n=wanted, **self._state_fields())
        self._forget()
        return self._kept(Transmission((answer, *data), at, latest), now)

    def _forget(self):
        """The slot has been answered or let go."""
        self._anchor = self._grant = None
        self._got, self._count = 0, None

    def _expire(self, now):
        if self.state == self.ANSWERED and now - self._last_try > LINK_TIMER_S:
            self._over('the caller went no further', identify=now)
        elif self.connected and now - self._alive > max(LINK_TIMER_S, 4 * self._exchange_s):
            self._leave_behind(now)
            self._over('link timeout', identify=now)


def call_frames(width, session, body, form):
    return tuple(
        Frame(kind, link.data_frame('CONNECT_REQ', kind.payload, body, session=session), 0, air)
        for kind, air, forms in ((draft.CALLING[width], draft.AIRS[width], ('quick', 'both')),
                                 (TONE_KINDS[1], None, ('floor', 'both'))) if form in forms)


def _framed(tones, width, payload):
    """A control frame of either family."""
    air = None if tones else draft.AIRS[width]
    return Frame(FLOOR if tones else air.control, payload, 0, air)
