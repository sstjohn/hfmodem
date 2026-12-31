# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Caller clock and the answer slots of a Mercury contact."""
from collections import deque
from dataclasses import dataclass, field, replace
from math import inf
import secrets

import numpy as np

from hfmodem.core import mark
from hfmodem.core.contact_end import CallAnswer
from . import frames as f
from .blocks import BadBlock, Reader, Writer
from .modem import WAVEFORMS, tones
from .profile import CONTROL, FAST_CONTROL, KEYDOWN, LADDERS, MODES, NARROW, RATE, WIDE, fits
from .sequences import patterns


@dataclass(frozen=True)
class Burst:
    name: str
    payloads: tuple
    seed: int = 0
    latest: float = inf
    pattern: tuple = ()
    control: "Burst | None" = None
    source: bytes | None = field(default=None, compare=False, repr=False)

    @property
    def duration(self):
        m = MODES[self.name]
        if self.pattern:
            return .3+m.carriers/400
        prefix = self.control.duration if self.control else 0.
        return prefix+.3+len(self.payloads)*m.samples/RATE+(len(self.payloads)-1)*m.gap

    def render(self, waves=WAVEFORMS, *, marked=False):
        chunks = [np.zeros(800, np.float32)]
        if self.control:
            # The control tail and data lead together give the 300 ms gap.
            chunks.insert(0, self.control.render(waves))
        if self.pattern:
            chunks.append((.8*tones(self.pattern, MODES[self.name].carriers)).astype(np.float32))
        for i, payload in enumerate(self.payloads):
            wave = waves[self.name]
            if i:
                chunks.append(np.zeros(round(wave.mode.gap*RATE), np.float32))
            chunks.append(wave.modulate(payload, self.seed))
        chunks.append(np.zeros(1600, np.float32))
        audio = np.concatenate(chunks)
        if marked and not self.seed and self.payloads and self.payloads[0][0] >> 5 == 6:
            # The code starts at key-down. Keep the lead and tail silent.
            on = slice(len(chunks[0]), -len(chunks[-1]))
            audio[on] = mark.put(audio, RATE)[on]
        return audio


def slot_end(end, sent, answer, count, floor, pattern=False, *, status=CONTROL):
    delay = .8 if pattern else MODES[sent].delay
    air = .64 if pattern else max(MODES[answer].charge(max(1, count)), MODES[status].air)
    close = end+.9+delay+.61+air
    if answer == floor and (count > 1 or pattern):
        close += 2*(.61+air+delay+5.9+.61+MODES[floor].air)
    return close


class Session:
    """Times are seconds on the capture clock. Only the owner mutates this state."""
    def __init__(self, waves=WAVEFORMS, *, limit=KEYDOWN, width=2300, calls=(), randbelow=None):
        self.randbelow = randbelow
        self.waves, self.limit = waves, limit
        self.width, self.calls = width, calls
        self.listening = False
        self.events = deque()
        self.state = "idle"
        self.when = self.latest = self.last = inf
        self.muted = -inf
        self.seed = 0
        self.available = set()
        self.number = -1
        self.caller = False
        self.tx = None
        self.answer = None
        self.retry = None
        self.recent = None
        self.peer_closed = None
        self.closed_polls = 0
        self.expired = None
        self.opened = self.closes = -inf
        self.closing = False
        self.hangups = 0
        self.waiting_for = None

    @property
    def active(self):
        return self.state != "idle"

    @property
    def pending(self):
        return self.tx.pending if self.tx else 0

    def prepare(self, stopping=None):
        for name, wave in self.waves.items():
            if stopping is not None and stopping.is_set():
                return
            wave.prepare()
            self.available.add(name)

    def can_send(self, name):
        return name in self.available and fits(MODES[name], self.limit)

    def require_call(self, width):
        if width not in LADDERS:
            raise ValueError("invalid Mercury bandwidth")
        if not any(self.can_send(w) for w in (CONTROL, LADDERS[width][0], NARROW)):
            raise ValueError("no usable Mercury waveform")

    def receive_rungs(self):
        yield 0
        yield self.want
        # The peer keeps its rung until it receives a grant with a nonzero count.
        if self.proven is not None:
            yield self.proven

    def targets(self):
        modes = [CONTROL, NARROW, WIDE]
        if self.state in ("linked", "answering", "closing") and self.seed:
            modes = [CONTROL, FAST_CONTROL]
            modes.extend(self.ladder[r] for r in self.receive_rungs())
            if self.state == "answering":
                modes += [NARROW, WIDE]
        if self.recent:
            modes.append(FAST_CONTROL)
        return [name for name in dict.fromkeys(modes) if name in self.available]

    def dial(self, src, dst, now, session=None):
        if self.active:
            raise ValueError("Mercury is busy")
        self.require_call(self.width)
        self.recent = self.expired = None
        self.source, self.target = src.upper(), dst.upper()
        self.session = session or self.new_session()
        self.tones = not self.can_send(CONTROL)
        self.request = f.call(src, dst, self.session, self.width, self.tones)
        self.state, self.caller, self.when = "calling", True, now
        self.last, self.tries = now, 0
        self.latest = inf

    def send_cq(self, call, width, now):
        self.require_call(width)
        if self.active:
            raise ValueError("Mercury is busy")
        name = next(w for w in (CONTROL, LADDERS[width][0], NARROW) if self.can_send(w))
        self.answer = self.short(name, f.cq(call, width))
        self.cq_width = width
        self.state, self.when = "cq", now
        self.caller = True

    def short(self, name, data, seed=0):
        length = MODES[name].payload
        if seed and length > 14:
            data = b"\x07"+data
        return Burst(name, (data.ljust(length, b"\0"),), seed)

    def finish(self, reason=None, *, peer_closed=None):
        self.peer_closed = peer_closed
        if self.active:
            if reason:
                self.events.append(("warning", reason))
            if self.state not in ("cq", "replying"):
                self.events.append(("over", peer_closed is not None, self.pending))
                self.events.append(("disconnected",))
        self.state, self.seed, self.tx = "idle", 0, None
        self.when = self.latest = self.last = inf
        self.answer = self.retry = None
        self.waiting_for = None
        self.hangups, self.closing, self.number = 0, False, -1
        self.opened = self.closes = -inf

    def close(self, *, sign_off=False):
        if self.state == "linked":
            self.closing = True
            self.signing_off |= sign_off
        elif self.state in ("calling", "answering"):
            self.finish()

    def hang_up(self, now):
        """Close without waiting for the bytes the peer has not confirmed."""
        self.close()
        if self.state == "linked" and self.caller:
            # sent() still has to book the answer slot if a burst is in progress.
            self.departing = True
            self.place(max(now, self.when))

    def setup(self, width, mode, nonce, rung, snr, peer_deaf, peer_tones):
        ladder = LADDERS[width]
        if mode == NARROW:
            ladder = (NARROW,)+ladder[1:]
        self.ladder, self.bandwidth = ladder, width
        self.lowest = self.lowest_rung(ladder)
        self.size = 23 if not rung else 24
        self.seed = f.seed(self.session, nonce, self.size, self.source, self.target)
        self.tx, self.rx = Writer(self.seed, self.size), Reader(self.seed)
        # A callee called on tones may not read the short control frames. A caller answered on them says nothing of the kind.
        self.deaf = not self.lowest and (mode in (NARROW, WIDE) and not self.caller or snr < -7.5 or self.tones)
        self.peer_deaf, self.peer_tones = peer_deaf, peer_tones
        self.level, self.peer_level = snr, None
        self.departing = self.signing_off = False
        self.grant = rung
        self.proven = self.last_data = self.repeated = None
        self.confirmed, self.barren = None, 0
        self.repair_below = None
        self.failures = [0]*len(ladder)
        self.retry_at = [-inf]*len(ladder)
        self.floor_misses = 0
        self.want = self.choose_rung(rung, -inf)
        self.waiting_for = None
        self.count = self.length = 1
        self.loss, self.questions, self.rounds = 2, 0, 0
        self.received = set()
        self.announced = None
        self.peer_more = self.ack_due = False
        self.progress = inf
        self.peer_report = self.rx.state()[:2]
        self.pause = 0.
        self.slot = 0
        self.pattern_after = self.again = False
        self.pattern_run = 0
        self.peer_quiet_until = -inf
        self.last_round = None
        self.turn = self.question = False

    def connected(self):
        self.state = "linked"
        self.events.append(("connected", self.source, self.target, str(self.bandwidth)))

    def lowest_rung(self, ladder):
        for rung, name in enumerate(ladder[:7]):
            if name in self.available:
                return rung
        raise ValueError("no readable Mercury data waveform")

    def speed(self, db, width):
        thresholds = (-inf, -5, -2, 1, 7, 11, 16.5)
        ladder = LADDERS[width]
        return max((i for i, name in enumerate(ladder[:7]) if db >= thresholds[i]
                    and name in self.available), default=self.lowest_rung(ladder))

    def tracking_limit(self, db):
        if self.peer_tones:
            return 0
        thresholds = {
            500: (-inf, -7, -6, 0, 1, 6, 7.5),
            2300: (-inf, -6.5, -3, 0, 3, 5.5, 9.5, 18),
            2750: (-inf, -6.5, -3, 0, 3, 6.5, 13.5, 18.5),
        }
        return max(i for i, minimum in enumerate(thresholds[self.bandwidth]) if db >= minimum)

    def choose_rung(self, desired, now):
        lowest = self.lowest
        if self.floor_misses == 2:
            lowest = next((r for r, name in enumerate(self.ladder) if r and name in self.available), 0)
        return max((r for r in range(lowest, desired+1) if self.ladder[r] in self.available
                    and self.retry_at[r] <= now), default=lowest)

    def missed_round(self, rung, now, poll=False, question=False):
        if self.floor_misses == 1:
            self.floor_misses = 0
        limit = self.tracking_limit(self.level)
        alternate = self.floor_misses == 2 and rung and limit < self.choose_rung(0, now)
        if poll and rung == self.proven and self.repeated != rung and not alternate:
            self.repeated = rung
            return
        self.repeated = None
        self.failures[rung] += 1
        self.retry_at[rung] = now+15*2**min(4, self.failures[rung]-1)
        desired = rung-1
        if self.proven is not None and self.proven < rung:
            desired = self.proven
        if self.floor_misses == 2 and not rung:
            desired = limit
        elif question:
            desired = min(desired, limit)
        self.want = 0 if alternate else self.choose_rung(desired, now)
        self.length, self.loss = 1, 15
        self.again = False

    def place(self, at, delay=inf):
        self.when, self.latest = at, at+delay

    def negotiate(self, name, data, db, end, now):
        a, session = data[:2]
        if a >> 5 == 5 and a & 3:
            self.events.append(("cqframe", f.decode_call(data[1:]), str(f.WIDTHS[a & 3]), db))
            return
        if a >> 5 != 6 or not a & 3 or not session & 127:
            return
        width = min(self.width, f.WIDTHS[a & 3])
        revision = a >> 2 & 3
        only = bool(a & 16)
        if session & 128:
            if self.state != "calling" and not (self.state == "idle" and self.expired and now < self.expired):
                return
            if session != 128+self.session or data[2:6] != f.address(self.source)+f.address(self.target):
                return
            if revision != f.REVISION:
                self.finish(CallAnswer(f"{self.target} answered with a different version of Mercury"))
                return
            rung = data[8] & 7
            if data[8] & 240 or rung == 7 or data[8] & 8 and rung or any(data[10:]):
                return
            if self.state == "idle":
                self.state = "replying"
                self.answer = self.short(name, f.disconnect(self.session, db))
                self.place(end+.5, MODES[name].delay)
                return
            self.setup(width, name, int.from_bytes(data[6:8], "little"), rung, db, bool(data[8] & 8), only)
            self.peer_level = data[9]-128 if data[9] else None
            self.last, self.expired = end, None
            self.connected()
            self.place(end+.7)
            return
        if not self.listening or now > end-.2+MODES[name].delay:
            return
        target = next((c for c in self.calls if f.address(c) == data[2:4]), None)
        if not target:
            return
        source = f.decode_call(data[4:])
        if self.active and (self.caller or source != self.source):
            return
        if revision != f.REVISION:
            self.events.append(("warning", f"{source} calls with Mercury revision {revision}. "
                                f"We use revision {f.REVISION}."))
            return
        repeat = self.active and session == self.session
        if self.active and not repeat:
            self.finish()
        if repeat and self.state != "answering":
            return
        if not repeat:
            lowest = self.lowest_rung(LADDERS[width])
            self.recent = self.expired = None
            self.source, self.target, self.session = source, target, session
            self.caller, self.tones = False, not self.can_send(CONTROL)
            self.state = "answering"
            nonce = (self.randbelow or secrets.randbelow)(65536)
            low = not lowest and (name != CONTROL or db < -7.5 or self.tones)
            rung = lowest if low or only else self.speed(db, width)
            self.setup(width, name, nonce, rung, db, only, only)
            self.accept = f.accept(source, target, session, width, nonce, rung, db, low, self.tones)
            self.floor_reply = False
            self.events.append(("pending",))
        self.last = end
        self.floor_reply = repeat and name == CONTROL and not self.floor_reply and self.can_send(self.ladder[0])
        reply = self.ladder[0] if self.floor_reply else name
        if self.can_send(reply):
            if reply == NARROW:
                self.ladder = (NARROW,)+self.ladder[1:]
            self.answer = self.short(reply, self.accept)
            self.place(end+.5, MODES[name].delay)

    def control_mode(self):
        if (not self.lowest and (self.peer_deaf or self.tones or self.last < self.peer_quiet_until)
                and self.can_send(self.ladder[0])):
            return self.ladder[0]
        if self.bandwidth > 500 and self.peer_level is not None and self.peer_level >= 3 and self.can_send(FAST_CONTROL):
            return FAST_CONTROL
        return CONTROL

    def request_count(self, count):
        return min(count, MODES[self.ladder[self.want]].maximum)

    def control(self, count=0, kind=0):
        base, needs, gap = self.rx.state()
        waiting = sum(self.pending > n for n in (0, 90, 460))
        # With no count the rung is a hint, and has to be one this station reads.
        rung = self.want if count or self.peer_more or self.lowest else 0
        return f.Control(kind, bool(self.pending), self.number, self.deaf,
                         rung, self.request_count(count), self.level, self.loss,
                         base, needs, gap, highest=(self.tx.next-1) & 15,
                         uncut=bool(self.tx.queue), hint=True, waiting=waiting)

    def poll(self, count, kind=0):
        if self.closing and not self.pending:
            kind = 3
        message = self.control(count, kind)
        if kind == 2:
            message = replace(message, base=0, needs=(0,)*8, gap=0, loss=0)
        return self.short(self.control_mode(), message.pack(), self.seed)

    def data_rung(self, reply_count):
        """A change outside the grant needs a separate control frame to tune the receiver."""
        small = self.pending <= self.size-4 or not self.tx.queue and self.tx.needed == 1
        ceiling = self.grant
        if self.repair_below is not None:
            ceiling = min(ceiling, self.repair_below-1)
        elif not small or self.peer_level is None:
            return self.grant
        if self.peer_tones or self.peer_deaf or self.tones:
            return self.grant
        if self.peer_level is not None:
            ceiling = min(ceiling, self.tracking_limit(self.peer_level))
        prefix = self.control_mode()
        costs = {}
        for rung in range(ceiling+1):
            name = self.ladder[rung]
            mode = MODES[name]
            announce = (rung and rung != self.grant) or reply_count is not None and (not rung or mode.payload < 48)
            limit = self.limit
            air = mode.samples/RATE+.3
            if announce:
                if not self.can_send(prefix):
                    continue
                limit -= MODES[prefix].air+.3
                air += MODES[prefix].samples/RATE+.3
            if self.can_send(name) and fits(mode, limit):
                costs[rung] = air if small else -rung
        return min(costs, key=costs.get, default=self.grant)

    def round(self, *, reply_count=None):
        """A reply count of zero acknowledges the peer without asking for more."""
        announce = False
        if self.caller and not self.retry and not self.pattern_after:
            rung = self.data_rung(reply_count)
            if rung != self.grant:
                self.grant, self.count = rung, 1
                announce = bool(rung)
                if announce and reply_count is None:
                    reply_count = 0
        name = self.ladder[self.grant]
        mode = MODES[name]
        if not self.can_send(name):
            return
        embedded = not announce and reply_count is not None and self.caller and self.grant != 0 and mode.payload >= 48
        prefix = None
        limit = self.limit
        if reply_count is not None and not embedded:
            prefix = self.control_mode()
            if not self.can_send(prefix):
                return
            limit -= MODES[prefix].air+.3
        count = min(self.count, mode.maximum)
        while count and not fits(mode, limit, count):
            count -= 1
        groups = self.tx.round(mode, count, floor=not self.grant, repeat=self.pattern_after, control=embedded)
        if not groups:
            return
        report = control = None
        if reply_count is not None:
            report = replace(self.control(reply_count), own_rung=self.grant,
                             own_count=len(groups), own_number=self.number)
            if prefix:
                control = self.short(prefix, report.pack(), self.seed)
        self.credit = {}
        for group in groups:
            for part in group:
                number = self.tx.next-1-(self.tx.next-1-part.block) % 16
                self.credit[number] = self.credit.get(number, 0)+len(part.pieces)
        payloads = tuple(f.Data(self.number, self.tx.next-1, group, len(groups)-1-j,
                                bool(self.tx.queue), 0 if self.caller else self.slot,
                                self.pattern_after, self.deaf, report if embedded and not j else None).pack(mode.payload)
                         for j, group in enumerate(groups))
        self.repair_below = None
        # A short pattern or a blind fallback leaves two rounds covered by one report.
        self.provisional = self.pattern_after or bool(self.retry)
        self.pattern_after = False
        self.last_round = self.number, self.grant, len(groups)
        self.rounds += 1
        # Only systematic pieces carry source bytes. The rest are parity.
        source = b"".join(b"".join(part.pieces)[:max(0, (part.k-part.index)*self.size-part.fill-4)]
                          for group in groups for part in group)
        return Burst(name, payloads, self.seed, control=control, source=source)

    def feedback(self, msg):
        """Return whether the peer confirmed anything or named another rung."""
        useful = False
        self.peer_deaf, self.peer_level = msg.deaf, msg.snr
        if msg.kind != 1:
            self.peer_more = msg.more
        if msg.kind in (0, 3):
            report = msg.base, msg.needs
            if report != self.peer_report:
                self.peer_report = report
                self.progress = self.last
            before, needed = self.pending, self.tx.needed
            expected = needed
            if self.retry and msg.loss:
                for i, n in self.credit.items():
                    block = self.tx.window[i]
                    expected -= min(n, block.need, len(block.source))
            self.tx.confirm(msg)
            if self.pending != before:
                self.events.append(("buffer", self.pending))
            if self.last_round and (self.pending < before or self.tx.needed < needed):
                self.confirmed, useful = self.last_round[1], True
                self.repair_below = None
            if self.retry and msg.loss and self.tx.needed > expected:
                # A bare status on the first probe does not establish a working data rung.
                if msg.count or msg.more or not self.provisional and (self.confirmed is not None or self.rx.delivered):
                    self.repair_below = self.last_round[1]
            if not msg.count and msg.hint and msg.rung not in (0, self.grant):
                self.grant, self.count, useful = msg.rung, 1, True
        if msg.count and msg.kind != 1:
            self.grant, self.count, useful = msg.rung, msg.count, True
        if msg.kind == 3:
            self.closing = True
        if msg.kind == 2 and not msg.more:
            self.events.append(("peer_idle",))
        return useful

    def heard(self, name, reception, end, now=None):
        """End includes the 200 ms tail. Late frames contribute bytes but grant no reply."""
        if now is None:
            now = end
        if end <= self.muted or name not in MODES:
            return
        raw, db = reception.payload, reception.snr
        mode = MODES[name]
        if not reception.seed:
            recent = not self.active and self.listening and self.recent and now <= self.recent[0]
            if ((recent or self.state in ("answering", "linked", "closing"))
                    and raw[:6] == bytes([0, 4, 0, self.session, 0, 0])):
                if any(raw[7:]):
                    return
                self.disconnect_heard(end, now)
            elif name in (CONTROL, WIDE, NARROW) and raw[0] in (0xe0, 0xe1, 0xe2, 0xe3):
                self.events.append(("public_frame", raw, db))
            elif name in (CONTROL, WIDE, NARROW):
                try:
                    self.negotiate(name, raw[:14], db, end, now)
                except ValueError:
                    return
            return
        if not self.active and self.recent and self.listening:
            until, old_seed = self.recent
            if (now <= min(until, end+mode.delay) and reception.seed == old_seed
                    and self.closed_polls < 2 and (name in (CONTROL, FAST_CONTROL) or raw[0] == 7)):
                try:
                    poll = f.Control.read(raw if len(raw) == 14 else raw[1:15], self.ladder)
                except ValueError:
                    return
                if poll.kind in (0, 3) and poll.count:
                    self.closed_polls += 1
                    self.state = "replying"
                    self.answer = self.short(self.ladder[0] if poll.deaf or self.tones else CONTROL,
                                             f.disconnect(self.session, db))
                    self.place(end+.9, mode.delay)
            return
        if reception.seed != self.seed or self.state not in ("answering", "linked", "closing"):
            return
        msg = data = None
        try:
            if name in (CONTROL, FAST_CONTROL) or raw[0] == 7:
                msg = f.Control.read(raw if len(raw) == 14 else raw[1:15], self.ladder)
                number = msg.number
            else:
                rung = self.ladder.index(name)
                if rung not in self.receive_rungs():
                    return
                data = f.Data.read(raw, self.size, self.ladder, rung)
                number, msg = data.number, data.control
        except ValueError:
            return
        if self.caller and number != self.number:
            return
        if not self.caller:
            # A grant in the first frame applies through the end of this round.
            if msg or number != self.number or not self.ack_due:
                self.turn = bool(msg and msg.count and msg.kind in (0, 3))
                self.question = bool(msg and msg.kind == 1)
            if number != self.number:
                self.received.clear()
            self.number = number
            self.slot, self.answer = 0, None
            self.place(inf)
        if self.state == "answering":
            self.connected()
        self.again = False
        self.repeated = None
        self.last, self.level = end, db
        if self.waiting_for is not None:
            # A busy reply without a round can reveal a key limit. Silence cannot.
            busy = (not self.want and rung != 0) if data else msg.more and not msg.own_count
            if not self.want and self.floor_misses < 2:
                self.floor_misses = self.floor_misses+1 if busy else 0
            if busy and self.floor_misses == 2:
                self.missed_round(self.want, now)
        self.waiting_for = None
        self.opened = self.closes = -inf
        self.events.append(("snr", db))
        # To a deaf station the peer sends no short control frame, so any frame can end it.
        if self.deaf or name in (CONTROL, FAST_CONTROL):
            self.deaf = not self.lowest and (db < (-6 if self.deaf else -7.5) or self.tones)
        asked, self.questions = self.questions, 0
        delay = mode.delay
        if msg:
            if self.feedback(msg):
                self.barren = 0
            elif asked:
                # Repeated silence before a report of nothing new is already a second failure.
                self.barren += 1+(asked > 2)
                short_repair = self.repair_below and self.tx.needed == 1 and not self.tx.queue
                if self.barren >= 2 and (asked > 2 or not short_repair) and self.can_send(self.ladder[0]):
                    self.grant, self.count = 0, 1
            if not self.caller and msg.kind == 1:
                # The question describes the old round. Keep its actual receive state.
                if self.last_data != (msg.own_number, msg.rung):
                    self.peer_more = True
                    # A caller asks only after the rung before ours has failed too.
                    if msg.rung <= self.want:
                        self.missed_round(self.want, now, question=True)
            elif not data:
                self.last_data = None
            self.announced = None
            if msg.kind in (0, 3) and msg.own_count:
                self.announced = msg, mode.delay
                self.want = msg.own_rung if self.ladder[msg.own_rung] in self.available else self.lowest
                self.length = msg.own_count
                if not data:
                    incoming = MODES[self.ladder[msg.own_rung]]
                    end += .3+incoming.charge(self.length)
                    delay = max(delay, incoming.delay)
                    self.ack_due = self.peer_more = True
        self.retry = None
        if data and self.announced:
            poll, control_delay = self.announced
            if (poll.own_number, poll.own_rung) == (number, rung):
                delay = max(delay, control_delay)
            else:
                self.announced = None
                self.turn = False
        if data:
            self.last_data = number, rung
            self.proven = rung
            self.failures[rung] = 0
            self.retry_at[rung] = -inf
            self.received.add(data.following)
            before = self.rx.state()
            try:
                for part in data.segments:
                    delivered = self.rx.add(part)
                    if delivered:
                        self.events.append(("data_received", delivered))
            except BadBlock as exc:
                self.finish(str(exc))
                return
            if self.rx.state() != before:
                self.progress = self.last
            self.peer_more = data.uncut or (data.highest-self.rx.base) % 16 < 8
            self.peer_deaf, self.ack_due = data.deaf, True
            end += data.following*(mode.samples/RATE+mode.gap)
            if data.following:
                if self.caller:
                    self.place(end+.5)
                elif now <= end+delay:
                    self.place(end+.9, delay)
                    self.first_slot, self.grant_delay = self.when, delay
                return
            history = self.loss//2 if self.loss < 15 else 0
            expected = max(self.received)+1
            if self.peer_more and not data.pattern:
                expected = max(expected, self.length)
            self.loss = max(history, round(15*(1-len(self.received)/expected)))
            target = self.tracking_limit(db)
            previous = self.want, self.length
            desired = min(rung+1, target) if self.loss <= 4 else max(0, rung-1)
            self.want = self.choose_rung(desired, now)
            consecutive = 3 if db >= 12 and self.bandwidth == 500 else 2
            self.length = self.request_count(consecutive) if self.want == rung else 1
            outstanding = (data.highest-self.rx.base+1) % 16
            self.again = (previous == (rung, len(self.received)) == (self.want, self.length)
                          and max(self.received)+1 == len(self.received) and outstanding < 6)
        if self.caller:
            self.turn = bool(msg and msg.more and self.rounds >= 2)
            self.pause = min(60., 2*self.pause or 3.) if msg and msg.kind == 2 and not msg.more else 0.
            self.place(end+(.5 if self.pending or self.closing else max(.5, self.pause)))
        elif not (msg and msg.kind == 3 and not msg.count and not msg.own_count) and now <= end+delay:
            self.place(end+.9, delay)
            self.first_slot, self.grant_delay = self.when, delay

    def disconnect_heard(self, end, now):
        seed = self.seed if self.active else self.recent[1]
        if self.active and not self.caller:
            self.recent, self.closed_polls = (end+60, self.seed), 0
        if self.state == "closing" or now > end+.5+.8:
            self.finish(peer_closed=True)
            return
        ack = patterns(seed, self.waves[CONTROL].tables)[0]
        self.answer = Burst(self.pattern_mode, (), pattern=tuple(ack))
        if self.active:
            self.state, self.hangups = "closing", 3
        else:
            self.state = "replying"
        self.place(end+.5, .8)

    @property
    def pattern_mode(self):
        return NARROW if self.ladder[0] == NARROW else WIDE

    def pattern(self, end, stop=False):
        if self.state not in ("linked", "closing") or not self.opened <= end <= self.closes:
            return
        if self.state == "closing":
            if not stop:
                self.finish(peer_closed=False)
            return
        if not self.last_round:
            return
        self.retry, self.last, self.pattern_after = None, end, True
        self.confirmed, self.barren = self.last_round[1], 0
        self.turn = not self.caller
        self.received.clear()
        if not self.caller:
            self.number = (self.number+1) % 16
            self.slot = 0
            self.first_slot, self.grant_delay = end+.9, .8
        for i, n in self.credit.items():
            block = self.tx.window.get(i)
            if block and (self.grant or stop):
                block.need = max(0, min(len(block.source), block.need)-n) if self.grant else 0
        if stop and not self.grant:
            self.last_round = None
        self.place(end+(.7 if self.caller else .9), inf if self.caller else .8)
        self.opened = self.closes = -inf

    def new_session(self):
        return 2*(1+(self.randbelow or secrets.randbelow)(63))

    def next_call(self):
        """Six short calls for a station that scans, then a slow one before every three more."""
        slow = [m for m in ((NARROW,) if self.width == 500 else (WIDE, NARROW)) if self.can_send(m)]
        after = self.tries-6
        if self.tones:
            name = slow[self.tries % len(slow)]
        elif slow and after >= 0 and after % 4 == 0:
            name = slow[after//4 % len(slow)]
        else:
            name = CONTROL
        if self.tries:
            # A repeat within a session is answered on the slow tones, which costs 24 s of listening
            # and leaves the contact there. A call of its own is answered as short as it was sent.
            old = self.session
            while self.session == old:
                self.session = self.new_session()
            self.request = f.call(self.source, self.target, self.session, self.width, self.tones)
        self.tries += 1
        return self.short(name, self.request)

    def linked_burst(self):
        if self.caller:
            self.number = (self.number+1) % 16
            self.received.clear()
            if self.retry:
                old, rung, count = self.retry
                if self.confirmed is not None and self.confirmed < rung:
                    # A peer that missed the round goes back to the rung before it.
                    self.grant, self.count = self.confirmed, 1
                    burst = self.round()
                    if burst:
                        return burst
                self.questions += 1
                ask = f.Control(1, number=self.number, deaf=self.deaf, rung=rung, count=count,
                                snr=-24, needs=(0,)*8, gap=0, own_number=old, highest=0)
                return self.short(self.control_mode(), ask.pack(), self.seed)
            if self.ack_due or self.turn:
                count = self.length if self.peer_more else 0
                acknowledge = self.ack_due
                self.ack_due = self.turn = False
                self.rounds = 0
                if acknowledge and self.pending:
                    burst = self.round(reply_count=count)
                    if burst:
                        return burst
                return self.poll(count)
            if self.pending:
                # A status without a grant did not tell the peer to listen on the floor.
                if not self.grant and self.barren:
                    burst = self.round(reply_count=0)
                    if burst:
                        return burst
                burst = self.round()
                if burst:
                    return burst
            return self.poll(self.length)
        if self.turn and self.pending and not self.ack_due:
            burst = self.round()
            if burst:
                return burst
        limit = 12 if self.level < -10 and not self.pending else 4
        if (self.again and self.ack_due and self.peer_more and not self.pending and not self.closing
                and self.pattern_run < limit):
            pair = patterns(self.seed, self.waves[CONTROL].tables)
            self.pattern_run += 1
            self.ack_due = False
            stop = self.want == 0 and not self.rx.window
            return Burst(self.pattern_mode, (), pattern=tuple(pair[int(stop)]))
        self.pattern_run = 0
        if self.ack_due or self.question or self.peer_more:
            self.ack_due = False
            count = self.length if self.peer_more else 0
            if self.turn and self.pending and (self.received or self.announced):
                burst = self.round(reply_count=count)
                if burst:
                    return burst
            return self.poll(count)
        return self.poll(0, 2)

    def disconnect_due(self):
        if self.state == "closing":
            return True
        if not self.caller or not self.closing:
            return False
        if self.departing:
            return True
        if self.signing_off:
            return not self.tx.queue and not self.ack_due
        return not self.pending and not self.ack_due and not self.peer_more

    def due(self, now):
        if not self.active or now < self.muted:
            return
        if self.waiting_for is not None and now >= self.waiting_for:
            self.missed_round(self.want, now, poll=self.caller)
            if self.caller:
                self.turn = self.peer_more = True
            self.waiting_for = None
        if self.state == "linked" and self.announced and not self.received and now >= self.when:
            self.missed_round(self.want, now)
            self.announced = None
        quiet = now-self.last
        if self.state == "calling" and quiet >= 300:
            self.expired = now+60
            self.finish("Mercury call timed out")
            return
        if self.state == "answering" and quiet >= 240:
            self.finish()
            return
        if self.state == "linked":
            if not self.pending and not self.peer_more:
                self.progress = inf
            elif self.progress == inf:
                self.progress = now
            if quiet >= (120 if self.closing else 240) or now-self.progress >= 600:
                self.state, self.hangups = "closing", 2
                self.place(max(now, self.when) if self.caller else now)
        if now < self.when:
            return
        if now > self.latest:
            if self.state in ("closing", "replying"):
                self.finish(peer_closed=True if self.answer and self.answer.pattern else None)
            else:
                self.place(inf)
                self.answer = None
            return
        latest = self.latest
        self.place(inf)
        if self.answer:
            burst, self.answer = self.answer, None
        elif self.state == "calling":
            burst = self.next_call()
        elif self.state == "answering":
            return
        elif self.disconnect_due():
            self.state = "closing"
            self.hangups += 1
            use_floor = quiet < 240 and not self.lowest and (self.tones or self.peer_deaf)
            name = self.ladder[0] if use_floor and self.can_send(self.ladder[0]) else CONTROL
            burst = self.short(name, f.disconnect(self.session, self.level))
            if self.hangups >= 3 and (quiet >= 240 or self.peer_level is not None and self.peer_level < -3):
                if fits(MODES[name], self.limit, 2):
                    burst = replace(burst, payloads=burst.payloads*2)
        else:
            if not self.lowest and (quiet >= 150 or quiet >= 90 and self.questions >= 2):
                if self.can_send(self.ladder[0]):
                    self.grant = 0
                if self.floor_misses < 2:
                    self.want = 0
                self.peer_deaf = True
            if self.questions >= 2 and self.level < -3:
                self.peer_quiet_until = now+60
            elif now >= self.peer_quiet_until:
                self.peer_quiet_until = -inf
            burst = self.linked_burst()
        if not burst.pattern and not self.can_send(burst.name):
            self.finish("required Mercury waveform unavailable: "+burst.name)
            return
        return replace(burst, latest=latest)

    def sent(self, burst, end):
        self.muted = end
        name = burst.name
        if self.state == "calling":
            self.place(end-.2+{NARROW: 37.5, WIDE: 24}.get(name, 8))
        elif self.state in ("cq", "replying"):
            self.finish()
        elif self.state == "closing":
            if self.hangups >= 3:
                self.finish(peer_closed=True if burst.pattern else None)
            else:
                self.place(end+{NARROW: 32, WIDE: 18}.get(name, 8))
                self.opened, self.closes = end+.5, self.when
        elif self.state == "linked":
            self.announced = None
            if burst.pattern:
                return
            floor = self.ladder[0]
            data = name not in (CONTROL, FAST_CONTROL) and burst.payloads[0][0] != 7
            if not data or burst.control:
                raw = (burst.control or burst).payloads[0]
                poll = f.Control.read(raw if len(raw) == 14 else raw[1:15], self.ladder)
            else:
                poll = f.Data.read(burst.payloads[0], self.size, self.ladder, self.grant).control
            if self.caller:
                if data:
                    self.retry = self.last_round
                count = poll.count if poll and poll.kind in (0, 3) else 0
                status = floor if self.deaf or self.peer_tones else CONTROL
                answer = self.ladder[poll.rung] if count else status
                close = slot_end(end, name, answer, count, floor, status=status)
                if burst.control:
                    # With only the prefix decoded the peer times the round by its charge.
                    mode = MODES[name]
                    close += len(burst.payloads)*max(0., mode.air-mode.samples/RATE)
                    close += max(0., MODES[burst.control.name].delay-mode.delay)
                if data and count:
                    # A lost status frame may still be followed by the full grant.
                    close += .3+MODES[status].air
                if data:
                    self.opened, self.closes = end+1.45, close+.8
                else:
                    self.opened = self.closes = -inf
                if not data and poll.kind == 3 and not poll.count:
                    self.place(end+.7)
                else:
                    self.place(close+.7)
                    if count:
                        self.waiting_for = self.when
                return
            if poll:
                if poll.count and (self.floor_misses == 2 or self.proven is not None and self.want != self.proven):
                    requested = MODES[self.ladder[self.want]]
                    self.waiting_for = end+.7+.61+requested.charge(poll.count)+requested.delay
                elif poll.count and not poll.rung:
                    # Remember the request even when there is no probe to time out.
                    self.waiting_for = inf
            if data:
                if name == floor and self.count > 1 and self.slot < 2:
                    self.slot += 1
                    delay = self.grant_delay
                    spacing = MODES[floor].charge(self.count)+2*.61+delay+5.9+MODES[floor].air
                    self.place(self.first_slot+self.slot*spacing, delay)
                self.opened, self.closes = end+1.25, min(self.when, end+60)
