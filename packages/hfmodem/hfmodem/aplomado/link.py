# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One outstanding burst and the receiver's record of its parts."""
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass
from math import isfinite

from . import frames as f, gears
from .messages import FILE, read_file
from .streams import Incoming, Outbox


@dataclass
class Pending:
    frame: f.Frame
    gear: str
    pieces: tuple = ()
    rv: int = 0
    sends: int = 0
    round: int = 0
    due: float = 0.
    answered: bool = False

    @property
    def aborting(self):
        return self.frame.kind == f.RESUME and self.frame.body.get('abort')

    def sent(self, end, wait):
        self.sends += 1
        self.due = end + (8 if self.aborting else wait)
        self.rv = (self.rv + 1) % 4 if self.answered else (0 if self.rv == 3 else 3)

    def recut(self, short):
        if self.answered or self.gear in ('G0', 'G1', 'N1', 'N0'):
            return self.sends >= 5
        # Give the other station a chance to fall back to a full acknowledgement.
        return self.sends >= (3 if short else 2)


@dataclass
class Receipt:
    rv0: bool = False
    mask: int = 0
    count: int = 0
    replied: int = 0
    complete: bool = False
    last: bool = False


class Link:
    """The byte streams and reports belonging to a single connection."""

    def __init__(self, events, stream, save_file=None):
        self.save_file = save_file
        self.events = events
        self.stream = stream
        self.outbox = Outbox()
        self.inbox = defaultdict(Incoming)
        self.saved_files = None
        self.controls = deque()
        self.pending = None
        self.old = deque(maxlen=4)
        self.receipts = OrderedDict()
        self.gear = 'G2'
        self.recommendation = None
        self.steady = 0
        self.robust = None
        self.methods = ()
        self.features = 0
        self.narrow = False

    @property
    def steps(self):
        return gears.ladder(self.narrow, self.features)

    @property
    def control(self):
        return 'N1' if self.narrow else 'G1'

    @property
    def queued(self):
        return self.outbox.given[self.stream] - self.outbox.progress(self.stream)[0]

    @property
    def confirmed(self):
        return self.outbox.progress(self.stream)[0]

    @property
    def ahead(self):
        return self.outbox.progress(self.stream)[1]

    def report(self):
        # Mail subtracts this count from all writes, including those since the previous report.
        for event in reversed(self.events):
            if event[0] == 'queued':
                self.events.remove(event)
                break
        self.events.append(('queued', self.queued))

    def negotiate(self, narrow, features, methods, gear=None):
        self.narrow, self.features, self.methods = narrow, features, methods
        self.gear = self.allowed(gear or self.gear)
        self.recommendation = None

    def allowed(self, name):
        if any(g.name == name for g in self.steps):
            return name
        if not self.narrow:
            return 'G0' if name == 'N1' else 'G1'
        if not self.features & f.EXT:
            return {'N0': 'G0', 'N2H': 'N2', 'N4': 'N3', 'N5': 'N3'}.get(name, 'N1')
        return {'N2': 'N1H', 'N3': 'N2H'}.get(name, 'N1')

    def recommend(self, heard):
        snr = heard.snr_db
        if heard.narrow != self.narrow:
            snr += 7.8 if self.narrow else -7.8
        self.recommendation = gears.choose(self.steps, snr, self.recommendation)
        return self.recommendation

    def compose(self, make, wave):
        if self.controls:
            stream, body = self.controls.popleft()
            return Pending(make(f.RESUME, body, stream=stream), self.control)
        step = next(g for g in self.steps if g.name == self.gear)
        count = step.steady if self.steady >= 3 and step.steady else step.count
        pieces = self.outbox.cut(step.size, count, self.methods, gears.capacity(wave, self.gear))
        if not pieces:
            return
        hint = 0
        if not self.narrow and self.features & f.FAST:
            hint = 3 if self.steady >= 3 and self.gear in ('G4', 'G5', 'G6', 'G7') else 1
        first = pieces[0].part
        if len(pieces) == 1:
            frame = make(f.DATA, first, first.flags | hint << 5, first.stream)
        else:
            flags = hint << 5 | (f.NARROW if self.narrow else 0)
            frame = make(f.PARTS, tuple(p.part for p in pieces), flags, first.stream)
        return Pending(frame, self.gear, tuple(pieces))

    def retry(self, make, wave):
        tx = self.pending
        if tx.aborting:
            if tx.sends >= 3:
                self.events.append(('warning', 'No answer to the abort.'))
                self.pending = None
            return True
        if not tx.recut(self.narrow and self.features & f.EXT):
            return True
        if tx.round == 2:
            return False
        self.steady = 0
        self.old.append(tx)
        self.gear = gears.lower(self.steps, tx.gear) if not tx.round else 'G0'
        if tx.pieces:
            self.pending = self.compose(make, wave)
        else:
            frame = tx.frame
            self.pending = Pending(make(frame.kind, frame.body, frame.flags, frame.stream), self.gear)
        if self.pending:
            self.pending.round = tx.round + 1
        return True

    def acknowledge(self, ack):
        tx = self.pending
        current = tx and tx.frame.sequence == ack.sequence
        if not current:
            tx = next((t for t in self.old if t.frame.sequence == ack.sequence), None)
        if not tx or not tx.sends:
            return
        count = len(tx.pieces) if tx.frame.kind == f.PARTS else 0
        if ack.count and ack.count != count:
            return
        mask = (1 << len(tx.pieces)) - 1 if ack.ok else ack.mask if count and ack.count == count else 0
        if not ack.ok and not mask:
            if current and not tx.aborting:
                tx.answered, tx.rv, tx.due = True, ack.rv, 0.
                self.steady = 0
            return
        before = self.queued
        self.outbox.credit(tx.pieces, mask)
        if current:
            self.pending = None
            self.steady = self.steady + 1 if ack.ok and tx.sends == 1 else 0
            self.gear = self.allowed(ack.gear)
            if not ack.ok:
                self.old.append(tx)
        elif self.pending and self.pending.pieces and any(
                p.transfer is q.transfer and p.start < q.stop and q.start < p.stop
                for i, p in enumerate(tx.pieces) if mask >> i & 1 for q in self.pending.pieces):
            self.old.append(self.pending)
            self.pending = None
        if self.queued != before:
            self.report()
        self.events.append(('ack', ack))

    def deliver(self, stream, data, last):
        if stream == FILE and last:
            try:
                name, content = read_file(self.inbox[stream].file)
                if self.save_file:
                    path = self.save_file(name, content)
                    self.events.append(('saved', path, len(content)))
                else:
                    self.events.append(('file', name, content))
            except (ValueError, OSError) as exc:
                self.events.append(('warning', f'File not saved: {exc}'))
                raise ValueError from exc
        if stream == self.stream:
            self.events.append(('data', data))
        else:
            self.events.append(('stream', stream, data, last))

    def cancel(self, stream, side, epoch, sequence=None):
        if side == 'rx':
            floor = sequence if sequence is not None else self.inbox[stream].sequence
            self.inbox[stream] = Incoming(epoch=epoch, sequence=floor, floor=floor, aborted=True)
        else:
            self.outbox.abort(stream, epoch)
            self.invalidate(stream)

    def invalidate(self, stream):
        self.old.clear()
        if self.pending and any(p.part.stream == stream for p in self.pending.pieces):
            self.pending = None

    def _resume(self, frame):
        body, stream = frame.body, frame.stream
        offset = body.get('rx_offset')
        if type(offset) is not int or not 0 <= offset < 1 << 32:
            return False
        if body.get('abort'):
            if not self.features & f.ABORT or offset or body.get('side') not in ('tx', 'rx') or body.get('epoch') not in (0, 1):
                return False
            side = 'rx' if body['side'] == 'tx' else 'tx'
            self.cancel(stream, side, body['epoch'], frame.sequence)
            self.events.append(('abort', stream, side))
        else:
            self.invalidate(stream)
            if stream == FILE and self.saved_files and not self.outbox.queues[FILE]:
                tx, self.saved_files = self.saved_files, None
                self.outbox.queues[FILE] = tx
                self.outbox.epoch[FILE] = tx[-1].epoch ^ 1
                self.outbox.given[FILE] = sum(len(one.data) for one in tx)
            if self.outbox.resume(stream, offset) and stream == self.stream:
                self.report()
            self.events.append(('resume', stream, offset))
        return True

    def receive(self, heard, frame):
        header = heard.header
        seq, rv = header.sequence, header.rv
        rec = self.receipts.setdefault(seq, Receipt())
        if len(self.receipts) > 256:
            self.receipts.popitem(last=False)
        rec.rv0 |= rv == 0
        if not rec.complete and frame is not None:
            if frame.kind == f.RESUME:
                rec.complete = self._resume(frame)
                rec.last = True
                rec.mask = int(rec.complete)
            else:
                parts = frame.body if frame.kind == f.PARTS else (frame.body,)
                rec.count = len(parts) if frame.kind == f.PARTS else 0
                for i, part in enumerate(parts):
                    if part is None or rec.mask >> i & 1:
                        continue
                    try:
                        kept = self.inbox[part.stream].take(seq, part, self.deliver)
                    except ValueError:
                        continue
                    if kept:
                        rec.mask |= 1 << i
                        rec.last |= bool(part.flags & f.LAST)
                rec.complete = rec.mask == (1 << len(parts)) - 1
        partial = rec.mask and (rv >= 2 or rec.mask.bit_count() * 2 >= rec.count)
        wanted = 0 if rec.complete or partial or not rec.rv0 else (rv + 1) % 4
        ack = f.Ack(seq, rec.mask if rec.complete or partial else 0, rec.complete, wanted,
                    self.recommend(heard), rec.count,
                    heard.snr_db if isfinite(heard.snr_db) else None,
                    heard.evm_db if isfinite(heard.evm_db) else None)
        return ack, rec

    def ack_gear(self, heard, ack, repeats, hint):
        if self.narrow and self.features & f.EXT and ack.count <= 8 and repeats < 2:
            self.robust = (not ack.ok or bool(repeats) or not isfinite(heard.snr_db)
                           or heard.snr_db < (8.5 if self.robust else 6.5))
            return 'robust' if self.robust else 'fast'
        if repeats or heard.snr_db < (5 if self.narrow else -2):
            return 'G0'
        if not self.narrow and heard.snr_db >= 12 and hint == 3 and self.features & f.FAST:
            return 'G2'
        return self.control
