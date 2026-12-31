# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Selective repeat in absolute sequence space, truncated only at the wire."""
from copy import copy
from dataclasses import dataclass
from math import ceil

import numpy as np

from .codec import unpack
from .dictionary import shrink
from .messages import Control, bitmap, inline_check, mask, two, versions
from .modes import MODES, WIDTHS, labels
from .stream import Reader, records
from .wave import Block, Burst


def supported(rec, limit, longest=30):
    m = MODES.get(rec)
    return bool(m and m.width <= WIDTHS[limit] and m.samples(1) <= longest*8000)


def recommend(snr, limit, longest):
    if limit == 2 and snr >= -1.5:
        speeds = [(30,29), (26,28), (19,26), (14,22), (8.5,20), (6,15), (0,13), (-1.5,11)]
    elif limit and snr >= -10:
        speeds = [(11,18), (8,16), (4,12), (-6,10), (-10,9)]
    else:
        speeds = [(28,39), (23,38), (11,37), (6,35), (3,34), (0,32), (-3,31), (-9,30), (-11,4), (-20,2)]
    return next((r for db,r in speeds if snr >= db and supported(r, limit, longest)), 50)


def pace(rec):
    m = MODES[rec]
    return m.k/(m.samples(2)-m.samples(1))


OFDM_BY_PACE = sorted((m for m in MODES.values() if m.frames), key=lambda m: (pace(m.rec), -m.width))


def slower(rec, limit, longest):
    """The next slower mode of the same band, or `rec` when it is the slowest."""
    return max((r for r, m in MODES.items() if m.band == MODES[rec].band and pace(r) < pace(rec)
                and supported(r, limit, longest)), key=pace, default=rec)


def burst_target(mode, size):
    budget = (1, 3, 6, 12)[size]
    if mode.frames:
        return max(1, int(budget/.144/mode.frames)-1)
    return max(1, int(min(24, budget*4)*8000*mode.q/960/mode.symbol))


@dataclass
class Piece:
    raw: bytes
    payload: bytes
    compressed: bool
    version: int = 0

    @property
    def decoded(self):
        # Padding belongs to the peer's dictionary, but not to a new cut.
        return self.raw if self.compressed else self.payload


def _piece(data, size, compress, history):
    if compress and len(data) > size:
        for n in dict.fromkeys((min(4096, len(data)), min(2*size, len(data)))):
            raw = bytes(data[:n])
            result = shrink(raw, history)
            if result is None:
                break
            if len(result) <= size:
                return Piece(raw, result.ljust(size, b'\0'), True)
    raw = bytes(data[:size])
    return Piece(raw, raw.ljust(size, b'\0'), False)


class Transfer:
    def __init__(self, key, direction, limit, longest=30):
        self.key, self.direction, self.limit = key, direction, limit
        self.longest = longest
        self.reader, self.confirmed = Reader(), Reader()
        self.queue = bytearray()
        self.pending = {}
        self.delivered = set()
        self.held, self.soft = {}, {}
        self.retry_failed = self.progress = False
        self.base = self.expect = self.epoch = self.peer_epoch = 0
        self.sent = self.acted = self.peer = -1
        self.history = {-1: (0, set())}
        self.restart = self.answer_sent = None
        self.stalls = self.restarts = self.waiting = 0
        normal = 11 if limit == 2 else 9 if limit else 31
        self.unanswered, self.ceiling = False, None
        # What the last burst heard said of ours, and what it could not be read of.
        self.arrived = self.asked = None
        self.unread = 0
        self.wanted = self.speed = normal if supported(normal, limit, longest) else 52
        self.answer = self.quiet = 31 if MODES[31].samples(0) <= longest*8000 else 50
        self.size, self.duration = 3, 1
        self.peer_chat = self.want_double = False
        self.chat = self.double = self.repeat = self.compress = False
        self.reply = self.ack_due = False
        self.last = None
        self.front = True
        self.data_sent = -1
        self.received = self.arrival_bytes = self.sent_bytes = self.accepted_bytes = 0

    @property
    def request_size(self):
        return 1 if self.chat or self.peer_chat else self.size

    def write(self, data):
        self.queue.extend(records(data))
        self.waiting += len(data)

    def pending_payload(self):
        # A piece can start halfway through a record or contain padding.
        reader = copy(self.confirmed)
        count = sum(len(reader.feed(piece.decoded)) for piece in self.pending.values())
        return count, reader.left

    def withdraw(self):
        # The peer reads by record: the rest of one it has begun must still follow.
        sent, left = self.pending_payload()
        del self.queue[left:]
        self.waiting = sent+left

    def _ack(self, ctl):
        number = self.sent - (self.sent-ctl.acts) % 8
        count = (ctl.expect-self.base) % 128
        if number < self.acted or count > len(self.pending):
            raise ValueError('Peer acknowledged unsent traffic')
        if count and self.restart and number < self.restart[0]:
            raise ValueError('Peer accepted data from before the new start')
        self.acted = number
        if self.restart and number >= self.restart[0]:
            self.restart = None
        if count:
            self.stalls = self.restarts = 0
        elif self.pending:
            self.stalls += 1
        for _ in range(count):
            piece = self.pending.pop(self.base)
            size = len(self.confirmed.feed(piece.decoded))
            self.waiting -= size
            self.accepted_bytes += size
            self.sent_bytes += len(piece.payload)
            self.base += 1
        delivered = {self.base+1+int(i) for i in np.flatnonzero(unpack(ctl.ext.get(4, b'')))}
        self.progress = bool(count or (delivered-self.delivered) & self.pending.keys())
        self.delivered = delivered
        return self.history[number]

    def _accept(self, seq, compressed, payload):
        if 0 <= seq-self.expect < 63:
            if seq not in self.held:
                self.progress = True
                self.held[seq] = (payload, compressed)
            self.soft.pop(seq, None)

    def _read(self, rx, i, seq, version, compressed, again=False):
        m = rx.header.mode
        if seq in self.held or not 0 <= seq-self.expect < 63:
            return
        mode, prior = self.soft.get(seq, (m, None))
        if mode != m:
            return
        payload, check, evidence = rx.read(i, version, prior)
        for flag in ((compressed, not compressed) if again else (compressed,)):
            if not (check ^ mask(self.key, 1-self.direction, seq, self.peer_epoch, flag)) % (1 << m.check):
                self._accept(seq, flag, payload)
                return
        self.soft[seq] = (m, evidence)
        self.unread += 1
        self.retry_failed |= prior is not None

    def receive(self, rx, ctl, first):
        m, ext = rx.header.mode, ctl.ext
        self.retry_failed = self.progress = False
        self.unread, outstanding = 0, len(self.pending)
        self.repeat = self.peer >= 0 and self.peer % 8 == ctl.number
        if not self.repeat:
            self.new_base = self.expect
            self.peer += (ctl.number-self.peer) % 8
        # A repeated number can carry a newer gap map for our next resends.
        ack = ctl.acts, ctl.expect, ext.get(4)
        if not self.repeat or (first == len(rx.soft) and ack != self.peer_ack):
            self.peer_view = self._ack(ctl)
            self.peer_ack = ack
        still = sum(s not in self.delivered for s in self.pending)
        self.arrived = (outstanding-still, outstanding) if outstanding and not self.repeat else None
        if self.progress:
            self.ceiling = None
        elif self.pending and not self.repeat and (self.unanswered or ctl.kind == 2):
            # A peer that heard none of the burst recommends a speed from the poll alone.
            self.ceiling = slower(self.previous_mode, self.limit, self.longest)
        self.unanswered = False
        start, held = self.peer_view
        if 2 in ext:
            a, epoch = ext[2][:2]
            if epoch != self.peer_epoch:
                if a != self.expect % 128:
                    raise ValueError('Invalid new start')
                self.peer_epoch = epoch
                self.held.clear()
                self.soft.clear()
        wanted = ctl.wanted if ctl.wanted != 63 else int.from_bytes(ext.get(22, b'\xff'), 'big')
        self.asked = wanted
        if supported(wanted, self.limit, self.longest):
            self.speed = wanted
        if 11 in ext:
            r = ext[11][0] if ext[11] else self.speed
            if supported(r, self.limit, self.longest):
                self.quiet = r
        if self.ceiling is not None and pace(self.speed) > pace(self.ceiling):
            self.speed = self.ceiling
        self.duration = ctl.size
        self.peer_chat = 12 in ext
        self.double = self.double or 14 in ext
        missing = [s for s in range(start, start+128) if s not in held]
        flags = unpack(ext.get(15, b'').ljust(8, b'\0'))
        rv = labels(unpack(ext.get(3, b'').ljust(16, b'\0')), 2)
        new = self.new_base + (ext[1][0]-self.new_base) % 128 if 1 in ext else None
        for j, i in enumerate(range(first, len(rx.soft))):
            if j < ctl.resends:
                self._read(rx, i, missing[j], int(rv[j]), bool(flags[j]), again=True)
            elif new is not None:
                self._read(rx, i, new+j-ctl.resends, 0, bool(flags[j]))
        if 18 in ext:
            inline = ext[18]
            seq = self.expect + ((inline[0] & 127)-self.expect) % 128
            flag = bool(inline[0] & 128)
            payload = inline[1:-2].ljust(m.size, b'\0')
            if len(payload) == m.size and inline[-2:] == inline_check(
                    self.key, 1-self.direction, seq, self.peer_epoch, flag, payload):
                self._accept(seq, flag, payload)
        out = bytearray()
        while self.expect in self.held:
            payload, compressed = self.held.pop(self.expect)
            self.arrival_bytes += len(payload)
            out.extend(self.reader.feed(payload, compressed))
            self.expect += 1
        if out:
            self.stalls = self.restarts = 0
        self.received += len(out)
        self.ack_due |= not self.repeat or self.progress
        return bytes(out)

    def receipt(self, way):
        if way == 'tx':
            if not self.received and not self.held and not self.unread:
                return ''
            _, reported = self.history[self.sent]
            wire = self.arrival_bytes + sum(len(self.held[i][0]) for i in reported)
            return f' ack={self.received}/{wire}'
        wire = self.sent_bytes + sum(len(p.payload) for i, p in self.pending.items() if i in self.delivered)
        return f' ack={self.accepted_bytes}/{wire}'

    def _recut(self):
        if self.stalls >= 8:
            self.stalls = 0
            self.restarts += 1
            if self.restarts > 3:
                raise ValueError('No progress after three restarts')
        self.queue[:0] = b''.join(p.raw for p in self.pending.values())
        self.pending.clear()
        self.delivered.clear()
        self.epoch = (self.epoch+1) % 256
        self.restart = self.sent, bytes([self.base % 128, self.epoch])

    def _data_mode(self, ctl, limit):
        requested = MODES[self.speed]
        if not requested.frames or len(self.queue) > requested.size:
            return self.speed
        length = len(self.queue) + sum(len(p.raw) for p in self.pending.values())
        if length > requested.size:
            return self.speed
        pair = ctl.kind == 3
        budget = min(limit, requested.samples(1, double=pair))
        # A resend carries versions. A new cut carries the sequence, queue end and epoch.
        control = len(ctl.payload(1)) + 3
        for m in OFDM_BY_PACE:
            if pace(m.rec) >= pace(self.speed):
                break
            if m.width > WIDTHS[self.limit] or length > m.size:
                continue
            retry = self.pending and m.rec == self.previous_mode and self.stalls < 8
            if retry and (self.queue or len(self.pending) > 1):
                continue
            size = control if retry else control + 2 + 4*bool(self.pending or self.restart)
            if size <= 4*m.size and m.samples(1, ceil(size/m.size), pair) <= budget:
                return m.rec
        return self.speed

    def burst(self, poll=None, longest=None):
        full = self.sent-self.acted >= 7
        if full:
            if not self.ack_due:
                return self.last
        else:
            self.sent += 1
        # A different "acts on" can give the same resends different sequence numbers.
        sending = not full and poll is None and bool(self.pending or self.queue)
        pair = self.double and sending
        ext = {}
        if self.held:
            ext[4] = bitmap(i-self.expect-1 for i in self.held)
        if self.chat:
            ext[12] = b''
        if self.want_double and MODES[self.wanted].frames:
            ext[14] = b''
        if self.answer_sent is None or self.answer_sent > self.acted:
            ext[11] = bytes([self.answer])
        kind = 2 if poll is not None else 3 if pair else 0
        ctl = Control(self.sent % 8, self.peer % 8, self.expect % 128, self.repeat, 0,
                      self.wanted, self.request_size, kind, ext)
        limit = min(self.longest, longest if longest is not None else self.longest)*8000
        if not sending:
            rec = self.quiet if poll is None else poll
        elif self.pending and self.repeat:
            rec = self.previous_mode
        else:
            rec = self._data_mode(ctl, limit)
            if self.pending and (rec != self.previous_mode or self.stalls >= 8):
                if self.acted >= self.data_sent:
                    self._recut()
                elif self.stalls < 8 and pace(rec) > pace(self.previous_mode):
                    rec = self.previous_mode
                else:
                    # The peer may have received our last data after it wrote this
                    # answer. Have it answer again before cutting the data anew.
                    sending = pair = False
                    ctl.kind, ctl.lost, rec = 0, True, self.quiet
        if self.restart:
            ext[2] = self.restart[1]
        m = MODES[rec]
        size = m.size if m.frames else 20
        capacity = size*(4 if m.frames else 1)
        target = burst_target(m, self.duration) if sending else 0
        previous = [s for s in self.pending if s not in self.delivered]
        history = (self.confirmed.history+b''.join(p.decoded for p in self.pending.values()))[-4096:]
        payloads, retries, compressed = [], [], []
        for j in range(min(63, target)):
            resend = j < len(previous)
            if not resend and (not self.queue or len(self.pending) >= 63):
                break
            if resend:
                seq = previous[j]
                piece = self.pending[seq]
                retries.append((piece.version+1) % 4)
            else:
                seq = self.base+len(self.pending)
                piece = _piece(self.queue, m.size, self.compress, history)
            if piece.compressed:
                compressed.append(j)
            saved = ext.copy()
            if resend:
                ext[3] = versions(retries)
            else:
                ext.setdefault(1, bytes([seq % 128]))
            if compressed:
                ext[15] = bitmap(compressed)
            for optional in (14, 11, 4):
                if len(ctl.payload(1)) > capacity:
                    ext.pop(optional, None)
            length = len(ctl.payload(1))
            controls = ceil(length/size)
            if (length > capacity or m.samples(j+1, controls, pair) > limit or
                    (m.frames and (j+1+controls*(1+pair)) > (32 if m.band < 1200 else 64)) or
                    (not m.frames and j >= 8)):
                ctl.ext = ext = saved
                break
            if resend:
                piece.version = retries[-1]
                ctl.resends += 1
            else:
                self.pending[seq] = piece
                del self.queue[:len(piece.raw)]
                history = (history+piece.decoded)[-4096:]
            payloads.append(Block(piece.payload, mask(self.key, self.direction, seq, self.epoch, piece.compressed),
                                  piece.version, piece.raw))
        if payloads:
            self.previous_mode = rec
            self.data_sent = self.sent
            self.double = False
        if not self.queue and 1 in ext and len(ctl.payload(1))+2 <= capacity:
            ext[17] = b''
        if self.chat and self.waiting > 200 and len(ctl.payload(1))+4 <= capacity:
            ext[9] = two(min(self.waiting, 65535))
        for optional in (9, 17, 14, 11, 4):
            length = len(ctl.payload(1))
            if length > capacity or m.samples(len(payloads), ceil(length/size), pair) > limit:
                ext.pop(optional, None)
        if 11 in ext:
            self.answer_sent = self.sent
        elif self.answer_sent is not None and self.answer_sent > self.acted:
            self.answer_sent = None
        self.history[self.sent] = self.expect, set(self.held) if 4 in ext else set()
        self.history.pop(self.sent-8, None)
        blocks = ctl.blocks(m, self.key, self.direction)+tuple(payloads)
        self.last = Burst(m, blocks, double=pair and not m.frames, front=self.front or not m.frames)
        self.reply = self.ack_due
        self.ack_due = False
        return self.last
