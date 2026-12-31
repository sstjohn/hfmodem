# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One station on a supplied clock. Times are seconds, including the receiver origin."""
from collections import OrderedDict, deque
from dataclasses import dataclass
from math import inf, isfinite
import random
from typing import NamedTuple

from . import frames as f, gears, messages
from .air import Beacon
from .channel import Channel, Change
from .link import Link, Pending
from .messages import CHAT, FILE, MAIL

FEATURES = f.IDENT | f.HALF | f.CROSS | f.ABORT | f.EXT
CAPS = ('chat', 'file', 'qso')


class Peer(NamedTuple):
    call: str
    mine: str
    session: int


class Burst(NamedTuple):
    frame: f.Frame | Beacon
    gear: str
    hz: float
    rv: int = 0

    def samples(self, wave):
        if isinstance(self.frame, Beacon):
            return wave.beacon(*self.frame, narrow=self.gear == 'N1', hz=self.hz)
        if self.gear in ('robust', 'fast'):
            robust = self.gear == 'robust'
            body = self.frame.body.short(self.frame.session, robust)
            return wave.short_ack(body, robust=robust, hz=self.hz)
        return wave.burst(self.frame.src, self.gear, self.rv, self.frame.sequence, self.frame.encode(), hz=self.hz)


class Transmission(NamedTuple):
    burst: Burst
    at: float


@dataclass
class Datagram:
    burst: Burst
    force: bool = False
    sends: int = 0
    due: float = 0.


class Session:
    """The selected stream (mail by default) reports data and queued bytes like a station modem.

    Other streams report ('stream', number, bytes, last). progress(number) counts
    the acknowledged prefix and, separately, acknowledged bytes beyond its gaps.
    A dial change needs a dial in Hz. approve(hz, narrow) returns a refusal reason
    or None. A 'tune' event asks the station to apply the new dial and mode.
    """

    IDLE, CALLING, UP, LEAVING = 'idle', 'calling', 'up', 'leaving'

    def __init__(self, *, calls=(), listening=False, stream=MAIL, narrow=False, hz=1500.,
                 features=FEATURES, caps=CAPS, rng=None, wave=None, dial=None, approve=None,
                 save_file=None):
        if wave is None:
            from . import wave
        self.wave = wave
        self.rng = rng or random.Random()
        self.calls = tuple(call.upper() for call in calls)
        self.listening, self.default_stream = listening, stream
        self.default = narrow, hz
        self.answer_narrow = False
        self.dial, self.approve = dial, approve
        self.features, self.caps = features & ~f.NARROW | f.IDENT, tuple(caps)
        self.save_file = save_file
        self.events = deque()
        self.channel = Channel(self.rng)
        self.datagrams = deque()
        self.seen = OrderedDict()
        self.bulletins = messages.Bulletins()
        self.busy = {}
        self.closed = {}
        self.files = {}
        self.sequence = self.qid = 0
        self._sending = self._carrier = None
        self._now = self._free = self._turn = 0.
        self._identify = inf
        self.lost, self.ended = 0, None
        self._reset()

    def _reset(self):
        self.state, self.peer = self.IDLE, None
        self.stream = self.default_stream
        self.link = Link(self.events, self.stream, self.save_file)
        self.link.narrow, self.hz = self.default
        self.opening = None
        self.peer_caps = ()
        self.leads = False
        self._replies = deque()
        self._attempt = self._answers = 0
        self._retry = self._data_at = self._alive = 0.
        self._deadline = inf
        self._correction = -inf
        self._probe = self._change = self._moved = self._hello = None

    @property
    def active(self):
        return self.state != self.IDLE

    @property
    def connected(self):
        return self.state in (self.UP, self.LEAVING)

    @property
    def narrow(self):
        return self.link.narrow

    @property
    def queued(self):
        return self.link.queued

    @property
    def confirmed(self):
        return self.progress(self.stream)[0]

    @property
    def ahead(self):
        return self.progress(self.stream)[1]

    def progress(self, stream):
        return self.link.outbox.progress(stream)

    def _seq(self):
        self.sequence = self.sequence % 65535 + 1
        return self.sequence

    def _make(self, kind, body, flags=0, stream=0):
        peer = self.peer
        return f.Frame(kind, peer.mine, peer.call, self._seq(), peer.session, flags, stream, body)

    def _reply(self, frame, gear=None, hz=None):
        self._replies.append(Burst(frame, gear or self.link.control, self.hz if hz is None else hz))

    def call(self, mine, called, *, narrow=None, hz=None):
        if self.active:
            raise ValueError('a session is already under way')
        mine, called = (f.station(f.address(c.upper())) for c in (mine, called))
        if f.group(mine) or f.group(called):
            raise ValueError('call a single station')
        self._reset()
        self.leads, self.state = True, self.CALLING
        self.peer = Peer(called, mine, self.rng.randrange(1, 65536))
        if narrow is not None:
            self.link.narrow = narrow
        if hz is not None:
            self.hz = hz
        self.events.append(('calling', mine, called))

    def write(self, data, stream=None, *, last=False, urgent=False):
        if not self.active:
            return
        stream = self.stream if stream is None else stream
        if data or last:
            self.link.outbox.write(stream, data, last, urgent or stream == CHAT)
            if stream == self.stream:
                self.link.report()

    @property
    def room(self):
        return max(0, (1 << 20) - self.queued) if self.connected else 0

    def transmit(self, data):
        if not self.connected:
            raise ValueError('not connected')
        self.write(data)

    def withdraw_tx_buffer(self):
        self.purge()

    def chat(self, line):
        self.write(line.rstrip('\r\n').encode() + b'\n', CHAT, urgent=True)

    def file(self, name, data):
        self.write(messages.file_transfer(name, data), FILE, last=True)

    def resume(self, stream, offset):
        if not self.connected or not 0 <= offset < 1 << 32:
            raise ValueError('cannot resume this transfer')
        self.link.controls.append((stream, dict(rx_offset=offset)))

    def abort_transfer(self, stream, side='tx'):
        if not self.link.features & f.ABORT or side not in ('tx', 'rx'):
            raise ValueError('abort unavailable')
        queue = self.link.outbox.queues[stream]
        if side == 'tx':
            epoch = (queue[0].epoch if queue else self.link.outbox.epoch[stream]) ^ 1
        else:
            epoch = self.link.inbox[stream].epoch ^ 1
        self.link.cancel(stream, side, epoch)
        self.link.controls.appendleft((stream, dict(rx_offset=0, abort=True, side=side, epoch=epoch)))

    def purge(self):
        if self.connected and self.link.features & f.ABORT:
            self.abort_transfer(self.stream)
        else:
            self.link.cancel(self.stream, 'tx', 0)

    def disconnect(self):
        if self.state == self.CALLING:
            self.abort()
        elif self.state == self.UP:
            self.state = self.LEAVING
            self._deadline = self._now + (12 if self.link.outbox.waiting() <= 2048 else 0)

    def abort(self):
        if self.active:
            self._over('aborted')

    def _over(self, why, identify=False):
        peer = self.peer
        self.lost = self.queued
        self.ended = peer.call, self.state == self.LEAVING
        gear, hz = self.link.control, self.hz
        if self.connected:
            self.closed = {p: item for p, item in self.closed.items() if item[0] > self._now}
            self.closed[peer] = self._now + 120, -inf, gear, hz
            rx = self.link.inbox[FILE]
            tx = self.link.outbox.queues[FILE] or self.link.saved_files
            if (rx.offset and not rx.complete) or tx:
                self.files[peer[:2]] = (rx if rx.offset and not rx.complete else None, tx)
        self.events.append(('disconnected' if self.connected else 'failed', why))
        self._reset()
        self._identify = inf
        if identify:
            self._reply(self._id(peer.mine, peer.call, ' 73'), gear, hz)

    def _id(self, mine, dst, suffix='', session=0):
        return f.Frame(f.ID, mine, dst, self._seq(), session, f.IDENT, 0, dict(id=f'DE {mine}{suffix}'))

    def _connected(self, end):
        self.state = self.UP
        self._alive = end
        self._identify = min(self._identify, end + 540)
        self.events.append(('connected', self.peer, self.leads))
        saved = self.files.pop(self.peer[:2], None)
        if saved:
            rx, tx = saved
            if rx:
                rx.sequence = rx.floor = rx.end = None
                rx.resuming = True
                rx.held.clear()
                self.link.inbox[FILE] = rx
                self.resume(FILE, rx.offset)
            # A complete file whose last acknowledgement was lost needs no second copy.
            self.link.saved_files = tx

    def _advertise(self):
        return dict(comp=list(f.COMP), caps=list(self.caps))

    def _calling(self, now):
        if now < self._retry:
            return
        if self._attempt >= 15:
            self._over('no answer')
            return
        if not self.channel.ready(now):
            return
        if self._attempt % 5 == 0:
            body = dict(gear='N1' if self.narrow else 'G2', proto=f.PROTOCOL, **self._advertise())
            flags = self.features | (f.NARROW if self.narrow else 0)
            self._hello = self._make(f.CONNECT, body, flags)
        return Burst(self._hello, 'G0' if self._attempt >= 10 else self.link.control, self.hz)

    def _negotiate(self, frame, narrow):
        caps = frame.body.get('caps')
        self.peer_caps = tuple(caps) if isinstance(caps, list) else ()
        methods = frame.body.get('comp', [])
        methods = tuple(c for c in f.COMP if isinstance(methods, list) and c in methods)
        gear = frame.body.get('rec_gear' if frame.kind == f.REPLY else 'gear')
        self.link.negotiate(narrow, frame.flags & self.features, methods,
                            gear if isinstance(gear, str) else None)

    def _answer(self, heard, end):
        snr, evm = heard.snr_db, heard.evm_db
        body = dict(ack_seq=self._hello.sequence, snr=round(snr) if isfinite(snr) else 0,
                    evm=round(evm) if isfinite(evm) else 0, rec_gear=self.link.recommend(heard),
                    **self._advertise())
        gear = self.link.control
        if self.narrow:
            if snr < 5:
                gear = 'G0'
            elif self._answers:
                gear = 'N0' if self._answers == 1 and self.link.features & f.EXT else 'G0'
        elif self._answers > 1 or snr < -3:
            gear = 'G0'
        elif self._answers or heard.narrow or snr < 0:
            gear = 'N1'
        self._answers += 1
        self._correction = end
        self._reply(self._make(f.REPLY, body, self.features | (f.NARROW if self.narrow else 0)), gear)

    def _check_peer(self):
        self._probe = Pending(self._make(f.DATA, f.Part(0, 0, 0, b'')), self.link.control)

    def _connect(self, frame, heard, end):
        if not frame.session or frame.body.get('proto') != f.PROTOCOL:
            return
        peer = Peer(frame.src, frame.dst, frame.session)
        if self.connected and self.listening and peer.call == self.peer.call and peer.session != self.peer.session:
            self._over('peer reconnected')
        if self.connected:
            if self.peer == peer:
                if not self.leads:
                    self._hello, self._alive = frame, end
                    self._answer(heard, end)
            elif peer.call != self.peer.call:
                if end - self._alive >= 30:
                    if self._probe is None and self.link.pending is None:
                        self._check_peer()
                elif end >= self.busy.get(peer.call, 0):
                    self.busy[peer.call] = end + 4
                    body = dict(ack_seq=frame.sequence, reason='busy', peer=self.peer.call)
                    flags = f.IDENT | frame.flags & f.NARROW
                    reply = f.Frame(f.BUSY, peer.mine, peer.call, self._seq(), peer.session, flags, 0, body)
                    self._reply(reply, 'N1' if heard.narrow else 'G1', heard.hz)
            return
        if self.state == self.CALLING:
            if (peer.call, peer.mine) != self.peer[:2] or (self.peer.session, peer.mine) < (peer.session, peer.call):
                return
        elif not self.listening:
            return
        self.opening = heard
        self.peer, self.leads, self._hello = peer, False, frame
        narrow = self.answer_narrow or bool(frame.flags & f.NARROW or heard.narrow and abs(heard.hz - 1500) > 50)
        self.hz = heard.hz if narrow else 1500.
        self._negotiate(frame, narrow)
        self.link.gear = self.link.recommend(heard)
        self._connected(end)
        self._answer(heard, end)

    def _old_session(self, peer, kind, end):
        if peer not in self.closed:
            return False
        until, last, gear, hz = self.closed[peer]
        if end > until:
            del self.closed[peer]
            return False
        if kind in (f.DATA, f.PARTS, f.ACK) and end >= last + 6:
            self.closed[peer] = until, end, gear, hz
            frame = f.Frame(f.DISC, peer.mine, peer.call, self._seq(), peer.session, f.IDENT, 0,
                            dict(id=f'DE {peer.mine} SK'))
            self._reply(frame, gear, hz)
        return True

    def datagram(self, mine, dst, stream, content, *, ack=False, gear=None, hz=None, force=False):
        gear = gear or self.link.control
        if gear == 'G1H' or gear not in {g.name for g in (*gears.BASIC, *gears.NARROW, *gears.WIDE)}:
            raise ValueError('unsupported datagram gear')
        mine, dst = mine.upper(), dst.upper()
        flags = f.IDENT | (4 if ack and not f.group(dst) else 0)
        frame = f.Frame(f.DATAGRAM, mine, dst, self._seq(), 0, flags, stream, messages.datagram(stream, content))
        if len(frame.encode()) > gears.capacity(self.wave, gear):
            raise ValueError('datagram too long for this gear')
        self.datagrams.append(Datagram(Burst(frame, gear, self.hz if hz is None else hz), force))
        return frame.sequence

    def beacon(self, beacon, *, narrow=None, hz=None, force=False):
        small = self.narrow if narrow is None else narrow
        self.datagrams.append(Datagram(Burst(beacon, 'N1' if small else 'G1', self.hz if hz is None else hz), force))

    def _public(self, frame, heard, end, mine):
        if frame.kind == f.ACK and not frame.session:
            if self.datagrams and frame.body.ok:
                first = self.datagrams[0]
                sent = first.burst.frame
                if (first.sends and isinstance(sent, f.Frame) and sent.sequence == frame.body.sequence
                        and sent.src == frame.dst and sent.dst == frame.src):
                    self.datagrams.popleft()
                    self.events.append(('datagram_ack', frame.body))
            return
        try:
            content = messages.message(frame)
        except ValueError:
            return
        if not mine:
            request = frame.stream == messages.BULLETIN and content.get('op') == 'req'
            self.channel.reserve(end, heard.narrow, frame, request=request)
        if not mine and not f.group(frame.dst):
            return
        key = frame.src, frame.sequence
        duplicate = self.seen.get(key, 0) > end
        if not duplicate:
            self.last_datagram = heard
            self.seen[key] = end + 300
            self.seen.move_to_end(key)
            if len(self.seen) > 256:
                self.seen.popitem(last=False)
            self.events.append(('datagram', frame, content))
            if frame.stream == messages.BULLETIN:
                try:
                    bulletin = self.bulletins.take(frame.src, content)
                except ValueError:
                    return
                if bulletin:
                    self.events.append(('bulletin', *bulletin))
        if mine and frame.flags & 4 and not f.group(frame.dst):
            gear = 'N1' if heard.narrow else 'G1'
            if duplicate:
                gear = 'G0' if heard.narrow else 'G1'
            rec = gears.choose(gears.ladder(heard.narrow, 0), heard.snr_db)
            ack = f.Ack(frame.sequence, 1, True, 0, rec, 0,
                        heard.snr_db if isfinite(heard.snr_db) else None,
                        heard.evm_db if isfinite(heard.evm_db) else None)
            reply = f.Frame(f.ACK, frame.dst, frame.src, self._seq(), 0, ack.flags(heard.narrow), 0, ack)
            self._reply(reply, gear, heard.hz)

    def change(self, freq_hz, *, narrow=None, fallback_sec=30, reason=''):
        if not self.connected or self._change or self.dial is None:
            raise ValueError('frequency change unavailable')
        self._change = Change(self.qid + 1, freq_hz, self.narrow if narrow is None else narrow,
                              fallback_sec, (self.dial, self.narrow, self.hz), True, reason)
        self.qid += 1

    def cancel_change(self):
        if self._change and self._change.asking:
            self._change.stage, self._change.due = 'reject', 0.

    def _tune(self, dial, narrow, hz):
        self.dial, self.hz = dial, hz
        self._mode(narrow)
        self.events.append(('tune', dial, narrow, hz))

    def _mode(self, narrow):
        if narrow != self.narrow:
            link = self.link
            link.negotiate(narrow, link.features, link.methods, 'N1' if narrow else 'G1')
            if link.pending and link.pending.pieces:
                link.old.append(link.pending)
                link.pending = None
            self.events.append(('narrow', narrow))

    def _finish_change(self, moved):
        change, self._change = self._change, None
        if moved:
            self._moved = change
        elif change.tuned:
            self._tune(*change.old)
        self.events.append(('moved' if moved else 'cancelled', change.qid))

    def _qsy(self, frame, end):
        body = frame.body
        qid, freq = body.get('qid'), body.get('freq_hz')
        c = self._change
        if frame.kind == f.QSY:
            try:
                request = Change(qid, freq, body.get('narrow'), body.get('fallback_sec', 30),
                                 (self.dial, self.narrow, self.hz), False)
            except ValueError:
                return
            if c and not c.asking and c.qid == qid:
                return
            if c or self.link.pending:
                reason = 'qsy_busy'
            elif self.dial is None or not self.approve:
                reason = 'no_cat'
            else:
                reason = self.approve(freq, request.narrow)
            if reason:
                request.reason = reason
                self._reply(self._make(f.ANSWER, request.body('reject')))
            else:
                self._change = request
            return
        stage = body.get('stage')
        if not c or (qid, freq) != (c.qid, c.freq):
            last = self._moved
            if last and (last.qid, last.freq) == (qid, freq) and stage == 'confirm':
                self._reply(self._make(f.ANSWER, last.body('commit' if last.asking else 'confirm')))
            return
        if stage == 'reject':
            self.events.append(('rejected', body.get('reason')))
            self._finish_change(False)
        elif body.get('ok') is True:
            if stage == 'accept' and c.asking and not c.tuned:
                c.tune(end)
                self._tune(c.freq, c.narrow, self.hz if c.narrow else 1500.)
            elif stage == 'confirm' and c.tuned:
                c.stage, c.due = ('commit' if c.asking else 'confirm'), end
            elif stage == 'commit' and not c.asking and c.tuned:
                self._finish_change(True)

    def _received(self, heard, frame, end):
        self._probe = None
        self._alive = end
        if isfinite(heard.snr_db):
            self.events.append(('snr', heard.snr_db))
        kind = frame.kind if frame else None
        if kind in (f.QSY, f.ANSWER):
            self._qsy(frame, end)
            return
        if kind == f.DISC:
            self._over('disconnected by peer', identify=True)
            return
        if kind == f.REPLY and self.leads:
            self._mode(self.narrow or bool(frame.flags & f.NARROW))
            self._negotiate(frame, self.narrow)
            return
        if kind not in (None, f.ACK, f.DATA, f.PARTS, f.RESUME):
            return
        if self._change and self._change.tuned and frame:
            self._finish_change(True)
        if self.leads and not self.narrow and (
                heard.header.gear in gears.NARROW_ONLY or kind == f.PARTS and frame.flags & f.NARROW
                or kind == f.ACK and frame.body.gear in gears.NARROW_ONLY):
            self._mode(True)
        if kind == f.ACK:
            if self.state == self.LEAVING:
                # The peer can follow its ACK with data on the same turn.
                self._turn = max(self._turn, end + 1.8)
            self.link.acknowledge(frame.body)
            return
        if (not self.leads and self.narrow and not heard.narrow
                and kind in (f.DATA, f.PARTS) and end >= self._correction + 10):
            self._answer(heard, end)
            return
        ack, receipt = self.link.receive(heard, frame)
        hint = frame.flags >> 5 & 3 if frame and not heard.header.rv else 0
        gear = self.link.ack_gear(heard, ack, receipt.replied, hint)
        self._reply(self._make(f.ACK, ack, ack.flags(self.narrow)), gear)
        if receipt.complete:
            receipt.replied += 1

    def heard(self, heard, origin=0.):
        """Receive a burst whose first and last sample indices count from origin."""
        end = origin + heard.end / 48000
        self._now = max(self._now, end)
        self.channel.busy(end)
        before = self.link.features
        self._receive(heard, end)
        fast = (before | self.link.features) & f.FAST
        wait = .38 if fast else .68
        if self._change and self._change.asking and self._change.stage == 'confirm':
            wait = .4
        self._turn = max(self._turn, end + wait)

    def _receive(self, heard, end):
        header = heard.header
        if isinstance(header, Beacon):
            self.events.append(('beacon', header, heard))
            return
        if header is None:
            self.channel.reserve(end, True, short=True)
            if self.connected and abs(heard.hz - self.hz) <= 150 and heard.payload:
                try:
                    ack = f.read_short(heard.payload, self.peer.session)
                except ValueError:
                    return
                self._alive, self._probe = end, None
                if isfinite(heard.snr_db):
                    self.events.append(('snr', heard.snr_db))
                self.link.acknowledge(ack)
                if self.leads and ack.gear in gears.NARROW_ONLY:
                    self._mode(True)
                if self._change and self._change.tuned:
                    self._finish_change(True)
            return
        raw = heard.payload if heard.payload is not None else heard.damaged
        frame = None
        if raw and len(raw) == header.length:
            try:
                frame = f.decode(raw, damaged=heard.payload is None)
            except ValueError:
                pass
        if frame is None:
            self.channel.reserve(end, heard.narrow)
            if self.connected and header.call == self.peer.call and abs(heard.hz - self.hz) <= 250:
                self._received(heard, None, end)
            return
        if frame.src != header.call or frame.sequence != header.sequence:
            return
        mine = frame.dst in self.calls or self.peer and frame.dst == self.peer.mine
        if frame.kind == f.DATAGRAM or frame.kind == f.ACK and not frame.session:
            self._public(frame, heard, end, mine)
            if not mine and frame.kind == f.ACK:
                self.channel.reserve(end, heard.narrow, frame)
            return
        if frame.kind == f.ID:
            self.events.append(('id', frame.src, frame.body.get('id')))
            return
        peer = Peer(frame.src, frame.dst, frame.session)
        if peer != self.peer and self._old_session(peer, frame.kind, end):
            return
        if not mine:
            self.channel.reserve(end, heard.narrow, frame)
            return
        if frame.kind == f.CONNECT:
            self._connect(frame, heard, end)
            return
        if not self.peer or self.peer[:2] != peer[:2] or abs(heard.hz - self.hz) > 250:
            return
        if self.state == self.CALLING:
            match = peer == self.peer or (self._hello and isinstance(frame.body, dict)
                                          and frame.body.get('ack_seq') == self._hello.sequence)
            if frame.kind == f.BUSY and match:
                self._over('busy')
                return
            if frame.kind == f.REPLY and match:
                self.opening = heard
                self.peer = peer
                self._negotiate(frame, self.narrow or bool(frame.flags & f.NARROW))
                self._connected(end)
                return
            if peer != self.peer or frame.kind not in (f.DATA, f.PARTS):
                return
            self.link.negotiate(self.narrow, 0, (), self.link.control)
            self._connected(end)
        if self.connected and self.peer == peer:
            self._received(heard, frame, end)

    def _next(self, now):
        if self._replies:
            return self._replies.popleft()
        if self.state == self.CALLING:
            return self._calling(now)
        link = self.link
        if self.connected:
            if self.state == self.LEAVING and (now >= self._deadline or not (
                    link.pending or link.controls or link.outbox.ready())):
                body = dict(id=f'DE {self.peer.mine} SK')
                return Burst(self._make(f.DISC, body, f.IDENT), link.control, self.hz)
            # Stagger idle checks so two quiet stations do not probe together.
            if (not self._probe and not self._change and not link.pending and not link.controls
                    and not link.outbox.ready() and now < self._identify
                    and now - self._alive >= (90 if self.leads else 120)):
                self._check_peer()
            if self._probe:
                if self._probe.due > now:
                    return
                if self._probe.sends >= 3:
                    self._over('peer silent')
                    return
                return Burst(self._probe.frame, self._probe.gear, self.hz, self._probe.rv)
            if self._change and not link.pending:
                change = self._change
                if now >= change.due:
                    kind = f.QSY if change.stage == 'request' else f.ANSWER
                    gear = 'G0' if link.gear == 'G0' else link.control
                    return Burst(self._make(kind, change.body(change.stage)), gear, self.hz)
                return
            if now < self._data_at:
                return
            if now >= self._identify and not link.pending:
                return Burst(self._id(self.peer.mine, self.peer.call, session=self.peer.session), link.control, self.hz)
            if link.pending:
                if now < link.pending.due:
                    return
                if not link.retry(self._make, self.wave):
                    self._over('no acknowledgement')
                    return
            elif link.controls or link.outbox.ready():
                link.pending = link.compose(self._make, self.wave)
            if link.pending:
                tx = link.pending
                return Burst(tx.frame, tx.gear, self.hz, tx.rv)
        if self.datagrams:
            packet = self.datagrams[0]
            if now >= packet.due:
                if packet.sends == 4:
                    self.events.append(('unanswered', packet.burst.frame.sequence))
                    self.datagrams.popleft()
                elif packet.force or self.channel.ready(now):
                    return packet.burst._replace(rv=3 if packet.sends else 0)
        if not self.active and now >= self._identify and self.calls and self.channel.ready(now):
            return Burst(self._id(self.calls[0], 'CQ'), link.control, self.hz)

    def due(self, now, listened=None, receiving=False):
        """Reserve one turn. Complete it with sent(start, end) or missed()."""
        self._now = now
        if self._sending or now < self._free:
            return
        if receiving:
            self.channel.busy(now)
            if self._carrier is None:
                self._carrier = now
            elif (self.connected and now - self._carrier >= 24
                  and (self._replies or self.link.pending or self.link.outbox.ready())):
                self._over('channel busy')
            return
        if self._carrier is not None:
            delay = now - self._carrier
            if self._retry > self._carrier:
                self._retry += delay
            for pending in (self.link.pending, self._probe):
                if pending and pending.due > self._carrier:
                    pending.due += delay
            self._carrier = None
        if self._change and now >= self._change.until:
            self._finish_change(False)
        if now < self._turn or listened is not None and listened < now - .25 and not self._replies:
            return
        burst = self._next(now)
        if burst:
            if (isinstance(burst.frame, f.Frame) and burst.gear not in ('fast', 'robust')
                    and len(burst.frame.encode()) > gears.capacity(self.wave, burst.gear)):
                raise ValueError('burst exceeds 25 seconds or 255 blocks')
            self._sending = burst
            return Transmission(burst, now)

    def sent(self, start, end):
        burst, self._sending = self._sending, None
        frame = burst.frame
        self._now = self._free = end
        self.channel.busy(end)
        if isinstance(frame, Beacon) or frame.kind == f.DATAGRAM:
            packet = self.datagrams[0]
            if isinstance(frame, Beacon) or not frame.flags & 4:
                self.datagrams.popleft()
            else:
                packet.sends += 1
                packet.due = end + gears.datagram_wait(burst.gear)
            self._identify = min(self._identify, end + 540)
        elif frame.kind == f.CONNECT:
            self._attempt += 1
            self._retry = end + (3 if gears.narrow(burst.gear) else 2)
        elif frame.kind == f.DISC and self.state == self.LEAVING and frame.session == self.peer.session:
            self._over('disconnected')
            self._identify = inf
        elif frame.kind == f.ID:
            self._identify = end + 540 if self.connected else inf
        elif self._probe and frame == self._probe.frame:
            self._probe.sent(end, 4)
        elif self.link.pending and frame == self.link.pending.frame:
            self.link.pending.sent(end, 4 if self.leads else 5.2 + self.rng.random() * .8)
        elif frame.kind in (f.QSY, f.ANSWER) and self._change:
            change = self._change
            if frame.body.get('stage', 'request') != change.stage or frame.body['qid'] != change.qid:
                return
            if change.stage == 'accept':
                change.tune(end)
                self._tune(change.freq, change.narrow, self.hz if change.narrow else 1500.)
            elif change.stage in ('commit', 'reject'):
                self._finish_change(change.stage == 'commit')
            else:
                change.sent(burst.gear, end)
        if isinstance(frame, Beacon):
            return
        if frame.kind == f.ACK and frame.session:
            receipt = self.link.receipts.get(frame.body.sequence)
            if receipt and (not frame.body.ok or not receipt.last):
                # Leave a turn for the next burst even when the ACK itself took over 1.8 s.
                self._data_at = end + 1.8
        if frame.kind in (f.REPLY, f.ACK, f.ANSWER, f.ID):
            self._free = end + (.38 if self.link.features & f.FAST else .68)

    @property
    def replying(self):
        return bool(self._replies)

    def missed(self, *, retry=True):
        burst, self._sending = self._sending, None
        if not retry or not burst or isinstance(burst.frame, Beacon):
            return
        frame = burst.frame
        if frame.kind in (f.ACK, f.REPLY, f.BUSY, f.ID, f.DISC, f.ANSWER):
            self._replies.appendleft(burst)


class Driver:
    """The station supplies a clock and reports actual transmit boundaries."""

    def __init__(self, session, receiver, clock, origin=0.):
        self.session, self.receiver, self.clock = session, receiver, clock
        self.origin = origin
        self._listening = None

    def _sync(self):
        link = self.session
        current = (link.peer.session, link.hz) if link.connected else None
        if self._listening != current:
            self.receiver.session(*(current or (None,)))
            self._listening = current

    def feed(self, samples):
        reports = self.receiver.feed(samples)
        for heard in reports:
            self.session.heard(heard, self.origin)
        self._sync()
        return reports

    def due(self, listened=None):
        turn = self.session.due(self.clock(), listened, receiving=self.receiver.carrier)
        self._sync()
        return turn

    def sent(self, start, end):
        self.session.sent(start, end)
        self._sync()
