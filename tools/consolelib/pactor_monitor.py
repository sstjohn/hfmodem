# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Other stations' PACTOR on the PACTOR chat calling dial, read off the station capture.

The PTC answers, keys and shows the unproto envelopes it hears. This shows the
rest of the dial: P1 connect calls (the called station; the caller is not on
the wire), CRC-valid connected records in PACTOR chat framing from P1-P4 ARQ
fields, RUP beacons, and the robust leads of messages and broadcasts, which
the PTC's P1 listen does not read. It never touches the PTC.

The capture callback only queues references to its blocks. Decoding runs in a
child process at nice 10, so it never holds this interpreter's GIL: the stock
readers hold it for milliseconds at a time over a whole window, and the
callback has about 3 ms of slack. Nothing is read while our own unproto job is
up, while the session is parked, or during a link whose peer still reads, so
our traffic is never shown twice. A peer gone unread is listened for here: its
beacon says it has left the link.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import multiprocessing
import queue
import re
import threading

import numpy as np

from creance.monitor.switches import Switches
from hfmodem.core.childproc import end_with_owner, lower_priority as _lower_priority, start_single_threaded as _start_single_threaded
from hfmodem.core import gil
from hfmodem.core.rates import CARD_RATE_HZ as FS
from hfmodem.shrike import p1rx, p3rx, pchat_lead, rup, rxfront, pchat_unproto, unproto
from hfmodem.shrike.pchat_connected import Parser
from pchat_watch.connected import P3Stream
from pchat_watch.p4stream import Reader as P4Reader
from pchat_watch.pactor import p2_fields, p4_fields

#: How often the packet readers run, which is most of the display latency.
STEP_S = 6
#: Audio a reader needs ahead of a burst, and the longest burst read whole.
LEAD_S, TAIL_S = 1, 4
WINDOW_S = LEAD_S + STEP_S + TAIL_S
#: Repeats of one call closer than this are one call train, shown once.
TRAIN_S = 15
#: A pause this long ends a P1, P2 or P4 record in progress.
PAUSE_S = 8
#: Audio the reader may fall behind by before blocks are dropped.
BACKLOG_S = 30
POLL_S = .25
#: The packet readers skip a window whose loudest half second is within this
#: of the quiet floor. Pure noise peaks about 0.4 dB over its median in a
#: window; a burst at -6 dB SNR in 2.4 kHz, below what any of them decode,
#: rises 0.8 dB.
GATE_DB = .6
#: Recent windows whose quietest median is the floor.
FLOOR_WINDOWS = 20
#: Between full scans the pane reads the dial centre and recent P4 carriers.
SEARCH_EVERY_S = 30
_CELL = FS // 2
#: Queued in place of a dial: air the card lost inside a stream that runs on.
LOSS = 'loss'
#: What the reader decodes, as `/monitor` switches it: robust is RUP beacons
#: and the robust leads of messages and broadcasts.
MODES = ('p1', 'p2', 'p3', 'p4', 'robust')
#: What it decodes while our own link stands: enough to hear the peer beacon or call,
#: and light enough beside a modem that keys every cycle.
LINKED = frozenset(('p1', 'robust'))

#: Loss boundaries; the others (a changeover, a QRT, a pause) end a turn cleanly.
CLEAN = {'changeover', 'QRT', 'retransmission', 'idle', 'pause', 'unobserved interval'}
_CALLSIGN = re.compile(r'(?=.*\d)(?=.*[A-Z])[A-Z0-9/]{3,10}')
_LABEL = {'FreeSignalNormal': 'Free Signal', 'FreeSignalEncrypted': 'encrypted Free Signal'}


@dataclass(frozen=True)
class Call:
    at: float
    variant: str
    called: str


@dataclass(frozen=True)
class Record:
    at: float
    mode: str
    raw: bytes
    interrupted: bool


@dataclass(frozen=True)
class Gap:
    at: float
    mode: str
    reason: str


@dataclass(frozen=True)
class Text:
    """Decoded field text outside PACTOR chat framing: Winlink, a caller announcement."""
    at: float
    mode: str
    text: bytes


@dataclass(frozen=True)
class Rup:
    observation: rup.Observation


@dataclass(frozen=True)
class Lead:
    observation: pchat_lead.Observation


class _Fields:
    """One mode's CRC-valid fields as a byte stream; a memory-ARQ repeat feeds nothing."""

    def __init__(self, mode):
        self.parser, self.last = Parser(mode), None

    def feed(self, at, text, signature):
        if self.last is not None and signature == self.last[0]:
            return []
        self.last = signature, at
        return self.parser.feed(text, at) + self.parser.complete()


class Reader:
    """The calling dial's decoders over one contiguous stretch of 48 kHz capture.

    Streaming collectors (P1 fields, RUP, message leads) take every block. The
    packet readers take `WINDOW_S` windows every `STEP_S`, each owning the bursts
    that start in its middle `STEP_S`, so overlapping windows never report one
    burst twice.
    """

    def __init__(self, mycall):
        self.mycall = mycall.upper()
        self.trains = {}
        self.shown = set()
        self.medians = deque(maxlen=FLOOR_WINDOWS)
        self.skipped = 0
        self.modes = frozenset(MODES)
        self._fresh()

    def _fresh(self):
        self.base = self.next = None
        self.searched = -SEARCH_EVERY_S
        self.carriers = {}
        self.buf = np.zeros(0, np.float32)
        self.p1 = unproto.Collector(source='calling', fs=FS)
        self.rup = rup.Collector(source='calling', fs=FS)
        self.lead = rup.Collector(source='calling', fs=FS, observe=pchat_lead.observe)
        self.p3 = P3Stream()
        self.fields = {mode: _Fields(mode) for mode in ('P1', 'P2', 'P4')}

    def feed(self, n0, samples):
        out = []
        if self.base is not None and n0 != self.base + len(self.buf):
            out += self.gap(n0 / FS, 'capture gap')
        if self.base is None:
            self.base, self.next = n0, n0 + LEAD_S * FS
        self.buf = np.concatenate((self.buf, samples))
        if 'p1' in self.modes:
            out += self._p1(self.p1.push(samples, n0))
        if 'robust' in self.modes:
            out += [Rup(o) for o in self.rup.push(samples, n0)]
            out += [Lead(o) for o in self.lead.push(samples, n0)]
        while self.base + len(self.buf) >= self.next + (STEP_S + TAIL_S) * FS:
            start = self.next - LEAD_S * FS
            window = self.buf[start - self.base:start - self.base + WINDOW_S * FS].astype(np.float64)
            out += self._window(window, start)
            self.next += STEP_S * FS
            keep = self.next - LEAD_S * FS - self.base
            self.buf, self.base = self.buf[keep:], self.base + keep
            out += self._idle(self.next / FS)
        return out

    def _idle(self, now):
        """A record still open after a pause is all there will be of it."""
        out = []
        for mode, stream in self.fields.items():
            if stream.last is not None and now - stream.last[1] > PAUSE_S:
                out += self._records(mode, stream.parser.boundary('pause'))
                stream.last = None
                self.shown.discard(mode)
        if self.p3.previous is not None and now - self.p3.previous[1] > PAUSE_S:
            out += self._rows('P3', self.p3.boundary('pause', now))
            self.shown.discard('P3')
        return out

    def gap(self, at, reason):
        """Everything up to here is read; nothing joins across the gap."""
        out = self._p1(self.p1.gap(reason)) + [Rup(o) for o in self.rup.gap()]
        out += [Lead(o) for o in self.lead.gap()] + self.loss(at, reason)
        trains = self.trains
        self._fresh()
        self.trains = trains
        return out

    def loss(self, at, reason):
        """Air lost inside a contiguous stream: records end here; P1 unproto, RUP
        and lead collectors read on, as through a fade."""
        out = self._rows('P3', self.p3.boundary(reason, at))
        for mode, stream in self.fields.items():
            out += self._records(mode, stream.parser.boundary(reason))
            stream.last = None
        out += [Gap(at, mode, reason) for mode in sorted(self.shown)]
        self.shown.clear()
        return out

    def _window(self, audio, start):
        lo, hi = self.next, self.next + STEP_S * FS

        def owned(at_s):
            return lo <= start + round(at_s * FS) < hi
        on = self.modes
        out = self._calls(audio, start, owned, lo, hi) if 'p1' in on else []
        if not on & {'p2', 'p3', 'p4'}:
            return out
        if not self._occupied(audio):
            self.skipped += 1
            return out
        for row in p2_fields(audio, FS) if 'p2' in on else ():
            if owned(row['offset_s']):
                out += self._field('P2', start / FS + row['offset_s'], row)
        packets = p3rx.decode_p3_packets(audio, envelope=False).packets if 'p3' in on else ()
        for packet in sorted(packets, key=lambda p: p.start):
            if owned(packet.start / FS):
                at = (start + packet.start) / FS
                out += self._rows('P3', self.p3.feed(packet, at))
                out += self._records('P3', self.p3.parser.complete())
        if 'p4' not in on:
            return out
        searches = int(lo / FS - self.searched >= SEARCH_EVERY_S)
        if searches:
            self.searched = lo / FS
        self.carriers = {hz: at for hz, at in self.carriers.items() if lo / FS - at <= P4Reader.LINK_S}
        for row in p4_fields(audio, FS, carriers=tuple(self.carriers), searches=searches):
            at = start / FS + row['offset_s']
            if (hz := row.get('cfo_hz')) is not None:
                near = min(self.carriers, key=lambda old: abs(old - hz), default=None)
                if near is None or abs(near - hz) > P4Reader.LINK_HZ:
                    self.carriers[hz] = at
                elif at > self.carriers[near]:
                    del self.carriers[near]
                    self.carriers[hz] = at
            if owned(row['offset_s']):
                out += self._field('P4', at, row)
        return out

    def _occupied(self, audio):
        """Whether anything stands above the band's quiet floor in this window.

        The floor is the quietest window median lately, so a gate that errs
        does so by reading: a rising floor, or a session filling the window,
        only costs the read."""
        band = np.abs(np.fft.rfft(audio.reshape(-1, _CELL), axis=1)) ** 2
        f = np.fft.rfftfreq(_CELL, 1 / FS)
        cells = band[:, (f > 300) & (f < 2700)].sum(1)
        self.medians.append(float(np.median(cells)))
        return cells.max() > min(self.medians) * 10 ** (GATE_DB / 10)

    def _calls(self, audio, start, owned, lo, hi):
        """P1 link setup: cheap, and never gated, for a call is one short burst."""
        out = []
        for s in range(lo - start, hi - start, FS // 2):
            seg = audio[s:s + 2 * FS]
            if rxfront.fsk_present(seg) and (call := p1rx.decode_connect(seg)) is not None:
                out += self._call((start + s) / FS, call)
        return out + [c for t, call in rxfront.call_b_frames(audio) if owned(t)
                      for c in self._call(start / FS + t, call)]

    def _call(self, at, call):
        if not _CALLSIGN.fullmatch(call.callsign):
            return []
        key = call.variant, call.callsign
        fresh = at - self.trains.get(key, -TRAIN_S) >= TRAIN_S
        self.trains[key] = at
        return [Call(at, call.variant, call.callsign)] if fresh else []

    def _field(self, mode, at, row):
        text = bytes.fromhex(row['text_hex'])
        return self._records(mode, self.fields[mode].feed(at, text, (row['status'], row['raw_hex'])))

    def _p1(self, events):
        out = []
        for e in events:
            if e.kind == 'text':
                out += self._records('P1', self.fields['P1'].feed(e.sample / FS, e.data, e.sample))
            elif e.kind == 'gap':
                out += self._records('P1', self.fields['P1'].parser.boundary(e.reason))
                out += self._lost('P1', e.sample / FS, e.reason)
        return out

    def _rows(self, mode, rows):
        out = []
        for row in rows:
            if row['frame_type'] == 'P3 connected record':
                out += self._record(mode, row['offset_s'], bytes.fromhex(row['raw_hex']), row['interrupted'])
            elif row['frame_type'] == 'P3 connected gap':
                out += self._lost(mode, row['offset_s'], row['reason'])
        return out

    def _records(self, mode, records):
        return [item for r in records for item in self._record(mode, r.first_heard, r.raw, r.interrupted)]

    def _record(self, mode, at, raw, interrupted):
        if re.match(rb'[0-9]{1,9} \S', raw) is None:
            # Unproto envelopes carry `|` and are the PTC's to show.
            return [Text(at, mode, raw)] if raw.strip() and b'|' not in raw else []
        self.shown.add(mode)
        return [Record(at, mode, raw, interrupted)]

    def _lost(self, mode, at, reason):
        if mode not in self.shown or reason in CLEAN:
            return []
        self.shown.discard(mode)
        return [Gap(at, mode, reason)]


def _label(variant):
    return _LABEL.get(variant, f'{variant} call')


def _read(inbox, outbox, mycall):
    """The child: one Reader over what the parent sends, below the station's priority."""
    end_with_owner()
    _lower_priority(10)
    reader = Reader(mycall)
    try:
        while (message := inbox.get()) is not None:
            kind, dial, n0, payload = message
            if kind == 'modes':
                reader.modes = payload
                continue
            items = (reader.feed(n0, payload) if kind == 'audio' else
                     reader.loss(n0 / FS, payload) if kind == LOSS else reader.gap(n0 / FS, payload))
            if items:
                outbox.put((dial, items))
    except Exception as error:
        outbox.put((None, f'{type(error).__name__}: {error}'))


class CallingMonitor:
    """A removable lane on the station capture, read by a `Reader` in a child process.

    Made before the station opens its capture, since starting a process holds
    the interpreter for a few milliseconds; `attach` then subscribes it.
    `context` is read in the capture callback, so it must be a few attribute
    reads: the dial being listened on, or None while nothing may be read. A
    pump thread hands the child contiguous audio every `POLL_S` and collects
    what it read; `deliver` runs on the chat's thread and is the only place
    items are shown. `switches` turns the reader's decoders on and off; the pump
    tells the child within `POLL_S`. `close` ends the child, and `attach` starts
    another; with `begin` False the first waits for `attach` too.
    """

    rate = FS

    def __init__(self, mycall, *, begin=True):
        self.audio, self.mycall = None, mycall.upper()
        self.context = lambda: None
        self.linked = lambda: False
        self._lock = threading.Lock()
        self.switches = Switches(MODES)
        self._child = None
        if begin:
            self._begin()

    def _begin(self):
        self.failure, self._said = None, False
        self._queue, self._queued = deque(), 0
        self._out = deque(maxlen=512)
        self._listening, self._behind = None, False
        self._told = frozenset(MODES)
        spawn = multiprocessing.get_context('spawn')
        self._inbox, self._results = spawn.Queue(maxsize=round(BACKLOG_S / POLL_S)), spawn.Queue()
        self._child = spawn.Process(target=_read, args=(self._inbox, self._results, self.mycall),
                                    name='pactor-calling-monitor', daemon=True)
        _start_single_threaded(self._child)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='pactor-calling-monitor-pump', daemon=True)
        self._thread.start()

    def attach(self, audio):
        if self._child is None:
            self._begin()
        audio.subscribe(self, removable=True)
        self.audio = audio

    def push(self, block):
        """The capture callback: a reference queued, or one gap marker for a stretch not read."""
        context = self.context()
        with self._lock:
            if context is None or self._queued + len(block.samples) > BACKLOG_S * FS:
                if not self._queue or self._queue[-1][0] is not None:
                    self._queue.append((None, block.n0, 'not listening' if context is None else 'fell behind'))
                return
            self._queue.append((context, block.n0, block.samples))
            self._queued += len(block.samples)

    def fault(self, card_index, cause):
        """A card overflow or timestamp loss: the stream runs on with a little air
        missing, which a record cannot span but a 10 s lead or RUP beacon rides."""
        with self._lock:
            self._queue.append((LOSS, card_index, str(cause)))

    def resync(self, card_index):
        self.fault(card_index, 'capture resync')

    def flush_to(self, card_index):
        # Our own transmissions are never queued: `context` is None while they run.
        pass

    def messages(self, batch):
        """Queued blocks as the child's messages: each contiguous run on one dial as
        one array, and a gap wherever listening stopped or moved."""
        out, run, end = [], None, None
        for context, n0, payload in batch:
            if context == LOSS:
                if self._listening is not None:
                    if run is not None:
                        out.append(('audio', run[1], run[2], np.concatenate(run[3])))
                        run = None
                    out.append((LOSS, self._listening, n0, payload))
                continue
            if run is not None and context == run[1] and n0 == end:
                run[3].append(payload)
                end += len(payload)
                continue
            if run is not None:
                out.append(('audio', run[1], run[2], np.concatenate(run[3])))
                run = None
            if self._listening is not None and context != self._listening:
                out.append(('gap', self._listening, n0, payload if context is None else 'retune'))
            self._listening = context
            if context is not None:
                run, end = ['audio', context, n0, [payload]], n0 + len(payload)
        if run is not None:
            out.append(('audio', run[1], run[2], np.concatenate(run[3])))
        return out

    def _send(self, message):
        """Never blocks: a child that has fallen `BACKLOG_S` behind loses audio, marked."""
        try:
            if self._behind:
                self._inbox.put_nowait(('gap', message[1], message[2], 'fell behind'))
                self._behind = False
            self._inbox.put_nowait(message)
        except queue.Full:
            self._behind = True

    def _run(self):
        with gil.joined():
            while not self._stop.wait(POLL_S):
                self.pump()

    def pump(self):
        """Queued audio to the child, and what it read back; a fraction of a millisecond."""
        with self._lock:
            batch, self._queue, self._queued = self._queue, deque(), 0
        on = self.switches.on
        if self.linked():
            on = on & LINKED
        if on != self._told:
            try:
                self._inbox.put_nowait(('modes', None, 0, on))
                self._told = on
            except queue.Full:
                pass                   # the next pump tries again
        for message in self.messages(batch):
            self._send(message)
        while True:
            try:
                dial, items = self._results.get_nowait()
            except queue.Empty:
                return
            if dial is None:
                self.failure = items
            else:
                self._out.extend((dial, item) for item in items)

    def deliver(self, session, heard):
        """Show what was read since the last call, on the chat's own thread."""
        if self.failure is not None and not self._said:
            self._said = True
            session.say(f'calling-dial monitor stopped: {self.failure}')
        while self._out:
            dial, item = self._out.popleft()
            if not session.parked:
                self._show(session, heard, dial, item)

    def _show(self, session, heard, dial, item):
        where = f'[monitor {dial / 1000:.3f} kHz]'
        if isinstance(item, Rup):
            o = item.observation
            heard(dict(monitor=dict(unproto=True, event='rup', raw=o.raw.hex(), first_sample=o.first_sample,
                                    end_sample=o.end_sample, frequency_offset=o.frequency_offset,
                                    snr_db=o.snr_db, fs=FS, source=o.source, epoch=o.epoch)))
        elif isinstance(item, Lead):
            o = item.observation
            if o.envelope is not None:
                heard(dict(monitor=dict(unproto=True, event='envelope', raw=o.envelope.hex(),
                                        first_heard=o.first_sample / FS, last_heard=o.end_sample / FS,
                                        snr_db=o.snr_db, source=o.source, epoch=o.epoch, form='robust lead')))
        elif isinstance(item, Call):
            ours = item.called.split('-')[0] == self.mycall
            session.say(f'{chr(7) if ours else ""}{where} {_label(item.variant)} → {item.called}'
                        + (' (us)' if ours else ''))
            session.emit('monitor_call', variant=item.variant, called=item.called, dial_hz=dial)
        elif isinstance(item, Record):
            text = pchat_unproto.safe_text(item.raw)
            session.say(f'{where} {item.mode} {text}{" …" if item.interrupted else ""}')
            session.emit('monitor_record', mode=item.mode, raw=item.raw.hex(), interrupted=item.interrupted,
                         dial_hz=dial)
        elif isinstance(item, Gap):
            session.say(f'{where} {item.mode} … gap: {item.reason}')
        elif isinstance(item, Text) and session.verbose:
            session.say(f'{where} {item.mode} text {pchat_unproto.safe_text(item.text)}')

    def close(self, timeout=2):
        try:
            if self.audio is not None:
                self.audio.unsubscribe(self, timeout=timeout)
                self.audio = None
        finally:
            self._end(timeout)

    def _end(self, timeout):
        if self._child is not None:
            self._stop.set()
            self._thread.join(timeout)
            try:
                self._inbox.put_nowait(None)
            except (queue.Full, ValueError):
                pass
            self._child.join(timeout=.2)
            for end in (self._child.terminate, self._child.kill):
                if self._child.is_alive():
                    end()
                    self._child.join(timeout=.2)
            # A stalled reader must not make a queue's feeder flush part of quit.
            for channel in (self._inbox, self._results):
                channel.cancel_join_thread()
                channel.close()
            self._child = None
