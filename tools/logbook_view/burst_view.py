# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The frames of the ARDOP Burst links in a recording, each named by what it carried."""
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from hfmodem.besra.burst import cipher, discovery, wire
from hfmodem.besra.burst.code import stream_code
from hfmodem.besra.burst.formats import SAMPLE_RATE, SYMBOL
from hfmodem.besra.burst.monitor import BurstMonitor
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import from_card
from vara_packets import packet_bytes

CONTROL = {wire.ANSWERING: 'acknowledgement', wire.POLL: 'poll', wire.CLOSING: 'closing link',
           wire.CLOSED: 'link closed', wire.ABORT: 'abort'}
STEP = {wire.ANSWERING: 'acknowledgement', wire.POLL: 'poll', wire.CLOSING: 'closing',
        wire.CLOSED: 'closed', wire.ABORT: 'abort'}
CONTROL_STEPS = set(STEP.values()) - {'abort'}
MODULATION = {2: 'QPSK', 4: '16QAM', 6: '64QAM', 8: '256QAM'}
HEADING_FLOOR_DB = -13
# How far an unread word must agree with known bytes, in deviations of a word that has
# nothing to do with them, and how much better than with any other bytes of the link.
AGREES, STANDS_OUT = 15, 1.4


@dataclass
class Heard:
    step: str
    start: float
    end: float
    frame: object = None
    mode: int | None = None
    pair: tuple = ('', '')
    link: int = 0
    sender: int | None = None
    #: The soft bits of each word as this frame alone gave them.
    soft: dict = field(default_factory=dict)
    #: Earlier copies that a word of this frame was read together with.
    copies: list = field(default_factory=list)
    words: list = field(default_factory=list)
    #: What an unread frame carried, and the repeat it was read with.
    known: tuple | None = None
    reader: object = None

    @property
    def t0(self):
        return self.start / SAMPLE_RATE

    @property
    def t1(self):
        return self.end / SAMPLE_RATE


class BurstEar(BurstMonitor):
    """The Burst monitor, keeping the frames it follows."""

    def __init__(self, caller, called, submitted=()):
        super().__init__()
        self._transmit = [(at / CARD_RATE_HZ, (at + len(samples)) / CARD_RATE_HZ) for at, samples in submitted]
        self._kept_sender = None
        self.frames, self.modes = [], {}
        self._turn, self._chain, self._soft, self._combined = [], [], {}, False
        self.called(called, caller)
        self.called(caller, called)

    def sender(self, frame):
        if not self._transmit:
            return None
        # Monitor delay can put even the middle of a short frame past unkey.
        start = frame.start / SAMPLE_RATE
        return 0 if any(a - .01 <= start < b for a, b in self._transmit) else 1

    def _keep(self, step, event, pair, sender):
        if isinstance(event, discovery.Discovery):
            self.frames.append(Heard(step, event.start, event.start + discovery.samples(event.mode),
                                     mode=event.mode, pair=pair, sender=sender))
        else:
            self.frames.append(Heard(step, event[1].start, event[1].end, event[1], pair=pair, sender=sender))

    def _hear_offer(self, ear, event):
        pending = self._offer
        until = pending.until if pending else None
        super()._hear_offer(ear, event)
        if self._offer and (self._offer is not pending or self._offer.until != until):
            self._keep('offer', event, self._offer.pair, sender=0)

    def _hear_answer(self, event):
        waiting = self._stream is None
        super()._hear_answer(event)
        if waiting and self._stream is not None:
            # What followed the answer was already heard, and is kept ahead of it.
            self._keep('accept', event, self._pair, sender=1)

    def _follow(self, what, frame, words):
        data = not (frame.fmt.control or frame.fmt.long_word)
        if what == 'begin':
            self._soft, self._combined = {}, False
            if data:
                sender = self.sender(frame)
                if not frame.value >> 17 & 1 or sender != self._kept_sender:
                    self._chain = []
                    self._kept = -1, []
                self._kept_sender = sender
        self._soft |= {w.index: w.llr.copy() for w in words}
        unread = [w for w in words if w.body is None]
        read = self._control is not None or bool(self._data)
        super()._follow(what, frame, words)
        self._combined |= any(w.body is not None for w in unread)
        if what == 'end' and (frame.good or frame.snr >= HEADING_FLOOR_DB):
            step = 'data'
            if frame.fmt.control:
                step = (STEP.get(wire.Control.unpack(frame.words[0].body[:18]).kind, 'control')
                        if frame.good else 'control')
            heard = Heard(step, frame.start, frame.end, frame, pair=self._pair, link=self._value,
                          soft=self._soft, copies=[*self._chain] if self._combined else [])
            self.frames.append(heard)
            self._turn.append(heard)
            if data and frame.good < len(frame.words):
                self._chain.append(heard)
        if what == 'over':
            for heard in self._turn if read and self._named else ():
                heard.sender = self._sender
            self._turn = []
            self.modes[self._value] = self._mode()


class Stream:
    """The bytes one station sent on a link, as far as the recording holds them."""

    def __init__(self):
        self.words = []
        #: How many of them the other station has said it has.
        self.reported = 0

    @property
    def total(self):
        return max([self.reported, *(at + len(raw) for _, at, raw in self.words)])

    def bytes(self):
        """From the first byte on, up to the first that is missing."""
        out = bytearray()
        for _, at, raw in sorted(self.words, key=lambda w: w[1]):
            if at > len(out):
                break
            out[at:at + len(raw)] = raw
        return bytes(out)

    def pieces(self, most):
        """The stretches of up to ``most`` bytes that a frame may have carried."""
        whole = self.bytes()
        starts, ends = {at for _, at, _ in self.words}, {at + len(raw) for _, at, raw in self.words}
        found = {(at, whole[at:end]) for at in starts for end in ends
                 if 0 < end - at <= most and end <= len(whole)} if len(starts) < 60 else set()
        return found | {(at, raw) for _, at, raw in self.words if len(raw) <= most}


def messages(stream):
    """Where each mail message lies in a Winlink stream, with its block headers; no end if it was not all sent."""
    spans, at = [], stream.find(b'\x01')
    while 0 <= at < len(stream) - 1:
        end = at + 2 + stream[at + 1]
        if stream[at + 2:end].count(0) == 2 and stream[end - 1:end] == b'\0':
            while end + 1 < len(stream) and stream[end] == 2:
                end += 2 + (stream[end + 1] or 256)
            if end + 1 < len(stream) and stream[end] == 4:
                spans.append((at, end + 2))
                at = end + 1
            elif end >= len(stream) - 1:
                return [*spans, (at, None)]
        at = stream.find(b'\x01', at + 1)
    return spans


def identify(heard, streams):
    """Which known bytes an unread frame carried: (sender, position, bytes), or None."""
    fmt, soft = heard.frame.fmt, heard.soft
    if fmt.control or fmt.long_word or not soft:
        return None
    index = next(w.index for w in heard.frame.words if w.body is None)
    llr = soft[index]
    code, size = stream_code(fmt.k, fmt.n), np.linalg.norm(llr)
    rows = []
    for sender, stream in enumerate(streams):
        if size and heard.sender in (None, sender):
            for at, raw in stream.pieces(fmt.payload):
                word = wire.pack_data(fmt, wire.DataWord(at, raw), heard.link)
                rows.append((float(np.dot(llr, 1 - 2. * code.encode(wire.word_bits(word))) / size), sender, at, raw))
    rows.sort(key=lambda row: -row[0])
    if not rows or rows[0][0] < AGREES or len(rows) > 1 and rows[0][0] < STANDS_OUT * rows[1][0]:
        return None
    return rows[0][1:]


def said(raw):
    """A short stretch of plain text as it was sent, for a line on the page."""
    if not raw or not all(32 <= b < 127 or b in b'\r\n\t' for b in raw):
        return ''
    text = ' / '.join(line.strip() for line in raw.decode('ascii').replace('\r', '\n').split('\n') if line.strip())
    return f'“{text[:69]}…”' if len(text) > 70 else f'“{text}”' if text else ''


def seconds(t):
    return f'{t:.1f} s'


def waveform(fmt):
    if fmt.tone:
        return f'{fmt.tones}-tone FSK, {fmt.width} Hz wide'
    width = 2700 if fmt.data_carriers > fmt.carriers else fmt.width
    return (f'{MODULATION[fmt.bits]} on {fmt.data_carriers} carriers, {width} Hz wide'
            + (f', every bit sent {fmt.repeat} times' if fmt.repeat > 1 else ''))


def room(fmt, words):
    """How many bytes the frame has room for, and the speed that makes."""
    size = fmt.payload * words
    return size, 8 * size / fmt.seconds(words)


def anatomy(heard, length):
    """The parts of a frame, from the geometry of its format."""
    if heard.frame is None:
        lead = len(discovery.preamble(heard.mode)) / SAMPLE_RATE
        return [dict(start_s=0, end_s=lead, label='Preamble', basis=f'Tones of {128 / 12:.1f} ms that mark the frame.'),
                dict(start_s=lead, end_s=length, label='Offer word', basis='One coded word with the offer or its answer.')]
    fmt, parts, at = heard.frame.fmt, [], 0
    step = SYMBOL / SAMPLE_RATE
    if fmt.synced:
        at = 16 * (fmt.tone_body + fmt.tone_guard) / SAMPLE_RATE
        parts.append(dict(start_s=0, end_s=at, label='Sync tones', basis='16 tones in an order that names the format.'))
    else:
        at = fmt.head_symbols * step
        what = ('training symbols; their signs name the format' if fmt.long else
                'half of them training, half naming the format, the number of words and whether it is a repeat')
        parts.append(dict(start_s=0, end_s=at, label='Heading',
                          basis=f'{fmt.head_symbols} symbols of {1000 * step:.1f} ms on {fmt.carriers} carriers: {what}.'))
    start, first = 0 if fmt.synced else at, 0
    for count in fmt.groups(len(heard.frame.words)):
        words = heard.frame.words[first:first + count]
        got = [wire.unpack_data(fmt, w.body) for w in words if w.body is not None and not fmt.control]
        name = ('Control word' if fmt.control else 'Data word' if len(heard.frame.words) == 1 else
                f'Data word {first + 1}' if count == 1 else f'Data words {first + 1}–{first + count}')
        if not fmt.control:
            name += f' · {sum(len(w.payload) for w in got if w)} of {fmt.payload * count} bytes' if got else (' · read with its repeat' if heard.reader else ' · not read')
        rows = fmt.rows(count)
        shape = (f'{-(-fmt.n // fmt.bits)} tones, {fmt.bits} bits each' if fmt.tone else
                 f'{rows} symbols of {1000 * step:.1f} ms on {fmt.data_carriers} carriers, {fmt.bits} bits per carrier')
        body = '18 bytes and a check' if fmt.control else 'data, its place in the stream and a check'
        start += rows * step
        parts.append(dict(start_s=at, end_s=start, label=name,
                          basis=f'{shape}: {body}, {fmt.k} bits coded as {fmt.n}'
                                + (f' and sent {fmt.repeat} times.' if fmt.repeat > 1 else '.')))
        at, first = start, first + count
    parts[-1]['end_s'] = length
    return parts


def label(heard, mode):
    """The name of a frame, with the bytes it is known to carry."""
    names = {'offer': 'Burst offer', 'accept': 'Burst offer accepted', 'control': 'Burst control · not read'}
    if heard.step == 'data':
        size = sum(len(w.payload) for w in heard.words)
        if not heard.words and heard.known:
            size = len(heard.known[2])
        elif not heard.words:
            return 'Burst data · not read'
        return (f'Burst data · {size} bytes' + (', encrypted' if mode else '')
                + ('' if heard.words or heard.reader else ', not read'))
    return names.get(heard.step) or 'Burst ' + next(CONTROL[k] for k, step in STEP.items() if step == heard.step)


def _share(spans, at, end):
    """The part of a mail message that these bytes of the stream are."""
    for a, b in spans:
        if b is None and end > a:
            return f'mail message, its first {end - a} bytes' if at <= a else f'mail message, bytes {at - a + 1}–{end - a}'
        if b and at < b and end > a:
            lo, hi = (round(100 * (max(a, min(b, x)) - a) / (b - a)) for x in (at, end))
            return ('the whole mail message' if (lo, hi) == (0, 100) else
                    f'mail message, {lo} to {hi} %' if lo < hi else f'mail message, at {lo} %')
    return ''


def _span(at, end, total):
    return f'bytes {at + 1}–{end} of {total}' if end - at > 1 else f'byte {end} of {total}'


def _data_summary(heard, streams, spans, frames, mode):
    """What a data frame carried, whether that was new, and how it came to be read."""
    if heard.words:
        sender, at = heard.sender or 0, heard.words[0].position
        raw = b''.join(w.payload for w in heard.words)
    elif heard.known:
        sender, at, raw = heard.known
    else:
        return ['no copy of it could be read']
    end = at + len(raw)
    parts = [_span(at, end, streams[sender].total)]
    if mode:
        parts.append(f'encrypted ({cipher.name(mode)})')
    else:
        parts.append(_share(spans[sender], at, end) or said(raw))
    same = [f for f in frames if f is not heard and f.step == 'data' and f.link == heard.link
            and f.known and f.known[0] == sender and f.known[1] <= at < f.known[1] + len(f.known[2])]
    if not heard.words:
        read = [f for f in same if f.words]
        if heard.reader:
            return parts
        if read and read[-1].t0 > heard.t0:
            later = next(f for f in read if f.t0 > heard.t0)
            parts.append(f'this copy was not read; sent again and read at {seconds(later.t0)}')
        elif read:
            parts.append(f'a repeat, not read; it was read at {seconds(read[-1].t0)}')
        return parts
    before = [f for f in same if f.t0 < heard.t0]
    if heard.copies:
        parts.append(f'read together with the copy at {" and ".join(seconds(f.t0) for f in heard.copies)}')
    elif before and any(f.words for f in before):
        parts.append(f'a repeat of {seconds(before[0].t0)}')
    elif before:
        parts.append(f'sent before at {" and ".join(seconds(f.t0) for f in before)}')
    else:
        parts.append('new')
    return parts


def _control_summary(heard, control, streams, spans, before):
    sender = heard.sender
    if sender is None:
        return [f'{control.in_order} bytes received so far']
    other, peer = streams[1 - sender], heard.pair[1 - sender] or 'the other station'
    if heard.step == 'abort':
        return ['ends the link at once']
    count = (f'has all {control.in_order} bytes from {peer}' if control.in_order == other.total and other.total else
             f'has {control.in_order} of {other.total} bytes from {peer}' if control.in_order else
             f'has nothing from {peer} yet')
    parts = [f'asks {peer} to answer'] if heard.step == 'poll' else []
    parts.append(count)
    if heard.step == 'acknowledgement':
        for a, b in spans[1 - sender]:
            if b and a < control.in_order <= b:
                share = 'all' if control.in_order == b else f'{round(100 * (control.in_order - a) / (b - a))} %'
                parts.append(f'{share} of the mail message')
        if 0 < control.in_order == before < other.total:
            parts.append('nothing new')
    return parts


def event(heard, frames, streams, spans, mode, before):
    length = heard.t1 - heard.t0
    local = dict(sender=heard.pair[heard.sender]) if heard.sender is not None and heard.pair[0] else {}
    e = {'id': f'burst-{int(heard.start)}', 't0': heard.t0, 't1': heard.t1, 'kind': label(heard, mode),
         'protocol': 'ARDOP', 'direction': 'observed', 'status': 'CRC pass', 'frame_type': 'observation',
         'symbols': None, 'origin': 'ARDOP Burst audio receiver',
         'timing_precision': 'frame heading clock and format length', 'anatomy': anatomy(heard, length)}
    burst = {'step': heard.step} | local
    if heard.frame is None:
        tones = heard.mode != discovery.SPREAD
        e.update(burst=burst, stage='FSK' if tones else 'OFDM', modulation='FSK' if tones else 'OFDM')
    else:
        frame, fmt = heard.frame, heard.frame.fmt
        name = f'{fmt.tones}-tone FSK' if fmt.tone else MODULATION[fmt.bits]
        size, speed = room(fmt, max(1, len(frame.words)))
        burst.update(width_hz=fmt.width, format=fmt.id)
        e.update(burst=burst, stage=name, modulation=name,
                 symbol_rate=round(SAMPLE_RATE / (fmt.tone_body + fmt.tone_guard if fmt.tone else SYMBOL), 2),
                 snr_db=round(float(frame.snr), 1) if np.isfinite(frame.snr) else None,
                 offset_hz=round(float(frame.hz), 2))
        if not fmt.tone:
            e['carrier_count'] = fmt.data_carriers
        detail = waveform(fmt)[0].upper() + waveform(fmt)[1:]
        if not fmt.control:
            burst.update(room=size, speed_bps=round(speed))
            detail += f'. Room for {size} bytes in {length:.1f} s, {speed:.0f} bit/s'
            if heard.words:
                detail += f'; {sum(len(w.payload) for w in heard.words)} used'
        e['detail'] = f'{detail}. Burst format {fmt.id}.'
    caller, called = (call or 'the other station' for call in heard.pair)
    if heard.step == 'offer':
        repeat = any(f.step == 'offer' and f.t0 < heard.t0 and f.pair == heard.pair for f in frames)
        e['summary'] = f'{caller} asks {called} to go on in Burst, the faster ARDOP mode' + (' · asked again' if repeat else '')
    elif heard.step == 'accept':
        e['summary'] = f'{called} has Burst too; the link goes on in it'
    elif heard.step == 'data':
        parts = _data_summary(heard, streams, spans, frames, mode)
        e['summary'] = ' · '.join(p for p in parts if p)
        if known := heard.known:
            burst.update(start=known[1], end=known[1] + len(known[2]), total=streams[known[0]].total)
            burst.setdefault('sender', heard.pair[known[0]])
        if mode:
            burst['encrypted'] = cipher.name(mode)
        missing = len(heard.frame.words) - heard.frame.good
        if heard.words:
            raw = [(w.position, w.payload) for w in heard.words]
            e.update(frame_type='data', combined=bool(heard.copies),
                     packet_sha256=hashlib.sha256(b''.join(at.to_bytes(3, 'little') + p for at, p in raw)).hexdigest(),
                     payloads=[packet_bytes(p, 'ARDOP Burst payload' + (', encrypted' if mode else ''), position=at)
                               for at, p in raw])
            if heard.copies:
                e['status'] = 'CRC pass after combining two copies' if len(heard.copies) == 1 else \
                              f'CRC pass after combining {len(heard.copies) + 1} copies'
            if missing:
                e['status'] = f'session heading read; CRC failed on {missing} of {len(heard.frame.words)} words'
        else:
            if heard.reader:
                e.update(status=f'session heading read; data read with the repeat at {seconds(heard.reader.t0)}',
                         available_at_s=heard.reader.t1)
            else:
                e['status'] = 'session heading read; data CRC failed'
    elif heard.step == 'control':
        e.update(status='session heading read; control CRC failed', summary='what it says could not be read')
    else:
        control = wire.Control.unpack(heard.frame.words[0].body[:18])
        burst['received'] = control.in_order
        if heard.sender is not None:
            burst['total'] = streams[1 - heard.sender].total
        e['summary'] = ' · '.join(_control_summary(heard, control, streams, spans, before))
        if control.snr is not None:
            e['detail'] += f' It reports hearing the other station at {control.snr} dB.'
    return e


def burst_events(audio, calls, submitted=()):
    ear = BurstEar(*calls, submitted)
    ear.feed(from_card(audio, SAMPLE_RATE))
    use_submitted = bool(submitted) and not any(ear.sender(f) == 0 and (f.frame is None or f.frame.good)
                                                for f in ear.frames)
    if use_submitted:
        audio = audio.copy()
        for at, samples in submitted:
            audio[at:at + len(samples)] = samples
        ear = BurstEar(*calls, submitted)
        ear.feed(from_card(audio, SAMPLE_RATE))
    frames = sorted(ear.frames, key=lambda f: f.start)
    links = defaultdict(lambda: (Stream(), Stream()))
    for f in frames:
        if submitted:
            f.pair, f.sender = calls, ear.sender(f)
        for copy in f.copies:
            copy.reader = f
        if f.step in CONTROL_STEPS and f.sender is not None:
            stream = links[f.link][1 - f.sender]
            stream.reported = max(stream.reported, wire.Control.unpack(f.frame.words[0].body[:18]).in_order)
        if f.step == 'data':
            f.words = [w for w in (wire.unpack_data(f.frame.fmt, w.body) for w in f.frame.words
                                   if w.body is not None) if w]
            if f.words:
                f.known = f.sender or 0, f.words[0].position, b''.join(w.payload for w in f.words)
                links[f.link][f.sender or 0].words += [(f.t0, w.position, w.payload) for w in f.words]
    for f in frames:
        if f.step == 'data' and not f.words:
            f.known = identify(f, links[f.link])
            if f.known:
                f.sender = f.known[0]
    spans, got, out = {}, {}, []
    for f in frames:
        streams, mode = links[f.link], ear.modes.get(f.link)
        if f.link not in spans:
            spans[f.link] = [[] if mode else messages(s.bytes()) for s in streams]
        e = event(f, frames, streams, spans[f.link], mode, got.get((f.link, f.sender)))
        if use_submitted and f.sender == 0:
            e.update(direction='tx', tx_confirmed=True, acquisition=dict(lane='submitted-tx'),
                     origin='ARDOP Burst audio receiver, submitted transmit audio',
                     attribution='decoded from submitted transmit audio')
        if 'received' in e['burst']:
            got[f.link, f.sender] = e['burst']['received']
        out.append(e)
    return out


def burst_direction(event, manifest):
    sender = event.get('burst', {}).get('sender')
    if sender:
        for role in ('caller', 'called'):
            if manifest.get(role) == sender:
                return 'tx' if role == manifest['local_role'] else 'rx'
