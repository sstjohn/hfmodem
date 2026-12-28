# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The transmissions of a Mercury link in a recording: their sender, their signal and what they carried."""
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt

import link_view
from hfmodem.monitor.cw import CwReader
from hfmodem.osprey import frames
from hfmodem.osprey.blocks import BadBlock, Reader
from hfmodem.osprey.modem import WAVEFORMS
from hfmodem.osprey.profile import CONTROL, FAST_CONTROL, LADDERS, MODES, NARROW, WIDE
from hfmodem.osprey.receiver import detect_pattern
from hfmodem.osprey.sequences import patterns
from link_view import POINTS, RATE, carried, confirmed, counted, runs

SETUP = CONTROL, NARROW, WIDE
HOP = RATE // 20
#: How far above the quiet stretches of the recording a transmission stands, in dB.
STANDS = 9
#: The tone pattern is the shortest transmission, 1.28 s.
SHORTEST = 1.2
PAD = round(.35 * RATE)


def signal(mode):
    return '32 tones' if mode.w == 5 else POINTS[mode.w]


def describe(mode):
    return f'{mode.width} Hz · {signal(mode)} · rate {link_view.code_rate(mode.k, mode.n)}'


@dataclass
class Frame:
    mode: object
    start: int
    end: int
    got: object = None
    control: object = None
    data: object = None


@dataclass
class Heard:
    start: int
    end: int
    sender: int | None = None
    frames: list = field(default_factory=list)
    step: str = 'control'
    text: str = ''
    control: object = None
    #: Which contact between the two stations it belongs to; -1 before the first.
    link: int = -1
    #: Per frame of data: the block, the place in it and the length of each piece, and whether it was new.
    pieces: list = field(default_factory=list)
    #: Bytes of lost pieces that this transmission let its receiver work out: (position, bytes).
    restored: list = field(default_factory=list)
    #: How many of the other station's blocks this one confirms.
    base: int | None = None
    tone: bool = False


class Side:
    """What one station sent: its blocks in order, as the other station puts them together."""

    def __init__(self, seed):
        self.reader, self.stream = Reader(seed), b''
        self.length, self.seen = {}, set()

    def start(self, number):
        return sum(self.length.get(i, 0) for i in range(number))

    def add(self, part, size):
        ahead = (part.block - self.reader.base) % 16
        number = self.reader.base + ahead - 16 * (ahead >= 8)
        self.length[number] = part.k * size - 4 - part.fill
        out = []
        for i, piece in enumerate(part.pieces):
            index = (part.index + i) % 256
            out.append((number, index, part.k, piece, (number, index) not in self.seen))
            self.seen.add((number, index))
        first = self.reader.base
        try:
            self.stream += self.reader.add(part)
        except BadBlock:
            pass
        return out, [span for done in range(first, self.reader.base) for span in self.lost(done, size)]

    def lost(self, number, size):
        """The pieces of a finished block that never arrived themselves."""
        start, length = self.start(number), self.length[number]
        for at in range(0, length, size):
            if (number, at // size) not in self.seen:
                self.seen.add((number, at // size))
                yield start + at, self.stream[start + at:start + min(at + size, length)]

    def place(self, pieces, size):
        """The bytes of the stream among these pieces; the others are for repair."""
        found = set()
        for number, index, k, piece, _ in pieces:
            if index < k and (raw := piece[:max(0, self.length[number] - index * size)]):
                found.add((self.start(number) + index * size, raw))
        return runs(found)


class LinkEar:
    """Follows the contacts between two stations in one recording."""

    def __init__(self, calls):
        self.calls, self.dialled = [c.upper() for c in calls], None
        self.seed, self.links, self.heard = 0, [], []
        self.ladder = LADDERS[500]

    def feed(self, audio, keyed):
        for start, end, sender in transmissions(audio, keyed):
            heard = Heard(start, end, sender)
            heard.frames = self.read(audio, start, end)
            if not self.setup(heard) and not self.tones(heard, audio) and heard.frames:
                self.turn(heard)
            if heard.step == 'control' and sender == 0:
                self.morse(heard, audio)
            heard.link = len(self.links) - 1
            if heard.frames:
                heard.start, heard.end = heard.frames[0].start, heard.frames[-1].end
            self.heard.append(heard)

    def try_mode(self, name, audio, at, reach):
        wave = WAVEFORMS[name]
        wave.prepare()
        lo = max(0, at - PAD)
        got = wave.receive(audio[lo:at + reach], self.seed)
        if got and any(got.payload):
            return Frame(wave.mode, lo + got.start, lo + got.end, got)

    def read(self, audio, start, end):
        """Every frame of one transmission: a control frame, frames of data, or one before the other."""
        out, at = [], start
        data = self.ladder if self.seed else ()
        while end - at > SHORTEST * RATE:
            reach = end - at + PAD
            # A frame of 32 tones can be read when its end is too weak to see, so it gets its whole length.
            short = (self.try_mode(n, audio, at, MODES[n].samples + 2 * PAD if MODES[n].w == 5 else
                                   min(reach, MODES[n].samples + 2 * PAD))
                     for n in dict.fromkeys((CONTROL, FAST_CONTROL, *SETUP) if data else SETUP))
            if frame := next((f for f in short if f and f.start < end), None):
                self.floor(frame)
                out.append(frame)
                at = frame.end + round(.3 * RATE)
                continue
            return out + self.round(audio, at, end, data) or self.anywhere(audio, start, end, data)
        return out

    def floor(self, frame):
        """Data in the slowest mode, which control frames use too."""
        if frame.got.seed and frame.got.seed == self.seed and frame.mode.name == self.ladder[0] and frame.got.payload[0] != 7:
            try:
                frame.data = frames.Data.read(frame.got.payload, self.size, self.ladder, 0)
            except ValueError:
                pass

    def anywhere(self, audio, start, end, data):
        """Look through the whole stretch, for a transmission that begins inside another signal."""
        for name in dict.fromkeys((CONTROL, FAST_CONTROL, *data)):
            frame = self.try_mode(name, audio, start, end - start + PAD)
            if frame and frame.got.seed == self.seed:
                if name in (CONTROL, FAST_CONTROL):
                    return [frame]
                return self.round(audio, frame.start, max(end, frame.end), [name])
        return []

    def round(self, audio, at, end, names):
        """Frames of data in one mode at an even spacing. The ones read say how many follow."""
        best = []
        for name in names:
            mode = MODES[name]
            step = mode.samples + round(mode.gap * RATE)
            count = round((end - at + step - mode.samples) / step)
            if not count or len(names) > 1 and abs(count * step - step + mode.samples - end + at) > .6 * RATE:
                continue
            found, origin = {}, at
            i = 0
            while i < count:
                frame = self.try_mode(name, audio, origin + i * step, mode.samples + PAD)
                if frame and frame.got.seed == self.seed:
                    found[i] = frame
                    origin = frame.start - i * step
                    try:
                        frame.data = frames.Data.read(frame.got.payload, self.size, self.ladder, self.ladder.index(name))
                        count = i + 1 + frame.data.following
                    except ValueError:
                        pass
                i += 1
            if len(found) > sum(f.got is not None for f in best):
                best = [found.get(i) or Frame(mode, origin + i * step, origin + i * step + mode.samples)
                        for i in range(count)]
        return best

    def setup(self, heard):
        """The frames any station can read: a call, its answer, a CQ and the end of a link."""
        first = heard.frames[0] if heard.frames else None
        if not first or first.got.seed or first.mode.name not in SETUP:
            return False
        raw = first.got.payload[:14]
        kind, session = raw[:2]
        limit = frames.WIDTHS[kind & 3]
        if raw[:3] == b'\0\4\0':
            heard.step, heard.text = 'closing', 'asks to end the link'
        elif kind >> 5 == 5 and limit:
            heard.step, heard.text = 'id', f'{frames.decode_call(raw[1:])} calls CQ, up to {limit} Hz wide'
        elif kind >> 5 == 6 and limit and session & 128:
            heard.step, heard.text = 'answer', f'accepts the call, up to {limit} Hz wide'
            if self.dialled and session & 127 == self.dialled[0]:
                self.open(raw, first.mode.name, limit)
        elif kind >> 5 == 6 and limit:
            caller = frames.decode_call(raw[4:])
            called = next((c for c in self.calls if frames.address(c) == raw[2:4]), None)
            heard.step, heard.text = 'call', f'{caller} calls {called or "another station"}, up to {limit} Hz wide'
            if called and caller in self.calls:
                heard.sender = self.calls.index(caller)
                self.dialled = session, caller, called
        else:
            return False
        return True

    def open(self, raw, name, limit):
        rung = raw[8] & 7
        size = 23 if not rung else 24
        seed = frames.seed(self.dialled[0], int.from_bytes(raw[6:8], 'little'), size, *self.dialled[1:])
        if seed != self.seed:
            self.seed, self.size, self.limit = seed, size, limit
            self.ladder = LADDERS[limit]
            if name == NARROW:
                self.ladder = NARROW, *self.ladder[1:]
            self.links.append((Side(seed), Side(seed)))

    def tones(self, heard, audio):
        """A short tone pattern stands in for a control frame when the answer is the expected one."""
        if heard.frames or not self.seed or heard.end - heard.start > 3 * RATE:
            return False
        length = MODES[self.ladder[0]].carriers
        pair = patterns(self.seed, WAVEFORMS[CONTROL].tables)
        lo = max(0, heard.start - PAD)
        got = detect_pattern(audio[lo:heard.end + PAD], length, pair)
        if not got:
            return False
        heard.end = lo + got[0]
        heard.start, heard.tone = heard.end - 20 * length, True
        before = next((h for h in reversed(self.heard) if h.sender != heard.sender), None)
        if before and before.step == 'closing':
            heard.step, heard.text = 'closed', 'agrees; the link is closed'
        else:
            heard.step, heard.text = 'acknowledgement', 'has every frame of the last round and asks for as many again'
        return True

    def morse(self, heard, audio):
        reader = CwReader(RATE, 1500)
        # The reader sets its level by the quiet around the keying.
        sent = np.pad(audio[heard.start:heard.end], 4 * RATE)
        words = reader.push(sent + np.random.default_rng(0).normal(0, 1e-3, len(sent))) + reader.flush()
        if any(w['text'] == self.calls[0] for w in words):
            heard.step, heard.text = 'id', f'{self.calls[0]} identifies in CW'

    def turn(self, heard):
        side, other = self.links[-1][heard.sender], self.links[-1][1 - heard.sender]
        for frame in heard.frames:
            if frame.data:
                heard.step = 'data'
                heard.control = frame.data.control or heard.control
                for part in frame.data.segments:
                    pieces, restored = side.add(part, self.size)
                    heard.pieces += pieces
                    heard.restored += restored
            elif frame.got and frame.got.seed:
                raw = frame.got.payload
                try:
                    frame.control = frames.Control.read(raw if len(raw) == 14 else raw[1:15], self.ladder)
                except ValueError:
                    continue
                heard.control = frame.control
                if heard.step == 'control':
                    heard.step = {0: 'acknowledgement', 3: 'closing'}.get(frame.control.kind, 'poll')
        if (c := heard.control) and c.kind in (0, 3):
            near = other.reader.base
            heard.base = near + (c.base - near + 8) % 16 - 8


def level(audio):
    band = sosfiltfilt(butter(4, [700, 2300], 'bandpass', fs=RATE, output='sos'), audio)
    return 20 * np.log10(np.sqrt((band[:len(band) // HOP * HOP].reshape(-1, HOP) ** 2).mean(1)) + 1e-9)


def stretches(on, join):
    """First and last of each run of marks, joined over short gaps."""
    out = []
    for i in np.flatnonzero(on):
        if out and i - out[-1][1] <= join:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return out


def transmissions(audio, keyed):
    """Our transmissions, and the other station's between them: (start, end, sender)."""
    db = level(audio)
    quiet = np.ones(len(db), bool)
    for a, b in keyed:
        quiet[max(0, int(a / HOP) - 1):int(b / HOP) + 2] = False
    on = quiet & (db > np.percentile(db[quiet], 20) + STANDS)
    found = [(a * HOP, (b + 1) * HOP, 1) for a, b in stretches(on, 10) if (b + 1 - a) * HOP >= SHORTEST * RATE]
    return sorted([*found, *((a, b, 0) for a, b in keyed)])


def anatomy(heard, size):
    if heard.tone:
        return [dict(start_s=0, end_s=(heard.end - heard.start) / RATE, label='Tone pattern',
                     basis='16 tones in an order that belongs to this link.')]
    out = []
    for i, frame in enumerate(heard.frames):
        mode = frame.mode
        if frame.data:
            count = sum(len(p.pieces) for p in frame.data.segments)
            name = f'Frame {i + 1} · {counted(count, "piece")} of {size} bytes'
        else:
            name = 'Control frame' if frame.got else f'Frame {i + 1} · not read'
        why = (f'{mode.carriers} carriers, {mode.w} bits per carrier' if mode.blocks else
               '32 tones, 5 bits each' if mode.w == 5 else '3 carriers, 2 bits per symbol')
        out.append(dict(start_s=(frame.start - heard.start) / RATE, end_s=(frame.end - heard.start) / RATE,
                        label=name, basis=f'{why}: {mode.payload} bytes and a check, {mode.k} bits coded as {mode.n}.'))
    return out


def requests(control, ladder):
    if not control or not control.count or control.kind == 1:
        return ''
    mode = MODES[ladder[control.rung]]
    return f'It asks for {counted(control.count, "frame")} at {describe(mode)}.'


NAMES = dict(call='Call', answer='Call answered', data='Data', acknowledgement='Acknowledgement', poll='Poll',
             closing='Closing link', closed='Link closed', id='Station ID', control='Transmission · not read')


def event(heard, ear):
    calls, seconds = ear.calls, (heard.end - heard.start) / RATE
    read = [f for f in heard.frames if f.got]
    modes = list(dict.fromkeys(f.mode for f in heard.frames))
    mode = modes[-1] if modes else None
    size = f' · {len(heard.frames)} frames' if len(heard.frames) > 1 else ''
    kind = signal(mode) if mode else 'Tone pattern' if heard.tone else 'CW' if heard.step == 'id' else 'Not read'
    form = describe(mode) if mode else kind
    e = dict(id=f'mercury-{heard.start}', t0=heard.start / RATE, t1=heard.end / RATE, kind=NAMES[heard.step],
             protocol='Mercury', direction='observed', status='CRC pass', frame_type='observation', symbols=None,
             stage=kind, modulation=kind, waveform=f'{form}{size} in {seconds:.1f} s', snr_db=None, offset_hz=None,
             origin='Mercury audio receiver', summary=heard.text, detail='',
             timing_precision='frame clock and length' if read else 'signal level',
             anatomy=anatomy(heard, ear.size if ear.links else 0))
    if read:
        e.update(snr_db=round(float(np.median([f.got.snr for f in read])), 1),
                 offset_hz=round(float(np.median([f.got.frequency for f in read])), 2))
    burst = e['burst'] = dict(step=heard.step)
    if mode:
        burst.update(width_hz=mode.width, mode=mode.name)
        if mode.blocks:
            e['carrier_count'] = mode.carriers
    if heard.sender is not None:
        burst['sender'] = calls[heard.sender]
    if heard.step == 'control':
        e.update(status='signal heard; content CRC failed', summary='what it carried could not be read')
        return e
    if not read:
        e['status'] = 'decoded control · tone pattern' if heard.tone else 'decoded control · CW'
        return e
    if heard.link < 0 or read[0].got.seed == 0:
        return e
    own, other = (ear.links[heard.link][n] for n in (heard.sender, 1 - heard.sender))
    peer, control, has = calls[1 - heard.sender], heard.control, ''
    if heard.base is not None:
        received, total = other.start(max(0, heard.base)), len(other.stream)
        burst.update(received=received, total=total)
        has = confirmed(received, total, peer) if total else ''
    e['detail'] = requests(control, ear.ladder)
    if heard.step != 'data':
        more = 'has more to send' if control.more else ''
        if control.kind == 1:
            e['summary'] = f'asks {peer} what it has of the last round'
        elif control.kind == 2:
            e.update(kind='Status', summary=more or 'has nothing to send')
        elif control.kind == 3:
            e['summary'] = ' · '.join(filter(None, ['asks to end the link', has]))
        else:
            e['summary'] = ' · '.join(filter(None, [has, more])) or f'waits for {peer}'
        return e
    found = own.place(heard.pieces, ear.size)
    count = sum(len(raw) for _, raw in found)
    said = carried(own.stream, found) if found else []
    repair = sum(index >= k for _, index, k, _, _ in heard.pieces)
    again = sum(not new for *_, new in heard.pieces)
    if repair:
        said.append(counted(repair, 'repair piece'))
    if restored := runs(heard.restored):
        said.append(f'{counted(sum(len(raw) for _, raw in restored), "lost byte")} worked out from repair pieces')
        found = sorted([*found, *restored])
    if again:
        said.append('sent again' if again == len(heard.pieces) else f'{again} of {len(heard.pieces)} pieces sent again')
    e.update(kind=f'Data · {counted(count, "byte")}' if count else 'Data · repair pieces',
             summary=' · '.join(filter(None, [*said, has])))
    if missed := len(heard.frames) - len(read):
        e['status'] = f'session heading read; CRC failed on {missed} of {counted(len(heard.frames), "frame")}'
    if found:
        burst.update(start=found[0][0], end=found[-1][0] + len(found[-1][1]))
        e.update(link_view.data_fields(found, 'Mercury payload'))
    return e


intervals = link_view.intervals('Mercury')


def replay(audio, bw, calls, out, progress=print, tx=(), decode_tx=False, submitted_audio=None):
    audio, keyed = link_view.heard_audio(audio, list(submitted_audio(len(audio))) if submitted_audio else [])
    ear = LinkEar(calls)
    ear.feed(audio, [(round(a * RATE), round(b * RATE)) for a, b in keyed])
    events = []
    for heard in ear.heard:
        e = event(heard, ear)
        if heard.sender == 0:
            link_view.ours(e, 'Mercury')
        events.append(e)
    progress(f'  Mercury: {len(events)} transmissions', flush=True)
    return events
