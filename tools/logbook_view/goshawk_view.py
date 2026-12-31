# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The bursts of a Data2G link in a recording: their sender, their signal and what they carried."""
from dataclasses import dataclass, field

import link_view
from hfmodem.goshawk.codec import unpack as bits_of
from hfmodem.goshawk.framing import FRONT_SAMPLES
from hfmodem.goshawk.messages import CALL_MASK, Call, mask, read_control, unpack
from hfmodem.goshawk.modes import MODES, WIDTHS
from hfmodem.goshawk.station_runtime import Receiver
from hfmodem.goshawk.stream import Reader
from hfmodem.goshawk.transfer import Transfer
from link_view import POINTS, RATE, carried, confirmed, counted, runs

CHUNK = 1600


def signal(mode):
    return POINTS[mode.q] if mode.frames else f'{1 << mode.q} tones'


def describe(mode):
    return f'{mode.width} Hz · {signal(mode)} · rate {link_view.code_rate(mode.k, mode.n)}'


def data_parts(header):
    """The parts after the control part, which can hold a short text itself."""
    count = header.count - bool(header.mode.frames)
    return counted(count, 'data part') if count else ''


@dataclass
class Part:
    """One coded block of a burst: its place in the sender's sequence, and whether it was read."""
    seq: int
    read: bool
    new: bool
    combined: bool = False
    #: Where its bytes lie in the sender's stream, once every block before it was read.
    span: tuple | None = None


@dataclass
class Heard:
    start: float
    header: object
    snr: float
    offset: float
    step: str = 'control'
    sender: int | None = None
    control: object = None
    #: Which contact between the two stations it belongs to; -1 before the first.
    link: int = -1
    parts: list = field(default_factory=list)
    #: How many of the other station's bytes this burst confirms.
    received: int | None = None
    text: str = ''

    @property
    def seconds(self):
        return self.header.samples / RATE

    @property
    def t0(self):
        return self.start / RATE

    @property
    def t1(self):
        return self.t0 + self.seconds


class Delivered(Reader):
    """The sender's stream, keeping where each block's bytes lie in it."""

    def __init__(self):
        super().__init__()
        self.fed, self.blocks, self.stream = [], [], b''

    def feed(self, data, compressed=False):
        out = super().feed(data, compressed)
        self.fed.append((data, compressed))
        self.blocks.append((len(self.stream), out))
        self.stream += out
        return out

    def before(self, count):
        """The same stream with only its first blocks."""
        shorter = Delivered()
        for data, compressed in self.fed[:count]:
            shorter.feed(data, compressed)
        return shorter


class Side(Transfer):
    """One station's bursts, received as the other station receives them."""

    def __init__(self, key, sender):
        super().__init__(key, 1 - sender, len(WIDTHS) - 1)
        self.reader, self.other = Delivered(), None
        #: What each of this station's bursts said it had: blocks in order, then the ones past a gap.
        self.said = {-1: (0, set())}
        self.parts, self.waiting = [], []
        #: What was heard of each block of the present cut, for a repeat that needs it.
        self.copies = {}

    def _ack(self, control):
        number = self.other.peer - (self.other.peer - control.acts) % 8
        return self.other.said.get(number, (0, set()))

    def _again(self, rx, i, seq, version):
        """Read a block that needs no delivery: by itself, then with its earlier copies."""
        mode, prior = self.copies.get(seq, (rx.header.mode, None))
        for earlier in (None, prior)[:1 + (prior is not None and mode == rx.header.mode)]:
            check = rx.read(i, version, earlier)[1]
            if any((check ^ mask(self.key, 1 - self.direction, seq, self.peer_epoch, flag)) % (1 << mode.check) == 0
                   for flag in (False, True)):
                return True, earlier is not None
        return False, False

    def _read(self, rx, i, seq, version, compressed, again=False):
        new = seq >= self.expect and seq not in self.held
        prior = seq in self.soft
        super()._read(rx, i, seq, version, compressed, again)
        read, combined = (seq in self.held, prior) if new else self._again(rx, i, seq, version)
        self.parts.append(Part(seq, read, new, read and combined))
        mode, earlier = self.copies.get(seq, (None, None))
        self.copies[seq] = rx.header.mode, rx.read(i, version, earlier if mode == rx.header.mode else None)[2]

    def _restart(self, control):
        """A sender that cuts its data anew starts from the block the other station asked for.

        The recording can hold more of the earlier cut than that station read.
        """
        start, epoch = control.ext.get(2, (0, self.peer_epoch))[:2]
        back = (self.expect - start) % 128
        if epoch != self.peer_epoch:
            self.copies = {}
        if epoch != self.peer_epoch and 0 < back < 64:
            self.expect -= back
            self.reader = self.reader.before(self.expect)
            self.waiting = []

    def hear(self, rx, control, first):
        self.parts = []
        self._restart(control)
        held = set(self.held)
        expect = self.expect
        self.receive(rx, control, first)
        listed = {p.seq for p in self.parts}
        arrived = {*range(expect, self.expect), *self.held} - held - listed
        self.parts += [Part(seq, True, True) for seq in sorted(arrived)]
        self.waiting += [p for p in self.parts if p.read]
        for part in self.waiting:
            if part.seq < self.expect:
                part.span = self.reader.blocks[part.seq]
        self.waiting = [p for p in self.waiting if p.span is None]
        near = self.other.expect
        confirms = near + (control.expect - near + 64) % 128 - 64
        ahead = {confirms + 1 + i for i, bit in enumerate(bits_of(control.ext.get(4, b''))) if bit}
        self.said[self.peer] = confirms, ahead
        return self.parts, sum(len(raw) for _, raw in self.other.reader.blocks[:confirms])


class LinkEar:
    """Follows one contact between two stations, whichever of them a burst comes from."""

    def __init__(self, calls):
        self.calls, self.call, self.sides = calls, None, None
        self.linked = False
        self.frames, self.links = [], []

    def feed(self, audio):
        receiver = Receiver()
        for at in range(0, len(audio), CHUNK):
            chunk = audio[at:at + CHUNK]
            for rx in receiver.feed(chunk, connected=self.linked):
                # The receiver still holds this burst, and drops what came before it.
                self.hear(rx, at + len(chunk) - receiver.length + receiver.start.at)

    def _open(self, call):
        if call == self.call:
            return
        self.call = call
        self.sides = Side(call.key, 0), Side(call.key, 1)
        self.sides[0].other, self.sides[1].other = self.sides[1], self.sides[0]
        self.links.append(self.sides)

    def hear(self, rx, start):
        heard = Heard(start, rx.header, rx.snr, rx.offset)
        if rx.header.call is not None:
            self._connect(rx, heard)
        else:
            self._turn(rx, heard) or self._public(rx, heard)
        if heard.step in ('answer', 'closed'):
            self.linked = heard.step == 'answer'
        heard.link = len(self.links) - 1
        self.frames.append(heard)

    def _connect(self, rx, heard):
        mode = rx.header.mode
        data, check, _ = rx.read(0, payload_bytes=20)
        if check != CALL_MASK % (1 << (mode.check if mode.frames else 24)):
            return
        try:
            call = Call.parse(data)
        except ValueError:
            return
        if (call.caller, call.called) == tuple(self.calls):
            self._open(call)
            heard.sender = 0
        heard.step = 'call'
        heard.text = f'{call.caller} calls {call.called}, up to {WIDTHS[call.limit]} Hz wide'

    def _turn(self, rx, heard):
        for sender, side in enumerate(self.sides or ()):
            got = read_control(rx, side.key, sender)
            if not got:
                continue
            control, first = got
            heard.sender, heard.control = sender, control
            if control.kind == 1:
                heard.step = {b'\x04': 'closing', b'\x05': 'closed'}.get(control.ext.get(10), 'control')
                heard.text = {'closing': 'asks to end the link', 'closed': 'agrees; the link is closed'}.get(heard.step, '')
                return True
            try:
                heard.parts, heard.received = side.hear(rx, control, first)
            except ValueError:
                heard.control = None
                return True
            heard.step = 'data' if heard.parts else 'poll' if control.kind == 2 else 'acknowledgement'
            return True
        return False

    def _public(self, rx, heard):
        got = read_control(rx, 0, 0)
        if not got or got[0].kind != 1:
            return
        ext = got[0].ext
        value = ext.get(10, b'')
        if self.call and value[1:3] == self.call.nonce.to_bytes(2, 'big'):
            heard.sender, heard.step = 1, 'answer' if value[0] == 2 else 'refusal'
            heard.text = f'accepts the call, up to {WIDTHS[value[3]]} Hz wide' if value[0] == 2 else 'refuses the call'
        elif 13 in ext or 16 in ext:
            try:
                call = unpack(int.from_bytes(ext.get(16, ext.get(13))[:8], 'big'), 64)
            except ValueError:
                return
            heard.step, heard.text = 'id', f'{call} identifies' if 16 in ext else f'{call} calls CQ'
            heard.sender = self.calls.index(call) if call in self.calls else None


def anatomy(heard):
    """The parts of a burst, from the geometry of its mode."""
    header, mode, data = heard.header, heard.header.mode, data_parts(heard.header)
    if mode.frames:
        preamble = 4064 if header.front else 4064 - FRONT_SAMPLES
        blocks = [(2720, 'Opening tones', '16 tones of 20 ms in an order that gives the bandwidth.')] if header.front else []
        blocks += [(preamble, 'Preamble', f'One 20 ms pattern on {mode.carriers} carriers, sent eight times.'),
                   (preamble + 192 * (12 if header.band == 500 else 5), 'Heading', 'Names the signal, the code rate and the number of parts.')]
        name = 'Body · control part' + (f' and {data}' if data else '')
        why = f'{mode.carriers} carriers, {mode.q} bits per carrier. The parts are spread over the whole body.'
    else:
        head = 4608 if mode.band == 'T32' else 12800
        blocks = [(head, 'Opening tones and heading', 'Tones that mark the burst and name its signal, code rate and number of parts.')]
        name = 'Control part' + (f' and {data}' if data else '')
        why = f'{1 << mode.q} tones of {1000 * mode.symbol / RATE:.0f} ms, {mode.q} bits each.'
    out, at = [], 0
    for end, label, basis in [*blocks, (header.samples, name, why)]:
        out.append(dict(start_s=at / RATE, end_s=end / RATE, label=label, basis=basis))
        at = end
    return out


def requests(control):
    """What a station asks of the other one's next bursts."""
    wanted = control.wanted if control.wanted != 63 else int.from_bytes(control.ext.get(22, b'\xff'), 'big')
    asks = [f'data at {describe(MODES[wanted])}'] if wanted in MODES else []
    if answer := control.ext.get(11):
        asks += [f'answers at {describe(MODES[answer[0]])}'] if answer[0] in MODES else []
    return f'It asks for {" and ".join(asks)}.' if asks else ''


def event(heard, calls, sides):
    header, mode = heard.header, heard.header.mode
    size = data_parts(header)
    waveform = f'{describe(mode)}{" · " + size if size else ""} in {heard.seconds:.1f} s'
    names = dict(call='Call', answer='Call answered', refusal='Call refused', data='Data', acknowledgement='Acknowledgement',
                 poll='Poll', closing='Closing link', closed='Link closed', id='Station ID', control='Burst · not read')
    e = dict(id=f'data2g-{int(heard.start)}', t0=heard.t0, t1=heard.t1, kind=names[heard.step], protocol='Data2G',
             direction='observed', status='CRC pass', frame_type='observation', symbols=None, stage=signal(mode),
             modulation=signal(mode), waveform=waveform, snr_db=round(float(heard.snr), 1),
             offset_hz=round(float(heard.offset), 2), origin='Data2G audio receiver', summary=heard.text, detail='',
             timing_precision='burst heading clock and length', anatomy=anatomy(heard))
    if mode.frames:
        e['carrier_count'] = mode.carriers
    burst = e['burst'] = dict(step=heard.step, width_hz=mode.width, mode=mode.rec)
    if heard.sender is not None:
        burst['sender'] = calls[heard.sender]
    if heard.step == 'control':
        e.update(status='session heading read; content CRC failed' if sides else 'header candidate',
                 summary='what it carried could not be read')
        return e
    if heard.received is None:
        return e
    own, other = (sides[n].reader.stream for n in (heard.sender, 1 - heard.sender))
    peer = calls[1 - heard.sender]
    received, total = heard.received, len(other)
    burst.update(received=received, total=total)
    has = confirmed(received, total, peer)
    e['detail'] = requests(heard.control)
    if heard.step != 'data':
        e['summary'] = (f'asks {peer} to answer · ' if heard.step == 'poll' else '') + has
        return e
    read = [p for p in heard.parts if p.read]
    found = runs({p.span for p in read if p.span})
    count = sum(len(raw) for _, raw in found)
    missed = len(heard.parts) - len(read)
    again = max(heard.control.resends, sum(not p.new for p in heard.parts))
    said = carried(own, found)
    if again:
        said.append('sent again' if again >= len(heard.parts) else f'{again} of {len(heard.parts)} parts sent again')
    e.update(kind=f'Data · {counted(count, "byte")}' if count else 'Data · not read' if not read else 'Data',
             summary=' · '.join(filter(None, [*said, has])),
             combined=any(p.combined for p in read))
    if e['combined']:
        e['status'] = 'CRC pass after combining copies'
    if missed:
        e['status'] = f'session heading read; CRC failed on {missed} of {counted(len(heard.parts), "part")}'
    if found:
        burst.update(start=found[0][0], end=found[-1][0] + len(found[-1][1]))
        e.update(link_view.data_fields(found, 'Data2G payload'))
    return e


intervals = link_view.intervals('Data2G')


def replay(audio, bw, calls, out, progress=print, tx=(), decode_tx=False, submitted_audio=None):
    audio, keyed = link_view.heard_audio(audio, list(submitted_audio(len(audio))) if submitted_audio else [])
    ear = LinkEar(calls)
    ear.feed(audio)
    events = []
    for heard in ear.frames:
        e = event(heard, calls, ear.links[heard.link] if heard.link >= 0 else None)
        if any(a - .01 <= heard.t0 < b for a, b in keyed):
            link_view.ours(e, 'Data2G')
        events.append(e)
    progress(f'  Data2G: {len(events)} bursts', flush=True)
    return events
