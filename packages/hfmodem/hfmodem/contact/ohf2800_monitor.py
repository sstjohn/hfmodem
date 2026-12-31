# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Read OHF 2800 bursts and the streams that can be followed from one side."""
import codecs
from collections import OrderedDict
from math import log10

from hfmodem.aplomado import frames as f, messages as m
from hfmodem.aplomado.air import Beacon
from hfmodem.aplomado.receiver import NARROW_CARRIERS, Receiver
from hfmodem.aplomado.streams import Incoming
from hfmodem.core.session_transcript import one_line
from hfmodem.monitor import FS
from hfmodem.monitor.transmissions import LEADER, rounded

KINDS = {f.CONNECT: 'CONNECT', f.REPLY: 'ANSWER', f.DATA: 'DATA', f.ACK: 'ACK',
         f.RESUME: 'RESUME', f.DATAGRAM: 'DATAGRAM', f.ID: 'ID', f.DISC: 'DISC',
         f.BUSY: 'BUSY', f.PARTS: 'PARTS', f.QSY: 'QSY', f.ANSWER: 'QSY REPLY'}
STREAMS = {m.CHAT: 'CHAT', m.FILE: 'FILE', m.MAIL: 'MAIL', m.CONTACT: 'CONTACT'}
STAGES = ('CQ', 'call', 'exchange', 'repeat', 'thanks', 'thanks and next', 'again please', 'frequency in use')


def _datagram(frame):
    body = m.message(frame)
    if isinstance(body, str):
        return body
    if frame.stream == m.CONTACT:
        stage = body.get('m')
        words = [STAGES[stage]] if type(stage) is int and stage in range(len(STAGES)) else []
        if isinstance(stage, str):
            words.append(stage)
        words.extend(str(body[k]) for k in ('u', 'r', 'x', 'n') if isinstance(body.get(k), (str, int)))
        if type(body.get('s')) in (int, float):
            words.append(f"{body['s']} dB")
        if isinstance(body.get('g'), str):
            words.append(body['g'])
        return ' '.join(words)


class _Mail:
    """Follow a single direction of Winlink or RadioPost without a mailbox."""
    def __init__(self):
        self.buf = bytearray()
        self.body = bytearray()
        self.mid = self.post = None
        self.raw = False

    def _radiopost(self, data):
        from hfmodem.radiopost import wire
        from hfmodem.radiopost.message import open_air
        self.post.feed(data)
        while raw := self.post.next():
            kind, part = wire.decode(raw)
            if kind != wire.Pdu.MSG:
                yield f'RadioPost {kind.name}'
                continue
            if not part.offset:
                self.mid = part.id
                self.body.clear()
            if part.id != self.mid or part.offset != len(self.body):
                continue
            self.body.extend(part.data)
            if len(self.body) > 1 << 20:
                raise ValueError('mail too large')
            if len(self.body) == part.total:
                msg = open_air(bytes(self.body))
                if msg.content_id == part.id:
                    yield f"{msg.sender} to {', '.join(msg.recipients)}  {msg.subject}  {msg.body}"

    def feed(self, data):
        if self.post:
            yield from self._radiopost(data)
            return
        self.buf.extend(data)
        b = self.buf
        while len(b) >= 2:
            if not self.raw:
                if b[0] <= 16 and len(b) < 5:
                    return
                if b[0] <= 16 and 0xa0 <= b[2] < 0xb8 and b[3] == 0:
                    from hfmodem.radiopost.wire import Frames
                    self.post = Frames()
                    yield from self._radiopost(b)
                    b.clear()
                    return
                if b[0] != 1:
                    end = b.find(b'\r')
                    if end < 0:
                        if len(b) > f.LIMIT:
                            raise ValueError('mail line too long')
                        return
                    line = b[:end].strip()
                    del b[:end+1]
                    if line.startswith((b'[', b'FC ', b'FS ', b'F>', b'FF', b'FQ', b';PM:')):
                        yield line.decode(errors='replace')
                    continue
            if b[0] == 4:
                from hfmodem.winlink import Message, decompress
                blob, check = self.body, b[1]
                del b[:2]
                self.body, self.raw = bytearray(), False
                if not (sum(blob) + check) % 256:
                    msg = Message.parse(decompress(bytes(blob)))
                    body = msg.body.decode(errors='replace')
                    yield f"{msg.sender} to {', '.join(msg.recipients)}  {msg.subject}  {body}"
                continue
            if b[0] not in (1, 2):
                raise ValueError('bad mail block')
            end = 2 + (b[1] or 256)
            if len(b) < end:
                return
            self.raw = True
            if b[0] == 1:
                self.body.clear()
            else:
                self.body.extend(b[2:end])
            del b[:end]
            if len(self.body) > 4 << 20:
                raise ValueError('mail too large')


class _Stream:
    def __init__(self):
        self.rx = Incoming()
        self.chat = codecs.getincrementaldecoder('utf8')('replace')
        self.mail = _Mail()

    def read(self, seq, part):
        text = []

        def deliver(stream, data, last):
            if stream == m.CHAT:
                text.append(self.chat.decode(data, last))
            elif stream == m.FILE and last:
                name, content = m.read_file(bytes(self.rx.file))
                text.append(f'{name}, {len(content)} bytes, verified')
                self.rx.file.clear()
            elif stream == m.MAIL:
                text.extend(self.mail.feed(data))

        if self.rx.sequence is None and part.stream == m.CHAT:
            self.rx.offset = part.offset
        self.rx.take(seq, part, deliver)
        return ''.join(text) if part.stream == m.CHAT else '\n'.join(text)


class Monitor:
    def __init__(self):
        self.rx = Receiver(FS, narrow=NARROW_CARRIERS, monitor=True)
        self.streams = OrderedDict()

    def _part(self, frame, part):
        key = frame.session, frame.src, frame.dst, part.stream
        if key not in self.streams:
            if len(self.streams) >= 32:
                self.streams.popitem(last=False)
            self.streams[key] = _Stream()
        self.streams.move_to_end(key)
        try:
            return self.streams[key].read(frame.sequence, part)
        except ValueError:
            self.streams[key].mail = _Mail()
            return ''

    def _frame(self, frame, sent):
        detail = sent['detail']
        kind = KINDS[frame.kind]
        sent.update(frame_type=frame.kind, target=frame.dst)
        detail.update(stream=frame.stream, flags=frame.flags)
        if frame.kind != f.DATAGRAM:
            sent['session'] = frame.session
        if frame.kind in (f.CONNECT, f.DISC):
            for key in list(self.streams):
                session, src, dst, _ = key
                if session == frame.session and {src, dst} == {frame.src, frame.dst}:
                    del self.streams[key]
        if frame.kind == f.CONNECT:
            sent['caller'] = frame.src
        if frame.kind == f.REPLY:
            sent.update(caller=frame.dst, target=frame.src)
        if frame.kind in (f.DATA, f.PARTS):
            parts = frame.body if frame.kind == f.PARTS else (frame.body,)
            good = [p for p in parts if p is not None]
            detail['parts'] = [dict(stream=p.stream, flags=p.flags, offset=p.offset, data_hex=p.data.hex())
                               if p is not None else None for p in parts]
            if sent['check']:
                sent['payload_hex'] = b''.join(p.data for p in good).hex()
            names = dict.fromkeys(STREAMS.get(p.stream, f'stream {p.stream}') for p in good)
            text = []
            previous = None
            for part in good:
                message = self._part(frame, part)
                if message:
                    if previous is not None and previous != part.stream:
                        text.append('\n')
                    text.append(message)
                    previous = part.stream
            if names:
                kind = '+'.join(names)
            size = f'{len(good)}/{len(parts)} parts' if len(parts) > 1 else f'{len(parts[0].data)} bytes'
            return kind, ''.join(text), size
        if frame.kind == f.DATAGRAM:
            sent['payload_hex'] = frame.body.hex()
            kind = 'CQ' if frame.stream == 0 and frame.dst == 'CQ' else STREAMS.get(frame.stream, kind)
            try:
                return kind, _datagram(frame), ''
            except ValueError:
                return kind, None, ''
        if frame.kind in (f.ID, f.DISC):
            return kind, frame.body.get('id'), ''
        if frame.kind == f.ACK:
            return kind, None, f'#{frame.body.sequence}' if frame.body.ok else f'repeat #{frame.body.sequence}'
        return kind, None, ''

    def record(self, h):
        head = h.header
        detail = dict(width_hz=500 if h.narrow else 2800, tone_hz=rounded(h.hz), evm_db=rounded(h.evm_db))
        sent = dict(start_is=LEADER, end_sample=h.end, check=h.payload is not None, snr_db=h.snr_db, detail=detail)
        text = None
        if head is None:
            session = int.from_bytes(h.payload[1:3])
            try:
                ack = f.read_short(h.payload, session)
            except ValueError:
                return None
            sent['session'] = session
            detail.update(gear='robust' if h.payload[0] & 4 else 'fast', sequence=ack.sequence)
            kind, note = 'SHORT ACK', f'#{ack.sequence}' if ack.ok else f'repeat #{ack.sequence}'
        elif isinstance(head, Beacon):
            detail.update(count=head.count, flags=head.flags, dbm=head.dbm, grid=head.grid)
            kind, note = 'BEACON', f'{head.grid} {head.dbm} dBm'.strip()
        else:
            detail.update(gear=head.gear, sequence=head.sequence, rv=head.rv, length=head.length)
            raw = h.payload if sent['check'] else h.damaged
            try:
                frame = f.decode(raw or b'', damaged=not sent['check'])
                if frame.src != head.call or frame.sequence != head.sequence:
                    raise ValueError('frame does not match header')
                if frame.kind == f.PARTS and not any(frame.body):
                    raise ValueError('no checked parts')
                kind, text, note = self._frame(frame, sent)
                note = f'to {frame.dst} {note}'.strip()
            except ValueError:
                kind, note = 'HEADER', ''
                sent['check'] = False
        gear = detail.get('gear') or f"{detail['width_hz']} Hz"
        signal = f'{gear}  {h.snr_db:+.1f} dB SNR'
        words = [kind, note, signal]
        if not sent['check']:
            words.append('heard, not read')
        if isinstance(text, str) and text:
            sent['text'] = text
        else:
            text = None
        return dict(t=max(0, h.start)/FS, modem='ohf2800', protocol='OHF 2800', kind=kind,
                    station=head.call if head else '', role='sender' if head else '',
                    grade='confirmed' if sent['check'] else 'tentative',
                    centre_hz=h.hz, offset_hz=h.hz-1500, detail='  '.join(filter(None, words)), sent=sent,
                    text=' / '.join(map(one_line, text.splitlines())) if text else None,
                    monitor=dict(duration=(h.end-h.start)/FS, snr_db=h.snr_db, **detail))

    def push(self, x):
        return [row for h in self.rx.feed(x) if (row := self.record(h))]

    def flush(self):
        rows = [self.record(h) for h in self.rx.finish()]
        for row in rows:
            row['sent']['end_sample'] = None
        return rows


def spot(d, dial):
    from hfmodem.station.pskreporter import Spot
    if dial is None or d.grade != 'confirmed' or not d.station:
        return None
    meta = d.monitor
    # The receiver measures S/N in the symbol bandwidth.
    baud = 400 if meta['width_hz'] == 500 else 2400
    try:
        return Spot(d.station.partition('-')[0], round(dial + d.centre_hz), round(d.wall),
                    'decode', 'OHF2800', meta.get('grid', ''), meta['snr_db'] + 10*log10(baud/2500))
    except ValueError:
        return None
