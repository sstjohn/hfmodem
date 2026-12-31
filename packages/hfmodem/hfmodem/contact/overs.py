# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A contact from its modem's log, one line per transmission and per reception.

    →  what we sent        ==  the link changed
    ←  what we heard       !!  something is wrong

PACTOR names its signals before saying what they do. ARDOP describes data by
bandwidth and size. Text is quoted. Part of a compressed message is given by the
message's name.

`Overs.feed` takes a line of the log and returns the screen's lines for it, or None
when the line says nothing about a transmission. A PACTOR-4 link has a reader of its
own in `tools/consolelib/view.py`, which takes its words from here.
"""
import json
import re
import textwrap
import time

from ..core.identification import parse_id_label
from ..core.progress import ACK, Receipts
from ..core.spelling import count
from . import air

#: Copies of the same routine traffic that are shown again, with their count.
LADDER = frozenset((5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000))
QUOTED = 72

PACTOR_TX = re.compile(r'^\s*TX\[\d+\] (?!P4 )(.+?)\s+\([\d.]+s\)\s+--')
PACTOR_RX = re.compile(r'^\s*(?:HOLD )?RX\s+(?:(?P<at>\d+\.\d+)\s+(?P<kind>\w+)\s+|\((?P<how>[^)]*)\)\s+)(?P<said>.*)$')
PACTOR_DATA = re.compile(r'(?:P[123] )?(?P<form>SL\d(?:-\w+)?|P1|CHANGEOVER|BREAK-IN)? ?(?P<name>DATA|CHANGEOVER|BREAK-IN)?'
                         r'.*?(?P<size>\d+)B')
PACTOR_BYTES = re.compile(r"b(?P<q>['\"])(?P<text>.*?)(?P=q)(?: sense=-1)?\s*\[CRC-VALID")
PACTOR_CS = re.compile(r'\[traffic\] RX P3 (CS\d) (\S+)')
PACTOR_SENT = re.compile(r'\[traffic\] TX (?:P\d )?payload \d+B hex=([0-9a-f]*)')
PACTOR_QUIET = re.compile(r'^\s*(?:HOLD \d+ RX \(quiet\)|RX \(nothing decoded\)|RX codeword .* DISCARDED)')
PACTOR_CLOSE = re.compile(r'burst\(s\) of control-signal length|not attributed')
ARDOP = re.compile(r'(?:INFO )(TX|RX) (?!funnel)(\S+(?: (?!\w+=)[a-z]\S*)?)(.*)$')
ARDOP_BYTES = re.compile(r'INFO payload (\d+) bytes at (\d+)'
                         r'(?: repeated=(\d+) new=(\d+):(\d+) try=(\d+)(?: again=(\d+))?)?')
ARDOP_WIDTH = re.compile(r'(?:CONNECTED \S+ @ |SESSION BW = |ARDOP Burst at )(\d+) Hz', re.I)
BURST_SENT = re.compile(r' ([\d.]+)s form=(\w+)/(\d+)(?: try=(\d+)/(\d+))?')
ARDOP_CALL = re.compile(r'ConReq(\d+)([MF])')
BURST_PARTS = re.compile(r'(?:^Burst\.|\+)(\d+)x(\d+)$')
#: The formats that carry a heading and no data, and what this one says.
BURST_HEADING = re.compile(r'RX Burst\.(?:16|17|18|20|21|22|23|38)x\d+(?:.* says=(\w+))?')
VARA_TX = re.compile(r'^\s*tx (.+)$')
#: How an over came in, said before the line that numbers it.
VARA_GRADE = re.compile(r"^\s*rx (?:\S+'s over at level (?P<level>\d+)|BW\d+ burst: .* at (?P<narrow>level \d+), .* a DATA over|"
                        r"wideband frame: (?P<columns>\d+/\d+) reference columns(?: at record (?P<record>\d+))?, .* a DATA over)")
#: Answers to a call that do not accept it, and our own signal come back.
VARA_ANSWERS = (
    (re.compile(r'^\s*rx (\S+) heard a connect-request addressed to it and could not read it'), r'\1 could not read our call'),
    (re.compile(r'^\s*rx (\S+) answered(?:,| with) .*?frame (\d+)'), r'\1 answered with frame \2, and not with an acceptance'))
VARA_OURS = re.compile(r'^\s*rx (?:wideband over: .*|[\d.]+ s burst at BW500 carries) a body we keyed')
VARA_RX = re.compile(r'^\s*rx (.+)$')
RPR = re.compile(r'^\s*rpr (tx|rx) (\S+)(?: (.*))?$')
STATION = re.compile(r'^\s*(?:mercury|data2g|aether|ion|ohf2800|modem73|sabir) (tx|rx|link|warn) (.+)$')
STREAM = re.compile(r'^\s*mail stream: (in|out) (\d+)\+(\d+) (hex|message)=(.*)$')
ARRIVING = re.compile(r'^\s*mail received: (\d+) (\d+) of (\d+)(?: bytes)?$')
PROGRESS = re.compile(r'^\s*progress: (.*)$')
RECEIVING = re.compile(r'mail: receiving \[(.*)\]$')
TITLE = re.compile(rb'\x01(?:\x1c.|[^\x1c])([ -~]{1,80})\x00\d+\x00', re.S)

#: What a PACTOR control word does, by the name the modem gives it.
WORDS = {'ACK': 0, 'REQ': 1, 'REPEAT': 1, 'REPEAT/await': 1, 'BREAK-IN': 2, 'SPEED-UP': 3, 'NAK': 4, 'CYCLE-TOG': 5}
#: A word that changes the pace, said in full.
PACE = {'SPEED-UP': 'asks for faster', 'CYCLE-TOG': 'asks for the other cycle length', 'CYC': 'asks for the other cycle length'}
#: Lines that change the link, as `== ...`.
LINK = (
    (re.compile(r'link upgraded to (PACTOR-\d)'), r'\1'),
    (re.compile(r'link falls back to (.+?)(?: \(.*)?$'), r'back to \1'),
    (re.compile(r'\[grid\] GRID REVERSED -> IRS'), 'they send'),
    (re.compile(r'\[grid\] GRID REVERSED -> ISS'), 'we send'),
    (re.compile(r'\[grid\] cycle length -> LONG'), 'long cycles, 3.75 s'),
    (re.compile(r'\[grid\] cycle length -> short'), 'short cycles, 1.25 s'),
    (re.compile(r'turn released to (\S+)'), 'they send'),
    (re.compile(r"'s control burst handed the channel over"), 'we send'),
    (re.compile(r'^\s*\[ISS\]$'), 'we send'), (re.compile(r'^\s*\[IRS\]$'), 'they send'),
    (re.compile(r'^\*\* CONNECTED to (\S+)'), r'connected to \1'),
    (re.compile(r'^\s+CONNECTED (\S+) @ (\d+ Hz)'), r'connected to \1, \2'),
    (re.compile(r'^\s*(ARDOP Burst at \d+ Hz)$'), r'\1'),
    (re.compile(r'^\s+CONNECTED (\S+)$'), r'connected to \1'),
    (re.compile(r'^\s+link down$'), 'link down'),
)


def readable(data):
    """Bytes as text on one line, less the idles that fill a packet."""
    return ''.join('␍' if b == 13 else '␊' if b == 10 else chr(b) if 32 <= b < 127 else f'\\x{b:02x}'
                   for b in data.rstrip(b'\x1e'))


def is_text(data):
    data = data.rstrip(b'\x1e')
    return sum(32 <= b < 127 or b in b'\r\n\t\x1a' for b in data) >= .9 * len(data)


def quoted(data):
    said = readable(data)
    return f'"{said if len(said) <= QUOTED else said[:QUOTED - 1] + "…"}"' if said else ''


def whole(data, split=False):
    """Text too long to quote, as lines of its own; with `split`, any text of several lines."""
    if not is_text(data):
        return []
    lines = list(filter(None, map(readable, data.splitlines())))
    if len(readable(data)) <= QUOTED and not (split and len(lines) > 1):
        return []
    return [f'{" " * 11}{line}\n' for line in lines]


def burst_form(number, width):
    """A Burst format's modulation and code rate, where the width is known."""
    from hfmodem.besra.burst.formats import format_at
    if number == 'spread':
        return 'short spread QPSK'
    try:
        form = format_at(int(number), int(width or 0))
    except ValueError:
        return ''
    carrier = f'{form.tones} tones' if form.tone else {2: 'QPSK'}.get(form.bits, f'{1 << form.bits}QAM')
    return f'{carrier} {form.k / (form.n * form.repeat):.2f}'


def word(last, name):
    """What a PACTOR-4 word asks of the sender, `last` being the word before it."""
    from hfmodem.shrike.p4turn import sender_reaction
    if last == 'T27' and name in ('X27', 'V27'):
        return 'answer'
    return air.P4_WORDS[sender_reaction(last, name)]


def wrapped(line):
    lines = []
    while len(line) > 80:
        at = line.rfind(', ', 11, 81)
        if at < 0:
            break
        lines.append(line[:at+1] + '\n')
        line = ' ' * 11 + line[at+2:]
    return lines + [part + '\n' for part in textwrap.wrap(line, width=80, subsequent_indent=' ' * 11)]


class Mail:
    """Which part of the mail a stretch of the link's bytes is."""

    def __init__(self):
        self.receipts = Receipts()
        self.incoming = None
        self.out = []           # (first, last, text or None, title)
        self.titles = {'in': '', 'out': '', 'out_first': ''}
        self.tail = {'in': b'', 'out': b''}
        self.at = self.size = 0
        self.settled = True

    def stream(self, way, first, size, kind, value):
        if way == 'in':
            return bytes.fromhex(value)
        title = json.loads(value) if kind == 'message' else ''
        self.titles['out_first'] = self.titles['out_first'] or title
        self.out.append((first, first + size, bytes.fromhex(value) if kind == 'hex' else None, title))

    def carried(self, data, way):
        """What `data` holds: its text, or the message it is part of."""
        self.tail[way] = (self.tail[way] + data)[-160:]     # a title may run over two packets
        if found := TITLE.findall(self.tail[way]):
            self.titles[way] = found[-1].decode('ascii')
        if not data.rstrip(b'\x1e'):
            return ''
        if is_text(data):
            return f'"{readable(data)}"' if way == 'in' else quoted(data)
        title = self.titles[way] or (self.titles['out_first'] if way == 'out' else '')
        return f'part of "{title}"' if title else 'part of a message'

    def receipt(self, way, line):
        if match := ACK.search(line):
            return self.count(way, int(match[1]), int(match[2] or 0), int(match[3]) if match[3] else None)
        return ''

    def count(self, way, position, held=0, wire=None):
        message = None
        if way == 'rx':
            for first, last, data, title in self.out:
                if data is None and (first < position <= last or held and first == position):
                    message = position - first, last - first
                    break
        elif self.incoming:
            at, done, size = self.incoming
            if at == position:
                message = done, size
        return self.receipts.note(way, position, held, message=message, wire=wire)

    def acknowledged(self):
        self.settled = True

    def sending(self, size, position=None):
        """What `size` bytes of our stream hold, from `position` or after the last acknowledged."""
        if position is not None:
            self.at = position
        elif self.settled:
            self.at += self.size
        self.size, self.settled = size, False
        first, last, parts = self.at, self.at + size, []
        for start, end, text, title in self.out:
            low, high = max(first, start), min(last, end)
            if low < high:
                parts.append(quoted(text[low - start:high - start]) if text is not None else
                             f'"{title}" to {high - start} of {end - start}')
        return ', '.join(parts)


class Overs:
    def __init__(self, clock=time.time):
        self.clock = clock
        self.mail = Mail()
        self.runs = {}
        self.forget()
        self.burst_width = self.burst_parts = None
        self.burst_unanswered = False
        self.burst_read = None              # what our next Burst answer says of data not read whole
        self.quiet = False                  # nothing heard, until our answer shows that something was
        self.read = self.read_before = False    # whether this cycle, and the one before our last key, was read
        self.turned = None
        self.keyed_at = 0.
        self.last = {}
        self.state = None

    def forget(self):
        """Drop what waits for the rest of its facts, and keep the link and its mail."""
        self.frame_at = None
        self.tx = self.rx = None            # a line that waits for the rest of its facts
        self.level = self.bytes = self.recut = None
        self.got = None                     # data heard, until its text is delivered
        self.heading = None                 # a Burst answer, until the data joined to it is read
        self.pending_word = None
        self.takes = None                   # a changeover heard as a word, until its packet is read
        self.early = b''                    # text delivered before its data was named
        self.behind = []

    # -- lines ---------------------------------------------------------------------

    def _line(self, arrow, text, at=None, *, routine=False, form=''):
        if arrow in '→←':
            key = arrow + re.sub(r'\d+', '#', text) + form
            text += form and f', {form}'
            if not routine:
                self.runs.clear()
            else:
                n = self.runs[key] = self.runs.get(key, 0) + 1
                if n > 1 and n not in LADDER:
                    return []
                text += f' ×{n}' if n > 1 else ''
        stamp = (at if isinstance(at, str) else f'{at:8.2f}' if at is not None else
                 ' ' * 8 if arrow in '=!' or self.pactor else self._now())
        line = f'{stamp} {arrow * 2 if arrow in "=!" else arrow} {text}'
        if len(line) > 80 and re.search(r'\d+ (?:link )?bytes, \d+ (?:so far|of |in order)', text):
            return wrapped(line)
        return [line + '\n']

    pactor = False

    def link(self, text):
        if text in ('we send', 'they send') and text in (self.state, self.turned):
            self.state, self.turned = text, None
            return []
        first = self.state is None
        if text in ('we send', 'they send'):
            self.state = text
            if first and text == 'we send':     # the caller's turn, before there is a link
                return []
        return self._line('=', text)

    def flush(self):
        """What waited for more, as it stands."""
        out = []
        if self.heading is not None:
            (said, at), self.heading = self.heading, None
            out += self._line('←', said, at, routine=said in ('idle', 'acknowledged', 'asks for a repeat', 'control'))
        if self.takes is not None:
            takes, self.takes = self.takes, None
            out += self._line('←', *takes)
        if self.tx is not None:
            tx, self.tx = self.tx, None
            text, self_data = tx['text'], tx.get('data')
            if self_data:
                text += ' ' + self.mail.carried(self_data, 'out')
            out += self._line('→', text.rstrip(), tx.get('at'), routine=tx['routine'])
        if self.rx is not None:
            rx, self.rx = self.rx, None
            out += self._line('←', rx['text'], rx['at'], routine=False)
        if self.got is not None:
            out += self._got(b'')
        return out

    def _wrapped(self, arrow, text, at=None):
        return [part for line in self._line(arrow, text, at) for part in wrapped(line.rstrip())]

    def _got(self, data):
        (at, text, grade, separator), behind, self.got, self.behind = self.got, self.behind, None, []
        text += (f'{separator}{len(data)} bytes' if data and separator is not None else '') + (f', {grade}' if grade else '')
        held, lines = self.mail.carried(data, 'in') if data else '', whole(data, split=separator is None)
        return self._line('←', text if lines else f'{text} {held}'.rstrip(), at) + lines + [
            line for reply in behind for line in reply()]

    def _heard_data(self, text, grade='', *, separator=' '):
        """Data that was read; its line waits for the bytes the modem delivers."""
        self.got = self._now(), text, grade, separator
        early, self.early = self.early, b''
        return self._got(early) if early else []

    def _now(self):
        return air.clock_text(self.clock())

    # -- the log -------------------------------------------------------------------

    def feed(self, line):
        line = line.rstrip('\r\n')
        if m := ARRIVING.match(line):
            self.mail.incoming = tuple(map(int, m.groups()))
            return []
        if m := STREAM.match(line):
            data = self.mail.stream(m[1], int(m[2]), int(m[3]), m[4], m[5])
            if data and not self.pactor:
                if self.burst_read == 'asks for a repeat':
                    self.burst_read = None      # two copies made a whole one
                if self.got is not None:
                    return self._got(data)
                self.early += data
            return []
        if m := RECEIVING.search(line):
            self.mail.titles['in'] = m[1]
            return []
        if m := ARDOP_WIDTH.search(line):
            self.burst_width = m[1]
        elif line.strip() == 'link down':
            self.burst_width = self.burst_parts = None
        for pattern, text in LINK:
            if m := pattern.search(line):
                said = self.link(m.expand(text))
                return self.flush() + said if said else []
        if m := STATION.match(line):
            shown = self.flush()
            note = self.mail.receipt(m[1], m[2])
            body = words = ACK.sub('', m[2])
            if note:
                head, _, rest = words.partition(', ')
                words = head + note + (', ' + rest if rest else '')
            if m[1] == 'rx' and re.search(r'\b\d+ bytes?(?: delivered)?(?=[,:]|$)', body):
                return shown + self._heard_data(words, separator=None)
            arrow = dict(tx='→', rx='←', link='=', warn='!')[m[1]]
            return shown + (self._wrapped(arrow, words) if note else self._line(arrow, words))
        for read in (self._pactor, self._ardop, self._vara, self._rpr):
            if (shown := read(line)) is not None:
                return shown
        return None

    # -- PACTOR-1 to 3 ---------------------------------------------------------------

    def _pactor(self, line):
        if m := PACTOR_TX.match(line):
            self.pactor = True
            shown = self.flush()
            self.tx = self._pactor_sent(m[1])
            if ACK.search(line) and self.last.get('data_in') and 'CS' in m[1]:
                self.tx['text'] += self.mail.receipt('tx', line)
                self.tx['routine'] = False
            if self.quiet and not re.search('acknowledged|faster|cycle length', self.tx['text']):
                shown += self._line('←', 'nothing heard', routine=True)
            self.quiet = False
            self.read_before, self.read = self.read, False
            return shown
        if line.startswith('tx_event ') and self.tx is not None:
            event = json.loads(line[len('tx_event '):])
            if event.get('audio_start_sample') is not None:
                self.tx['at'] = self.keyed_at = event['audio_start_sample'] / event['sample_rate']
            return self.flush() if self.tx['whole'] else []
        if m := PACTOR_SENT.search(line):
            if self.tx is not None:
                self.tx['data'] = bytes.fromhex(m[1])
            return self.flush()
        if m := re.search(r'\[p3\] frame @ (\d+)', line):
            self.frame_at = int(m[1]) / 48000
            return []
        if '[ack] peer ack=' in line and self.pending_word:
            text, at = self.pending_word
            self.pending_word = None
            return self._line('←', text + self.mail.receipt('rx', line), at)
        if m := PACTOR_CS.search(line):
            if self.pending_word:
                self.pending_word = f'{m[1]} {self._word(m[2])}', self.pending_word[1]
                return []
            if self.rx is None:
                return []
            text = f'{m[1]} {self._word(m[2])}'
            rx, self.rx = self.rx, None
            return self._control(text, rx['at'])
        if PACTOR_QUIET.match(line):
            self.pactor = True
            shown = self.flush()
            if PACTOR_CLOSE.search(line):
                return shown + self._line('←', 'heard something, not read', routine=True)
            self.quiet = not self.read
            return shown
        if m := PACTOR_RX.match(line):
            self.pactor = True
            waiting, self.takes = self.takes, None
            before, shown = self.flush(), self._pactor_heard(m)
            if waiting is not None and not (shown and 'takes the turn' in shown[0]):
                shown = self._line('←', *waiting) + shown
            return before + shown
        return None

    @staticmethod
    def _word(name):
        if name in PACE:
            return PACE[name]
        number = WORDS.get(name)
        return air.PACTOR_WORDS[number] if number is not None else name.lower()

    def _control(self, text, at):
        """A control word; one that takes the turn waits for the packet behind it."""
        self.read, self.quiet = True, False
        if text.endswith('takes the turn'):
            self.takes, self.turned = (text, at), 'they send'
            return []
        return self._line('←', text, at, routine=True)

    def _pactor_sent(self, label):
        tx = dict(text=label, routine=False, whole=True)
        if m := re.match(r'connect->(\S+)', label):
            tx.update(text=f'call {m[1]}', routine=True)
        elif ident := parse_id_label(re.sub(r'  TX [+-][\d.]+ Hz$', '', label)):
            call, unproto = ident
            tx['text'] = f'PACTOR unproto ID {call}' if unproto else f'station ID {call}'
        elif m := re.match(r'(?:P([12]) )?(CS\d)(?: (\S+))?', label):
            if m[1] == '1':
                # The same word again with nothing read since asks for the packet again.
                again = self.last.get('cs') == m[2]
                what = air.PACTOR_WORDS[2] if m[2] == 'CS3' else air.PACTOR_WORDS[int(again)]
                self.last['cs'] = m[2]
            else:
                what = self._word(m[3] or 'ACK')
            tx.update(text=f'{m[2]} {what}', routine=True)
        elif m := re.match(r'(P1|SL\d|P2 \S+)( LONG)? pkt(?:#(\d+) \d+Bd)? (\d+)B(.*)', label):
            form, long, count, size, rest = m.groups()
            status = re.search(r'status=0x([0-9a-f]{2})', rest)
            closing = 'QRT' in rest.split() or status and int(status[1], 16) & 0x80
            what = 'disconnect' if closing else f'data {size} bytes' if int(size) else 'idle'
            key = form, count or (status and status[1]), size
            copy = self.last['copy'] = self.last.get('copy', 1) + 1 if self.last.get('sent') == key else 1
            self.last['sent'] = key
            tx.update(text=form + (' long ' if long else ' ') + what + (', gives the turn' if ' BK' in rest else '')
                      + (f', try {copy}' if copy > 1 and int(size) else ''),
                      routine=not int(size) and not closing, whole=not int(size))
        elif m := re.match(r'SL(\d) ENTRY', label):
            tx.update(text=f'SL{m[1]} opens PACTOR-3', routine=True)
        elif m := re.match(r'P2 ROBUST (\w+)', label):
            tx.update(text='P2 robust call' if m[1] == 'OPENING' else 'P2 robust link setup', routine=True)
        elif m := re.match(r'P(\d) BREAK-IN .*?(\d+)B\b', label):
            size = int(m[2])
            tx.update(text=f'P{m[1]} {air.PACTOR_WORDS[2]}' + (f', {size} bytes' if size else ''), whole=not size)
            self.turned = 'we send'
        elif label.startswith('P3 TERMINAL'):
            tx['text'] = 'P3 closing marker'
        return tx

    def _pactor_heard(self, m):
        said, at = m['said'], float(m['at']) if m['at'] else None
        if m['kind'] == 'cs':
            name = re.match(r'(CS\d)/(\S+)|(\S+)', said)
            counting = said.endswith(' counting')
            if name[1]:
                same = self.last.get('heard') == name[1]
                self.last['heard'] = name[1]
                number = int(name[1][2]) - 1
                what = (air.PACTOR_WORDS[int(same)] if number < 2 else air.PACTOR_WORDS[number])
                if counting:
                    self.pending_word = f'{name[1]} {what}', at
                    return []
                return self._control(f'{name[1]} {what}', at)
            if counting:
                self.pending_word = self._word(name[3]), at
                return []
            self.rx = dict(text=self._word(name[3]), at=at)
            return []
        if m['kind'] == 'unassigned':
            code = said.split('/')[0]
            meaning = {'0x59A': 'offers PACTOR-3', '0x6A9': 'offers PACTOR-2'}.get(code, 'unknown word')
            return self._line('←', f'{code} {meaning}', at, routine=True)
        if m['kind'] == 'robust':
            return self._line('←', 'P2 robust answer', at, routine=True)
        found = PACTOR_BYTES.search(said)
        if not found:
            if m['kind'] in ('fsk', 'detect', 'p1reply'):
                if self.read_before if at is not None and at < self.keyed_at else self.read:
                    return []       # the burst just read, seen again as a shape
                return self._line('←', 'heard something, not read', at, routine=True)
            return self._line('←', said, at) if 'CRC-FAILED' in said else []
        self.read, self.quiet = True, False
        if at is None:
            at = self.frame_at
        self.frame_at = None
        data = found['text'].encode('latin-1', 'replace').decode('unicode_escape').encode('latin-1', 'replace')
        head = said[:found.start()]
        form = re.search(r'SL\d(?:-\w+)?', head)
        form = form[0] if form else re.match(r'P\d', head)[0] if re.match(r'P\d', head) else 'P3'
        status = re.search(r'status=0x([0-9a-f]{2})', head)
        status = int(status[1], 16) if status else 0
        again = (form, status & 3, data) == self.last.get('packet')
        if not again:
            self.last.pop('cs', None)
        self.last['packet'] = form, status & 3, data
        self.last['data_in'] = bool(data)
        takes = 'CHANGEOVER ' in head.split('status')[0] or 'BREAK-IN' in head
        gives = re.search(r'(CHANGEOVER| BK)\)', head)
        what = [w for w in (air.PACTOR_WORDS[2] if takes else '', 'disconnect' if status & 0x80 else '',
                            f'data {len(data)} bytes' if data else '' if takes or status & 0x80 else 'idle',
                            'gives the turn' if gives else '', 'sent again' if again and data else '') if w]
        text = self.mail.carried(data, 'in') if data and not again else ''
        lines = whole(data) if text else []
        return self._line('←', f'{form} {", ".join(what)} {"" if lines else text}'.rstrip(), at,
                          routine=not data and not takes or again) + lines

    # -- ARDOP and ARDOP Burst ---------------------------------------------------------

    def _ardop(self, line):
        if m := ARDOP_BYTES.search(line):
            self.recut = re.search(r' recut=(smaller|larger) missed=(\d+)', line)
            self.bytes = tuple(map(int, (*m.groups("0")[:6], m[7] or m[3] or 0)))
            return []
        m = ARDOP.search(line)
        if not m:
            return None
        way, code, rest = m.groups()
        parts = BURST_PARTS.search(code)
        width = re.match(r'^(\d+[A-Z]+)\.(\d+)\.(\d+)', code)
        if parts or width:
            hz = self.burst_width if parts else width[2]
            form = ', '.join(filter(None, (count(int(parts[2]), 'part'), burst_form(parts[1], hz)))) if parts else f'{width[1]} {width[3]} baud'
            what = f'data, {form}' if parts else f'data {form}'
            what += f', {hz} Hz' if hz else ''
        elif code.startswith('ID-'):
            what = 'station ID'
        else:
            what = air.name(air.ARDOP, code) or 'control'
        if way == 'TX' and self.got is not None and code.startswith('DATAACK') and ACK.search(rest):
            at = self._now()
            self.behind.append(lambda: self._line('→', what + self.mail.receipt('tx', rest), at))
            return []
        note = self.mail.receipt(way.lower(), rest) if not BURST_HEADING.search(line) else ''
        if way == 'TX':
            size, self.bytes = self.bytes, None
            answer = ''
            if code.startswith('Burst.') and ' answer' in code:
                answer, self.burst_read = (self.burst_read or 'acknowledged') + note, None
            if parts:
                self.burst_parts, self.burst_unanswered = int(parts[2]), True
                if answer:
                    what = f'{answer}, with {what}'
            elif answer:
                what = answer
            elif self.burst_unanswered and re.match(r'Burst\.\d+ poll', code):
                what = 'asks what arrived'
            if parts or width:
                return self._ardop_sent(what, size)
            if sent := BURST_SENT.match(rest):
                seconds, number, hz, attempt, tries = sent.groups()
                what = f'Burst {what}' if what == 'call' else what
                what += f' {attempt} of {tries}' if attempt else ''
                return self.flush() + self._line('→', f'{what}, {burst_form(number, hz)}, {hz} Hz, {float(seconds):.1f} s')
            form = ''
            if control := re.match(r'Burst\.(\d+) ', code):
                form = burst_form(control[1], self.burst_width)
            elif call := ARDOP_CALL.match(code):
                form = f'{"up to " if call[2] == "M" else ""}{call[1]} Hz'
            if note and not answer:
                what += note
            if self.got is not None and (answer or what.startswith('acknowledged')):
                at = self._now()
                self.behind.append(lambda: self._line('→', what, at, routine=not note, form=form))
                return []
            return self.flush() + self._line('→', what, routine=not note and what not in ('disconnect', 'station ID'), form=form)
        ok = re.search(r'ok=(\w+)', rest)
        good = ok is None or ok[1] not in ('False', '0')
        if good and (heading := BURST_HEADING.search(line)):
            return self._burst_heading(heading[1], rest)
        snr = re.search(r'\b(?:snr=(-?\d+)|q=(\d+))', rest)
        grade = '' if not snr else f'{int(snr[1]):+d} dB' if snr[1] else f'quality {snr[2]}'
        if good and parts and self.heading is not None:
            what = f'{self.heading[0]}, with {what}'
            self.heading = None
        shown = self.flush()
        if parts:
            read = int(ok[1]) if ok and ok[1].isdigit() else int(parts[2])
            self.burst_read = ('asks for a repeat' if not read else
                               f'{read} of {parts[2]} received' if read < int(parts[2]) else None)
        if not good and parts and self.early:       # read together with the copy before it
            good, read, self.burst_read = True, int(parts[2]), None
        if not good:
            unread = f'{what}, not read' if parts else 'heard something, not read'
            return shown + self._line('←', unread + (f', {grade}' if grade else ''), routine=True)
        if parts or width:
            if parts and read < int(parts[2]):
                what += f', {read} of {parts[2]} parts read'
            self.runs.clear()  # An answer can come before the bytes that finish this line.
            return shown + self._heard_data(what, grade, separator=', ')
        if what == 'call' and (who := re.search(r'(\S+)>(\S+)$', rest)):
            what = f'{who[1]} calls {who[2]}'
        return shown + self._line('←', what + note, routine=not note and what != 'disconnect')

    def _ardop_sent(self, what, size):
        carried, position, repeated, first, end, attempt, again = size or (0, None, 0, 0, 0, 0, 0)
        copy = attempt or (self.last.get('copy', 1) + 1 if size and self.last.get('ardop') == position else 1)
        self.last.update(ardop=position, copy=copy)
        if self.recut and repeated:
            change, missed = self.recut.groups()
            fresh = end - first
            parts = count(repeated, f'{change} part')
            if fresh:
                parts += f', {self.burst_parts - repeated} new'
            what = what.replace(count(self.burst_parts, 'part'), parts, 1)
            what += f', {carried - fresh} of the {missed} bytes missed'
            if fresh:
                what += f', {fresh} new bytes ' + self.mail.sending(fresh, first)
            return self.flush() + self._wrapped('→', what.rstrip())
        if carried:
            what += f', {carried} bytes'
        if copy > 1 and end == first:
            return self.flush() + self._line('→', f'{what}, try {copy}')
        if repeated:
            fill, new = repeated - again, self.burst_parts - repeated
            what += f', {count(again, "part")} again' if again else ''
            what += (f', {fill if again else count(fill, "part")} {"fills" if fill == 1 else "fill"} a gap'
                     if fill else '')
            what += f', {new} new' if new else ''
        if end > first:
            what += ' ' + self.mail.sending(end - first, first)
        elif carried:
            what += ' ' + self.mail.sending(carried, position)
        return self.flush() + self._line('→', what.rstrip())

    def _burst_heading(self, kind, rest):
        """The short frame a Burst transmission begins with; data may follow in the same one."""
        shown = self.flush()
        self.burst_unanswered &= kind != 'answer'
        said = {'answer': 'acknowledged', 'poll': 'idle', 'closing': 'disconnect',
                'closed': 'disconnect', 'abort': 'disconnect'}.get(kind, 'control')
        if kind == 'answer' and self.burst_parts and (m := re.search(r'\breceived=(\d+)', rest)):
            if int(m[1]) == 0:
                said = 'asks for a repeat'
            elif int(m[1]) < self.burst_parts:
                said = f'{m[1]} of {self.burst_parts} received'
        self.heading = said + self.mail.receipt('rx', rest), self._now()
        return shown

    # -- VARA ----------------------------------------------------------------------------

    def _vara(self, line):
        if m := re.match(r'^\s*delivered (\d+) payload bytes to the host', line):
            self.last['delivered'] = self.last.get('delivered', 0) + int(m[1])
            self.last['response'] = ' over=' in line
            return []
        if re.match(r'^\s*answering again for over #\d+: (?:continue|final|frame10) over=', line):
            return self.flush() + self._line('→', 'acknowledged' + self.mail.count('tx', self.last.get('delivered', 0)))
        if m := VARA_GRADE.match(line):
            self.level = (f'level {m["level"]}' if m['level'] else m['narrow'] or f'columns {m["columns"]}'
                          + (f' at record {m["record"]}' if m['record'] else ''))
            return []
        if VARA_OURS.match(line):
            return []
        for pattern, text in VARA_ANSWERS:
            if m := pattern.match(line):
                return self.flush() + self._line('←', m.expand(text), routine=True)
        if m := re.match(r'^\s*(tx|retry) DATA over #(\d+)(?: at (record \d+))?(?:.*?\b(\d+) (?:payload|pending) bytes)?', line):
            retry, count = m[1] == 'retry', int(m[4] or 0)
            self.last['copy'] = self.last.get('copy', 1) + 1 if retry else 1
            if ' confirmed=' in line:
                self.last['ledger'] = True
            self.mail.settled = not retry
            keyed = re.search(r' level=(\d+) (.+)$', line)
            at = f' level {keyed[1]} {keyed[2]}' if keyed else f' {m[3]}' if m[3] else ''
            what = f'over #{m[2]}{at} data'
            if count:
                held = self.mail.sending(count)
                what += f' {count} bytes' + (f' {held}' if held and not retry else '')
            return self.flush() + self._line('→', what + (f', try {self.last["copy"]}' if retry else ''))
        if m := VARA_TX.match(line):
            said = m[1]
            what = air.name(air.VARA, said) or 'control'
            if what == 'call' and (peer := re.search(r'keyed-by=(\S+)', said)):
                what = f'call {peer[1]}'
            note = ''
            if what == 'acknowledged' and self.last.get('response') and ' over=' not in said:
                return []
            if what == 'acknowledged' and ' over=' in said:
                self.last['response'] = False
                note = self.mail.count('tx', self.last.get('delivered', 0))
            shown = self._line('→', what + note, routine=not note and not what.startswith('disconnect'))
            if self.got is not None and what in ('acknowledged', 'asks for a repeat'):
                self.behind.append(lambda: shown)
                return []
            return self.flush() + shown
        m = VARA_RX.match(line)
        if not m:
            return None
        said = m[1]
        if m := re.match(r'DATA over #(\d+)', said):
            shown = self.flush()
            level, self.level = self.level, None
            return shown + self._heard_data(f'over #{m[1]} data', level or '')
        shown = self.flush()
        if air.UNREAD.search(said):
            return shown + self._line('←', 'heard something, not read', routine=True)
        what = air.vara_says(said)
        note = self.mail.receipt('rx', said)
        if what == 'acknowledged':
            if not note and self.last.get('ledger'):
                return shown
            if not note and self.last.get('answered') == self.mail.at and self.mail.settled:
                return shown            # a second line about the same answer
            self.mail.acknowledged()
            self.last['answered'] = self.mail.at
        shown += self._line('←', what + note, routine=not note and what != 'disconnect')
        return shown + (self.link('connected') if said.endswith(('CONNECTED', '— the link is up')) else [])

    # -- robust packet ----------------------------------------------------------------------

    def _rpr(self, line):
        m = RPR.match(line)
        if not m:
            return None
        way, who, what = m.groups()
        shown = self.flush()
        if who == 'damaged':
            return shown + self._line('←', 'heard something, not read', routine=True)
        note = self.mail.receipt(way, what)
        what = ACK.sub('', what)
        data = re.match(r'data #(\d), (\d+) bytes', what)
        if not data:
            if what == 'acknowledged' and way == 'rx':
                self.mail.acknowledged()
            return shown + self._line('→' if way == 'tx' else '←', what + note, routine=not note and what != 'disconnect')
        text = f'packet #{data[1]} data'
        if note:
            text = 'acknowledged' + note + ', with ' + text
        if way == 'rx':
            return shown + self._heard_data(text)
        number, size, end = int(data[1]), int(data[2]), self.last.get('end', 0)
        if number == self.last.get('next', 0):      # the next in turn, and not one sent again
            self.last.update({'next': (number + 1) % 8, 'end': end + size, number: (end, 0)})
        position, copy = self.last.get(number, (0, 0))
        self.last[number] = position, copy + 1
        held = f', try {copy + 1}' if copy else f' {self.mail.sending(size, position)}'
        return shown + self._line('→', f'{text} {size} bytes{held}'.rstrip())
