# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What is on the air, in the operator's words.

`Air` takes the station's bursts on the chat's thread. Each becomes one `burst`
event and, with `/verbose on`, one line; runs of the same idle traffic become a
count. `status` is the steady line a chat shows whether or not it is verbose.
"""
from ast import literal_eval
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import re
import time

from hfmodem.core.identification import parse_id_label
from hfmodem.core.rates import CARD_RATE_HZ
from ..core.progress import ACK, Receipts, elapsed, transmitting
from ..core.session_transcript import Said, logged, one_line
from ..core import spelling
from .vchat import khz

#: What each VARA frame does, by what its name contains. The first that fits says it.
VARA = (
    (r'^per-over response', 'acknowledged'),
    (r'ask(ing|ed) \S+ for the turn', 'asks for the turn'),
    (r'disconnect|closed the link|CW ident', 'disconnect'),
    (r'connect-request|\bCR matched|repeated CR\b', 'call'),
    (r'connect-response|setup-response', 'accepts the call'),
    (r'link-setup NAK|link-setup-nak', 'asks for the link setup again'),
    (r'link-setup|chat-setup', 'link setup'),
    (r'connected-ack', 'confirms the link'),
    (r'\bnak\b|did not read our', 'asks for a repeat'),
    (r'turn-request|it has traffic', 'asks for the turn'),
    (r'an empty turn|holding the turn', 'idle'),
    (r'turn granted|turn-release|turn-grant|turn grant|drained|handed|handover', 'gives the turn'),
    (r'data-ack|over-continue|over-response|over-answer|retry-query-answer|intermediate-query-answer|answer frame'
     r"|acknowledged|'s answer to|answered the DATA|per-over response|re-keying the", 'acknowledged'),
    (r'query', 'asks whether the data arrived'),
    (r'DATA over|\'s over at level|a DATA over|^data$', 'data'),
    (r'idle|keepalive|poll', 'idle'),
    (r'confirm', 'confirms the link'),
    (r'^BEACON$', 'beacon'), (r'^CQ$', 'CQ'), (r'BROADCAST', 'broadcast'),
    (r'control', 'control'))
#: Log lines about a burst that was not read, or was somebody else's.
UNREAD = re.compile(r'fail(ed)? |will not decode|cannot decode|no data frame|no link-setup decode|not an MFSK|not a link-setup|no over recogniser|'
                    r'preamble locked|did NOT match|not for MYCALL|not keyed to|unexpected in|names nobody|'
                    r'our own transmission|tones reached us|not answering the frame|reference columns')
ARDOP = (
    (r'^ConReq', 'call'), (r'^ConAck', 'accepts the call'), (r'^ConRej', 'refuses the call'),
    (r'^DATAACK', 'acknowledged'), (r'^DATANAK', 'asks for a repeat'), (r'^BREAK', 'asks for the turn'),
    (r'^IDLE', 'idle'), (r'^DISC|^END|BurstEnd|BurstAbort', 'disconnect'), (r'^IDFrame', 'station ID'),
    (r'^PingAck', 'answers the ping'), (r'^Ping', 'ping'),
    (r'^BurstReq', 'call'), (r'^BurstProbe', 'offers Burst'), (r'^BurstAck', 'accepts Burst'),
    (r'^Burst\..*x', 'data'), (r'^Burst\.\d+ answer', 'acknowledged'), (r'^Burst\.\d+ poll', 'idle'),
    (r'^Burst\.\d+ clos', 'disconnect'), (r'^Burst\.\d+ abort', 'disconnect'), (r'^Burst', 'control'),
    (r'^\d+[A-Z]', 'data'))
#: What PACTOR's control words mean, by the logical index the ARQ reports; which of CS1
#: and CS2 acknowledges a packet alternates, and is settled there.
PACTOR_WORDS = ('acknowledged', 'asks for a repeat', 'takes the turn', 'speed change', 'asks for a repeat', 'cycle change')
#: The same for a PACTOR-4 word, by what it has the sender of the packets do.
P4_WORDS = dict(repeat='asks for a repeat', advance='acknowledged', long='acknowledged',
                up='acknowledged, asks for faster', down='acknowledged, asks for slower',
                reform='asks for a repeat in another form')
P4_WORDS['yield'] = 'asks for the turn'
#: Robust shorts that close the link.
P4_CLOSES = 29, 37
#: A short VARA burst that its modem answers without naming is known by our answer to it.
ANSWERED = {'gives the turn': 'asks for the turn', 'idle': 'idle', 'asks for the turn': 'idle'}
#: Traffic that says nothing new when it comes again.
ROUTINE = frozenset(('idle', 'acknowledged', 'gives the turn', 'asks for the turn', 'control', 'confirms the link'))
#: Unread bursts shown one by one before they are counted, and how many in a row are worth a warning.
UNREAD_SHOWN = 3
#: How long a burst waits for a modem to read it, a reading for its burst, and a read one for its text.
READ_S, BURST_S, TEXT_S = 1.5, 1.2, .5
#: A run of routine traffic is summed up this often, and shown whole when it is this short.
RUN_S = 30
RUN_SHOWN = 4
#: With nothing heard for this long, a linked status says so instead of `last heard`.
SILENT_S = 15
#: A PACTOR key and its record are the same burst when they begin this close together.
NAMED_S = .7
#: The longest fade inside one packet.
FADE_S = .4
#: A PACTOR packet lasts at least this long; its control words are shorter.
PACKET_S = .5
#: A channel probe is about this long, and is read within this time of its end.
PROBE_S, PROBE_READ_S = 4.5, 3.
#: An answer to our burst begins this soon after it.
ANSWER_S = 1.5
#: How soon after a control VARA says what it was for.
SENT_S = .3
#: No burst is still being received after this long.
RECEIVING_S = 40
#: Said before the seconds a contact has left: to answer, and to arrive on a new frequency.
GIVING_UP, FOLLOWS = 'giving up in', 'follows within'


def _apart(work):
    """A display that fails says so once and stops; the contact goes on without it."""
    @functools.wraps(work)
    def guarded(self, *args):
        if self.failed:
            return
        try:
            work(self, *args)
        except Exception as error:      # noqa: BLE001  whatever it is, the link matters more
            self.failed, self.status = True, {}
            self.stopped()
            while self._notices:
                self.say(self._notices.popleft().text)
            self.say(f'the burst display stopped: {type(error).__name__}: {error}')
    return guarded


def name(table, said):
    return next((what for pattern, what in table if re.search(pattern, said, re.IGNORECASE)), None)


def vara_says(said):
    """What a VARA reception was. The head of the line names the frame; the rest is what we make of it."""
    head = re.split(r' — | across | behind | while | before | after ', said)[0]
    what = name(VARA, head)
    return (name(VARA, said) or 'control') if what in (None, 'control') else what


RECORDS = (
    ('<QSYF>', 'move invitation'), ('<QSYR>', 'move accepted'), ('<TL>', 'arrival'),
    ('<AWQ>', 'away, ready to move'), ('<Q>', 'ready to move'), ('<Q:', 'slot'),
    ('<LOC:', 'grid'), ('<BLR>', 'directory request'), ('<BL:', 'directory'),
    ('<BG:', 'file request'), ('<SF:', 'file offer'), ('<SFRD>', 'ready for file'),
    ('<SFOK>', 'file received'), ('<SM>', 'VMail'), ('<SMR>', 'VMail received'))


def record_name(text):
    if re.match(r'de \S+ <R[+-]', text):
        return 'opening report'
    return next((name for prefix, name in RECORDS if text.startswith(prefix)), '')


def payload_text(data):
    return data.decode('utf-8', 'backslashreplace')


class Outbox:
    """Positions in the original host stream. Only contiguous credit finishes a record."""

    def __init__(self):
        self.pending = bytearray()
        self.base = self.next = self.last = self.discarded = 0
        self.ends = deque()

    def write(self, data):
        self.pending.extend(data)
        text = re.sub(r'^\d+ ', '', payload_text(data))
        self.ends.append((self.base + len(self.pending), record_name(text) or 'message'))

    def discard(self, count):
        if count:
            del self.pending[-count:]
            self.discarded += count
            stop = self.base + len(self.pending)
            self.next = min(self.next, stop)
            while self.ends and self.ends[-1][0] > stop:
                self.ends.pop()

    def take(self, count, copy, start=None):
        if start is None:
            start = self.last if copy > 1 else self.next
        else:
            start -= self.discarded
        self.last, self.next = start, start + count
        if self.base <= start and self.next <= self.base + len(self.pending):
            return payload_text(self.pending[start - self.base:self.next - self.base])
        return ''

    def confirm(self, position):
        if position <= self.base:
            return []
        del self.pending[:position - self.base]
        self.base = position
        self.next = max(position, self.next)
        done = []
        while self.ends and self.ends[0][0] <= position:
            done.append(self.ends.popleft()[1])
        return done


class Line(str):
    """The screen and the single-line log can show the same event differently."""

    def __new__(cls, role, at, body, original):
        prefix = f'{role:<8} {clock_text(at)} '
        lines = []
        room = 80 - len(prefix)
        for row in body.split('\n'):
            start = 0
            while len(row) - start > room:
                cut = row.rfind(' ', start + room // 2 + 1, start + room + 1)
                if cut < 0:
                    cut = start + room
                lines.append(prefix + row[start:cut])
                prefix, start = ' ' * len(prefix), cut
            lines.append(prefix + row[start:])
            prefix = ' ' * len(prefix)
        line = super().__new__(cls, '\n'.join(lines))
        line.logged = logged(original)
        return line


@dataclass
class Notice:
    at: float
    text: str
    verbose: bool


def _unread(burst):
    return '' if burst.what else 'answer not read' if burst.answer else 'not read'


SENDING = {
    'transmission': '', 'acknowledged': 'acknowledgement', 'asks for the turn': 'turn request',
    'gives the turn': 'turn grant', 'asks for a repeat': 'repeat request',
    'confirms the link': 'link confirmation', 'accepts the call': 'call acceptance',
    'asks whether the data arrived': 'delivery query',
}


class Readable:
    """CHAT over PACTOR as text: its records without their counts and `~#` ends.
    Records run on from packet to packet, so each packet's bytes come here once and in order."""

    def __init__(self):
        self.count, self.left = b'', 0

    def feed(self, data):
        out, at = bytearray(), 0
        while at < len(data):
            byte = data[at:at + 1]
            if self.left:
                if (self.left, byte) not in ((2, b'~'), (1, b'#')):
                    out += byte
                self.left -= 1
                if not self.left:
                    out += b'\n'
            elif byte.isdigit() and len(self.count) < 9:
                self.count += byte
            elif self.count and byte == b' ':
                self.count, self.left = b'', int(self.count)
            elif self.count or byte not in b'\r\n ~#':
                # Not a record: a caller at a plain terminal.
                out += self.count + data[at:]
                self.count = b''
                break
            at += 1
        return out.decode('utf-8', 'replace').strip('\r\n')


@dataclass(eq=False)
class Sent:
    """Our last PACTOR packet, and what its text was read with before it."""
    counter: int
    coded: bytes
    chars: bytes
    decoder: object
    stream: Readable
    copy: int = 1
    call: bool = False


def clock_text(at):
    return datetime.fromtimestamp(at, timezone.utc).strftime('%H:%M:%S')


@dataclass
class Burst:
    """One transmission, ours or one heard. `db` is over the noise in the contact's passband."""
    direction: str
    at: float
    seconds: float | None = None
    protocol: str | None = None
    what: str | None = None
    db: int | None = None
    text: str = ''
    #: `text` as the operator reads it, where that differs.
    readable: str | None = None
    #: The packet's text was encrypted on the air.
    encrypted: bool = False
    bytes: int | None = None
    #: Which attempt this is, from the second on.
    copy: int = 1
    note: str = ''
    place: str = ''
    dial_hz: int | None = None
    #: The card's sample count when we keyed it.
    key: int | None = None
    due: float = 0.
    #: It came when an answer to our last burst was due.
    answer: bool = False
    #: Whether a PACTOR packet or a control word was read, where only one can be.
    packet: bool | None = None
    #: What `at` of a reading marks in its burst: the 'start' or the 'end', or '' when the modem said so.
    mark: str = ''
    receipt: str = ''
    recut: str = ''
    completed: tuple = ()
    announced: bool = False

    @property
    def end(self):
        return self.at + (self.seconds or 0)

    def same_key(self, at, key):
        """Whether what began at `at`, keyed at sample `key`, is this transmission."""
        if self.key is None or key is None:
            return abs(self.at - at) < NAMED_S
        return abs(self.key - key) < NAMED_S * CARD_RATE_HZ


class Signals:
    reads = packets = waits_for_control = False
    answers = {}
    frames = ()
    overrides = ('data', 'station call')

    @classmethod
    def read(cls, said, ok, caller, target):
        what = name(cls.frames, said) or said
        if not ok:
            return f'{what}, damaged'
        return f'{caller} calls {target}' if what == 'call' and caller else what

    @staticmethod
    def block(about, kind, count, previous):
        return kind, about.get('retry', False)


class ArdopSignals(Signals):
    reads = True
    frames = ARDOP

    @staticmethod
    def block(about, kind, count, previous):
        return kind, about.get('retry', count == previous)


class VaraSignals(Signals):
    reads = waits_for_control = True
    answers = ANSWERED
    frames = VARA
    overrides = ()

    @staticmethod
    def read(said, ok, caller, target):
        return None if UNREAD.search(said) else vara_says(said.removeprefix('rx '))

    @staticmethod
    def block(about, kind, count, previous):
        return about.get('over_id'), about.get('retry')


class PtcSignals(Signals):
    reads = packets = True


def signals(protocol):
    return DESCRIPTIONS.get(protocol, Signals)


DESCRIPTIONS = {'vara': VaraSignals, 'ardop': ArdopSignals, 'pactor': PtcSignals}


class Air:
    """`say` shows a line, `log` keeps one off the screen, `emit` writes events.jsonl.
    `verbose` tells whether the operator wants every burst."""

    def __init__(self, bursts, *, say, log, emit, verbose, clock=time.time):
        self.bursts, self.say, self.log, self.emit, self.verbose, self.clock = bursts, say, log, emit, verbose, clock
        self.failed, self.stopped = False, lambda: None
        self.sending = None
        self.receiving = self._early = None
        #: When our last burst ended.
        self.sent_at = 0.
        self.heard_at = self.heard_db = None
        #: How long we keyed since then, and when a modem last read the peer: at all, and data of its own.
        self._keyed_s, self.read_at, self.data_at = 0., None, None
        #: What to say of the latest burst when it was heard and not read.
        self.heard_unread = ''
        #: By protocol: whose turn it is, how far behind the received audio its modem
        #: is, and how long it keeps a silent link.
        self.turns, self.lags, self.ends = {}, {}, {}
        self.transfers = {}
        #: The contact as Roam last described it: peer, linked, protocol, place.
        self.contact = {}
        self._waiting = []
        self._reads = []
        self._recent = []
        self._notices = deque()
        self._answering = None
        self._last_at = 0.
        self._outbox = Outbox()
        #: Received text and when it reached the chat, until its burst is shown.
        self._texts = []
        self._tries = {}
        #: The last PACTOR-4 word each way in this turn, and the last burst reported.
        self._p4_words, self._p4_last = {}, None
        self._reset_link()
        #: The PACTOR bursts already told from their records.
        self._named = []
        #: Routine traffic shown already, and its lines held back since.
        self._seen, self._held, self._run_since = set(), [], None
        self._unread = 0
        self._told = False
        #: What the operator sees all the time; see `line`.
        self.status = {}

    def _reset_link(self):
        self._streams, self._coded, self._packet = dict(tx=Readable(), rx=Readable()), None, None
        #: The peer's last packet: its number, its size and our last word since.
        self._taken = self._peer_word = None
        self.receipts = Receipts()
        self._delivered = 0
        self._response = False
        self._answer = None

    # -- what the chat reports ----------------------------------------------------

    @_apart
    def event(self, kind, record):
        """An events.jsonl record of the chat's own that bears on a burst."""
        if kind == 'tx_record' and record.get('protocol') != 'js8':
            self._outbox.write(literal_eval(record['data']))
        elif kind == 'tx' and record.get('status') == 'discarded':
            self._outbox.discard(record['bytes'])
        elif kind == 'rx':
            self._texts.append((self.clock(), record['text']))
            del self._texts[:-8]
        elif kind == 'link':
            self._tries.clear()
            self._outbox = Outbox()
            self._texts.clear()
            self._p4_words.clear()
            self._p4_last, self._unread, self._told = None, 0, False
            self.heard_at = self.read_at = self.clock() if record.get('event') == 'connected' else None
            self._keyed_s, self.data_at = 0., None
            self.heard_db, self.heard_unread = None, ''
            if record.get('event') != 'connected':
                self._reset_link()
        elif kind == 'answer_late':
            late = record['late_ms'] / 1000
            at = self.clock() - late
            self._read(at, record.get('protocol') or 'vara', vara_says(record['frame']) or record['frame'],
                       note=f'read {late:.1f} s late, not answered')

    @_apart
    def pactor(self, record, explain):
        """One record of the PTC's transmissions and packets."""
        now = self.clock()
        # The receiver can be behind the audio.
        mark = '' if record.get('read_to') is None else 'end'
        read = min(now, self.bursts.when(record['read_to'])) if mark else now
        if 'confirmed' in record:
            if self._peer_word is not None:
                self._peer_word.receipt = self.receipts.note('rx', record['confirmed'])
                self._peer_word.completed = self._outbox.confirm(record['confirmed'])
                self._peer_word = None
        elif 'word' in record:
            word = PACTOR_WORDS[record['word']]
            # The word that takes the turn is the head of a packet.
            self._peer_word = self._read(read, 'pactor', word, mark=mark,
                                         packet=None if word == 'takes the turn' else False)
        elif 'grant' in record:
            self._read(read, 'pactor', f"agrees to PACTOR-{record['grant']}", mark=mark, packet=False)
        elif 'delivered' in record:
            self._p4_text(record['delivered'])
        elif record.get('direction') == 'rx' and 'p4' in record:
            heard = record['p4']
            if self._p4_new(heard):
                what, size = self._p4('rx', heard)
                if heard.frame is not None:
                    self._packet = None
                if mark:
                    read, mark = min(now, self.bursts.when(record['began'])), 'start'
                # The size of an encrypted field says nothing of the text in it.
                encrypted = record.get('encrypted', False) and what == 'data'
                burst = self._read(read, 'pactor', what, mark=mark, bytes=None if encrypted else size, encrypted=encrypted)
                self._peer_word = burst if heard.kind == 'word' else None
        elif record.get('repeat'):
            # Two readers can take one packet; only one on the air again is a repeat.
            if not any(b.packet and b.direction == 'rx' and b.end - .3 <= read <= b.end + .9
                       for b in (*self._reads, *self._recent)):
                unheard = self._taken == (record['seq'], record['size'], 'acknowledged') and not record['qrt']
                self._read(read, 'pactor', 'disconnect' if record['qrt'] else 'sent again', mark=mark, packet=True,
                           note='our answer did not arrive' if unheard else '')
        elif record.get('direction') == 'rx':
            what = 'disconnect' if record['qrt'] else 'data' if record['text'] or record['held'] else 'idle'
            # They have the turn, so our last packet is settled.
            self._packet, self._taken = None, (record.get('seq'), record['size'], None)
            what, text, readable = self._carried('rx', what, record['text'])
            self._read(read, 'pactor', what, text=text, readable=readable, mark=mark, packet=True,
                       bytes=record['size'] if what == 'data' else None,
                       encrypted=record.get('encrypted', False) and what in ('data', 'station call'))
        elif record['outcome'] == 'heard':
            self._read(now, 'pactor', record['label'])
        elif parse_id_label(record.get('label') or ''):
            pass        # The arbiter reports the station ID itself.
        else:
            copy, text, readable, encrypted = 1, '', None, False
            if record.get('p4') is not None:
                before = self._p4_words.get('tx')
                what, _ = self._p4('tx', record['p4'])
                if record['outcome'] == 'refused':
                    self._p4_words['tx'] = before       # never on the air, so nothing follows from it
            else:
                what = explain(record.get('label') or 'burst')
                if record.get('carries') is not None:
                    # A cipher takes the whole field, so the label counts its fill too.
                    what = re.sub(r'^((?:data|changeover request|break-in)(?: pkt \d+)?,?) \d+ B',
                                  rf'\1 {len(record["carries"][0])} B', what)
            if re.match(r'idle packet|(data|changeover request)( pkt \d+,)? 0 B', what):
                what = 'idle'
            elif what.startswith('acknowledge '):
                what = 'acknowledged'
            what = re.sub(r'^changeover request pkt \d+, (.*)', r'data \1, gives the turn', what)
            what = re.sub(r'^data pkt \d+, ', 'data ', what)
            what = re.sub(r'^break-in( pkt \d+)?, ', 'takes the turn, data ', what)
            if what == 'idle':
                self._packet = None
            if record['outcome'] not in ('refused', 'error') and self._taken is not None:
                self._taken = *self._taken[:2], what
            if what == 'acknowledged' and not self.contact.get('linked'):
                self._unnamed(now - (record.get('ptt_s') or 0), 'pactor', 'call')
            sample, seconds = record.get('audio_start_sample'), record.get('ptt_s')
            missed = {'refused': 'not sent: ' + ('too late for its slot' if record.get('reason') == 'late'
                                                 else str(record.get('reason') or 'refused')),
                      'error': f'failed: {record.get("reason") or "unknown"}', 'interrupted': 'cut short',
                      'late': 'sent late'}.get(record['outcome'], '')
            at = now - (seconds or 0) if sample is None else self.bursts.when(sample)
            key = record.get('ptt_start_sample')
            keyed = next((b for b in self._waiting if b.direction == 'tx' and b.what is None
                          and b.same_key(at, key)), None)
            if record['outcome'] not in ('refused', 'error') and re.search('^data|^P3 entry|, data', what):
                what, copy, text, readable, encrypted = self._sent_packet(what, record)
            receipt = ''
            if (record.get('received') and what.startswith(('acknowledged', 'asks for a repeat'))
                    and record['outcome'] not in ('refused', 'error') and (self._taken is None or self._taken[1])):
                receipt = self.receipts.note('tx', record['received'])
            if keyed is not None and record['outcome'] != 'refused':
                keyed.receipt = receipt
                keyed.copy, keyed.text, keyed.readable, keyed.encrypted = copy, text, readable, encrypted
                keyed.what, keyed.note, keyed.due = what, missed or keyed.note, now
                return
            burst = self._here(Burst('tx', at, seconds, 'pactor', what, note=missed, copy=copy, receipt=receipt,
                                     text=text, readable=readable, encrypted=encrypted, key=key))
            if record['outcome'] != 'refused':
                self._named = [*self._named[-7:], burst]
            self._waiting.append(burst)

    def _carried(self, way, what, data):
        """A packet's name, its text as sent and as the operator reads it."""
        text = payload_text(data)
        if not data or not self.contact.get('framed'):
            return what, text, None
        # A caller's first packet begins with its PACTOR level and its call.
        if call := re.match(rb'\d([a-z0-9/-]{3,})\r', data):
            rest, named = self._streams[way].feed(data[call.end():]), call[1].decode().upper()
            return (what, text, f'{named}, {rest}') if rest else ('station call', text, named)
        return what, text, self._streams[way].feed(data)

    def _sent_packet(self, what, record):
        """What a data packet of ours carries: its name, which copy it is, its text,
        and whether that is encrypted on the air."""
        from hfmodem.shrike import compress, spec
        from hfmodem.shrike.p4frame import Status
        from hfmodem.shrike.p4host import source_payload
        if (p4 := record.get('p4')) is not None:
            status = Status.from_byte(p4.status)
            coded, counter, mode = source_payload(status, p4.payload), status.counter, status.source_mode
            protocol, encrypted = spec.Protocol.PACTOR4, bool(coded) and record.get('encrypted', False)
        elif record.get('carries') is not None:
            coded, status, protocol, encrypted = record['carries']
            encrypted = bool(coded) and encrypted
            counter, mode = status & spec.STATUS_SEQ, status >> 2 & 7
        else:
            return what, 1, '', None, False
        coded, last = bytes(coded), self._packet
        if last is not None and (last.counter, last.coded) == (counter, coded):
            last.copy += 1
            self._tries['data'] = last, last.copy, None
            raw = payload_text(last.chars)
            return ('station call' if last.call else what, last.copy, raw,
                    raw[1:].strip().upper() if last.call else None, encrypted)
        copy = 1
        if last is not None and last.counter == counter and last.chars:
            chars = deepcopy(last.decoder).feed(coded, mode, protocol)
            if chars and (chars.startswith(last.chars) or last.chars.startswith(chars)):
                # Cut again for another speed: the same characters from the same place.
                copy, self._coded, self._streams['tx'] = last.copy + 1, last.decoder, last.stream
        decoder, stream = deepcopy((self._coded or compress.Decoder(), self._streams['tx']))
        self._coded = self._coded or compress.Decoder()
        chars = self._coded.feed(coded, mode, protocol)
        named, text, readable = self._carried('tx', what, chars)
        self._packet = Sent(counter, coded, chars, decoder, stream, copy, named == 'station call')
        self._tries['data'] = self._packet, copy, None
        return named, copy, text, readable, encrypted

    def _p4_new(self, heard):
        """Whether a PACTOR-4 reading names a burst not reported yet; a burst is read in stages."""
        if heard.weak or heard.word is None and heard.value is None and heard.frame is None:
            return False
        last, self._p4_last = self._p4_last, (heard.kind, heard.stream_sample)
        return last is None or last[0] != heard.kind or abs(last[1] - heard.stream_sample) >= heard.fs // 10

    def _p4(self, way, burst):
        """What a PACTOR-4 burst says and the bytes of source it carries."""
        from hfmodem.shrike.p4frame import ProtocolStatus, Status
        from hfmodem.shrike.p4host import source_payload
        from hfmodem.shrike.p4turn import sender_reaction
        if burst.kind == 'word':
            if not re.fullmatch('[T-Z]27', burst.word or ''):
                return 'asks for the turn' if burst.word == 'BREAKIN' else 'control', None
            last, self._p4_words[way] = self._p4_words.get(way), burst.word
            if last == 'T27' and burst.word in ('X27', 'V27'):
                return 'answer', None       # which of the two accepts a faster form only the link knows
            return P4_WORDS[sender_reaction(last, burst.word)], None
        self._p4_words.pop(way, None)
        if burst.kind == 'short':
            return 'disconnect' if burst.value in P4_CLOSES else 'control', None
        if way == 'tx':
            status, data = Status.from_byte(burst.status), burst.payload
        elif burst.frame is not None:
            status, data = burst.frame.status, burst.frame.data
        else:
            return 'control', None
        if size := len(source_payload(status, data)):
            return 'data', size
        return {ProtocolStatus.CLOSE: 'disconnect', ProtocolStatus.CHANGEOVER: 'gives the turn'}.get(
            status.protocol, 'idle'), None

    def _p4_text(self, data):
        """Put delivered text on the packet it came in, while that is still to be shown."""
        what, text, readable = self._carried('rx', 'data', data)
        for burst in (*reversed(self._reads), *reversed(self._recent)):
            if signals(burst.protocol).packets and burst.what == 'data':
                if any(burst is b for b in (*self._reads, *self._waiting)):
                    burst.what, burst.text = what, burst.text + text
                    if readable is not None:
                        burst.readable = (burst.readable or '') + readable
                return

    def modem(self, protocol):
        """What PROTOCOL's modem says of the contact, for `tick`."""
        turn, lag, ends = (table.get(protocol, lambda: None)() for table in (self.turns, self.lags, self.ends))
        return dict(turn=turn or '', behind=lag or 0,
                    until=None if ends is None else self.clock() + ends)

    def vara(self, transport):
        """Ask VARA of the link `transport()` carries now."""
        turns = {'ours': 'our turn', 'asked': 'asking for the turn', 'peer': 'their turn'}
        link = lambda: getattr(transport(), 'hs', None)
        self.turns['vara'] = lambda: turns.get(getattr(link(), 'turn', None))
        self.ends['vara'] = lambda: getattr(link(), 'closes_in', lambda: None)()
        self.lags['vara'] = lambda: getattr(transport(), 'behind_s', 0)

    def ardop(self, lane):
        turns = {'ISS': 'our turn', 'IRS': 'their turn', 'IDLE': 'our turn'}
        def turn():
            modem = lane().modem
            stream = getattr(getattr(getattr(modem, 'core', None), '_burst', None), 'stream', None)
            if stream is not None:
                return 'our turn' if stream.holder else 'their turn'
            return turns.get(modem.state)
        self.turns['ardop'] = turn
        self.lags['ardop'] = lambda: lane().behind_s

    def ptc(self, runtime, transmissions):
        """Ask the station's PTC, and take its records of what it sent and read."""
        turns = {'iss': 'our turn', 'irs': 'their turn'}
        def turn():
            machine = getattr(runtime.tx, 'p4_machine', None)
            # The packet link keeps the role it had when PACTOR-4 took over.
            if machine is not None and getattr(runtime.host, 'protocol', None) == 'PACTOR-4' and machine.state != 'DOWN':
                return ('asking for the turn' if machine.state == 'IRS_BREAKIN' else
                        'our turn' if machine.state.startswith('ISS') else 'their turn')
            return turns.get(getattr(getattr(runtime.host, 'arq', None), 'role', None))
        self.turns['pactor'] = turn
        self.lags['pactor'] = lambda: getattr(getattr(runtime.tx, 'live', None), 'backlog_n', 0) / CARD_RATE_HZ
        if transmissions is not None:
            transmissions.each = lambda record: self.pactor(record, transmissions.explain)

    def describe(self, session, protocol, slots, calling_hz):
        """The contact of a chat `session` now; `slots` pairs each slot's number with its dial."""
        client, flow = session.client, session.flow
        key, phase, _ = session._operator_phase()
        dial, linked = flow.dial, client.connected
        peer = session.peer if linked or session.steps else None
        calling = not linked and key == 'connecting'
        said = self.modem(protocol)
        moving = flow.qsy_phase is not None
        ends = getattr(flow, 'qsy_until', None) if moving else client.call_until if calling else None
        if moving or ends is not None:
            said['until'] = None if ends is None else self.clock() + ends - client.clock()
        slot = next((n for n, hz in slots or () if hz == dial), None)
        return dict(said, identity=getattr(client, 'identity', ''), peer=peer, linked=linked, calling=calling,
                    protocol=protocol, dial_hz=dial,
                    turn=said['turn'] if linked else '',
                    head=f'{"calling " if calling else ""}{peer} on {khz(dial)}' if linked or calling
                         else f'listening on {khz(dial)}',
                    place='CF' if dial == calling_hz else khz(dial) if slot is None else f'slot {slot}',
                    doing='' if key in ('monitoring', 'ready-cf', 'ready-slot', 'connecting', 'exchange')
                             or key == 'closing' and not linked else phase,
                    framed=not getattr(client, 'unmarked', False),
                    pending=client.buffer if linked else 0, keyed=client.ptt,
                    until_what=FOLLOWS if moving else GIVING_UP, reads=signals(protocol).reads)

    # -- one tick -------------------------------------------------------------------

    def notice(self, text):
        if self.failed:
            self.say(text)
            return
        self._notices.append(Notice(self.clock(), text, self.verbose()))

    def _collect(self):
        for kind, at, fields in self.bursts.take():
            getattr(self, f'_on_{kind}')(at, **fields)

    @_apart
    def tick(self, contact):
        self.contact = contact()
        self._collect()
        now = self.clock()
        if self.receiving is not None and now - self.receiving > RECEIVING_S + self.contact.get('behind', 0):
            self.receiving = self._early = None
        if not (self.contact.get('linked') or self.contact.get('calling')):
            self._tries.clear()
        self._drain(now)
        self.status = self._status(now)

    def _drain(self, now, *, final=False):
        for read in list(self._reads):
            ready = read.what == 'data' and any(read.at <= at <= read.at + READ_S for at, _ in self._texts)
            if final or (ready or now >= read.due) and (self.receiving is None or self.receiving > read.at):
                self._reads.remove(read)
                self._waiting.append(read)
        # Text can beat the meter's falling edge. Announce the data now and
        # keep the burst open for the measured level and duration in the log.
        if self.receiving is not None and self._early is None and any(at >= self.receiving for at, _ in self._texts):
            self._early = self._here(Burst('rx', self.receiving, protocol=self.contact.get('protocol'), what='data'))
            self._waiting.append(self._early)
        self._waiting.sort(key=lambda burst: burst.at)
        limit = READ_S + self.contact.get('behind', 0)
        for at, text in self._texts[:]:
            burst = next((b for b in reversed(self._waiting) if b.direction == 'rx' and b.at <= at), None)
            if self._early is not None and self._early.at <= at:
                burst = self._early
            if burst and burst.what in (None, 'data') and (burst is self._early or at - burst.end <= limit):
                burst.what, burst.due = 'data', 0.
                if not signals(burst.protocol).packets:
                    burst.text = ' '.join(filter(None, (burst.text, text)))
            elif now - at < limit:
                continue
            self._texts.remove((at, text))
        # A reading without its measurement, an open key and a rising signal
        # all have a place in the scroll before their duration is known.
        barriers = [read.at for read in self._reads if self._early is None or read.at < self._early.at]
        if self.receiving is not None and self._early is None:
            barriers.append(self.receiving)
        if self.sending is not None:
            barriers.append(self.sending.at)
        first = min(barriers, default=float('inf'))
        while self._waiting or self._notices:
            burst = self._waiting[0] if self._waiting else None
            notice = self._notices[0] if self._notices else None
            if burst is not None and (notice is None or burst.at <= notice.at):
                if not final and (now < burst.due or first < burst.at and now - burst.end < READ_S):
                    break
                self._show(self._waiting.pop(0))
            else:
                wait = PROBE_READ_S if self.receiving is not None else READ_S
                if not final and first <= notice.at and now - notice.at < wait:
                    break
                self._show_notice(self._notices.popleft())
        if final or self._run_since is not None and now - self._run_since >= RUN_S:
            self._sum_up()
            self._seen.clear()
            self._run_since = None

    @_apart
    def refresh(self, contact):
        """Include what arrived while the chat handled the host's events."""
        self.contact = contact()
        self._collect()
        self._drain(self.clock())
        self.status = self._status(self.clock())

    @_apart
    def finish(self):
        self._collect()
        self._drain(self.clock(), final=True)

    def _on_key(self, at, *, protocol, about):
        # What was being received ends with its `heard`, which can come after this.
        what, count, copy = self._ours(protocol, about)
        self.sending = self._here(Burst('tx', at, protocol=protocol, what=what, bytes=count, copy=copy))
        if answer := signals(protocol).answers.get(self.sending.what):
            self._unnamed(at, protocol, answer)

    def _on_unkey(self, at, *, protocol, about, seconds, cut, unkeyed, note='', key=None):
        # The rig can be on its next frequency by now.
        keyed, self.sending, self.sent_at = self.sending, None, at
        self._keyed_s += seconds
        # AT comes once the key is proven up, which can be long after the burst ended.
        start = at - seconds if keyed is None else keyed.at
        if signals(protocol).packets:
            # Its own record names the packet, and may have come first.
            if not any(shown.same_key(start, key) for shown in self._named):
                self._waiting.append(self._here(Burst('tx', start, seconds, protocol, due=self.clock() + NAMED_S,
                                                      note='cut short' if cut else '', key=key)))
            return
        what, count, copy = self._ours(protocol, about, keyed=True)
        burst = Burst('tx', start, seconds, protocol, what, bytes=count, copy=copy,
                      note=note or 'cut short' if cut or note else 'unkey not confirmed' if unkeyed is False else '')
        if about.get('recut') and count:
            change, missed, parts, fresh = about['recut']
            burst.recut = f'{spelling.count(parts, change + " part")}, {count - fresh} of the {missed} bytes missed'
            if fresh:
                burst.recut += f', {fresh} new bytes'
        answer = about.get('receipt', '')
        if self._answer and self._answer[0] == protocol:
            (_, answer), self._answer = self._answer, None
        if not cut and unkeyed is not False:
            if protocol == 'vara' and self._response and what == 'acknowledged':
                self._response = False
                burst.receipt = self.receipts.note('tx', self._delivered)
            else:
                burst.receipt = self.receipts.read('tx', answer)
        if what == 'data' and count is not None and not (cut or note or unkeyed is False):
            if 'payload' in about:
                burst.text = payload_text(about['payload'])
            elif not about.get('recut'):
                burst.text = self._outbox.take(count, copy, about.get('payload_start'))
        elif what == 'control' and signals(protocol).waits_for_control:
            burst.due = self.clock() + SENT_S
        self._here(burst)
        if keyed is not None:
            burst.place, burst.dial_hz = keyed.place, keyed.dial_hz
        self._waiting.append(burst)

    def _on_receipt(self, at, *, protocol, way, text):
        if way == 'tx':
            self._answer = protocol, text
        else:
            burst = self._read(at, protocol, 'acknowledged', receipt=self.receipts.read(way, text))
            self._confirm(burst, text)

    def _on_sent(self, at, *, said):
        if m := re.match(r'delivered (\d+) payload bytes', said):
            self._delivered += int(m[1])
            self._response = ' over=' in said
        if re.match(r'answering again for over #\d+: (?:continue|final|frame10) over=', said):
            self._response = True
        if self._response and said.startswith('tx session-over-response'):
            return
        burst = next((b for b in self._waiting if b.direction == 'tx' and b.what == 'control'), None)
        if burst is not None and (what := name(VARA, said)) in (
                'confirms the link', 'acknowledged', 'asks for the turn', 'idle'):
            burst.what, burst.due = what, 0.
            if answer := ANSWERED.get(what):
                self._unnamed(burst.at, 'vara', answer)
            if what == 'acknowledged' and ' over=' in said:
                self._response = False
                burst.receipt = self.receipts.note('tx', self._delivered)

    def _on_failed(self, at, *, error):
        raise RuntimeError(error)

    def _on_rise(self, at):
        self.receiving, self._early = at, None

    def _on_heard(self, at, *, seconds, db):
        self.receiving = None
        burst = self._here(Burst('rx', at, seconds, db=db, answer=self._answers(at, seconds),
                                 due=self.clock() + (PROBE_READ_S if self._like_a_probe(seconds) else READ_S)
                                 + min(READ_S, self.contact.get('behind', 0))))
        if self._early is not None:
            early, self._early = self._early, None
            if early in self._waiting:
                self._waiting.remove(early)
            burst.text, burst.what, burst.announced, burst.due = early.text, 'data', early.announced, 0.
        if (head := self._faded(burst)) is not None:
            head.seconds, head.db = burst.end - head.at, max(head.db, db)
            burst = head
        else:
            self._recent = [*self._recent[-19:], burst]
            self._waiting.append(burst)
        for read in [*self._reads]:
            if self._fits(burst, read):
                self._reads.remove(read)
                self._join(burst, read)

    def _like_a_probe(self, seconds):
        return not self.contact.get('linked') and abs(seconds - PROBE_S) < .3

    def _faded(self, burst):
        """The unread start of the PACTOR packet that BURST ends, when a fade cut it in two."""
        head = next((b for b in reversed(self._waiting) if b.direction == 'rx'), None)
        if (signals(self.contact.get('protocol')).packets and head is not None and head.what is None and head.db is not None
                and max(head.seconds, burst.seconds) < PACKET_S <= burst.end - head.at < 1.1
                and burst.at - head.end < FADE_S and self.sent_at <= head.at):
            return head

    def _answers(self, at, seconds):
        """Whether a burst came when an answer to ours was due; with no contact, only a short one is."""
        return -.1 <= at - self.sent_at < ANSWER_S and (
            seconds < ANSWER_S or bool(self.contact.get('linked') or self.contact.get('calling')))

    @staticmethod
    def _fits(burst, read, late=2.5):
        """Whether BURST can be the one READ came from, up to LATE seconds before it."""
        # Only a whole packet or word is read at its end.
        if read.mark == 'start':
            first, last = burst.at - .2, burst.end
        elif read.mark == 'end' and read.packet is not None:
            first, last = burst.end - .3, burst.end + 1
        else:
            first, last = burst.at - .1, burst.end + late
        if not first <= read.at <= last:
            return False
        if burst.packet is not None and read.packet is not None and (read.packet or burst.packet):
            return False
        return read.packet is None or burst.seconds is None or read.packet == (burst.seconds >= PACKET_S)

    def _on_read(self, at, *, protocol, said, ok=True, bytes=None, caller=None, target=None):
        what = signals(protocol).read(said, ok, caller, target)
        if what is None:
            return
        if what in ('acknowledged', 'gives the turn'):
            self._tries.pop('data', None)
        burst = self._read(at, protocol, what, bytes=bytes if what == 'data' else None,
                           receipt=self.receipts.read('rx', said) if ok else '')
        if ok:
            self._confirm(burst, said)

    def _confirm(self, burst, said):
        if match := ACK.search(said):
            burst.completed = (*burst.completed, *self._outbox.confirm(int(match[1])))

    # -- bursts ---------------------------------------------------------------------

    def _ours(self, protocol, about, *, keyed=False):
        """What we send, its bytes and which copy it is."""
        kind, count = about.get('packet_kind') or '', about.get('payload_bytes')
        if protocol == 'ident':
            if kind == 'unproto':
                return f'PACTOR unproto ID {about["call"]}', None, 1
            return f'Morse ID {self.contact.get("identity", "")}'.strip(), None, 1
        what = name(signals(protocol).frames, kind) or kind or 'transmission'
        if count is not None and not kind:
            what = 'data'
        if attempt := about.get('attempt'):
            self._tries['data'] = None, attempt, count
            return what, count, attempt
        if what not in ('call', 'data'):
            return what, None, 1
        last, copy, size = self._tries.get(what, (None, 0, None))
        key, repeat = (signals(protocol).block(about, kind, count, size) if what == 'data'
                       else (self.contact.get('peer'), True))
        if key != last or not repeat:
            copy = 0
        elif count is None:
            count = size
        if keyed:
            self._tries[what] = key, copy + 1, count
        return what, count if what == 'data' else None, copy + 1

    def _here(self, burst):
        burst.place, burst.dial_hz = self.contact.get('place', ''), self.contact.get('dial_hz')
        return burst

    def _read(self, at, protocol, what, *, text='', readable=None, bytes=None, note='', packet=None, mark='',
              encrypted=False, receipt=''):
        """A modem read a burst, at the MARK that AT is."""
        if self.read_at is not None:
            self.read_at = max(self.read_at, at)
            if packet or packet is None and not signals(protocol).packets:
                self.data_at = at
        read = self._here(Burst('rx', at, None, protocol, what, text=text, readable=readable, bytes=bytes, note=note,
                                packet=packet, mark=mark, encrypted=encrypted, receipt=receipt, due=self.clock() + BURST_S))
        burst = next((b for b in reversed(self._recent)
                      if (self.receiving is None or at < self.receiving or b.end >= self.receiving)
                      and self._fits(b, read, 2.5 if b in self._waiting else 1)), None)
        if burst is not None and (burst in self._waiting or burst.what is not None and not (note or receipt)):
            self._join(burst, read)
            return burst
        elif self._reads and abs(self._reads[-1].at - at) < .6 and None in (self._reads[-1].packet, packet):
            self._join(self._reads[-1], read)
            return self._reads[-1]
        self._reads.append(read)
        return read

    def _unnamed(self, at, protocol, what):
        """Name the burst just before AT that no modem reported, if there was one."""
        if (self.receiving is not None and at - self.receiving > 0
                or any(b.direction == 'rx' and b.what is None and 0 <= at - b.end < BURST_S for b in self._waiting)):
            if not any(abs(read.at - at) < .6 for read in self._reads):
                burst = self._read(at, protocol, what)
                if burst.seconds is not None:
                    burst.due = 0.

    def _join(self, burst, read):
        """What a modem read goes with the burst it read it from; the first name stands."""
        burst.protocol = burst.protocol or read.protocol
        # A PACTOR-4 body is read after the break-in word it begins with, ARDOP Burst data after its answer.
        burst.what = read.what if read.what in signals(read.protocol).overrides else burst.what or read.what
        burst.bytes = burst.bytes or read.bytes
        burst.encrypted = burst.encrypted or read.encrypted
        if not burst.text:
            burst.text, burst.readable = read.text, read.readable
        burst.note = burst.note or read.note
        burst.receipt = burst.receipt or read.receipt
        burst.completed = (*burst.completed, *read.completed)
        burst.packet = read.packet if burst.packet is None else burst.packet
        self._heard(burst)
        if burst in self._waiting:
            burst.due = min(burst.due, self.clock() + TEXT_S)

    def _heard(self, burst):
        """Keep the latest burst from the channel for the status line."""
        if self.contact.get('linked') and burst.end >= (self.heard_at or 0):
            self._keyed_s = 0. if burst.end > (self.heard_at or 0) else self._keyed_s
            self.heard_at, self.heard_unread = burst.end, _unread(burst) if self.contact.get('reads') else ''
            self.heard_db = burst.db if burst.db is not None else self.heard_db

    def quiet_s(self):
        """Seconds we have listened since anything at all was heard in the contact's passband."""
        if (self.failed or self.heard_at is None or self.receiving is not None
                or any(burst.direction == 'rx' for burst in self._waiting)):
            return 0.
        now = self.clock()
        keyed = self._keyed_s + (now - self.sending.at if self.sending is not None else 0)
        return max(0., now - self.heard_at - keyed)

    def unread_s(self):
        """Seconds since a modem last read the peer of this link; 0 with no link, or when nothing is known."""
        at = self.read_at
        return 0. if self.failed or at is None else self.clock() - at

    def data_within(self, seconds):
        at = self.data_at
        return not self.failed and at is not None and self.clock() - at < seconds

    def _show(self, burst):
        if burst is self._early:
            self._sum_up()
            burst.announced = True
            if self.verbose():
                self.say(self._line('HEARD', burst.at, burst.place + '  data', 'receiving data'))
            return
        linked = self.contact.get('linked')
        if burst.direction == 'rx':
            self._heard(burst)
            self._unread = 0 if burst.what else self._unread + 1
        self.emit('burst', direction=burst.direction, at=round(burst.at, 2), seconds=burst.seconds,
                  protocol=burst.protocol or self.contact.get('protocol'), dial_hz=burst.dial_hz,
                  what=burst.what, bytes=burst.bytes, copy=burst.copy, db=burst.db, text=burst.text or None,
                  encrypted=burst.encrypted or None, note=burst.note or burst.receipt.removeprefix(', ') or burst.recut or None)
        if burst.announced:
            self.log(self.burst_line(burst).logged)
            return
        key = burst.direction, burst.what, burst.note
        routine = (burst.what in ROUTINE and not burst.note or burst.note.startswith('not sent')
                   or (burst.what or '').startswith('call to ')
                   or burst.what is None and burst.direction == 'rx' and self._unread > UNREAD_SHOWN)
        if burst.at < self._last_at:
            routine = False
        line = self.burst_line(burst)
        if not self.verbose():
            self._sum_up()
            self.log(line)
        elif routine and not burst.receipt and key in self._seen:
            self._held.append((key, burst, line))
        else:
            self._sum_up()
            if routine and not burst.receipt:
                self._seen.add(key)
                self._run_since = self._run_since or self.clock()
            else:
                self._seen.clear()
                self._run_since = None
            self.say(line)
        if linked and burst.direction == 'rx':
            if self._unread == UNREAD_SHOWN and not self._told and self.contact.get('reads'):
                self._told = True
                self._show_notice(Notice(burst.at, f'{UNREAD_SHOWN} bursts in a row heard while linked with '
                                         f'{self.contact["peer"]}, none read', self.verbose()))
            elif burst.what:
                self._told = False

    def _line(self, role, at, body, original):
        if at < self._last_at:
            body = f'report for {clock_text(at)}  {body}'
            at = max(self.clock(), self._last_at)
        self._last_at = at
        return Line(role, at, body, original)

    def _show_notice(self, notice):
        self._sum_up()
        text = notice.text
        answering, self._answering = self._answering, None
        if not notice.verbose:
            self.say(text)
            return
        body, role = text, 'INFO'
        if isinstance(text, Said) and text.startswith('queued: '):
            role, body = 'QUEUED', text[8:]
            if name := record_name(body):
                body = f'{name}  {body}'
        elif isinstance(text, Said) and re.match(r'^[A-Z0-9?/-]+(?: \(again\))?: ', text):
            role = 'RECEIVED'
            who, _, raw = text.partition(': ')
            if name := record_name(raw):
                body = f'{who}: {name}  {raw}'
        elif text.startswith('calling: ') or (text == 'closing: dropping unsent text' and not self._outbox.pending):
            self.log(text)
            return
        elif text.startswith(('answering ', 'connecting ', 'moving ', 'asked for ', 'closing: ')):
            role = 'PLAN'
            if match := re.match(r'answering (\S+) on the calling frequency ', text):
                self._answering = match[1]
            elif answering and text.startswith(f'connecting {answering} on '):
                self.log(text)
                return
            elif text == 'closing: disconnecting':
                body = 'closing the link'
            elif text.startswith('asked for ') and text.endswith('; /stop cancels and drops the link'):
                body = 'waiting for the file. /stop cancels and drops the link'
        elif text.startswith('receiving from '):
            role = 'HEARD'
        self.say(self._line(role, notice.at, body, text))

    def _sum_up(self):
        held, self._held = self._held, []
        if not held:
            return
        start, end = held[0][1].at, held[-1][1].end
        if len(held) <= RUN_SHOWN and end - start <= 5:
            for _, _, line in held:
                self.say(line)
            return
        for _, _, line in held:
            self.log(line)
        parts = ', '.join(f'{what or "not read"} {note or ("sent" if way == "tx" else "heard")} x{n}'
                          for (way, what, note), n in Counter(key for key, _, _ in held).items())
        body = f'to {clock_text(end)}  {parts}'
        self.say(Line('TRAFFIC', start, body, f'{clock_text(start)}   more of the same: {parts}'))

    def burst_line(self, burst):
        sent = burst.direction == 'tx'
        what = burst.what
        if what is None:
            what = 'transmission' if sent else 'answer' if burst.answer else 'heard'
        elif burst.recut:
            what += ', ' + burst.recut
        elif burst.bytes:
            what += f' {burst.bytes} bytes'
        if peer := self.contact.get('peer'):
            if sent and what == 'call':
                what += f' {peer}'
            elif not sent and burst.what and self.contact.get('linked'):
                what = f'{peer}: {what}'
        if burst.receipt:
            what += burst.receipt if 'acknowledged' in what or 'repeat' in what else ', acknowledged' + burst.receipt
        facts = [what]
        if burst.encrypted:
            facts.append('encrypted')
        if burst.copy > 1:
            facts.append(f'try {burst.copy}')
        if burst.seconds is not None:
            facts.append(f'{burst.seconds:.1f} s')
        if burst.db is not None:
            facts.append(f'{burst.db:+d} dB')
        body = burst.place + '  ' + ', '.join(facts)
        if burst.what is None and not sent and self.contact.get('reads'):
            body += ', not read'
        if burst.note:
            body += f'; {burst.note}'
        original = f'{clock_text(burst.at)} {">" if sent else "<"} {body}'
        if burst.text:
            raw = one_line(burst.text)
            original += ': ' + raw
            if sent and what.startswith('station call'):
                body += ': ' + (burst.readable or raw)
            elif sent:
                body += ': ' + raw
            elif burst.protocol == 'pactor':
                body += ': ' + (burst.readable if burst.readable is not None else raw).strip()
        if burst.completed and burst.receipt:
            body = body.replace(burst.receipt, ' ' + ', '.join(burst.completed), 1)
        if sent and len(body) > 62 and burst.what == 'data' and burst.bytes and not burst.recut:
            body = body.replace(f'data {burst.bytes} bytes', f'data {burst.bytes} B', 1)
            if len(body) > 62:
                body = body.replace(f'data {burst.bytes} B', f'{burst.bytes} B', 1)
        role = 'HEARD' if not sent else 'INFO' if burst.note.startswith(('not sent', 'failed')) else 'SENT'
        if burst.announced:
            return Line(role, burst.at, body, original)
        return self._line(role, burst.at, body, original)

    # -- the steady line --------------------------------------------------------------

    def _status(self, now):
        c = self.contact
        parts = [c.get('head', ''), c.get('turn', '')]
        sending = self.sending
        doing = c.get('doing', '')
        progress, seconds = None, None
        if read := self.transfers.get(c.get('protocol')):
            progress, seconds = read()
        if progress and c.get('linked') and (progress.written or progress.received):
            doing = ', '.join(filter(None, (progress.sending(), progress.receiving())))
        elif not doing and c.get('calling') and 'call' in self._tries:
            doing = f'try {self._tries["call"][1]}'
        if sending is not None:
            what = SENDING.get(sending.what, sending.what)
            if what == 'data' and sending.protocol == 'vara' and self._outbox.ends:
                what = self._outbox.ends[0][1]
            air = f'SENDING {what}'.rstrip()
            if sending.bytes:
                air += f' {sending.bytes} bytes'
            if sending.copy > 1:
                air += f', try {sending.copy}'
        else:
            air = 'SENDING' if c.get('keyed') else 'receiving' if self.receiving is not None else 'quiet'
        if c.get('pending') and not signals(c.get('protocol')).packets:
            parts.insert(1, f'{c["pending"]} bytes waiting')
        if doing:
            parts.append(doing)
        elif c.get('linked') and not (c.get('pending') or sending):
            parts.append('idling')
        behind = c.get('behind', 0)
        return dict(text=[p for p in parts if p], air=air,
                    transmission=(sending.at, seconds) if sending and seconds else None,
                    heard_at=round(self.heard_at) if self.heard_at and c.get('linked') else None,
                    heard_db=self.heard_db if c.get('linked') else None,
                    heard_unread=self.heard_unread,
                    until=round(c['until']) if c.get('until') else None, until_what=c.get('until_what', ''),
                    # Nothing is read while we transmit.
                    behind=round(behind) if behind >= 1 and sending is None and not c.get('keyed') else None)

    def line(self):
        return status_line(self.status, self.clock())


def follow(session, bursts, protocol):
    """Show the station's bursts in a chat that runs one protocol, and keep its status."""
    told = session.emit
    air = Air(bursts, say=session.say, log=lambda text: session.log(text), emit=told,
              verbose=lambda: session.verbose)

    def emit(kind, /, **record):
        air.event(kind, dict(record, protocol=protocol))
        told(kind, **record)

    def plain():
        session.operator.bursts = session.operator.steady = False
    session.emit, session.say, air.stopped = emit, air.notice, plain
    session.air, session.air_protocol, session.operator.bursts = air, protocol, True
    return air


def status_line(status, now):
    """The status in one line, its ages and countdowns as of `now`."""
    if not status:
        return ''
    parts = list(status['text'])
    if key := status.get('transmission'):
        parts.insert(1, f"{status['air']} {transmitting(now - key[0], key[1])}")
    elif status['air'].startswith('SENDING'):
        parts.insert(1, status['air'])
    else:
        parts.append(status['air'])
    ago = None if status['heard_at'] is None else max(0, round(now - status['heard_at']))
    if ago is not None:
        level = '' if status['heard_db'] is None else f' {status["heard_db"]:+d} dB'
        parts.append(f'nothing heard for {elapsed(ago)}' if ago >= SILENT_S else
                     f'last heard {elapsed(ago)} ago{level}' + (f', {status["heard_unread"]}' if status['heard_unread'] else ''))
    left = 0 if status['until'] is None else round(status['until'] - now)
    # A contact in good order is not counted down.
    if left > 0 and (ago is None or ago >= SILENT_S or status['until_what'] == FOLLOWS):
        parts.append(f'{status["until_what"]} {left} s')
    if status['behind'] is not None:
        parts.append(f'{status["behind"]} s behind')
    return ' | '.join(parts)
