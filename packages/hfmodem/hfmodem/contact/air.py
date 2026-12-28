# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What is on the air, in the operator's words.

`Air` takes the station's bursts on the chat's thread. Each becomes one `burst`
event and, with `/verbose on`, one line; runs of the same idle traffic become a
count. `status` is the steady line a chat shows whether or not it is verbose.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import re
import time

from hfmodem.core.identification import parse_id_label
from hfmodem.core.rates import CARD_RATE_HZ
from ..core.progress import transmitting
from .vchat import frame_message, khz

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
ANSWERED = {'gives the turn': 'asks for the turn', 'idle': 'idle'}
#: Traffic that says nothing new when it comes again.
ROUTINE = frozenset(('idle', 'acknowledged', 'gives the turn', 'control', 'confirms the link'))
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
            self.say(f'the burst display stopped: {type(error).__name__}: {error}')
    return guarded


def name(table, said):
    return next((what for pattern, what in table if re.search(pattern, said, re.IGNORECASE)), None)


def vara_says(said):
    """What a VARA reception was. The head of the line names the frame; the rest is what we make of it."""
    head = re.split(r' — | across | behind | while | before | after ', said)[0]
    what = name(VARA, head)
    return (name(VARA, said) or 'control') if what in (None, 'control') else what


def _unread(burst):
    return '' if burst.what else 'answer not read' if burst.answer else 'not read'


def _told(what):
    """WHAT after a verb: `idle`, but `(gives the turn)`."""
    return f'({what})' if re.match(r'\w+(s|ed)\b', what) else what


class Readable:
    """One direction of a PACTOR chat as text: its records without their counts and `~#` ends.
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

    @property
    def end(self):
        return self.at + (self.seconds or 0)

    def same_key(self, at, key):
        """Whether what began at `at`, keyed at sample `key`, is this transmission."""
        if self.key is None or key is None:
            return abs(self.at - at) < NAMED_S
        return abs(self.key - key) < NAMED_S * CARD_RATE_HZ


class Air:
    """`say` shows a line, `log` keeps one off the screen, `emit` writes events.jsonl.
    `verbose` tells whether the operator wants every burst."""

    def __init__(self, bursts, *, say, log, emit, verbose, clock=time.time):
        self.bursts, self.say, self.log, self.emit, self.verbose, self.clock = bursts, say, log, emit, verbose, clock
        self.failed, self.stopped = False, lambda: None
        self.sending = None
        self.receiving = None
        #: When our last burst ended.
        self.sent_at = 0.
        self.heard_at = self.heard_db = None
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
        self._queued = []
        #: Received text and when it reached the chat, until its burst is shown.
        self._texts = []
        self._tries = {}
        #: The last PACTOR-4 word each way in this turn, and the last burst reported.
        self._p4_words, self._p4_last = {}, None
        self._pactor_link()
        #: The PACTOR bursts already told from their records.
        self._named = []
        #: Routine traffic shown already, and its lines held back since.
        self._seen, self._held, self._run_since = set(), [], None
        self._unread = 0
        self._told = False
        #: What the operator sees all the time; see `line`.
        self.status = {}

    def _pactor_link(self):
        """A PACTOR link's text begins anew each way."""
        self._streams, self._coded, self._packet = dict(tx=Readable(), rx=Readable()), None, None
        #: The peer's last packet: its number, its size and our last word since.
        self._taken = None

    # -- what the chat reports ----------------------------------------------------

    @_apart
    def event(self, kind, record):
        """An events.jsonl record of the chat's own that bears on a burst."""
        if kind == 'tx' and record.get('status') == 'queued':
            self._queued.append(record['text'])
            del self._queued[:-8]
        elif kind == 'rx':
            self._texts.append((self.clock(), record['text']))
            del self._texts[:-8]
        elif kind == 'link':
            self._tries.clear()
            self._queued.clear()
            self._texts.clear()
            self._p4_words.clear()
            self._p4_last, self._unread, self._told = None, 0, False
            self.heard_at = self.clock() if record.get('event') == 'connected' else None
            self.heard_db, self.heard_unread = None, ''
            if record.get('event') != 'connected':
                self._pactor_link()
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
        if 'word' in record:
            word = PACTOR_WORDS[record['word']]
            # The word that takes the turn is the head of a packet.
            self._read(read, 'pactor', word, mark=mark, packet=None if word == 'takes the turn' else False)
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
                self._read(read, 'pactor', what, mark=mark, bytes=None if encrypted else size, encrypted=encrypted)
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
            if keyed is not None and record['outcome'] != 'refused':
                keyed.copy, keyed.text, keyed.readable, keyed.encrypted = copy, text, readable, encrypted
                keyed.what, keyed.note, keyed.due = what, missed or keyed.note, now
                return
            burst = self._here(Burst('tx', at, seconds, 'pactor', what, note=missed, copy=copy,
                                     text=text, readable=readable, encrypted=encrypted, key=key))
            if record['outcome'] != 'refused':
                self._named = [*self._named[-7:], burst]
            self._waiting.append(burst)

    def _carried(self, way, what, data):
        """A packet's name, its text as sent and as the operator reads it."""
        text = data.decode('utf-8', 'replace')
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
            return 'station call' if last.call else what, last.copy, '', None, encrypted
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
            if burst.protocol == 'pactor' and burst.what == 'data':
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
                    until_what=FOLLOWS if moving else GIVING_UP, reads=protocol in ('vara', 'ardop', 'pactor'))

    # -- one tick -------------------------------------------------------------------

    @_apart
    def tick(self, contact):
        """Show what came in since the last tick; `contact` tells the contact as it is now."""
        self.contact = contact()
        for kind, at, fields in self.bursts.take():
            getattr(self, f'_on_{kind}')(at, **fields)
        now = self.clock()
        if self.receiving is not None and now - self.receiving > RECEIVING_S + self.contact.get('behind', 0):
            self.receiving = None
        if not (self.contact.get('linked') or self.contact.get('calling')):
            self._tries.clear()
        for read in [r for r in self._reads if now >= r.due and self.receiving is None]:
            self._reads.remove(read)
            self._waiting.append(read)
        # In the order they were on the air: a burst still being read holds the later ones.
        self._waiting.sort(key=lambda burst: burst.at)
        while self._waiting and now >= self._waiting[0].due:
            self._show(self._waiting.pop(0))
        if self._run_since is not None and now - self._run_since >= RUN_S:
            self._sum_up()
            self._seen.clear()
            self._run_since = None
        self.status = self._status(now)

    @_apart
    def refresh(self, contact):
        """The status again, once the chat has acted on what the same tick brought."""
        self.contact = contact()
        self.status = self._status(self.clock())

    def _on_key(self, at, *, protocol, about):
        # What was being received ends with its `heard`, which can come after this.
        self.sending = self._here(Burst('tx', at, protocol=protocol, what=self._ours(protocol, about)[0]))
        if protocol == 'vara' and self.sending.what in ANSWERED:
            self._unnamed(at, protocol, ANSWERED[self.sending.what])

    def _on_unkey(self, at, *, protocol, about, seconds, cut, unkeyed, note='', key=None):
        # The rig can be on its next frequency by now.
        keyed, self.sending, self.sent_at = self.sending, None, at
        # AT comes once the key is proven up, which can be long after the burst ended.
        start = at - seconds if keyed is None else keyed.at
        if protocol == 'pactor':
            # Its own record names the packet, and may have come first.
            if not any(shown.same_key(start, key) for shown in self._named):
                self._waiting.append(self._here(Burst('tx', start, seconds, protocol, due=self.clock() + NAMED_S,
                                                      note='cut short' if cut else '', key=key)))
            return
        what, count, copy = self._ours(protocol, about, keyed=True)
        burst = Burst('tx', start, seconds, protocol, what, bytes=count, copy=copy,
                      note=note or 'cut short' if cut or note else 'unkey not confirmed' if unkeyed is False else '')
        if what == 'data' and copy == 1 and count is not None:
            burst.text = self._take_text(count)
        elif what == 'control' and protocol == 'vara':
            burst.due = self.clock() + SENT_S
        self._here(burst)
        if keyed is not None:
            burst.place, burst.dial_hz = keyed.place, keyed.dial_hz
        self._waiting.append(burst)

    def _on_sent(self, at, *, said):
        burst = next((b for b in self._waiting if b.direction == 'tx' and b.what == 'control'), None)
        if burst is not None and (what := name(VARA, said)) in (
                'confirms the link', 'acknowledged', 'asks for the turn', 'idle'):
            burst.what, burst.due = what, 0.

    def _on_failed(self, at, *, error):
        raise RuntimeError(error)

    def _on_rise(self, at):
        self.receiving = at

    def _on_heard(self, at, *, seconds, db):
        self.receiving = None
        burst = self._here(Burst('rx', at, seconds, db=db, answer=self._answers(at, seconds),
                                 due=self.clock() + (PROBE_READ_S if self._like_a_probe(seconds) else READ_S)
                                 + self.contact.get('behind', 0)))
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
        if (self.contact.get('protocol') == 'pactor' and head is not None and head.what is None and head.db is not None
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
        if protocol == 'vara':
            if UNREAD.search(said):
                return
            what = vara_says(said.removeprefix('rx '))
        else:
            what = name(ARDOP, said) or said
            if not ok:
                what = f'{what}, damaged'
            if what == 'call' and caller:
                what = f'{caller} calls {target}'
        if what in ('acknowledged', 'gives the turn'):
            self._tries.pop('data', None)
        self._read(at, protocol, what, bytes=bytes if what == 'data' else None)

    # -- bursts ---------------------------------------------------------------------

    def _ours(self, protocol, about, *, keyed=False):
        """What we send, its bytes and which copy it is."""
        kind, count = about.get('packet_kind') or '', about.get('payload_bytes')
        if protocol == 'ident':
            if kind == 'unproto':
                return f'PACTOR unproto ID {about["call"]}', None, 1
            return f'Morse ID {self.contact.get("identity", "")}'.strip(), None, 1
        what = name(VARA if protocol == 'vara' else ARDOP, kind) or kind or 'transmission'
        if attempt := about.get('attempt'):
            self._tries['data'] = None, attempt, count
            return what, count, attempt
        if what not in ('call', 'data'):
            return what, None, 1
        # An even and an odd ARDOP frame are two blocks; a repeat keeps its twin.
        key = (about.get('over_id') if protocol == 'vara' else kind) if what == 'data' else self.contact.get('peer')
        last, copy, size = self._tries.get(what, (None, 0, None))
        if key != last or what == 'data' and not (about.get('retry') or protocol != 'vara' and size == count):
            copy = 0
        elif count is None:
            count = size
        if keyed:
            self._tries[what] = key, copy + 1, count
        return what, count if what == 'data' else None, copy + 1

    def _take_text(self, count):
        """The queued text a data burst of `count` bytes carries, when it is exactly that."""
        for n in range(1, len(self._queued) + 1):
            if sum(len(frame_message(text)) for text in self._queued[:n]) == count:
                taken, self._queued = self._queued[:n], self._queued[n:]
                return ' '.join(taken)
        return ''

    def _here(self, burst):
        burst.place, burst.dial_hz = self.contact.get('place', ''), self.contact.get('dial_hz')
        return burst

    def _read(self, at, protocol, what, *, text='', readable=None, bytes=None, note='', packet=None, mark='',
              encrypted=False):
        """A modem read a burst, at the MARK that AT is."""
        read = self._here(Burst('rx', at, None, protocol, what, text=text, readable=readable, bytes=bytes, note=note,
                                packet=packet, mark=mark, encrypted=encrypted, due=self.clock() + BURST_S))
        burst = next((b for b in reversed(self._recent) if self._fits(b, read, 2.5 if b in self._waiting else 1)), None)
        if burst is not None and (burst in self._waiting or burst.what is not None and not note):
            self._join(burst, read)
        elif self._reads and abs(self._reads[-1].at - at) < .6 and None in (self._reads[-1].packet, packet):
            self._join(self._reads[-1], read)
        else:
            self._reads.append(read)

    def _unnamed(self, at, protocol, what):
        """Name the burst just before AT that no modem reported, if there was one."""
        if (self.receiving is not None and at - self.receiving > 0
                or any(b.direction == 'rx' and b.what is None and 0 <= at - b.end < BURST_S for b in self._waiting)):
            if not any(abs(read.at - at) < .6 for read in self._reads):
                self._read(at, protocol, what)

    def _join(self, burst, read):
        """What a modem read goes with the burst it read it from; the first name stands."""
        burst.protocol = burst.protocol or read.protocol
        # A PACTOR-4 body is read after the break-in word it begins with, ARDOP Burst data after its answer.
        burst.what = read.what if read.protocol != 'vara' and read.what in ('data', 'station call') else burst.what or read.what
        burst.bytes = burst.bytes or read.bytes
        burst.encrypted = burst.encrypted or read.encrypted
        if not burst.text:
            burst.text, burst.readable = read.text, read.readable
        burst.note = burst.note or read.note
        burst.packet = read.packet if burst.packet is None else burst.packet
        self._heard(burst)
        if burst in self._waiting:
            burst.due = min(burst.due, self.clock() + TEXT_S)

    def _heard(self, burst):
        """Keep the latest burst from the channel for the status line."""
        if self.contact.get('linked') and burst.end >= (self.heard_at or 0):
            self.heard_at, self.heard_unread = burst.end, _unread(burst) if self.contact.get('reads') else ''
            self.heard_db = burst.db if burst.db is not None else self.heard_db

    def _show(self, burst):
        linked = self.contact.get('linked')
        if burst.direction == 'rx':
            self._heard(burst)
            if burst.what == 'data':
                mine = [text for at, text in self._texts if at >= burst.at]
                burst.text = burst.text or ' '.join(mine)
                self._texts.clear()
            self._unread = 0 if burst.what else self._unread + 1
        self.emit('burst', direction=burst.direction, at=round(burst.at, 2), seconds=burst.seconds,
                  protocol=burst.protocol or self.contact.get('protocol'), dial_hz=burst.dial_hz,
                  what=burst.what, bytes=burst.bytes, copy=burst.copy, db=burst.db, text=burst.text or None,
                  encrypted=burst.encrypted or None, note=burst.note or None)
        key = burst.direction, burst.what, burst.note
        routine = (burst.what in ROUTINE and not burst.note or burst.note.startswith('not sent')
                   or (burst.what or '').startswith('call to ')
                   or burst.what is None and burst.direction == 'rx' and self._unread > UNREAD_SHOWN)
        line = self.burst_line(burst)
        if routine and key in self._seen:
            self._held.append((key, line))
        else:
            self._sum_up()
            if routine:
                self._seen.add(key)
                self._run_since = self._run_since or self.clock()
            else:
                self._seen.clear()
                self._run_since = None
            self._tell(line)
        if linked and burst.direction == 'rx':
            if self._unread == UNREAD_SHOWN and not self._told and self.contact.get('reads'):
                self._told = True
                self.say(f'{UNREAD_SHOWN} bursts in a row heard while linked with {self.contact["peer"]}, none read')
            elif burst.what:
                self._told = False

    def _tell(self, line):
        (self.say if self.verbose() else self.log)(line)

    def _sum_up(self):
        """The routine traffic held back since the last line: all of it when short, else counted."""
        held, self._held = self._held, []
        if len(held) <= RUN_SHOWN:
            for _, line in held:
                self._tell(line)
            return
        parts = ', '.join(f'{what or "not read"} {note or ("sent" if way == "tx" else "heard")} x{n}'
                          for (way, what, note), n in Counter(key for key, _ in held).items())
        self._tell(f'{held[0][1][:8]}   more of the same: {parts}')

    def burst_line(self, burst):
        sent = burst.direction == 'tx'
        what = burst.what
        if what is None:
            what = 'transmission' if sent else 'answer' if burst.answer else 'heard'
        elif burst.bytes:
            what += f' {burst.bytes} bytes'
        if peer := self.contact.get('peer'):
            if sent and what == 'call':
                what += f' {peer}'
            elif not sent and burst.what and self.contact.get('linked'):
                what = f'{peer}: {what}'
        facts = [what]
        if burst.encrypted:
            facts.append('encrypted')
        if burst.copy > 1:
            facts.append(f'try {burst.copy}')
        if burst.seconds is not None:
            facts.append(f'{burst.seconds:.1f} s')
        if burst.db is not None:
            facts.append(f'{burst.db:+d} dB')
        line = f'{clock_text(burst.at)} {">" if sent else "<"} {burst.place}  ' + ', '.join(facts)
        if burst.what is None and not sent and self.contact.get('reads'):
            line += ', not read'
        if burst.note:
            line += f'; {burst.note}'
        if text := burst.text if burst.readable is None else burst.readable:
            text = text.replace('\r', '').replace('\n', ' ').strip()
            line += ': ' + (text if len(text) <= 160 else text[:157] + '…')
        return line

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
        elif c.get('pending'):
            copy = self._tries.get('data', (None, 1))[1]
            again = f', try {copy}' if copy > 1 else ''
            # PACTOR's count is in blocks of its queue.
            size = '' if c.get('protocol') == 'pactor' else f' {c["pending"]} bytes'
            doing = doing or f'sending{size}{again}'
        elif not doing and c.get('calling') and 'call' in self._tries:
            doing = f'try {self._tries["call"][1]}'
        busy = sending is not None and sending.what == 'data'
        parts.append(doing or ('idling' if c.get('linked') and not busy else ''))
        air = (f'transmitting {_told(sending.what)}'.removesuffix(' transmission') if sending is not None else
               'transmitting' if c.get('keyed') else 'receiving' if self.receiving is not None else 'quiet')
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
    air = Air(bursts, say=lambda text: session.say(text), log=lambda text: session.log(text), emit=told,
              verbose=lambda: session.verbose)

    def emit(kind, /, **record):
        air.event(kind, dict(record, protocol=protocol))
        told(kind, **record)

    def plain():
        session.operator.bursts = session.operator.steady = False
    session.emit, air.stopped = emit, plain
    session.air, session.air_protocol, session.operator.bursts = air, protocol, True
    return air


def status_line(status, now):
    """The status in one line, its ages and countdowns as of `now`."""
    if not status:
        return ''
    parts = list(status['text'])
    if key := status.get('transmission'):
        parts.insert(1, f"{status['air']} {transmitting(now - key[0], key[1])}")
    else:
        parts.append(status['air'])
    ago = None if status['heard_at'] is None else max(0, round(now - status['heard_at']))
    if ago is not None:
        level = '' if status['heard_db'] is None else f' {status["heard_db"]:+d} dB'
        parts.append(f'nothing heard for {ago} s' if ago >= SILENT_S else
                     f'last heard {ago} s ago{level}' + (f', {status["heard_unread"]}' if status['heard_unread'] else ''))
    left = 0 if status['until'] is None else round(status['until'] - now)
    # A contact in good order is not counted down.
    if left > 0 and (ago is None or ago >= SILENT_S or status['until_what'] == FOLLOWS):
        parts.append(f'{status["until_what"]} {left} s')
    if status['behind'] is not None:
        parts.append(f'{status["behind"]} s behind')
    return ' | '.join(parts)
