# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CHAT records, calls and connected sessions."""
from __future__ import annotations

from collections import deque
import codecs
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
import json
from queue import Empty, SimpleQueue
import re
import select
import socket
import sys
import time
import uuid
from typing import Callable, Protocol

from ..ax25 import kiss
from .beacon_hop import LEAST_INTERVAL_MINUTES, BeaconHop, band_number
from . import chat_help, games, longpath
from ..mailroom.chat import ChatRows
from .chat_channels import CALLING_HZ, MODES, widths
from .game_desk import GameDesk
from .peer import BANNER, PACKET, DIALECTS, PROMPT, Peer, counted, readable
from .report_talk import ReportTalk
from .chat_heard import Observation, MonitorHeard, form_of, listening_dial, mark, validate as validate_heard
from .quiet_session import refuses
from ..core import quiet
from ..core.locator import GRID, grid_miles
from ..core.beacon_services import SERVICE_BITS, SERVICE_LETTERS, services, status_letter
from ..core.config import clamp_power
from ..core.occupied import occupied_hz
from ..core.regulatory import Emission, NotPermitted
from ..core.contact_end import REPORT_HINT
from ..core.progress import elapsed
from ..core.session_transcript import Said
from ..core.progress import Receipts


@dataclass(frozen=True)
class Tag:
    wire: str
    emit: bool = False


VALUE_TAGS = ('NAME', 'QTH', 'LOC', 'EM', 'FC', 'SBJ', 'MSG', 'Q', 'QF', 'S', 'GW', 'GWM')
BARE_TAGS = ('AWQ', 'DISC', 'ER', 'INFO', 'QSYR', 'QSYJ', 'QJO', 'SPJ', 'SM', 'SMR', 'TL', 'VSI', 'VW',
             'SMF', 'SMFP', 'VRPJ', 'AWAY', 'BLR', 'LHR')
READ_VALUE_TAGS = ('SP', 'CB', 'P', 'PM', 'PU')
TAGS = {name: Tag(f'<{name}>') for name in (
    'RIG', 'ANT', 'CALL', 'VER', 'LHE', 'FSR', 'QSYU', 'QSYD', 'QSF', 'SND', 'SNRR', 'LHJ', 'VRP',
    'IE', 'AE', 'SPR', 'S:A', 'S:E', 'S:N', '/QSYF', 'E', 'EA', 'EJ', 'PR', 'PJ', 'PA', 'PE')}
TAGS.update({name: Tag(f'<{name}:value>', True) for name in VALUE_TAGS})
TAGS.update({name: Tag(f'<{name}>', True) for name in (*BARE_TAGS, 'QSYF')})
TAGS['R'] = Tag('<R±NN>', True)
TAGS['&IT&'] = Tag('&IT&', True)


@dataclass(frozen=True)
class Text:
    raw: str
    tag: str | None = None
    value: str | None = None


class TextParser:
    """Incremental, lossless text/token split; unknown markup stays visible."""

    def __init__(self):
        self.pending = ''

    def feed(self, text: str, *, final=False) -> list[Text]:
        self.pending += text
        result = []
        while self.pending:
            starts = [i for i in (self.pending.find('<'), self.pending.find('&')) if i >= 0]
            start = min(starts) if starts else len(self.pending)
            if start:
                result.append(Text(self.pending[:start]))
                self.pending = self.pending[start:]
                continue
            if self.pending.startswith('&'):
                if self.pending.startswith('&IT&'):
                    result.append(Text('&IT&', '&IT&'))
                    self.pending = self.pending[4:]
                elif '&IT&'.startswith(self.pending) and not final:
                    break
                else:
                    result.append(Text(self.pending[0]))
                    self.pending = self.pending[1:]
                continue
            end = self.pending.find('>')
            if end < 0:
                if final or len(self.pending) > 4096:
                    result.append(Text(self.pending))
                    self.pending = ''
                break
            raw, self.pending = self.pending[:end + 1], self.pending[end + 1:]
            name, sep, value = raw[1:-1].partition(':')
            if sep and (name in VALUE_TAGS or name in READ_VALUE_TAGS) and value:
                result.append(Text(raw, name, value))
            elif re.fullmatch(r'<R[+-][0-9]{2}>', raw):
                result.append(Text(raw, 'R', raw[2:-1]))
            else:
                result.append(Text(raw, raw[1:-1] if raw[1:-1] in TAGS else None))
        return result


def emit_tag(name: str, value: str | int | None = None, *, direction_tags=False) -> str:
    # A bare <Q> announces present and auto-QSY-ready;
    # AWQ additionally announces away and can trigger the peer's VMail UI.
    if direction_tags and name in ('QSYD', 'QSYU') and value is None:
        return TAGS[name].wire
    if name == 'QSYF':
        if (not re.fullmatch(r'[0-9]+', str(value))
                or not 0 < int(value) < 10**12):
            raise ValueError('QSYF requires a positive frequency of at most 12 digits')
        return f'<QSYF>{int(value):012d}</QSYF>'
    if name == 'Q' and value is None:
        return '<Q>'
    if name in VALUE_TAGS and value is not None:
        value = str(value)
        if not value or any(c in value for c in '<>\r\n'):
            raise ValueError('a tag value cannot contain < or >')
        if name == 'Q' and not re.fullmatch(r'-?[0-9]+', value):
            raise ValueError('Q requires a decimal offset in tens of Hz')
        if name == 'QF' and (not re.fullmatch(r'[0-9]+', value) or int(value) <= 0):
            raise ValueError('QF requires a positive decimal frequency in Hz')
        return f'<{name}:{value}>'
    if name == 'R' and value is not None:
        if isinstance(value, int):
            value = f'{value:+03d}'
        if re.fullmatch(r'[+-][0-9]{2}', str(value)):
            return f'<R{value}>'
    if value is None and name in (*BARE_TAGS, '&IT&'):
        return TAGS[name].wire
    raise ValueError(f'Cannot send CHAT tag {name!r} in this form')


def snr_report(snr: float | None) -> str:
    """Our `<R±NN>` for the peer, or '' before the modem has measured it."""
    # Clamp only the report. Keep the measured value for diagnostics.
    return '' if snr is None else emit_tag('R', max(-99, min(99, round(snr))))


def opening_text(call: str, report: str) -> str:
    """The CHAT opening line: `de CALL <R±NN>`."""
    return f'de {call} {report}' if report else f'de {call}'


def frame_message(text: str, *, octets=False, limit=None) -> bytes:
    content = text.encode('utf-8')
    if limit is not None and len(content) > limit:
        raise ValueError('encoded text exceeds wire profile limit')
    size = len(content) if octets else utf16_units(text)
    return str(size).encode('ascii') + b' ' + content


def utf16_units(text: str) -> int:
    return sum(2 if ord(char) > 0xFFFF else 1 for char in text)


def profile_text(profile):
    """The opening's profile record. A literal backslash-n in a field breaks the line: the tag
    keeps the first line and the rest follow it, CR LF apart, as PACTOR profiles carry them."""
    lines = []
    for name in ('NAME', 'QTH', 'LOC'):
        if value := profile.get(name):
            first, *rest = value.split('\\n')
            lines += [emit_tag(name, first)] if first.strip() else []
            lines += [line for line in rest if line.strip()]
    return '\r\n'.join(lines)


#: A profile record opens with a valued tag, as <NAME:...> or <GPS:...>.
PROFILE_RECORD = re.compile(r'<[A-Z]+:')

#: How long text without a line end waits for the rest of its line; a VARA frame is about 5 s.
PROMPT_QUIET_S = 6
#: How long a count may wait for the rest of the chat record it seems to open.
RECORD_QUIET_S = 20

#: Where a delivery can start a new framed message after rejected bytes.
FRAME_START = re.compile(rb'[0-9]{1,9} ')
COUNT_PREFIX = re.compile(rb'[0-9]+(?: |$)')


OCTET_PADDING = re.compile(rb"(?:[\r\n ]|~#)*")


class MessageParser:
    """Count UTF-16 units or octets. Octet records accept a trailing ~# inside or outside the count."""

    def __init__(self, *, octets=False):
        self.pending = bytearray()
        self.octets = octets

    def progress(self, start):
        if self.octets:
            return len(self.pending) - start
        decoder = codecs.getincrementaldecoder('utf-8')('strict')
        return utf16_units(decoder.decode(bytes(self.pending[start:]), final=False))

    def _end(self, start, size, final):
        if self.octets:
            return start + size if start + size <= len(self.pending) else None
        decoder = codecs.getincrementaldecoder('utf-8')('strict')
        units, end = 0, start
        while units < size and end < len(self.pending):
            try:
                chars = decoder.decode(bytes((self.pending[end],)), final=False)
            except UnicodeDecodeError as error:
                raise ValueError('Invalid CHAT UTF-8') from error
            units += utf16_units(chars)
            end += 1
        if units < size and not final:
            return None
        if units != size or decoder.getstate()[0]:
            raise ValueError('Invalid CHAT message length')
        return end

    def feed(self, chunk: bytes, *, final=False, allow_text=False) -> list[bytes]:
        self.pending.extend(chunk)
        result, at = [], 0
        while at < len(self.pending):
            if self.octets:
                at = OCTET_PADDING.match(self.pending, at).end()
            header = FRAME_START.match(self.pending, at)
            if header is None:
                tail = self.pending[at:]
                if (not tail or len(tail) <= 9 and tail.isdigit()
                        or self.octets and (tail == b'~' or result)
                        or allow_text and result and not COUNT_PREFIX.match(tail)):
                    break
                raise ValueError('Invalid CHAT message length')
            size = int(header[0])
            if size > 1_000_000:
                raise ValueError('CHAT message exceeds receive limit')
            start = header.end()
            end = self._end(start, size, final)
            if end is None:
                break
            content = bytes(self.pending[start:end])
            result.append(content.removesuffix(b'~#') if self.octets else content)
            at = end
        del self.pending[:at]
        return result


#: Two CQs on the calling frequency, ten seconds apart.
CQ_FRAMES = 2
CQ_PERIOD_S = 10.0
#: Default session ID interval and spacing of retries after a failed CW ID.
ID_INTERVAL_S = 600.0
CLOSING_ID_S = 30.
#: Retry a refused ID on its transmit dial, less often after ID_STAY_S.
ID_RETRY_S, ID_STAY_S, ID_REFUSED_S = 1.0, 5.0, 10.0
# The CW ID holds the modem lock, so a frame still in the host queue cannot key
# over it; this only lets a frame about to key go first, as long as any keyed frame.
KISS_SUBMISSION_TIMEOUT_S = 20.0
#: VARA HF widths in CQ code order.
BANDWIDTHS = widths('vara')
DEFAULT_BW = 500
#: Allow the turn, a request and grant, the farewell and one retry.
FAREWELL_IDLE_S = 25
#: Narrow CHAT slots, independent of call width.
SLOT_OFFSETS = (-3750, -3000, -2250, -1500, -750, 750, 1500, 2250, 3000, 3750)
SNIFF_S = 5
#: Wait for a caller and allow a call already in progress to finish.
SLOT_WAIT_S = 120
LINK_SETUP_S = 30
#: A heard CQ older than this is answered with a warning: its caller returned to the
#: calling frequency long ago.
HEARD_STALE_S = 15 * 60
#: A robust lead's message line waits this long for the P1 copy that follows it.
MESSAGE_HOLD_S = 20
#: A lead and a P1 copy of one sender, addressee and body this close together are one message.
MESSAGE_COPY_S = 30
#: Count from the last beacon sent.
BEACON_MIN = 15
BEACON_CLEAR_S = 5
BEACON_LIFETIME_S = 24 * 60 * 60
#: Ordinary CQ retry quiet time; beacon timing is independently named above.
#: A beacon or relay waits for 5 s of clear channel.
CLEAR_S = 5
#: Kestrel waits eight seconds after a request unkeys before retrying, so the last
#: request keyed before the deadline is heard out that long; a key that never drops
#: still ends the attempt CONNECT_GRACE_S past the deadline.
CONNECT_REPLY_S = 8
#: A caller this station does not answer repeats its request for a minute or so.
TOO_WIDE_S = 60
#: The in-process station modem's command-port line before the DISCONNECTED of a link
#: it aborted on an audio capture fault (kestrel/host/station_runtime.py).
CAPTURE_FAULT = 'VARA link ended by a capture fault ('
#: A host can confirm an abort while the station runtime is still keying the burst
#: (or CW ID) it started before the abort; the readback drops when that key ends.
#: Longer than any single key the runtime starts; a line still HIGH after it is stuck.
UNKEY_SETTLE_S = 5.0
#: And past the end that the rig gives the transmission on the air.
UNKEY_MARGIN_S = 1.0
#: Give the acceptance time to reach the inviter before moving.
QSY_COUNTDOWN_S = 10
#: Listening time with nothing heard that says an inviter moved without our acceptance.
QSY_GONE_S = 6
#: How long the new dial is then listened to before we key on it, and the longest it is given to
#: clear. A PACTOR link that keys nothing ends itself soon after.
QSY_LISTEN_S, QSY_HUSH_S = 3.5, 8
#: How long an inviter waits on the new dial for its partner before going back to
#: the calling dial with the link kept.
QSY_BACK_S = 35
RETUNE_WAIT_S = 10     # a linked retune waits this long for a gap between keyings
#: How long a caller that follows QSY waits on the calling dial for an
#: invitation before it opens there instead.
QSY_INVITE_S = 20
QSY_READINESS = 'waiting for peer auto-QSY readiness (<AWQ> or <Q>)'
QSY_DRAINING = 'waiting for local delivery'
QSY_INVITED = 'waiting for a peer QSY invitation'
QSY_INVITING = 'waiting for invitation delivery'
QSY_LISTENING = 'listening on the invited frequency'
#: How long a record may be arriving before its progress shows, and how often it updates.
RECEIVING_S = 5
#: How many slots either side of the calling dial a follower goes; past that, <QJO>.
QSY_RANGE_SLOTS = 5
CONNECT_GRACE_S = 30
#: Rank, services, locator and call. Fixed-length fields pad with spaces.
BEACON_TEXT = re.compile(r'(2[01][A-Z])([A-R]{2}[0-9]{2}[A-Xa-x]{2})([A-Z0-9]{3,7}) *')
BEACON_KISS = 2
BEACON_CHARS = 20
#: An AWAY link on the calling frequency is limited to 5 min.
AWAY_LINK_S = 5 * 60
#: What ends a message typed to a BBS.
MESSAGE_END = '/ex'
#: Seconds before the calling-frequency limit at which the operator is warned.
CALLING_WARNINGS_S = (60, 30)
#: What /follow replays of a channel's QSO when it starts.
REPLAY_S = 120
#: How soon after a link its lines may come again on the next, and what it did not deliver still goes out.
AGAIN_S = 5 * 60
#: A report of the bytes the modem holds counts what was added this long before it, or stands this long.
REPORT_S = 2
REPLAY_LINES = 200
#: The VMail cap: 500 characters; peers before V8.0.6 stop at 350 at 500 Hz.
VMAIL_MAX = 500
DEFAULT_AWAY = 'Away from the station; please leave a VMail.'
#: The default where the link's dialect carries no VMail, so none is offered.
AWAY_WITHOUT_VMAIL = 'Away from the station.'


class SlotCodec:
    """CQ suffix IDs for the production mapping; 9 denotes a beacon on the CF."""

    source = 'P1 suffix/physical-slot pairs; production mapping'
    slots = (*range(1, 6), *range(11, 16))

    def offset_hz(self, slot: int, step: int = 750) -> int:
        if slot not in self.slots:
            raise ValueError('Slot ID must be 1–5 (below CF) or 11–15 (above CF)')
        return (-slot if slot < 10 else slot - 10) * step

    def cq_command(self, call: str, slot: int, bandwidth: int = DEFAULT_BW) -> str:
        self.offset_hz(slot)
        if bandwidth not in BANDWIDTHS:
            raise ValueError('CHAT CQs over VARA carry 500, 2300 or 2750 Hz')
        base = base_call(call)
        return f'CQFRAME {base}-{slot} {bandwidth}'

    def decode(self, call: str) -> tuple[str, int | None]:
        base, sep, suffix = callsign(call).rpartition('-')
        if not sep or not suffix.isdigit():
            raise ValueError('CQ has no slot suffix')
        slot = int(suffix)
        if slot == 9:
            return base, None
        self.offset_hz(slot)
        return base, slot


DEFAULT_CODEC = SlotCodec()


class EvidenceMissing(ValueError):
    pass


def slot_frequency(band: int, slot: int, codec: SlotCodec | None = DEFAULT_CODEC) -> int:
    if codec is None or not codec.source:
        raise EvidenceMissing('A CHAT slot plan is required')
    offset = codec.offset_hz(slot)
    if offset not in SLOT_OFFSETS:
        raise ValueError('A slot must be one of the ten 750 Hz offsets')
    return CALLING_HZ[band] + offset


def callsign(call: str) -> str:
    call = call.upper()
    if not re.fullmatch(r'[A-Z0-9/-]+', call):
        raise ValueError('Expected a callsign of letters, digits, / and -')
    return call


def canonical_call(call: str) -> str:
    call = callsign(call)
    match = re.fullmatch(r'(.+)-([0-9]{1,2})', call)
    if match:
        return match[1] + (f'-{int(match[2])}' if int(match[2]) else '')
    return call


def base_call(call: str) -> str:
    return re.sub(r'-[0-9]{1,2}$', '', callsign(call))


#: What a PACTOR `/call` or `/answer` may add: the highest level the link may reach, and how it is placed.
LEVELS = {'p1': 1, 'p2': 2, 'p3': 3, 'p4': 4}
VARIANTS = ('normal', 'robust', 'longpath')
CALL_OPTIONS = '[p1|p2|p3|p4] [normal|robust|longpath]'


def call_options(words):
    """`words` without the PACTOR call options among them, in any order: (words, level, variant, type4).

    `type4` is an EXPERIMENT KNOB for the NC3Z A/B, to be removed or adopted after it:
    the call's P3 entry declares data type 4 (PMC German) as KJ5XF's stock entry does. It stays out of the help."""
    level = variant = None
    type4 = False
    rest = []
    for word in words:
        if word.lower() in LEVELS and level is None:
            level = LEVELS[word.lower()]
        elif word.lower() in VARIANTS and variant is None:
            variant = word.lower()
        elif word.lower() == 'type4':
            type4 = True
        else:
            rest.append(word)
    return rest, level, variant, type4


def spoken_options(level, variant, type4=False):
    """The options as `/call` and `/answer` take them: ' p1 robust'."""
    return ''.join(f' {word}' for word in (level and f'p{level}', variant, type4 and 'type4') if word)


@dataclass(frozen=True)
class Event:
    kind: str
    raw: str
    sequence: int | None = field(default=None, compare=False)
    generation: int | None = field(default=None, compare=False)
    diagnostic: bool = field(default=False, compare=False)
    recording_id: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Identification:
    """CW completion evidence captured while the keyer excludes modem sends.

    The transmission count uses the attachment's PTT ON reporting order.
    """
    unkey_confirmed: bool
    transmissions: int
    succeeded: bool = True
    #: Why the station declined to key it. Nothing went out, and it is still owed.
    refused: str | None = None
    #: The contact it would have keyed over. Nothing went out, and it is still owed.
    held: str | None = None


class HostError(RuntimeError):
    pass


class Unlent(HostError):
    """The arbiter is keying or holding for someone: the rig is fine, the move waits."""


class Unsupported(HostError):
    pass


class Rejected(Unsupported):
    pass


class Occupied(Unsupported):
    """The channel was busy before the frame keyed; nothing went out."""

    def __init__(self, text, *, holder=None):
        super().__init__(text)
        #: What the station itself heard there, in words.
        self.holder = holder


def vara_answer_limit(cfg, dial):
    """A refusal at every width gives no further limit from the band rules."""
    limit = vara_answer_width(cfg)
    if dial is not None and (profile := getattr(cfg, 'profile', None)) is not None:
        for width in reversed(BANDWIDTHS):
            try:
                profile.check(Emission(dial, *occupied_hz('vara', str(width)), technique='vara',
                                       power_w=cfg.declared_power_w), control=cfg.control, responding=True)
            except NotPermitted:
                continue
            return min(width, limit)
    return limit


def vara_answer_width(cfg):
    from .chat_geometry import answer_width
    limit = getattr(getattr(cfg, 'listener', None), 'answer_bw', None)
    ceiling = answer_width(getattr(cfg, 'protocols', {}).get('vara'), limit)
    return max(width for width in BANDWIDTHS if ceiling is None or width <= ceiling)


def vara_width(request, call, limit, warn, *, cfg=None):
    """Set the host widths and return the width it will call at."""
    try:
        separate = request(f'BW{call}MAX{limit}') != 'WRONG'
    except Unsupported:
        separate = False
    if separate:
        if limit < vara_answer_width(cfg):
            warn(f'VARA answers up to {limit} Hz here under the band rules. Calls stay at {call} Hz.')
        return call
    width = min(call, limit)
    if request(f'BW{width}') == 'WRONG':
        raise Unsupported(f'VARA rejected BW{width}')
    if limit < vara_answer_width(cfg):
        warn(f'VARA calls and answers at {width} Hz here under the band rules.')
    elif width < call:
        warn(f'This VARA host also limits calls to {width} Hz.')
    return width


class Client:
    """Single-owner command/data pump. Sockets and readiness are injectable."""
    #: A counted opening can cross our plain greeting.
    greeted = False
    answer_max = max(BANDWIDTHS)
    #: Whether the host sends `SN` lines; the opening report waits for one only then.
    reports_snr = True
    #: How long a call is given before it counts as unanswered.
    connect_timeout_s = 90
    #: When the call being placed ends unanswered, on `clock`.
    call_until = None

    def __init__(self, command, data, kiss_socket=None, *, clock=time.monotonic,
                 ready=None, event: Callable[[Event], None] = lambda event: None, kiss_connect=None,
                 beacon_submit=None, broadcast_submit=None, wire_profile=None, direct=None):
        self.direct = direct
        if direct is not None:
            self.place, self.solicit = direct.call, direct.cq
        self.command_socket, self.data_socket, self.kiss_socket = command, data, kiss_socket
        self._kiss = kiss.Parser()
        self.beacon_submit = beacon_submit
        self.broadcast_submit = broadcast_submit
        self._kiss_connect = kiss_connect
        self._pending_bracket = None
        self.pending_caller = lambda: None
        #: The host's account of the job it just admitted, (what, seconds keyed), or None.
        self.keying = lambda: None
        self._held_text = bytearray()
        self._kiss_brackets = deque(maxlen=4096)
        self._kiss_submissions = []
        self.clock, self.event = clock, event
        self.semantic = lambda kind, **details: None
        self.ready = ready or (lambda sockets, timeout: select.select(sockets, [], [], timeout)[0])
        self._command = bytearray()
        from .wire_profile import VaraWireProfile
        self.wire_profile = wire_profile or VaraWireProfile()
        self.write_admission = lambda: None
        self.chat_link = None
        self._messages = self.wire_profile.parser()
        self.messages = deque(maxlen=4096)
        self.message_sequence = 0
        self.link_message_start = 0
        self.link_generation = 0
        self._outbound_connect_pending = False
        self._connect_deadline = 0.0
        self._connect_keyed = False
        self._connect_listen_end = 0.0
        self._sent_after = None
        self._lines = deque(maxlen=4096)
        self.sequence = 0
        self.transmission_count = 0
        self.connected = False
        self._link_fault = None
        self.busy = None
        self.busy_events = 0
        self.busy_observed_at = None
        #: When the linked station was last heard, on our clock.
        self.heard_at = None
        self.calling = False
        self.listening = False
        self.ptt = False
        self.pending = False
        self.closed = False
        self._resyncing = False
        self.raw_transfer = None
        self.peer_grammar = self.peer_counted = self.terminal_seen = False
        #: The linked station as `peer.Peer`, or None where every link is taken for a CHAT station.
        self.peer = None
        self.introduce = lambda call: None
        #: Who a station taken for a CHAT station is instead, once what it sends shows none.
        self.fallback = None
        #: Records in a row that fill their count and show nothing more.
        self._counts = 0
        #: (the operator's own line or None, its bytes) the modem has not reported delivered,
        #: the lines the last link ended without, and those of them worth sending on the next.
        self._outbox = []
        #: The modem's last report of the bytes it holds and when; when we last added some; and how many
        #: of the first line's have gone.
        self._report, self._added_at, self._gone = (0, 0.0), 0.0, 0
        self.undelivered, self.resend = [], []
        #: Whether the station that `resend` was for reads its text bare, without counts.
        self.resend_bare = False
        #: Whether the last link ended by a goodbye that ran its course.
        self.close_answered = False
        #: When the linked station last sent text or took some of ours.
        self.active_at = self.delivered_at = 0.0
        self._terminal_pending = bytearray()
        self._heard_at = 0.0
        #: `_terminal_pending` is the start of a line of text, not of a possible record.
        self._mid_line = False
        #: A typed line's CR ended the last delivery; an LF opening the next belongs to it.
        self._line_cut = False
        self.decoded_sequence = 0
        self.snr = None
        self.bitrate = None
        self.buffer = 0
        self.buffer_sequence = 0
        self.received = 0
        self._discard_sequence = 0
        self.version = None
        self.bandwidth = self.link_width = None
        self.requested_bandwidth = None  # Kept across a dial with a narrower single-width setting.
        self._width_deferred = False
        self._station_config, self._warn = None, print
        self.data_writer = None
        self._wire_sends = SimpleQueue()
        self._writes = {}
        self._stream_poisoned = False
        self.idcall = None
        # The writer's id for text naming idcall, until the host has it.
        self._id_text = None

    def _event(self, event):
        if self.chat_link is not None:
            self.chat_link.observe(event)
        self.event(event)

    def enable_writer(self):
        """Serialize every data write once interactive application use starts."""
        if self._stream_poisoned:
            raise HostError('Data stream is poisoned; reconnect the host')
        if self.data_writer is None:
            from .data_writer import DataWriter
            self.data_writer = DataWriter(self.data_socket, send=self._write_payload)

    def _write_payload(self, payload):
        # The writer thread leaves presentation and journal callbacks to the owner.
        self._wire_sends.put(Event('tx_record', repr(payload), generation=self.link_generation))
        if self.data_socket is None:
            self.direct.write(payload)
        else:
            self.data_socket.sendall(payload)

    def _publish_wire_sends(self):
        while True:
            try:
                event = self._wire_sends.get_nowait()
            except Empty:
                return
            self._event(event)

    def _poll_writer(self):
        self._publish_wire_sends()
        if self.data_writer is None:
            return
        completions = self.data_writer.poll()
        self._publish_wire_sends()
        for completion in completions:
            record = self._writes.pop(completion.write_id, None)
            if record is None:
                continue
            generation, payload = record
            if completion.disposition == 'unknown':
                self._stream_poisoned = True
            self.semantic('write_completed', write_id=completion.write_id,
                          generation=generation, disposition=completion.disposition)
            if generation != self.link_generation:
                continue
            if self._id_text is not None and self._id_text[0] == completion.write_id:
                (_, submitted), self._id_text = self._id_text, None
                if completion.disposition == 'complete':
                    # Marked where it was submitted: what keyed meanwhile still counts.
                    self._identified_frame(self.identity, 'application text', submitted)
            if completion.disposition == 'complete':
                # Fresh BUFFER evidence must follow known socket completion.
                self._sent_after = self.sequence
                if self.raw_transfer is not None:
                    self.raw_transfer.raw('tx', payload)
            self._event(Event('write_complete', json.dumps(dict(
                write_id=completion.write_id, generation=generation,
                disposition=completion.disposition, after=self.sequence))))

    @classmethod
    def open(cls, host='127.0.0.1', command_port=8300, data_port=8301, kiss_port=None, *,
             connect=socket.create_connection, timeout=5, **kwargs):
        """The optional KISS port is disabled by default; without it the
        session beacons as a CQFRAME."""
        opened = []
        try:
            for port in (command_port, data_port, kiss_port):
                opened.append(connect((host, port), timeout=timeout) if port else None)
        except BaseException:
            for stream in opened:
                if stream is not None:
                    stream.close()
            raise
        return cls(*opened, kiss_connect=(lambda: connect((host, kiss_port), timeout=timeout))
                   if kiss_port else None, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _text(self, chunk=b'', *, final=False):
        if chunk:
            self.active_at = self.clock()
        if (self.chat_link is not None and
                len(self._held_text) + len(self._messages.pending) + len(chunk) > self.wire_profile.max_receive_bytes):
            self.chat_link.connected_loss('receive assembly exceeds wire profile limit')
            return
        bracket = self._pending_bracket
        if bracket is not None and not final and (bracket['kind'] is None
                or bracket['kind'] == 'call' and not self.connected):
            self._read_pending_caller()
            if bracket['kind'] is None or bracket['kind'] == 'call' and not self.connected:
                self._held_text.extend(chunk)
                return
        generation = self.link_generation
        if self.unmarked and self.peer.speaks is PACKET:
            self._typed_lines(chunk, generation)
            return
        if self.unmarked or self.connected and self.fallback is not None:
            self._unmarked_text(chunk, final=final)
            return
        pending = bytes(self._messages.pending) + chunk
        greeted = self.connected and self.greeted
        if self.peer_counted:
            may_type = greeted and not self._messages.pending and not self._resyncing
        else:
            may_type = not self._resyncing or self.terminal_seen
        terminal = (self.connected and may_type
                    and (bool(self._terminal_pending) or pending and not COUNT_PREFIX.match(pending)))
        if terminal and self._messages.pending:
            chunk = pending
            self._messages.pending.clear()
        if self._resyncing and chunk:
            if not terminal and not FRAME_START.match(chunk):
                self._reject('Unframed bytes after a framing error', bytes(chunk), generation)
                return
            self._resyncing = False
        try:
            if terminal:
                messages = self._terminal_records(chunk, final=final)
            elif greeted:
                messages = self._messages.feed(chunk, final=final, allow_text=True)
            else:
                messages = self._messages.feed(chunk, final=final)
        except ValueError as error:
            # Nothing in a feed that broke is trusted: a length that framed a
            # message ahead of the break may be what caused it. A lost modem
            # block leaves the rest of its message unframed; the next delivery
            # that opens with a length header starts a new one.
            rejected = bytes(self._messages.pending)
            self._messages.pending.clear()
            self._resyncing = True
            if final and FRAME_START.match(rejected):
                self._event(Event('incomplete', rejected.decode('utf-8', errors='replace')))
            self._reject(str(error), rejected, generation)
            if self.chat_link is not None and 'exceeds receive limit' in str(error):
                self.chat_link.connected_loss(str(error))
            return
        for content in messages:
            if generation != self.link_generation:
                break
            if self._messages.octets and b'<SM>' in content:
                self._event(Event('rx_record', repr(content), generation=generation))
                try:
                    content.decode('utf-8')
                except UnicodeDecodeError:
                    self._reject('Invalid UTF-8 VMail', content, generation)
                    continue
            text = content.decode('utf-8', errors='replace')
            if greeted and terminal:
                self.peer_counted = self.peer_grammar = False
            # WHY: a complete counted record or a parsed chat tag proves grammar
            # support on this link; ordinary terminal text supplies no such evidence.
            self.peer_counted |= not terminal
            self.peer_grammar |= not terminal or any(p.tag for p in decode_application(text).parts)
            self.terminal_seen |= terminal
            self.decoded_sequence += 1
            self._event(Event('peer_kind', 'chat client' if self.peer_grammar else 'plain terminal',
                              generation=generation))
            self.message_sequence += 1
            sequence = self.message_sequence
            self.messages.append((self.message_sequence, text))
            self._event(Event('message', text, sequence, generation))
            for part in TextParser().feed(text, final=True):
                self._event(Event('tag' if part.tag else 'text', part.raw,
                                 sequence, generation,
                                 diagnostic='<SM>' in text))
        # One read can also hold the line after the last complete record.
        tail = self._messages.pending
        if (greeted and not terminal and messages and generation == self.link_generation
                and tail and not COUNT_PREFIX.match(tail)
                and not getattr(self._messages, 'terminator', b'').startswith(tail)):
            line = bytes(tail)
            tail.clear()
            return self._text(line, final=final)
        # Keep the exact wire fragment in the log before publishing semantic
        # progress, so the latest observation still says the frame is receiving.
        if chunk and self._messages.pending:
            self._event(Event('rx_partial', repr(bytes(self._messages.pending)), generation=generation))
        if (header := FRAME_START.match(self._messages.pending)) and not final:
            got = self._messages.progress(header.end())
            self._event(Event('receiving', f'{got} {header[0][:-1].decode()}',
                              generation=generation))
        if final and self._messages.pending:
            self._event(Event('incomplete', bytes(self._messages.pending).decode('utf-8', errors='replace')))
            self._messages.pending.clear()

    @property
    def unmarked(self):
        """Whether the linked station gets text alone: no counts and no tags."""
        return self.connected and self.peer is not None and not self.peer.speaks.records

    def _typed_lines(self, chunk, generation):
        """Each line a packet caller has finished, an empty one included: it asks a board for the next page."""
        if self._line_cut and chunk.startswith(b'\n'):
            chunk = chunk[1:]
        self._line_cut = chunk.endswith(b'\r')
        *lines, tail = re.split(rb'\r\n|\r|\n', bytes(self._terminal_pending) + chunk)
        self._terminal_pending[:] = tail[-4096:]
        for line in lines:
            if generation != self.link_generation:
                break
            text = ''.join(c for c in line.decode('utf-8', errors='replace').expandtabs() if c.isprintable())
            self.decoded_sequence += 1
            self.message_sequence += 1
            self.messages.append((self.message_sequence, text))
            self._event(Event('message', text, self.message_sequence, generation))

    def _unmarked_text(self, chunk, *, final=False):
        """Text from a station that has sent no CHAT records: whole lines and prompts as
        they are, unless what it sends opens as a chat record."""
        data = bytes(self._terminal_pending) + chunk
        self._terminal_pending.clear()
        if chunk:
            self._heard_at = self.clock()
        if not data:
            return
        if not self._mid_line:
            known = self.peer or self.fallback
            shown = counted(data, self.wire_profile.parser(), self.wire_profile.line_end.encode(),
                            ours=known.probes or known.marked)
            self._counts = self._counts + shown if shown else 0 if shown == 0 else self._counts
            if shown and self._counts > 1:
                if self.fallback is not None:
                    self.fallback = None
                else:
                    self.peer.dialect = 'chat'
                    self._event(Event('dialect', 'chat', generation=self.link_generation))
                self._text(data.lstrip(b'\r\n '))
                return
            if shown is None and not final:
                self._terminal_pending.extend(data)
                return
        if self.fallback is not None:
            self.peer, self.fallback = self.fallback, None
        peer = self.peer
        *lines, tail = re.split(rb'\r\n|\r|\n', data)
        prompt = PROMPT.fullmatch(readable(tail)[0]) is not None and tail.strip() != b''
        if final or prompt or len(tail) > 4096 or tail.rstrip().endswith((b':', b'?')):
            lines.append(tail)
            tail = b''
        self._terminal_pending.extend(tail)
        self._mid_line = bool(tail)
        self.terminal_seen = True
        self.decoded_sequence += 1
        for line in lines:
            text, utf8 = readable(line)
            if utf8:
                peer.charset = 'utf-8'
            shown = 'terminal' if prompt or BANNER.search(text) else 'plain'
            if text and peer.dialect not in ('terminal', shown):
                peer.dialect = shown
                self._event(Event('dialect', shown, generation=self.link_generation))
            if text:
                self.message_sequence += 1
                self.messages.append((self.message_sequence, text))
                self._event(Event('message', text, self.message_sequence, self.link_generation))

    def _quiet_text(self):
        """Show a prompt or a count that nothing has followed."""
        if self._terminal_pending and (self.unmarked or self.fallback is not None):
            if self.clock() - self._heard_at >= (PROMPT_QUIET_S if self._mid_line else RECORD_QUIET_S):
                self._unmarked_text(b'', final=True)

    def _terminal_records(self, chunk, *, final):
        pending = bytes(self._terminal_pending) + chunk
        self._terminal_pending.clear()
        try:
            text = pending.decode('utf-8')
        except UnicodeDecodeError as error:
            if error.reason == 'unexpected end of data' and not final:
                self._terminal_pending.extend(pending)
                return []
            if self.greeted and self.peer_counted:
                self._resyncing = True
            self._reject('Invalid terminal text', pending, self.link_generation)
            return []
        if text.startswith('<') and '>' not in text and len(pending) <= 4096 and not final:
            self._terminal_pending.extend(pending)
            return []
        if (len(pending) > 4096 or any(ord(c) < 32 and c not in '\r\n\t' for c in text)
                or '<' in text and re.search(r'<[^<>]+>', text) is None):
            self._resyncing = True
            self._reject('Invalid CHAT message length', pending, self.link_generation)
            return []
        if chunk:
            self.decoded_sequence += 1
        records = re.split(r'\r\n|\r|\n', text)
        tail = records.pop()
        if tail:
            if not (self.greeted and self.peer_counted) and any(p.tag for p in decode_application(tail).parts):
                records.append(tail)
            else:
                self._terminal_pending.extend(tail.encode('utf-8'))
        if final:
            self._terminal_pending.clear()
        return [record.encode('utf-8') for record in records if record]

    def _reject(self, reason, rejected, generation):
        self._event(Event('peer_protocol_error', json.dumps({
            'reason': reason, 'generation': generation, 'bytes': len(rejected),
            'hex': rejected[:4096].hex(), 'truncated': len(rejected) > 4096})))

    def quiet_s(self, *, sent=False):
        """Seconds since the link last carried a byte, or with `sent` one of ours; 0 while ours still wait."""
        if self.buffer or self.data_writer is not None and self.data_writer.pending:
            return 0
        return self.clock() - max(self._added_at, self.delivered_at if sent else self.active_at)

    def wait_message_steps(self, predicate, *, after, timeout=30, moving=False):
        """With `moving` the time runs from the last byte the link carried, not from now."""
        end = self.clock() + timeout
        while True:
            for seq, text in self.messages:
                if seq > after and predicate(text):
                    return text
            if not self.connected or self.closed:
                raise HostError('Link ended during application exchange')
            if moving:
                end = max(end, self.clock() - self.quiet_s() + timeout)
            remaining = end - self.clock()
            if remaining <= 0:
                raise TimeoutError('peer application response timed out')
            yield min(remaining, .1)

    def wait_message(self, predicate, *, after, timeout=30):
        return self.finish(self.wait_message_steps(predicate, after=after, timeout=timeout))

    def drain_steps(self, *, timeout=30, cancelled=lambda: False):
        """Done once the last send is delivered and the key is up."""
        after, end = self._sent_after, self.clock() + timeout
        delivered = after is None and not (self.data_writer and self.data_writer.pending)
        while True:
            if cancelled():
                return
            if self._stream_poisoned:
                raise HostError('Data write has unknown extent; framed stream is poisoned')
            if self._sent_after != after:
                after = self._sent_after
                delivered = after is None
            writing = bool(self.data_writer and self.data_writer.pending)
            if after is not None and self._discard_sequence > after:
                raise HostError("Transmit queue cleared without delivery confirmation")
            if writing:
                delivered = False
            elif not delivered:
                lines = self.since(after)
                delivered = 'DISCONNECTED' in lines or ('BUFFER 0' in lines and self.buffer == 0)
            elif not (self.ptt or self.pending):
                break
            if self.clock() >= end:
                raise TimeoutError('Peer has not acknowledged the last over' if not delivered
                                   else 'Host did not become unkeyed')
            yield .1
        if not self.connected:
            raise HostError('Link ended before delivery')
        self._sent_after = None

    def drain(self, *, timeout=30):
        self.finish(self.drain_steps(timeout=timeout))

    def close(self, *, deadline=None):
        if self.closed:
            return
        self.closed = True
        if self.data_writer is not None:
            if deadline is None:
                self.data_writer.close()
            else:
                self.data_writer.close(timeout=max(0, min(.1, deadline - time.monotonic())))
        try:
            for stream in (self.command_socket, self.data_socket, self.kiss_socket):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
        finally:
            self._publish_wire_sends()
            self._pending_bracket = None
            self._held_text.clear()
            self._text(final=True)

    def _retire_link_messages(self):
        """Retire complete and partial application evidence with its link."""
        self._text(final=True)
        self.messages.clear()
        self.peer_grammar = self.peer_counted = self.terminal_seen = False
        self._terminal_pending.clear()
        self._outbox, self._report, self._gone = [], (0, self.clock()), 0
        self.peer, self.fallback, self._counts = None, None, 0
        self._mid_line = False
        self.link_message_start = self.message_sequence
        self.link_generation += 1
        self._id_text = None
        if self.data_writer is not None and self.data_writer.pending:
            # Old framed writes cannot be allowed onto a replacement link.
            self._stream_poisoned = True
            self.data_writer.close()

    def _keep_undelivered(self):
        """What the link that just ended leaves for the next. A pending call that fails after it changes none of it."""
        self._settle_queue()
        self.undelivered = [line for line, _ in self._outbox if line]
        # A BBS would take the middle of a message for commands.
        self.resend = [] if self.peer is not None and self.peer.speaks.prompts else self.undelivered
        self.resend_bare = self.unmarked or self.terminal_seen and not self.peer_counted

    def disconnect_reason(self):
        return self._link_fault

    @property
    def link_pending(self):
        return self.pending and (self._pending_bracket is None
                                 or self._pending_bracket['kind'] == 'call')

    def _classify_pending_call(self):
        bracket = self._pending_bracket
        if bracket is not None and bracket['kind'] != 'call':
            bracket['kind'] = 'call'
            if bracket['retire']:
                self._retire_link_messages()
                self._resyncing = False

    def _read_pending_caller(self):
        bracket = self._pending_bracket
        if bracket is not None and bracket['kind'] in (None, 'call'):
            if caller := self.pending_caller():
                bracket['caller'] = caller
                self._classify_pending_call()

    def _end_pending(self):
        self._expire_kiss_submissions()
        self._read_pending_caller()
        bracket, self._pending_bracket = self._pending_bracket, None
        if bracket is None:
            return
        self._held_text.clear()
        if bracket['kind'] is None:
            self._retire_link_messages()
            self._event(Event('pending_unknown', 'the host keyed briefly without a link '
                             '(failed call or failed transmission)'))
        elif bracket['kind'] == 'host':
            self._kiss_brackets.append((bracket['after'], self.sequence, bracket['packets']))
            for submission in self._kiss_submissions:
                if (bracket['after'] > submission['after']
                        and bracket['packets'] == submission['packets']):
                    self._kiss_submissions.remove(submission)
                    submission['completed'] = self.sequence
                    self._identified_frame(submission['source'], 'AX.25 source address', self.sequence)
                    break
        elif bracket['caller']:
            self._event(Event('pending_attempt', json.dumps(dict(
                caller=bracket['caller'], seconds=round(self.clock() - bracket['at'], 1)))))

    def _line(self, raw):
        self._read_pending_caller()
        self.semantic('host_before', raw=raw)
        self.sequence += 1
        self._lines.append((self.sequence, raw))
        words = raw.split()
        if raw.startswith('CONNECTED '):
            self._classify_pending_call()
            held, self._held_text = self._held_text, bytearray()
            self._pending_bracket = None
            if not (self.connected or self.pending or self._outbound_connect_pending):
                self._resyncing = False
            self.connected, self.pending = True, False
            self._outbound_connect_pending = False
            self._link_fault = None
            self.active_at = self.clock()
            self.link_width = int(words[3]) if len(words) == 4 and words[3].isdigit() else None
            self.peer = self.introduce(next((w for w in words[1:3] if w != getattr(self, 'mycall', None)), ''))
        elif ((self.connected or self._outbound_connect_pending)
              and raw.startswith(CAPTURE_FAULT) and raw.endswith(')')):
            # The station modem ended the link itself and the peer heard nothing:
            # without this the DISCONNECTED that follows reads as the peer's.
            self._link_fault = raw[len(CAPTURE_FAULT):-1]
        elif raw == 'DISCONNECTED':
            if self.unmarked or self.fallback is not None:
                self._unmarked_text(b'', final=True)
            if self.connected:
                self._keep_undelivered()
            bracket = self._pending_bracket
            self.connected, self.pending = False, False
            self.link_width = None
            self._end_pending()
            if bracket is None or bracket['kind'] == 'call':
                self._retire_link_messages()
            self._outbound_connect_pending = False
            self._sent_after = None
            # This link's queue is retired, not acknowledged by its peer.
            self.buffer = 0
            self.buffer_sequence = self.sequence
        elif raw in ('CLEANTXBUFFER OK', 'CLEANTXBUFFER BUFFEREMPTY'):
            self._discard_sequence = self.sequence
            # Queue state evidence is not a synthetic BUFFER 0 / delivery ACK.
            self.buffer = 0
            self.buffer_sequence = self.sequence
        elif raw in ('BUSY ON', 'BUSY OFF'):
            self.busy = raw == 'BUSY ON'
            self.busy_events += int(self.busy)
            if self.busy:
                self.busy_observed_at = self.clock()
        elif raw in ('PTT ON', 'PTT OFF'):
            self.ptt = raw == 'PTT ON'
            self.transmission_count += int(self.ptt)
            if self._outbound_connect_pending:
                now = self.clock()
                if self.ptt and now < self._connect_deadline:
                    self._connect_keyed = True
                elif not self.ptt and self._connect_keyed:
                    self._connect_keyed = False
                    self._connect_listen_end = now + CONNECT_REPLY_S
        elif raw == 'PENDING':
            if self._pending_bracket is None:
                self._pending_bracket = dict(after=self.sequence, at=self.clock(), caller=None,
                    kind='host' if self.calling else None, packets=0,
                    retire=not (self.connected or self.pending or self._outbound_connect_pending))
                self._read_pending_caller()
            self.pending = True
        elif raw == 'CANCELPENDING':
            self.pending = False
            self._end_pending()
        elif words[:1] == ['SN'] and len(words) == 2:
            try:
                self.snr = None if words[1] == '--' else float(words[1])
                if self.snr is not None:
                    self.heard_at = self.clock()
            except ValueError:
                pass
        elif words[:1] == ['BUFFER'] and len(words) == 2:
            try:
                waiting, self.buffer = self.buffer, int(words[1])
                if self.connected and self.buffer < (waiting or 0):
                    self.heard_at = self.clock()        # The peer's modem took it.
                self.buffer_sequence = self.sequence
                self._note_queue(self.buffer)
            except ValueError:
                pass
        elif words[:1] == ['BITRATE'] or self.direct is not None and raw.startswith('PACKETS '):
            if words[0] == 'BITRATE':
                self.bitrate = raw
                packets = int(bool(re.fullmatch(r'BITRATE \([124]\) {1,2}[0-9]+ bps TX', raw)))
            else:
                packets = int(words[1])
            bracket = self._pending_bracket
            if packets and bracket is not None and bracket['kind'] != 'call':
                bracket['kind'] = 'host'
                bracket['packets'] += packets
                held, self._held_text = self._held_text, bytearray()
                self._text(held)
        self._event(Event('host', raw, self.sequence))
        if raw == 'PTT OFF' and self.wire_profile.terminal:
            self._identified_frame(self.mycall, 'AX.25 source address', self.sequence)
        self.semantic('host_after', raw=raw)
        if raw.startswith('CONNECTED '):
            # Session must establish its peer/contact before application callbacks
            # display multiline text or enqueue replies on the new generation.
            self._text(held)

    def _receive_bytes(self, chunk):
        self.received += len(chunk)
        self.heard_at = self.clock()
        if self.chat_link is not None and not self.chat_link.received(chunk):
            return
        if self.raw_transfer is None or not self.raw_transfer.raw("rx", chunk):
            self._text(chunk)

    @staticmethod
    def status_lines(kind, value):
        if kind == 'peer':
            yield f'CONNECTED {value[0]} {value[1]} 500'
        elif kind == 'busy':
            yield 'BUSY ON' if value else 'BUSY OFF'
        elif kind == 'pending':
            yield 'PENDING' if value else 'CANCELPENDING'
        elif kind == 'keyed':
            if value:
                yield f'PACKETS {value}'
            yield 'PTT ON'
            yield 'PTT OFF'
        elif kind == 'down':
            yield 'DISCONNECTED'
        elif kind == 'progress':
            yield f'BUFFER {value}'

    def readable(self, *, frames=False):
        if self.command_socket is None:
            return self.direct.ready(0)
        streams = [self.command_socket, self.data_socket]
        if frames and self.kiss_socket:
            streams.append(self.kiss_socket)
        return self.ready(streams, 0)

    def poll(self, timeout=0.1):
        self._expire_kiss_submissions()
        self._read_pending_caller()
        self._quiet_text()
        if self.closed:
            raise HostError('Host connection is closed')
        self._poll_writer()
        if self.command_socket is None:
            if self.direct.ready(timeout):
                for kind, value in self.direct.read():
                    if kind == 'data':
                        self._receive_bytes(value)
                    else:
                        for line in self.status_lines(kind, value):
                            self._line(line)
            self._poll_writer()
            return
        streams = [self.command_socket, self.data_socket] + ([self.kiss_socket] if self.kiss_socket else [])
        for stream in self.ready(streams, timeout):
            chunk = stream.recv(65536)
            if not chunk:
                if stream is self.kiss_socket:
                    self._close_kiss()
                    self._event(Event('kiss_closed', 'KISS connection closed'))
                    continue
                self.close()
                raise HostError('VARA host closed its command or data port')
            if stream is self.kiss_socket:
                for port, command, payload in self._kiss.feed(chunk):
                    self.receive_frame(port, command, payload)
            elif stream is self.data_socket:
                self._receive_bytes(chunk)
            else:
                self._command.extend(chunk)
                while b'\r' in self._command:
                    line, _, rest = self._command.partition(b'\r')
                    self._command[:] = rest
                    self._line(line.decode('ascii', errors='replace').lstrip('\n'))
                if len(self._command) > 65536:
                    raise HostError('Unterminated VARA host line')
        self._poll_writer()

    def receive_frame(self, port, command, payload):
        if not port and command == BEACON_KISS:
            self._event(Event('kiss', payload.decode('ascii', errors='replace')))
        elif not port and command in (0, 1):
            from ..kestrel.ui import UIFrame
            try:
                UIFrame.from_ax25(payload, command=command)
            except ValueError:
                self._event(Event('broadcast_error', 'invalid UI envelope'))
            else:
                self._event(Event('broadcast', json.dumps(dict(
                    command=command, hex=payload.hex()))))

    def wait(self, predicate, *, after, timeout=10):
        end = self.clock() + timeout
        while True:
            for seq, line in self._lines:
                if seq > after:
                    if predicate(line):
                        return line
                    if line.startswith('WRONG'):
                        raise Unsupported(line)
            remaining = end - self.clock()
            if remaining <= 0:
                raise TimeoutError('VARA host response timed out')
            self.poll(min(remaining, 0.1))

    def send_command(self, command):
        """Issue one host command and return its response cursor, without waiting."""
        if self.closed:
            raise HostError('Host connection is closed')
        if not command.isascii() or any(ord(c) < 32 for c in command):
            raise ValueError('Expected one ASCII host command')
        if command.split()[0] in ('CONNECT', 'CQFRAME', 'CQFRAMEFORCE', 'BEACONFORCE') or command in ('LISTEN ON', 'LISTEN CQ'):
            self._admit()
        after = self.sequence
        self.semantic('command_submitting', command=command)
        self.command_socket.sendall(command.encode('ascii') + b'\r')
        if command in ('LISTEN ON', 'LISTEN CQ', 'LISTEN OFF'):
            self.listening = command != 'LISTEN OFF'
        if command == 'CLEANTXBUFFER':
            # Text still in the writer may be discarded with the rest: no credit.
            self._id_text = None
        self._event(Event('command', command))
        return after

    def confirm_steps(self, after):
        while 'OK' not in self.since(after):
            if any(line.startswith('WRONG') for line in self.since(after)):
                raise ValueError('host rejected the link command')
            yield

    def request(self, command, *, timeout=10, accepts=None):
        after = self.send_command(command)
        match = accepts or (lambda line: line == 'OK')
        try:
            reply = self.wait(lambda line: line == 'WRONG' or match(line), after=after, timeout=timeout)
        except TimeoutError:
            self.close()
            raise
        if reply == 'WRONG':
            raise Rejected(f'VARA rejected {command}')
        return reply

    def initialize(self, mycall, bandwidth=DEFAULT_BW, *, cfg=None, dial=None, warn=print):
        if self.direct is not None:
            self.mycall, self.bandwidth = callsign(mycall), bandwidth
            return
        self._station_config, self._warn = cfg, warn
        self.answer_max = vara_answer_limit(cfg, dial)
        if bandwidth not in BANDWIDTHS:
            raise ValueError('CHAT runs VARA HF at 500, 2300 or 2750 Hz')
        self.mycall = callsign(mycall)
        # CHAT ON starts the host listening, so it comes while the host has no call to answer.
        for command in ('LISTEN OFF', 'PUBLIC ON', 'CWID OFF', 'COMPRESSION TEXT', 'CHAT ON', 'LISTEN OFF',
                        f'MYCALL {self.mycall}'):
            self.request(command)
        self.set_bandwidth(bandwidth)
        self.version = self.request('VERSION', accepts=lambda line: line.startswith('VERSION '))
        self._event(Event('host_ready', self.version))

    def set_bandwidth(self, bandwidth):
        if self.direct is not None:
            return
        if bandwidth not in BANDWIDTHS:
            raise ValueError('CHAT runs VARA HF at 500, 2300 or 2750 Hz')
        if self.connected or self.pending or self.ptt:
            raise HostError('Bandwidth changes need an idle host')
        self._apply_width(bandwidth, self.answer_max)

    def _apply_width(self, call, limit):
        self.bandwidth = vara_width(self.request, call, limit, self._warn, cfg=self._station_config)
        self.requested_bandwidth = call if self.bandwidth != call else None
        self._width_deferred = False

    def answer_on(self, dial):
        if self._station_config is None or dial is None:
            return
        limit = vara_answer_limit(self._station_config, dial)
        if self._width_deferred and not self.connected:
            # A return to the calling dial can change the limit before the session retries.
            self.answer_max = limit
            return
        if limit != self.answer_max:
            try:
                self._apply_width(self.requested_bandwidth or self.bandwidth, limit)
            except Unsupported:
                if not self.connected:
                    raise
                self._width_deferred = True
            self.answer_max = limit

    @property
    def width(self):
        """The bandwidth of the link that is up, else the one set."""
        return self.link_width or self.bandwidth

    def abort_steps(self, timeout):
        after = self.sequence
        try:
            if self.direct is None:
                self.send_command('VERSION')
        finally:
            self.end_link(abort=True)
        end = self.clock() + timeout
        # Host commands/replies are ordered. VERSION fences off an
        # outstanding DISCONNECT OK; only an OK after this tagged
        # response can acknowledge ABORT. Both writes happen now, so
        # the fence never delays issuing the stop command.
        while True:
            barrier = next((seq for seq, line in self._lines
                            if seq > after and line.startswith('VERSION ')), None)
            answers = self.since(barrier) if barrier is not None else []
            if any(line.startswith('WRONG') for line in answers):
                raise HostError('Host rejected ABORT')
            if (self.direct is not None or 'OK' in answers) and not self.ptt:
                if self.connected:
                    self._keep_undelivered()
                self.connected = self.pending = False
                self._retire_link_messages()
                self._outbound_connect_pending = False
                self.buffer = 0
                self.buffer_sequence = self.sequence
                self._sent_after = None
                return
            if self.clock() >= end:
                raise TimeoutError('Host did not confirm ABORT and become unkeyed')
            yield .1

    def set_listening(self, on, *, wait=True):
        if self.direct is not None:
            if on:
                self._admit()
            self.listening = on
            if self.command_socket is not None:
                self.bridge.listener.refresh()
            return
        return (self.request if wait else self.send_command)('LISTEN CQ' if on else 'LISTEN OFF')

    def end_link(self, *, abort=False, wait=False):
        if self.direct is not None:
            self.direct.close(abort=abort)
            return
        return (self.request if wait else self.send_command)('ABORT' if abort else 'DISCONNECT')

    def listen(self):
        try:
            self.set_listening(True)
        except Unsupported:
            self.request('LISTEN ON')

    @property
    def lines_heard(self):
        """Lines the other station has sent on this link."""
        return sum(seq > self.link_message_start for seq, _ in self.messages)

    @property
    def waiting(self):
        """Bytes of ours the modem still holds."""
        self._settle_queue()
        return sum(size for _, size in self._outbox) or len(self._writes)

    def _note_queue(self, waiting):
        """The modem holds `waiting` bytes. What it held more before has gone, first lines first."""
        gone, self._report = self._report[0] - waiting, (waiting, self.clock())
        if gone > 0:
            self.active_at = self.delivered_at = self.clock()
            self._gone += gone
            while self._outbox and self._outbox[0][1] <= self._gone:
                self._gone -= self._outbox.pop(0)[1]
        self._settle_queue()

    def _settle_queue(self):
        """Drop what the last report leaves out. A line the modem holds in part stays, and so does everything while
        that report may be older than what was added since: another one then follows it."""
        waiting, at = self._report
        if self._writes or at < self._added_at or max(at - self._added_at, self.clock() - at) < REPORT_S:
            return
        keep = len(self._outbox)
        while keep and waiting > 0:
            keep -= 1
            waiting -= self._outbox[keep][1]
        del self._outbox[:keep]
        self._gone = max(0, -waiting) if self._outbox else 0

    def send_text(self, text, *, typed=False):
        payload = (self.peer.frame(text.rstrip('\r\n')) if self.unmarked else
                   text.rstrip('\r\n').encode('utf-8') + b'\r\n' if self.terminal_seen and not self.peer_counted
                   else self.wire_profile.frame(text))
        return self._send(payload, text, typed=typed)

    def send_exact(self, text):
        """Send `text` as it is, with no line end: in a counted record where the link has them."""
        plain = self.unmarked or self.terminal_seen and not self.peer_counted
        return self._send(text.encode('utf-8') if plain else self.wire_profile.frame(text), text, typed=True)

    def send_vmail(self, vmail):
        """Send one counted CHAT VMail."""
        text = vmail.wire()
        self._send(self.wire_profile.vmail(vmail), text)

    def _admit(self):
        from .data_writer import WriterUnavailable
        try:
            self.write_admission()
        except WriterUnavailable as error:
            raise HostError(str(error)) from error

    def _send(self, payload, text, *, typed=False):
        self._admit()
        if self.closed or not self.connected:
            raise HostError('Text requires a connected session')
        if self._stream_poisoned:
            raise HostError('Data stream is poisoned; no additional frames are safe')
        self._sent_after = self.sequence
        write_id = None
        if self.data_writer is not None:
            from .data_writer import WriterUnavailable
            try:
                write_id = self.data_writer.submit(payload, self.link_generation)
            except WriterUnavailable as error:
                raise HostError(str(error)) from error
            self.semantic('write_submitting')
            self._writes[write_id] = (self.link_generation, payload)
        else:
            self.semantic('write_submitting')
            try:
                self._write_payload(payload)
            except Exception:
                self.semantic('write_failed', payload=payload, text=text)
                raise
            finally:
                self._publish_wire_sends()
            if self.raw_transfer is not None:
                self.raw_transfer.raw("tx", payload)
        self._settle_queue()
        self._added_at = self.clock()
        self._outbox.append((text.rstrip('\r\n') if typed else None, len(payload)))
        self._event(Event('sent', text))
        self.semantic('write_admitted', write_id=write_id, payload=payload, text=text)
        if self._names_station(text):
            if write_id is None:
                self._identified_frame(self.identity, 'application text', self.sequence)
            else:
                self._id_text = (write_id, self.sequence)
        return write_id

    def send_tag(self, name, value=None):
        if self.unmarked:
            raise HostError(f'{self.peer.call} has sent no CHAT records; <{name}> not sent')
        self.send_text(self.wire_profile.tag(name, value))

    def clean_buffer(self, *, wait=True):
        if self.direct is not None:
            self.direct.clear()
            self._id_text = None
            self._line('CLEANTXBUFFER OK')
            return 'OK'
        if not wait:
            return self.send_command('CLEANTXBUFFER')
        reply = self.request('CLEANTXBUFFER', accepts=lambda line: line.startswith('CLEANTXBUFFER '))
        return reply[len('CLEANTXBUFFER '):]

    # Long exchanges are generators: each yield hands the loop one poll, so the
    # terminal keeps reading while a CQ plays out. `finish` runs one to its end.

    def finish(self, steps):
        while True:
            try:
                hint = next(steps)
            except StopIteration as done:
                return done.value
            self.poll(min(.1, hint) if hint else .1)

    def since(self, after):
        return [line for seq, line in self._lines if seq > after]

    @property
    def identity(self):
        """The call this station identifies with: the CW call, else mycall."""
        return self.idcall or self.mycall

    def _identified_frame(self, call, frame, sequence):
        if base_call(call) == base_call(self.identity):
            self._event(Event('station_identified', frame, sequence))

    def _names_station(self, text):
        call = re.escape(base_call(self.identity))
        return re.search(rf'(?<![A-Z0-9/]){call}(?![A-Z0-9])', text.upper()) is not None

    def cq_steps(self, command, *, timeout=20, retry=True):
        if command.startswith('CQFRAME '):
            call = command.split()[1]
        elif self.direct is not None:
            call = callsign(command)
        else:
            raise ValueError('Slot codec must produce a CQFRAME host command')
        sequence = yield from self._keyed_steps(
            lambda: self._calling(command), 'CQFRAME', 'CQ', timeout=timeout, retry=retry)
        self._identified_frame(call, 'CQ frame', sequence)

    def _calling(self, command):
        if self.direct is None:
            return self.request(command)
        self._admit()
        verb, _, rest = command.partition(' ')
        call = rest.split()[0] if rest else callsign(verb)
        if verb == 'BEACONFORCE':
            self.beacon_submit(call)
        else:
            self.solicit(call)
        # Read the admission before an immediate stop or band change can cancel this job.
        self.poll(0)

    def _close_kiss(self):
        stream, self.kiss_socket = self.kiss_socket, None
        self._kiss = kiss.Parser()
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    def queued_kiss_steps(self, frame, *, cancelled=lambda: False, valid=lambda: True,
                          writing=lambda: None, written=lambda: None):
        from ..kestrel.host.kiss_tx import KissTxQueue
        from ..kestrel.tx.ui import packetize
        expected = len(packetize(frame)[1])
        wire = kiss.encode(frame.ax25(), frame.command)
        if cancelled():
            raise InterruptedError('broadcast wait cancelled')
        if not valid():
            raise HostError('Link or frequency changed during broadcast operation')
        if self.closed:
            raise HostError('Host connection is closed')
        if self.broadcast_submit is None and self.kiss_socket is None:
            if self._kiss_connect is None:
                raise Unsupported('the VARA host has no KISS port; for Kestrel, set kiss_port under [protocols.vara] in station.toml')
            self.kiss_socket = self._kiss_connect()
            self._event(Event('kiss_reopened', 'KISS connection reopened'))
        after = self.sequence
        # Cancellation ends our wait, but cannot retract bytes the host may hold.
        now = self.clock()
        submission = dict(after=after, packets=expected, source=frame.source, completed=None,
                          deadline=now + KISS_SUBMISSION_TIMEOUT_S,
                          expires=now + KissTxQueue.max_age)
        self._kiss_submissions.append(submission)
        writing()
        try:
            self._admit()
            if self.command_socket is None:
                self.direct.broadcast(frame)
            elif self.broadcast_submit is not None:
                self.broadcast_submit(frame.command, frame.ax25())
            else:
                result = self.kiss_socket.sendall(wire)
                if result is not None and result != len(wire):
                    raise OSError('partial KISS write')
        except Occupied:
            self._kiss_submissions.remove(submission)
            raise
        except OSError:
            self._close_kiss()
            raise
        written()
        while True:
            if cancelled():
                raise InterruptedError('broadcast wait cancelled')
            if self.closed or not valid():
                raise HostError('Link or frequency changed during broadcast operation')
            completed = next((end for start, end, count in self._kiss_brackets
                              if start > after and end > after and count == expected), None)
            if completed is not None:
                if submission['completed'] is None:
                    self._identified_frame(frame.source, 'AX.25 source address', completed)
                return
            # The submission deadline only bounds the ID hold. The operator's
            # completion wait remains cancellable, with no time limit.
            yield .1

    @property
    def unresolved_kiss(self):
        self._expire_kiss_submissions()
        now = self.clock()
        return any(now < item['deadline'] for item in self._kiss_submissions)

    def _expire_kiss_submissions(self):
        now = self.clock()
        self._kiss_submissions[:] = [item for item in self._kiss_submissions if now < item['expires']]

    def check_broadcast(self, text):
        """Refuse broadcast text this host cannot key, before anything is written."""

    @property
    def advanced_beacon_available(self):
        return not self.closed and (self.beacon_submit is not None or self.kiss_socket is not None)

    def send_beacon_steps(self, text, *, force):
        if force:
            yield from self.forced_beacon_steps(text)
        elif text is None:
            yield from self.cq_steps(f'CQFRAME {base_call(self.mycall)}-9 {self.bandwidth}', retry=False)
        else:
            yield from self.beacon_steps(text)

    def beacon_steps(self, text, *, timeout=20):
        """The advanced CHAT beacon: the text as a command-2 KISS frame, keyed as a CQFRAME
        is, and like a CQFRAME dropped by the host while it hears the channel busy."""
        if not self.advanced_beacon_available:
            raise Unsupported('the host has no KISS port')
        if not BEACON_TEXT.fullmatch(text) or len(text) > BEACON_CHARS:
            raise ValueError('a beacon is 2, a digit, a status letter, the locator and the callsign')
        wire = kiss.encode(text.ljust(BEACON_CHARS).encode('ascii'), BEACON_KISS)

        def send():
            self._admit()
            if self.beacon_submit is not None:
                self.beacon_submit(text.ljust(BEACON_CHARS))
            else:
                self.kiss_socket.sendall(wire)
            self._event(Event('kiss-sent', text))
        sequence = yield from self._keyed_steps(send, 'beacon', 'beacon', timeout=timeout, retry=False)
        self._identified_frame(BEACON_TEXT.fullmatch(text)[3], 'advanced beacon text', sequence)

    def forced_beacon_steps(self, text=None, *, timeout=20):
        if text is not None:
            if not BEACON_TEXT.fullmatch(text) or len(text) > BEACON_CHARS:
                raise ValueError('invalid advanced beacon text')
            command = f'BEACONFORCE {text}'
        else:
            command = f'CQFRAMEFORCE {base_call(self.mycall)}-9 {self.bandwidth}'
        sequence = yield from self._keyed_steps(lambda: self._calling(command), command.split()[0],
                                               'forced beacon', timeout=timeout, retry=False, force=True)
        self._identified_frame(BEACON_TEXT.fullmatch(text)[3] if text is not None else self.mycall,
                               'beacon frame', sequence)

    @property
    def supports_frame_cancel(self):
        return self.direct is not None or (
            self.version is not None and self.version.startswith('VERSION ')
            and self.version.endswith('.KestrelOpen'))

    def cancel_frame(self):
        if self.direct is not None:
            cancelled = self.direct.cancel()
            if not cancelled:
                self.pending = True
            return cancelled
        if not self.supports_frame_cancel:
            return False
        after = self.sequence
        try:
            reply = self.request('CANCELFRAME', accepts=lambda line: line in (
                'FRAME CANCELLED', 'FRAME ACTIVE'))
        except (Unsupported, TimeoutError) as error:
            self.pending = True
            raise HostError('frame cancellation unconfirmed; waiting for host completion') from error
        if reply == 'FRAME ACTIVE' and 'CANCELPENDING' not in self.since(after):
            self.pending = True
        return reply == 'FRAME CANCELLED'

    def _keyed_steps(self, send, verb, noun, *, timeout, retry=True, force=False):
        if self.connected or self.pending or self.ptt:
            raise HostError(f'{noun} requires an idle host')
        after = sent = self.sequence
        deadline = self.clock() + timeout
        cleared = None
        seen = self.busy_events
        self.calling = True
        self.semantic('frame_started', verb=verb)
        completed = cancelled_request = submitted_request = False
        try:
            held, told = self.busy and not force, False
            send()
            submitted_request = True
            # A host that plans a long keying (a RUP beacon, then its P1 envelope)
            # reports the key-up only once it ends.
            if (keyed := self.keying()) is not None:
                deadline += keyed[1]
            while True:
                lines = self.since(after)
                if 'FRAME CANCELLED' in self.since(sent) and not cancelled_request:
                    cancelled_request = True
                    raise Unsupported('beacon request cancelled before keying')
                if 'CANCELPENDING' in lines:
                    if 'PENDING' not in lines or lines.index('PENDING') > lines.index('CANCELPENDING'):
                        raise Unsupported('CQ completion has no matching PENDING')
                    if not self.ptt:
                        if force and 'WRONG' in lines:
                            raise Rejected('forced beacon did not transmit')
                        if 'PTT ON' not in lines:
                            raise HostError(f'{noun} completed without a reported key-up; not counted as sent')
                        completed = True
                        return next(seq for seq, line in self._lines
                                    if seq > after and line == 'CANCELPENDING')
                changed = not force and 'PENDING' not in lines and any(
                    line in ('BUSY ON', 'BUSY OFF') for line in self.since(sent))
                if self.supports_frame_cancel and changed and not cancelled_request:
                    cancelled_request = self.cancel_frame()
                # A host without CANCELFRAME drops a busy CQ silently; BUSY OFF starts its retry wait.
                dropped = cancelled_request if self.supports_frame_cancel else (
                    not force and 'PENDING' not in lines and 'BUSY OFF' in self.since(sent))
                if not told and (held or dropped):
                    self._event(Event('held', noun))
                    told = True
                if dropped and not retry:
                    raise Occupied('channel became busy; beacon request cancelled before keying'
                                   if self.supports_frame_cancel else 'beacon dropped while busy')
                if dropped and not self.busy:
                    if cleared is None or self.busy_events != seen:
                        cleared, seen = self.clock(), self.busy_events
                    elif self.clock() - cleared >= CLEAR_S:
                        sent, cleared = self.sequence, None
                        held, told, cancelled_request = self.busy and not force, False, False
                        submitted_request = False
                        send()
                        submitted_request = True
                else:
                    cleared = None
                if self.clock() >= deadline:
                    raise TimeoutError
                yield
        except TimeoutError:
            if not force and (self.busy or cleared is not None):
                raise Occupied(f'the calling frequency stayed busy; {noun} not sent') from None
            raise Unsupported(f'{verb} accepted but never keyed') from None
        except Occupied:
            raise
        except Unsupported as error:
            if cancelled_request:
                raise
            if force:
                if not isinstance(error, Rejected):
                    raise
                raise Unsupported(f'{verb} unavailable or rejected by host; no ordinary beacon fallback') from None
            if not self.supports_frame_cancel and not retry and (
                    self.busy or 'BUSY OFF' in self.since(sent)):
                raise Occupied('beacon dropped while busy') from None
            reason = 'the host answered WRONG' if isinstance(error, Rejected) else error
            raise Unsupported(f'{verb} rejected ({reason})') from None
        finally:
            try:
                if (self.supports_frame_cancel and submitted_request and not completed and not cancelled_request
                        and 'WRONG' not in self.since(after)):
                    if not self.cancel_frame() and 'PENDING' not in self.since(after):
                        raise HostError(f'{noun} remains active at host; completion is still pending')
            finally:
                self.semantic('frame_finished', completed=completed,
                              not_submitted=not submitted_request or (
                                  'WRONG' in self.since(after) and 'PENDING' not in self.since(after)))
                self.calling = False

    def connect_steps(self, peer, *, timeout=90, cancelled=lambda: False, via=()):
        """CONNECTED, or a HostError; `cancelled` is read each step and aborts the attempt."""
        if self.connected or self.pending or self.ptt:
            raise HostError('Connect requires an idle host')
        after = self.sequence
        deadline = self.clock() + timeout * (len(via) + 1)      # each digipeater sends every frame again
        old_generation = self.link_generation
        self._retire_link_messages()
        self.semantic('outbound_bound', old=old_generation, new=self.link_generation, peer=peer)
        self._resyncing = False
        self._connect_deadline = self.call_until = deadline
        self._connect_keyed = False
        self._connect_listen_end = 0.0
        self._link_fault = None
        self._outbound_connect_pending = True
        try:
            if self.direct is not None:
                self._admit()
                self.place(callsign(peer))
            else:
                self.request(f'CONNECT {self.mycall} {callsign(peer)}'
                             + (f' VIA {",".join(map(callsign, via))}' if via else ''))
        except BaseException:
            self._outbound_connect_pending = False
            self._retire_link_messages()
            raise
        ended = None
        while not self.connected:
            if 'DISCONNECTED' in self.since(after):
                raise HostError(ended or (
                    f'Connection attempt ended by a local capture fault: {self._link_fault}'
                    if self._link_fault else 'Connection attempt ended without a link'))
            now = self.clock()
            listening = ((self._connect_keyed or now < self._connect_listen_end)
                         and now < deadline + CONNECT_GRACE_S)
            if ended is None and (cancelled() or now >= deadline and not listening):
                ended = 'stopped' if cancelled() else 'timed out'
                # ABORT replaces the modem's station without a DISCONNECTED; the key drops
                # when the frame in the air ends.
                self.end_link(abort=True, wait=True)
            elif ended and not self.ptt:
                self._outbound_connect_pending = False
                self._retire_link_messages()
                if ended == 'stopped':
                    return False
                raise HostError('Connection attempt timed out')
            yield
        while self.ptt:
            if self.clock() >= deadline + CONNECT_GRACE_S:
                raise TimeoutError('Link setup did not become unkeyed')
            yield
        if not self.connected:
            raise HostError('Link ended before setup completed')
        connected = next((seq for seq, line in self._lines
                          if seq > after and line.startswith('CONNECTED ')), after)
        keyed = [seq for seq, line in self._lines
                 if after < seq < connected and line == 'PTT ON']
        if keyed:
            completed = next((seq for seq, line in self._lines
                              if seq > keyed[-1] and line == 'PTT OFF'), None)
            if completed is not None:
                self._identified_frame(self.mycall, 'outbound link setup', completed)
        return True

    def disconnect(self, *, timeout=30):
        after = self.sequence
        self.end_link(wait=True)
        self.wait(lambda line: line == 'DISCONNECTED', after=after, timeout=timeout)


class State(str, Enum):
    CALLING = 'calling-frequency'
    MONITORING = 'monitoring'
    SNIFFING = 'sniffing-slot'
    CQ = 'calling-cq'
    WAITING = 'waiting-on-slot'
    CONNECTING = 'connecting'
    CONNECTED = 'connected'
    RETURNED = 'returned-to-calling-frequency'
    FAILED = 'failed'


class PeerGone(HostError):
    """The peer left the link without ending it, so only our end is left to end."""


class Flow:
    def __init__(self, client: Client, tuner: Callable[[int], None], *, band=20,
                 codec: SlotCodec | None = DEFAULT_CODEC, occupied=None,
                 profile=None, services=None, received_retune_steps=None, mail_ready=lambda: None,
                 chat_link=None, channel=None, wire_profile=None):
        self.client, self.tuner, self.band, self.codec = client, tuner, band, codec
        from .chat_link import VChatLink
        self._channel = channel
        self._channel_revision = channel.revision if channel is not None else 1
        self.link = chat_link or VChatLink(client, self.channel_plan, profile=wire_profile)
        self.wire_profile = self.link.profile
        client.wire_profile = self.wire_profile
        client._messages = self.wire_profile.parser()
        self.occupied = occupied or (lambda: client.busy)
        self.state = State.CALLING
        self.cancelled = False
        self.dial = None
        self.profile = profile or {}
        if (end := self.wire_profile.terminator) and any(end in value for value in self.profile.values()):
            raise ValueError(f'a profile field cannot contain {end!r}: it ends a {self.wire_profile.name} record')
        self.services = services
        self._handled = 0
        self.qsy_slot = self.qsy_phase = None
        #: When the present phase gives up, on the client's clock; None where it has no fixed end.
        self.qsy_until = None
        self.qsy_receiving = False
        self.qsy_generation = None
        self._qsy_last_dial = None
        self.received_retune_steps = received_retune_steps
        #: What the receiver hears of the peer (`station.listener_chat.Ear`), where the station can tell.
        self.ear = None
        self.mail_ready = mail_ready
        self._opening_generation = None
        self.contact_elsewhere = lambda: None
        self.retune = lambda operation, **policy: operation()
        self.retune_steps = self._retune_steps

    @property
    def channel_plan(self):
        from .chat_channels import vara_channel
        return self._channel or replace(vara_channel(self.band), revision=self._channel_revision)

    @property
    def calling_hz(self):
        return self.channel_plan.calling_hz or self.channel_plan.dial_hz

    @property
    def qsy_step_hz(self):
        if not self.wire_profile.width_spacing:
            # WHY: a mode on another calling channel must clear that channel's CF span.
            return max(self.wire_profile.slot_hz, self.channel_plan.spacing_hz)
        # WHY: 500 Hz ARDOP, Mercury and Data2G fit 750 Hz slots; wider ARQ needs its bandwidth
        # plus 500 Hz separation, or the channel's larger spacing around its CF.
        width = self.client.bandwidth or 500
        return max(self.channel_plan.spacing_hz, 750 if width <= 500 else width + 500)

    def slot_frequency(self, slot):
        if self._channel is None:
            return slot_frequency(self.band, slot, self.codec)
        if self.codec is None:
            raise EvidenceMissing('no CHAT slot plan')
        try:
            return dict(self._plan_slots)[slot]
        except KeyError:
            raise ValueError('slot is not in the active channel plan') from None

    @property
    def _plan_slots(self):
        """The slots the plan gives this mode: its own, or those saved for modes it carries."""
        plan = self.channel_plan
        return plan.slots or (plan.saved_slots if self.wire_profile.protocol in plan.slot_modes else ())

    def assumed_slot(self, slot):
        """Slot `slot`'s dial on a saved plan that keeps no slots: the CHAT numbering at this
        profile's slot step from the calling dial, which no station there has confirmed; None
        where the plan's own slots hold."""
        if self._channel is None or self._plan_slots or self.codec is None:
            return None
        return self.calling_hz + self.codec.offset_hz(slot, self.qsy_step_hz)

    def _retune_steps(self, operation, **policy):
        result = operation()
        if hasattr(result, '__next__'):
            return (yield from result)
        return result

    def tune(self, dial):
        return self.retune(lambda: self._tune(dial), moving=dial != self.dial)

    def tune_steps(self, dial):
        yield from self.retune_steps(lambda: self._tune(dial), moving=dial != self.dial)

    def tuned(self, dial):
        self.dial = dial
        self.client.answer_on(dial)

    def _tune(self, dial):
        if self.client.ptt or self.client.pending or self.client.connected:
            raise HostError('Cannot QSY while keyed, pending or connected')
        if (other := self.contact_elsewhere()) is not None:
            raise Unlent(f'{other} has the contact')
        self.tuner(dial)
        self.client.busy = None
        self.tuned(dial)
        self.client.event(Event('tune', str(dial)))

    def _state(self, state):
        self.state = state
        self.client.event(Event('state', state.value))

    # The flows are generators stepped by one poll loop, so the operator's terminal
    # reads on through a sniff, both CQ frames and the slot wait. A yielded number
    # is how long that poll may block. `cancel()` is honoured at the next frame
    # boundary, never mid-frame; `Client.finish` runs a flow to its end.

    def cancel(self):
        self.cancelled = True

    def sniff_steps(self, dial, seconds):
        self.client.set_listening(False)
        while self.client.readable():
            self.client.poll(0)
        busy_events = self.client.busy_events
        yield from self.tune_steps(dial)
        self._state(State.SNIFFING)
        end = self.client.clock() + seconds
        clear = True
        while self.client.clock() < end and not self.cancelled:
            yield end - self.client.clock()
            clear = clear and self.occupied() is not True and self.client.busy_events == busy_events
        operator = getattr(getattr(self.client, 'bridge', None), 'explicit', False)
        return (clear or operator) and not self.cancelled

    def return_to_calling(self):
        return self.retune(self._return_to_calling, moving=self.dial != self.calling_hz)

    def return_to_calling_steps(self):
        yield from self.retune_steps(self._return_to_calling,
                                     moving=self.dial != self.calling_hz)

    def _return_to_calling(self):
        self.client.set_listening(False)
        self._tune(self.calling_hz)
        self._state(State.RETURNED)

    def cq_steps(self, slot, *, sniff_seconds=SNIFF_S, wait_seconds=SLOT_WAIT_S):
        """True once a station has connected on the slot; False when the slot was busy,
        nobody answered or the operator cancelled, back on the calling frequency.
        Without a slot the CQ names none and the answer is awaited on the calling frequency."""
        if slot is None:
            dial = self.calling_hz
            command = f'CQFRAME {base_call(self.client.mycall)} {self.client.bandwidth}'
        else:
            dial = self.slot_frequency(slot)
            command = self.codec.cq_command(self.client.mycall, slot, self.wire_profile.cq_width or self.client.bandwidth)
        if not command.startswith('CQFRAME ') or any(ord(c) < 32 for c in command):
            raise ValueError('Invalid CQ slot command')
        if sniff_seconds <= 0 or wait_seconds <= 0:
            raise ValueError('Sniff and answer windows must be positive')
        self.cancelled = False
        try:
            if slot is not None and not (yield from self.sniff_steps(dial, sniff_seconds)):
                yield from self.return_to_calling_steps()
                return False
            yield from self.tune_steps(self.calling_hz)
            self._state(State.CQ)
            start = self.client.clock()
            # PENDING alone is any frame heard, so only a link ends the CQ early.
            answered = lambda: self.client.connected
            for n in range(1, CQ_FRAMES + 1):
                due = start + CQ_PERIOD_S if n > 1 else start
                while self.client.clock() < due and not self.cancelled and not answered():
                    yield due - self.client.clock()
                if self.cancelled:
                    yield from self.return_to_calling_steps()
                    return False
                if answered():
                    # A slotless CQ is answered on the dial it was sent on, between frames.
                    break
                start = self.client.clock()
                self.client.event(Event('cq', f'{n}/{CQ_FRAMES}'))
                yield from self.client.cq_steps(command)
            if self.cancelled:
                yield from self.return_to_calling_steps()
                return False
            if not answered():
                yield from self.tune_steps(dial)
                self._state(State.WAITING)
                self.client.listen()
            end = self.client.clock() + wait_seconds
            while not self.client.connected:
                if self.cancelled or self.client.clock() >= end:
                    # A link being set up is seen through, whichever way it ends.
                    if not (self.client.pending or self.client.ptt):
                        yield from self.return_to_calling_steps()
                        return False
                    if self.client.clock() >= end + LINK_SETUP_S:
                        raise HostError('Slot wait ended during link setup; staying on the slot')
                yield
            self._state(State.CONNECTED)
            return True
        except BaseException:
            self._state(State.FAILED)
            raise

    def call_steps(self, peer, *, slot=None, dial=None, timeout=None, via=(), return_on_cancel=True):
        """`dial` is where the station was heard; without it the plan places `slot`."""
        peer = callsign(peer)
        dial = dial if dial is not None or slot is None else self.assumed_slot(slot) or self.slot_frequency(slot)
        self.cancelled = False
        self.client.set_listening(False)
        if dial is not None and (slot is not None or dial != self.dial):
            yield from self.tune_steps(dial)
        self._state(State.CONNECTING)
        try:
            if not (yield from self.client.connect_steps(peer, timeout=timeout or self.client.connect_timeout_s, via=via,
                                                        cancelled=lambda: self.cancelled)):
                if return_on_cancel:
                    yield from self.return_to_calling_steps()
                else:
                    self._state(State.FAILED)
                return False
        except BaseException:
            self._state(State.FAILED)
            raise
        self._state(State.CONNECTED)
        return True

    def report(self):
        return snr_report(self.client.snr)

    def opening_steps(self, *, timeout=90):
        generation = self.client.link_generation
        if self._opening_generation == generation:
            return
        end = self.client.clock() + timeout
        while self.client.snr is None and self.client.reports_snr:
            if not self.client.connected or self.client.closed:
                raise HostError('Link ended while waiting for an opening signal report')
            if self.client.clock() >= end:
                raise TimeoutError('Opening signal report timed out')
            yield end - self.client.clock()
        if self.client.link_generation != generation:
            raise HostError('Link changed while waiting for the opening')
        text = opening_text(self.client.mycall, self.report())
        if self.services is not None and self.wire_profile.permits(self.channel_plan, 'mail'):
            text += ' ' + emit_tag('S', self.services)
        profile = profile_text(self.profile)
        # A write failure can leave part of the opening on the link.
        self._opening_generation = generation
        self.client.send_text(text)
        if profile:
            self.client.send_text(profile)

    def opening(self, **kwargs):
        return self.client.finish(self.opening_steps(**kwargs))

    def _qsy_steps(self, offset, *, timeout, exact=False, invite=False):
        allowed = SLOT_OFFSETS if self.qsy_step_hz == 750 else {
            self.codec.offset_hz(slot, self.qsy_step_hz) for slot in self.codec.slots}
        if not exact and offset not in allowed:
            raise ValueError('QSY must select a channel slot')
        if self.dial != self.calling_hz:
            raise HostError('QSY exchange must start on the calling frequency')
        generation = self.client.link_generation
        def current_link():
            if self.client.link_generation != generation or not self.client.connected or self.client.closed:
                raise HostError('Link changed during QSY')
        target = self.calling_hz + offset
        deliver = getattr(self.client, 'invite_steps', None)
        moved = False
        if invite and deliver is not None:
            moved = yield from deliver(self.calling_hz, target, generation, timeout,
                                       lambda seconds: self._phase(QSY_LISTENING, seconds))
        else:
            if invite:
                self.client.send_tag('QSYF', target)
            yield from self.client.drain_steps(timeout=timeout)
        current_link()
        if moved:
            self.received_tuned(target)
        else:
            yield from self._connected_tune_steps(target, current_link)

    def _connected_tune_steps(self, dial, check):
        def move():
            end = self.client.clock() + RETUNE_WAIT_S
            while True:
                check()
                try:
                    self.tuner(dial)
                    break
                except Unlent:
                    if self.client.clock() >= end:
                        raise
                yield .1
            self.tuned(dial)
            self.client.busy = None
            self.client.event(Event('tune', str(self.dial)))
        yield from self.retune_steps(move)

    def _qsy(self, offset, *, timeout):
        return self.client.finish(self._qsy_steps(offset, timeout=timeout))

    def _phase(self, phase, seconds=None):
        self.qsy_phase = phase
        self.qsy_until = None if seconds is None else self.client.clock() + seconds

    def _arrival_steps(self, after, limit, longest):
        """Wait for the invited peer's <QSYR> on the new dial: `limit` seconds from the move
        and from each time the peer is heard there, `longest` in all."""
        moved = self.client.clock()
        while not any(seq > after and any(part.raw == '<QSYR>' for part in decode_application(text).parts)
                      for seq, text in self.client.messages):
            if not self.client.connected or self.client.closed:
                raise HostError('Link ended during application exchange')
            self.qsy_until = min(max(moved, self.client.heard_at or moved) + limit, moved + longest)
            left = self.qsy_until - self.client.clock()
            if left <= 0:
                heard = (self.client.heard_at or moved) > moved
                raise HostError((f'heard on {khz(self.dial)} but no contact' if heard else
                                 f'nothing heard on {khz(self.dial)}') + f'; back on {khz(self.calling_hz)}')
            yield min(left, .1)

    def request_qsy_steps(self, slot, *, timeout=90, ready=False, dial=None):
        """Invite the linked peer from the calling frequency to `slot`, or to `dial` where one is given."""
        if self.wire_profile.accept_before_move:
            yield from self._accepted_qsy_steps(slot, timeout=timeout, ready=ready, dial=dial)
            return
        offset = (dial - self.calling_hz if dial is not None
                  else self.codec.offset_hz(slot) if self.qsy_step_hz == 750
                  else self.codec.offset_hz(slot, self.qsy_step_hz))
        place = f'slot {slot}' if dial is None else f'{khz(dial)} kHz'
        slot = slot if dial is None else dial
        if self.dial != self.calling_hz:
            raise HostError('QSY currently supports calling-frequency to slot moves only')
        if not self.client.connected:
            raise HostError('QSY requires an established link')
        link_start = self.client.link_message_start
        generation = self.client.link_generation
        def current_link():
            if self.client.link_generation != generation or not self.client.connected or self.client.closed:
                raise HostError('Link changed during QSY readiness wait; no invitation sent')
            if self.dial != self.calling_hz:
                raise HostError('Frequency changed during QSY readiness wait; no invitation sent')
        self.qsy_slot = slot
        self._phase(QSY_READINESS, timeout)
        returned = False
        try:
            # An invitation before the peer's <AWQ> is not prompted; a bare <Q>
            # marks a present, auto-QSY-ready peer.
            # The boundary precedes CONNECT, so early readiness in the same poll
            # as CONNECTED is retained; prior contacts cannot authorize a move.
            try:
                readiness = iter(()) if ready else self.client.wait_message_steps(
                    lambda text: self.client.connected and not self.client.closed
                                 and any(part.raw in ('<AWQ>', '<Q>')
                                     for part in decode_application(text).parts),
                    after=link_start, timeout=timeout)
                for hint in readiness:
                    current_link()
                    yield hint
                current_link()
            except TimeoutError:
                raise TimeoutError(f'QSY to {place}: peer did not announce auto-QSY readiness; '
                                   'remaining on the calling frequency') from None
            try:
                # A manual QSY can start with local chat still in the modem.
                # Drain it before queuing the invitation, including after NAK
                # repacketization; modem delivery is not application acceptance.
                self._phase(QSY_DRAINING, timeout)
                drain = self.client.drain_steps(timeout=timeout)
                try:
                    for hint in drain:
                        current_link()
                        yield hint
                finally:
                    drain.close()
                current_link()
                after = self.client.message_sequence
                self._phase(QSY_INVITING, timeout)
                # Relative Q assumes both ends know the current rig frequency
                # and support offset invitations. AWQ/Q promises neither.
                # A connected <QSYF> carries exactly 12 digits.
                # <QF> is a broadcast notification, not a QSY.
                yield from self._qsy_steps(offset, timeout=timeout, exact=dial is not None, invite=True)
                self._phase('waiting for peer acceptance (<QSYR>)')
                self.client.send_tag('TL')
                self.mail_ready()
                try:
                    yield from self._arrival_steps(after, min(timeout, QSY_BACK_S), timeout)
                except HostError as why:
                    if self.client.link_generation != generation or not self.client.connected:
                        raise
                    def same_link():
                        if self.client.link_generation != generation or not self.client.connected:
                            raise HostError('Link changed during QSY')
                    yield from self._connected_tune_steps(self.calling_hz, same_link)
                    returned = True
                    raise HostError(str(why)) from None
                self._phase('waiting for opening signal report', timeout)
                yield from self.opening_steps(timeout=timeout)
                self._state(State.CONNECTED)
            except BaseException:
                self._state(State.CONNECTED if returned else State.FAILED)
                raise
        finally:
            self.qsy_slot = self.qsy_phase = self.qsy_until = None

    def request_qsy(self, slot, *, timeout=90):
        return self.client.finish(self.request_qsy_steps(slot, timeout=timeout))

    def _linked_move_steps(self, target, generation):
        if self.received_retune_steps is None:
            raise HostError('This station cannot retune')
        if self.dial is not None:
            self._qsy_last_dial = self.dial
        try:
            yield from self.retune_steps(lambda: self.received_retune_steps(target, generation))
        except BaseException:
            # A failed readback can follow a completed physical move.
            self.dial = None
            raise
        self.received_tuned(target)

    def _qsy_recover_steps(self, generation):
        calling = f'calling dial {khz(self.calling_hz)} kHz'
        if self.dial == self.calling_hz:
            return f'on {calling}'
        try:
            if self.client.link_generation != generation:
                raise HostError('Link changed before recovery')
            yield from self._linked_move_steps(self.calling_hz, generation)
        except Exception as error:
            last = self.dial if self.dial is not None else self._qsy_last_dial
            return (f'return to {calling} failed: {error}; rig dial unconfirmed; '
                    f'last confirmed dial {khz(last)} kHz')
        return f'returned to {calling}'

    def _accepted_qsy_steps(self, slot, *, timeout, ready=False, dial=None):
        offset = self.codec.offset_hz(slot, self.qsy_step_hz) if dial is None else dial - self.calling_hz
        if self.dial != self.calling_hz or not self.client.connected:
            raise HostError('QSY requires a linked station on the calling frequency')
        if self.received_retune_steps is None:
            raise HostError('This station cannot retune')
        generation = self.client.link_generation
        self.qsy_slot = slot if dial is None else dial
        def wait(steps, deadline=None):
            try:
                while True:
                    if generation != self.client.link_generation or not self.client.connected:
                        raise HostError('Link changed during QSY')
                    if deadline is not None and self.client.clock() >= deadline:
                        raise TimeoutError('QSY recovery bound expired')
                    try:
                        yield next(steps)
                    except StopIteration as done:
                        return done.value
            finally:
                steps.close()
        try:
            self._phase(QSY_READINESS, timeout)
            if not ready:
                yield from wait(self.client.wait_message_steps(
                    lambda text: any(p.raw in ('<Q>', '<AWQ>') for p in decode_application(text).parts),
                    after=self.client.link_message_start, timeout=timeout))
            self._phase(QSY_DRAINING)
            yield from wait(self.client.drain_steps(timeout=timeout))
            after = self.client.message_sequence
            # The directional convention uses D for the first lower slot.
            if offset == self.codec.offset_hz(1, self.qsy_step_hz) and self.wire_profile.direction_tags:
                self.client.send_tag('QSYD')
            else:
                self.client.send_tag('Q', offset // 10)
            self._phase(QSY_INVITING)
            yield from wait(self.client.drain_steps(timeout=timeout))
            self._phase('waiting for peer acceptance (<QSYR>)')
            answer = lambda text: any(p.raw in ('<QSYR>', '<QSYJ>') for p in decode_application(text).parts)
            try:
                outcome = yield from wait(self.client.wait_message_steps(
                    answer, after=after, timeout=QSY_COUNTDOWN_S))
            except TimeoutError:
                # A silent follower may already have moved. Typed text means the
                # operator is deciding, so allow time for an explicit answer.
                outcome = None
                if any(seq > after and any(p.tag is None and p.raw.strip() for p in decode_application(text).parts)
                       for seq, text in self.client.messages):
                    outcome = yield from wait(self.client.wait_message_steps(
                        answer, after=after, timeout=timeout))
            if outcome is None:
                self._phase('no answer on the calling dial; following the peer')
            else:
                if any(p.raw == '<QSYJ>' for p in decode_application(outcome).parts):
                    raise HostError('Peer refused QSY (<QSYJ>)')
                moving = self.client.clock() + QSY_COUNTDOWN_S
                self._phase('waiting for QSY countdown', QSY_COUNTDOWN_S)
                while self.client.clock() < moving:
                    if generation != self.client.link_generation or not self.client.connected:
                        raise HostError('Link changed during QSY countdown')
                    yield min(.1, moving - self.client.clock())
            yield from wait(self._linked_move_steps(self.calling_hz + offset, generation),
                            self.client.clock() + timeout)
            deadline = self.client.clock() + min(timeout, self.wire_profile.qsy_recovery_s)
            self._phase('waiting for peer arrival (<TL>)', min(timeout, self.wire_profile.qsy_recovery_s))
            after = self.client.message_sequence
            self.client.send_tag('TL')
            yield from wait(self.client.wait_message_steps(
                lambda text: True, after=after,
                timeout=max(0, deadline - self.client.clock())), deadline)
            self.mail_ready()
            yield from wait(self.opening_steps(timeout=timeout))
            self._state(State.CONNECTED)
        except Exception as error:
            recovery = yield from self._qsy_recover_steps(generation)
            self._state(State.CONNECTED if self.client.connected and self.dial == self.calling_hz
                        else State.FAILED)
            raise HostError(f'QSY failed: {error}; {recovery}') from None
        finally:
            self.qsy_slot = self.qsy_phase = self.qsy_until = None

    def plain_qsy_steps(self, slot, *, bbs=False, timeout=90, acceptance_s=60, dial=None):
        if self.dial != self.calling_hz or not self.client.connected:
            raise HostError('QSY requires a linked station on the calling frequency')
        if self.received_retune_steps is None:
            raise HostError('This station cannot retune')
        timeout, acceptance_s = timeout * self.wire_profile.pace, acceptance_s * self.wire_profile.pace
        generation = self.client.link_generation
        target = self.calling_hz + self.codec.offset_hz(slot, self.qsy_step_hz) if dial is None else dial
        destination = f'{khz(target)} kHz USB dial'
        self.client.terminal_seen = True
        self.qsy_slot = slot if dial is None else dial
        def current():
            if generation != self.client.link_generation or not self.client.connected or self.client.closed:
                raise HostError('Link changed during QSY')
        def wait(steps, deadline=None):
            try:
                while True:
                    current()
                    if deadline is not None and self.client.clock() >= deadline:
                        raise TimeoutError('Connected retune timed out')
                    try:
                        yield next(steps)
                    except StopIteration as done:
                        return done.value
            finally:
                steps.close()
        def accepted(text):
            words = re.findall(r"[A-Z]+(?:'[A-Z]+)?", text.upper().replace('’', "'"))
            return (len(text) <= 80 and 0 < len(words) <= 8 and '?' not in text
                    and not set(words) & {"CAN'T", 'CANT', 'CANNOT', "WON'T", 'WONT',
                        'NOT', 'NO', "DON'T", 'DONT', 'UNABLE', 'NEGATIVE',
                        'CANCEL', 'WAIT', 'STOP', 'IF', 'BUT', 'MAYBE', 'MIGHT'}
                    and (words[0] in ('OK', 'OKAY', 'YES', 'GO') or words == ['QSY']
                         or words in (['I', 'CAN', 'QSY'], ['I', 'WILL', 'QSY'])))
        try:
            yield from wait(self.client.drain_steps(timeout=timeout))
            after = self.client.message_sequence
            self.client.send_text(
                f"The BBS runs off the calling frequency. Let's QSY to {destination}. "
                f"Type OK and I'll count down {QSY_COUNTDOWN_S} s; we both retune and keep this link. "
                "Then type anything, or I go back."
                if bbs else f"Let's QSY to {destination}. Type OK and I'll count down {QSY_COUNTDOWN_S} s; "
                            "we both retune and keep this link. Then type anything, or I go back.")
            self._phase('waiting for plain invitation delivery')
            yield from wait(self.client.drain_steps(timeout=timeout))
            self._phase('waiting for plain QSY acceptance', acceptance_s)
            try:
                yield from wait(self.client.wait_message_steps(accepted, after=after, timeout=acceptance_s))
            except TimeoutError:
                self.client.send_text(f'No QSY acceptance received. Staying on {khz(self.calling_hz)} kHz USB dial.')
                return False
            self.client.send_text(f'QSY in {QSY_COUNTDOWN_S} s to {destination}.')
            yield from wait(self.client.drain_steps(timeout=timeout))
            self._phase('waiting for QSY countdown', QSY_COUNTDOWN_S)
            moving = self.client.clock() + QSY_COUNTDOWN_S
            while self.client.clock() < moving:
                current()
                yield min(.1, moving - self.client.clock())
            yield from wait(self._linked_move_steps(target, generation), self.client.clock() + timeout)
            after = self.client.decoded_sequence
            deadline = self.client.clock() + min(timeout, self.wire_profile.qsy_recovery_s)
            self._phase('waiting for plain peer arrival', min(timeout, self.wire_profile.qsy_recovery_s))
            while True:
                current()
                if self.client.decoded_sequence > after:
                    break
                if self.client.clock() >= deadline:
                    raise TimeoutError('No peer data arrived on the new dial')
                yield .1
            self.client._terminal_pending.clear()
            self.client.send_text(f'Arrived on {khz(target)} kHz.' + ('' if bbs else ' Type BBS.'))
            self._state(State.CONNECTED)
            return True
        except Exception as error:
            recovery = yield from self._qsy_recover_steps(generation)
            if generation == self.client.link_generation and self.client.connected:
                self.client.send_text(f'QSY failed: {error}; {recovery}.')
            self._state(State.CONNECTED if self.client.connected and self.dial == self.calling_hz else State.FAILED)
            raise HostError(f'QSY failed: {error}; {recovery}') from None
        finally:
            self.qsy_slot = self.qsy_phase = self.qsy_until = None

    def received_tuned(self, target):
        """Publish a completed owner move, including completion racing cancellation."""
        self._qsy_last_dial = target
        if self.dial != target:
            self.tuned(target)
            if self.wire_profile.accept_before_move:
                self.qsy_generation = self.client.link_generation if target != self.calling_hz else None
            self.client.busy = None
            self.client.event(Event('tune', str(target)))

    def received_qsy_target(self, request, origin):
        absolute = re.fullmatch(r'<QSYF>([0-9]{12})</QSYF>', request)
        match = re.fullmatch(r'<(Q|QF):(-?[0-9]+)>', request)
        step = re.fullmatch(r'<QSY([UD])>', request)
        if step is not None and origin is not None:
            return origin + (1 if step[1] == 'U' else -1) * self.qsy_step_hz
        if absolute is not None:
            value = target = int(absolute[1])
        elif match is not None:
            value = int(match[2])
            target = value if match[1] == 'QF' else origin + value * 10 if origin is not None else None
        else:
            raise ValueError('Expected a measured QSY request')
        if request == '<Q:0>' and origin is not None:
            # Stay: OpenSlot's default, which a CHAT station answers with <QSYR> where it is.
            return origin
        if self.qsy_step_hz != 750 and target is not None:
            return target
        if (not value or target == origin
                or target not in {self.calling_hz + n for n in SLOT_OFFSETS}):
            raise ValueError('QSY must select one of the ten 750 Hz slots')
        return target

    def _accept_steps(self, timeout):
        """Deliver <QSYR>. True once nothing of the peer is heard here: it moved without it."""
        asked, steps = self.client.clock(), self.client.drain_steps(timeout=timeout)
        try:
            while True:
                try:
                    hint = next(steps)
                except StopIteration:
                    return False
                if (self.ear is not None and self.client.clock() - asked >= QSY_COUNTDOWN_S
                        and self.ear.quiet_s() >= QSY_GONE_S * self.wire_profile.pace):
                    return True
                yield hint
        finally:
            steps.close()

    def _clear_steps(self, hushed):
        """Listen on the new dial until it is clear, or the peer itself is read there."""
        moved = self.client.clock()
        while (listened := self.client.clock() - moved) < QSY_LISTEN_S or not self.ear.clear():
            if self.ear.data_within(listened):
                return
            if self.client.clock() - hushed >= QSY_HUSH_S:
                raise PeerGone(f'{khz(self.dial)} kHz is in use')
            yield .1

    def _found_steps(self, after, moved, deadline):
        """Wait for any sign of the peer on the new dial: text, data of its own, or our text delivered."""
        while not (any(seq > after for seq, _ in self.client.messages)
                   or self.client.delivered_at > moved
                   or self.ear.data_within(self.client.clock() - moved)):
            if self.client.clock() >= deadline:
                raise PeerGone(f'nothing heard from the peer on {khz(self.dial)} kHz')
            yield .1

    def answer_qsy_steps(self, request, *, after=None, timeout=90,
                         generation=None, origin=None):
        """Follow an absolute destination or an offset from the actual dial.

        The modem owner acknowledges received DATA and confirms physical unkey
        before tuning. Unrelated outbound text remains queued across the move.
        A stay (<Q:0>) is accepted at once: the inviter sends <TL> only after
        our <QSYR>.
        A peer that moves before our <QSYR> reaches it leaves the old dial silent.
        We follow it, key nothing until the new dial is clear, and send <TL>.
        """
        origin = self.dial if origin is None else origin
        target = self.received_qsy_target(request, origin)
        stay = target == origin
        generation = self.client.link_generation if generation is None else generation
        after = self.client.message_sequence if after is None else after
        def current_link():
            if (self.client.link_generation != generation or not self.client.connected
                    or self.client.closed):
                raise HostError('Link changed during received QSY')
        current_link()
        if self.received_retune_steps is None and not stay:
            raise HostError('Received QSY needs a modem-owner retune adapter')
        self.qsy_receiving = True
        self.qsy_slot = 0 if stay else next(
            (slot for slot in self.codec.slots if self.codec.offset_hz(slot) == target - self.calling_hz),
            target)
        first, gone, silent = self.wire_profile.accept_before_move, False, False
        self.qsy_phase = ('accepting a stay' if stay else
                          'waiting for received DATA acknowledgement and physical unkey')
        def wait(steps, deadline=None):
            try:
                while True:
                    current_link()
                    if deadline is not None and self.client.clock() >= deadline:
                        raise TimeoutError('QSY recovery bound expired')
                    try:
                        hint = next(steps)
                    except StopIteration as done:
                        current_link()
                        return done.value
                    yield hint
            finally:
                steps.close()
        try:
            if self.dial != origin:
                raise HostError('Frequency changed before received QSY')
            if first:
                self.client.send_tag('QSYR')
                gone = yield from wait(self.client.drain_steps(timeout=timeout) if stay else
                                       self._accept_steps(timeout))
                if gone:
                    self._phase('no answer on the calling dial; following the peer')
                    self.ear.hush()
                    silent, hushed = True, self.client.clock()
                elif not stay:
                    self._phase(f'moving to {khz(target)} kHz in {QSY_COUNTDOWN_S} s', QSY_COUNTDOWN_S)
                    moving = self.client.clock() + QSY_COUNTDOWN_S
                    deadline = self.client.clock() + timeout
                    while self.client.clock() < moving:
                        current_link()
                        if self.client.clock() >= deadline:
                            raise TimeoutError('QSY countdown timed out')
                        yield min(moving, deadline) - self.client.clock()
                    self._phase('waiting for received DATA acknowledgement and physical unkey')
            if not stay:
                end = self.client.clock() + timeout
                transaction = (wait(self._linked_move_steps(target, generation)) if first else
                               self.retune_steps(
                                   lambda: wait(self.received_retune_steps(target, generation))))
                try:
                    for hint in transaction:
                        if self.client.clock() >= end:
                            raise TimeoutError('Received QSY retune boundary timed out')
                        yield hint
                finally:
                    transaction.close()
                self.received_tuned(target)
                if gone:
                    yield from wait(self._clear_steps(hushed))
                    self.ear.speak()
                    silent, moved = False, self.client.clock()
                if first:
                    deadline = self.client.clock() + min(timeout, self.wire_profile.qsy_recovery_s)
                    after = self.client.message_sequence
                    self.client.send_tag('TL')
                if not first:
                    self._phase('waiting for peer arrival (<TL>)', timeout)
                    yield from wait(self.client.wait_message_steps(
                        lambda text: any(part.raw == '<TL>' for part in decode_application(text).parts),
                        after=after, timeout=timeout))
                    after = next(seq for seq, text in self.client.messages if seq > after
                                 and any(part.raw == '<TL>' for part in decode_application(text).parts))
            if not first:
                self.client.send_tag('QSYR')
            else:
                if stay:
                    deadline = self.client.clock() + min(timeout, self.wire_profile.qsy_recovery_s)
                self._phase('waiting for peer arrival (<TL>)', max(0, deadline - self.client.clock()))
                yield from wait(self._found_steps(after, moved, deadline) if gone else
                                self.client.wait_message_steps(
                    lambda text: True, after=after,
                    timeout=max(0, deadline - self.client.clock())), None if gone else deadline)
            self.mail_ready()
            self._phase('waiting for peer opening signal report', None if first else timeout)
            # A peer's opening report may be absent after accepting on the old dial.
            if not first:
                yield from wait(self.client.wait_message_steps(
                    lambda text: text.startswith('de ') and any(
                        part.tag == 'R' for part in TextParser().feed(text, final=True)),
                    after=after, timeout=timeout))
            yield from wait(self.opening_steps(timeout=timeout))
            self._state(State.CONNECTED)
        except GeneratorExit:
            # Cancellation does not undo a completed physical move.
            raise
        except BaseException as error:
            if gone and not silent and isinstance(error, PeerGone):
                # We keyed on this dial, so the link ends and is identified on it.
                self._state(State.FAILED)
                raise PeerGone(f'{error}; ending the link') from None
            if first:
                recovery = yield from self._qsy_recover_steps(generation)
            self._state(State.FAILED)
            if first:
                raise (PeerGone if silent else HostError)(f'{error}; {recovery}') from None
            raise
        finally:
            if gone:
                self.ear.speak()
            self.qsy_receiving = False
            self.qsy_slot = self.qsy_phase = None

    def answer_qsy(self, request, **kwargs):
        return self.client.finish(self.answer_qsy_steps(request, **kwargs))

    def receive(self):
        """Return one current-link invitation; never run a nested poll loop."""
        if self.client.unmarked:
            return None
        for seq, text in list(self.client.messages):
            if seq <= max(self._handled, self.client.link_message_start):
                continue
            self._handled = seq
            # A single record can carry several control lines.
            for line in text.splitlines():
                if re.fullmatch(r'<(?:Q:-?[0-9]+|QF:[0-9]+)>|<QSYF>[0-9]{12}</QSYF>', line) or (
                        self.wire_profile.accept_before_move and re.fullmatch(r'<QSY[UD]>', line)):
                    return line, seq, self.client.link_generation, self.dial
        return None

    def close_steps(self, *, timeout=None, cancelled=lambda: False, abort_only=False):
        """Bound the close and confirm unkey; abort_only cannot transmit a disconnect."""
        client = self.client
        if timeout is None:
            timeout = self.wire_profile.close_s
        end = client.clock() + timeout
        # Do not wait for CLEANTXBUFFER's answer: FAILED is normal for an over
        # in flight, and a missing answer must never prevent DISCONNECT.
        failed = False
        # ABORT preserves LISTEN; close incoming admission before the unkey wait.
        # Error cleanup must never ask the host to send an on-air close frame.
        stop = lambda: client.set_listening(False, wait=False)
        commands = (stop,) if abort_only else (stop, lambda: client.clean_buffer(wait=False), client.end_link)
        for command in commands:
            try:
                command()
            except (HostError, OSError):
                # A broken host still gets every best-effort stop command. If
                # ABORT also fails, propagate so run() stops the local runtime.
                failed = True
        while abort_only or failed or cancelled() or client.connected or client.ptt or client.pending:
            if abort_only or failed or cancelled() or client.clock() >= end:
                yield from self.drop_steps(timeout)
                return
            yield .1

    def drop_steps(self, timeout=None):
        """End the link here without a word to the other station, and confirm unkey. LISTEN stays as it is."""
        client = self.client
        if timeout is None:
            timeout = self.wire_profile.close_s
        yield from client.abort_steps(timeout)

    def farewell_steps(self, text='73', *, timeout=None, cancelled=lambda: False):
        client = self.client
        if timeout is None:
            timeout = FAREWELL_IDLE_S
        start = client.clock()
        end, hard_end = start + timeout, start + 60
        before = cursor = client.sequence
        messages = client.message_sequence
        client.close_answered = False
        buffered, received = client.buffer, client.received
        drained = peer_close = disconnected = False

        def expired():
            nonlocal end, cursor, messages, buffered, received, drained, peer_close, disconnected
            now = client.clock()
            if cancelled() or now >= min(end, hard_end):
                return True
            progress = False
            for seq, line in client._lines:
                if seq <= cursor:
                    continue
                words = line.split()
                if words[:1] == ['BUFFER'] and len(words) == 2:
                    try:
                        remaining = int(words[1])
                    except ValueError:
                        continue
                    if remaining < 0:
                        continue
                    fresh_zero = (remaining == 0 and not drained
                                  and client._sent_after is not None
                                  and not (client.data_writer and client.data_writer.pending)
                                  and seq > client._sent_after)
                    progress |= remaining < buffered or fresh_zero
                    drained |= fresh_zero
                    buffered = remaining
                elif line == 'DISCONNECTED' and not disconnected:
                    disconnected = progress = True
            for seq, message in client.messages:
                if seq > messages and not peer_close and any(
                        part.tag == 'DISC' for part in TextParser().feed(message, final=True)):
                    peer_close = progress = True
            # The peer still holding the turn with a delivery is the link moving:
            # our farewell keys behind it.
            progress |= client.received > received
            cursor, messages, received = client.sequence, client.message_sequence, client.received
            if progress:
                end = now + timeout
            return False

        asked = False
        try:
            if not cancelled():
                if text is None:
                    words = ''
                elif not client.unmarked:
                    words = text + emit_tag('DISC')
                elif goodbye := client.peer.speaks.goodbye:
                    words = goodbye.format(text=text, call=client.idcall or client.mycall)
                else:
                    words = text if text != '73' else ''
                if words:
                    client.send_text(words)
                yield from client.drain_steps(timeout=60, cancelled=expired)
                if not expired():
                    client.set_listening(False, wait=False)
                    client.end_link()
                    asked = True
                    end = client.clock() + timeout
                    while True:
                        if expired():
                            break
                        if not (client.connected or client.ptt or client.pending):
                            client.close_answered = not any('END NOT RECEIVED' in line for line in client.since(before))
                            return
                        yield .1
        except (HostError, TimeoutError, ValueError, OSError):
            # Delivery is best effort. A missing peer ACK must never leave ARQ
            # querying forever instead of issuing the host close commands.
            pass
        # A DISCONNECT not yet asked gets the close bound to key: a
        # station reports DISCONNECTED 4.5-6.3 s after it, and an ABORT behind it at once
        # leaves the peer to its own timeout.
        yield from self.close_steps(cancelled=(lambda: True) if asked else cancelled)

    def farewell(self, text='73', *, timeout=None):
        self.client.finish(self.farewell_steps(text, timeout=timeout))


def khz(hz):
    return 'unknown' if hz is None else f'{hz / 1e3:.3f}'


def age(seconds):
    if seconds < 1:
        return 'now'
    return elapsed(seconds)


#: What a station heard doing this is not doing: holding a link.
LEFT_BY = {'beacon': 'beaconing', 'rup-beacon': 'beaconing', 'cq': 'calling CQ', 'broadcast': 'sending to others'}
#: Audio a monitor's reader can be behind by.
STALE_HEARD_S = 30
#: Unread this long, a linked peer is also listened for as a station that has left.
PEER_UNREAD_S = 10
COVERAGE_WINDOW_S = 60
COVERAGE_NOTICE_S = 300
COVERAGE_LOSS_SHARE = 0.02
#: What each step of a QSY looks like to the operator.
QSY_SAID = {
    'waiting for peer auto-QSY readiness (<AWQ> or <Q>)': 'waiting until {peer} is ready to move',
    'waiting for local delivery': 'our text goes out first',
    'waiting for invitation delivery': 'sending the invitation',
    QSY_LISTENING: 'listening for {peer} on the new frequency',
    'waiting for peer acceptance (<QSYR>)': 'waiting for {peer} to accept',
    'waiting for opening signal report': 'waiting for the signal report from {peer}',
    'waiting for peer opening signal report': 'waiting for the signal report from {peer}',
    'waiting for QSY countdown': 'moving in a few seconds',
    'waiting for peer arrival (<TL>)': 'moved; waiting for {peer}',
    'waiting for plain peer arrival': 'moved; waiting for {peer}',
    'waiting for plain invitation delivery': 'sending the invitation',
    'waiting for plain QSY acceptance': 'waiting for {peer} to accept',
    'waiting for received DATA acknowledgement and physical unkey': 'acknowledging the invitation',
    'waiting for a peer QSY invitation': 'waiting for {peer} to choose a slot',
    'no answer on the calling dial; following the peer': 'no answer here; following {peer}'}
#: The passive watch dropping a channel to keep up with the audio, and taking it back.
SHED = 'not read for now: the computer is behind the audio'
RESUMED = 'read again: the computer has caught up'


def channel_frequency(band, slot, codec=DEFAULT_CODEC):
    if isinstance(slot, str) and slot.startswith('hz:'):
        return int(slot[3:])
    return CALLING_HZ[band] if slot is None else slot_frequency(band, slot, codec)


def label(slot):
    if isinstance(slot, str) and slot.startswith('hz:'):
        return f'{khz(int(slot[3:]))} kHz'
    return 'CF' if slot is None else f'slot {slot}'


def mode_name(mode):
    return MODES[mode].name if mode else ''


def slot_line(activity):
    """`slot 1 busy: VARA KD5LEE? ↔ AI7EQ chatting, level 3, 2 min (one side heard)`,
    `slot 1 busy (ARDOP link)`, `slot 11 signal`, `CF quiet`."""
    a, name = activity, label(activity.slot)
    if a.state != 'busy':
        return f'{name} {a.state}'
    if not a.calls:
        return f'{name} busy ({mode_name(a.mode) or "VARA"} link)'
    lasted = a.at - a.since if a.since is not None else 0
    said = ', '.join(filter(None, (f'{mode_name(a.mode)} {a.who()} {a.stage}'.strip(), a.level and f'level {a.level}', a.form,
                                   lasted >= 60 and age(lasted))))
    return f'{name} busy: {said}' + (' (one side heard)' if a.one_side else '')


def follow_line(said, *, frequency=None):
    """`[slot 1 ARDOP] AI7EQ: de AI7EQ <R-10>`, `[slot 1 VARA] idle or polling`."""
    channel = label(said.slot)
    if frequency is not None and not isinstance(said.slot, str):
        channel += f' {khz(frequency)} kHz'
    if said.mode:
        channel += f' {mode_name(said.mode)}'
    if said.kind in ('coverage', 'warning'):
        return f'[{channel}] {said.kind}: {said.text}'
    station = f'{said.station} ({said.identity or "signed"}): ' if said.station else '?: '
    return Said(f'[{channel}] {station}', said.text)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


@dataclass
class Heard:
    """One `CQFRAME CALL-SLOT BW` report, or one advanced beacon off the KISS port. A
    beacon (-9, or advanced) and a CQ with no slot suffix are answered on the calling
    frequency unless heard on a watched channel; the advanced beacon is narrow."""
    n: int
    call: str
    slot: int | str | None
    bw: int
    sn: float | None
    at: float
    beacon: bool = False
    grid: str = ''
    status: str = ''
    via: str = ''
    band: int | None = None
    keyed: str = ''
    observation: Observation | None = None
    observation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    revision: int = 1
    offers: str = ''
    live: bool = True

    @classmethod
    def parse(cls, n, report, sn, at, codec=DEFAULT_CODEC):
        _, call, bw = report.split()
        try:
            base, slot = codec.decode(call)
        except ValueError:
            return cls(n, base_call(call), None, int(bw), sn, at)
        return cls(n, base, slot, int(bw), sn, at, beacon=slot is None)

    @classmethod
    def advanced(cls, n, text, sn, at):
        match = BEACON_TEXT.fullmatch(text)
        if match is None:
            raise ValueError(f'not a CHAT beacon: {text!r}')
        status, grid, call = match.groups()
        return cls(n, call, None, 500, sn, at, beacon=True, grid=grid.upper(), status=status)


VMAIL = re.compile(r'(?:(?:<QSYR>|<TL>)\r\n)?<SM>((?:<(?:TO|FRM|TME|SBJ):[^<>\r\n]*>)*)<MSG:([^<>]*)>', re.S)


@dataclass(frozen=True)
class ApplicationMessage:
    parts: tuple
    envelope: str | None = None
    opening: str | None = None


def decode_application(text):
    prefix, separator, rest = text.partition('\r\n<SM>')
    if text.startswith('<SM>') or separator:
        envelope = '<SM>' + rest if separator else text
        parts = ()
        if separator:
            parts = tuple(TextParser().feed(prefix, final=True))
            report = bool(parts and re.fullmatch(r'de [A-Za-z0-9/-]+\s*', parts[0].raw)
                          and any(part.tag == 'R' for part in parts))
            if not (any(part.tag for part in parts) and all(
                    part.tag or not part.raw.strip() or report and i == 0
                    for i, part in enumerate(parts))):
                return ApplicationMessage((Text(text),))
        match = VMAIL.match(envelope)
        if match is not None:
            tail = envelope[match.end():]
            if not tail:
                return ApplicationMessage(parts, match.group())
            # K9AJC 2026-12-16 host.jsonl:359 appends its opening after the VMail.
            if re.fullmatch(r'\r\nde [A-Za-z0-9/-]+ <R[+-][0-9]{2}> <S:[A-Z]+>', tail):
                opening = tail[2:]
                return ApplicationMessage(parts + tuple(TextParser().feed(opening, final=True)),
                                          match.group(), opening)
            # NC3Z 2026-12-20 14:48Z ends it with the signal report alone.
            if re.fullmatch(r'\r\n<R[+-][0-9]{2}>', tail):
                return ApplicationMessage(parts + tuple(TextParser().feed(tail[2:], final=True)), match.group())
        return ApplicationMessage(parts, envelope)
    if '<SM>' in text:
        return ApplicationMessage((Text(text),))
    return ApplicationMessage(tuple(TextParser().feed(text, final=True)))


@dataclass(frozen=True)
class VMail:
    """Direct and forwarded VMail with optional TO/FRM/TME fields."""
    subject: str
    body: str
    sender: str | None = None
    recipient: str | None = None
    composed: str | None = None

    @classmethod
    def parse(cls, text):
        match = VMAIL.fullmatch(text)
        if match is None:
            return None
        fields = {}
        for name, value in re.findall(r'<(TO|FRM|TME|SBJ):([^<>\r\n]*)>', match[1]):
            if name in fields or (name != 'SBJ' and not value):
                return None
            fields[name] = value
        # Address fields may contain an email address. Keep the
        # original author distinct from the connected station carrying the mail.
        for name in ('TO', 'FRM'):
            if name in fields and (len(fields[name]) > 254 or
                                   any(c.isspace() or not c.isprintable() for c in fields[name])):
                return None
        if 'TME' in fields:
            try:
                datetime.strptime(fields['TME'], '%Y-%m-%d %H:%M:%S')
            except ValueError:
                return None
        return cls(fields.get('SBJ', ''), match[2], fields.get('FRM'),
                   fields.get('TO'), fields.get('TME'))

    def wire(self):
        text = '<SM>'
        for name, value in (('TME', self.composed), ('FRM', self.sender), ('TO', self.recipient)):
            if value is not None:
                text += f'<{name}:{value}>'
        text += f'<SBJ:{self.subject}><MSG:{self.body}>'
        if self.parse(text) != self:
            raise ValueError('a VMail cannot contain < or >')
        return text


class Mail(Protocol):
    def waiting(self, peer: str) -> list[tuple[object, VMail]]: ...
    def handed(self, copy_id: object, ack: str | None) -> None: ...
    def arrived(self, peer: str, vmail: VMail) -> bool: ...


@dataclass(frozen=True)
class BBSFile:
    name: str
    created: str
    size: int


def bbs_files(text):
    """One BL envelope of newline-separated triples, or `No file` from a board that has none.

    Preserve raw replies in the session log; accept only the documented rows.
    """
    if len(text.encode('utf-8')) > 65536:
        raise ValueError('BBS directory is over 64 KiB; the session log has it')
    if not (text.startswith('<BL:') and text.endswith('>')):
        raise ValueError('BBS directory not understood; the session log has it')
    rows = text[4:-1].splitlines()
    if [row.strip().lower() for row in rows] == ['no file']:
        return []
    if rows and not rows[-1]:
        rows.pop()  # The closing bracket sits on its own line.
    if not rows or len(rows) > 500:
        raise ValueError('BBS directory is empty or too long; the session log has it')
    files = []
    for row in rows:
        parts = row.split('|')
        if (len(parts) != 3 or not parts[0] or any(ord(c) < 32 for c in parts[0])
                or any(c in parts[0] for c in '<>')
                or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', parts[1])
                or not re.fullmatch(r'[0-9]{1,12}', parts[2])):
            raise ValueError('BBS directory not understood; the session log has it')
        files.append(BBSFile(parts[0], parts[1], int(parts[2])))
    return files


#: Tags claiming QSY readiness or a service, never sent where the profile has neither.
UNOFFERED = frozenset({'S', 'AWQ', 'AWAY', 'Q', 'QF', 'QSF', 'QSYD', 'QSYU', 'QSYF', 'QSYR', 'QJO', 'VW'})

OUTGOING = {'cq': 'a CQ', 'call': 'a call', 'answer': 'an answer', 'beacon': 'a beacon'}


@dataclass
class Operator:
    """What the operator set, which every protocol in one console honours alike."""
    away: str | None = None
    #: VMails left since `/away`, reported by `/back`.
    new_vmails: int = 0
    auto: bool = True
    verbose: bool = False
    #: Where a caller may leave a VMail, when only some of the console's protocols take one.
    vmail_on: str | None = None
    #: The <S:...> letters offered; None offers VMail wherever anything is offered.
    offered: str | None = None
    #: Every caller enters the board once its link settles off a calling frequency.
    bbs_answer: bool = False
    #: The display shows every burst itself, and a status line all the time.
    bursts: bool = False
    steady: bool = False
    #: The `monitoring` line shown last, until another protocol says something else of its state.
    monitoring: str | None = None


class _Shared:
    """A Session attribute that lives in its shared `Operator`, one of its own until Roam shares one."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, session, owner=None):
        if session is None:
            return self
        return getattr(vars(session).setdefault('operator', Operator()), self.name)

    def __set__(self, session, value):
        setattr(vars(session).setdefault('operator', Operator()), self.name, value)


def auto_text(on):
    return ('Auto-answer: on; calls are answered (/auto off stops that)' if on else
            'Auto-answer: off; calls go unanswered in every mode, and calls you place still work (/auto on answers)')


class Session:
    """One attended session: monitor the calling frequency, answer a heard CQ, call or
    call CQ, chat, and return. `say` is the operator's screen, `emit` the desk's
    events.jsonl, `arm` the keying line and `line_state` its readback. `caller` names
    the station behind an incoming attempt that never linked, when the host read it.
    `power` sets the rig's RF power in watts when given them and returns what it reads
    back, through the session's own CAT; `power_clamp_w` is the station's ceiling on it.
    `slots` is the receive-only channel watch (`contact.slots.SlotWatch`), if any.
    `id_interval_s` times idle CW and optional in-chat reminders. Zero disables both. `closing_cwid`
    enables the end-of-QSO CW ID, always retained for a distinct CW callsign.
    `band_tuner` takes the rig to another band's calling frequency and reads its setup
    back; the flow's own tuner, which moves the dial alone, by default."""

    #: Why nothing may be keyed from this session at all, such as a rig not confirmed on its dial.
    transmit_refusal = None
    #: The call variants the link places on request; none where calls take no options, as on VARA.
    call_variants = ()
    #: The level cap, variant and entry-coding knob of the call being placed.
    call_options = (None, None, False)
    distance_known = False
    #: The mode as `/call CALL MODE` names it, where one chat runs several.
    call_mode = None
    #: The send under way was the operator's own command: a listener warns, then keys it.
    operator_send = False
    #: Parked by Roam: the rig is on another channel, so nothing decoded here is booked.
    parked = False
    #: The channel `/band N` moves to, where a link profile has its own calling plan.
    band_channel = None
    #: Ends any link and unproto job, so `/band` need not wait for /bye.
    band_hang_up = None
    #: Ends a link the modem holds but never reported to this session; True when it held one.
    unreported_hang_up = None
    #: Told when nothing this session keyed is left unidentified, so a station that
    #: keeps its own ID schedule owes none for a frame that named us.
    station_identified = None
    beacon_identity = None
    #: True if sent, False if unsent, None while the modem still has the frame.
    modem_id_sent = staticmethod(lambda: False)
    #: The shared listener can lend the dial for a closing ID between calls.
    id_free = None
    id_readback = None
    #: Names the other mode whose contact has the station, on a listener that shares it.
    contact_elsewhere = staticmethod(lambda: None)
    #: The station whose call is due any moment, which an ID now would hold up, or None.
    awaited = staticmethod(lambda: None)
    #: The modes whose own hosts report what they hear on our dial; without it, this session's.
    receiving = None
    away = _Shared()
    new_vmails = _Shared()
    auto = _Shared()
    verbose = _Shared()
    vmail_on = _Shared()
    offered = _Shared()
    bbs_answer = _Shared()

    #: The calling-dial reader beside a PACTOR session, whose decoders `/monitor` switches.
    calling_monitor = None

    def __init__(self, client: Client, flow: Flow, *, say, mailbox: ChatRows, mail: Mail | None = None, emit=lambda kind, **record: None,
                 arm=lambda on: None, line_state=lambda: None, caller=lambda: None,
                 bandwidth=DEFAULT_BW, wait_seconds=SLOT_WAIT_S, slots=None, band_tuner=None, reporter=None, bbs_catalog=None,
                 wall_clock=time.time, bbs_core=None, bbs_say=None, bbs_reload=None,
                 identify=lambda bandwidth, after_peer: False, idcall=None, ident_report=None,
                 id_interval_s=ID_INTERVAL_S, id_reminder=False, closing_cwid=True,
                 power=None, power_clamp_w=None, delivery_evidence=None, delivery_boundary=None,
                 beacon_min=BEACON_MIN, capture_health=lambda: None):
        self.client, self.flow = client, flow
        self._receipts, self._delivered = Receipts(), 0
        from .mail_parking import MailParking
        from ..mailroom.doors import ChatMail
        mailbox.bind(client.mycall, wall_clock, client.clock)
        self.parking = MailParking(self, mailbox, local=mail is None)
        self.mail = ChatMail(self) if mail is None else mail
        self.capture_health = capture_health
        self._capture_beacons_held = False
        self.link = flow.link
        self.link.session = self
        self.power, self.power_clamp_w = power, power_clamp_w
        self._power_owed = None
        self.delivery_evidence, self.delivery_boundary = delivery_evidence, delivery_boundary
        self.semantic = lambda kind, **details: None
        self.report_talk = ReportTalk(say)
        from . import battleship_play, chess_service  # noqa: F401 -- makes their games known
        self.games = GameDesk(self, mailbox.root / 'games')
        self._recovery_failed = False
        self.band_tuner = band_tuner or flow.tuner
        self._rig_awaited = False      # a return waits for the rig to be lent
        self._band_fault = False
        self.band_setup = None
        self.slots = slots
        self.reporter = reporter
        self._shown = {}
        self._transcripts = {}
        self.following = None
        self._follow_tuned = False
        self._follow_hint_shown = False
        self.say, self.emit, self.arm, self.line_state = say, emit, arm, line_state
        #: Seconds the transmission on the air may still last, or None where the rig does not say.
        self.key_left = lambda: None
        self.log = getattr(say, 'log_only', lambda text: None)
        #: Whether this is `talk.Talk`'s conversation: progress goes to the log alone, and a
        #: station that has shown nothing gets plain text rather than a chat opening.
        self.talking = False
        #: A chat opening is under way.
        self._chat_opening = False
        self._id_asked = None
        self.ident_report = ident_report or say
        self.idcall = idcall or client.mycall
        if not isinstance(closing_cwid, bool):
            raise ValueError('closing_cwid must be a bool')
        self.id_interval_s, self.id_reminder = id_interval_s, id_reminder
        client.idcall = self.idcall
        self.id_enabled = True
        self.closing_cwid = closing_cwid or self.idcall.strip().upper() != client.mycall.strip().upper()
        self.keyer = identify
        self.owed = False
        self._unidentified_transmissions = deque()
        self._identified_transmission = 0
        self._first_unidentified_tx = None
        self._tx_dial = None
        self._awaiting_modem_id = False
        self._closing_dial = self._closing_width = None
        self._id_deadline = self._id_return = self._manual_since = None
        self.id_now = False
        self._after_peer = self._dropped = False
        self._identifying = False
        self._id_retry_at = self._closing_id_retry_at = 0.0
        #: Why an ID due now has not keyed, and when the station first refused it.
        self._id_held = self._id_refused_at = None
        self._quit_id_noticed = False
        self._identification_failed = False
        self._identification_messages = []
        # Text naming us restarts the ten-minute clock from here, nothing more.
        self._text_through = -1
        self._text_delivered = -1
        self.caller = caller
        client.pending_caller = lambda: self.caller()
        #: What is known of each station, as `peer.Book`; None takes every link for a CHAT station.
        self.peers = None
        self.roster_miles = {}
        #: The station, the lines that a link we did not end left undelivered, for the console to send again, and
        #: whether the station reads them bare.
        self.unsent = None
        #: The last line of the link before this one with the same station, which it may send once more.
        self._before = None
        #: Told each link as it begins: our call, the other station's, and whether we called.
        self.opened = lambda mycall, call, calling: None
        #: Whether this end called on the link that is up, whatever it was doing when the link came.
        self.outgoing = False
        #: The dialect the operator named for the call being placed.
        self._dialect = None
        #: The link whose chat opening waits for the link to settle.
        self._opening_owed = None
        client.introduce = self._introduce
        self.bandwidth, self.wait_seconds = bandwidth, wait_seconds
        self._width_refusal = None
        self.heard: list[Heard] = []
        self.monitor_heard = MonitorHeard()
        self._messages = []
        self.monitor_log = None
        #: The bursts and the status line of a chat that runs one protocol (air.follow).
        self.air = self.air_protocol = None
        #: The station's own account of what it hears of our peer, shown here or not.
        self.peer_air = None
        self.operator = Operator(offered=flow.services)
        #: The link generation and dial last shown as connected.
        self._shown_link = None
        self._too_wide = {}
        self._audio_lost = {}
        self._coverage_noticed = float('-inf')
        self._bbs_waiting = False
        self._service_hints = set()
        self._opening = False
        self._notice_phase = None
        self._notice_data = None
        self._notice_action = ''
        #: The record arriving, (link generation, length), and when its progress last showed.
        self._receiving = None
        self._away_owed = None
        self._bbs_list_queued = None
        #: Operator lines waiting for the QSY to end, each (link generation, line).
        self._held = deque()
        self._bbs_entry_queued = None
        self._peer_kind = None
        self.compose = None
        self._compose_link = None
        from .email_gateway import EmailClient
        self.email = EmailClient(self)
        from .bbs_client import BBSClient
        self.files = BBSClient(self)
        self.client.raw_transfer = self.files
        from .bbs_server import BBSServer
        self.bbs_host = BBSServer(self, bbs_catalog)
        from .broadcast_client import BroadcastClient
        self.broadcast = BroadcastClient(self)
        self.flow.retune, self.flow.retune_steps = self._retune, self._retune_steps
        self.flow.contact_elsewhere = lambda: self.contact_elsewhere()
        from .mail_collection import MailCollection
        self.mail_collection = MailCollection(self)
        self._linked_at = None
        self._calling_since = self._calling_warned = self._calling_held = None
        self.peer = None
        self.intent = None
        self.slot = None
        self.contact = None
        self.contacts = 0
        self.steps = None
        self.repeat = False
        self._hint = None
        self._called = False
        self.beacon = None
        self._beacon_due = None
        self._beacon_expires = None
        self._beacon_last = None
        self._beacon_now = False
        self._busy_dial = None
        self._beacon_generation = 0
        self.hopping = BeaconHop(CALLING_HZ, client.clock, wall_clock)
        self.hopping.min_minutes = beacon_min
        self._clear_since = None
        self._busy_seen = 0
        self._closing = False
        self._listening = False
        self._quitting = False
        self._force_close = False
        self._operator_return_pending = False
        self._close_failed = None
        from ..bbs.frontends.vchat import VchatEntrance
        self.bbs = VchatEntrance(self, bbs_core, say=bbs_say, reload=bbs_reload)
        self.bbs_host.advertise()
        from .mail_ack import MailAckOwner
        self.mail_ack = MailAckOwner(self)
        self._mail_replies = []
        self.flow.mail_ready = self._mail_ready

    @property
    def calling_hz(self):
        return self.flow.calling_hz

    @property
    def mailbox(self):
        return self.parking.store

    @property
    def _vmail_sent(self):
        return self.mail_ack.busy and self.mail_ack.kind in ('direct', 'parking')

    @property
    def _answer_enabled(self):
        return self.auto and not quiet.on() and self.transmit_refusal is None

    @property
    def _auto_answer(self):
        return self._answer_enabled and not self._closing and not self._quitting

    @property
    def takes_calls(self):
        """Whether a caller is answered now: by auto-answer, or because our own CQ asked for the call."""
        return self.auto or (self.steps is not None and self.intent == 'cq')

    @property
    def gateways(self):
        from ..core.public_data import data_root
        from .mailgate import Book
        return Book(getattr(self, 'gateway_root', None) or data_root(), self.client.mycall,
                    heard=getattr(self, 'gateway_heard', None))

    def ingest_monitor(self, record, *, channel, band, dial_hz=None, live=True):
        """A monitor record; one without a dial was heard on ours when its RF centre is there.

        A message heard as a robust lead and as its P1 copy is one heard row and
        one line naming both forms; the lead's line waits `MESSAGE_HOLD_S` for the copy."""
        from ..shrike.pchat_unproto import parse
        if dial_hz is None and self.link.carrier.levels:
            dial_hz = listening_dial(record, self.flow.dial)
        meta, now = record.get('monitor') or {}, self.client.clock()
        envelope = parse(bytes.fromhex(meta['raw']), 0, 0) if meta.get('event') == 'envelope' else None
        if envelope and envelope.type == b'5':
            from .chat_heard import envelope_heard
            if report := envelope_heard(envelope, now):
                self.gateways.receive(report.source, 'ALL', report.info, 'pactor', dial_hz, self.say,
                                      sn=meta.get('snr_db'), live=live)
            return
        key = envelope is not None and envelope.type in (b'3', b'4') and (
            envelope.sender, envelope.fields[2], envelope.body)
        form = form_of(meta)
        self._messages = [m for m in self._messages if now - m['at'] < MESSAGE_COPY_S]
        if key and (copy := next((m for m in reversed(self._messages)
                                  if m['key'] == key and form not in m['forms']), None)):
            copy['forms'].append(form)
            entry = copy['entry']
            entry.observation = replace(entry.observation, form=' + '.join(copy['forms']))
            if not copy['said']:
                self._say_message(copy)
            return entry
        entry = self.monitor_heard.ingest(self, record, channel=channel, band=band, dial_hz=dial_hz)
        if entry is not None:
            entry.live = live
        if (entry is not None and live and dial_hz == self.flow.dial
                and entry.observation.frame_kind in LEFT_BY
                and entry.observation.validation in ('application check valid', 'CRC valid; X opaque')):
            self._gone_elsewhere(entry.call, LEFT_BY[entry.observation.frame_kind])
        if entry is not None and entry.observation.frame_kind == 'broadcast':
            message = dict(key=key, forms=[form], entry=entry, envelope=envelope, dial=dial_hz,
                           at=now, said=False, live=live, sn=meta.get('snr_db'))
            self._messages.append(message)
            if form != 'robust lead':
                self._say_message(message)
        return entry

    def _say_message(self, message):
        from ..shrike.pchat_unproto import safe_text
        message['said'] = True
        envelope, dial_hz = message['envelope'], message['dial']
        body, recipient = envelope.body, safe_text(envelope.fields[2])
        # A message to one station: <SMP> tells it VMail is parked for it.
        self.say(f'[{"broadcast" if recipient == "ALL" else "message"} '
                 f'{khz(dial_hz) + " kHz" if dial_hz else "dial unknown"} · {" + ".join(message["forms"])}] '
                 f'{safe_text(envelope.sender)} → {recipient}: '
                 + (repr(body.decode('utf-8', 'replace')) if body is not None else 'invalid Base64')
                 + f' ({"VMail waiting; " if body == b"<SMP>" else ""}'
                 f'{envelope.check_mark}; broadcast)')
        if envelope.type in (b'3', b'4') and envelope.check_status == 'valid' and body:
            self.gateways.receive(safe_text(envelope.sender), recipient, body, 'pactor', dial_hz, self.say,
                                  sn=message['sn'], live=message['live'])
        if (body in (b'<SMP>', b'<SMU>') and dial_hz is not None
                and envelope.check_status == 'valid'):
            from ..kestrel.broadcast import Broadcast
            self.mail_collection.notice(Broadcast(1, safe_text(envelope.sender), recipient, body),
                                        dial=dial_hz)

    def _messages_tick(self):
        now = self.client.clock()
        for message in self._messages:
            if not message['said'] and now - message['at'] >= MESSAGE_HOLD_S:
                self._say_message(message)

    def on_calling_channel(self, dial=None):
        dial = self.flow.dial if dial is None else dial
        if self.flow._channel is None:
            return dial in CALLING_HZ.values()
        return self.flow.channel_plan.is_calling(dial)

    def service_ready(self, service, **policy):
        from .chat_services import readiness
        return readiness(self, service, **policy).allowed

    def require_service(self, service, **policy):
        from .chat_services import require
        require(self, service, **policy)

    def check_answer(self, n, observation_id=None, revision=None):
        """The heard row to answer. It may come from an earlier stay on this channel:
        freshness, peer and dial still hold, the stay need not."""
        entry = next((e for e in self.heard if e.n == n), None)
        if entry is None:
            raise ValueError('nothing heard yet' if not self.heard else f'/answer N: N is 1 to {len(self.heard)}')
        validate_heard(entry, observation_id=observation_id, revision=revision,
                              protocol=self.link.profile.protocol, profile=self.link.profile.name,
                              channel=self.flow.channel_plan.id,
                              band=self.flow.band, now=self.client.clock(), max_age=HEARD_STALE_S)
        if entry.observation is not None:
            obs = entry.observation
            if not hasattr(self.client, 'bridge') and obs.attachment_epoch != self.link.attachment:
                raise ValueError('heard attachment is stale')
            target = self._slot_dial(entry.slot)
            if target != entry.observation.dial_hz:
                raise ValueError('heard destination changed; select a fresh observation')
        return entry

    def _slot_dial(self, slot):
        """The dial of a slot as the slot watch names it."""
        if slot is None:
            return self.calling_hz
        if isinstance(slot, str):
            return int(slot.removeprefix('hz:'))
        try:
            return dict(self.flow.channel_plan.slot_dials)[slot]
        except KeyError:
            raise ValueError('slot is not in the active channel plan') from None

    def where(self, entry):
        """The dial `entry` listens on, or None where it named a slot this plan lacks."""
        if entry.observation is not None:
            return entry.observation.dial_hz
        band = entry.band or self.flow.band
        if band == self.flow.band:
            return self._slot_dial(entry.slot)
        return channel_frequency(band, entry.slot, self.flow.codec) if entry.slot else CALLING_HZ[band]

    def listing(self, entry, *, received_unix=None):
        if entry.observation and entry.observation.validation != 'host decoded':
            obs = entry.observation
            dial = (f'{obs.dial_hz / 1000:.3f} kHz USB' if obs.dial_hz is not None else
                    f'{obs.centre_hz / 1000:.3f} kHz RF centre' if obs.centre_hz is not None else
                    f'slot {entry.slot} not in this plan' if entry.slot is not None else 'dial unknown')
            return (f'{entry.n:>3}  {entry.call}  {obs.protocol.upper()} {obs.frame_kind} {dial}  '
                    f'{entry.grid or "grid unknown"}  {obs.form or obs.source}'
                    + (f' ({obs.source} epoch {obs.epoch})' if self.verbose else '')
                    + f'  {mark(obs.validation)}'
                    + (f'  services: {entry.offers}' if entry.offers else '')
                    + ('' if obs.actionable else '; receive-only')
                    + (f'; slot {obs.tentative_slot}, dial not known' if obs.tentative_slot is not None else '')
                    + ('; coverage incomplete' if not obs.coverage_complete else ''))
        place = 'beacon  ' if entry.beacon else f'slot {entry.slot:<3}' if isinstance(entry.slot, int) else 'no slot '
        sn = f'SN {entry.sn:+5.1f}' if entry.sn is not None else 'SN   -- '
        when = (age(self.client.clock() - entry.at) if received_unix is None else
                datetime.fromtimestamp(received_unix, timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ'))
        dial = self.where(entry)
        where = 'not in this plan' if dial is None else f'{khz(dial)} kHz'
        return (f'{entry.n:>3}  {entry.call:<8} {place} {where}  '
                f'{entry.bw:>4} Hz  {sn}  {when}'
                + (f'  {entry.grid} {services(entry.status)}' if entry.grid else '')
                + (f'  {entry.keyed}' if entry.keyed else f'  via {entry.via}' if entry.via else '')
                + (f'  {entry.band} m' if entry.band not in (None, self.flow.band) else ''))

    # -- what the host says ------------------------------------------------------

    def handle(self, event: Event):
        kind, raw = event.kind, event.raw
        if kind in ('tx_record', 'rx_partial', 'rx_record'):
            self.emit(kind, data=raw, generation=event.generation,
                      protocol=self.link.profile.protocol, profile=self.link.profile.name)
            label = {'tx_record': 'TX record to host', 'rx_partial': 'RX partial record',
                     'rx_record': 'RX record'}[kind]
            self.log(f'{label}: {raw}')
            return
        if self.link.fenced and (kind in ('message', 'receiving', 'tag', 'text', 'kiss', 'broadcast')
                                 or kind == 'host' and raw.split()[:1] in (['CONNECTED'], ['DISCONNECTED'])):
            return
        if self.verbose:
            self._verbose_event(event)
        if kind in ('message', 'incomplete', 'peer_protocol_error') or kind == 'host' and raw == 'DISCONNECTED':
            self._receiving = None
        if kind == 'peer_protocol_error':
            detail = json.loads(raw)
            self.emit('peer_protocol_error', peer=self.peer, **detail)
            if self.client.connected and detail['generation'] == self.client.link_generation:
                self._show_unframed(detail)
            return
        if kind in ('host_ready', 'kiss_reopened'):
            self.broadcast.reconnected()
        elif kind == 'pending_unknown':
            self.say(raw)
            self.emit('pending_unknown', detail=raw)
        elif kind == 'pending_attempt':
            detail = json.loads(raw)
            self.say(f'\a{detail["caller"]} called you, but the call was only partly read')
            self.emit('attempt', called=self.client.mycall, dial_hz=self.flow.dial,
                      bandwidth_hz=self.client.bandwidth, **detail)
        elif kind == 'station_identified':
            if raw == 'application text':
                # Text restarts the clock but never settles a closing ID.
                self._remind_from = self.client.clock()
                self._text_through = max(self._text_through, event.sequence)
            else:
                self._identified(event.sequence)
        elif kind == 'host':
            words = raw.split()
            if raw == 'BUFFER 0':
                self._text_delivered = self._text_through
            if raw == 'PTT ON':
                if self.id_enabled and self.client.transmission_count > self._identified_transmission:
                    self.owed = True
                    self._unidentified_transmissions.append((
                        self.client.sequence, self.client.clock(), self.client.transmission_count))
                    if self._first_unidentified_tx is None:
                        self._first_unidentified_tx = self.client.clock()
                self._tx_dial = self.flow.dial
            if (self._closing or self._quitting) and words[:1] in (['PENDING'], ['CONNECTED']):
                if not self._callback(words):
                    self._force_close = True
                    try:
                        self.client.set_listening(False, wait=False)
                    finally:
                        self.client.end_link(abort=True)
                    return
            if words[:1] == ['CQFRAME'] and len(words) == 3:
                self._heard(raw)
            elif words[:1] == ['UNANSWERED'] and len(words) == 3:
                self._unanswered(words[1], int(words[2]))
            elif words[:1] == ['CONNECTED']:
                self.parking.invalidate_notices()
                self.broadcast.selected = None
                mine = callsign(self.client.mycall)
                previous = self.peer if self.contact is not None else None
                self.outgoing = callsign(words[1]) == mine
                self._called_as = words[1] if self.outgoing else words[2] if len(words) > 2 else self.client.mycall
                self.peer = next((call for call in words[1:3] if callsign(call) != mine), previous)
                self._begin(recording_id=event.recording_id)
            elif raw == 'DISCONNECTED':
                if self._closing and self._listening:
                    self.client.set_listening(False, wait=False)
                self.bbs.ended()
        elif kind == 'command' and raw == 'CLEANTXBUFFER':
            self._text_through = self._text_delivered
        elif kind == 'command' and raw.startswith('LISTEN '):
            self._listening = raw != 'LISTEN OFF'
        elif kind == 'kiss':
            self._heard(raw, advanced=True)
        elif kind == 'broadcast':
            from ..kestrel.ui import UIFrame
            envelope = json.loads(raw)
            message = UIFrame.from_ax25(bytes.fromhex(envelope['hex']), command=envelope['command'])
            self.broadcast.received(message, dial=self.flow.dial)
        elif kind == 'broadcast_error':
            self.emit('broadcast_error', detail=raw)
        elif kind == 'receiving':
            got, total = map(int, raw.split())
            now, record = self.client.clock(), (event.generation, total)
            if self._receiving is None or self._receiving[0] != record:
                self._receiving = [record, now]
            elif now - self._receiving[1] >= RECEIVING_S:
                self._receiving[1] = now
                unit = 'characters' if not self.client._messages.octets else 'bytes'
                self.say(f'receiving{f" from {self.peer}" if self.peer else ""}: {got} of {total} {unit}')
        elif kind == 'dialect':
            self._learned(raw)
        elif kind == 'peer_kind' and self.client.peer is None:
            if event.generation == self.client.link_generation and raw != self._peer_kind:
                self._peer_kind = raw
                label = 'CHAT station' if raw == 'chat client' else raw
                self.say(f'{self.peer}: {label}')
                if raw == 'chat client' and self.peers is not None:
                    self._note_peer(dialect='chat')
                if self.client.peer_counted and (self.client.greeted or self.bbs.entry == 'line'):
                    self.parking.start_delivery()
        elif kind == 'message':
            if self._closing or self._quitting:
                # The other operator may have typed this before the link closed.
                words = raw if self.client.unmarked else ''.join(
                    part.raw for part in TextParser().feed(raw, final=True) if part.tag is None)
                if words.strip():
                    self.say(Said(f'{self._from(words)}: ', words.strip()))
                self._received(raw)
                return
            if self._identifying:
                generation = (event.generation if event.generation is not None
                              else self.client.link_generation)
                self._identification_messages.append((generation, event))
                return
            if self.peer and raw.startswith('<GW:'):
                self.gateways.receive(base_call(self.peer), 'ALL', raw.encode(), self.link.profile.protocol,
                                      self.flow.dial, self.say)
            if self.client.unmarked:
                if not self.bbs.message(raw):
                    self.say(raw if self.client.peer.speaks.prompts else f'{self._from(raw)}: {raw}')
                    self._received(raw)
                return
            application = decode_application(raw)
            acknowledged = self.mail_ack.message(
                application, event.sequence if event.sequence is not None else self.client.message_sequence,
                event.generation if event.generation is not None else self.client.link_generation)
            if application.envelope is not None:
                reply = self._mail_reply
                if (self.flow.qsy_receiving
                        and self.flow.qsy_phase == 'waiting for peer arrival (<TL>)'
                        and any(part.tag == 'TL' for part in application.parts)):
                    reply = lambda *args: self._mail_replies.append((self.client.link_generation, args))
                self.emit('rx', text=raw)
                if (vmail := VMail.parse(application.envelope)) is not None:
                    if self.bbs.owned or self.files.active or self.bbs_host.active:
                        if self.link.profile.name != 'pchat':
                            reply('SMF' if self.parking.parking_enabled else 'SMFP')
                    else:
                        self._take(vmail, reply=reply)
                    if application.opening is not None:
                        self.say(Said(f'{self.peer}: ', application.opening))
                        for part in TextParser().feed(application.opening, final=True):
                            if part.tag:
                                self._service_hint(part.raw)
                else:
                    self.say('VMail not understood and not acknowledged; the session log has it')
                return
            if any(part.tag == 'VRP' for part in application.parts):
                if self.client.connected:
                    self.client.send_tag('VRPJ')
                return
            if self.bbs.message(raw):
                return
            if self.bbs_host.message(raw):
                return
            if self.files.message(raw):
                return
            text = raw.replace('\r\n', '\n')
            if PROFILE_RECORD.match(text):
                # Older peers send profile line breaks as literal backslash-n.
                text = text.replace('\\n', '\n')
            self.say(Said(f'{"RX " if self.verbose and not self.operator.bursts else ""}{self._from(text)}: ',
                          text.rstrip('\n')))
            self._received(raw)
            if acknowledged and self.mail_ack.kind == 'direct' and self.mail_ack.result == 'SMR':
                self.semantic('vmail_received')
                self.say(f'{self.peer} acknowledged the VMail')
        elif kind == 'incomplete' and self._bbs_waiting:
            self.emit('bbs_incomplete', peer=self.peer, dial_hz=self.flow.dial, text=raw)
            self.say('BBS reply incomplete; the session log has it')
        elif kind == 'tag':
            self.emit('tag', text=raw)
            if raw.startswith('<LOC:'):
                self._note_peer(grid=raw[5:-1][:8])
            if not event.diagnostic:
                self._service_hint(raw)
                if self.flow.wire_profile.tag_notes:
                    self._tag_note(raw)
        elif kind == 'sent':
            self.emit('tx', text=raw, status='queued')
            self.games.typed(raw)
        elif kind == 'write_complete':
            if json.loads(raw)['disposition'] != 'complete':
                self.mail_ack.interrupt('writer did not confirm complete admission')
            self.bbs.writer_completion(raw)
        elif kind == 'held':
            self.say(f'{"beacon" if self.intent == "beacon" else raw} held: channel busy')
        elif kind == 'cq':
            self._called = True
            self.say(f'calling CQ {raw} on {khz(self.calling_hz)} kHz, '
                     + (f'slot {self.slot}' if self.slot is not None else 'no slot')
                     + self._width(self.client.bandwidth))
        elif kind == 'state':
            self._state(State(raw))
        elif kind == 'tune':
            self.parking.invalidate_notices()
            if self.slots is not None:
                self.slots.retune(int(raw))

    def _received(self, text):
        self.emit('rx', text=text)
        self.games.heard(text)

    def _verbose_event(self, event):
        kind, raw = event.kind, event.raw
        if kind == 'sent':
            preview = raw.replace('\r\n', '\n').replace('\n', ' ↵ ')
            if len(preview) > 160:
                preview = preview[:157] + '…'
            self.say(Said('queued: ', preview))
        elif kind == 'host' and not self.operator.bursts:
            if raw == 'BUSY ON':
                self.say('channel busy')
            elif raw == 'BUSY OFF':
                self.say('channel clear')
            elif raw == 'PTT OFF':
                self.say('transmission ended')
            elif raw.startswith('BUFFER '):
                self.say('nothing waiting to send' if raw == 'BUFFER 0' else
                         f'{raw[7:]} bytes waiting')
            elif raw.startswith('BITRATE '):
                self.say(f'Modem: {raw}')
            elif raw.startswith('SN '):
                self.say(f'RX signal report: {raw[3:]} dB')
            elif raw == 'PENDING':
                self.say('modem: a call or a transmission is starting')
            elif raw == 'CANCELPENDING':
                self.say('modem: it ended')
        elif kind == 'command':
            if raw.startswith('CONNECT '):
                self.say(f'calling: {raw[8:]}')
            elif raw in ('CLEANTXBUFFER', 'DISCONNECT', 'ABORT'):
                self.say({'CLEANTXBUFFER': 'closing: dropping unsent text',
                          'DISCONNECT': 'closing: disconnecting',
                          'ABORT': 'closing: aborting'}[raw])

    def diagnostic(self, kind, **details):
        """Actual runtime observations, delivered on the terminal thread."""
        if kind in ('arbiter', 'tx_meters', 'runtime_failure'):
            self.emit(kind, **details)
            if kind == 'arbiter':
                protocol, outcome = details.get('protocol', 'unknown'), details.get('outcome', 'unknown')
                if not (self.operator.bursts and outcome == 'released'):
                    self.say(f'Station TX {protocol}: {outcome}')
            elif kind == 'tx_meters':
                watts, alc = details.get('peak_watts'), details.get('peak_alc')
                self.say('Station TX meters: peak power ' + ('unavailable' if watts is None else f'{watts:g} W')
                         + ', ALC ' + ('unavailable' if alc is None else f'{alc:g}'))
            else:
                self.say('Station runtime failed: ' + str(details.get('text', 'unknown failure'))[:4096])
            return
        if kind in ('link_recovery', 'capture_rate'):
            if details.get('state') == 'closing':
                self._recovery_failed = True
            self.say(details['text'])
            self.emit(kind, **details)
            return
        if kind == 'receive_late':
            self.emit(kind, **details)
            return
        if kind in ('answer_late', 'peer_heard'):
            self.client.heard_at = self.client.clock()
            if kind == 'answer_late':
                self.emit(kind, **details)
            return
        if kind in ('acknowledged', 'discarded'):
            self.emit('tx', status=kind, bytes=details['bytes'])
        if not self.operator.bursts and kind in ('tx_protocol', 'rx_protocol'):
            text = details['text']
            note = ''
            if kind == 'rx_protocol':
                note = self._receipts.read('rx', text)
            elif m := re.match(r'delivered (\d+) payload bytes to the host', text):
                self._delivered += int(m[1])
            elif ' over=' in text and text.startswith(('tx per-over response', 'answering again for over #')):
                note = self._receipts.note('tx', self._delivered)
            if note:
                if self.verbose:
                    self.say(('←' if kind == 'rx_protocol' else '→') + ' acknowledged' + note)
                return
        if (not self.verbose or kind == 'tx_protocol'
                or self.operator.bursts and kind in ('rx_protocol', 'tx_start', 'tx_end')):
            return
        if kind == 'rx_protocol':
            # These are the decoder's own accepted-frame logs, not names inferred
            # from carrier activity or a pending application write.
            self.say('RX: ' + details['text'])
        elif kind in ('tx_start', 'tx_end'):
            frame = ('CW identification' if details.get('identification') else
                     str(details.get('packet_kind', 'audio')).removeprefix('session-').replace('-', ' '))
            facts = []
            if details.get('over_id') is not None:
                facts.append(f'over {details["over_id"]}')
            if details.get('speed_level') is not None:
                facts.append(f'level {details["speed_level"]}')
            if details.get('retry'):
                facts.append('retry')
            suffix = f' ({", ".join(facts)})' if facts else ''
            if kind == 'tx_start':
                verb = 'sending' if details.get('keyed') else 'playing audio; key not confirmed'
            else:
                verb = {'sent': 'sent', 'refused': 'refused; not sent',
                        'error': 'failed; it may be incomplete',
                        'dry_run': 'played; the transmitter is not armed',
                        'unconfirmed': 'finished; key not confirmed'}[details['outcome']]
            self.say(f'TX {verb}: {frame}{suffix}')
        elif kind == 'acknowledged':
            (self.log if self.operator.bursts else self.say)(f'{details["bytes"]} bytes acknowledged')
        elif kind == 'discarded':
            self.say(f'{details["bytes"]} bytes dropped, not acknowledged')
        elif kind == 'dropped':
            self.say(f'{details["count"]} verbose lines skipped: the terminal was busy')

    def _heard(self, report, advanced=False, *, sn=None, via='', slot=None, frame=None):
        """`via` names the monitored channel a frame was heard on off our own; a
        beacon or unsuffixed CQ sits there; a suffixed CQ advertises its slot."""
        if self.parked:
            return
        n, now = len(self.heard) + 1, self.client.clock()
        try:
            entry = (Heard.advanced(n, report, sn if via else self.client.snr, now) if advanced
                     else Heard.parse(n, report, sn if via else self.client.snr, now, self.flow.codec))
        except ValueError:
            return
        entry.via, entry.band = via, self.flow.band
        partners = None
        if not entry.beacon and via and slot is not None:
            advertised = f'advertising slot {entry.slot}' if entry.slot else 'no slot advertised'
            entry.keyed = f'keyed on {via}'
            state, calls = self._shown.get(slot, ('', ()))
            if state == 'busy' and entry.call in calls:
                partners = [call for call in calls if call != entry.call]
                entry.keyed += ' in a link' + (' with ' + ' ↔ '.join(partners) if partners else '')
            entry.keyed += f', {advertised}'
        rx_dial = self._slot_dial(slot) if via else self.flow.dial or self.calling_hz
        entry.slot, dial = self.flow.channel_plan.listens(entry.slot, rx_dial)
        entry.observation = Observation(entry.observation_id, entry.revision, 'vara' if via else self.link.profile.protocol,
            self.flow.channel_plan.id, MODES['vara'].profile if via else self.link.profile.name,
            dial, 'USB dial', via or 'VARA host', self.client.link_generation, now, now,
            'beacon' if entry.beacon else 'cq', frame.hex() if frame is not None else report,
            'host decoded', True, peer=entry.call, bandwidth_hz=entry.bw,
            channel_revision=self.flow.channel_plan.revision, attachment_epoch=self.link.attachment)
        self.heard.append(entry)
        if self.slots is not None:
            self.slots.heard(entry.call, None if entry.beacon else entry.slot)
        received_unix = int(time.time())
        self.hopping.observe(entry.band, entry.call, 'beacon' if entry.beacon else 'cq')
        self.say(self.listing(entry, received_unix=received_unix))
        self.emit('heard', rf_source='beacon' if entry.beacon else 'cq',
                  rx_frequency_hz=rx_dial + 1500, received_unix=received_unix, n=entry.n, call=entry.call, slot=entry.slot, beacon=entry.beacon,
                  band_m=entry.band, dial_hz=dial, bandwidth_hz=entry.bw, sn=entry.sn,
                  report=report, **(dict(via=via) if via else {}),
                  **(dict(mode='VARAC') if via and not self.link.carrier.mail_notices else {}),
                  **(dict(frame=frame.hex()) if frame is not None else {}),
                  **(dict(link_partners=partners) if partners is not None else {}),
                  **(dict(grid=entry.grid, status=entry.status) if entry.grid else {}))
        if entry.beacon and self.link.carrier.mail_notices:
            self.parking.heard(entry.call, rx_dial)
        if not via:
            self._gone_elsewhere(entry.call, LEFT_BY['beacon' if entry.beacon else 'cq'])

    def _unanswered(self, called, width):
        """A caller asked for more bandwidth than this station answers; its repeats are said once."""
        now = self.client.clock()
        if now - self._too_wide.get((called, width), -TOO_WIDE_S) >= TOO_WIDE_S:
            self.say(f'a station called {called} at {width} Hz; not answered: '
                     f'the limit here is {self.client.answer_max} Hz')
        self._too_wide[called, width] = now

    def _heard_slot(self, slot, found):
        """A beacon, CQ, ID or broadcast in a mode other than VARA. A CQ's own slot is where it is answered."""
        dial, via = self._slot_dial(slot), label(slot)
        if found.message is not None:
            self.broadcast.received(found.message, dial=dial, via=f'{via} {mode_name(found.mode)}', mode=found.mode)
            return
        if self.parked:
            return
        now, plan = self.client.clock(), self.flow.channel_plan
        slot, dial = plan.listens(found.entry.slot, dial)
        entry = replace(found.entry, n=len(self.heard) + 1, at=now, via=via, band=self.flow.band, slot=slot)
        entry.observation = Observation(entry.observation_id, entry.revision, found.mode, plan.id,
            MODES[found.mode].profile, dial, 'USB dial', via, self.client.link_generation, now, now, found.frame,
            found.evidence, found.check, True, peer=entry.call, bandwidth_hz=entry.bw,
            channel_revision=plan.revision, attachment_epoch=self.link.attachment)
        self.heard.append(entry)
        if found.frame != 'id':
            self.hopping.observe(entry.band, entry.call, found.frame)
        self.say(self.listing(entry))
        self.emit('heard', mode=found.mode.upper(), n=entry.n, call=entry.call, slot=slot, via=via,
                  band_m=entry.band, dial_hz=dial, channel=plan.id, beacon=entry.beacon, grid=entry.grid,
                  status=entry.status, frame_kind=found.frame, validation=found.check,
                  bandwidth_hz=entry.bw, received_unix=int(time.time()))

    def _state(self, state):
        self.emit('state', state=state.value, dial_hz=self.flow.dial)
        at = self._width(self.client.bandwidth)
        said = {
            State.SNIFFING: f'sniffing slot {self.slot} ({khz(self.flow.dial)} kHz) for {SNIFF_S} s',
            State.WAITING: f'waiting on {self._place()}{at} for {self.wait_seconds} s',
            State.CONNECTING: f'connecting {self.peer} on {khz(self.flow.dial)} kHz{at}',
            State.MONITORING: f'monitoring {khz(self.flow.dial)} kHz{self._modes() or at}, {self._answering()}'
                              + (f', beacon every {self.beacon} min' if self.beacon else '')
                              + ''.join(f'; {slot_line(a)}' for a in self._watched() if a.state == 'busy'),
        }.get(state) if state is not State.CONNECTED else self._connected_line()
        if self.receiving is not None:
            # Every protocol of one console monitors the same dial.
            if state is State.MONITORING and said == self.operator.monitoring:
                return
            self.operator.monitoring = said if state is State.MONITORING else None
        if state is State.CONNECTED and said and self.intent not in ('answer', 'call') and not self.away:
            said = '\a' + said
        if said:
            self.say(said)

    def _connected_line(self):
        """The new link, or where the link is now; nothing when neither changed."""
        link, dial = self._shown_link, self.flow.dial
        self._shown_link = self.client.link_generation, dial
        if link is None or link[0] != self.client.link_generation:
            self._receipts, self._delivered = Receipts(), 0
            width = f' at {self.client.width} Hz' if self.client.width != self.client.bandwidth else ''
            return f'connected {self.peer}{width}; Enter sends, /bye ends'
        if link[1] == dial:
            return None
        slot = next((n for n, hz in self.flow.channel_plan.slots if hz == dial), None)
        place = 'the calling frequency' if dial == self.calling_hz else f'slot {slot}' if slot is not None else None
        return f'moved with {self.peer} to ' + (f'{place} ({khz(dial)} kHz)' if place else f'{khz(dial)} kHz')

    def _modes(self):
        modes = [MODES[mode].name for mode in self.receiving()] if self.receiving is not None else []
        return f' for {", ".join(modes)}' if len(modes) > 1 else ''

    def _width(self, bw):
        """VARA's bandwidth is the operator's choice; a PACTOR link runs at whatever level both ends reach."""
        return f' in {self.link.carrier.name}' if self.link.carrier.levels else f' at {bw} Hz'

    def _place(self):
        return (f'slot {self.slot} ({khz(self.flow.dial)} kHz)' if self.slot is not None
                else f'the calling frequency ({khz(self.flow.dial)} kHz)')

    def accepts_callback(self, caller=None):
        peer = self.awaited()
        if (peer is None or self._quitting or self.link.fenced or quiet.on()
                or self.transmit_refusal is not None or self.contact_elsewhere() is not None):
            return False
        return caller is None or base_call(caller) == peer

    def _callback(self, words):
        """Admit a caller while the previous contact's ID waits."""
        if (self._quitting or self._closing_dial is None or self._close_failed is not None
                or self.link.fenced or self.steps is not None and not self._identifying):
            return False
        pending = words[0] == 'PENDING'
        if not pending and len(words) < 2:
            return False
        if self.awaited() is not None:
            if not self.accepts_callback(None if pending else words[1]):
                return False
        elif not self._answer_enabled or self.id_free is None:
            return False
        if pending:
            return True
        self._cancel_id_wait()
        if self.flow.dial != self._closing_dial:
            self._missed_id()
        self._id_deadline = self._id_return = self._manual_since = None
        self._closing = self._force_close = False
        self._closing_dial = self._id_held = self._id_refused_at = None
        self._closing_id_retry_at = 0.0
        self.intent = self.slot = None
        self._called = False
        return True

    def _begin(self, *, recording_id=None):
        if self.contact is not None or self._closing or self._quitting:
            return
        if (not self._auto_answer and self.intent is None
                and (self.outgoing or not self.peer or not self.accepts_callback(self.peer))):
            self.say(f'{self.peer} was calling; not answered')
            self._force_close = True
            self._run(self._farewell())
            return
        self._peer_kind = None
        self._bbs_entry_queued = None
        self.bbs_host.reset()
        self.bbs_host.advertise()
        # The new contact inherits any identification still owed on this dial.
        self._awaiting_modem_id = False
        self.contacts += 1
        self._service_hints.clear()
        self.contact = dict(n=self.contacts, peer=self.peer, how=self.intent or 'incoming',
                            dial_hz=self.flow.dial, bandwidth_hz=self.client.width,
                            started_utc=utc())
        if recording_id is not None:
            self.contact['recording_id'] = recording_id
        self.emit('link', event='connected', peer=self.peer, how=self.contact['how'])
        if self.compose is not None and not self.outgoing and self.awaited() == base_call(self.peer):
            # A pending call can retire a generation without opening a contact.
            _, peer, composed, contact = self._compose_link
            if peer == self.peer and contact + 1 == self.contacts:
                self._compose_link = self.client.link_generation, peer, composed, self.contacts
        self.games.linked()
        self.emit('contact', **self.contact, ended_utc=None, line=None)
        self.opened(self._called_as, self.peer, self.outgoing)
        self._before = (self.peers.last_line(base_call(self.peer), within_s=AGAIN_S)
                        if self.peers is not None and self.peer else None)
        self._linked_at = self._remind_from = self.client.clock()
        self._text_delivered = self._text_through
        self._id_asked = None
        self.mail_ack.linked()
        if getattr(self, '_mail_collection_peer', None) == self.peer:
            self._mail_collection_generation = self.client.link_generation
        self._mail_collection_peer = None
        self.bbs.linked()
        self.bbs.entry = self.board_entry() if self.bbs.available and self.intent is None else None
        for seq, text in self.client.messages:
            if seq > self.client.link_message_start:
                for part in decode_application(text).parts:
                    if part.tag:
                        self._service_hint(part.raw)
        if self.peers is not None:
            self.peers.met(self._kept_peer(), mode=self.link.profile.protocol, bandwidth_hz=self.client.width,
                           dial_hz=self.flow.dial, utc=self.contact['started_utc'])
        if self.intent is None:
            self.flow._state(State.CONNECTED)
            if self.client.unmarked:
                if self.away:
                    self._greet_away()
                elif self.bbs.entry == 'settled':
                    self._bbs_entry_queued = self.client.link_generation, 'BBS'
                return
            if self.client.greeted:
                return  # The caller may still choose another service.
            if self.away and self.on_calling_channel() and self._follows_qsy:
                # With auto-QSY only <AWQ> or <Q> crosses the
                # calling frequency, as the measured `<AWQ>\r\n<VW>` does. The
                # away message waits for the caller's QSY.
                self.client.send_tag('AWQ')
                self._away_owed = self.client.link_generation
                self.say(f'away: <AWQ> sent to {self.peer}; the away message follows the QSY')
            elif self.away:
                self._greet_away()
            elif self.on_calling_channel() and self._follows_qsy:
                self.client.send_tag('Q')
            if self.on_calling_channel():
                if self.parking.pending() and not self.flow.wire_profile.terminal:
                    self.client.send_tag('VW')
            elif self.bbs.entry is None:
                self.parking.start_delivery()
            if self.bbs.entry == 'settled':
                self._bbs_entry_queued = self.client.link_generation, 'BBS'

    def board_entry(self):
        """When a caller enters the BBS: 'settled', once the link settles; 'line', with
        the first line they type; None, when they ask."""
        return 'settled' if self.bbs_answer and not self.on_calling_channel() else None

    def _introduce(self, call):
        """What is known of a station as its link comes up, or None to take it for a CHAT station.

        Outside a talk that is every station not known to be something else. In one it is
        a station heard sending chat beacons or CQs, and anyone on a CHAT calling frequency,
        until it types something plain."""
        if (peer := self.flow.wire_profile.peer(call, self.intent == 'call')) is not None:
            peer.probes = self.peers is not None and self.peers.get(call).probes
            return peer
        named = self._dialect is not None and self.intent == 'call'
        if self.peers is None:
            return Peer(call, self._dialect) if named else None
        peer = self.peers.get(call)
        if named:
            peer.dialect = self._dialect
        elif not self.talking:
            return peer if peer.dialect not in ('', 'chat') else None
        elif not peer.dialect and (self.on_calling_channel() or self.intent in ('answer', 'cq') or any(
                one.call == base_call(call) for one in self.heard)):
            self.client.fallback = peer
            return None
        return peer

    def _dialect_is_the_modes(self):
        return self.flow.wire_profile.peer(self.peer, True) is not None

    def _kept_peer(self):
        """The linked station as the book keeps it. How it reads this mode says nothing of the others."""
        if self.client.peer is not None and not self._dialect_is_the_modes():
            return self.client.peer
        return self.peers.get(self.peer) if self.peers is not None and self.peer else None

    def _note_peer(self, **traits):
        """Keep what the linked station has shown of itself."""
        peer = self._kept_peer()
        if peer is None or all(getattr(peer, name) == value for name, value in traits.items()):
            return
        for name, value in traits.items():
            setattr(peer, name, value)
        if self.peers is not None:
            self.peers.keep(peer)

    def _learned(self, dialect):
        self.say(f'{self.peer}: {self.client.peer.speaks.spoken}')
        if self.peers is not None and not self._dialect_is_the_modes():
            self.peers.keep(self.client.peer)
        if dialect == 'chat' and self.intent is not None:
            self._opening_owed = self.client.link_generation

    def speak(self, dialect):
        """Talk to the linked station in the dialect the operator names."""
        if not self.client.connected:
            raise HostError('not linked')
        if self.client.peer is None:
            self.client.peer, self.client.fallback = self.client.fallback or Peer(self.peer), None
        self.client.peer.dialect = dialect
        self._learned(dialect)

    def _greet_away(self):
        self._away_owed = None
        text = self.away
        if text == DEFAULT_AWAY and not self.service_ready('mail', reply=True):
            text = AWAY_WITHOUT_VMAIL
        self.client.send_text(text if self.client.unmarked else emit_tag('AWAY') + '\r\n' + text)
        self.say(f'away greeting sent to {self.peer}')

    def _opened_here(self):
        """The peer sent its opening report on the current frequency: a caller
        without auto-QSY exchanges it on the calling frequency."""
        return any(text.startswith('de ') and any(part.tag == 'R' for part in TextParser().feed(text, final=True))
                   for seq, text in self.client.messages if seq > self.client.link_message_start)

    def _peer_qsy_steps(self, slot, *, bbs=False, ready=False, dial=None):
        try:
            if self.client.peer_grammar:
                yield from self.flow.request_qsy_steps(slot, ready=bbs or ready, dial=dial)
            else:
                if self._peer_kind is None:
                    self._peer_kind = 'plain terminal'
                    self.say(f'{self.peer}: plain terminal')
                yield from self.flow.plain_qsy_steps(slot, bbs=bbs, dial=dial)
        finally:
            if bbs and self.on_calling_channel():
                self._bbs_entry_queued = self.bbs.entry = None

    def request_bbs_qsy(self, text):
        if self.steps is not None:
            self.bbs._send('A QSY or another exchange is in progress. Please wait.')
            return
        self._bbs_entry_queued = self.client.link_generation, text
        self._run(self._peer_qsy_steps(self.free_slot(), bbs=True))

    def take_home(self, dial=None):
        """Invite the station that called us on the calling frequency to `dial`, else to a free
        slot, and keep the link; with BBS answer on, the board opens once it arrives."""
        if self.steps is not None or not self.client.connected or not self.on_calling_channel():
            raise HostError('only a settled link on the calling frequency moves home')
        board = self.bbs_answer and self.bbs.available
        if board:
            self._bbs_entry_queued = self.client.link_generation, 'BBS'
        self.say(f'inviting {self.peer} to {khz(dial) + " kHz" if dial is not None else "a free slot"}, '
                 'off the calling frequency')
        self._run(self._peer_qsy_steps(None if dial is not None else self.free_slot(),
                                       bbs=board, ready=True, dial=dial))

    @property
    def moving(self):
        """The peer has our invitation, or we have taken its: it moves on its own clock, so the
        QSY runs to its end or its limit unless the operator ends the link."""
        return (self.steps is not None and self.flow.qsy_phase is not None
                and self.flow.qsy_phase not in (QSY_READINESS, QSY_DRAINING, QSY_INVITED))

    @property
    def drafting(self):
        return self.compose is not None or self.parking.draft is not None or self.email.draft is not None

    @property
    def can_change_modem(self):
        """Whether the link can be given up for an automatic change of modem."""
        return not (self.steps is not None or (self._closing and self.client.connected)
                    or self._held or self._opening or self.drafting
                    or self.files.active or self.bbs_host.active or self.bbs.owned or self._bbs_waiting
                    or self._bbs_entry_queued is not None or self._bbs_list_queued is not None
                    or self.parking.active or self.email.waiting or self.mail_collection.waiting
                    or self._mail_replies or self.client._messages.pending or self._receiving)

    def waits(self, line):
        """Whether an operator line is kept until the QSY has ended, or until the lines kept before it have run."""
        words = line.split()
        if self._closing or words[:1] in (['/stop'], ['/bye'], ['/quit'], ['/qsy']):
            return False
        drafts = ['/email', 'send'], ['/vmail', 'send']
        if words[:2] in drafts:
            # A VMail draft is local until its closing `.`; behind kept lines it would take them as its text.
            return bool(self._held) or self.moving and words[0] == '/email'
        if words[:1] == ['/exact']:
            return self.moving or bool(self._held)
        if line.startswith('/'):
            # These two queue themselves.
            return self.moving and words[:2] not in (['/bbs', 'list'], ['/vmail', 'collect'])
        drafting = self.email.draft is not None or self.compose is not None
        draft_kept = any(kept.split()[:2] in drafts for _, kept in self._held)
        if not words and not (drafting or draft_kept):
            return False
        if drafting:
            return (self.moving and words == ['.']
                    or draft_kept or any(not kept.startswith('/') for _, kept in self._held))
        # Text behind the invitation would keep us on the old dial past the peer's move.
        return bool(self._held) or self.moving and self.flow.qsy_phase in (QSY_INVITING, QSY_LISTENING)

    def hold(self, line, said=None):
        """Keep an operator line; it runs in its turn as if typed."""
        held = self.client.link_generation, line
        turn = 'the QSY to end' if self.moving else 'the lines before it'
        if held in self._held and line.startswith('/'):
            self.say(f'{line} already waits for {turn}')
            return
        self._held.append(held)
        self.say(said or f'{line if line.startswith("/") else "Text"} waits for {turn}')

    def _held_tick(self):
        while self._held and (not self.client.connected or self._held[0][0] != self.client.link_generation):
            self.say(f'Link ended; not sent: {self._held.popleft()[1]}')

    def _settled_tick(self):
        self._held_tick()
        if (self.contact is None or not self.client.connected or self.steps is not None or self._closing
                or self.files.active or self.bbs_host.active or self.bbs.active):
            return
        generation = self.client.link_generation
        if self._away_owed is not None:
            if self._away_owed != generation or not self.away:
                self._away_owed = None
            elif self.flow.dial != self.calling_hz or self._opened_here():
                self._greet_away()
        if self._opening_owed is not None:
            owed, self._opening_owed = self._opening_owed, None
            if owed == generation:
                self._run(self._open_chat(self.peer, self.slot, auto_qsy=True))
                return
        if self._bbs_entry_queued is not None:
            queued, text = self._bbs_entry_queued
            if queued != generation:
                self._bbs_entry_queued = None
            elif self.bbs.settled():
                self._bbs_entry_queued = None
                self.bbs.enter(text)
            elif self.bbs.entry is not None and self.on_calling_channel():
                self.request_bbs_qsy(text)
                return
        if self._bbs_list_queued is not None:
            if self._bbs_list_queued != generation:
                self._bbs_list_queued = None
            elif (not self.on_calling_channel() and self.flow.state is State.CONNECTED
                  and not self.mail_ack.busy and not self.parking.active):
                self._bbs_list_queued = None
                self.list_bbs()
                return
        if (self._held and not self.mail_ack.busy and not self.parking.active
                and self.parking.draft is None and self.broadcast._retune_command is None):
            self.command(self._held.popleft()[1], kept=True)
            return
        self.mail_collection.tick()

    def _calling_limit(self):
        """A CHAT station drops a link left on the calling frequency at its limit; we warn a
        minute and half a minute ahead, then close as the away limit does. Leaving resets the clock.

        A QSY offered or accepted holds the clock until its outcome: the dial changes only once
        the move completes, and closing mid-move would strand the peer and the rig."""
        limit = self.flow.wire_profile.calling_limit_s
        if (limit is None or self.contact is None or not self.client.connected
                or self._closing or not self.on_calling_channel()):
            self._calling_since = self._calling_warned = self._calling_held = None
            return
        now = self.client.clock()
        if self.flow.qsy_receiving or self.flow.qsy_phase is not None:
            if self._calling_held is None:
                self._calling_held = now
            return
        if self._calling_held is not None:
            if self._calling_since is not None:
                self._calling_since += now - self._calling_held
            self._calling_held = None
        if self._calling_since is None:
            self._calling_since, self._calling_warned = now, 0
        left = limit - (now - self._calling_since)
        if left <= 0:
            self.say(f'{limit // 60} min on the calling frequency; closing the CHAT link')
            self.mail_ack.interrupt('calling-frequency limit')
            if self.steps is not None:
                self.steps.close()
                self.steps = None
            self._run(self._leaving())
            return
        warnings = [w for w in CALLING_WARNINGS_S if w >= left]
        if len(warnings) > self._calling_warned:
            self._calling_warned = len(warnings)
            self.say(f'{warnings[-1]} s left on the calling frequency; the link closes at {limit // 60} min '
                     'unless the peer moves it; /bye ends it now')

    def _mail_reply(self, tag, notice=''):
        if notice:
            self.client.send_text(notice)
        self.client.send_tag(tag)

    def _mail_ready(self):
        # C4: QSYR precedes the receipt SMR for a TL/SM aggregate.
        replies, self._mail_replies = self._mail_replies, []
        for generation, args in replies:
            if generation == self.client.link_generation and self.service_ready(
                    'mail', reply=True, operator=self._mail_receive_enabled):
                self._mail_reply(*args)
        self.parking.start_delivery()

    @property
    def _mail_receive_enabled(self):
        # WHY: complete PACTOR envelopes are unsettled; collection or QSY opts into the VARA grammar.
        generation = self.client.link_generation
        return (getattr(self, '_mail_collection_generation', None) == generation
                or self.link.profile.name == 'pchat' and self.flow.qsy_generation == generation)

    def _take(self, vmail, *, reply=None):
        if not self.client.connected or self.peer is None or not self.service_ready(
                'mail', reply=True, operator=self._mail_receive_enabled):
            return
        reply = reply or self._mail_reply
        from .mail_parking import RefusedMail
        try:
            accepted = self.mail.arrived(self.peer, vmail)
        except RefusedMail as error:
            reply(error.tag, error.notice)
        except (OSError, ValueError) as error:
            self.say(f'VMail not acknowledged: {error}')
        else:
            if accepted:
                reply('SMR')

    def _from(self, text):
        """The station's name for a line of its own. One that reached us on the last link but whose receipt was
        lost comes once more on this one, and is shown as that."""
        text = text.strip()
        again, self._before = self._before == text, None if self._before == text else self._before
        if self.peers is not None:
            self.peers.heard_line(base_call(self.peer), text)
        return f'{self.peer} (again)' if again else self.peer

    def _leaving(self):
        """The acknowledgement is delivered, then the link closes as the recorded farewells
        close it; a peer that hung up first has already closed it."""
        self._closing = True
        try:
            try:
                yield from self.client.drain_steps(timeout=15, cancelled=lambda: self._quitting)
            except TimeoutError:
                pass
            yield from self.flow.farewell_steps(cancelled=lambda: self._quitting)
        except HostError:
            if self.client.connected:
                raise

    def _end(self):
        self.mail_ack.interrupt('disconnected before acknowledgement')
        self.parking.release()
        self.bbs.ended()
        contact, self.contact = self.contact, None
        self._after_peer = not self._closing
        self.repeat = False
        # An existing close must finish its admission fence and unkey checks.
        if self._after_peer:
            steps, self.steps = self.steps, None
            if steps is not None:
                steps.close()
        # Cancelling a received QSY publishes any owner move already completed.
        closing = self.closing_cwid or self.id_free is not None and (
            self.talking or self.flow.dial != self.calling_hz or self.flow.dial != self._tx_dial)
        self._closing_dial = self._tx_dial if self.owed and closing else None
        self._closing_width = contact['bandwidth_hz'] if contact else None
        # QSO end gets an attempt even after an unconfirmed periodic ID.
        self._closing_id_retry_at = 0.0
        self._id_held = self._id_refused_at = None
        if self._closing_dial is not None:
            # Set this after cancellation restores the periodic ID's old state.
            self._closing = True
        if self.flow.state not in (State.CONNECTED, State.FAILED, State.RETURNED):
            self.flow._state(State.FAILED)
        verdict = {True: 'keying line reads HIGH; check the transmitter',
                   False: 'keying line reads LOW'}.get(self.line_state())
        reason = None
        if self.client.closed:
            self.say(f'Host connection lost; local contact with {contact["peer"]} ended; '
                     'peer disconnect and final unkey are unconfirmed')
            self.emit('link', event='host_lost', peer=contact['peer'])
            verdict = (verdict + ' (observed before runtime shutdown)') if verdict else None
        else:
            reason = getattr(self.client, 'disconnect_reason', lambda: None)()
            if self._dropped:
                pass
            elif reason:
                self.say(f'Local link with {contact["peer"]} ended on a capture fault: {reason}'
                         + (f'; {verdict}' if verdict else ''))
            else:
                self.say(f'{contact["peer"]} disconnected' + (f'; {verdict}' if verdict else ''))
            self.emit('link', event='disconnected', peer=contact['peer'],
                      **({'reason': 'capture fault', 'detail': reason} if reason else {}))
        self.emit('contact', **contact, ended_utc=utc(), line=verdict)
        resend = self.client.resend if self._after_peer and not self.talking else None
        for line in self.client.undelivered:
            if not (self._dropped and resend and line in resend):
                self.say(f'did not get through: {line}')
        self._dropped = False
        if not self.talking:
            self.unsent = base_call(contact['peer']), resend, self.client.resend_bare
        if self.client.closed or reason or self._recovery_failed:
            self.say(REPORT_HINT.replace('hfmodem report', '/report'))
        self._recovery_failed = False

    # -- the loop ------------------------------------------------------------------

    @property
    def idle(self):
        return not (self.client.connected or self.client.pending or self.client.ptt)

    def _on_air(self):
        return self.air.describe(self, self.air_protocol, self.flow.channel_plan.slots, self.calling_hz)

    def status_line(self):
        return self.air.line() if self.air is not None else ''

    def tick(self, timeout=.1):
        self.report_talk.tick()
        if self.air is not None:
            self.air.tick(self._on_air)
        self._tick(timeout)
        if self.air is not None:
            self.air.refresh(self._on_air)

    def _tick(self, timeout):
        if self.monitor_log is not None:
            self.monitor_log.poll(self)
        for event in self.link.poll(min(timeout, self._hint) if self.steps and self._hint else timeout):
            if event.kind in ('gap', 'connected-gap'):
                self.say(str(event.payload))
        self._check_modem_id()
        if self.link.fenced:
            # Keep teardown moving without resuming application traffic or monitoring.
            if self._closing and self.steps is not None:
                self._step()
            if self.contact is not None and not self.client.connected:
                self._end()
            self._operator_notice()
            return
        # A whole contact can arrive in one poll while a CQ flow is waiting.
        # Retire that flow before it can transmit again or leave the QSO dial.
        if self.contact is not None and not self.client.connected:
            self._end()
        self.bbs.tick()
        self.files.tick()
        self.bbs_host.tick()
        self.mail_ack.tick()
        if (self.id_free is not None and self.owed and self._closing_dial is None
                and self.contact is None and self.steps is None and self.idle
                and self.flow.dial != self._tx_dial):
            self._closing_dial, self._closing = self._tx_dial, True
            self._closing_width, self._after_peer = None, False
        if self._id_deadline is not None and self.client.clock() >= self._id_deadline:
            self._cancel_id_wait()
            self._missed_id()
            if not self.idle or self.line_state() is not False:
                self._id_return = None
                self._closing = self._force_close = False
            elif self.contact_elsewhere() is None and self.id_free():
                self._return()
            else:
                self._resume_here()
            return
        if self._closing_dial is not None and not self._identifying:
            if self.steps is not None:
                self._step()
            if (self.steps is None and self._closing_dial is not None
                    and self.idle and self.line_state() is False
                    and self._id_due()):
                self._return()
            self._operator_notice()
            return
        if (self.away and not self.bbs.owned and not self._closing and self.contact is not None and self.client.connected
                and self.client.clock() - self._linked_at >= AWAY_LINK_S):
            self.say(f'away link at {AWAY_LINK_S // 60} min; closing')
            self.mail_ack.interrupt('absolute away deadline')
            if self.steps is not None:
                self.steps.close()
                self.steps = None
            self._run(self._leaving())
        try:
            if not (self._closing or self._quitting or self._identifying
                    or self.files.active or self.bbs_host.active):
                invitation = self.flow.receive()
                if invitation is not None:
                    self._receive_qsy(invitation)
        except (ValueError, HostError, TimeoutError) as error:
            self._error(error)
        # After the invitation, so a QSY that arrives at the limit holds the clock.
        self._calling_limit()
        if self._chat_opening and self.client.unmarked and self.steps is not None:
            # The station answered the opening as a person or a BBS would.
            self.steps.close()
            self.steps = None
        if self.steps is not None:
            self._step()
        try:
            self._settled_tick()
        except (ValueError, HostError, TimeoutError) as error:
            self._error(error)
        if self.contact is not None and not self.client.connected:
            self._end()
        if self.client.connected:
            if self.id_reminder and self.id_interval_s > 0 and self.contact is not None:
                self._ask_for_id()
        elif self.steps is None and self._periodic_due():
            self._run(self._identify_steps())
        # A link that drops with the key down returns once the frame in the air ends.
        if (self.steps is None and self.contact is None and self.idle
                and self.line_state() is False
                and self.flow.state in (State.FAILED, State.RETURNED, State.CONNECTED)):
            self._return()
        self._slots_tick()
        self._beacon_tick()
        self.broadcast.tick()
        self._messages_tick()
        self.parking.tick()
        self._power_tick()
        self.broadcast.restore_when_settled()
        self._operator_notice()

    def _receive_qsy(self, invitation):
        text, after, generation, origin = invitation
        profile = self.flow.wire_profile
        if not profile.follow_qsy:
            self.say(f'{self.peer} invited a QSY ({text}); this link does not QSY, staying on {khz(origin)} kHz')
            return
        if not profile.auto_qsy:
            refusal = self._qsy_refusal(text, origin)
            if refusal is not None:
                tag, why = refusal
                self.client.send_tag(tag)
                self.say(f'{self.peer} invited a QSY ({text}); <{tag}> sent: {why}')
                return
            self.say(f'{self.peer} invited a QSY ({text}); following it to '
                     f'{khz(self.flow.received_qsy_target(text, origin))} kHz')
        if generation != self.client.link_generation or not self.client.connected:
            raise HostError('Link changed during received QSY')
        if self.flow.received_qsy_target(text, origin) == origin:
            self.say(f'{self.peer} asked to stay on {khz(origin)} kHz; no QSY')
        self.bbs.detach('peer QSY')
        self.mail_ack.interrupt('QSY interrupted the mail exchange')
        if self.steps is not None:
            readiness = self.flow.qsy_phase in (
                QSY_READINESS, QSY_DRAINING, QSY_INVITED)
            acceptance = self.flow.qsy_phase == 'waiting for peer acceptance (<QSYR>)'
            sent_after = self.client._sent_after
            drained = (not self.client.ptt and not self.client.pending
                       and (sent_after is None or (
                           self.client.buffer == 0
                           and 'BUFFER 0' in self.client.since(sent_after))))
            if self.flow.qsy_receiving or not (readiness or (acceptance and drained)):
                raise HostError('Received QSY not started: another exchange is in progress')
            self.steps.close()
            self.steps = None
            self.flow._state(State.CONNECTED)
            self.say('Peer QSY supersedes the previous QSY wait')
        self._run(self.flow.answer_qsy_steps(
            text, after=after, generation=generation, origin=origin))

    def _tag_note(self, raw):
        """What a close, idle, level-change or cluster tag means.
        A level change is answered <SPJ>: it is not implemented here."""
        if not self.client.connected or self._closing or self._quitting:
            return
        level = re.fullmatch(r'<SP:([0-9]+)>', raw)
        cluster = re.fullmatch(r'<CB:(.*)>', raw, re.S)
        note = {'<DISC>': 'will disconnect once this is delivered',
                '<AWQ>': 'is away; its station answers automatically and is ready to QSY for a VMail',
                '<AWAY>': 'is away; its station answered automatically',
                '<Q>': 'is at the station and ready to QSY',
                '<IE>': "says its idle timer is about to end the link",
                '<AE>': "says its away idle timer is about to end the link",
                '<SPR>': 'approved the PACTOR level change',
                '<SPJ>': 'declined the PACTOR level change'}.get(raw)
        if level is not None:
            self.client.send_tag('SPJ')
            note = f'asked for PACTOR level {level[1]}; <SPJ> sent, keeping the current level'
        elif cluster is not None:
            note = f'asks its cluster to broadcast: {cluster[1]}'
        if note:
            self.say(f'{self.peer} {note}')

    def _qsy_refusal(self, text, origin):
        from ..core.band import AMATEUR_HF_BANDS
        # WHY: QJO has no confirmed PACTOR rejection meaning; use the explicit J refusal.
        outside = 'QSYJ' if self.flow.wire_profile.accept_before_move else 'QJO'
        try:
            target = self.flow.received_qsy_target(text, origin)
        except ValueError as error:
            return outside, str(error)
        if target == origin:
            return None
        if not self.auto or self.transmit_refusal is not None:
            return 'QSYJ', 'auto-QSY is off here'
        if self.flow.received_retune_steps is None:
            return 'QSYJ', 'this station cannot retune'
        if not any(lo * 1e6 <= target and target + 3000 <= hi * 1e6
                   for lo, hi, _ in (*AMATEUR_HF_BANDS, (50.0, 54.0, 6))):
            return 'QSYJ', f'{khz(target)} kHz is outside the band plan'
        if abs(target - self.calling_hz) > QSY_RANGE_SLOTS * self.flow.qsy_step_hz:
            return outside, f'{khz(target)} kHz is past the {QSY_RANGE_SLOTS} slots followed'
        return None

    def _show_unframed(self, detail):
        """Bytes the framing rejected, shown raw: the link stays up and the
        next delivery that opens with a length header is read normally."""
        data = bytes.fromhex(detail['hex'])
        text = ''.join(c if c.isprintable() else c.encode('unicode_escape').decode('ascii')
                       for c in data.decode('utf-8', errors='backslashreplace'))
        more = f' (first {len(data)} of {detail["bytes"]} bytes)' if detail['truncated'] else ''
        self.emit('rx_unframed', text=text, reason=detail['reason'])
        self.say(Said(f'{self.peer} [framing warning: {detail["reason"]}; raw]{more}: ', text))

    def _slots_tick(self):
        if self.slots is None:
            return
        receiving = (self.link.profile.protocol,) if self.receiving is None else self.receiving()
        for kind, slot, item in self.slots.poll():
            if (kind in ('cq', 'beacon', 'broadcast', 'heard') and self._slot_dial(slot) == self.flow.dial
                    and (item.mode if kind == 'heard' else 'vara') in receiving):
                continue
            if kind == 'error':
                self.semantic('monitor_failed', error=item)
                self.slots = None
                self._error(HostError(f'slot monitor stopped: {item}'))
                return
            if kind == 'state':
                self._slot_changed(item)
            elif kind == 'qso':
                self._slot_said(item)
            elif kind == 'passband':
                self.emit('passband', edges={str(level): [float(hz) for hz in edge]
                                             for level, edge in item.passband.edges.items()},
                          slots=list(item.slots), wide_offset=float(item.wide))
                self.say(item.line())
            elif kind == 'broadcast':
                self.broadcast.received(item, dial=self._slot_dial(slot), via=label(slot), mode='vara')
            elif kind == 'heard':
                self._heard_slot(slot, item)
            elif kind == 'game':
                self._game_overheard(item)
            elif kind == 'cq':
                self._heard(f'CQFRAME {item.call} {item.bandwidth}', sn=item.sn, via=label(slot), slot=slot,
                            frame=item.frame)
            else:
                self._heard(item.text, advanced=True, sn=item.sn, via=label(slot), slot=slot)

    def _game_overheard(self, heard):
        """Keep, whole, what two other stations send while they play a game."""
        dial = self._slot_dial(heard.slot)
        if self.client.connected and dial == self.flow.dial:
            return
        at = time.time() - heard.at
        self.emit('game_overheard', slot=heard.slot, dial_hz=dial, caller=heard.caller, called=heard.called,
                  first=heard.first, frames=[
                      dict(utc=datetime.fromtimestamp(at + f.at, timezone.utc).isoformat(timespec='milliseconds'),
                           hex=f.body.hex(), text=f.text, level=f.level, snr_db=f.sn, sender=f.station or None,
                           repeat=f.repeat) for f in heard.frames])
        if heard.first:
            found = games.read(''.join(f.text for f in heard.frames))
            who = ' and '.join(call for call in (heard.caller, heard.called) if call) or 'two stations'
            self.say(f'{who} are playing a game on {label(heard.slot)}: {games.describe(found)}. '
                     'The contact is being kept; hfmodem console games prints it')

    def take_follow(self, other):
        """Go on showing the slot watch as OTHER did."""
        self.following, self._follow_hint_shown = other.following, other._follow_hint_shown
        self._shown, self._transcripts = other._shown, other._transcripts

    def _slot_changed(self, activity):
        """Said only when what the operator sees changes: busy, a signal off our own
        channel (ours lists its CQs and beacons already), quiet, or a newly named call."""
        shown = 'quiet' if activity.home and activity.state == 'signal' else activity.state
        before = self._shown.get(activity.slot)
        self._shown[activity.slot] = (shown, activity.calls)
        self.emit('slot', slot=activity.slot, state=activity.state, audio_hz=activity.audio_hz,
                  calls=list(activity.calls), level=activity.level,
                  **(dict(mode=activity.mode) if activity.mode else {}))
        if before is None and shown == 'quiet' or before == (shown, activity.calls):
            return
        if before and before[0] == shown and not set(activity.calls) - set(before[1]):
            return
        self.say(slot_line(activity))

    def _show_follow_hint(self):
        if self.slots is not None and not self._follow_hint_shown:
            self._follow_hint_shown = True
            self.say('/follow cf shows other contacts on the calling frequency, '
                     '/follow all every channel in the passband')

    def _follow_line(self, said):
        return follow_line(said, frequency=self._slot_dial(said.slot))

    def _follow_selected(self, slot):
        watched = {a.slot for a in self._watched()}
        return (slot in watched and self.following is not None
                and (self.following == 'all' or slot == (None if self.following == 'cf' else self.following)))

    def _slot_said(self, said):
        """Retain bounded current-band evidence; display only currently watched channels."""
        self.semantic('slot_observed', said=said)
        self.emit('slot', slot=said.slot, qso=said.kind, text=said.text, station=said.station or None,
                  **(dict(mode=said.mode) if said.mode else {}))
        if said.kind == 'coverage':
            self._coverage_said(said)
            return
        self._show_follow_hint()
        now = self.client.clock()
        lines = self._transcripts.setdefault(said.slot, deque(maxlen=REPLAY_LINES))
        lines.append((now, said))
        while lines and now - lines[0][0] > REPLAY_S:
            lines.popleft()
        if said.kind == 'warning' or self._follow_selected(said.slot):
            self.say(self._follow_line(said))

    def _coverage_said(self, said):
        """Coverage notes are diagnostics, logged but not traffic: the console gets one
        line, at most every COVERAGE_NOTICE_S, when the audio lost in the last minute is
        material (or under /verbose), and whenever the watch stops or resumes reading a
        channel to keep up with the audio."""
        if said.text in (SHED, RESUMED) and self.following is not None:
            self.say(self._follow_line(said))
            return
        gap = re.match(r'passive audio gap: ([\d.]+) seconds', said.text)
        if not gap or self.following is None:
            return
        now = self.client.clock()
        lost = self._audio_lost.setdefault(said.slot, deque())
        lost.append((now, float(gap[1])))
        while lost[0][0] <= now - COVERAGE_WINDOW_S:
            lost.popleft()
        share = max(sum(s for _, s in d) for d in self._audio_lost.values() if d) / COVERAGE_WINDOW_S
        if ((self.verbose or share > COVERAGE_LOSS_SHARE)
                and now - self._coverage_noticed >= COVERAGE_NOTICE_S):
            self._coverage_noticed = now
            self.say(f'the computer is behind: {share:.0%} of the last minute was not read on the watched channels')

    def _check_follow_retune(self):
        if other := self.contact_elsewhere():
            raise HostError(f'cannot retune to follow while {other} has the contact')
        if (self.steps is not None or self.contact is not None or self._closing or self.broadcast.active
                or not self.idle or self.line_state() is True):
            raise HostError('cannot retune to follow during a link or transmission; /stop or /bye first')
        if self._band_fault:
            raise HostError('the rig is not confirmed on this band; /band N first')

    def follow(self, slot):
        command = f'/follow {"off" if slot is None else slot}'
        if slot is None:
            if self._follow_tuned:
                self._check_follow_retune()
                if not self.broadcast.confirm_retune(command):
                    return
                self.monitor()
            self.following = None
            self.say('follow off')
            return
        if self.slots is None:
            raise ValueError('slot monitor off')
        channel = None if slot == 'cf' else slot
        if slot != 'all':
            if isinstance(slot, str) and slot != 'cf':
                try:
                    value = float(slot)
                    if not 100 <= value <= 1000000:
                        raise ValueError
                    dial = round(value * 1000)
                except ValueError:
                    raise ValueError('/follow: use a slot number or dial frequency in kHz') from None
                channel = next((n for n, hz in self.flow.channel_plan.slot_dials if hz == dial),
                               None if dial == self.calling_hz else f'hz:{dial}')
                slot = 'cf' if channel is None else channel
            else:
                dial = self._slot_dial(channel)
            watched = {a.slot for a in self._watched()}
            if channel not in watched or (slot == 'cf' and self._follow_tuned):
                self._check_follow_retune()
                if not self.broadcast.confirm_retune(command):
                    return
                self.arm(False)
                self.client.set_listening(False)
                if not self.idle or self.line_state() is True:
                    raise HostError('link or keying began while disabling listen; follow cancelled')
                self._follow_tuned = True
                self.broadcast.selected = None
                self.flow.tune(dial)
                if slot == 'cf':
                    self.monitor()
                else:
                    self.say(f'Monitor tuned to {khz(dial)} kHz; auto-answer and beacons are off until '
                             '/follow cf or /follow off returns.')
        self.following, now = slot, self.client.clock()
        recent = sorted(((at, said) for lines in self._transcripts.values() for at, said in lines
                         if now - at <= REPLAY_S and self._follow_selected(said.slot)),
                        key=lambda item: item[0])[-REPLAY_LINES:]
        selection = 'all current passband channels' if slot == 'all' else label(channel)
        only = self._watched() if slot == 'all' else ()
        if len(only) == 1:
            tuned = only[0].slot
            place = f'{khz(self._slot_dial(tuned))} kHz'
            self.say("only the tuned slot fits the receiver's passband; following "
                     + (place if isinstance(tuned, str) else f'{label(tuned)}, {place}'))
        else:
            self.say(f'following {selection}'
                     + ('' if recent else f'; nothing read in {REPLAY_S // 60} min'))
        for _, said in recent:
            self.say(self._follow_line(said))

    def beacon_pause_reason(self, *, line_state=None):
        line_state = line_state or self.line_state
        if self._closing or self._quitting:
            return 'closing'
        if self._follow_tuned:
            return 'passive-follow'
        if self._band_fault:
            return 'band-unverified'
        if self.broadcast.selected is not None:
            return 'broadcast-selection'
        if self.contact is not None or self.client.connected:
            return 'contact-active'
        if self.steps is not None:
            return 'operation-active'
        if not self.idle or line_state() is True:
            return 'keying-or-pending'
        if self.flow.state is not State.MONITORING:
            return 'not-monitoring'
        if not self._beacon_now and (health := self.capture_health()) is not None and health['sustained_loss']:
            return 'capture-delivery-loss'
        # Hop schedules and cooldowns govern automatic beacons only.
        if self.hopping.active and not self._beacon_now:
            if self.hopping.paused:
                return self.hopping.paused
            if self.hopping.cooldown(self.flow.band):
                return 'band-cooldown'
        if self.client.busy and self._beacon_now != 'force':
            return 'channel-busy'
        if (self._beacon_now != 'force' and (self._clear_since is None or
                self.client.clock() - self._clear_since < BEACON_CLEAR_S)):
            return 'clear-channel-wait'
        return None

    def _beacon_tick(self):
        now = self.client.clock()
        self.hopping.sample(self.flow.band, self._hop_idle())
        if self.beacon and now >= self._beacon_expires:
            pending = self._beacon_now
            self.semantic('beacon_expiry_started')
            try:
                self.set_beacon(None)
                self._beacon_now = pending
            finally:
                self.semantic('beacon_expiry_finished', restored=self._beacon_now == pending)
            self.say('beacon expired after 24 hours')
        capture_held = self._capture_beacon_hold()
        force = self._beacon_now == 'force'
        # A pending /all waits on the same clear-channel clock as /beacon now.
        quiet = ((self.flow.state is State.MONITORING or self.broadcast.selected == self.flow.dial)
                 and not self.client.busy
                 and self.client.busy_events == self._busy_seen)
        self._busy_seen = self.client.busy_events
        self._clear_since = (now if self._clear_since is None else self._clear_since) if quiet else None
        if capture_held and not self._beacon_now and (self.beacon or self.hopping.active):
            self._clear_since = None
            return
        if self.hopping.active and not self._beacon_now and not self._hop_tick():
            return
        if ((self._beacon_now or self.beacon) and not (self._closing or self._quitting)
                and self.transmit_refusal is None
                and not self._follow_tuned
                and self.flow.state is State.MONITORING and (quiet or force)
                and self.steps is None and self.contact is None and self.idle
                and self.line_state() is not True
                and (self._beacon_now or now >= self._beacon_due)
                and (force or now - self._clear_since >= BEACON_CLEAR_S)):
            busy_before = self.client.busy_events
            try:
                self._leave('beacon', None, self.bandwidth)
            except (ValueError, HostError, TimeoutError) as error:
                if not self._beacon_now and self.beacon:
                    self._beacon_due = self.client.clock() + self.beacon * 60
                self._beacon_now = False
                self.semantic('beacon_failed', error=error)
                self._error(error)
                return
            once = self._beacon_now
            self._beacon_now = False
            self.semantic('beacon_started', once=once)
            self._run(self._beaconing(once=once, busy_before=busy_before))

    def _unsent(self, line):
        """Give the operator back text that goes nowhere. A lone period ends a draft."""
        if line.strip() not in ('', '.') and not line.startswith('/'):
            self.say(f'not sent: {line}')

    def _error(self, error):
        if self._identification_failed:
            raise self._close_failed
        self.semantic('error', error=error)
        self.say(f'error: {error}')
        self.emit('error', text=str(error))

    def _step(self):
        steps = self.steps
        try:
            self.semantic('operation_resuming')
            self._hint = next(steps)
        except StopIteration as done:
            self.semantic('operation_finished', steps=steps, value=done.value)
            if self.steps is steps:
                self.steps = None
        except (ValueError, HostError, TimeoutError) as error:
            self.semantic('operation_failed', steps=steps, error=error)
            self.steps = None
            if self.flow.state is State.FAILED:
                self.mail_ack.interrupt('opening or QSY exchange failed')
            if self._closing or self._close_failed is not None:
                # A failed stop is fatal: leave the terminal so Host.close stops
                # the runtime before rig.shutdown retires the keyer.
                self._close_failed = error
                raise
            self._error(error)
            if isinstance(error, PeerGone) and self.client.connected:
                self.drop()
        except OSError as error:
            self.semantic('operation_failed', steps=steps, error=error)
            if self._closing:
                self._close_failed = error
            raise

    def _run(self, steps, *, operation=None):
        if self.steps is not None and self.steps is not steps:
            close = getattr(self.steps, 'close', None)
            if close is not None:
                close()
        self.steps, self._hint = steps, None
        self.semantic('operation_started', steps=steps, operation=operation)
        self._step()
        self._operator_notice()

    def stop(self):
        self.mail_ack.interrupt('operator stopped exchange')
        self.bbs.hard_stop('operator stop')
        if self._bbs_list_queued is not None:
            self._bbs_list_queued = None
            self.say('queued BBS list cancelled')
            if self.steps is None:
                return
        if self.files.active or self.bbs_host.active:
            self._operator_return_pending = True
            self._force_close = True
            self.files.stop()
            return
        if self.flow.qsy_receiving and self.steps is not None:
            self.steps.close()
            self.steps = None
            self.say('QSY cancelled; staying here')
            return
        if self.broadcast.cancel():
            return
        if self.email.waiting and self.steps is not None:
            self.steps.close()
            self.steps = None
            return
        if self.steps is not None and self.flow.qsy_phase == 'waiting for plain QSY acceptance':
            self.steps.close()
            self.steps = None
            self.say('QSY cancelled; staying on the calling frequency')
            return
        if (self.steps is not None and self.flow.qsy_phase is not None
                and self.flow.qsy_phase.startswith('waiting for peer auto-QSY readiness')):
            self.steps.close()
            self.steps = None
            self.say('QSY cancelled; staying on the calling frequency')
            return
        if self.cancel_beacon() and self.steps is None and not self.client.connected:
            return
        if self._bbs_waiting and self.steps is not None:
            self.steps.close()
            self.steps = None
            self.say('BBS wait cancelled; the request may still go out')
            return
        if self.client.connected:
            if self.steps is not None:
                self.steps.close()
            self._operator_return_pending = True
            self._force_close = True
            self.say('dropping the link and any unsent text')
            self._run(self._farewell())
            return
        if self.steps is None:
            if not self._end_unreported_link():
                self.say('nothing to stop')
            return
        self.flow.cancel()
        self.say('stopping after this frame' if self.client.ptt or self.client.pending else 'stopping')

    @property
    def peer_unread(self):
        """Nothing of a linked peer has been read for a while. The capture callback reads this."""
        return self.client.connected and self.peer_air is not None and self.peer_air.unread_s() >= PEER_UNREAD_S

    def _gone_elsewhere(self, call, doing):
        """The station of this link was heard doing what a linked station cannot: its end of the link is over."""
        if (self.contact is None or not self.client.connected or self._closing or self._dropped
                or base_call(call) != base_call(self.peer)
                # A reader can be this far behind the air, and hear what came before the link.
                or self.client.clock() - self._linked_at < STALE_HEARD_S):
            return
        self.say(f'{self.peer} was heard {doing}: it has left the link, so we end it here')
        self.drop()

    def drop(self):
        """End a link that the other station has left already. The next one carries what this one did not."""
        self._dropped = True
        self._run(self.flow.drop_steps())

    def cancel_beacon(self):
        """Drop a one-shot beacon still waiting for a clear channel; True when there was one."""
        if not self._beacon_now:
            return False
        self._beacon_now = False
        self.semantic('beacon_removed')
        self.say('pending one-shot beacon cancelled')
        return True

    @property
    def stoppable(self):
        """`/stop` has more to end here than a pending beacon."""
        return (self.client.connected or self.steps is not None or self._closing
                or self.files.active or self.bbs_host.active or self.broadcast.active or self.broadcast.waiting is not None)

    def _return(self):
        try:
            self.monitor()
            self._rig_awaited = self._rig_awaited and self.flow.state is State.RETURNED
        except Unlent as error:
            self._await_rig(error)
        except (ValueError, HostError, TimeoutError) as error:
            if self._close_failed is not None:
                raise
            self.flow.state = State.CALLING
            self.say(f'error: {error}; not monitoring. /auto on tries again')
            self.emit('error', text=str(error))

    def _await_rig(self, error):
        """The ended link's modem still keys, identifies or pins its dial; `tick` returns again."""
        self.flow.state = State.RETURNED
        if not self._rig_awaited:
            self.say(f'back to {khz(self.calling_hz)} kHz once the rig is free: {error}')
        self._rig_awaited = True

    def _resume_monitoring(self):
        if (not self.idle or self.contact is not None or self.steps is not None
                or self._closing or self._quitting or self.line_state() is True):
            raise HostError('cannot resume monitoring during a link or transmission; /stop or /bye first')
        self._return()

    def identification_unsent(self):
        if self.owed and not self._quit_id_noticed:
            from ..core.cwid import unsent
            self._quit_id_noticed = True
            unsent(self.idcall, 'session ended before identification', self.ident_report)

    def _identified(self, through=None, *, transmissions=None):
        if transmissions is not None:
            self._identified_transmission = max(self._identified_transmission, transmissions)
            while (self._unidentified_transmissions
                   and self._unidentified_transmissions[0][2] <= transmissions):
                self._unidentified_transmissions.popleft()
        elif through is None:
            self._unidentified_transmissions.clear()
        else:
            # Completion callbacks can follow later PTT lines in the same poll.
            while self._unidentified_transmissions and self._unidentified_transmissions[0][0] <= through:
                self._unidentified_transmissions.popleft()
        self.owed = bool(self._unidentified_transmissions)
        self._first_unidentified_tx = self._unidentified_transmissions[0][1] if self.owed else None
        if not self.owed:
            self._clear_id()
            if self.station_identified is not None:
                self.station_identified()

    def _clear_id(self):
        self._awaiting_modem_id = False
        self._closing_dial = self._id_deadline = self._manual_since = None
        self._id_retry_at = self._closing_id_retry_at = 0.0
        self._id_held = self._id_refused_at = None
        self._quit_id_noticed = False

    def _missed_id(self):
        self.say(f'The closing ID for {khz(self._tx_dial)} kHz was not sent. Send {self.idcall} there by hand.')
        self._unidentified_transmissions.clear()
        self._first_unidentified_tx = None
        self.owed = False
        self._clear_id()

    def _cancel_id_wait(self):
        if self._identifying and self.steps is not None:
            self.steps.close()
            self.steps = None

    def _check_modem_id(self, *, finishing=False):
        if not (finishing or self._awaiting_modem_id):
            return
        sent = self.modem_id_sent()
        if sent:
            self._identified(transmissions=self.client.transmission_count)
        elif sent is False or self.flow.dial != self._tx_dial:
            self._missed_id()
        elif finishing:
            # Release the dial for the command but keep the transmissions the modem will identify.
            self._clear_id()
            self._awaiting_modem_id = True

    def finish_id_now(self):
        """Give an operator command the dial as soon as a clear-channel ID is out."""
        if self.client.connected or self.client.calling or self.client.pending:
            return
        self._cancel_id_wait()
        closing = self._closing_dial is not None
        if self.owed:
            self.id_now = True
            try:
                if (self.flow.dial == self._tx_dial and self.line_state() is False
                        and self.contact_elsewhere() is None and self.id_free()):
                    self.client.finish(self._identify_steps())
            finally:
                self.id_now = False
            if self.owed:
                self._check_modem_id(finishing=True)
        if closing and not self._quitting:
            if self.idle and self.line_state() is False and self.contact_elsewhere() is None and self.id_free():
                self._return()
            else:
                self._resume_here()

    def _resume_here(self):
        self._id_return = None
        self._closing = self._force_close = self._operator_return_pending = False
        self.intent = self.slot = None
        self._called = self.repeat = False
        self._listen_here()

    def _id_due(self):
        now = self.client.clock()
        if self.id_free is not None:
            if self.contact_elsewhere() is not None or not self.id_free():
                if now >= self._closing_id_retry_at:
                    self._id_waits()
                return False
            if self._id_deadline is None:
                self._id_deadline = now + CLOSING_ID_S
        return now >= self._closing_id_retry_at and not self._id_waits()

    def _periodic_from(self):
        """When the ten-minute clock started: our first transmission since the
        station last identified, or since text naming it, whichever is later."""
        return next((at for sequence, at, _ in self._unidentified_transmissions
                     if sequence > self._text_through), None)

    def _periodic_due(self, *, broadcast_wait=False):
        start = self._periodic_from()
        interval = self.id_interval_s
        held = self._id_held is not None and self.owed
        return (not self.client.connected and not self._awaiting_modem_id and not self.link.carrier.modem_id
                and self.flow.dial == self._tx_dial
                and (held or interval > 0 and start is not None
                     and self.client.clock() - start >= interval)
                and self.client.clock() >= self._id_retry_at
                and not self.client.closed
                and self.transmit_refusal is None
                and not (self.client.ptt or self.client.pending or self.client.calling
                         or self._data_status()[0] or self.client._writes
                         or self.flow.qsy_phase is not None or self.flow.qsy_receiving
                         or self.files.active or self.bbs_host.active or self.bbs.inflight
                         or self.email.waiting or self._bbs_waiting or self._opening
                         or self.parking.active
                         or (self.broadcast.active and not broadcast_wait)
                         or self.client.unresolved_kiss
                         or self._closing or self._quitting or self._identifying
                         or self._closing_dial is not None or self._close_failed is not None)
                and self.line_state() is False
                and not self._id_waits())

    def _ask_for_id(self):
        # PTC hostmode reports no linked PTT edges.
        start = self._periodic_from()
        if start is None:
            start = self._remind_from
        interval = self.id_interval_s
        elapsed = self.client.clock() - start
        lead = min(120., interval / 2)
        left = interval - elapsed
        if left > lead:
            return
        period = int((elapsed + lead) // interval)
        if self._id_asked == (start, period):
            return
        self._id_asked = start, period
        self.say((f'identification is due in {left:.0f} s' if left > 0 else 'identification is due now' if -left < 30
                  else f'identification is {-left / 60:.0f} minutes overdue')
                 + f': type {self.idcall} in your text')

    def identify(self):
        """Return Identification or False, directly or through an iterator."""
        if self.client.connected or self.client.calling or self.client.pending:
            return False
        owed, after_peer = self.owed, self._closing_dial is not None and self._after_peer
        if owed and self.flow.dial != self._tx_dial:
            return False
        if owed and self.line_state() is not False:
            raise HostError('identification requires a verified LOW keying line')
        if owed:
            closing = self._closing_dial is not None and self._closing_width
            return self.keyer(closing or self.client.width, after_peer)
        return Identification(True, self.client.transmission_count)

    def _identify_steps(self):
        if self.client.connected or self.client.calling or self.client.pending:
            return False
        closing = self._closing
        self._identifying = True
        completed = False
        result = None
        steps = None
        try:
            result = self.identify()
            if hasattr(result, '__next__'):
                steps = result
                result = yield from steps
            completed = (isinstance(result, Identification) and result.unkey_confirmed is True
                         and result.succeeded is True)
            return completed
        except (ValueError, HostError, TimeoutError, OSError) as error:
            self._identification_failed = True
            self._close_failed = error
            raise
        finally:
            self._identifying = False
            if self._close_failed is None:
                # Generator.close() cannot return the keyer's final unkey evidence.
                receipt = getattr(steps, 'result', None)
                if isinstance(receipt, Identification):
                    result = receipt
                refused, held = ((result.refused, result.held) if isinstance(result, Identification)
                                 else (None, None))
                unkeyed = isinstance(result, Identification) and result.unkey_confirmed is True
                completed = unkeyed and result.succeeded is True
                high = not unkeyed and self.line_state() is True
                if refused is held is None and not unkeyed and (high or result is True or isinstance(result, Identification)):
                    self._identification_failed = True
                    self._close_failed = HostError(
                        'keying line remains HIGH after identification; stopping runtime'
                        if high else
                        'CW unkey not confirmed; stopping runtime')
                    raise self._close_failed
                if completed:
                    self._identified(transmissions=result.transmissions)
                elif refused is not None:
                    self._refuse_id(refused)
                elif held is not None:
                    self._hold_id(held)
                else:
                    # Space retries without moving the original debt clock.
                    self._id_retry_at = self.client.clock() + ID_INTERVAL_S
                    if self._closing_dial is not None:
                        self._closing_id_retry_at = self._id_retry_at
                self._closing = closing or self._quitting
                messages, self._identification_messages = self._identification_messages, []
                for generation, event in messages:
                    if (self.client.connected and not self.client.closed
                            and generation == self.client.link_generation):
                        self.handle(event)

    def _id_waits(self):
        if (other := self.contact_elsewhere()) is not None:
            self._hold_id(f'{other} has the contact')
        elif (other := self.awaited()) is not None:
            self._hold_id(f'{other} is about to call')
        return other is not None

    def _hold_id(self, why):
        self._id_refused_at = None
        self._retry_id(ID_RETRY_S, why, 'waiting for a clear chance to identify')

    def _refuse_id(self, why):
        now = self.client.clock()
        if self._id_refused_at is None:
            self._id_refused_at = now
        self._retry_id(ID_RETRY_S if now - self._id_refused_at < ID_STAY_S else ID_REFUSED_S,
                       why, 'it goes out once the transmitter is free')

    def _retry_id(self, wait, why, then):
        self._id_retry_at = self.client.clock() + wait
        if self._closing_dial is not None:
            self._closing_id_retry_at = self._id_retry_at
        if why != self._id_held and not self.id_now:
            self._id_held = why
            self.say(f'ID not sent yet: {why}; {then}')

    def _retune_steps(self, operation, *, command=None, moving=True, returning=False):
        if self._closing_dial is not None and self.owed:
            if not (yield from self._closing_id_steps()):
                return False
        if returning and self._operator_return_pending and moving:
            command = self._resume_monitoring
        self._operator_return_pending = False
        if command is not None:
            if not self.broadcast._confirm_retune(command):
                if returning:
                    self._closing = self._force_close = self.repeat = False
                    self.flow._state(State.CALLING)
                return False
        elif moving:
            self.broadcast.warn_retune()
        result = operation()
        if hasattr(result, '__next__'):
            yield from result
        return True

    def _retune(self, operation, *, deferred=None, **policy):
        if self.owed and self.steps is not None:
            raise HostError('cannot retune during another operation; /stop or /bye first')
        steps = self._retune_steps(operation, **policy)
        try:
            hint = next(steps)
        except StopIteration as done:
            return done.value
        except (ValueError, HostError, TimeoutError, OSError) as error:
            if self._closing:
                self._close_failed = error
            raise
        def resume():
            try:
                yield hint
                if (yield from steps) and deferred is not None:
                    self.steps = None
                    deferred()
            finally:
                steps.close()
        continuation = resume()
        next(continuation)
        self.steps, self._hint = continuation, hint
        self._operator_notice()
        return False

    def prepare_retune(self, command):
        self._settle_outgoing()
        resume = command if callable(command) else lambda: self.command(command)
        return self._retune(lambda: None, command=command, deferred=resume)

    def monitor(self):
        if (self.id_free is not None and self.owed and self._closing_dial is None
                and not self._awaiting_modem_id and self.flow.state is State.FAILED
                and self.intent in ('call', 'answer')):
            self._closing_dial, self._closing = self._tx_dial, True
            self._closing_width, self._after_peer = None, False
        leaving = self.flow.dial != self.calling_hz or self.broadcast.selected is not None
        if self._closing_dial is not None and self.owed:
            self._run(self._closing_identification_steps(leaving))
            return
        self._retune(self._monitor, moving=leaving and not self._rig_awaited, returning=True)

    def _closing_identification_steps(self, moving):
        if not (yield from self._closing_id_steps()):
            return
        try:
            yield from self._retune_steps(self._monitor, moving=moving, returning=True)
        except Unlent as error:
            self._await_rig(error)

    def _closing_id_steps(self):
        if self.client.clock() < self._closing_id_retry_at:
            return False
        while True:
            if self.client.closed:
                raise HostError('Host closed before closing identification')
            if self.idle and self.line_state() is False:
                break
            yield .1
        if self.id_free is not None:
            if not self._id_due():
                return False
            now = self.client.clock()
            try:
                dial = self.id_readback()
            except (HostError, OSError) as error:
                self._hold_id(str(error))
                return False
            if dial != self.flow.dial:
                if self._manual_since is None:
                    self._manual_since = now
                if now - self._manual_since < ID_STAY_S:
                    self._hold_id('the dial was turned')
                    return False
                self._id_return = self.calling_hz
                self._missed_id()
                return True
            self._manual_since = None
        if self.flow.dial != self._closing_dial:
            previous = self.flow.dial
            if self.id_free is None and self._id_held != 'the station moved':
                # Let a received QSY finish publishing its dial before taking it back.
                self._hold_id('the station moved')
                return False
            if self.id_free is not None:
                self._id_return = previous
            try:
                self.flow._tune(self._closing_dial)
            except (HostError, OSError, TimeoutError) as error:
                self._hold_id(str(error))
                return False
        return (yield from self._identify_steps())

    def _set_width(self, width, *, monitoring=False):
        previous, self._width_refusal = self._width_refusal, None
        deferred = getattr(self.client, '_width_deferred', False)
        selected = getattr(self.client, 'requested_bandwidth', None) or self.client.bandwidth
        change = deferred or width != selected
        if monitoring and not change:
            return
        self.client.set_listening(False)
        if not self.idle:
            if monitoring:
                return
            self._resume_listening()
            raise HostError('the modem became active before the transmission could start')
        if not change:
            return
        try:
            self.client.set_bandwidth(width)
        except Unsupported as error:
            if not monitoring:
                self.flow.state = State.FAILED
                self._width_refusal = str(error)
                raise
            if str(error) != previous:
                self.say(f'{error}. Keeping {self.client.bandwidth} Hz. Will retry before calling or resuming monitoring.')

    def _monitor(self):
        if self._band_fault:
            raise HostError('the rig is not confirmed on this band; /band N first')
        self._closing = False
        self._force_close = False
        self.broadcast.selected = None
        self.intent = self.slot = None
        self._called = self.repeat = False
        if self._id_return is not None:
            if self.flow.dial != self._id_return or self.id_readback() != self._id_return:
                self.flow._tune(self._id_return)
            self._id_return = None
        elif self.flow.dial != self.calling_hz:
            self.flow._return_to_calling()
        self._listen_here()

    def _listen_here(self):
        self._set_width(self.bandwidth, monitoring=True)
        self._follow_tuned = False
        self._resume_listening()

    def _resume_listening(self):
        listening = self._auto_answer
        self.arm(listening)
        if listening:
            self.client.listen()
        else:
            self.client.set_listening(False)
        # LISTEN OFF can cross an incoming call. Keep its CONNECTED state, or
        # let the idle tick finish the return when PENDING clears.
        if not self.idle:
            if not self.client.connected:
                self.flow.state = State.RETURNED
            return
        self.flow._state(State.MONITORING)
        self._show_follow_hint()

    def _end_unreported_link(self):
        if self.unreported_hang_up is None:
            return False
        try:
            if not self.unreported_hang_up():
                return False
        except HostError as error:
            self.say(f'the modem holds a link it never reported and did not hang up: {error}')
            return True
        self.say('the modem held a link it never reported; disconnected it')
        return True

    def bye(self, text):
        """Drain and disconnect. A modem change has no farewell text."""
        if self.steps is not None:
            self.steps.close()
        self._operator_return_pending = not self.idle or self.line_state() is True
        self._run(self._farewell(text))

    def _farewell(self, text='73'):
        if self.idle and self.line_state() is not True:
            if not self._end_unreported_link():
                self.say('not linked; no farewell to send')
            return
        self._closing = True
        self.repeat = False
        if (lost := self.bbs.hard_stop('operator ended link')) and text is not None:
            text = f'{lost}\n{text}'
        if ((self.contact is not None or self.client.connected)
                and (self.beacon or self._beacon_now or self.hopping.active)):
            self.set_beacon(None)
        if self.files.active or self.bbs_host.active:
            yield from self.files.close_steps('operator ended capture')
            return
        # Also settle an unlinked but still-keyed host. Completion must return
        # to monitoring even when /bye began in MONITORING.
        if self.flow.state not in (State.FAILED, State.RETURNED, State.CONNECTED):
            self.flow._state(State.FAILED)
        if self.client.connected and not self._link_unconfirmed():
            yield from self.flow.farewell_steps(
                text, cancelled=lambda: self._quitting or self._force_close)
        else:
            if self.client.connected:
                self.say('closing: the link was not up yet; disconnecting')
            yield from self.flow.close_steps(
                cancelled=lambda: self._quitting or self._force_close)
        if not (yield from self._unkey_steps()):
            raise HostError('keying line remains HIGH after close; cannot resume monitoring')

    def _link_unconfirmed(self):
        """A PACTOR link whose upgrade has no answer yet: no farewell can drain."""
        return getattr(self.client, 'link_unconfirmed', lambda: False)()

    def _unkey_steps(self):
        """True once the keying line no longer reads HIGH, False if it is still HIGH past the end of what is on
        the air: the ID that closes a contact may take longer than UNKEY_SETTLE_S."""
        left = self.key_left()
        end = self.client.clock() + (UNKEY_SETTLE_S if left is None else left + UNKEY_MARGIN_S)
        while self.line_state() is True:
            if self.client.clock() >= end:
                # Another transmission may have begun meanwhile.
                left = self.key_left()
                if left is None or left <= 0:
                    return False
                end = self.client.clock() + left + UNKEY_MARGIN_S
            yield .1
        return True

    def _await_unkey(self):
        if not self.client.closed:
            return self.client.finish(self._unkey_steps())
        steps = self._unkey_steps()
        while True:
            try:
                time.sleep(next(steps))
            except StopIteration as done:
                return done.value

    def quit(self, *, unwinding=None):
        if self.link.retired:
            self._quitting = self._closing = True
            return
        # Capture this before cleanup enters any exception handlers of its own.
        if unwinding is None:
            unwinding = sys.exc_info()[0] is not None
        self._quitting = True
        self._closing = True
        self.bbs.hard_stop('operator quit')
        if self.beacon or self._beacon_now or self.hopping.active:
            self.set_beacon(None)
        try:
            if self._close_failed is not None:
                # terminal's finally calls quit after tick fails. Do not spend
                # another close deadline while the runtime still owns the key.
                raise self._close_failed
            steps, self.steps = self.steps, None
            cancelled_closing_id = self._identifying and self._closing_dial is not None
            if self._identifying and steps is not None:
                steps.close()
                steps = None
            stopping = unwinding or steps is not None or not self.idle or self.line_state() is True
            try:
                if stopping:
                    self.client.finish(self.flow.close_steps(
                        timeout=5, cancelled=lambda: True, abort_only=unwinding))
                elif not self.client.closed:
                    self.client.set_listening(False, wait=False)
            finally:
                if steps is not None:
                    steps.close()
            if not self._await_unkey():
                raise HostError('keying line remains HIGH after close; stopping runtime')
            if self.contact is not None:
                self._end()
            if self.owed and not self.client.closed and self.line_state() is False and not unwinding:
                if self.id_free is not None and cancelled_closing_id:
                    self.finish_id_now()
                elif self.id_free is not None and self.flow.dial != self._tx_dial and self.idle:
                    self._closing_dial = self._tx_dial
                    self.client.finish(self._closing_id_steps())
                elif self.flow.dial == self._tx_dial and not cancelled_closing_id:
                    self.client.finish(self._identify_steps())
                if (self._id_return is not None and self.flow.dial != self._id_return
                        and self.idle and self.line_state() is False and self.id_free()):
                    self.flow._tune(self._id_return)
                    self._id_return = None
        finally:
            self.files.end("session ended")
            self.bbs_host.reset()
            if self.contact is not None:
                self._end()
            self.identification_unsent()
            if self.air is not None:
                self.air.finish()

    # -- the operator's commands ---------------------------------------------------

    def _local(self, line, words):
        """Reads and settings that touch neither the link nor the transmitter. No busy
        state refuses them and no draft is dropped for them."""
        if self.parking.local_command(line, words):
            return True
        if words[:1] == ['/pskreporter']:
            if words[1:] not in ([], ['status'], ['off']):
                self.say('usage: /pskreporter [status|off]; enable at launch with --pskreporter, or always with '
                         '[pskreporter] report in the station file')
            elif self.reporter is None:
                self.say('PSKReporter off; enable at launch with --pskreporter, or always with '
                         '[pskreporter] report in the station file')
            else:
                if words[1:] == ['off']:
                    self.reporter.stop()
                self.say('PSKReporter: ' + json.dumps(self.reporter.status(), sort_keys=True))
        elif words[:2] == ['/bbs', 'answer']:
            if words[2:] not in ([], ['on'], ['off']):
                self.say('usage: /bbs answer [on|off]')
            elif self.bbs.core is None:
                self.say('no BBS here: set [bbs] config in station.toml or launch with --bbs-config')
            else:
                if words[2:]:
                    self.bbs_answer = words[2] == 'on'
                self.say(self._bbs_answering())
        elif words == ['/status']:
            self.status()
        elif words[:1] == ['/monitor']:
            if self.calling_monitor is None:
                raise HostError('no calling-dial monitor runs beside this session')
            self.say(f'calling-dial monitor: {self.calling_monitor.switches.command(line)}')
        elif words[:1] == ['/help']:
            for said in chat_help.lines(words[1:]):
                self.say(said)
        elif words in (['/all', 'status'], ['/all', 'clear'], ['/all', 'yes'], ['/all', 'no']):
            self.broadcast.command(words[1])
        elif words == ['/email', 'status']:
            self.email.command(['status'])
        elif words[:1] == ['/report']:
            self.report_talk.line(line.strip()[7:].strip())
        elif words[:1] == ['/verbose']:
            if words[1:] not in ([], ['on'], ['off']):
                self.say('usage: /verbose [on|off]')
            else:
                self.verbose = not self.verbose if len(words) == 1 else words[1] == 'on'
                self.say('verbose on: every transmission sent and heard'
                         if self.verbose else 'verbose off')
        elif words[:1] == ['/chess']:
            from .chess_service import chat
            try:
                if (answer := chat(self.games, ' '.join(words[1:]))) is not None:
                    self.say(answer)
            except (ValueError, OSError) as error:
                self._error(error)
        elif words == ['/gateways']:
            if self.gateways.show(self.say) == 0:
                self.say('no mail gateways heard this week')
        elif words == ['/heard']:
            shown = [entry for entry in self.heard if self.receiving is None
                     or entry.observation is None or entry.observation.protocol in self.receiving()]
            for entry in shown:
                self.say(self.listing(entry))
            if not shown:
                self.say('nothing heard yet')
        elif words == ['/slots']:
            self.list_slots()
        elif words[:1] == ['/follow'] and len(words) == 2:
            target = words[1].lower()
            if target.isdigit() and len(target) <= 2:
                target = int(target)
            self.follow(None if target == 'off' else target)
        elif words == ['/beacon', 'hop', 'status']:
            self.hop_status()
        elif words == ['/vmail']:
            self.list_vmails()
        elif words[:2] in (['/vmail', 'pending'], ['/vmail', 'dismiss']):
            self.mail_collection.command(words[1:])
        elif words[:1] == ['/vmail'] and len(words) == 2 and words[1].isdigit():
            self.read_vmail(int(words[1]))
        elif words[:1] == ['/auto']:
            if words[1:] in (['on'], ['off']):
                self.set_auto(words[1] == 'on')
            else:
                self.say('usage: /auto [on|off]' if words[1:] else self.auto_status())
        elif words[:1] == ['/away']:
            self.set_away(line[5:].strip() or DEFAULT_AWAY)
        elif words == ['/back']:
            self.set_back()
        elif words[:1] == ['/power']:
            self.set_power(words[1:])
        elif words[:1] == ['/services']:
            self.set_services(words[1:])
        else:
            return False
        return True

    def check_application_input(self):
        if self.bbs.owned:
            from .chat_services import warn
            warn(self, 'this takes the link back from the BBS')
        if self.broadcast.active:
            raise HostError('Broadcast operation pending')
        if self._closing:
            raise HostError('closing; /stop or /bye again drops the link now')
        if self.files.opaque or self.files.receiving or self.bbs_host.active:
            raise HostError('a file is being received; /stop ends it and drops the link')
        if self.files.waiting:
            from .chat_services import warn
            warn(self, 'a file offer request is pending')

    def command(self, line, *, kept=False):
        """One operator line; False ends the session. `kept` marks one that has waited its turn."""
        try:
            return self._command(line, kept=kept)
        finally:
            if self.air is not None:
                self.air.refresh(self._on_air)

    def _command(self, line, *, kept):
        line = line.rstrip('\r\n')
        if refuses(line):
            self.say(quiet.REFUSED)
            return True
        words = line.split()
        # Resolve the pending retune before another operation can replace it or
        # report an unrelated refusal. /stop leaves this decision pending too.
        if (self.broadcast._retune_command is not None
                and words not in (['/all'], ['/all', 'help'], ['/all', 'status'],
                                  ['/all', 'yes'], ['/all', 'no'], ['/all', 'clear'],
                                  ['/email', 'status'], ['/beacon', 'hop', 'status'],
                                  ['/vmail'], ['/vmail', 'pending'], ['/quit'])
                and words[:1] not in (['/status'], ['/help'], ['/heard'], ['/gateways'], ['/slots'],
                                      ['/verbose'], ['/pskreporter'], ['/away'], ['/back'],
                                      ['/power'], ['/monitor'], ['/chess'], ['/report'])
                and not (words[:1] == ['/vmail'] and len(words) == 2 and words[1].isdigit())):
            self.say('Frames may still go out after the move: /all yes moves, /all no stays here')
            return True
        try:
            if self._local(line, words):
                return True
            if self.parking.draft is not None:
                if words[:1] in (['/quit'], ['/bye'], ['/stop']):
                    self.parking.draft = None
                    self.say('Local VMail draft dropped; nothing sent')
                elif line.startswith('/'):
                    from .chat_services import warn
                    warn(self, 'a local VMail draft is active; dropping it for the operator command')
                    self.parking.draft = None
                else:
                    self.parking.line(line)
                    return True
        except (ValueError, HostError, TimeoutError, OSError) as error:
            self._error(error)
            return True
        if not kept and self.waits(line):
            if self.bbs.active and not self.moving:
                self.bbs.command(line)      # The board gives the link back, and the kept lines can run.
            self.hold(line)
            return True
        if self.moving and not words and self.email.draft is None and self.compose is None:
            return True
        if self.bbs.command(line):
            return True
        if line == '/quit':
            return False
        if self.broadcast.active:
            if words in (['/stop'], ['/bye']):
                self.broadcast.cancel()
            else:
                self.say('Broadcast operation pending; /status or /all status shows progress; /stop cancels')
            return True
        if self._closing:
            if words in (['/stop'], ['/bye']):
                self._operator_return_pending = True
                self._force_close = True
                self._closing_id_retry_at = 0.0
                self.say('dropping the link now')
            else:
                self._unsent(line)
                self.say('closing; /stop or /bye again drops the link now')
            return True
        try:
            if (self.files.opaque or self.files.receiving or self.bbs_host.active) and words[:1] not in (['/stop'], ['/bye']):
                raise HostError('a file is being received; /stop ends it and drops the link')
            if self.files.waiting and words[:1] not in (['/stop'], ['/bye']):
                from .chat_services import warn
                warn(self, 'a file offer request is pending')
            if self.email.draft is not None:
                if not line.startswith('/'):
                    self.email.line(line)
                    return True
                self.email.draft = None
                self.say('Email draft dropped; nothing sent')
            if self.compose is not None and not line.startswith('/'):
                if line.strip() == '.':
                    self.send_vmail()
                else:
                    self.compose[1].append(line)
                return True
            if self.compose is not None:
                self.compose = None
                self.say('VMail dropped')
            if not line.strip():
                if self.steps is not None:
                    self.stop()
                elif self.client.unmarked and self.client.peer.speaks.prompts:
                    self.client.send_text('')
            elif self.client.unmarked and (not line.startswith('/') or words == [MESSAGE_END]):
                self.client.send_text(line, typed=True)
                if lost := self.client.peer.fit(line)[1]:
                    self.say(lost)
            elif words[:1] == ['/as'] and len(words) == 2 and words[1] in DIALECTS:
                self.speak(words[1])
            elif not line.startswith('/'):
                self.client.send_text(line + self.flow.wire_profile.line_end, typed=True)
            elif words == ['/stop'] and self.client.connected and self._link_unconfirmed():
                self.mail_ack.interrupt('operator stopped exchange')
                self.say('the link is not up yet; /stop drops it now')
                self._operator_return_pending = True
                self._run(self._farewell())
            elif words == ['/stop']:
                self.stop()
            elif words[:1] == ['/all']:
                self.broadcast.command(line[4:].strip())
            elif words[0] in ('/answer', '/call'):
                self._place_call(*call_options(words))
            elif words[0] == '/cq' and len(words) <= 2 + (repeat := words[-1] == 'repeat'):
                self.cq(int(words[1]) if len(words) > 1 + repeat else None, repeat=repeat)
            elif words[:1] == ['/inquire']:
                if words == ['/inquire', 'heard']:
                    self.inquire_heard()
                else:
                    self.say('usage: /inquire heard (remote list; /heard is local)')
            elif words[0] == '/exact' and len(words) >= 2:
                self.client.send_exact(line.partition(' ')[2])
            elif words[0] == '/game':
                self.games.command(words[1:])
            elif words[0] == '/battleship':
                self.games.play('battleship', words[1:])
            elif words[0] == '/tag' and len(words) >= 2:
                name, sep, value = line[5:].partition(' ')
                if self.client.unmarked:
                    self.client.send_text(self.flow.wire_profile.tag(name, value if sep else None))
                elif name == 'LHR':
                    if sep:
                        raise ValueError('LHR takes no value; use /inquire heard')
                    self.inquire_heard()
                elif name == 'BLR':
                    if sep:
                        raise ValueError('BLR takes no value; use /bbs list')
                    self.list_bbs()
                elif not self._follows_qsy and name in UNOFFERED:
                    from .chat_services import warn
                    warn(self, f'<{name}> offers QSY or a service without an in-link retune adapter')
                    self.client.send_tag(name, value if sep else None)
                else:
                    self.client.send_tag(name, value if sep else None)
            elif words[0] == '/qsy' and len(words) == 2:
                if not (self.flow.wire_profile.auto_qsy or self.flow.wire_profile.accept_before_move):
                    raise ValueError(f'{self.link.profile.protocol.upper()} links do not QSY here')
                if self.steps is not None:
                    if self.flow.qsy_phase:
                        raise HostError(f'QSY to slot {self.flow.qsy_slot} already in progress: '
                                        f'{self._qsy_said()}; /bye closes the link')
                    raise HostError('connection/opening or another application exchange is in progress')
                if not self.broadcast.confirm_retune(line):
                    return True
                self._run(self._peer_qsy_steps(int(words[1])))
            elif words[0] == '/bye':
                self.bye(line[5:] or '73')
            elif words == ['/clear']:
                self.say(f'transmit buffer: {self.client.clean_buffer()}')
            elif words[:2] == ['/beacon', 'hop']:
                self.set_hopping(words[2:])
            elif words[:2] == ['/beacon', 'min'] and len(words) == 3:
                self.set_beacon_min(int(words[2]))
            elif words[0] == '/beacon' and len(words) <= 2:
                if words[1:] in (['now'], ['force']):
                    self.end_broadcast_hold('the beacon')
                    self.beacon_now(force=words[1] == 'force')
                else:
                    self.set_beacon(None if words[1:] == ['off'] else int(words[1]) if words[1:]
                                    else max(BEACON_MIN, self.beacon_min))
            elif words[0] == '/band' and len(words) == 2 and band_number(words[1]) is not None:
                self.change_band(band_number(words[1]))
            elif words[:1] == ['/bbs']:
                if words == ['/bbs', 'list']:
                    self.list_bbs()
                elif words[1:2] in (['offer'], ['request'], ['get']) and len(words) >= 3:
                    self.files.command(words[1], line.split(None, 2)[2])
                elif words == ['/bbs', 'capture']:
                    self.files.command('capture')
                elif words[1:2] == ['get']:
                    self.say('usage: /bbs get N|filename')
                else:
                    self.say('usage: /bbs list | /bbs get N|filename | /bbs request N|filename | /bbs capture')
            elif words[:1] == ['/email']:
                self.email.command(words[1:])
            elif words[:2] == ['/vmail', 'collect']:
                self.mail_collection.command(words[1:])
            elif words[:2] == ['/vmail', 'notify'] and len(words) == 3:
                self.parking.notify(words[2])
            elif words[:2] == ['/vmail', 'send'] and len(words) >= 3:
                self.compose_vmail(line.split(None, 2)[2].strip())
            else:
                self.say(chat_help.unknown(line))
        except (ValueError, HostError, TimeoutError) as error:
            self._unsent(line)
            self._error(error)
            if self.intent is not None and self.contact is None and self.steps is None:
                self.flow.state = State.FAILED
        return True

    def _qsy_said(self):
        phase = self.flow.qsy_phase
        return QSY_SAID.get(phase, phase).format(peer=self.peer or 'the station')

    def _operator_phase(self):
        """Local operation state, independent of the peer's advertised services."""
        if (not self.client.connected
                and (self.client.ptt or self.line_state() is True)
                and self.flow.state in (State.CONNECTED, State.RETURNED, State.FAILED)
                and (not (self._closing or self._quitting)
                     or self._closing_dial is not None and self.steps is None)):
            return ('settling', 'link ended; waiting for the transmitter to unkey',
                    '')
        if self._closing_dial is not None and self._id_held is not None:
            return (('closing', 'identification held'), f'closing: the ID waits: {self._id_held}',
                    '')
        if (self._closing_dial is not None and self.steps is None
                and self.client.clock() < self._closing_id_retry_at):
            return (('closing', 'identification'), 'closing: the closing ID did not go out; '
                    'next try ten minutes after the last', '/stop tries now')
        if self._closing or self._quitting:
            return ('closing', 'closing the link',
                    '/stop drops it now')
        if self.client.closed:
            return ('host-closed', 'host connection closed', 'restart the session')
        if self.broadcast.active:
            return ('broadcast', self.broadcast.phase,
                    '/stop stops waiting; the frame may still go out')
        if self.broadcast.selected == self.flow.dial and self.broadcast.selected is not None:
            return ('broadcast-slot', 'broadcast slot selected; auto-answer and beacons paused',
                    '/all TEXT sends once here, /all off goes back to monitoring')
        if self._band_fault:
            return ('band-fault', 'the rig is not confirmed on this band', '/band N sets it')
        if self.email.draft is not None:
            return ('email-compose', 'composing email',
                    'a line with only . sends it, /stop drops it')
        if self.email.waiting:
            return (('email', self.email.phase), self.email.phase,
                    '/stop stops waiting')
        if self.compose is not None:
            return ('composing', 'composing VMail',
                    'a line with only . sends it')
        if self.flow.qsy_phase is not None:
            return (('qsy', self.flow.qsy_phase),
                    (f'QSY to {khz(self.flow.qsy_slot)} kHz' if (self.flow.qsy_slot or 0) > 100
                     else f'QSY to slot {self.flow.qsy_slot}' if self.flow.qsy_slot is not None
                     else 'QSY') + f': {self._qsy_said()}',
                    '/stop cancels')
        if self.bbs_host.active:
            return ('bbs-send', f'BBS sending {self.bbs_host.name}',
                    '/stop cancels and drops the link')
        if self.files.active and self.files.downloading:
            return ('file-download', 'receiving a BBS file',
                    '/stop cancels and drops the link')
        if self.files.active or self.bbs_host.active:
            return ('file-capture', 'recording the BBS file as received',
                    '/stop ends it and drops the link')
        if self._bbs_waiting:
            return ('bbs', 'waiting for the BBS list',
                    '/stop cancels')
        if self._opening:
            return ('opening', 'linked; exchanging signal reports',
                    '')
        if self._vmail_sent and self.client.connected:
            return ('vmail-ack', 'waiting for the VMail to be acknowledged (<SMR>)',
                    '')
        if self.steps is not None and self.intent in ('cq', 'beacon'):
            return (self.intent, f'{self.intent} operation in progress ({self.flow.state.value})',
                    '/stop cancels')
        if not self.client.connected and (self.client.pending or self.flow.state is State.CONNECTING):
            return ('connecting', 'calling',
                    '/stop cancels')
        if self.client.connected:
            if self.steps is not None:
                return ('exchange', 'linked; an exchange is under way',
                        '')
            if self.on_calling_channel():
                return ('ready-cf', 'linked on the calling frequency, idling',
                        '' if 'directory' in self.link.profile.operator_services else
                        '/qsy SLOT moves off it')
            return ('ready-slot', 'linked, idling',
                    '')
        if self._follow_tuned and self.steps is None:
            return ('monitoring', 'following; auto-answer and beacons are off',
                    '/follow off goes back to the calling frequency')
        return ('monitoring', f'not linked; {self.flow.state.value}; {self._answering()}',
                '')

    def auto_status(self):
        if quiet.on():
            return f'{quiet.LABEL}; no call is answered'
        return auto_text(self.auto)

    def _answering(self):
        if quiet.on():
            return quiet.LABEL
        if self._auto_answer:
            return 'auto-answer on' + (' into the BBS' if self.bbs_answer and self.bbs.available else '')
        return 'auto-answer off (/auto on to answer)' if not self.auto else 'auto-answer suspended'

    def _data_status(self):
        pending = self.client.buffer > 0 or bool(self.client.data_writer and self.client.data_writer.pending)
        # A local send can precede the first BUFFER report. An old BUFFER 0
        # cannot prove that this write has drained, nor prove peer reading.
        after = self.client._sent_after
        unreported = after is not None and self.client.buffer_sequence <= after
        if pending:
            text = f'{self.client.buffer} bytes waiting'
        elif unreported:
            text = 'text queued'
        else:
            text = 'nothing waiting to send'
        if self.client.ptt:
            text = 'transmitting; ' + text
        return pending or unreported, text

    def status(self):
        dial = self.flow.dial
        place = 'frequency unverified' if dial is None else f'{khz(dial)} kHz'
        if dial in CALLING_HZ.values():
            place += ' (calling frequency)'
        else:
            slot = next((n for n in self.flow.codec.slots
                         if slot_frequency(self.flow.band, n, self.flow.codec) == dial), None)
            if slot is not None:
                place += f' (slot {slot})'
        link = 'linked' if self.client.connected else 'not linked'
        self.say(f'Status: peer {self.peer if self.client.connected or self.steps else "none"}; '
                 f'{place}; {self.client.width} Hz; {link}. {self.parking.summary()}')
        _, phase, action = self._operator_phase()
        self.say('Operation: ' + phase)
        self.say('Data: ' + self._data_status()[1])
        self.say(self.auto_status())
        if (watching := self.watch_status()) is not None:
            self.say(watching)
        if (health := self.capture_health()) is not None:
            self.say(health['text'])
        if (progress := self.files.progress_text()) is not None:
            self.say(progress)
        if self.hopping.active:
            self.hop_status()
        if action:
            self.say(action)
        self._notice_phase = self._operator_phase()[0]

    def snapshot(self):
        """The contact as a display shows it; `pending` is text the peer's modem has not acknowledged."""
        client = self.client
        pending, data = self._data_status()
        return dict(peer=self.peer if client.connected or self.steps else None, linked=client.connected,
                    transmitting=bool(client.ptt), pending=bool(pending), data=data,
                    phase=self._operator_phase()[1], snr=client.snr,
                    speed=(client.bitrate or '').removeprefix('BITRATE ') or None)

    def _operator_notice(self):
        tell = self.log if self.talking or self.operator.steady or self.operator.bursts and self.verbose else self.say
        key, phase, action = self._operator_phase()
        old = self._notice_phase
        self._notice_phase = key
        active = key not in ('monitoring', 'ready-cf', 'ready-slot')
        was_active = old is not None and old not in ('monitoring', 'ready-cf', 'ready-slot')
        if key != old and (active or was_active):
            tell('Operation: ' + '; '.join(filter(None, (phase, action != self._notice_action and action))))
            self._notice_action = action
        pending, text = self._data_status()
        data_key = ('transmitting' if self.client.ptt else 'pending') if pending else 'empty'
        if data_key != self._notice_data:
            if pending or self._notice_data not in (None, 'empty'):
                tell('Data: ' + text)
            self._notice_data = data_key

    def _service_hint(self, raw):
        match = re.fullmatch(r'<S:([A-Z]+)>', raw)
        if not self.client.connected or self._closing or self._quitting or match is None:
            return
        offered = frozenset(match[1])
        if offered in self._service_hints:
            return
        self._service_hints.add(offered)
        letters = dict(self.flow.wire_profile.service_names)
        names = ([letters.get(letter, f'unknown service {letter}') for letter in match[1]] if letters else
                 [name for bit, name in SERVICE_BITS
                  if any(SERVICE_LETTERS.get(letter) == bit for letter in offered)])
        if names:
            self.say(f'{self.peer} advertises: {", ".join(names)}')
        if 'B' in offered:
            self.bbs_hint()

    def _bbs_answering(self):
        if not self.bbs_answer:
            return 'BBS answer off: callers chat here and type BBS for the board'
        if self.on_calling_channel():
            return (f'BBS answer on; {khz(self.flow.dial)} kHz is a calling frequency, so callers type BBS '
                    'and move off it first')
        return 'BBS answer on: callers who type enter the board; typing here takes the link back'

    def bbs_hint(self):
        self.say('/bbs list shows its files, /bbs enter opens its board; /help bbs says more.')
        if self.client.connected and self.on_calling_channel():
            self.say('the BBS list is asked for once this link moves off the calling frequency')

    def check_inquire_heard(self):
        self.require_service('heard', operator=True, settled=True)
        if self._closing:
            raise HostError('Last-heard inquiry cannot use a link that is closing')

    def inquire_heard(self):
        """Public LHR request; response formatting/completion is not assumed."""
        self.check_inquire_heard()
        self.client.send_tag('LHR')
        self.emit('inquiry', kind_requested='heard', peer=self.peer,
                  link_generation=self.client.link_generation, dial_hz=self.flow.dial,
                  outcome='queued')
        self.say(f'asked {self.peer} what it has heard; <LHE> means nothing, <LHJ> means it refused')

    def qsy_hint(self):
        return ('/qsy SLOT moves this link' if self.intent is not None else
                f'{self.peer} called, so its station starts the QSY')

    def check_list_bbs(self):
        self.require_service('directory', operator=True, settled=True)
        if self._closing:
            raise HostError('BBS list needs an established link')
        return False

    def list_bbs(self):
        if self.moving or self.check_list_bbs():
            self._bbs_list_queued = self.client.link_generation
            self.say('BBS list queued: it is requested once this link settles off the calling frequency'
                     + ('' if self.steps is not None else '; ' + self.qsy_hint()) + '. /stop cancels it')
            return
        self.files.entries = ()
        self.files.offer = None
        self._run(self._bbs_list_steps(), operation='bbs.list')

    def _bbs_list_steps(self):
        from .filetransfer import ANSWER_SECONDS
        self._bbs_waiting = True
        try:
            after = self.client.message_sequence
            self.client.send_tag('BLR')
            self.say(f'BBS directory requested from {self.peer}; /stop cancels the wait')
            text = yield from self.client.wait_message_steps(
                lambda text: text.strip() == '<BLJ>' or text.startswith('<BL:'),
                after=after, timeout=ANSWER_SECONDS, moving=True)
            self.emit('bbs_directory', peer=self.peer, dial_hz=self.flow.dial, text=text)
            if text.strip() == '<BLJ>':
                self.say(f'{self.peer} rejected the BBS directory request')
                self.semantic('directory_rejected')
                return False
            entries = bbs_files(text)
            self.files.listed(entries)
            self.semantic('directory_received', entries=entries)
            if not entries:
                self.say(f'{self.peer} has no files to download; /bbs enter opens its board')
                return
            self.say(f'BBS directory from {self.peer}: {len(entries)} files (sizes in bytes)')
            for n, entry in enumerate(entries, 1):
                self.say(f'  {n:3d}  {entry.name}  {entry.created}  {entry.size} bytes')
            self.say('/bbs get N downloads one')
        finally:
            self._bbs_waiting = False

    def _place_call(self, words, level, variant, type4):
        if words[0] == '/answer' and len(words) == 2 and words[1].isdigit():
            self.answer(int(words[1]), level=level, variant=variant, type4=type4)
        elif words[0] == '/call' and len(words) in (2, 3):
            stay_cf = len(words) == 3 and words[2].lower() == 'cf'
            self.call(words[1], int(words[2]) if len(words) == 3 and not stay_cf else None,
                      auto_qsy=not stay_cf, level=level, variant=variant, type4=type4)
        else:
            raise ValueError(f'usage: {words[0]} {"N" if words[0] == "/answer" else "CALL [SLOT|cf]"} {CALL_OPTIONS}')

    def check_call_options(self, level, variant, type4=False):
        """Refuse what this link cannot place: any option on VARA, a variant the PTC cannot."""
        if not self.call_variants:
            if level is not None or variant is not None:
                raise ValueError(f'{CALL_OPTIONS} are PACTOR call options')
            if type4:
                raise ValueError('type4 is a PACTOR call option')
        elif variant is not None and variant not in self.call_variants:
            raise HostError(f'{variant} connect unavailable on this station; not calling')

    def answer(self, n, observation_id=None, revision=None, *, level=None, variant=None,
               type4=False):
        self.check_call_options(level, variant, type4)
        entry = self.check_answer(n, observation_id, revision)
        if not self.broadcast.confirm_retune(f'/answer {n}' + spoken_options(level, variant, type4)):
            return
        since = self.client.clock() - entry.at
        if since > HEARD_STALE_S:
            self.say(f'{entry.call} called {age(since)} ago and has likely returned to the calling frequency')
        call, slot, dial = entry.call, entry.slot, None
        if entry.observation is not None and entry.observation.tentative_slot is not None:
            # A CHAT CQ over PACTOR names its slot in the sender's suffix; the station answers as itself.
            call, slot = base_call(call), entry.observation.tentative_slot
            place = f'slot {slot}'
        else:
            dial = self.where(entry)
            place = ('the calling frequency' if slot is None else label(slot) if isinstance(slot, str)
                     else f'slot {slot} ({khz(dial)} kHz)')
        self.say(f'answering {call} on {place}{self._width(entry.bw)}')
        self._connect('answer', call, slot, entry.bw, dial=dial, grid=entry.grid, options=(level, variant, type4))

    def call(self, call, slot=None, *, auto_qsy=True, level=None, variant=None, type4=False, dialect=None,
             via=(), bandwidth=None):
        """`bandwidth` is this call's own width in Hz, in place of the channel's.
        `via` names the digipeaters a packet call goes through, or the letters or number a SITOR call sends."""
        protocol = self.flow.wire_profile.protocol
        if via and not MODES[protocol].route:
            raise ValueError('only a packet call goes via digipeaters')
        call = callsign(call)
        self._dialect = dialect
        self.check_call_options(level, variant, type4)
        command = (f'/call {call}' + (f' {slot}' if slot is not None else '' if auto_qsy else ' cf')
                   + spoken_options(level, variant, type4)
                   + (f' {MODES[protocol].route} {",".join(via)}' if via else ''))
        if not self.broadcast.confirm_retune(command):
            return
        if base_call(call) == base_call(self.client.mycall):
            self.say(f'warning: {call} is this station\'s own callsign; calling it anyway')
        self._connect('call', call, slot, bandwidth or self.bandwidth, auto_qsy=auto_qsy,
                      options=(level, variant, type4), via=via)

    def _miles(self, call, grid):
        home = self.flow.profile.get('LOC')
        base = base_call(call)
        if not GRID.fullmatch(grid or ''):
            sender = re.compile(re.escape(base) + r'(?:-[0-9]{1,2})?', re.I)
            grid = next((e.grid for e in reversed(self.heard)
                         if sender.fullmatch(e.call or '') and GRID.fullmatch(e.grid or '')), '')
        if not grid and self.peers is not None:
            grid = self.peers.get(call).grid or self.peers.get(base).grid
        miles = grid_miles(home, grid)
        if miles == float('inf'):
            return self.roster_miles.get(call, self.roster_miles.get(base, miles))
        return miles

    def _connect(self, how, call, slot, bw, *, dial=None, auto_qsy=True, options=(None, None, False), via=(), grid=''):
        self.semantic('attempt_started', peer=call)
        assumed = self.flow.assumed_slot(slot) if slot is not None and dial is None else None
        self._leave(how, slot, bw)
        if assumed is not None:
            self.say(f'warning: slot {slot} = {assumed / 1000:.1f} kHz by the CHAT slot plan '
                     '(unverified for PACTOR)')
            self.emit('slot_assumed', how=how, peer=call, slot=slot, dial_hz=assumed, convention='vchat')
        if how != 'call':
            self._dialect = None
        self.peer = call
        self._run(self._connecting(call, slot, dial=dial, auto_qsy=auto_qsy, options=options, via=via, grid=grid))

    def _connecting(self, call, slot, *, dial=None, auto_qsy=True, options=(None, None, False), via=(), grid=''):
        if self.link.carrier.levels:
            level, variant, _ = options
            miles = self._miles(call, grid)
            # A chat of several modes takes a slot or a mode after the call, not both.
            place = slot if isinstance(slot, int) else self.call_mode
            command = f'/call {call}' + (f' {place}' if place else '') + spoken_options(level, 'longpath')
            if advice := longpath.suggestion(call, miles, variant, option=command):
                self.say(advice)
            self.distance_known = miles < float('inf')
        # They hold for this call alone, and no other CONNECT finds them.
        self.call_options = options
        try:
            placed = yield from self.flow.call_steps(call, slot=slot, dial=dial, via=via,
                                                     return_on_cancel=self.id_free is None)
        finally:
            self.call_options = (None, None, False)
            self.distance_known = False
        if not placed:
            self.say(f'call to {call} stopped')
            return False
        if self.client.unmarked:
            self.say(f'linked with {call}. Type and press Enter; /bye ends')
            return True
        return (yield from self._open_chat(call, slot, auto_qsy=auto_qsy))

    def _open_chat(self, call, slot, *, auto_qsy):
        self._chat_opening = True
        try:
            return (yield from self._opening_steps(call, slot, auto_qsy=auto_qsy))
        finally:
            self._chat_opening = False

    def _opening_steps(self, call, slot, *, auto_qsy):
        if slot is None and self.on_calling_channel() and self.flow.wire_profile.auto_qsy:
            # Only the answering station advertises readiness; the caller waits
            # for it and sends the invitation without a reciprocal announcement.
            if auto_qsy:
                # P1 R08: peer Q on CF, then TL/QSYR and opening on the slot.
                # The report and profile stay off the calling frequency.
                selected = self.free_slot()
                self.say(f'moving off the calling frequency once {call} is ready; /stop stays here')
                yield from self.flow.request_qsy_steps(selected)
                self.slot = selected
            return True
        if slot is None and self.on_calling_channel() and self._follows_qsy and auto_qsy:
            if self.flow.wire_profile.accept_before_move and self._mail_receive_enabled:
                yield from self.flow.request_qsy_steps(1)
            else:
                yield from self._await_qsy_invitation()
        self._opening = True
        try:
            yield from self.flow.opening_steps()
            self.parking.start_delivery()
        finally:
            self._opening = False
        return True

    @property
    def _follows_qsy(self):
        """Whether this session follows a peer's QSY: a profile that does, on a station that
        can retune inside a link. Announcing <Q> promises it, so without both nothing is said."""
        profile = self.flow.wire_profile
        return profile.follow_qsy and (profile.auto_qsy or self.flow.received_retune_steps is not None)

    def _await_qsy_invitation(self):
        """With auto-QSY on, only <Q> or <AWQ> crosses the calling frequency
        and call ID and report follow the move. A peer that
        invites none within QSY_INVITE_S gets them here, as with auto-QSY off."""
        self.client.send_tag('Q')
        self.flow._phase(QSY_INVITED, QSY_INVITE_S)
        try:
            end = self.client.clock() + QSY_INVITE_S
            while self.client.clock() < end:
                yield end - self.client.clock()
        finally:
            self.flow.qsy_phase = self.flow.qsy_until = None

    def cq(self, slot=None, repeat=False):
        command = '/cq' + (f' {slot}' if slot is not None else '') + (' repeat' if repeat else '')
        if not self.broadcast.confirm_retune(command):
            return
        if slot is None and (self.flow._channel is None or self.flow.channel_plan.slots):
            slot = self.free_slot()
            self.say(f'slot {slot}: no CQ heard on it in the last {HEARD_STALE_S // 60} min'
                     + (', quiet on the slot monitor' if slot in {a.slot for a in self._watched()} else ''))
        self._leave('cq', slot, self.bandwidth)
        self.repeat = repeat
        self._run(self._repeating(slot) if repeat else self._calling(slot))

    def _calling(self, slot):
        if (yield from self.flow.cq_steps(slot, sniff_seconds=SNIFF_S, wait_seconds=self.wait_seconds)):
            if slot is None and self.on_calling_channel() and self._follows_qsy and not self.flow.wire_profile.auto_qsy:
                yield from self._await_qsy_invitation()
            yield from self.flow.opening_steps()
            self.parking.start_delivery()
            return True
        place = f'slot {slot}' if slot is not None else 'the calling frequency'
        self.say(f'CQ on {place} stopped' if self.flow.cancelled else
                 f'no answer on {place}' if self._called else f'{place} is busy; no CQ sent')
        return False

    def _repeating(self, slot):
        n = 1
        while True:
            self.slot, self._called = slot, False
            self.say(f'CQ {n} on slot {slot} (repeating; /stop ends)')
            began = self.client.clock()
            if (yield from self.flow.cq_steps(slot, sniff_seconds=SNIFF_S, wait_seconds=self.wait_seconds)):
                yield from self.flow.opening_steps()
                self.parking.start_delivery()
                return True
            if self.flow.cancelled:
                self.say(f'repeating CQ stopped after CQ {n}')
                return
            if not self._called:
                busy, slot = slot, self.free_slot(after=slot)
                self.say(f'slot {busy} is busy; moving to slot {slot}')
                continue
            n += 1
            gap = self.wait_seconds
            share = gap / (self.client.clock() - began + gap)
            self.say(f'no answer on slot {slot}; monitoring {khz(self.calling_hz)} kHz for '
                     f'{gap} s, then CQ {n} (listening on the calling frequency {share:.0%} '
                     f'of each cycle)')
            if (yield from self._between()):
                return True
            if self.flow.cancelled:
                self.say(f'repeating CQ stopped before CQ {n}')
                return

    def _between(self):
        """The calling frequency between CQ cycles, for as long as the slot wait: beacon
        replies and direct calls land here (one did on 10-23 at 11:13Z), and CHAT over VARA
        publishes no CQ repeat to follow instead. Heard CQs list; a connect is taken."""
        self.client.listen()
        end = self.client.clock() + self.wait_seconds
        while not self.client.connected:
            if self.flow.cancelled or self.client.clock() >= end:
                return False
            if self._periodic_due():
                yield from self._identify_steps()
            if self.client.pending or self.client.ptt:
                yield
            else:
                yield end - self.client.clock()
        self.flow._state(State.CONNECTED)
        if self.flow.wire_profile.auto_qsy:
            self.client.send_tag('Q')
        return True

    def free_slot(self, after=None):
        """The first slot no heard CQ used lately and the slot monitor holds quiet,
        searching onward from `after`; a slot the monitor hears is preferred."""
        now = self.client.clock()
        taken = {entry.slot for entry in self.heard
                 if (entry.observation is None or entry.observation.validation == 'host decoded' or entry.via)
                 and entry.slot and entry.band in (None, self.flow.band) and now - entry.at < HEARD_STALE_S}
        watched = {a.slot: a.state for a in self._watched()}
        slots = self.flow.codec.slots
        if self.link.carrier.up_only:
            slots = tuple(slot for slot in slots if slot > 10)      # up, away from the FT8 stations
        if after in slots:
            cut = slots.index(after) + 1
            slots = slots[cut:] + slots[:cut]
        free = [slot for slot in slots if slot not in taken and watched.get(slot, 'quiet') == 'quiet']
        return next((slot for slot in free if slot in watched), next(iter(free), slots[0]))

    def _watched(self):
        return self.slots.table()[0] if self.slots is not None else []

    def watch_status(self):
        if self.slots is None or not (table := self._watched()):
            return None
        if self.slots.engaged():
            return 'Slot monitor: resting during the contact'
        read, waiting = ([a.name for a in table if a.read is on] for on in (True, False))
        modes = ' and '.join(mode_name(mode) for mode in getattr(self.slots, 'modes', self.flow.channel_plan.slot_modes))
        return (f'Slot monitor: reading {", ".join(read)} for {modes or "activity alone"}'
                + (f'; {", ".join(waiting)} when the computer has room' if waiting else ''))

    def list_slots(self):
        if self.slots is None:
            self.say('slot monitor off')
            return
        table, now = self.slots.table()
        for a in table:
            heard = f'heard {age(now - a.heard)} ago' if a.heard is not None else 'nothing heard'
            self.say(f'{a.name:<8} {a.audio_hz:>4} Hz  {a.state:<6}  {heard}'
                     + (f'  {mode_name(a.mode)}' if a.mode else '')
                     + (f'  {a.who()}' if a.calls else '')
                     + (f'  {a.form}' if a.form and a.state == 'busy' else '')
                     + (f'  level {a.level}' if a.level and a.state == 'busy' else '')
                     + (f'  <{"> <".join(a.tags)}>' if a.tags and a.state == 'busy' else '')
                     + ('  (ours)' if a.home else ''))
        if not table:
            self.say('no slot watched yet')

    def end_broadcast_hold(self, purpose):
        if self.broadcast.selected is not None:
            self.broadcast.waiting = None
            self.monitor()
            self.say(f'broadcast hold ended for {purpose}')

    def check_beacon_now(self, *, line_state=None):
        """Why an operator's beacon cannot key now, or nothing: only the transmitter's
        safety and legality. Hop schedules and cooldowns are for automatic
        beacons and never hold an explicit one."""
        line_state = line_state or self.line_state
        if self.transmit_refusal is not None:
            raise HostError(self.transmit_refusal)
        if self.contact is not None or self.client.connected:
            raise HostError(f'beacon now refused: the link with {self.peer or "a station"} is up')
        if self._band_fault:
            raise HostError('beacon now refused: the rig is not confirmed on this band; /band N first')
        if self._closing or self._quitting:
            raise HostError('beacon now refused: the session is closing')
        if not self.idle or self.steps is not None or line_state() is True:
            raise HostError('beacon now refused: a transmission or operation is in progress')
        if self.broadcast.selected is not None:
            raise HostError('beacon now refused: broadcast hold active; /all off resumes monitoring')
        if self.flow.state is not State.MONITORING:
            raise HostError('beacon now refused: not monitoring the calling frequency')

    def wait_for_clear(self, error):
        """Say once on each dial what a beacon or broadcast waits for."""
        self._clear_since = None
        if self._busy_dial != self.flow.dial:
            self._busy_dial = self.flow.dial
            self.say(f'{self.flow.dial / 1000:.1f} is busy ({error.holder or error}); waiting for it to clear')

    def beacon_now(self, *, force=False):
        self.check_beacon_now()
        self._busy_dial = None
        if (health := self.capture_health()) is not None and health['sustained_loss']:
            self.say('the computer is losing received audio; the beacon goes out anyway')
        self.semantic('beacon_scheduled', force=force)
        self._beacon_now = 'force' if force else 'now'
        if force:
            self.say('beacon going out now, busy or not')
            return
        self.say(f'beacon goes out once the calling frequency has been clear for {BEACON_CLEAR_S} s')

    @property
    def beacon_pending(self):
        """A one-shot beacon is waiting for a clear channel."""
        return bool(self._beacon_now)

    @property
    def beacon_min(self):
        return self.hopping.min_minutes

    def set_beacon_min(self, minutes):
        """The least time between automatic beacons on a band; an operator's
        /beacon now is never held by it."""
        if minutes < LEAST_INTERVAL_MINUTES:
            raise ValueError(f'/beacon min MINUTES: {LEAST_INTERVAL_MINUTES} or more')
        self.hopping.min_minutes = minutes
        self.say(f'automatic beacons at least {minutes} min apart on each band')

    def set_beacon(self, minutes):
        if minutes is not None:
            self.hopping.lower_minimum(minutes)
        if minutes is not None and self.transmit_refusal is not None:
            self.say(f'{self.transmit_refusal}; the beacon waits until that clears')
        was_hopping = self.hopping.active
        self.hopping.disable()
        if was_hopping:
            self._beacon_generation += 1
        if minutes is None:
            if self.intent == 'beacon' and self.steps is not None and not self.client.ptt:
                self.client.cancel_frame()
            self.beacon = None
            self._beacon_expires = None
            self._beacon_due = self._beacon_last = None
            self._beacon_now = False
            self.semantic('beacon_removed')
            self._beacon_generation += 1
            self.say('beacon off')
            if was_hopping and self._hop_idle():
                self.monitor()
            return
        now = self.client.clock()
        if self.beacon is None:
            self._beacon_expires = now + BEACON_LIFETIME_S
        self.beacon = minutes
        self._beacon_due = now if self._beacon_last is None else self._beacon_last + minutes * 60
        dial = self.flow.dial if self.flow.state is State.MONITORING and not self._follow_tuned else self.calling_hz
        self.say(f'beacon every {minutes} min on {khz(dial)} kHz, each once it has been '
                 f'clear {BEACON_CLEAR_S} s while monitoring')
        if was_hopping and self._hop_idle():
            self.monitor()

    def _hop_idle(self):
        return (not (self._band_fault or self._closing or self._quitting or self._follow_tuned)
                and self.transmit_refusal is None
                and self.flow.state is State.MONITORING and self.steps is None
                and self.contact is None and self.idle and self.line_state() is not True
                and self.broadcast.selected is None)

    def set_hopping(self, words):
        self.end_broadcast_hold('the hop')
        if not self._hop_idle():
            raise HostError('enable hopping while idle on the calling frequency')
        self.hopping.configure(words)
        self._beacon_generation += 1
        self._beacon_now = False
        self.semantic('beacon_removed')
        if self.beacon is None:
            self._beacon_expires = self.client.clock() + BEACON_LIFETIME_S
        self.beacon = self.hopping.minutes
        self._beacon_due = self.client.clock()
        self.say(f'beacon hopping {"auto" if self.hopping.auto else "rotation"}: '
                 f'{", ".join(str(b) for b in self.hopping.bands)} m, every {self.beacon} min; '
                 'one arrival beacon after a clear channel; /beacon off cancels')
        self.monitor()
        self.hop_status()

    def hop_status(self):
        hop = self.hopping
        state = ('paused: ' + hop.paused if hop.paused else
                 f'next opportunity in {max(0, hop.due - self.client.clock()):.0f} s') if hop.active else 'off'
        self.say(f'Beacon hopping: {state}'
                 + (f'; arrival beacon pending on {hop.pending} m' if hop.pending is not None else ''))

    def _hop_tick(self):
        hop, now = self.hopping, self.client.clock()
        if self._capture_beacon_hold():
            self._clear_since = None
            return False
        if not self._hop_idle():
            if hop.pending is not None or now >= hop.due:
                hop.defer()
            return False
        if hop.paused:
            return False
        if now >= hop.due:
            band, reason = hop.choose()
            self.say((f'{band} m: ' if band is not None else '') + reason)
            if band is None:
                return False
            try:
                # change_band rechecks link/keying after LISTEN OFF as well.
                self.change_band(band, automatic=True)
                if self.flow.band != band:
                    hop.defer()
                    return False
                hop.arrived(band)
                self._clear_since = None
                self._beacon_due = self.client.clock() + hop.cooldown(band)
            except (ValueError, HostError, TimeoutError, OSError) as error:
                hop.paused, hop.pending = 'band transition failed; retry /band, then re-enable hopping', None
                self._band_fault = True
                self.arm(False)
                self._error(error)
                self.say('Beacon hopping paused after band transition failure')
                return False
            return False  # Fresh clear-channel observation after the completed move.
        if hop.pending is None:
            return False
        return self._hop_idle() and not hop.cooldown(self.flow.band)

    def check_change_band(self, band, *, line_state=None):
        line_state = line_state or self.line_state
        if self.band_channel is not None:
            self.band_channel(band)
        elif self.flow._channel is not None and band != self.flow.band:
            raise HostError('activate another saved channel to change its band')
        elif band not in CALLING_HZ:
            raise ValueError(f'/band N: N is one of {", ".join(map(str, CALLING_HZ))}')
        self._check_leaving(line_state)

    def _check_leaving(self, line_state):
        if self.band_hang_up is not None:
            if line_state() is True:
                raise HostError('the transmitter is keyed; /band once it is over')
            return
        if self.client.connected or self.contact is not None:
            raise HostError(f'linked with {self.peer}; /bye first, then /band')
        if self.steps is not None:
            raise HostError(f'{OUTGOING.get(self.intent, "a transmission")} is going out; '
                            '/stop first, then /band')
        if not self.idle or line_state() is True:
            raise HostError('a link is being set up or the transmitter is keyed; /band once it is over')

    def change_band(self, band, *, automatic=False):
        """`/band N`: another band's calling frequency, taken only while nothing is linked or
        going out, with the keying line disarmed while the rig moves. The slot monitor starts
        the band afresh; the heard list keeps each station's band, and a beacon its schedule."""
        self.check_change_band(band)
        if band == self.flow.band and not self._band_fault:
            if not automatic and self.broadcast.selected is not None:
                self._retune(lambda: self.end_broadcast_hold('the band change'), command=f'/band {band}')
            self.say(f'already on {band} m')
            return
        if self.band_hang_up is not None and (self.client.connected or self.contact is not None
                                              or self.steps is not None or not self.idle):
            self._hang_up_for_band()
        def move():
            if not automatic and self.broadcast.selected is not None:
                self.broadcast.selected = self.broadcast.waiting = None
                self.say('broadcast hold ended for the band change')
            self._change_band(band)
        self._retune(move, command=None if automatic else f'/band {band}')

    def _hang_up_for_band(self):
        self.say(f'/band: ending {"the link with " + self.peer if self.client.connected else "what is going out"} first')
        if self.steps is not None:
            self.flow.cancel()
            self.steps.close()
            self.steps = None
        self.band_hang_up()
        for _ in range(64):
            self.tick(0)
            if not (self.client.connected or self.contact is not None or self.steps is not None) and self.idle:
                return
        raise HostError('the link did not end; /band not taken')

    def _change_band(self, band):
        target = self.band_channel(band) if self.band_channel is not None else None
        dial = (target.calling_hz or target.dial_hz) if target is not None else CALLING_HZ[band]
        self.arm(False)
        self._band_fault = True
        self.band_setup = None
        try:
            self.client.set_listening(False)
            self.say(f'{self.flow.band} m to {band} m: {khz(dial)} kHz; nothing keys while the rig moves')
            if not self.idle or self.contact is not None or self.line_state() is True:
                raise HostError('link or keying began while disabling listen; band change cancelled')
            self.band_setup = self.band_tuner(dial)
            self._arrive(band, dial, target)
        except BaseException as error:
            # A dial-only return cannot verify the filters. Keep the transmitter
            # disarmed until an explicit /band retries the complete setup.
            self._band_fault = True
            self.arm(False)
            self.flow.dial, self.flow.state = None, State.CALLING
            if self.hopping.active:
                self.hopping.paused = 'band transition failed; retry /band, then re-enable hopping'
                self.hopping.pending = None
            if self.client.closed and isinstance(error, (HostError, TimeoutError)):
                raise HostError('host connection closed during band setup; exit and restart the session') from error
            raise

    def _arrive(self, band, dial, target):
        """Take up `band` on `dial`, where the rig was just confirmed, and listen there afresh."""
        before = self.flow.band
        self.flow.band, self.client.busy = band, None
        self.flow.tuned(dial)
        self._check_modem_id()
        if target is not None:
            self.flow._channel = replace(target, revision=self.flow.channel_plan.revision + 1)
        self.flow._channel_revision += 1
        self.link.channel = self.flow.channel_plan
        self.client._messages = self.link.profile.parser()
        self.client.messages.clear()
        self.client._held_text.clear()
        self.client.event(Event('band', f'{band} {dial}'))
        self.following, self._shown, self._transcripts, self._clear_since = None, {}, {}, None
        if self.slots is not None:
            self.slots.retune(dial, self.flow.channel_plan)
        self.emit('band', band_m=band, dial_hz=dial, from_band_m=before)
        if self.hopping.active:
            self.hopping.arrived(band)
            self._beacon_due = self.client.clock() + self.hopping.cooldown(band)
        self._band_fault = False
        if dial == self.calling_hz:
            self.monitor()
        else:
            # A late modem joins the shared dial. Only the session leaving a slot returns it.
            self._listen_here()

    def vacate(self):
        """Leave this channel for another stack as `/band` would: hang up where the
        profile hangs up, else refuse a link; send the closing ID owed here, on this
        dial (a profile whose frames name us owes none); then stop listening with the
        line disarmed."""
        self._check_leaving(self.line_state)
        if self.band_hang_up is not None and (self.client.connected or self.contact is not None
                                              or self.steps is not None or not self.idle):
            self._hang_up_for_band()
        if self.owed and self.closing_cwid:
            self.client.finish(self._identify_steps())
            if self.owed:
                raise HostError(f'the ID owed on {khz(self.flow.dial)} kHz did not go out; staying here')
        self.arm(False)
        try:
            self.client.set_listening(False)
        except BaseException:
            # Staying here, so the session keys as it did before.
            self.arm(self._auto_answer)
            raise
        if not self.idle or self.contact is not None or self.line_state() is True:
            # The call that landed meanwhile is taken here, so the move is off.
            self.arm(True)
            raise HostError('a call landed while leaving; move cancelled')

    def park(self, channel_id):
        """Nothing keys from here and nothing is heard until `unpark`."""
        self.transmit_refusal, self.parked = f'parked on {channel_id}', True
        self._beacon_now = False
        self.arm(False)
        self.client.set_listening(False)
        if self.slots is not None:
            self.slots.paused = True

    def unpark(self, channel):
        """Back from `park`, onto `channel`."""
        # The rig was read back on the new dial just now: what already waits in the
        # host's ports arrived before that and was heard on the old one. Decodes still
        # in flight were retired with the receive boundary the retune lease advanced.
        client = self.client
        for _ in range(64):
            if not client.readable(frames=True):
                break
            client.poll(0)
        self.transmit_refusal, self.parked = None, False
        if self.slots is not None:
            self.slots.paused = False
        self._arrive(channel.band, channel.calling_hz or channel.dial_hz,
                     channel if self.flow._channel is not None else None)

    def beacon_text(self):
        """The advanced beacon, when the host has a KISS port and the profile a locator;
        otherwise None and the beacon is the standard `CALL-9` CQFRAME."""
        self.bbs_host.advertise()
        grid = (self.flow.profile.get('LOC') or '').upper()
        if not self.client.advanced_beacon_available or not re.fullmatch(r'[A-R]{2}[0-9]{2}[A-X]{2}', grid):
            return None
        return f'20{status_letter(self.flow.services)}{grid}{base_call(self.client.mycall)}'

    def _beaconing(self, *, once=False, busy_before=None):
        """One attempt; scheduled busy drops retry at the next clear spell.

        A manual attempt the channel held back stays pending. Manual attempts never
        move the repeating schedule; off invalidates an in-flight scheduled
        attempt's permission to update that schedule.
        """
        self.flow.cancelled = False
        if not once:
            self.operator_send = False
        text = None
        held = False
        generation = self._beacon_generation
        band = self.flow.band
        try:
            if not once and self._capture_beacon_hold():
                self._clear_since = None
                return
            if once != 'force' and (self.client.busy or (
                    busy_before is not None and self.client.busy_events != busy_before)):
                held = True
                observed = self.client.busy_observed_at
                observed = self.client.clock() if observed is None else observed
                raise Occupied(f'channel became busy during LISTEN OFF '
                               f'(observed at {observed:.3f} s)')
            if self.hopping.active and not once:
                reason = ('link or operation became active' if not self.idle or self.contact is not None else
                          'transmitter became keyed' if self.line_state() is True else
                          'session is closing' if self._closing or self._quitting else
                          'the rig is not confirmed on this band' if self._band_fault else
                          'band cooldown is active' if self.hopping.cooldown(band) else None)
                if reason:
                    held = True
                    raise Unsupported(f'{reason} after LISTEN OFF (observed at {self.client.clock():.3f} s)')
            call = base_call(self.client.mycall)
            text = self.beacon_text()
            if self.air_protocol == 'vara' and (self.flow._channel or self.on_calling_channel()):
                from .chat_geometry import FORMS, fits
                from .mail_carriers import identified_form
                channel = self.flow.channel_plan
                form = FORMS['vara-500-beacon' if text else 'vara-500-cq']
                if not fits(channel, identified_form(form, self.beacon_identity, call), dial_hz=self.flow.dial):
                    raise Unsupported(f'no VARA beacon fits {channel.id}')
            yield from self.client.send_beacon_steps(text, force=once == 'force')
        except Unsupported as error:
            self._clear_since = None
            if (once and isinstance(error, Occupied) and generation == self._beacon_generation
                    and not (self.flow.cancelled or self._closing or self._quitting)):
                self._beacon_now = once
                self.semantic('beacon_requeued')
                if error.holder:
                    self.wait_for_clear(error)
                else:
                    self.say(f'beacon held: {error}; it goes out after {BEACON_CLEAR_S} s clear, /stop cancels')
                return
            self.semantic('beacon_failed', error=error)
            if getattr(error, 'holder', None):
                self.wait_for_clear(error)
                return
            self.say(f'beacon {"held" if held else "not sent"}: {error}')
            if (not once and generation == self._beacon_generation
                    and not self.client.busy and self.beacon and 'busy' not in str(error)):
                self._beacon_due = self.client.clock() + self.beacon * 60
        else:
            self._busy_dial = None
            self.hopping.last_tx[band] = self.client.clock()
            if not once and self.beacon and generation == self._beacon_generation:
                self._beacon_last = self.client.clock()
            self.semantic('beacon_sent')
            self.emit('beacon', dial_hz=self.flow.dial, bandwidth_hz=self.client.bandwidth,
                      text=text or f'{call}-9')
            keyed = self.client.keying()
            keyed = f' ({keyed[0]}, {keyed[1]:.1f} s)' if keyed is not None else ''
            if not once and self.beacon and generation == self._beacon_generation:
                self._beacon_due = self.client.clock() + self.beacon * 60
                self.say(f'beacon sent{keyed}; next in {self.beacon} min')
            elif once:
                self.say(f'one-shot beacon sent{keyed}')
            if self.hopping.active and not once and generation == self._beacon_generation:
                self.hopping.defer()
        finally:
            self.intent = None
            if not (self._closing or self._quitting):
                listening = self._auto_answer
                self.arm(listening)
                if listening:
                    self.client.listen()

    def _capture_beacon_hold(self):
        health = self.capture_health()
        slow = health is not None and health['sustained_loss']
        if slow and (self.beacon or self.hopping.active):
            if not self._capture_beacons_held:
                self.say('automatic beacons held: sustained capture delivery loss; '
                         + health['text'] + '; /beacon now remains available')
            self._capture_beacons_held = True
        elif not slow:
            if self._capture_beacons_held:
                self._clear_since = None
            self._capture_beacons_held = False
        return slow

    def check_outgoing(self):
        if self.steps is not None:
            raise HostError(f'{self.intent} is in progress; /stop first')
        if self.client.connected:
            raise HostError(f'linked with {self.peer}; /bye first')
        if not self.idle:
            raise HostError('an incoming link is being set up or the transmitter is keyed; '
                            'wait for it to settle')

    def _settle_outgoing(self):
        if self.steps is not None and (self.repeat or self.intent == 'beacon'):
            self.flow.cancel()
            self.client.finish(self.steps)
            self.steps = None
            self.repeat = False

    def _leave(self, how, slot, bw):
        if self.transmit_refusal is not None:
            raise HostError(self.transmit_refusal)
        if self._band_fault:
            raise HostError('the rig is not confirmed on this band; /band N first')
        if self._closing_dial is not None:
            raise HostError('closing identification pending; wait for verified unkey')
        if self.steps is not None and (self.repeat or self.intent == 'beacon'):
            self._settle_outgoing()
        self.check_outgoing()
        if self.hopping.active and how != 'beacon':
            self.hopping.defer()
        self.broadcast.selected = None
        if self.away and how != 'beacon':
            self.set_back()
        self.arm(True)
        self._set_width(bw)
        self.intent, self.slot, self._called, self.repeat = how, slot, False, False

    # -- away and VMail ------------------------------------------------------------

    def set_away(self, text):
        if any(c in text for c in '<>\r\n'):
            raise ValueError('an away message is one line of plain text (CHAT allows no tags in it)')
        self.away, self.new_vmails = text, 0
        self.emit('away', on=True, text=text)
        where = self.vmail_on
        vmail = (f'callers on {where} may leave VMails' if where
                 else 'may leave VMails' if self.link.profile.takes_mail else 'no VMail is offered')
        self.say(f'away: a caller gets <AWAY> and "{text}", {vmail}, and is closed at '
                 f'{AWAY_LINK_S // 60} min from connection; /away turns auto-answer on; /back returns')
        if not self.auto:
            self.set_auto(True)

    def set_back(self):
        self.away = None
        self.emit('away', on=False, new_vmails=self.new_vmails)
        self.say(f'back; {self.new_vmails} new VMail{"" if self.new_vmails == 1 else "s"}')

    def list_vmails(self):
        entries = self.mailbox.entries()
        if not entries:
            self.say('no VMails')
        for n, entry in enumerate(entries, 1):
            who = f"from {entry['from']}" if entry['direction'] == 'in' else f"to {entry['to']}"
            self.say(Said(f"{n:>3}  {entry['utc'][:16]}Z  {who:<14} ", entry['subject']))

    def read_vmail(self, n):
        record = self.mailbox.read(n)
        where = f", {khz(record['dial_hz'])} kHz" if record.get('dial_hz') else ''
        self.say(f"VMail {n} from {record['from']} to {record['to']}, {record['utc'][:19]}Z{where}")
        if record['direction'] == 'in' and record['via'] != record['from']:
            self.say(f"relayed by {record['via']}")
        if record.get('composed_utc'):
            self.say(f"composed: {record['composed_utc']} UTC")
        self.say(Said('subject: ', record['subject']))
        self.say(Said('  ', record['body']))

    def check_compose_vmail(self, subject):
        self.require_service('mail', operator=True, settled=True)
        if not self.client.connected:
            raise HostError('a VMail goes to the linked station; /call or /answer first')
        from .mail_parking import validate_content
        validate_content(subject, '', local=True)
        VMail(subject, '').wire()

    def compose_vmail(self, subject):
        self.check_compose_vmail(subject)
        self.compose = (subject, [])
        self._compose_link = (self.client.link_generation, self.peer,
                              datetime.fromtimestamp(self.parking.store.clock(), timezone.utc)
                              .strftime('%Y-%m-%d %H:%M:%S'), self.contacts)
        self.say(f'VMail to {self.peer}, subject "{subject}": type the body; a line of only . sends it, '
                 '/status and /help preserve it; other /commands drop it')

    def check_send_vmail(self, *, preflight=True):
        from .mail_parking import validate_content
        subject, lines = self.compose
        generation, peer, composed, _ = self._compose_link
        if generation != self.client.link_generation or peer != self.peer:
            raise HostError('VMail draft belongs to an earlier contact; drop it and compose again')
        vmail = VMail(subject, '\r\n'.join(lines))
        validate_content(vmail.subject, vmail.body, local=True)
        self.parking.check_direct(preflight=preflight)
        return vmail, composed

    def send_vmail(self):
        # Legacy sends retain custody before acknowledgement admission can refuse.
        vmail, composed = self.check_send_vmail(preflight=False)
        try:
            self.parking.send_direct(vmail, composed=composed)
        except OSError as error:
            raise HostError(f'VMail could not be queued: {error}') from error
        self.say(f'VMail queued for {self.peer}')

    @property
    def _clamp_said(self):
        return 'no clamp' if self.power_clamp_w is None else f'clamp {self.power_clamp_w:g} W'

    def set_power(self, words):
        """`/power [WATTS]`: show or set the rig's RF power. It is CAT and not the key, so
        it works in any state, but it never moves under a transmission: asked while
        keyed, it is set as soon as the key is up."""
        if self.power is None:
            self.say('power control is not available in this session')
            return
        if not words:
            read = self.power(None)
            self.say(f'power {"unread" if read is None else f"{read:g} W"} ({self._clamp_said})')
            return
        try:
            asked = float(words[0])
        except ValueError:
            asked = None
        if len(words) != 1 or asked is None or not 0 < asked <= 100:
            self.say('usage: /power [WATTS], 0 < WATTS <= 100')
            return
        watts, warning = clamp_power(asked, self.power_clamp_w, '/power')
        if warning:
            self.say(warning)
        if self.client.ptt or self.line_state() is True:
            self._power_owed = (asked, watts)
            self.say(f'transmitting; power goes to {watts:g} W as soon as the key is up')
            return
        self._apply_power(asked, watts)

    def set_services(self, words):
        """`/services [LETTERS]`: show or set the <S:...> letters offered, which every
        protocol's beacon letter and opening carry. B follows the BBS actually running."""
        if words:
            letters = ''.join(words).upper()
            if set(letters) - set('VEABC'):
                self.say('usage: /services [LETTERS] from V (VMail) E (email) A (AI) B (BBS) C (cluster), '
                         'such as /services V E B')
                return
            self.offered = ''.join(c for c in 'VEABC' if c in letters)
            if set(letters) & set('EA'):
                self.say('Warning: no email or AI gateway runs here; a peer that sends through one gets no relay')
        self.bbs_host.advertise()
        offered = self.flow.services
        self.say(f'services {offered or "none"}: beacon letter {status_letter(offered)}, '
                 + (f'<S:{offered}> in the opening' if offered else 'no <S:...> in the opening'))

    def _power_tick(self):
        if self._power_owed is not None and not (self.client.ptt or self.line_state() is True):
            owed, self._power_owed = self._power_owed, None
            self._apply_power(*owed)

    def _apply_power(self, asked, watts):
        try:
            read = self.power(watts)
        except OSError as error:
            self.say(f'power not set: {error}')
            return
        if read is None:
            self.say(f'!! power asked {watts:g} W, RFPOWER did not read back ({self._clamp_said})')
        elif abs(read - watts) > 1:
            self.say(f'!! power asked {watts:g} W, the rig reads {read:g} W ({self._clamp_said})')
        else:
            self.say(f'power set to {read:g} W ({self._clamp_said})')
        self.emit('power', requested_w=asked, set_w=watts, read_w=read, clamp_w=self.power_clamp_w)

    def set_auto(self, on):
        listening = (self.contact is None and self.idle and self.steps is None and not self.parked
                     and not (self._closing or self._quitting or self.broadcast.active))
        if not on:
            # Off holds at once; only the return to the calling frequency may wait for an answer.
            self.auto = False
        if (listening and (self.flow.dial != self.calling_hz or self.broadcast.selected is not None)
                and not self.broadcast.confirm_retune(f'/auto {"on" if on else "off"}')):
            if not on:
                self.arm(False)
                self.client.set_listening(False)
            return
        self.auto = on
        if listening:
            self.monitor()
        else:
            self.say('auto-answer on from the next return to the calling frequency' if on else
                     'auto-answer off; a contact already up goes on')
