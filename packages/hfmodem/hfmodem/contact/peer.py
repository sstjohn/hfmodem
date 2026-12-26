# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What the station at the other end can read and do, and where it was last worked.

A carrier moves bytes and a dialect says what they mean; neither knows the other.
A peer nobody knows is given the least demanding of everything: plain ASCII text
in short lines. What it sends then shows what else it takes, and a `Book` keeps
that for the next contact.
"""
from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path
import re
import time
import unicodedata

from hfmodem.core.spelling import SPELLED
from .chat_channels import atomic_json


@dataclass(frozen=True)
class Dialect:
    name: str
    #: As the operator reads it.
    spoken: str
    line_end: bytes = b'\r\n'
    #: Counted records and tags, as the link's wire profile frames them.
    records: bool = False
    #: Sent before we hang up; a BBS would take it for a command.
    goodbye: str = '{text} de {call}'
    #: The peer waits at a prompt, so an empty line means something to it.
    prompts: bool = False


DIALECTS = {one.name: one for one in (
    Dialect('plain', 'plain text'),
    Dialect('terminal', 'a BBS', b'\r', goodbye='', prompts=True),
    Dialect('chat', 'a chat program', records=True),
)}
#: Known by the mode, not named by the operator. Each frame carries the callsign.
PACKET = Dialect('packet', 'a packet terminal', b'\r', goodbye='{text}')

#: The longest line sent to a peer that has not shown it takes longer ones.
LINE = 72
#: The width of a common terminal.
BOARD_LINE = 80


@dataclass
class Peer:
    call: str = ''
    #: A name in `DIALECTS`, or empty until the peer shows it.
    dialect: str = ''
    charset: str = 'ascii'
    line: int = LINE
    grid: str = ''
    #: Whether it answers channel probes, which says it runs hfmodem.
    probes: bool = False
    #: Whether its openings carried the mark of `core.mark`, which one probe confirms or drops.
    marked: bool = False
    #: The modems its last probe listed, as bits of `choose.MODEMS`.
    modems: int = 0
    #: Where it was worked, newest first: mode, bandwidth_hz, dial_hz and utc.
    ways: list = field(default_factory=list)

    @property
    def speaks(self):
        return PACKET if self.dialect == PACKET.name else DIALECTS[self.dialect or 'plain']

    def fit(self, text):
        """`text` as lines this peer can read, and what the operator should know of it, or ''.

        Letters with no ASCII spelling go as they are to a person, who may read them;
        a BBS gets ASCII until it shows more."""
        text, lost = text.replace('\r\n', '\n'), ''
        if self.charset == 'ascii' and not text.isascii():
            spelled = text.translate(SPELLED)
            bare = ''.join(c for c in unicodedata.normalize('NFKD', spelled) if not unicodedata.combining(c))
            dropped = ''.join(dict.fromkeys(c for c in bare if not c.isascii()))
            if any(c.isalpha() for c in dropped) and not self.speaks.prompts:
                lost = 'sent as typed: some letters may not show there'
            else:
                text = bare.encode('ascii', 'ignore').decode()
                lost = (f'sent without {dropped}: it may not show there' if dropped else
                        'sent without accents' if bare != spelled else '')
        if self.speaks.prompts:
            # The rest of a split line would be a command of its own, or end a title early.
            longest = max(map(len, text.split('\n')))
            if longest > BOARD_LINE:
                lost = f'{lost}; ' * bool(lost) + f'{longest} characters: some BBSes cut a line at {BOARD_LINE}'
            return text.split('\n'), lost
        return [part for line in text.split('\n') for part in wrap(line, self.line)], lost

    def frame(self, text):
        end = self.speaks.line_end
        return b''.join(line.encode('utf-8') + end for line in self.fit(text)[0])


def wrap(line, width):
    """`line` cut at spaces to `width`, or as it is when it fits."""
    parts = []
    while len(line) > width:
        cut = line.rfind(' ', 1, width + 1)
        parts.append(line[:cut if cut > 0 else width])
        line = line[cut + 1 if cut > 0 else width:]
    return [*parts, line]


ESCAPES = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
#: A board names itself in brackets, or leaves the cursor behind a prompt.
BANNER = re.compile(r'\[[^][]*-[^][]*\$\]')
PROMPT = re.compile(r'[\w /:()#.-]*>\s*')


def readable(data):
    """(text, whether it shows that the peer writes UTF-8)."""
    try:
        text = data.decode('utf-8')
        utf8 = not text.isascii()
    except UnicodeDecodeError:
        text, utf8 = data.decode('latin-1'), False
    text = ESCAPES.sub('', text).expandtabs()
    return ''.join(c for c in text if c.isprintable()).rstrip(), utf8


def counted(data, parser, end, ours=False):
    """How far `data` shows a chat program: 0 not at all, 2 for certain; None while it may yet.

    A count alone also opens lines like "6 meters is dead". A record that fills its count
    and holds a tag or the `~#` close is certain. One that only fills it, its line end
    `end` counted in, is 1, and the next like it decides. Another hfmodem (`ours`) ends a line
    it does not count with a CR, so there one without is certain.
    """
    if re.match(rb'[\r\n ]*[0-9]{1,9}(?: |$)', data) is None:
        return 0
    try:
        records = parser.feed(data)
    except ValueError:
        return 0
    if records:
        body = data.lstrip(b'\r\n ').split(b' ', 1)[1]
        if (re.search(rb'<[A-Z][^<>]*>', records[0]) or records[0].endswith(b'~#')
                or body.startswith(records[0] + b'~#')):
            return 2
        if ours and b'\r' not in data:
            return 2
        if end and all(one.endswith(end) for one in records):
            return min(len(records), 2)
    first = re.split(rb'[\r\n]', data.lstrip(b'\r\n '), maxsplit=1)
    return None if len(first) == 1 or not records and b'<' in first[0] else 0


class Book:
    """Every station talked to, by call, in one JSON file."""

    #: Ways kept for each station.
    WAYS = 6

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.stations = {}
        #: The last line from each station, without its SSID, and when it came.
        self._lines = {}
        known = {one.name for one in fields(Peer)}
        try:
            saved = json.loads(self.path.read_text(encoding='utf-8')) if self.path else {}
            for call, row in saved.items():
                peer = Peer(**{**{k: v for k, v in row.items() if k in known}, 'call': call})
                if peer.dialect not in DIALECTS:
                    peer.dialect = ''
                self.stations[call] = peer
        except FileNotFoundError:
            pass
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(f'{self.path}: not a list of stations ({error})') from error

    def get(self, call):
        call = call.upper()
        return self.stations.get(call) or Peer(call)

    def keep(self, peer):
        self.stations[peer.call] = peer
        if self.path is None:
            return
        atomic_json(self.path, {call: {k: v for k, v in asdict(one).items() if k != 'call'}
                                for call, one in sorted(self.stations.items())})

    def heard_line(self, call, text):
        self._lines[call] = text, time.monotonic()

    def last_line(self, call, within_s):
        text, at = self._lines.get(call, (None, 0))
        return text if time.monotonic() - at < within_s else None

    def answers_probes(self, call, modems=0):
        peer = self.get(call)
        if not peer.probes or modems not in (0, peer.modems):
            peer.probes, peer.modems = True, modems or peer.modems
            self.keep(peer)

    def mark(self, call, on=True):
        """An unanswered probe cancels both the mark and any earlier answer."""
        peer = self.get(call)
        if peer.marked != on or not on and (peer.probes or peer.modems):
            peer.marked = on
            if not on:
                peer.probes, peer.modems = False, 0
            self.keep(peer)

    def met(self, peer, **way):
        """`peer` answered, or called, by `way`: mode, bandwidth_hz, dial_hz and utc.

        A way without a utc is one the operator named and nothing has answered on yet.
        """
        same = ('mode', 'dial_hz')
        peer.ways = [way, *(one for one in peer.ways if any(one.get(k) != way.get(k) for k in same))][:self.WAYS]
        self.keep(peer)
