# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console games`: contacts in saved sessions where a game was played, printed in order.

Reads the records of chat sessions, monitors and receive watches, and changes nothing. The sender is shown
where the record names one; an overheard frame often does not say which of the two stations sent it.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

from hfmodem.contact import chess_service, chess_wire  # noqa: F401 -- loads the chat packages in their order
from hfmodem.contact import games
from hfmodem.core.contactlog import mark_game
from hfmodem.contact.chess_game import Position

from .operator import data_root

#: A silence this long on a channel ends a contact.
QUIET_S = 240
NAMES = ('events.jsonl', 'digest.jsonl')
SQUARES = re.compile(r'([a-h][1-8])-?([a-h][1-8])=?([qrbn]?)', re.I)
NEW_LINK = re.compile(r'connect request|link up')


@dataclass(frozen=True)
class Row:
    utc: datetime
    channel: str
    text: str
    sender: str = ''
    note: str = ''
    repeat: bool = False


@dataclass
class Contact:
    path: Path
    channel: str
    who: str = ''
    rows: list = field(default_factory=list)

    def messages(self):
        """Each game message with the row it began in. A message may be cut over two rows."""
        text, starts = '', []
        for row in self.rows:
            starts.append(len(text))
            text += row.text
        for message, at, _ in games.located(text):
            yield self.rows[max(i for i, start in enumerate(starts) if start <= at)], message

    def calls(self):
        return self.who or ' and '.join(sorted({r.sender for r in self.rows if r.sender})) or 'calls not heard'


def parser():
    p = argparse.ArgumentParser(prog='console games', description=__doc__.split('\n\n')[0])
    p.add_argument('call', nargs='?', type=str.upper, help='only contacts with this station in them')
    p.add_argument('--text', action='store_true', help='the whole contact, not only its game messages')
    p.add_argument('--in', dest='places', type=Path, action='append', metavar='DIR',
                   help="look here instead of in the station's records; repeatable")
    return p


def places():
    from .monitor import capture_root
    found = [data_root()]
    try:
        found.append(capture_root())
    except (OSError, ValueError):
        pass
    return found


def logs(roots):
    """Every record file under `roots`, a chat session's own before the copy its modem lane keeps."""
    seen = set()
    for root in roots:
        for directory, below, files in os.walk(root):
            for name in NAMES:
                path = Path(directory, name)
                if name in files and path.resolve() not in seen:
                    seen.add(path.resolve())
                    yield path
                    if (Path(directory) / 'console.log').exists() and 'vara' in below:
                        below.remove('vara')


def _when(value):
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def _records(path):
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def contacts(path):
    """The contacts in one record file, each with every line it holds."""
    open_now, found, overheard, peer = {}, [], set(), ''

    def add(row, who='', fresh=False):
        contact = open_now.get(row.channel)
        if contact is None or fresh or contact.rows and (row.utc - contact.rows[-1].utc).total_seconds() > QUIET_S:
            contact = open_now[row.channel] = Contact(path, row.channel)
            found.append(contact)
        contact.who = who or contact.who
        contact.rows.append(row)

    for record in _records(path):
        try:
            kind = record.get('kind')
            if 'events' in record and 'clip' in record:
                for event in record['events']:
                    add(Row(_when(event['utc']), record['lane'], event.get('body') or '', event.get('sender') or ''))
            elif kind == 'game_overheard':
                channel = f'{record["dial_hz"] / 1000:g} kHz'
                if record['first']:
                    overheard.add(str(record.get('slot')))
                for i, frame in enumerate(record['frames']):
                    level = ', '.join(filter(None, (
                        frame['level'] is not None and f'level {frame["level"]}',
                        frame['snr_db'] is not None and f'{frame["snr_db"]:+.0f} dB')))
                    add(Row(_when(frame['utc']), channel, frame['text'], frame['sender'] or '', level, frame['repeat']),
                        ' and '.join(filter(None, (record['caller'], record['called']))),
                        fresh=record['first'] and not i)
            elif kind == 'slot' and record.get('qso') in ('text', 'stage'):
                channel = f'slot {record["slot"]}' if record.get('slot') is not None else 'calling frequency'
                link = record['qso'] == 'stage' and NEW_LINK.match(record['text'])
                if record['qso'] == 'text' or link:
                    text = '' if link else record['text']
                    add(Row(_when(record['utc']), channel, text, record.get('station') or '',
                            record['text'] if link else ''),
                        fresh=bool(link) and any(r.text for r in getattr(open_now.get(channel), 'rows', ())))
            elif kind == 'link':
                peer = record.get('peer') or ''
                if record.get('event') == 'connected':
                    open_now.pop('own contact', None)
            elif kind in ('rx', 'tx') and record.get('text') and record.get('status') in (None, 'queued'):
                add(Row(_when(record['utc']), 'own contact', record['text'], 'us' if kind == 'tx' else peer or 'them'),
                    f'us and {peer}' if peer else '')
            elif 'protocol' in record and record.get('text'):
                add(Row(_when(record.get('wall') or 0), f'{(record.get("rf_hz") or 0) / 1000:.1f} kHz '
                        f'{record["protocol"]} track {record.get("track")}', record['text'],
                        record.get('station') or ''))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    played = [c for c in found if next(c.messages(), None)]
    # A session that kept a contact whole has its lines in the plain transcript too.
    return [c for c in played if not (c.channel.removeprefix('slot ') in overheard
                                      or c.channel == 'calling frequency' and 'None' in overheard)]


def search(roots, call=None):
    found = []
    for path in logs(roots):
        try:
            if b'<P' in path.read_bytes():
                found += contacts(path)
        except OSError as error:
            print(f'{path}: {error}')
    if call:
        found = [c for c in found if call in c.calls().upper().split() or any(call in r.text.upper() for r in c.rows)]
    return sorted(found, key=lambda c: c.rows[0].utc)


# -- what a chess game shows ------------------------------------------------------

def replay(moves):
    """How far the texts can be played from the start of a game, and how they are spelled."""
    position, played, spelled = Position.from_fen(), [], set()
    for text in moves:
        read = chess_wire.read(position, text)
        if read is None:
            break
        spelled.add('from-to squares' if SQUARES.fullmatch(text) else
                    'standard notation' if text == position.san(read) else 'standard notation, spelled another way')
        played.append(position.san(read))
        position = position._push(read)
    return played, sorted(spelled)


def evidence(contact):
    """What a contact shows of the other program's chess messages, one line each."""
    rows = [(row, message) for row, message in contact.messages() if not row.repeat]
    found = [message for _, message in rows]
    moves = [(row, m.value) for row, m in rows if m.tag == 'PM' and m.value]
    invited = next(((row, m.value) for row, m in rows if m.tag == 'P'), None)
    if games.told(found) != 'chess' and not (invited and invited[1] == chess_wire.NUMBER):
        return []
    lines = [f'invitation: game number {invited[1]}' if invited else 'invitation: none heard']
    if moves:
        lines.append('moves as sent: ' + ' '.join(text for _, text in moves[:12]))
        played, spelled = replay([text for _, text in moves])
        lines.append(f'played from the start position, {len(played)} of {len(moves)} are legal in order'
                     + (f': {", ".join(spelled)}' if spelled else
                        '; the contact may begin after the first move'))
        first = moves[0][0].sender
        if not invited or not first or not invited[0].sender:
            lines.append('who had White: not shown')
        elif played:
            lines.append(f'who had White: the station that {"invited" if first == invited[0].sender else "was invited"} '
                         'moved first')
    resumes = [m.raw for m in found if m.tag == 'PU']
    sent = [text for _, text in moves]
    lines.append('resume: ' + (f'{", ".join(resumes)}, with {len(sent)} moves heard in this contact' if resumes
                               else 'none heard'))
    return lines


# -- printing ---------------------------------------------------------------------

def show(contact, whole=False):
    first, last = contact.rows[0].utc, contact.rows[-1].utc
    found = list(contact.messages())
    print(f'{first:%Y-%m-%d %H:%M}-{last:%H:%M}Z  {contact.channel}  {contact.calls()}  '
          f'{games.describe([m for _, m in found])}, {len(found)} game messages')
    print(f'  {contact.path.parent}')
    if whole:
        for row in contact.rows:
            for line in (row.text.replace('\r', '\n').split('\n') if row.text else [f'({row.note})']):
                if line.strip():
                    _line(row, line.strip())
    else:
        for row, message in found:
            _line(row, f'{message.raw}  {message.means}')
    lines = evidence(contact)
    if lines:
        print('  what this shows of chess:')
        for line in lines:
            print(f'    {line}')
    print()


def _line(row, text):
    print(f'  {row.utc:%H:%M:%S}  {row.sender or "?":<9}  {text}{"  (sent again)" if row.repeat else ""}')


def run(argv):
    args = parser().parse_args(argv)
    found = search(args.places or places(), args.call)
    for contact in found:
        show(contact, args.text)
    print(f'{len(found)} contact{"" if len(found) == 1 else "s"} with a game in the saved sessions')
    return 0


# -- while a monitor runs -----------------------------------------------------------

class Listening:
    """Tells the operator once a contact when a monitor hears a game, and marks the recording to be kept."""

    def __init__(self, directory, say):
        self.directory, self.say, self.heard = Path(directory), say, {}

    def __call__(self, d):
        if not d.text:
            return
        key = d.protocol, d.track
        text, at, told = self.heard.get(key, ('', d.t, False))
        if d.t - at > QUIET_S:
            text, told = '', False
        text = (text + d.text)[-200:]
        found = games.read(text)
        if found and not told:
            told = True
            mark_game(self.directory, 'game_overheard', dict(first=True, dial_hz=d.rf_hz))
            self.say(f'a game is being played{f" by {d.station}" if d.station else ""}: {games.describe(found)}. '
                     'console games prints it from the saved session')
        self.heard[key] = text, d.t, told
