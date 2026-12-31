# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Mail held for other stations: taken from one caller, handed to another.

A proposal names no addressee, so a message is judged when it has arrived and
before it is acknowledged. One this station will not hold stays with its sender:
the session says why and closes, and the MID is deferred from then on without
another transfer. One it will hold is on disk, with its row, before the
acknowledgement goes out.

The room keeps the compressed block and one copy per addressee.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3
import time

from ..core.public_data import data_root
from ..mailroom.address import Box, wl_address
from ..mailroom.doors import Door
from ..mailroom.room import Room
from ..contact.vchat import base_call, canonical_call
from .lzhuf import decompress
from .message import Message
from .session import Packed
from .store import InboxStore, MailRefused

DAY = 86400
#: A MID is remembered this long after its last change, so a sender that missed
#: the acknowledgement is told the message was taken.
REMEMBER_DAYS = 60
TIDY_S = 3600

WAITING = ('held', 'paused')
#: States whose text stays on disk, for delivery or for the operator to release.
KEPT = (*WAITING, 'expired', 'declined')
#: States in which the far end may be told the message is already here.
TAKEN = (*WAITING, 'delivered', 'declined')

#: What can go in a proposal line, and in a file name on any disk.
_MID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
_CONTROLS = 'its headers hold control characters'

_STATES = dict(waiting='held', offered='held', unconfirmed='held', taken='delivered',
               expired='expired', withdrawn='deleted', refused='declined')


def _path(directory):
    directory = Path(directory)
    root = data_root().resolve()
    if directory.parent.name == 'mail' and directory.resolve().is_relative_to(root):
        return root / 'mailroom' / 'room.db'
    return directory / 'room.db'


def mailbox(address):
    """The callsign a message address names, or '' when it is not a radio address."""
    address = re.sub(r'^SMTP:', '', address.strip(), flags=re.I)
    call, at, domain = address.partition('@')
    if at:
        return ''
    try:
        return canonical_call(call)
    except ValueError:
        return ''


def plain(text):
    """Text from a stranger's message, safe on the operator's terminal."""
    return ''.join(c if c.isprintable() else '?' for c in text)


def when(seconds):
    return datetime.fromtimestamp(seconds).astimezone().strftime('%Y-%m-%d %H:%M %Z')


class HeldMail:
    def __init__(self, directory, rules, mycall, *, clock=time.time, opener=None):
        self.directory, self.rules, self.clock = Path(directory), rules, clock
        self.mycall = base_call(mycall)
        #: What the operator has not been told yet.
        self.notices = deque()
        self._writer = ThreadPoolExecutor(1, thread_name_prefix='held-mail')
        self._tries = Counter()
        self._tidied = None
        self.room = opener() if opener else Room.open(_path(directory), clock=clock, mycall=self.mycall)

    @classmethod
    def open(cls, directory, rules, mycall, **options):
        if rules.winlink or (Path(directory) / 'held.db').exists() or _path(directory).is_file():
            store = cls(directory, rules, mycall, **options)
            if rules.winlink or store.listing(_STATES.values()) or store.refusals():
                return store
            store.close()

    def close(self):
        self._writer.shutdown()
        self.room.close()

    def _say(self, text):
        self.notices.append(plain(text))

    # -- rules ------------------------------------------------------------- #
    def _serves(self, call):
        from ..mailroom.address import Box
        return self.rules.serves(Box('wl', call))

    def reaches(self, recipient, caller):
        caller = canonical_call(caller)
        return recipient == caller or self.rules.any_ssid and recipient == base_call(caller)

    def ours(self, message):
        """Whether it goes to the station's own inbox. A message that also names
        others does: the sender keeps their copies, one per station it calls."""
        return not self.rules.winlink or any(
            call and base_call(call) == self.mycall for call in map(mailbox, message.recipients))

    def refusal(self, recipients, csize, date, room):
        """Why a message is not held here, or ''."""
        calls = [mailbox(address) for address in recipients]
        unreachable = [address for address, call in zip(recipients, calls) if not call]
        unserved = [call for call in calls if call and not self._serves(call)]
        if not recipients:
            return 'it names no addressee'
        if unreachable or unserved:
            names = ', '.join(re.sub(r'[^!-~]', '?', name)[:40] for name in (unreachable + unserved)[:3])
            return f'no mail is held here for {names}'
        if csize > self.rules.max_message_kb * 1024:
            return self._too_big(csize)
        try:
            written = datetime.strptime(date, '%Y/%m/%d %H:%M').replace(tzinfo=timezone.utc)
        except ValueError:
            written = None
        if written and self.clock() - written.timestamp() > self.rules.max_age_days * DAY:
            return f'it is dated {date}, over {self.rules.max_age_days} days ago'
        if csize > room:
            return 'there is no room for it now'
        return ''

    def _too_big(self, csize):
        return f'it is {csize} bytes compressed; the limit is {self.rules.max_message_kb * 1024}'

    def _room(self):
        count, used = self.room.held_status()
        from ..mailroom.address import Box
        return self.rules.holding(Box('wl', '')).remaining(count, used)

    def visit(self, caller, inbox):
        return Visit(self, canonical_call(caller), inbox)

    def _read(self, query, otherwise):
        try:
            return query()
        except (OSError, sqlite3.Error) as error:
            self._say(f'held mail: cannot read the store: {error}')
            return otherwise

    def forward(self):
        """The calls to list as ours. A caller offers what is addressed to a listed
        call, so none is listed while there is no room for a full-sized message."""
        if not self.rules.winlink:
            return ()
        if self._read(self._room, 0) < self.rules.max_message_kb * 1024:
            self._say('held mail: no room for more, so callers are not asked for any')
            return ()
        return self.rules.named

    def outbox(self, caller, door=None):
        groups = {}
        with self.room._change():
            for row in self.room.held_rows():
                if (row['state'] in ('waiting','unconfirmed') and row['why']!='paused'
                        and row['expires']>self.clock() and self.reaches(row['target_name'], caller)):
                    groups.setdefault(row['native'], []).append(row)
            ready = []
            for mid, rows in groups.items():
                row = rows[0]
                try:
                    if not _MID.fullmatch(mid):
                        raise ValueError('its ID cannot be sent')
                    blob = row['raw']
                    message = Message.parse(decompress(blob))
                    if message.mid != mid:
                        raise ValueError('wrong MID')
                except ValueError as error:
                    self._say(f'held mail: {mid} cannot be offered: damaged message ({error})')
                    continue
                if door is not None:
                    door._track(self.room._claim(rows))
                ready.append(Packed(mid, row['subject'], blob, int.from_bytes(blob[2:6], 'little'),
                                    tuple(r['target_name'] for r in rows)))
        ordered = []
        for tries, group in groupby(sorted(ready, key=lambda p: self._tries[p.mid]),
                                    key=lambda p: self._tries[p.mid]):
            group = list(group)
            first = tries % len(group)
            ordered += group[first:] + group[:first]
        return ordered

    def defer(self, mid, csize):
        """Why an offered MID is left with its sender, or '' to take it."""
        if not _MID.fullmatch(mid):
            return 'its ID is not letters and digits'
        if not self.rules.winlink:
            return ''
        if csize > self.rules.max_message_kb * 1024:
            return self._too_big(csize)

        def query():
            if any(r['mid']==mid for r in self.listing(('deleted',))):
                return 'it was deleted here'
            row = next((r for r in self.refusals() if r['mid']==mid), None)
            if row and row['reason'] == _CONTROLS:
                return _CONTROLS
            return row and self.refusal(json.loads(row['recipients']), csize, row['date'], self._room())
        return self._read(query, '') or ''

    def take(self, message, blob, brought_by):
        with self.room._change():
            reason = (_CONTROLS if any(re.search(r'[\0-\x08\n-\x1f\x7f]', part) for h in message.headers for part in h)
                      else self.refusal(message.recipients, len(blob), message.get('Date'), self._room()))
            self.room.keep_held(message, blob, brought_by, self.clock()+self.rules.keep_days*DAY, reason)
        if reason:
            self._say(f'held mail: {message.mid} from {message.sender}, brought by {brought_by}, refused: {reason}')
            raise MailRefused(f'{message.mid} not accepted: {reason}')
        self._say(f'held mail: {message.mid} for {", ".join(message.recipients)} from {message.sender}, '
                  f'brought by {brought_by}: {message.subject}')
        return self.room.path

    def poll(self):
        """Tidy the store hourly, off the caller's thread."""
        now = time.monotonic()
        if self._tidied is None or now - self._tidied >= TIDY_S:
            self._tidied = now
            self._writer.submit(self.tidy)

    def tidy(self):
        """Expire what has waited too long, and drop the text nobody can ask for."""
        try:
            expired = self.room.tidy_held(self.clock()-REMEMBER_DAYS*DAY, self.rules.space_mb*1024*1024)
        except (OSError, sqlite3.Error) as error:
            self._say(f'held mail: cannot tidy the store: {error}')
            return
        for row in expired:
            self._say(f'held mail: {row["native"]} for {row["target_name"]} from {row["name"]} expired: '
                      f'nobody collected it since {when(row["arrived"])}; release offers it again')

    def listing(self, states=KEPT):
        result = []
        for row in self.room.held_rows():
            state = 'paused' if row['why']=='paused' else _STATES[row['state']]
            if state in states:
                result.append(dict(mid=row['native'], recipient=row['target_name'], sender=row['name'],
                    subject=row['subject'], csize=row['size'], brought_by=row['via_peer'], taken=row['arrived'],
                    changed=row['changed'], until=row['expires'], collected_by=row['station'], state=state,
                    copy_id=row['copy_id'], kept=bool(row['raw'])))
        return result

    def refusals(self):
        return self.room.refusals()

    def message(self, mid):
        for row in self.room.held_rows():
            if row['native']==mid and row['raw']:
                return Message.parse(decompress(row['raw']))
        raise ValueError(f'No held message {mid}.')

    def change(self, mid, state, recipient=None):
        sources = dict(paused=('held',), held=('paused', 'expired', 'declined'), deleted=KEPT)[state]
        changed = []
        with self.room._change():
            for row in self.listing(sources):
                if row['mid'] != mid or recipient not in (None, row['recipient']):
                    continue
                if state=='held' and not row['kept']:
                    raise ValueError(f'The text of {mid} is no longer here.')
                until = self.clock()+self.rules.keep_days*DAY if state=='held' and row['state']!='paused' else None
                action = dict(held='waiting', paused='paused', deleted='withdrawn')[state]
                if self.room.change_held(row['copy_id'], action, until):
                    changed.append(row['recipient'])
        if state=='deleted':
            self.tidy()
        return changed

    def status(self):
        rows = self.listing((*KEPT,'delivered'))
        states = Counter(row['state'] for row in rows)
        calls = Counter(row['recipient'] for row in rows if row['state']=='held')
        return dict(taking=bool(self.rules.winlink), calls=list(self.rules.named), anyone=self.rules.anyone,
                    waiting=dict(calls), paused=states['paused'], expired=states['expired'],
                    declined=states['declined'], delivered=states['delivered'], refused=len(self.refusals()),
                    used_bytes=self.room.held_status()[1], space_bytes=self.rules.space_mb*1024*1024)

    def status_line(self):
        now = self.status()
        served = ', '.join([*now['calls'], *(['anyone'] if now['anyone'] else [])])
        waiting = sum(now['waiting'].values())
        parts = [f'{waiting} waiting' + (' (' + ', '.join(f'{call} {n}' for call, n in now['waiting'].items()) + ')'
                                         if waiting else '')]
        parts += [f'{now[name]} {name}' for name in ('paused', 'expired', 'declined', 'delivered', 'refused')
                  if now[name]]
        return (f'held mail: {"taking for " + served if now["taking"] else "taking none"}; ' + ', '.join(parts)
                + f'; {now["used_bytes"] / 1024:.0f} of {now["space_bytes"] // 1024} kB used')


class Visit(InboxStore):
    """One caller's session: what it may leave, and what waits for it."""

    def __init__(self, held, caller, inbox):
        super().__init__(room=held.room)
        self.held, self.caller = held, caller
        self.door = Door(held.room, 'wl', Box('wl', held.mycall), caller)
        self.forward = held.forward()
        self.outbox = held._read(lambda: held.outbox(caller, self.door), [])
        self._tried = set()

    def defer(self, mid, csize):
        return self.held.defer(mid, csize)

    def _write(self, message, blob):
        if (self.held.ours(message) or self.room.mail.carry and message.recipients
                and all(wl_address(a).net == 'email' for a in message.recipients)):
            return super()._write(message, blob)
        return self.held.take(message, blob, self.caller)

    def settle(self, session):
        session.confirm()
        for offer in session.proposals:
            if not offer.packed or not offer.packed.recipients:
                continue
            if offer.mid not in self._tried:
                self._tried.add(offer.mid)
                self.held._tries[offer.mid] += 1
            if offer.mid not in self.door.claims:
                continue
            outcome = ('taken' if offer.confirmed else 'duplicate' if offer.status=='duplicate'
                       else 'refused' if offer.status=='rejected' else '')
            if outcome:
                for item in self.door.claims[offer.mid].copy():
                    self.door.took(item, outcome, bytes=offer.csize if offer.confirmed else 0)
                what = 'was refused by' if outcome=='refused' else 'delivered to'
                names = ', '.join(offer.packed.recipients)
                self.held._say(f'held mail: {offer.mid} for {names} {what} {self.caller}')

    def finish(self, session):
        self.settle(session)
        super().finish(session)
