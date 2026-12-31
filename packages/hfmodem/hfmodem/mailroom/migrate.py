# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Read old mail in place. A failed source stays eligible on the next open."""
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time

from ..core.ownerlock import OwnerLock, OwnershipError
from ..radiopost import signing
from ..radiopost.message import open_air
from ..winlink.lzhuf import MAX_MESSAGE, decompress
from ..winlink.message import Message
from .address import Box, chat_box, wl_address
from .room import Draft, winlink

_ERRORS = (OSError, ValueError, sqlite3.Error, KeyError, TypeError, OverflowError, IndexError)


def import_lock(path):
    lock = Path(str(path) + '.import.lock')
    start = time.monotonic()
    announced = False
    while True:
        try:
            return OwnerLock(lock)
        except OwnershipError:
            elapsed = time.monotonic() - start
            if elapsed >= 180:
                raise TimeoutError('Mail import is still running. Try again later.') from None
            if elapsed >= .25 and not announced:
                print('Waiting for mail import to finish.', file=sys.stderr, flush=True)
                announced = True
            time.sleep(.05)


def timestamp(value):
    if not value:
        return 0
    try:
        date = datetime.fromisoformat(value.replace('/', '-'))
        return int((date if date.tzinfo else date.replace(tzinfo=timezone.utc)).timestamp())
    except (ValueError, OverflowError, OSError):
        return 0


@contextmanager
def snapshot(path):
    # SQLite can write a shared-memory file even on a read-only WAL connection.
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory) / path.name
        for suffix in ('', '-wal', '-journal'):
            source = Path(str(path) + suffix)
            if not suffix or source.exists():
                shutil.copyfile(source, str(local) + suffix)
        with closing(sqlite3.connect(local)) as db:
            db.row_factory = sqlite3.Row
            yield db


def _post(room, path):
    with snapshot(path) as old:
        for table in ('account', 'contact', 'office_key', 'revoked', 'session', 'piece', 'heard', 'deferred'):
            if not old.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            for row in old.execute(f'SELECT * FROM {table}'):
                marks = ','.join('?' for _ in row)
                room._db.execute(f"INSERT INTO {table}({','.join(row.keys())}) VALUES({marks})", tuple(row))
        for row in old.execute('SELECT * FROM outgoing ORDER BY serial'):
            msg = open_air(row['air'])
            draft = room._rp(msg, row['air'])
            for recipient in old.execute("""SELECT r.*,s.peer FROM recipient r LEFT JOIN session s
                    ON r.session=s.id WHERE r.id=?""", (row['id'],)):
                box = room.rp_box(recipient['address'])
                cc = box in draft.cc
                room._file(replace(draft, to=() if cc else (box,), cc=(box,) if cc else ()), 'migrated',
                           state='taken' if recipient['delivered'] is not None else 'waiting',
                           arrived=msg.date, changed=recipient['delivered'], station=recipient['peer'] or '')
        for row in old.execute('SELECT * FROM incoming ORDER BY received'):
            draft = room._rp(open_air(row['air']), row['air'], incoming=True, session=row['session'])
            room._file(draft, 'migrated', session=row['session'], incoming=True, arrived=row['received'],
                       state='read' if row['read'] is not None else 'unread', changed=row['read'])
        source = path.with_suffix('.private') / 'signing.key'
        if signing.personal_key(source) and not room.signing_path.exists():
            room.signing_path.parent.mkdir(mode=0o700, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=room.signing_path.parent, delete_on_close=False) as out:
                out.write(source.read_bytes())
                out.flush()
                os.fsync(out.fileno())
                out.close()
                os.link(out.name, room.signing_path)


def _inbox(room, root, extra, attempt, outbox):
    from ..winlink.store import _mid
    read = root / 'winlink' / 'read.json'
    seen = {}
    if read.exists():
        with attempt(read):
            seen.update(json.loads(read.read_text(encoding='utf-8')))
    for directory in sorted(set(root.rglob('mail')) | set(extra)):
        if not directory.is_dir() or directory.resolve() == outbox:
            continue
        for path in sorted(directory.glob('*.b2f')):
            with attempt(path):
                message = Message.parse(path.read_bytes())
                draft = winlink(message)
                box = Box('wl', room.mycall) if room.mycall else draft.to[0]
                with room._change():
                    for other in (*draft.to, *draft.cc):
                        if other != box:
                            room._remember(other, 'mail')
                    room._file(replace(draft, to=(box,), cc=()), 'migrated', incoming=True,
                               arrived=int(path.stat().st_mtime), state='read' if message.mid in seen else 'unread')
        for path in sorted(directory.glob('*.partial*')):
            if not path.name.endswith(('.partial', '.partial.lzh')):
                continue
            with attempt(path):
                with path.open('rb') as stream:
                    data = stream.read(MAX_MESSAGE + 1)
                if not 0 < len(data) <= MAX_MESSAGE:
                    continue
                native = _mid(path.name.removesuffix('.lzh').removesuffix('.partial'))
                resumes = path.with_name(path.name.removesuffix('.lzh') + '.resumes')
                count = int(resumes.read_text()) if resumes.exists() else 0
                room.keep_partial('', native, data, fruitless=count)


def track_file(room, ident, path, data):
    room._db.execute('INSERT OR REPLACE INTO outbox_file VALUES(?,?,?)',
                     (ident, str(path), hashlib.sha256(data).digest()))


def _refresh(room, ident, path, message, data):
    db = room._db
    source = db.execute('SELECT path,digest FROM outbox_file WHERE message=?', (ident,)).fetchone()
    if not source:
        return
    if source['path'] != str(path):
        if Path(source['path']).exists():
            return
    elif source['digest'] == hashlib.sha256(data).digest():
        return
    copies = room._rows('SELECT * FROM copy WHERE message=?', ident)
    if not all(c['box'] == 'out' and c['state'] in ('waiting', 'unconfirmed') for c in copies):
        return
    draft = winlink(message)
    if not draft.to or set((*draft.to, *draft.cc)) != {Box(c['net'], c['name'], c['office']) for c in copies}:
        raise ValueError('Recipients changed. Withdraw the old copies and queue a new message.')
    db.execute("""UPDATE message SET raw=?,size=?,net=?,name=?,office=?,subject=?,date=?,files=? WHERE id=?""",
               (draft.raw, len(draft.raw), *draft.sender, draft.subject, draft.date, draft.files, ident))
    track_file(room, ident, path, data)


def _outbox(room, directory, history, attempt, initial):
    if initial:
        for path in sorted((directory / 'sent').glob('*.b2f')):
            with attempt(path):
                draft = winlink(Message.parse(path.read_bytes()))
                room._file(draft, 'migrated', state='taken', arrived=int(path.stat().st_mtime))
    paths = sorted(directory.glob('*.b2f'))
    calls = history(paths) if history and initial and paths else {}
    for path in paths:
        with attempt(path):
            data = path.read_bytes()
            message = Message.parse(data)
            room.drops[path] = data
            if prior := room._rows("SELECT id FROM message WHERE form='wl' AND native=?", message.mid):
                _refresh(room, prior[0][0], path, message, data)
                continue
            draft = winlink(message)
            if not draft.to:
                raise ValueError('Missing Winlink recipient.')
            state = path.with_suffix('.p2p.json')
            accepted = set()
            if state.exists():
                saved = json.loads(state.read_text(encoding='utf-8'))
                if saved['sha256'] == hashlib.sha256(data).hexdigest():
                    accepted.update(saved['accepted'])
            for box in (*draft.to, *draft.cc):
                fate = 'taken' if box.net == 'wl' and box.name in accepted else 'waiting'
                for call in calls.get(message.mid, ()):
                    if call.get('direct') and (box.net != 'wl' or call['call'] != box.name):
                        continue
                    if call['fate'] in ('sent', 'held'):
                        fate = 'taken'
                    elif call['fate'] in ('unconfirmed', 'unknown') and fate != 'taken':
                        fate = 'unconfirmed'
                cc = box in draft.cc
                filed = room._file(replace(draft, to=() if cc else (box,), cc=(box,) if cc else ()),
                                   'migrated', state=fate, arrived=int(path.stat().st_mtime))
            track_file(room, filed.id, path, data)

    for ident, name in room._rows("""SELECT DISTINCT f.message,f.path FROM outbox_file f
            JOIN copy c ON c.message=f.message WHERE c.state IN ('waiting','unconfirmed')"""):
        path = Path(name)
        if path.parent != directory or path in room.drops:
            continue
        with attempt(path):
            try:
                path.stat()
            except FileNotFoundError:
                if directory.is_dir() and not (directory / 'sent' / path.name).exists():
                    room._db.execute("""UPDATE copy SET state='withdrawn',changed=? WHERE message=?
                        AND box='out' AND state IN ('waiting','unconfirmed')""", (room._now(), ident))


def _held(room, path, attempt):
    states = dict(held='waiting', paused='waiting', delivered='taken', expired='expired',
                  declined='refused', deleted='withdrawn')
    with snapshot(path) as old:
        for row in old.execute('SELECT * FROM mail'):
            block = path.parent / row['file']
            with attempt(block):
                if row['file']:
                    data = block.read_bytes()
                    if hashlib.sha256(data).hexdigest() != row['sha256']:
                        raise ValueError('Damaged held mail.')
                    draft = winlink(Message.parse(decompress(data)), data)
                else:
                    draft = Draft('wl', row['mid'], b'', wl_address(row['sender']), 'callsign',
                                  row['subject'], timestamp(row['date']), ())
                for copy in old.execute('SELECT * FROM copy WHERE mid=?', (row['mid'],)):
                    room._file(replace(draft, to=(Box('wl', copy['recipient']),), cc=()), 'migrated',
                               row['brought_by'], state=states[copy['state']], route='hold',
                               why='paused' if copy['state']=='paused' else '', arrived=int(row['taken']),
                               changed=int(copy['changed']), expires=int(copy['until']), station=copy['collected_by'])
        for row in old.execute('SELECT * FROM refused'):
            room._db.execute("INSERT OR IGNORE INTO seen VALUES('wl',?,'refused',?,?,?)",
                             (row['mid'], row['reason'], json.dumps(dict(row)), int(row['at'])+60*86400))


def _chat(room, path):
    from ..contact.mail_parking import validate_snapshot
    stat = path.stat()
    stamp = f'{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}'
    if room._rows('SELECT 1 FROM chat_import WHERE path=? AND stamp=?', str(path), stamp):
        return
    raw = path.read_bytes()
    data = json.loads(raw)
    db = room._db
    if path.name == 'relay-notices.json':
        if not isinstance(data, list) or any(
                not isinstance(row, dict) or
                not all(isinstance(row.get(k), str) for k in ('source', 'destination', 'utc')) or
                type(row.get('dial_hz')) is not int or type(row.get('urgent', False)) is not bool or
                type(row.get('received', 0)) is not int for row in data):
            raise ValueError('invalid relay notices')
        for row in data:
            db.execute("""INSERT INTO chat_notice VALUES(?,?,?) ON CONFLICT(source,destination)
                        DO UPDATE SET data=excluded.data
                        WHERE json_extract(excluded.data,'$.utc') > json_extract(data,'$.utc')""",
                       (row['source'], row['destination'], json.dumps(row)))
    elif path.name == 'parked-mail.json':
        validate_snapshot(data)
        if not room._get('chat settings'):
            room._set('chat settings', json.dumps(data['settings']))
        for key, notice in data['cooldowns'].items():
            old = json.loads(room._get('chat cooldown ' + key) or '{}')
            if not old or old['next_eligible'] < notice['next_eligible']:
                room._set('chat cooldown ' + key, json.dumps(notice))
        for row in data['records']:
            native = f"{path}:{row['id']}"
            when = row.get('composed_utc') or row['received_utc']
            draft = Draft('chat', native, json.dumps(row, ensure_ascii=False).encode(),
                          chat_box(row['from']), 'callsign', row['subject'], timestamp(when),
                          (chat_box(row['to']),))
            state = dict(queued='waiting', in_flight='unconfirmed', uncertain='unconfirmed',
                         expired='expired', delivered='taken', cancelled='withdrawn')[row['state']]
            if row['cancel_requested'] and state != 'taken':
                state = 'withdrawn'
            result = room._file(draft, 'migrated', row['via'], route='hold', state=state,
                                expires=row['expires_unix'], arrived=row['received_unix'])
            if result.duplicate:
                # A previous import may have caught an old client between sending and SMR.
                changed = db.execute("""UPDATE copy SET state=?,expires=? WHERE message=? AND box='out'
                    AND state IN ('waiting','unconfirmed') AND NOT EXISTS
                    (SELECT 1 FROM attempt WHERE copy=copy.id)""", (state, row['expires_unix'], result.id))
                if changed.rowcount:
                    db.execute('UPDATE message SET raw=?,size=?,arrived=? WHERE id=?',
                               (draft.raw, len(draft.raw), row['received_unix'], result.id))
            if row['cancel_requested']:
                db.execute('INSERT OR IGNORE INTO chat_cancel SELECT id FROM copy WHERE message=?', (result.id,))
    else:
        if data['direction'] not in ('in', 'out') or not isinstance(data['body'], str):
            raise ValueError('invalid mailbox record')
        incoming = data['direction'] == 'in'
        native = data.get('id') or path.stem
        data.setdefault('id', native)
        data.setdefault('via', data['from'] if incoming else data['to'])
        draft = Draft('chat', native, json.dumps(data).encode(), chat_box(data['from']),
                      'callsign', data['subject'], timestamp(data['utc']), (chat_box(data['to']),))
        room._file(draft, 'migrated', data['via'], incoming=incoming,
                   state='unread' if incoming else 'taken', arrived=timestamp(data['utc']))
    db.execute('INSERT OR REPLACE INTO chat_import VALUES(?,?)', (str(path), stamp))


def _chat_paths(directory):
    paths = {p.stem:p for p in sorted(directory.glob('*.json'))}
    index = directory / 'index.jsonl'
    if index.exists():
        for line in index.read_bytes().splitlines():
            try:
                name = json.loads(line)['id']
            except (ValueError, KeyError, TypeError):
                continue
            if isinstance(name, str) and name in paths:
                yield paths.pop(name)
    yield from paths.values()


def board_mail(room, path):
    key = f'board import {path}'
    with room._change():
        if room._get(key) is None:
            _board(room, path)
            room._set(key, str(room._now()))


def _board(room, path):
    with snapshot(path) as old:
        parents = {}
        for row in old.execute("""SELECT m.*,p.callsign,r.message_id AS seen FROM messages m
                JOIN players p ON p.id=m.owner_id LEFT JOIN operator_message_reads r ON r.message_id=m.id
                WHERE scope='sysop' ORDER BY m.id"""):
            incoming = row['author_id'] is not None
            if not incoming and 'hidden' in row.keys() and row['hidden']:
                continue
            sender, to = Box('bbs', row['callsign']), Box('bbs', room.mycall or 'SYSOP')
            if not incoming:
                sender, to = to, sender
            native = f"{path}:{row['id']}"
            draft = Draft('text', native, row['body'].encode(), sender, 'callsign' if incoming else 'operator',
                          row['subject'], timestamp(row['created_at']), (to,), answers=parents.get(row['parent_id']))
            parents[row['id']] = room._file(draft, 'migrated', incoming=incoming,
                state=('read' if row['seen'] else 'unread') if incoming else 'waiting', route='hold').id


def migrate(room, outbox, history, extra, vmail):
    root = room.path.parent.parent if room.path.parent.name == 'mailroom' else room.path.parent
    directory = Path(outbox).resolve() if outbox else None

    @contextmanager
    def attempt(path):
        try:
            yield
        except _ERRORS as exc:
            note = f'Cannot import {path}: {exc}'
            room.notes.append(note)
            print(note, file=sys.stderr)

    def source(name, path, load):
        transaction = nullcontext(room._db) if name == 'Winlink' else room._change()
        with attempt(path), transaction as db:
            key = 'migrated ' + name
            first = room._get(key) is None
            if not first and name not in ('outbox', 'VMail'):
                return
            before = db.total_changes
            notes = len(room.notes)
            load(first)
            if len(room.notes) == notes and first:
                count = db.total_changes - before
                room._set(key, json.dumps([room._now(), count]))
                if count:
                    room.imports.append(f'Mailroom imported {name} ({count} rows).')

    post = root / 'radiopost' / 'station.db'
    if post.exists():
        source('RadioPost', post, lambda first: _post(room, post))
    source('Winlink', root, lambda first: _inbox(room, root, extra, attempt, directory))
    if directory and directory.exists():
        source('outbox', directory, lambda first: _outbox(room, directory, history, attempt, first))

    def held(first):
        for path in root.rglob('held.db'):
            with attempt(path):
                _held(room, path, attempt)

    def chat(first):
        saved = room._get('chat folders')
        folders = set(map(Path, json.loads(saved))) if saved else {
            Path(path).parent for path, in room._rows('SELECT path FROM chat_import')}
        if first:
            folders.update(root.rglob('vmail'))
        if vmail:
            folders.add(vmail)
        folders.update((root / 'vmail', root / 'working' / 'vara-chat' / 'vmail'))
        if root.name == 'vmail' or any((root / name).exists() for name in
                                        ('parked-mail.json', 'relay-notices.json', 'index.jsonl')):
            folders.add(root)
        names = json.dumps(sorted(map(str, folders)))
        if names != saved:
            room._set('chat folders', names)
        for folder in sorted(folders):
            with attempt(folder):
                for path in _chat_paths(folder):
                    with attempt(path):
                        _chat(room, path)

    def board(first):
        for path in root.rglob('players.sqlite'):
            with attempt(path):
                board_mail(room, path)

    source('held mail', root, held)
    source('VMail', root, chat)
    source('board mail', root, board)
    if not room.notes and not room._get('migrated'):
        counts = {name.removeprefix('migrated '): json.loads(value)[1] for name, value in
                  room._rows("SELECT name,value FROM account WHERE name LIKE 'migrated %'")}
        room._set('migrated', json.dumps([1, room._now(), counts]))
