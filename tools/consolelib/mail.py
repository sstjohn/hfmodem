# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline Winlink inbox, editor/outbox and shared flight mail options.

New modes provide a Mode profile/peers source and a MailClient link using
winlink.receive's CLI seam; they need no receive-selection or mailbox code.
Delivery-test messages retain the flight metadata used by the logbook.
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

from hfmodem.core.session_transcript import one_line
from hfmodem.winlink.message import Attachment, Message, compose, new_mid

#: What `--send` is given to ask for a delivery test rather than a named file.
DELIVERY = 'delivery'
LONG = 'long'
NOISE = 'noise'
#: What an arm composes for itself, under a new message ID.
COMPOSED = (DELIVERY, LONG, NOISE)
OUTBOX = 'outbox'
START_MAIL = 'Set station.mycall for Winlink or run hfmodem rp apply --help for RadioPost.'
AGAIN = 'again'
GUIDED = ContextVar('guided_mail', default=False)
FINISHED = ('sent', 'held', 'refused')

FILENAME = 'delivery.b2f'
NOISE_DEFAULT = 4 << 10
NOISE_MAX = 64 << 10


def subject(mode_name, gateway, now, sender, kind=DELIVERY):
    """Mode, gateway and the minute it was built, short enough to read in a list."""
    label = {LONG: 'long test', NOISE: 'noise test'}.get(kind, 'test')
    return (f'{sender} {mode_name.upper()} {label} via {gateway} '
            f'{now.strftime("%Y-%m-%d %H%Mz")}')


def body(mode_name, gateway, now, mid, metadata=None):
    """Session details frozen in the record, so writing needs no live lookup."""
    content = (f'{mode_name.upper()} delivery test via {gateway}, '
            f'{now.strftime("%Y-%m-%d %H%Mz")}.\n'
            f'mid {mid}\n')
    if metadata:
        content += (f"Channel frequency: {metadata['centre_hz']} Hz\n"
                    f"Dial frequency: {metadata['dial_hz']} Hz USB\n")
        argv = metadata.get('console_argv')
        content += 'Console command: ' + (shlex.join(['tools/console', *argv])
                                        if argv else 'unavailable') + '\n'
        git = metadata['git']
        content += f"Git revision: {git['head']} (dirty: {git['dirty']})\n"
        content += ('Runtime source SHA-256: '
                    + metadata['source'].get('working_tree_sha256', 'unknown') + '\n')
    return content


def noise_size(named):
    """`noise` or `noise:SIZE`: SIZE in bytes, or KiB with a k suffix."""
    spec = named.partition(':')[2] or f'{NOISE_DEFAULT >> 10}k'
    match = re.fullmatch(r'(\d+)([kK]?)', spec)
    size = int(match[1]) << (10 if match[2] else 0) if match else 0
    if not 0 < size <= NOISE_MAX:
        raise ValueError(f'--send noise:SIZE takes 1 to {NOISE_MAX} bytes '
                         f'({NOISE_MAX >> 10}k); got {spec!r}.')
    return size


def noise_attachment(noise):
    """Incompressible bytes expanded from a recorded secret seed, so `write` rebuilds them."""
    data = hashlib.shake_256(bytes.fromhex(noise['seed'])).digest(noise['bytes'])
    digest = hashlib.sha256(data).hexdigest()
    return Attachment(f"noise-{noise['bytes']}-{digest[:8]}.bin", data), digest


def render(mode_name, gateway, now, mid, profile=None, metadata=None, *, sender=None, recipient=None,
           kind=DELIVERY, noise=None):
    """The message itself, rebuilt entirely from its recorded fields."""
    if sender is None or recipient is None:
        from .operator import delivery_identity
        sender, recipient = delivery_identity()
    title = subject(mode_name, gateway, now, sender, kind)
    content = body(mode_name, gateway, now, mid, metadata)
    if profile:
        level = profile.get('requested_level')
        label = f"BW{profile['bw_hz']}" + (f' L{level}' if level is not None else '')
        title += f' {label}'
        content += f'{label} requested.\n'
    if kind == LONG:
        from .long_message import PROSE
        content += '\n' + PROSE
    attachments = []
    if kind == NOISE:
        attachment, digest = noise_attachment(noise)
        attachments.append(attachment)
        content += f'Attachment: {attachment.name}, {noise["bytes"]} bytes, sha256 {digest}\n'
    content += '\nhttps://hfmodem.ssj.lol\n'
    # Keep a closing-level test's final block short despite changing the MID,
    # gateway and date. The B2F compression means rendered size is insufficient.
    for padding in range(200):
        message = compose(sender, recipient, title,
                          content + ' ' * (32 * padding),
                          attachments=attachments, mid=mid, date=now)
        if not profile or profile.get('requested_level') != 3:
            return message
        from hfmodem.winlink.session import B2FSession, _Outbound
        wire = bytearray()
        B2FSession(sender)._send_body(_Outbound(message), 0, wire)
        block = 43 if profile['bw_hz'] == 500 else 89
        if 0 < len(wire) % block <= (34 if block == 43 else 47):
            return message
    raise ValueError('No closing-level message geometry found.')


def delivery_message(mode_name, peer, directory, now, mid=None, profile=None, metadata=None, *,
                     station=None, sender=None, kind=DELIVERY, noise_bytes=None):
    """This arm's own delivery test: the whole message, as a record of itself.

    Composed here and written by `write` when the arm flies. A campaign previews
    by planning every candidate on the list, and none of those is an arm.
    """
    from .operator import delivery_identity
    configured_sender, recipient = delivery_identity(station=station)
    sender = configured_sender if sender is None else sender
    noise = (dict(seed=secrets.token_hex(32), bytes=noise_bytes or NOISE_DEFAULT)
             if kind == NOISE else None)
    message = render(mode_name, peer['call'], now, mid or new_mid(), profile, metadata,
                     sender=sender, recipient=recipient, kind=kind, noise=noise)
    data = message.render()
    record = dict(mid=message.mid, sender=sender, recipient=recipient, to=message.get('To'), subject=message.subject,
                gateway=peer['call'], mode=mode_name, profile=profile, metadata=metadata,
                path=str(Path(directory) / {LONG: 'long.b2f', NOISE: 'noise.b2f'}.get(kind, FILENAME)),
                composed_utc=now.isoformat(), rendered_bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest())
    if kind != DELIVERY:
        record['kind'] = kind
    if noise:
        attachment = message.attachments[0]
        record['noise'] = dict(noise, name=attachment.name,
                               sha256=hashlib.sha256(attachment.data).hexdigest())
    return record


def write(delivery):
    """The message on disk, rebuilt from the record that names it.

    The record is what a mailbox checks an arriving message against, so the
    rebuild is proved here rather than promised: a body the record cannot
    reproduce is not evidence about anything.
    """
    data = rebuild(delivery).render()
    if hashlib.sha256(data).hexdigest() != delivery['sha256']:
        raise ValueError('The delivery message does not rebuild from its own record.')
    Path(delivery['path']).write_bytes(data)


def rebuild(delivery):
    return render(delivery['mode'], delivery['gateway'],
                  datetime.fromisoformat(delivery['composed_utc']),
                  delivery['mid'], delivery.get('profile'), delivery.get('metadata'),
                  sender=delivery.get('sender'), recipient=delivery.get('recipient'),
                  kind=delivery.get('kind', DELIVERY), noise=delivery.get('noise'))


def offer_again(delivery):
    """The file of a test message that may have gone, as it was: the same ID and the same bytes."""
    path = Path(delivery['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != delivery['sha256']:
        path.parent.mkdir(parents=True, exist_ok=True)
        write(delivery)
    return path


def outbound(mode_name, peer, named, directory, now, profile=None, metadata=None, station=None,
             sender=None, retry=None):
    """What this arm sends, and the record of it: (path, delivery) and either may be None.

    `outbox` returns all queued paths, oldest first. `again` returns the unfinished
    paths from one call, or the original path and record for a test message.
    """
    if not named:
        return None, None
    if named == AGAIN or retry:
        retry = retry or unfinished()
        if isinstance(named, list):
            retry = dict(retry, rows=[row for row in retry['rows'] if Path(row['path']) in named])
        paths = retry_paths(retry, peer['call'])
        return (paths[0], retry['delivery']) if retry['delivery'] else (paths, None)
    if isinstance(named, list):
        return named, None
    kind = NOISE if named.partition(':')[0] == NOISE else named
    if kind in COMPOSED:
        delivery = delivery_message(mode_name, peer, directory, now, profile=profile,
                                    metadata=metadata, station=station, sender=sender, kind=kind,
                                    noise_bytes=noise_size(named) if kind == NOISE else None)
        return Path(delivery['path']), delivery
    if named == OUTBOX:
        paths = queued(station)
        if not paths:
            raise ValueError(f'No queued messages in {outbox_directory(station)}.')
        return paths, None
    path = Path(named).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'No message to send at {path}.')
    return path, None


def outbox_directory(station=None):
    from hfmodem.core import config
    from .operator import station_file
    path = Path(station or station_file()).expanduser().resolve()
    named = config.load(path).station.mail_dir if path.is_file() else ''
    directory = Path(named).expanduser() if named else Path.home() / 'radio' / 'outbox'
    return (directory if directory.is_absolute() else path.parent / directory).resolve()


def queued(station=None, *, snapshots=None, peer=None):
    from hfmodem.mailroom.address import Box
    from hfmodem.winlink import decompress
    from hfmodem.winlink.store import file_stem, write_durably
    directory = outbox_directory(station)
    with closing(room(station)) as store:
        if snapshots is not None:
            snapshots.update(store.drops)
        rows = (store._available('wl', Box('wl', peer.upper()), held=False) if peer
                else store.outbox(open_only=True))
        waiting = {r['native']: r for r in rows
                   if r['form']=='wl' and r['route']!='hold' and r['state']!='offered'}
        paths = []
        for path in sorted(directory.glob('*.b2f')):
            if not path.is_file():
                continue
            try:
                data = store.drops[path] if path in store.drops else path.read_bytes()
                mid = Message.parse(data).mid
            except (OSError, ValueError):
                if not peer:
                    paths.append(path)
                continue
            if mid in waiting and Message.parse(data).render() == decompress(waiting[mid]['raw']):
                paths.append(path)
                del waiting[mid]
        sources = {ident for ident, in store._rows('SELECT message FROM outbox_file')}
        for mid, row in waiting.items():
            if row['id'] in sources:
                continue
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', mid):
                raise ValueError(f'Invalid Winlink MID {mid!r}.')
            path = store.path.parent / 'outbox' / f'{file_stem(mid)}.b2f'
            data = decompress(row['raw'])
            if not path.exists() or path.read_bytes() != data:
                write_durably(path, data)
            paths.append(path)
        return sorted(paths, key=lambda p: (p.stat().st_mtime_ns, p.name))


def left_behind():
    """Messages in the folder `hfmodem wl mail --to` once used, which is not the outbox."""
    from . import operator
    directory = operator.data_root() / 'outbox'
    return [] if directory.resolve() == outbox_directory() else sorted(directory.glob('*.b2f'))


def send_paths(send):
    return send if isinstance(send, list) else [send] if send else []


def send_flags(send):
    return [word for path in send_paths(send) for word in ('--mail-send', str(path))]


def queue_records(send, station=None, *, named=None):
    """Freeze the identity and bytes of queued mail, including a named queue file."""
    from .operator import data_root
    directories = (outbox_directory(station), data_root() / 'mailroom' / 'outbox')
    records = []
    for path in send_paths(send):
        path = Path(path).resolve()
        if path.parent in directories and path.suffix == '.b2f':
            data = path.read_bytes()
            records.append(_queue_record(path, data, Message.parse(data)))
        elif named is not None:
            try:
                data = path.read_bytes()
                named.append(_queue_record(path, data, Message.parse(data)))
            except (OSError, ValueError):
                # The launcher also accepts plain text with its own addressing flags.
                pass
    return records


def _queue_record(path, data, message):
    if not message.mid or not message.get_all('To'):
        raise ValueError(f'{path} needs a MID and To recipient.')
    return dict(path=str(path.resolve()), mid=message.mid,
                sha256=hashlib.sha256(data).hexdigest())


def waiting_calls(station, *, held=True):
    with closing(room(station)) as store:
        return store.waiting_calls('wl', held=held)


def prepare_p2p(peer, directory, station=None, *, say=print):
    from hfmodem.core import claim
    from hfmodem.core.contactlog import atomic_json
    from hfmodem.winlink import summarize, write_inbox
    from . import gateways, modes, operator
    messages, records = [], []
    snapshots = {}
    for path in queued(station, snapshots=snapshots, peer=peer):
        data = snapshots[path] if path in snapshots else path.read_bytes()
        message = Message.parse(data)
        messages.append(message)
        records.append(_queue_record(path, data, message))

    record = {}

    def started(link):
        if not records:
            return
        mode, dial = link.mode, link.record['dial_hz']
        centre = dial + gateways.DIAL_OFFSET_HZ
        band = gateways.band_for(centre)
        width = (link.bandwidth or 500) if mode in ('vara', 'ardop') else None
        channel = dict(call=peer.upper(), id=gateways.ident(peer.upper(), band, centre, width),
                       incoming=True, dial_hz=dial, centre_hz=centre, band_m=band, bw_hz=width)
        # The listener's transcript spans other calls, sometimes for the same MID.
        name = f'{mode}-mail-{secrets.token_hex(12)}'
        folder = operator.data_root() / 'winlink' / 'p2p' / name
        folder.mkdir(parents=True)
        record.update(arm=name, directory=str(folder), protocol=mode, call=peer.upper(), p2p=peer.upper(),
                      peer=channel, band_m=band, centre_hz=centre, dial_hz=dial, local_role='called',
                      adjustments=dict(bw_hz=width), started_utc=link.record['started_utc'], outbox=records,
                      mail_owner=dict(pid=os.getpid(), started=claim.process_started(os.getpid())))
        atomic_json(folder / 'provenance.json', record, durable=True)

    def finish(session):
        write_inbox(session, directory)
        if session.inbox and session.inbox_store.room is None:
            from hfmodem.mailroom.room import winlink
            with closing(room(station)) as store:
                for message in session.inbox:
                    store.file(winlink(message, dict(session.received_blocks).get(message.mid)), door='wl', peer=peer)
        transcript = summarize(session)
        with suppress(Exception):
            getattr(say, 'log_only', say)(transcript)
        if record:
            folder = Path(record['directory'])
            (folder / 'arm.log').write_text(transcript, encoding='utf-8')
            record.update(ended_utc=datetime.now(timezone.utc).isoformat())
            atomic_json(folder / 'provenance.json', record, durable=True)
        archive_sent(records, transcript, peer=peer)
        if record and pending(record):
            if record['protocol'] in modes.KNOWN:
                command = '  send again: ' + resend_command(record['protocol'], record)
            else:
                command = f'tools/console wl mail listen --band {record["band_m"]} --dial {record["dial_hz"]}'
            with suppress(Exception):
                say(command)

    finish.started = started
    finish.room = lambda: room(station)
    return messages, finish


@contextmanager
def _mail_lock(path):
    from hfmodem.bbs.store import OwnerLock, OwnershipError

    while True:
        try:
            lock = OwnerLock(path)
            break
        except OwnershipError:
            time.sleep(.01)
    with lock:
        yield


def archive_sent(records, transcript, *, peer=None, moved=None):
    """Move the messages the far end took from the queue to `sent/`.

    The evidence is the logbook's (`link.mail`), and the client's closing line must also say
    that the body was prepared. An FS answer alone is not enough, nor is a close while bytes
    are unconfirmed. An error of the far end's leaves the last message in the queue, and not
    those it went on past. One message that cannot be moved does not keep the others in the queue,
    and `moved` lists those that went.
    """
    from hfmodem.winlink import decompress
    from logbook_view import link
    from .outcomes import original_mids
    transcript = link.ANSI.sub('', transcript)
    prepared = set(re.findall(r'\bmail: prepared (\w+) — accepted\b', transcript))
    accepted = prepared & set(link.mail(transcript)['sent'])
    reduced = {original for mid, original in original_mids(transcript).items() if mid in accepted}
    moved, failures = [] if moved is None else moved, []
    for record in records:
        mid = record['mid']
        if mid not in accepted and mid not in reduced:
            continue
        try:
            with closing(room()) as store, store._change():
                copies = [r for r in store.outbox() if r['form'] == 'wl' and r['native'] == mid
                          and r['route'] != 'hold']
                # Only the door knows which copies a reduced offer included.
                if mid in reduced and not copies:
                    continue
                remaining = False
                for row in copies:
                    if row['state'] in ('taken', 'collected'):
                        continue
                    if (mid in accepted and (not peer or (row['target_net'] == 'wl' and row['target_name'] == peer.upper()))
                            and hashlib.sha256(decompress(row['raw'])).hexdigest() == record['sha256']
                            and store._claim([row])):
                        store.settle(row['copy_id'], 'taken', station=peer or '',
                                     kind='direct' if peer else 'gateway', bytes=row['size'])
                    else:
                        remaining = True
            sent = _retire(record, remaining)
        except (OSError, ValueError) as error:
            failures.append(error)
        else:
            moved += [str(sent)] if sent else []
    if failures:
        raise failures[0]
    return moved


def _retire(record, remaining):
    """Where an accepted message now is, or None when it is gone or other recipients still wait for it."""
    path = Path(record['path'])
    with _mail_lock(path.with_suffix('.lock')):
        if not path.exists():
            return None
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record['sha256']:
            try:
                changed = Message.parse(data)
                if changed.mid == record['mid']:
                    from hfmodem.mailroom.room import winlink
                    replacement = hashlib.sha256(data).hexdigest()[:12].upper()
                    changed.headers = [(k, replacement if k.lower() == 'mid' else v) for k, v in changed.headers]
                    with closing(room()) as store:
                        if not store._rows("""SELECT 1 FROM outbox_file f JOIN message m ON f.message=m.id
                                WHERE m.native=? AND f.digest=?""", record['mid'], hashlib.sha256(data).digest()):
                            store.file(winlink(changed, operator=True), door='operator')
            except ValueError:
                pass
            raise ValueError(f'Queued message changed; leaving {path} queued.')
        if remaining:
            return None
        sent = path.parent / 'sent' / path.name
        sent.parent.mkdir(exist_ok=True)
        # An exclusive hard link avoids replacing an existing sent message.
        # Both paths are on the same filesystem; unlink only after preservation.
        os.link(path, sent)
        path.unlink()
        return sent


#: What the operator is told of a message that went out without the gateway's word that it arrived.
UNCONFIRMED = ('The gateway did not confirm your message. {} resends the same message, '
               "so it can't arrive twice")


def unsent(record):
    queued = record.get('outbox') or []
    if len(queued) > 1:
        return 'Your messages were not sent. They are still in the outbox.'
    return 'Your message was not sent.' + (' It is still in the outbox.' if queued else '')


def _records():
    from . import logbook, operator
    places = {mode.arms for mode in logbook.adapted()[0]} | set((operator.data_root() / 'working').glob('*/arms'))
    places.add(operator.data_root() / 'winlink' / 'p2p')
    for place in places:
        yield from place.glob('*/provenance.json')


def carried(paths, *, known=None):
    """The calls that offered these messages, oldest first: {MID: [{call, mode, at, fate}]}.

    `fate` is `sent`, `held` for one the gateway already had, `unconfirmed` for one that may have
    arrived, or `refused`, as each call's own record and transcript say. It is `unknown` for a call
    whose record has no end: it is still running, or was ended by force. A record that cannot be
    read names no messages, so its call may have sent any that waited then. `known` keeps what
    was read of the ended ones for the next time.
    """
    from . import logbook
    known = {} if known is None else known
    if not paths:
        return {}
    wanted = {path.stem: path.stat().st_mtime for path in paths}
    since = min(wanted.values())
    found, seen = {}, set()
    for path in _records():
        try:
            changed = path.stat().st_mtime
        except OSError:
            continue
        if changed < since or (path := path.resolve()) in seen:
            continue
        seen.add(path)
        rows = known.get((path, changed))
        if rows is None:
            record = logbook.read_metadata(path)
            if record is None:
                rows = _unread(path, changed, wanted)
            else:
                rows = _carried(record)
                if record.get('ended_utc'):
                    known[path, changed] = rows
        for mid, row in rows:
            if mid in wanted:
                found.setdefault(mid, []).append(row)
    return {mid: sorted(rows, key=lambda row: row['at']) for mid, rows in found.items()}


def _unread(path, changed, wanted):
    """What a call may have sent when its record was cut off, or is not one that can be trusted."""
    text, mids = '', [mid for mid, queued in wanted.items() if queued <= changed]
    try:
        text = path.read_text(encoding='utf-8', errors='replace')
        mids = [row['mid'] for row in json.loads(text).get('outbox') or ()]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    call = re.search(r'"call": "([A-Z0-9/-]+)"', text)
    row = dict(call=call[1] if call else 'a gateway', mode=path.parent.name.split('-', 1)[0], peer=None,
               at=datetime.fromtimestamp(changed, timezone.utc).isoformat(timespec='seconds'), fate='unknown')
    return [(mid, row) for mid in mids]


def _carried(record, rows=None):
    from . import operator, outcomes
    rows = outcomes.mail_rows(record) if rows is None else rows
    if not rows:
        return []
    offered = [row['mid'] for row in rows if row['mid']]
    text = outcomes.transcript(record, operator.data_root())
    mode = record.get('protocol') or record['arm'].split('-', 1)[0]
    moved = outcomes.mail_moved(record, text, outcomes.read_text(record, outcomes.written(record)[0], text, mode, ()),
                                offered)
    if len(rows) == 1 and not offered:
        # A removed legacy file can still have a final answer under its proposed ID.
        known = set(moved.offered + moved.taken + moved.refused)
        if len(known) == 1:
            rows[0]['mid'] = known.pop()
            offered = [rows[0]['mid']]
    fates = [('held', moved.held), ('sent', moved.taken), ('refused', moved.refused),
             *([('unconfirmed', moved.doubtful)] if record.get('ended_utc') else [('unknown', offered)])]
    return [(mid, dict(call=record['call'], mode=mode, peer=(record.get('peer') or {}).get('id'),
                       at=record['started_utc'], fate=fate, direct=bool(record.get('p2p'))))
            for mid in offered if (fate := next((name for name, mids in fates if mid in mids), None))]


def _offers(record):
    """Read old named sends from the launcher words. Only the original file can supply their ID."""
    from hfmodem.core.launcher_args import mail_words
    from . import outcomes
    rows = outcomes.mail_rows(record)
    if rows or 'named_mail' in record:
        return rows
    command = record.get('command')
    if not isinstance(command, list) or not all(isinstance(word, str) for word in command):
        return []
    for group in mail_words(command):
        if group[0].partition('=')[0] != '--mail-send':
            continue
        path = Path(group[1] if len(group) > 1 else group[0].partition('=')[2])
        try:
            saved = Path(record['directory']) / 'provenance.json'
            if not path.is_file() or path.stat().st_mtime_ns > saved.stat().st_mtime_ns:
                raise ValueError
            data = path.read_bytes()
            rows.append(_queue_record(path, data, Message.parse(data)))
        except (OSError, ValueError):
            rows.append(dict(path=str(path), mid=None, sha256=None))
    return rows


def unfinished(only=None):
    """Newest unfinished batch. A plan keeps its batch even when other mail is sent between steps."""
    from hfmodem.core import claim
    from . import logbook, planner
    done = {(mid, None) for mid in planner.settled()}
    batches = []
    wanted = {row['mid'] for row in only['rows']} if only else None
    for path in _records():
        record = logbook.read_metadata(path)
        if not record or record.get('dry_run') or not record.get('call') or '--dry-run' in (record.get('command') or ()):
            continue
        record.setdefault('directory', str(path.parent))
        rows = _offers(record)
        if not rows or any(not isinstance(row, dict) or 'mid' not in row for row in rows):
            continue
        call = record['call']
        peer = call.upper() if record.get('p2p') or record.get('service') == 'mail' else None
        mids = {row['mid'] for row in rows}
        if only and (peer != only['p2p'] or None not in mids and wanted.isdisjoint(mids)):
            continue
        if not record.get('ended_utc') and (owner := record.get('mail_owner')):
            try:
                if claim.process_matches(owner['pid'], owner['started']):
                    done.update((mid, peer) for mid in mids)
                    continue
            except (OSError, claim.ClaimError):
                pass
        for mid, result in _carried(record, rows):
            if result['fate'] in FINISHED:
                done.add((mid, peer))
        if only is None:
            batches.append(dict(rows=rows, delivery=record.get('delivery'), p2p=peer,
                                call=call, at=record['started_utc'], peer=record.get('peer') or {},
                                mode=record.get('protocol') or record['arm'].split('-', 1)[0]))
    pending_batches = [only] if only else sorted(batches, key=lambda b: logbook.moment(b['at']), reverse=True)
    if any(batch['p2p'] for batch in pending_batches):
        with closing(room()) as store:
            done.update((r['native'], r['target_name']) for r in store.outbox()
                        if r['form'] == r['target_net'] == 'wl' and r['state'] in ('taken', 'collected'))
    for batch in pending_batches:
        peer = batch['p2p']
        left = [row for row in batch['rows'] if (row['mid'], peer) not in done]
        if left:
            return dict(batch, rows=left)
    if only is None:
        raise ValueError('No unfinished mail to send.')


def retry_paths(batch, call=None):
    peer = batch['p2p']
    if peer and call and call.upper() != peer:
        raise ValueError(f'This message is for {peer}.')
    if batch['delivery']:
        return [offer_again(batch['delivery'])]
    paths = []
    for row in batch['rows']:
        if not row.get('path'):
            raise ValueError(f'No original file was recorded for {row["mid"]}.')
        path = Path(row['path'])
        try:
            if not path.is_file():
                raise FileNotFoundError
            data = path.read_bytes()
        except OSError:
            raise ValueError(f'Cannot read the original message at {path}.') from None
        if hashlib.sha256(data).hexdigest() != row.get('sha256'):
            raise ValueError(f'The message at {path} has changed.')
        message = Message.parse(data)
        if message.mid != row['mid'] or peer and peer not in {r.upper() for r in message.recipients}:
            raise ValueError(f'The message at {path} does not match its record.')
        paths.append(path)
    return paths


def retry_notes(batch, paths):
    notes = []
    where = batch['peer'].get('id') or batch['call']
    for path in paths:
        data = path.read_bytes()
        message = Message.parse(data)
        notes.append(f'{printable(message.subject)} ({message.mid}, {len(data)} bytes) '
                     f'last offered to {where} by {batch["mode"]} at {batch["at"][:16].replace("T", " ")}Z.')
    return notes


def pending(record):
    """Only suggest a retry for this call, even when older mail is still waiting."""
    rows = _offers(record)
    if not rows:
        return False
    done = {mid for mid, result in _carried(record, rows) if result['fate'] in FINISHED}
    if all(row['mid'] in done for row in rows):
        return False
    peer = record['call'].upper() if record.get('p2p') or record.get('service') == 'mail' else None
    return bool(unfinished(dict(rows=rows, p2p=peer)))


def may_have_arrived(record):
    """Whether this call may have delivered a message that the gateway did not confirm."""
    from . import operator, outcomes
    # The client can print "stage closed" even when the radio never keyed.
    if record.get('ended_utc') and not (record.get('verdict') or {}).get('keyed'):
        text = outcomes.transcript(record, operator.data_root())
        mode = record.get('protocol') or record['arm'].split('-', 1)[0]
        if (text and not outcomes.WE_OFFERED.search(text)
                and outcomes.read_text(record, outcomes.written(record)[0], text, mode, ())['tried'] is False):
            return False
    return any(row['fate'] in ('unconfirmed', 'unknown') for _, row in _carried(record, _offers(record)))


def resend_command(mode, record):
    from . import modes
    system = record.get('mail_system', {}).get('system', 'wl')
    argv = list(record.get('console_argv') or ())
    if argv[:2] == [mode, 'fly']:
        at = next((n for n, word in enumerate(argv) if word.partition('=')[0] == '--send'), None)
        if at is None:
            at = len(argv) if '--' not in argv else argv.index('--')
        else:
            del argv[at:at + (1 if '=' in argv[at] else 2)]
        said = [] if any(word.partition('=')[0] == '--mail' for word in argv) else ['--mail', system]
        words = ['tools/console', *argv[:at], *said, '--send', AGAIN, *argv[at:]]
        return subprocess.list2cmdline(words) if sys.platform == 'win32' else shlex.join(words)
    peer = record['peer']
    words = ['tools/console', mode, 'fly', peer.get('id') or record['call']]
    if record.get('band_m') and record['band_m'] in modes.resolve(mode).bands:
        words += ['--band', str(record['band_m'])]
    words += ['--mail', system]
    how = record.get('mode', 'sense')
    words += ['--pounce', str(record['pounce_s'])] if how == 'pounce' else ['--' + how]
    options = record.get('adjustments', {})
    if mode == 'pactor':
        preset = next((n for n in (4, 3, 2, 1) if options.get(f'p{n}_mail')), None)
        if preset:
            words.append(f'--p{preset}-mail')
        elif options.get('p4_link'):
            words.append('--p4-link')
        elif options.get('pactor1_only'):
            words.append('--pactor1-only')
        if options.get('p4_arm') not in (None, 'replica'):
            words += ['--p4-arm', options['p4_arm']]
        if options.get('mail_wait_greeting') is False:
            words.append('--no-wait-greeting')
    if mode in ('vara', 'ardop') and options.get('bw_hz'):
        words += ['--bw', str(options['bw_hz'])]
    if mode == 'vara':
        words += ['--direction', 'tx']
        if options.get('high_speed') is False:
            words.append('--low-speed-only')
    if options.get('passthrough'):
        words.append('--modem-arg=' + shlex.join(options['passthrough']))
    if options.get('power_w'):
        words += ['--power', f'{options["power_w"]:g}']
    if options.get('client_sid'):
        words.append('--mail-sid=' + options['client_sid'])
    if options.get('witness') is False:
        words.append('--no-witness')
    if options.get('prepare_radio'):
        words.append('--prepare-radio')
    words += ['--send', AGAIN, '--execute']
    return subprocess.list2cmdline(words) if sys.platform == 'win32' else shlex.join(words)


def last_call(rows):
    return f'{rows[-1]["fate"]}, {rows[-1]["call"]} {rows[-1]["at"][:16].replace("T", " ")}Z' if rows else 'none'


def template(to=(), cc=(), subject=''):
    values = [*to, *cc, subject]
    if any('\r' in value or '\n' in value for value in values):
        raise ValueError('To, Cc and Subject must each fit on one line.')
    return f'To: {", ".join(to)}\nCc: {", ".join(cc)}\nSubject: {subject}\n\n'


def parse_template(text, original=None):
    """Parse just the envelope; preserve all body whitespace for compose."""
    if original is not None and text.replace('\r\n', '\n') == original.replace('\r\n', '\n'):
        return None
    parts = re.split(r'\r?\n\r?\n', text, maxsplit=1)
    if len(parts) != 2:
        raise ValueError('Separate To/Cc/Subject from the body with a blank line.')
    fields = {'to': [], 'cc': [], 'subject': []}
    for line in parts[0].splitlines():
        key, sep, value = line.partition(':')
        key = key.strip().lower()
        if not sep or key not in fields:
            raise ValueError(f'Expected To, Cc or Subject header, got {line!r}.')
        fields[key].append(value.strip())
    if not addresses(','.join(fields['to'])):
        return None
    if len(fields['subject']) != 1:
        raise ValueError('Use exactly one Subject header.')
    return envelope(','.join(fields['to']), ','.join(fields['cc']), fields['subject'][0], parts[1])


def addresses(text):
    return [item.strip() for item in text.split(',') if item.strip()]


def envelope(to, cc, subject, body):
    """The fields of a message as they were typed, checked and split for `compose`."""
    to, cc = addresses(to), addresses(cc)
    if any(any(c.isspace() or ord(c) < 32 for c in address) for address in to + cc):
        raise ValueError('Use comma-separated callsigns or email addresses in To and Cc.')
    if (wrong := next((address for address in to + cc if lost(address)), None)) is not None:
        raise ValueError(f'Winlink cannot carry the letters {lost(wrong)} in the address {wrong}.')
    if any(ord(c) < 32 for c in subject):
        raise ValueError('The subject must fit on one line.')
    return dict(to=to, cc=cc, subject=subject, body=body)


def editor_command():
    editor = os.environ.get('EDITOR') or os.environ.get('VISUAL')
    if os.name != 'nt':
        return shlex.split(editor) if editor else [shutil.which('nano') or shutil.which('vi') or 'vi']
    if editor:
        # A path there has backslashes, and may have spaces with no quotes around it.
        return [editor] if Path(editor).is_file() else [
            word.strip('"') for word in shlex.split(editor, posix=False)]
    return [shutil.which('nano') or shutil.which('edit') or 'notepad']


@contextmanager
def edited(original, prefix):
    """The operator's edit of `original`, parsed; None when nothing is to be sent.

    The draft is removed only once the caller has kept the message.
    """
    command = editor_command()
    if not command:
        raise ValueError('VISUAL/EDITOR must name an editor command.')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.txt',
                                     prefix=prefix, delete=False) as draft:
        draft.write(original)
        path = Path(draft.name)
    try:
        if subprocess.call([*command, str(path)]) != 0:
            raise ValueError('Editor exited unsuccessfully; no message queued.')
        with path.open(encoding='utf-8', newline='') as saved:
            parsed = parse_template(saved.read(), original)
        if parsed is None:
            print('Aborted: unchanged template or empty To; no message queued.')
        yield parsed
    except BaseException:
        print(f'Draft kept at {path}')
        raise
    path.unlink()


#: Marks a phone or an editor types by itself, as the characters a Winlink message can carry.
PLAIN = str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '--', '…': '...',
                       '\u2028': '\n', '\u2029': '\n', '\u202f': ' ', '\u2009': ' '})


def sender():
    from hfmodem.core import config
    from .operator import station_file
    call = config.mycall(str(station_file()))
    if not call:
        raise ValueError('Set station.mycall in your station file before composing mail.')
    return call


def lost(*texts):
    """The characters in these texts that a Winlink message cannot carry. They arrive as question marks."""
    return ''.join(dict.fromkeys(c for text in texts for c in text.translate(PLAIN) if ord(c) > 255))


def written(parsed, attachments=(), mid=None, *, call=None):
    """The message these fields make, as this station sends it."""
    call = call or sender()
    return compose(call, mbo=call, mid=mid or new_mid(), date=datetime.now(timezone.utc),
                   attachments=list(attachments),
                   **dict(parsed, subject=parsed['subject'].translate(PLAIN), body=parsed['body'].translate(PLAIN)))


def queue(message):
    """Put a message in the outbox, whole or not at all: its path there."""
    from hfmodem.contact.mail_storage import sync_directory
    from hfmodem.mailroom.migrate import track_file
    from hfmodem.mailroom.room import winlink
    draft = winlink(message, operator=True)
    data = message.render()
    directory = outbox_directory()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{message.mid}.b2f'
    with closing(room()) as store, store._change():
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.', suffix='.tmp', delete=False) as output:
            temporary = Path(output.name)
        # Windows removes no file that is still open.
        try:
            with temporary.open('wb') as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            os.link(temporary, target)          # refuses to replace a message that is there
        finally:
            temporary.unlink()
        sync_directory(directory)
        filed = store.file(draft, door='operator')
        if not filed.duplicate:
            track_file(store, filed.id, target, data)
    return target


def edit_message(args, original=None):
    from . import drafts
    sender()
    draft = drafts.find(args.draft) if getattr(args, 'draft', None) else None
    if draft is not None:
        original = template(addresses(draft['to']), addresses(draft['cc']), draft['subject']) + draft['body']
    elif original is None:
        original = template(args.to, args.cc, args.subject)
    with edited(original, 'winlink-') as parsed:
        if parsed is None:
            return 0
        files = drafts.attachments(draft) if draft else []
        if question := lost(parsed['subject'], parsed['body'], *(file.name for file in files)):
            print(f'Winlink cannot carry these characters, which will arrive as question marks: {question}')
        message = written(parsed, files)
        if draft is None:
            target = queue(message)
        else:
            with drafts.finishing(draft['id'], draft['rev']):
                target = queue(message)
    print(f'MID: {message.mid}\nTo: {", ".join(message.get_all("To"))}\n'
          f'Cc: {", ".join(message.get_all("Cc"))}\nSubject: {message.subject}\n'
          f'Size: {target.stat().st_size} bytes\nSend: --send {shlex.quote(str(target))}\n'
          'Send the whole queue: --send outbox')
    return 0


def call_options(args):
    words = ['--send', args.send] if args.send else []
    if args.check:
        words.append('--check')
    if args.fetch:
        words += ['--fetch', *args.fetch]
    if args.choose:
        words += ['--choose', '--choose-timeout', str(args.choose_timeout)]
    return words


def call_arguments(parser):
    parser.add_argument('--send', metavar='FILE|delivery|long|noise[:SIZE]|outbox|again',
                        help='send a B2F file or a delivery test. `long` sends lorem text '
                             '(about 11.6 KB raw, 4.1 KB compressed) so the link can step up. '
                             '`noise:SIZE` attaches random bytes, in bytes or KiB with a k suffix '
                             '(default 4k, at most 64k). outbox offers waiting mail. '
                             'again retries unfinished mail with the same IDs. RadioPost normally sends its '
                             'queue. A Winlink VARA tx flight defaults to delivery.')
    receive_arguments(parser)


def receive_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='list waiting mail and defer it')
    group.add_argument('--fetch', nargs='+', metavar='MID', help='fetch only these RadioPost IDs or Winlink MIDs or unique Winlink prefixes')
    group.add_argument('--choose', action='store_true', help='choose Winlink messages at each proposal batch; timeout defers all')
    parser.add_argument('--choose-timeout', type=float, default=60, metavar='SECONDS',
                        help='operator wait, 0 < seconds <= 60; shortened for smaller session budgets')


def receive_flags(args):
    from hfmodem.winlink.receive import ReceivePolicy, match_prefixes
    options = dict(check=getattr(args, 'check', False), fetch=getattr(args, 'fetch', None),
                   choose=getattr(args, 'choose', False), timeout=getattr(args, 'choose_timeout', 60))
    ReceivePolicy(**options)  # validate before a flight starts
    if options['choose']:
        # Child launchers start new sessions, where /dev/tty no longer names us.
        # Preserve the operator terminal separately from their control stdin.
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            try:
                if stream.isatty():
                    options['terminal'] = os.ttyname(stream.fileno())
                    break
            except (OSError, ValueError):
                continue
    if options['fetch']:
        inventory = last_pending()
        if inventory and inventory.get('complete'):
            mids = [m['mid'] for m in inventory['messages']]
            # Resolve known prefixes before the gateway splits proposals into batches.
            resolved = []
            for prefix in options['fetch']:
                matches = match_prefixes([prefix], mids)
                resolved.extend(sorted(matches) or [prefix])
            options['fetch'] = resolved
    if not any((options['check'], options['fetch'], options['choose'])):
        options = {}
    from .operator import data_root
    options.update(room=str(data_root() / 'mailroom' / 'room.db'), outbox=str(outbox_directory()))
    return ['--mail-receive', json.dumps(options)]


def room(station=None, *, root=None, clock=time.time):
    from hfmodem.core import config
    from hfmodem.mailroom.room import Room
    from . import operator
    path = Path(station or operator.station_file())
    settings = config.load(path) if path.is_file() else None
    call = os.environ.get('MYCALL') or (settings.station.mycall if settings else '')
    return Room.open((root or operator.data_root()) / 'mailroom' / 'room.db', clock=clock,
                     mail=settings.mail if settings else config.Mail(),
                     held_mail=settings.held_mail if settings else None,
                     outbox=outbox_directory(station), mycall=call, history=carried,
                     extra=(operator.ROOT / 'logs' / 'mail',))


def inbox_messages(*, damaged=None):
    from hfmodem.winlink import decompress
    with closing(room()) as store:
        return {r['native']: (Message.parse(decompress(r['raw'])), r['id'])
                for r in store.inbox() if r['form'] == 'wl'}


def read_state():
    with closing(room()) as store:
        return {r['native']: r['changed'] for r in store.inbox() if r['form']=='wl' and r['state']=='read'}


def mark_read(mid):
    with closing(room()) as store:
        store.mark_read(mid)


def find_message(prefix):
    from hfmodem.winlink.receive import match_prefixes
    messages = inbox_messages()
    matches = match_prefixes([prefix], messages)
    if not matches:
        raise ValueError(f'No received message matches {prefix!r}.')
    return messages[matches.pop()][0]


def last_pending():
    records = []
    from .operator import data_root
    for directory in data_root().rglob('mail'):
        path = directory / 'pending.json'
        if path.is_file():
            records.append(json.loads(path.read_text(encoding='utf-8')))
    return max(records, key=lambda row: row['checked_utc'], default=None)


def list_inbox(pending=False):
    if pending:
        record = last_pending()
        if record is None:
            print('No saved check. Use console <mode> fly GATEWAY --mail wl --check.')
            return 0
        print(f'Last check: {record["checked_utc"]} via {record["gateway"]}'
              + ('' if record['complete'] else ' (incomplete session)'))
        print('MID\tFrom\tSubject\tSize (bytes)')
        for row in record['messages']:
            print(one_line(row['mid']), one_line(row['sender']), one_line(row['subject']), row['size'], sep='\t')
        return 0
    state = read_state()
    print('MID\tFrom\tSubject\tDate\tSize (bytes)\tState')
    for mid, (message, path) in sorted(inbox_messages().items(), key=lambda item: (item[1][0].get('Date'), item[0])):
        print(*(one_line(str(field)) for field in (mid, message.sender, message.subject, message.get('Date'))),
              len(message.render()), 'read' if mid in state else 'unread', sep='\t')
    return 0


def display_message(message, *, date=None, save_with='--save DIR'):
    headers = '\n'.join(f'{key}: {date if date is not None and key.lower() == "date" else value}'
                        for key, value in message.headers)
    text = headers + '\n\n' + body_text(message)
    if message.attachments:
        text += f'\n\nAttachments (save with {save_with}):\n'
        text += '\n'.join(f'{a.name}\t{len(a.data)} bytes' for a in message.attachments)
    return printable(text) + '\n'


def body_text(message):
    return message.body.decode('latin-1').replace('\r\n', '\n')


def printable(text):
    """Keep mail from controlling the operator terminal (including less -R)."""
    return ''.join(c if c in '\n\t' or c.isprintable() else f'\\x{ord(c):02x}' for c in text)


def page(text):
    named = os.environ.get('PAGER')
    commands = [shlex.split(named)] if named and named.strip() else []
    less = shutil.which('less')
    if less:
        commands.append([less])
    if named or sys.stdout.isatty():
        for command in commands:
            try:
                result = subprocess.run(command, input=text, text=True)
                if result.returncode == 0:
                    return
            except OSError:
                continue
    print(text, end='')


def attachment_name(attachment):
    """The file name an attachment may be saved under, with no folder in it."""
    name = attachment.name.replace('\\', '/').rsplit('/', 1)[-1]
    if name in ('', '.', '..') or any(ord(c) < 32 for c in name):
        raise ValueError(f'Unsafe attachment name: {attachment.name!r}')
    return name


def save_attachments(message, directory):
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    for attachment in message.attachments:
        target = directory / attachment_name(attachment)
        with target.open('xb') as output:
            output.write(attachment.data)
        print(f'Saved {target} ({len(attachment.data)} bytes)')


def response(message, *, forward=False, to=()):
    """The fields a reply or a forward starts from."""
    prefix = 'Fwd:' if forward else 'Re:'
    subject = message.subject if message.subject.lower().startswith(prefix.lower()) else f'{prefix} {message.subject}'
    recipients = list(to) if forward else [message.sender.removeprefix('SMTP:')]
    who, when = printable(message.sender.removeprefix('SMTP:')), printable(message.get('Date') or '')
    wrote = f'On {when} UTC, {who} wrote:' if when else f'{who} wrote:'
    return dict(to=recipients, subject=subject, body=f'\n{wrote}\n' + quoted(printable(body_text(message))))


def response_template(message, **how):
    fields = response(message, **how)
    return template(fields['to'], subject=fields['subject']) + fields['body']


def quoted(text):
    return ''.join(f'> {line}\n' for line in text.rstrip().splitlines())


def held_store(station=None):
    """The answering station's held mail, or None where it has none."""
    from hfmodem.core import config
    from hfmodem.winlink.held import HeldMail
    from .operator import mode_root, station_file
    path = Path(station or station_file())
    cfg = config.load(path) if path.is_file() else None
    return HeldMail.open(mode_root('vara-chat') / 'mail' / 'held', cfg.held_mail if cfg else config.HeldMail(),
                         os.environ.get('MYCALL') or (cfg.station.mycall if cfg else '') or 'N0CALL', opener=lambda: room(path))


def held_mail(args):
    from hfmodem.winlink.held import WAITING, plain, when
    from hfmodem.winlink.receive import match_prefixes
    store = held_store()
    if store is None:
        print('No mail is held here. [held_mail] calls in the station file turns it on.')
        return 0
    try:
        store.tidy()
        while store.notices:
            print(store.notices.popleft())
        print(store.status_line())
        if args.operation == 'status':
            return 0
        if args.operation == 'refused':
            print('MID\tFrom\tTo\tBrought by\tWhen\tReason')
            for row in store.refusals():
                print('\t'.join(map(plain, (row['mid'], row['sender'], ', '.join(json.loads(row['recipients'])),
                                            row['brought_by'], when(row['at']), row['reason']))))
            return 0
        rows = store.listing()
        if args.operation == 'list':
            if args.all:
                rows = store.listing(('held', 'paused', 'expired', 'declined', 'delivered', 'deleted'))
            print('MID\tTo\tFrom\tSubject\tBytes\tBrought by\tTaken\tState')
            for row in rows:
                state = (f'{row["state"]}, expires {when(row["until"])}' if row['state'] in WAITING else
                         f'{row["state"]} {when(row["changed"])}'
                         + (f' by {row["collected_by"]}' if row['collected_by'] else ''))
                print('\t'.join(map(plain, (row['mid'], row['recipient'], row['sender'], row['subject'],
                                            str(row['csize']), row['brought_by'], when(row['taken']), state))))
            return 0
        matches = match_prefixes([args.mid], {row['mid'] for row in rows})
        if not matches:
            raise ValueError(f'No held message matches {args.mid!r}.')
        mid = matches.pop()
        if args.operation == 'headers':
            for key, value in store.message(mid).headers:
                print(plain(f'{key}: {value}'))
            return 0
        states = dict(pause='paused', release='held', delete='deleted')
        changed = store.change(mid, states[args.operation], args.to and args.to.upper())
        done = dict(pause='paused', release='will be offered', delete='deleted')[args.operation]
        print(f'{mid} for {", ".join(changed)}: {done}.' if changed else f'{mid}: nothing to {args.operation}.')
        return 0 if changed else 1
    finally:
        store.close()


def held_arguments(parser):
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('status', help='how much waits, for whom, and what is taken')
    listing = operations.add_parser('list', help='messages here, oldest first')
    listing.add_argument('--all', action='store_true', help='delivered and deleted ones too')
    operations.add_parser('refused', help='messages left with their senders, and why')
    for name, text in (('headers', 'print the headers'), ('pause', 'keep it here and offer it to nobody'),
                       ('release', 'offer a paused, expired or declined message again'),
                       ('delete', 'delete it, and take it from nobody again')):
        command = operations.add_parser(name, help=text)
        command.add_argument('mid', metavar='MID', help='the message ID')
        if name != 'headers':
            command.add_argument('--to', metavar='CALL', help="only this addressee's copy")


def run_namespace(argv):
    if argv[:1] == ['mail']:
        return run(argv[1:])
    parser = argparse.ArgumentParser(prog='hfmodem wl', description='Winlink mail: `hfmodem wl mail --help` lists the commands.')
    parser.add_argument('function', choices=['mail'])
    parser.parse_args(argv)
    return 0


def verb_parser():
    parser = argparse.ArgumentParser(prog='hfmodem wl mail', description='Read and write Winlink mail offline, or answer stations that call with it.')
    sub = parser.add_subparsers(dest='action', required=True)
    from . import mailgate
    mailgate.arguments(sub)
    sub.add_parser('listen', help='answer P2P mail beside chat on one multimode listener')
    new = sub.add_parser('new', help='edit a plain To/Cc/Subject/body template in EDITOR')
    new.add_argument('--to', nargs='+', action='extend', default=[], metavar='CALL_OR_ADDR', help='who gets it')
    new.add_argument('--cc', nargs='+', action='extend', default=[], metavar='CALL_OR_ADDR', help='who gets a copy')
    new.add_argument('--subject', default='', metavar='TEXT', help='the subject line')
    new.add_argument('--draft', metavar='ID', help='finish a saved draft, with its attachments, and queue it')
    sub.add_parser('drafts', help='show the drafts saved on the station page')
    sub.add_parser('list', help='show queued messages, oldest first')
    inbox = sub.add_parser('inbox', help='received messages across all flights')
    inbox.add_argument('--pending', action='store_true', help='show the last CMS check')
    read = sub.add_parser('read', help='read a message through PAGER, less, or plain output')
    read.add_argument('mid', metavar='MID', help='the message ID')
    read.add_argument('--save', metavar='DIR', help='save attachments, without overwriting files')
    reply = sub.add_parser('reply', help='edit and queue a quoted reply')
    reply.add_argument('mid', metavar='MID', help='the message to answer')
    forward = sub.add_parser('forward', help='edit and queue a quoted forward')
    forward.add_argument('mid', metavar='MID', help='the message to pass on')
    forward.add_argument('--to', nargs='+', default=[], metavar='CALL_OR_ADDR', help='who gets it')
    held_arguments(sub.add_parser('held', help='mail held for other stations to collect'))
    return parser, sub.choices


def run(argv):
    if argv[:1] == ['listen']:
        from . import capability, chat
        options = ['--mail', *argv[1:]]
        capability.flight('chat', chat.parser(None).parse_args(options))
        return chat.run(options, protocol=None)
    parser, verbs = verb_parser()
    if not argv or argv[0] not in verbs:
        from . import onboarding
        return onboarding.winlink(argv, verbs)
    args = parser.parse_args(argv)
    if args.action == 'heard':
        from . import mailgate
        return mailgate.run(args, 'wl')
    if args.action == 'held':
        return held_mail(args)
    if args.action == 'new':
        return edit_message(args)
    if args.action == 'inbox':
        return list_inbox(args.pending)
    if args.action in ('read', 'reply', 'forward'):
        message = find_message(args.mid)
        if args.action == 'read':
            page(display_message(message))
            if args.save:
                save_attachments(message, args.save)
            mark_read(message.mid)
            return 0
        return edit_message(args, response_template(message, forward=args.action == 'forward',
                                                    to=getattr(args, 'to', [])))
    if args.action == 'drafts':
        from . import drafts
        print('ID\tTo\tSubject\tAttachments\tSaved')
        for row in drafts.listing():
            print(f'{row["id"]}\t{printable(row["to"])}\t{printable(row["subject"])}\t{len(row["attachments"])}\t{row["saved"]}')
        return 0
    if older := left_behind():
        print(f'Older mail in {older[0].parent}, which no call sends by itself. Some may have been sent already; '
              f'move any still to be sent to {outbox_directory()}:')
        for path in older:
            print(f'  {path.name}')
    paths = queued()
    print(f'Outbox: {outbox_directory()}')
    if not paths:
        print('No queued messages.')
    else:
        print('MID\tTo\tSubject\tSize (bytes)\tAge\tLast call')
        calls = carried(paths)
        now = datetime.now(timezone.utc).timestamp()
        for path in paths:
            data = path.read_bytes()
            message = Message.parse(data)
            age = max(0, int(now - path.stat().st_mtime))
            print(f'{message.mid}\t{", ".join(message.get_all("To"))}\t{message.subject}\t'
                  f'{len(data)}\t{age // 86400}d {age // 3600 % 24}h {age // 60 % 60}m\t{last_call(calls.get(message.mid))}')
    return 0


def post_store():
    return room()


def accounts(mycall):
    domain = ''
    with suppress(sqlite3.Error, ValueError, OSError, TypeError, AttributeError), closing(post_store()) as store:
        if account := store.credential:
            domain = account.domain
    systems = []
    if domain:
        systems.append('rp')
    if mycall or os.environ.get('MYCALL'):
        systems.append('wl')
    return dict(systems=systems, domain=domain)


def network_inbox():
    from hfmodem.winlink import decompress
    from hfmodem.radiopost.message import open_air
    rows = []
    with closing(room()) as store:
        notes = list(store.notes)
        for row in store.inbox():
            system = row['form']
            try:
                if system == 'wl':
                    msg = Message.parse(decompress(row['raw']))
                    mid, date = msg.mid, msg.get('Date') or ''
                    to, cc = msg.get_all('To'), msg.get_all('Cc')
                elif system == 'rp':
                    msg = open_air(row['raw'])
                    mid, date = msg.id, datetime.fromtimestamp(msg.date, timezone.utc).isoformat()
                    to, cc = msg.to, msg.cc or ()
                else:
                    continue
                rows.append(dict(system=system, mid=mid, sender=printable(msg.sender.removeprefix('SMTP:')),
                                 subject=printable(msg.subject), date=printable(date), unread=row['state']=='unread',
                                 files=row['files'], to=printable(', '.join(to)), cc=printable(', '.join(cc))))
            except (ValueError, OSError, OverflowError):
                notes.append(f"Cannot read {system} message {row['native']}.")
    return rows, notes


def inbox_date(value):
    try:
        date = datetime.fromisoformat(value.replace('/', '-'))
        return (date if date.tzinfo else date.replace(tzinfo=timezone.utc)).astimezone().strftime('%Y-%m-%d %H:%M')
    except (ValueError, OverflowError, OSError):
        return value


def inbox_command(argv):
    from hfmodem.core.config import MAIL_SYSTEMS, load
    from . import operator, radiopost
    parser = argparse.ArgumentParser(prog='hfmodem inbox', description='List received mail or open one message.')
    parser.add_argument('id', nargs='?', metavar='ID', help='the ID shown in the list, or a unique prefix')
    parser.add_argument('--save', metavar='DIR', help='save attachments, without overwriting files')
    args = parser.parse_args(argv)
    if args.save is not None and args.id is None:
        parser.error('--save needs a message ID')
    rows, notes = network_inbox()
    for line in notes:
        print(line, file=sys.stderr)
    if args.id is None:
        if not rows and not notes:
            path = operator.station_file()
            if not accounts(load(path).station.mycall if path.is_file() else '')['systems']:
                print(START_MAIL)
                return 0
        print('ID\tSystem\tFrom\tSubject\tDate\tState')
        for row in rows:
            system = row['system']
            print(one_line(f'{system}:{row["mid"]}'), MAIL_SYSTEMS[system], one_line(row['sender']),
                  one_line(row['subject']), one_line(inbox_date(row['date'])), 'unread' if row['unread'] else 'read', sep='\t')
        return 0
    system, _, prefix = args.id.lower().rpartition(':')
    matches = [row for row in rows if (not system or row['system'] == system)
               and prefix and row['mid'].lower().startswith(prefix)]
    if len(matches) != 1:
        raise ValueError('Give one message ID from hfmodem inbox, including the system if needed.')
    row, = matches
    date = inbox_date(row['date'])
    try:
        if row['system'] == 'rp':
            with closing(post_store()) as held:
                return radiopost.read(held, argparse.Namespace(id=row['mid'], save=args.save), date=date)
        message, _ = inbox_messages(damaged=set())[row['mid']]
        page(display_message(message, date=date))
        if args.save:
            save_attachments(message, args.save)
        mark_read(message.mid)
    except FileExistsError as error:
        raise ValueError(f'File already exists: {error.filename}') from None
    except (OSError, sqlite3.Error, LookupError, ValueError):
        raise ValueError('This message is unavailable. Check the inbox again.') from None
    return 0


def common_parser():
    parser = argparse.ArgumentParser(prog='hfmodem mail', description='Read, write and call for station mail.')
    sub = parser.add_subparsers(dest='action', help='what to do with station mail')
    sub.add_parser('out', help='show the state of each outgoing copy')
    sub.add_parser('held', help='list mail waiting here for collection')
    lx = sub.add_parser('lx', help='manage Reticulum mail and private, open or plain contacts over MODEM73', allow_abbrev=False)
    lx.add_argument('operation', nargs='?', default='status',
                    choices=('status', 'backup', 'heard', 'add', 'announce', 'listen', 'collect'),
                    help='show identity, back up, list or save announces, advertise, answer or collect')
    lx.add_argument('value', nargs='?', metavar='FILE|ADDRESS', help='new backup file or heard lx: address to add')
    lx.add_argument('--name', default='', help='address book name for add')
    lx.add_argument('--dry-run', action='store_true', help='show a contact without transmitting')
    lx.add_argument('--yes', action='store_true', help='make a contact without asking')
    internet = sub.add_parser('internet', help='send and collect Internet mail over TLS', allow_abbrev=False)
    internet.add_argument('--dry-run', action='store_true', help='show the account and servers without connecting')
    action = internet.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='test both logins without sending or collecting')
    action.add_argument('--older', action='store_true', help='also collect mail from before account setup')
    plan = sub.add_parser('plan', help='show routes without calling')
    plan.add_argument('selector', type=int, nargs='?', metavar='N', help='copy number from mail out')
    call = sub.add_parser('call', help='show the plan and ask before one call', allow_abbrev=False,
                          description='Run hfmodem mail plan to see available calls. '
                                      'One call can exchange all waiting mail on that service.')
    call.add_argument('selector', nargs='?', metavar='N|STATION', help='copy number from hfmodem mail out or station to call')
    call_arguments(call)
    call.add_argument('--mode', choices=('ohf2800', 'modem73'), help='mode to call on --dial (default ohf2800)')
    call.add_argument('--dial', type=int, metavar='HZ', help='USB dial for an OHF 2800 or MODEM73 call')
    call.add_argument('--bw', type=int, choices=(500, 2400, 2800), help='width with --dial (MODEM73 2400, OHF 2800 default 2800)')
    call.add_argument('--mail', choices=('wl', 'rp'), help='Winlink or RadioPost with --dial')
    call.add_argument('--force', action='store_true', help='skip the channel check with --dial')
    call.add_argument('--dry-run', action='store_true', help='show the call without asking or transmitting')
    call.add_argument('--yes', action='store_true', help='make the call without asking')
    for name, help_text in (('read', 'read a received message'), ('reply', 'reply to the original mailbox'),
                            ('forward', 'forward a message with attachments where supported'), ('save', 'save attachments'),
                            ('retry', 'queue a refused or expired copy again'), ('withdraw', 'stop offering a copy')):
        command = sub.add_parser(name, help=help_text)
        command.add_argument('number', type=int, metavar='N',
                             help='copy number from mail out' if name in ('retry', 'withdraw') else 'inbox ID')
        if name == 'forward':
            command.add_argument('boxes', nargs='*', metavar='MAILBOX', help='recipient mailboxes')
        if name == 'save':
            command.add_argument('directory', type=Path, nargs='?', default=Path('.'), metavar='DIR',
                                 help='where to save the attachments')
    writing = sub.add_parser('new', help='edit a message and queue it')
    writing.add_argument('boxes', nargs='*', metavar='MAILBOX', help='recipient mailboxes with their networks')
    box = sub.add_parser('box', help='manage board sign-in codes')
    commands = box.add_subparsers(dest='operation', required=True, help='add, list or remove a mailbox')
    commands.add_parser('list', help='list local mailboxes')
    for verb in ('add', 'remove'):
        commands.add_parser(verb, help=f'{verb} a sign-in code').add_argument(
            'mailbox', metavar='MAILBOX', help='bbs:CALL or rp:OFFICE/CALL')
    book = sub.add_parser('book', help='show remembered mailboxes')
    actions = book.add_subparsers(dest='operation', help='address book command')
    card = actions.add_parser('card', help='group mailboxes under a name')
    card.add_argument('label', help='name for the group')
    card.add_argument('boxes', nargs='+', metavar='MAILBOX', help='mailboxes to group')
    return parser


def _address(store, text):
    from hfmodem.mailroom.address import Box, Incomplete, parse
    if text.lower().startswith('lx:'):
        from hfmodem.mailroom.reticulum import resolve
        return resolve(store, text)
    known = [Box(*row[:3]) for row in store.book()]
    try:
        return parse(text, known=known)
    except Incomplete as error:
        if not sys.stdin.isatty():
            raise
        for i, box in enumerate(error.known, 1):
            print(f'{i}  {one_line(box.office)}')
        office = input(f'Office for {error.name}: ').strip()
        if office.isdecimal() and 1 <= int(office) <= len(error.known):
            return error.known[int(office)-1]
        return parse(f'rp:{office}/{error.name}')


def destinations(store, boxes, parent=None):
    from . import radiopost
    from hfmodem.mailroom.address import SERVICES
    from hfmodem.mailroom.cross import service
    # An e-mail is answered through the service that brought it.
    via = [parent['form']] if parent and parent['form'] in SERVICES else store.mail.email_via
    result = {}
    for box in boxes:
        net = box.net
        if net == 'email':
            if not via:
                raise ValueError('Set [mail] email_via in the station file before sending e-mail.')
            net = service(store, via)
            if not net:
                raise ValueError('No account is available for [mail] email_via.')
        if net == 'lx':
            if not store.mail.lx:
                raise ValueError('Set up [mail.lx] in the station file first.')
        elif net == 'rp':
            radiopost.account(store)
        elif net != 'internet' and not store.mycall:
            raise ValueError('Set station.mycall before composing mail.')
        result[box] = net
    return result


def answer(source, reply):
    from hfmodem.mailroom.address import Box, show
    from . import radiopost
    sender = Box(source['net'], source['name'], source['office'])
    files, held = [], []
    prefix = 'Re:' if reply else 'Fwd:'
    subject = one_line(source['subject'])
    if not subject.lower().startswith(prefix.lower()):
        subject = f'{prefix} {subject}'
    who = one_line(show(sender))
    from hfmodem.mailroom.evidence import verified
    if not verified(source['proof']):
        who += ' (unverified)'
    quote = f"\nOn {radiopost.when(source['date'])}, {who} wrote:\n"
    text, attachments = _contents(source)
    quote += ''.join(f'| {line}\n' for line in printable(text).splitlines())
    if not reply:
        if source['form'] == 'rp':
            from hfmodem.radiopost.message import open_air
            original = open_air(source['raw'])
            files = [(f[1], f[2], f[3]) for f in original.files or ()]
            held = [f'{f[1]} (held at the office)' for f in original.held or ()]
        else:
            files = [(a.name, 'application/octet-stream', a.data) for a in attachments]

    return sender, subject, quote, files, held


def omitted(net, files, held):
    from hfmodem.mailroom.address import NETWORKS, SERVICES
    network = SERVICES.get(net) or NETWORKS[net]
    names = held if network.files else held + [f[0] for f in files]
    return f'| {len(names)} attachment(s) omitted: {", ".join(map(one_line, names))}\n' if names else ''


def enqueue(store, to, cc, subject, text, files, held, *, parent=None):
    from dataclasses import replace
    import uuid
    from hfmodem.mailroom.address import Box, routed, show, to_rp_wire
    from hfmodem.mailroom.room import Draft, winlink
    from . import radiopost
    notes = []
    reply_to = None
    original = parent
    if parent is not None:
        sender = Box(parent['net'], parent['name'], parent['office'])
        if list(to) != [sender] or cc:
            raise ValueError('A reply goes to the original mailbox. Use mail forward to change the recipient.')
        if parent['form'] == 'rp':
            reply_to = bytes.fromhex(parent['native'])
        parent = parent['id']
    with store._change():
        from hfmodem.mailroom import internet
        for net in reversed(list(dict.fromkeys(b.net for b in to | cc))):
            recipients, copies = (tuple(b for b in group if b.net == net) for group in (to, cc))
            if net == 'email':
                for box in reversed((*recipients, *copies)):
                    note = omitted((to | cc)[box], files, held)
                    if note:
                        notes.append(f'email: {note[2:]}')
                    internet.queue(store, box, 'to' if box in to else 'cc', subject,
                                   text.rstrip() + '\n' + note if note else text, files, parent)
                continue
            body = text
            if note := omitted(net, files, held):
                notes.append(f'{net}: {note[2:]}')
                body = text.rstrip('\r\n') + '\n' + note
            if net == 'lx':
                for box in reversed((*recipients, *copies)):
                    store.lx.queue_mail(box, 'to' if box in to else 'cc', subject, body, original)
                continue
            if net == 'rp':
                msg = radiopost.Message.compose(store.credential.address, list(map(to_rp_wire, recipients)),
                      subject, body, cc=list(map(to_rp_wire, copies)), files=files, reply_to=reply_to)
                store.queue(store.sign(routed(msg, (*recipients, *copies))), to=recipients, cc=copies, answers=parent)
            elif net == 'wl':
                if wrong := lost(subject, body):
                    raise ValueError(f'Winlink cannot carry these characters: {wrong}')
                def names(group):
                    return [b.name if b.net=='wl' else show(b) for b in group]
                msg = written(dict(to=names(recipients), cc=names(copies), subject=subject,
                                   body=body), [Attachment(n, data) for n, _, data in files], call=store.mycall)
                draft = replace(winlink(msg, operator=True), date=store._now())
            else:
                if net == 'chat':
                    from hfmodem.contact.mail_parking import validate_content
                    validate_content(subject, body, local=True)
                draft = Draft('text', uuid.uuid4().hex, body.encode(), Box(net, store.mycall),
                              'operator', subject, store._now(), recipients, copies)
            if net != 'rp':
                store.file(replace(draft, answers=parent), door='operator')
    return notes


def _new(store, boxes, *, source=None, reply=False):
    from hfmodem.mailroom.address import show

    def resolve(words):
        return destinations(store, (_address(store, word) for word in words), source if reply else None)

    subject = quote = ''
    files, held = [], []
    if source:
        sender, subject, quote, files, held = answer(source, reply)
        if reply:
            boxes = [show(sender)]
    initial = resolve(boxes)
    preview = omitted(next(iter(initial.values())), files, held) if len(set(initial.values())) == 1 else ''
    quote += preview
    with edited(template([show(b) for b in initial], subject=subject) + quote, 'mail-') as fields:
        if not fields:
            return
        to, cc = resolve(fields['to']), resolve(fields['cc'])
        text = fields['body']
        if preview:
            text = text.replace(preview, '', 1)
        for note in enqueue(store, to, cc, fields['subject'], text, files, held, parent=source if reply else None):
            print(note, end='')
    print('Queued for ' + ', '.join(show(b) for b in to | cc))
    if store.mail.lx:
        from hfmodem.mailroom.reticulum import mode, spell
        for box, net in (to | cc).items():
            if net == 'lx':
                print(show(box), spell(mode(store.mail.lx, box)))


def _contents(row):
    if row['form'] == 'lx':
        from hfmodem.mailroom.reticulum import text
        return text(row['raw']), []
    if row['form'] == 'email':
        from hfmodem.mailroom.internet import unpack
        body, files = unpack(row['raw'])
        return body, [Attachment(n, data) for n, _, data in files]
    if row['form'] == 'internet':
        from hfmodem.mailroom import internet
        text, files = internet.contents(internet.parse(row['raw']))
        return text, [Attachment(name, data) for name, _, data in files]
    from hfmodem.winlink import decompress
    from hfmodem.radiopost.message import display_body, open_air
    if row['form'] == 'wl':
        message = Message.parse(decompress(row['raw']))
        return body_text(message), message.attachments
    if row['form'] == 'rp':
        message = open_air(row['raw'])
        return display_body(message), [Attachment(f[1], f[3]) for f in message.files or ()]
    return (json.loads(row['raw'])['body'] if row['form'] == 'chat' else row['raw'].decode()), []


def _routes(store, selector):
    from . import planner
    rows = store.outbox(open_only=True)
    station = ''
    if selector:
        if selector.isdecimal():
            rows = [r for r in rows if r['copy_id'] == int(selector)]
            if not rows:
                raise ValueError('Give a waiting copy number from hfmodem mail out.')
        else:
            station = selector.upper()
    for row, steps in planner.mail_routes(store, rows, datetime.now(timezone.utc)):
        if station:
            steps = [s for s in steps if s.station == station]
            if not steps:
                continue
        yield row, steps


def _spell_step(step):
    from . import planner, gateways
    from hfmodem.mailroom.address import NETWORKS
    network = 'Internet' if step.protocol == 'internet' else NETWORKS[step.protocol].title
    parts = [network, step.kind, step.station]
    if step.dial_hz:
        band = gateways.band_for(step.dial_hz + gateways.DIAL_OFFSET_HZ)
        parts += [f'{band} m', f'{step.dial_hz} Hz USB', step.mode.upper()]
        if step.width:
            parts.append(f'{step.width} Hz')
    if step.when and step.when > datetime.now(timezone.utc) + timedelta(minutes=5):
        parts.append(step.when.strftime('at %H:%MZ'))
    if step.chance is not None:
        parts.append(planner.in_ten(step.chance))
    if step.needs:
        parts.append('Unavailable.')
    return one_line(' '.join(filter(None, [*parts, step.reason, step.needs])))


def option_call(args, step=None):
    import console
    from . import arm, capability, claim, mailsystem, modes, planner
    if args.dial is not None:
        from .gateways import direct
        mode = modes.resolve(args.mode or 'ohf2800')
        peer = direct(args.selector, args.dial, args.bw, mode=mode.name)
        words = ['fly', peer['call'], '--dial', str(args.dial), '--bw', str(peer['bw_hz']),
                 '--force' if args.force else '--sense']
        if args.mail:
            words += ['--mail', args.mail]
    elif step is None:
        cfg = planner.station_config()
        if not cfg:
            raise ValueError('Set up the station file and callsign.')
        channels = planner.mail_channels(cfg.station, [], cfg, datetime.now(timezone.utc))
        steps = [item['route'] for item in sorted(channels, key=planner.turn)]
        step = next((s for s in steps if s.peer_id and not s.needs and
                     (not args.selector or s.station == args.selector.upper())), None)
    if args.dial is None:
        if not step or not step.peer_id:
            raise ValueError('These mail options need a listed gateway. Check hfmodem mail plan.')
        mode = modes.resolve(step.mode)
        words = ['fly', step.peer_id, '--sense']
        if args.selector and args.selector.isdecimal():
            words += ['--mail', step.protocol]
    words += [*call_options(args), '--dry-run' if args.dry_run else '--execute']
    flight = console.parser_for(mode).parse_args(words)
    flight.console_argv = [mode.name, *words]
    capability.flight(f'{mode.name} fly', flight)
    plan = arm.plan(mode, flight, datetime.now(timezone.utc))
    label = 'OHF 2800' if mode.name == 'ohf2800' else mode.name.upper()
    print(f'Next call  {plan["call"]} on {label} at {plan["dial_hz"]} Hz')
    arm.said_first(mode, plan)
    mailsystem.warn(mode, plan.get('mail_system'))
    print(arm.spelled(plan))
    if args.dry_run or not confirm_call(args):
        return 0
    if args.selector and args.selector.isdecimal():
        with closing(room()) as current:
            check_route(current, args.selector, int(args.selector), step)
    claim.hardware.reserve()
    return arm.fly(mode, plan, flight.qualify)


def confirm_call(args):
    if args.yes:
        return True
    try:
        answer = input('Exchange mail on this service? [y/N] ')
    except EOFError:
        answer = ''
    if answer.strip().lower() in ('y', 'yes'):
        return True
    print('No call made.')
    return False


def _call(store, step, number=None):
    if step.protocol == 'lx':
        from .modem73 import contact
        return contact(store, 'send', number=number)
    if step.protocol == 'internet':
        from hfmodem.mailroom import exchange
        return exchange.run(store)
    import console
    from . import ale_gateway, capability, claim, mailgate, operator, radiopost, talk
    if step.kind == 'office':
        return radiopost.exchange_office(store)
    if step.peer_id:
        words = [step.mode, 'fly', step.peer_id, '--mail', step.protocol, '--sense', '--execute']
        if step.protocol == 'wl':
            words += ['--send', OUTBOX]
        if step.width and step.mode in operator.WIDTHS and step.mode not in ('rpr', 'ion'):
            words += ['--bw', str(step.width)]
        return console.main(words)
    if step.protocol == 'chat':
        claim.hardware.reserve()
        words = [step.station, '--mode', step.mode, '--khz', str(step.dial_hz / 1000), '--now']
        if step.width in talk.widths(step.mode):
            words += ['--bw', str(step.width)]
        return talk.run(words)
    visit = mailgate.fixed_plan(operator.station_file(), step.protocol, step.station, step.dial_hz,
                                [f'{step.mode.upper()}/{step.width}'])
    visit.require_proof = step.kind == 'direct'
    if step.kind == 'gateway':
        visit.gateways = {visit.once.peer: visit.once.service}
    capability.flight('chat', argparse.Namespace(dry_run=False))
    claim.hardware.reserve()
    return ale_gateway.operate(visit)


def call_key(step):
    key = [step.station, step.mode, step.protocol, step.kind, step.dial_hz, step.width, step.peer_id]
    if step.protocol == 'lx':
        key.append(step.reason)
    return key


def callable_step(steps):
    if steps and not steps[0].needs and steps[0].kind not in ('hold', 'relay'):
        return steps[0]


def _plan(store, args):
    from hfmodem.mailroom.address import show
    from hfmodem.mailroom.room import target
    from . import mailsystem
    plans = list(_routes(store, args.selector))
    choices = []
    for row, steps in plans:
        state = standing(store, row)
        print(f"Copy {row['copy_id']}  {one_line(show(target(row)))}  {state}")
        shown = steps[:25] if args.selector else [s for s in steps if not s.needs and s.kind != 'hold'][:3] or steps[:3]
        for step in shown:
            print('  ' + _spell_step(step))
        if len(steps) > len(shown) and not args.selector:
            print(f"  More: hfmodem mail plan {row['copy_id']}")
        if step := callable_step(steps):
            choices.append((row, step))
    if not plans:
        print('No waiting mail matches.' if args.selector else 'No mail waiting.')
    if args.action == 'plan':
        return 0
    if not choices:
        raise ValueError('No call is ready. Check hfmodem mail plan.' if plans else
                         'No call is ready. Check hfmodem mail out or write with hfmodem mail new.')
    if args.selector and not args.selector.isdecimal() and len({s.protocol for _, s in choices}) > 1:
        system = mailsystem.setting()
        choices = [(r, s) for r, s in choices if s.protocol == system]
        if not choices:
            raise ValueError('More than one service. Give a copy number from hfmodem mail out.')
    row, step = choices[0]
    if call_options(args):
        return option_call(args, step)
    print('Next call  ' + _spell_step(step), flush=True)
    if args.dry_run or not confirm_call(args):
        return 0
    with closing(room()) as current_room:
        check_route(current_room, args.selector, row['copy_id'], step)
        if step.protocol == 'lx':
            return _call(current_room, step, row['copy_id'])
        return _call(current_room, step)


def check_route(store, selector, number, step):
    current = next((steps for copy, steps in _routes(store, selector) if copy['copy_id'] == number), [])
    confirmed = os.environ.get('HFMODEM_WEB_MAIL_PLAN')
    if (not callable_step(current) or call_key(current[0]) != call_key(step)
            or confirmed and json.loads(confirmed) != [number, *call_key(step)]):
        raise ValueError('The plan changed. Run mail plan again.')


def change_copy(store, action, number):
    held = next((r for r in store.held_rows() if r['copy_id'] == number), None)
    if action == 'withdraw':
        from hfmodem.mailroom.route import queued_at
        with store._change():
            row = next((r for r in store.outbox(open_only=True) if r['copy_id'] == number), None)
            if row and (gateway := queued_at(store, row)):
                raise ValueError(f'Already queued at {one_line(gateway)}. This station cannot recall it.')
            changed = store.withdraw(number)
            if changed:
                return one_line(store.copy(number)['why'])
    elif held and held['state'] in ('refused', 'expired'):
        with closing(held_store()) as service:
            changed = service.change(held['native'], 'held', held['target_name'])
    else:
        changed = store.retry(number)
    if not changed:
        raise ValueError(f'Cannot {action} copy {number}. Check hfmodem mail out.')


def held_here(store, row, named):
    from hfmodem.mailroom.room import target
    from hfmodem.mailroom.route import expects
    return (row['route'] == 'hold' or row['target_net'] == 'bbs'
            or not row['route'] and expects(store, target(row), named))


def contact_column(store, rows):
    """Heading, cells and key for how each message crosses. All empty on a station without Reticulum."""
    if not store.mail.lx:
        return (), [()] * len(rows), ()
    from hfmodem.mailroom.reticulum import contact, spell
    words = [contact(store, row) for row in rows]
    return ('Contact',), [(w.capitalize() or '-',) for w in words], [spell(w) for w in dict.fromkeys(words) if w]


def standing(store, row):
    from hfmodem.mailroom.route import queued_at
    if row['state'] in ('waiting', 'unconfirmed') and (gateway := queued_at(store, row)):
        return f'Queued at {one_line(gateway)}'
    if row['why'] == 'paused' and row['state'] == 'waiting':
        return 'Paused'
    if row['form'] == 'internet' and row['state'] == 'unconfirmed':
        return 'May have been sent'
    labels = dict(offered='Sending', taken='Sent', unconfirmed='May have arrived')
    return labels.get(row['state'], row['state'].capitalize())


def common(argv):
    from hfmodem.mailroom.address import Box, show
    from hfmodem.mailroom.room import target
    from hfmodem.winlink import decompress
    from hfmodem.radiopost.message import open_air
    from . import radiopost
    args = common_parser().parse_args(argv)
    if args.action == 'internet' and args.dry_run:
        from hfmodem.core import config
        from hfmodem.mailroom import internet
        from . import operator
        print(internet.describe(config.load(operator.station_file()).mail.internet))
        print('Check logins only.' if args.check else 'Send waiting Internet mail and collect ' +
              ('including older mail.' if args.older else 'new mail.'))
        return 0
    if args.action == 'call':
        if args.dial is not None:
            return option_call(args)
        if args.mode or args.mail or args.bw or args.force:
            raise ValueError('Give the station call and --dial HZ.')
        if call_options(args) and not (args.selector or '').isdecimal():
            return option_call(args)
        if args.dry_run or call_options(args):
            from hfmodem.mailroom.room import Room
            from . import operator
            path = operator.data_root() / 'mailroom' / 'room.db'
            if not path.is_file():
                raise ValueError('No waiting mail. Give a station and a message to send.')
            with closing(Room.preview(path, operator.station_file())) as store:
                return _plan(store, args)
    with closing(room()) as store:
        for line in store.imports:
            print(line, file=sys.stderr)
        if args.action == 'lx':
            from . import modem73
            return modem73.command(store, args)
        if args.action == 'internet':
            from hfmodem.mailroom import exchange
            return exchange.run(store, check=args.check, older=args.older)
        if args.action in ('plan', 'call'):
            if args.selector is not None:
                args.selector = str(args.selector)
            return _plan(store, args)
        if args.action == 'box':
            from hfmodem.mailroom import signin
            if args.operation == 'list':
                for box in signin.homes(store):
                    print(one_line(show(box)))
            else:
                box = _address(store, args.mailbox)
                if args.operation == 'add':
                    key = signin.add(store, box)
                    print(f'{show(box)} HOTP, six digits, counter 0. Save this secret now.')
                    print(key)
                else:
                    signin.remove(store, box)
                    print(f'Removed {show(box)}. Mail kept.')
        elif args.action == 'book':
            if args.operation:
                store.card(args.label, [_address(store, text) for text in args.boxes])
            print('Mailbox\tCard\tSource')
            for row in store.book():
                print(one_line(show(Box(*row[:3]))), one_line(row['card']), row['source'], sep='\t')
        elif args.action == 'new':
            _new(store, args.boxes)
        elif args.action in ('retry', 'withdraw'):
            note = change_copy(store, args.action, args.number)
            print(f'Copy {args.number} ' + ('queued again.' if args.action == 'retry' else 'withdrawn.'))
            if note:
                print(note)
        elif args.action in ('out', 'held'):
            from . import planner
            cfg = planner.station_config() if args.action == 'held' else None
            from hfmodem.mailroom.evidence import summary
            if args.action == 'held' and store.mail.lx and store.mail.lx.node:
                for item in store.lx.listing()['held']:
                    print(item['address'], item['count'], 'sealed copies')
            rows = [row for row in store.outbox(open_only=args.action == 'held')
                    if args.action == 'out' or held_here(store, row, cfg.held_mail.named if cfg else ())]
            heading, contacts, key = contact_column(store, rows)
            print('Copy\tTo\tSubject\tState\tLast attempt\tSent as\tDelivery', *heading, sep='\t')
            for row, contact in zip(rows, contacts):
                state = standing(store, row)
                last = ' '.join(filter(None, (row['last'], row['station'], row['why'])))
                print(row['copy_id'], one_line(show(target(row))), one_line(row['subject']),
                      state, one_line(last) or '-', *map(one_line, summary(store, row)), *contact, sep='\t')
            print(*key, sep='\n', end='\n' if key else '')
        elif args.action in ('read', 'save', 'reply', 'forward'):
            headers = store.headers()
            header = next((r for r in headers if r['box'] == 'in' and r['id'] == args.number), None)
            if not header:
                raise ValueError('Give a message number from hfmodem mail.')
            row = store.copy(header['copy_id'], inbox=True)
            if args.action == 'save':
                _, files = _contents(row)
                if not files:
                    raise ValueError('This message has no attachments.')
                save_attachments(Message(attachments=files), args.directory)
                return 0
            if args.action != 'read':
                _new(store, getattr(args, 'boxes', ()), source=row, reply=args.action == 'reply')
                return 0
            save_with = f'hfmodem mail save {args.number} DIR'
            if row['form'] == 'wl':
                text = display_message(Message.parse(decompress(row['raw'])), save_with=save_with)
            elif row['form'] == 'rp':
                msg = open_air(row['raw'])
                text = radiopost.display(msg, session_account=store.sender_account(row['via_session']),
                                         status=store.signature_status(msg), save_with=save_with)
            else:
                body, files = _contents(row)
                text = printable(f"{row['subject']}\n\n{body}\n")
                if row['form'] == 'lx':
                    from hfmodem.mailroom.evidence import PROOF
                    from hfmodem.mailroom.reticulum import contact, spell
                    crossed = contact(store, row)
                    text = (f"From lx:{row['name']}  {PROOF[row['proof']]}\n"
                            + (spell(crossed) + '\n' if crossed else '') + text)
                if row['form'] == 'internet':
                    text = f"From {one_line(show(Box(row['net'], row['name'], row['office'])))} via Internet\n" + text
                    related = [f"Inbox {r['id']}" if r['box'] == 'in' else f"Outbox copy {r['copy_id']}"
                               for r in headers if r['thread'] == row['thread'] and r['id'] != row['id']
                               and r['form'] == 'internet' and not r['operator']]
                    if related:
                        text = 'In this thread  ' + ', '.join(related) + '\n' + text
                    if files:
                        text += '\n'.join(f'{one_line(f.name)} ({len(f.data)} bytes)' for f in files)
                        text += f'\nSave with {save_with}\n'
            page(text)
            store.read(row['id'], target(row))
        else:
            rows = [row for row in store.headers() if row['box'] == 'in']
            heading, contacts, key = contact_column(store, rows)
            print('ID\tFrom\tSubject\tDate (UTC)\tState', *heading, sep='\t')
            for row, contact in zip(rows, contacts):
                box = Box(row['net'], row['name'], row['office'])
                print(row['id'], one_line(show(box)), one_line(row['subject']), radiopost.when(row['date']),
                      row['state'].capitalize(), *contact, sep='\t')
            print(*key, sep='\n', end='\n' if key else '')
    return 0
