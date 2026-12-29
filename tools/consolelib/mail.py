# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline Winlink inbox, editor/outbox and shared flight mail options.

New modes provide a Mode profile/peers source and a MailClient link using
winlink.receive's CLI seam; they need no receive-selection or mailbox code.
Delivery-test messages retain the flight metadata used by the logbook.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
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
    data = render(delivery['mode'], delivery['gateway'],
                  datetime.fromisoformat(delivery['composed_utc']),
                  delivery['mid'], delivery.get('profile'), delivery.get('metadata'),
                  sender=delivery.get('sender'), recipient=delivery.get('recipient'),
                  kind=delivery.get('kind', DELIVERY), noise=delivery.get('noise')).render()
    if hashlib.sha256(data).hexdigest() != delivery['sha256']:
        raise ValueError('The delivery message does not rebuild from its own record.')
    Path(delivery['path']).write_bytes(data)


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


def queued(station=None):
    return sorted((p for p in outbox_directory(station).glob('*.b2f') if p.is_file()),
                  key=lambda p: (p.stat().st_mtime_ns, p.name))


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
    directory = outbox_directory(station)
    records = []
    for path in send_paths(send):
        path = Path(path).resolve()
        if path.parent == directory and path.suffix == '.b2f':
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


def prepare_p2p(peer, directory, station=None, *, say=print):
    from hfmodem.core import claim
    from hfmodem.core.contactlog import atomic_json
    from hfmodem.winlink import summarize, write_inbox
    from . import gateways, modes, operator
    messages, records = [], []
    for path in queued(station):
        data = path.read_bytes()
        message = Message.parse(data)
        delivered = _p2p_accepted(path, hashlib.sha256(data).hexdigest())
        if (peer.upper() in {recipient.upper() for recipient in message.recipients}
                and peer.upper() not in delivered):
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


def _p2p_accepted(path, digest):
    state = path.with_suffix('.p2p.json')
    row = json.loads(state.read_text()) if state.exists() else {}
    return set(row.get('accepted', ())) if row.get('sha256') == digest else set()


def archive_sent(records, transcript, *, peer=None, moved=None):
    """Move the messages the far end took from the queue to `sent/`.

    The evidence is the logbook's (`link.mail`), and the client's closing line must also say
    that the body was prepared. An FS answer alone is not enough, nor is a close while bytes
    are unconfirmed. An error of the far end's leaves the last message in the queue, and not
    those it went on past. One message that cannot be moved does not keep the others in the queue,
    and `moved` lists those that went.
    """
    from logbook_view import link
    transcript = link.ANSI.sub('', transcript)
    prepared = set(re.findall(r'\bmail: prepared (\w+) — accepted\b', transcript))
    accepted = prepared & set(link.mail(transcript)['sent'])
    moved, failures = [] if moved is None else moved, []
    for record in records:
        if record['mid'] not in accepted:
            continue
        try:
            sent = _retire(record, peer)
        except (OSError, ValueError) as error:
            failures.append(error)
        else:
            moved += [str(sent)] if sent else []
    if failures:
        raise failures[0]
    return moved


def _retire(record, peer):
    """Where an accepted message now is, or None when it is gone or other recipients still wait for it."""
    path = Path(record['path'])
    with _mail_lock(path.with_suffix('.lock')):
        if not path.exists():
            return None
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record['sha256']:
            raise ValueError(f'Queued message changed; leaving {path} queued.')
        state = path.with_suffix('.p2p.json')
        if peer is not None:
            delivered = _p2p_accepted(path, record['sha256']) | {peer.upper()}
            with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False,
                                             encoding='utf-8') as output:
                json.dump(dict(sha256=record['sha256'], accepted=sorted(delivered)), output)
                temporary = Path(output.name)
            temporary.replace(state)
            if not {r.upper() for r in Message.parse(data).recipients} <= delivered:
                return None
        sent = path.parent / 'sent' / path.name
        sent.parent.mkdir(exist_ok=True)
        # An exclusive hard link avoids replacing an existing sent message.
        # Both paths are on the same filesystem; unlink only after preservation.
        os.link(path, sent)
        path.unlink()
        state.unlink(missing_ok=True)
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
                       at=record['started_utc'], fate=fate))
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
    for batch in ([only] if only else sorted(batches, key=lambda b: logbook.moment(b['at']), reverse=True)):
        peer = batch['p2p']
        left = [row for row in batch['rows'] if (row['mid'], peer) not in done
                and not (peer and peer in _p2p_accepted(Path(row['path']), row['sha256']))]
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
    argv = list(record.get('console_argv') or ())
    if argv[:2] == [mode, 'fly']:
        at = next((n for n, word in enumerate(argv) if word.partition('=')[0] == '--send'), None)
        if at is None:
            at = len(argv) if '--' not in argv else argv.index('--')
        else:
            del argv[at:at + (1 if '=' in argv[at] else 2)]
        said = [] if any(word.partition('=')[0] == '--mail' for word in argv) else ['--mail', 'wl']
        words = ['tools/console', *argv[:at], *said, '--send', AGAIN, *argv[at:]]
        return subprocess.list2cmdline(words) if sys.platform == 'win32' else shlex.join(words)
    peer = record['peer']
    words = ['tools/console', mode, 'fly', peer.get('id') or record['call']]
    if record.get('band_m') and record['band_m'] in modes.resolve(mode).bands:
        words += ['--band', str(record['band_m'])]
    words += ['--mail', 'wl']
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
    directory = outbox_directory()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{message.mid}.b2f'
    with tempfile.NamedTemporaryFile(dir=directory, prefix='.', suffix='.tmp', delete=False) as output:
        temporary = Path(output.name)
    # Windows removes no file that is still open.
    try:
        with temporary.open('wb') as output:
            output.write(message.render())
            output.flush()
            os.fsync(output.fileno())
        os.link(temporary, target)          # refuses to replace a message that is there
    finally:
        temporary.unlink()
    sync_directory(directory)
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


def receive_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='list waiting Winlink CMS mail and defer every proposal')
    group.add_argument('--fetch', nargs='+', metavar='MID', help='pull only these Winlink MIDs or unique prefixes; defer the rest')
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
    # Every flight consults the same inbox as `wl mail inbox`, even without
    # selective fetching; older flights contain both held MIDs and restarts.
    if not any((options['check'], options['fetch'], options['choose'])):
        options = {}
    options['inbox_dirs'] = [str(p) for p in inbox_directories()]
    return ['--mail-receive', json.dumps(options)]


def inbox_directories(*, everywhere=True):
    """write_inbox destinations: per-flight mail/ and older per-mode mail/.

    Without `everywhere`, only the places mail is written now, which are quick to list.
    """
    from . import modes, operator
    directories = set((operator.data_root() / 'working').glob('*/mail'))
    directories.update((operator.data_root() / 'working').glob('*/*/*/mail'))
    if everywhere:
        directories.update(operator.data_root().glob('**/mail'))
    directories.add(operator.ROOT / 'logs' / 'mail')
    for name in modes.KNOWN:
        mode = modes.resolve(name)
        directories.update(mode.arms.glob('*/mail'))
        directories.add(mode.arms.parent / 'mail')
    return sorted(directories)


def inbox_messages(directories=None, *, known=None):
    """{MID: (message, file)} of the received mail. `known` keeps what was read for the next time."""
    found, known = {}, {} if known is None else known
    for directory in inbox_directories() if directories is None else directories:
        for path in sorted(directory.glob('*.b2f')):
            try:
                key = path, path.stat().st_mtime_ns
                if key not in known:
                    known[key] = Message.parse(path.read_bytes())
            except (OSError, ValueError) as error:
                print(f'Cannot read {path}: {error}', file=sys.stderr)
                continue
            message = known[key]
            if message.mid:
                found.setdefault(message.mid, (message, path))
    return found


def read_state_path():
    from .operator import data_root
    return data_root() / 'winlink' / 'read.json'


def read_state():
    path = read_state_path()
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def mark_read(mid):
    path = read_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _mail_lock(path.parent / 'read.lock'):
        state = read_state()
        state[mid] = datetime.now(timezone.utc).isoformat()
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False,
                                         encoding='utf-8') as output:
            json.dump(state, output, indent=2)
            temporary = Path(output.name)
        temporary.replace(path)


def find_message(prefix):
    from hfmodem.winlink.receive import match_prefixes
    messages = inbox_messages()
    matches = match_prefixes([prefix], messages)
    if not matches:
        raise ValueError(f'No received message matches {prefix!r}.')
    return messages[matches.pop()][0]


def last_pending():
    records = []
    for directory in inbox_directories():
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
              path.stat().st_size, 'read' if mid in state else 'unread', sep='\t')
    return 0


def display_message(message):
    headers = '\n'.join(f'{key}: {value}' for key, value in message.headers)
    text = headers + '\n\n' + body_text(message)
    if message.attachments:
        text += '\n\nAttachments (save with --save DIR):\n'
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


def held_store():
    """The answering station's held mail, or None where it has none."""
    from hfmodem.core import config
    from hfmodem.winlink.held import HeldMail
    from .operator import mode_root, station_file
    path = station_file()
    cfg = config.load(path) if path.is_file() else None
    return HeldMail.open(mode_root('vara-chat') / 'mail' / 'held', cfg.held_mail if cfg else config.HeldMail(),
                         os.environ.get('MYCALL') or (cfg.station.mycall if cfg else '') or 'N0CALL')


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
