# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline Winlink inbox, editor/outbox and shared flight mail options.

New modes provide a Mode profile/peers source and a MailClient link using
winlink.receive's CLI seam; they need no receive-selection or mailbox code.
Delivery-test messages retain the flight metadata used by the logbook.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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

from hfmodem.winlink.message import Attachment, Message, compose, new_mid

#: What `--send` is given to ask for a delivery test rather than a named file.
DELIVERY = 'delivery'
LONG = 'long'
NOISE = 'noise'
OUTBOX = 'outbox'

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


def outbound(mode_name, peer, named, directory, now, profile=None, metadata=None, station=None,
             sender=None):
    """What this arm sends, and the record of it: (path, delivery) and either may be None.

    `outbox` returns all queued paths, oldest first. Other selectors keep their
    single-file shape. Every queued/named file exists before the rig is claimed.
    """
    if not named:
        return None, None
    kind = NOISE if named.partition(':')[0] == NOISE else named
    if kind in (DELIVERY, LONG, NOISE):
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


def send_paths(send):
    return send if isinstance(send, list) else [send] if send else []


def send_flags(send):
    return [word for path in send_paths(send) for word in ('--mail-send', str(path))]


def queue_records(send, station=None):
    """Freeze the identity and bytes of queued mail, including a named queue file."""
    directory = outbox_directory(station)
    records = []
    for path in send_paths(send):
        path = Path(path).resolve()
        if path.parent == directory and path.suffix == '.b2f':
            data = path.read_bytes()
            records.append(_queue_record(path, data, Message.parse(data)))
    return records


def _queue_record(path, data, message):
    if not message.mid or not message.get_all('To'):
        raise ValueError(f'{path} needs a MID and To recipient.')
    return dict(path=str(path.resolve()), mid=message.mid,
                sha256=hashlib.sha256(data).hexdigest())


def prepare_p2p(peer, directory, station=None, *, say=print):
    from hfmodem.winlink import summarize, write_inbox
    messages, records = [], []
    for path in queued(station):
        data = path.read_bytes()
        message = Message.parse(data)
        delivered = _p2p_accepted(path, hashlib.sha256(data).hexdigest())
        if (peer.upper() in {recipient.upper() for recipient in message.recipients}
                and peer.upper() not in delivered):
            messages.append(message)
            records.append(_queue_record(path, data, message))

    def finish(session):
        write_inbox(session, directory)
        transcript = summarize(session)
        say(transcript)
        archive_sent(records, transcript, peer=peer)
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


def archive_sent(records, transcript, *, peer=None):
    """Only a completed session's accepted messages leave the queue.

    Reuse the logbook's per-MID acceptance/peer-turn evidence, scoped to closed
    sessions. An FS answer alone or an unrelated successful session is not enough.
    """
    from logbook_view import link
    text = link.ANSI.sub('', transcript)
    accepted = set()
    for part in re.split(r'\bmail: stage ', text)[1:]:
        if re.match(r'closed\s*\n', part):
            accepted.update(link.mail(part)['sent'])
    moved = []
    for record in records:
        if record['mid'] not in accepted:
            continue
        path = Path(record['path'])
        with _mail_lock(path.with_suffix('.lock')):
            if not path.exists():
                continue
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
                recipients = {r.upper() for r in Message.parse(data).recipients}
                if not recipients <= delivered:
                    continue
            sent = path.parent / 'sent' / path.name
            sent.parent.mkdir(exist_ok=True)
            # An exclusive hard link avoids replacing an existing sent message.
            # Both paths are on the same filesystem; unlink only after preservation.
            os.link(path, sent)
            path.unlink()
            state.unlink(missing_ok=True)
            moved.append(str(sent))
    return moved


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
    to = [item.strip() for value in fields['to'] for item in value.split(',') if item.strip()]
    cc = [item.strip() for value in fields['cc'] for item in value.split(',') if item.strip()]
    if not to:
        return None
    if len(fields['subject']) != 1:
        raise ValueError('Use exactly one Subject header.')
    if any(any(c.isspace() or ord(c) < 32 for c in address) for address in to + cc):
        raise ValueError('Use comma-separated callsigns or email addresses in To and Cc.')
    return dict(to=to, cc=cc, subject=fields['subject'][0], body=parts[1])


def editor_command():
    editor = os.environ.get('EDITOR') or os.environ.get('VISUAL')
    return shlex.split(editor) if editor else [shutil.which('nano') or shutil.which('vi') or 'vi']


def edit_message(args, original=None):
    from hfmodem.core import config
    from .operator import station_file
    sender = config.mycall(str(station_file()))
    if not sender:
        raise ValueError('Set station.mycall in your station file before composing mail.')
    directory = outbox_directory()
    if original is None:
        original = template(args.to, args.cc, args.subject)
    command = editor_command()
    if not command:
        raise ValueError('VISUAL/EDITOR must name an editor command.')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.txt',
                                     prefix='winlink-', delete=False) as draft:
        draft.write(original)
        path = Path(draft.name)
    try:
        if subprocess.call([*command, str(path)]) != 0:
            raise ValueError('Editor exited unsuccessfully; no message queued.')
        with path.open(encoding='utf-8', newline='') as saved:
            parsed = parse_template(saved.read(), original)
        if parsed is None:
            path.unlink()
            print('Aborted: unchanged template or empty To; no message queued.')
            return 0
        message = compose(sender, mbo=sender, mid=new_mid(),
                          date=datetime.now(timezone.utc), **parsed)
        data = message.render()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f'{message.mid}.b2f'
        with target.open('xb') as output:
            output.write(data)
    except BaseException:
        print(f'Draft kept at {path}')
        raise
    path.unlink()
    print(f'MID: {message.mid}\nTo: {", ".join(message.get_all("To"))}\n'
          f'Cc: {", ".join(message.get_all("Cc"))}\nSubject: {message.subject}\n'
          f'Size: {len(data)} bytes\nSend: --send {shlex.quote(str(target))}\n'
          'Send the whole queue: --send outbox')
    return 0


def receive_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='list waiting CMS mail and defer every proposal')
    group.add_argument('--fetch', nargs='+', metavar='MID', help='pull only these MIDs or unique prefixes; defer the rest')
    group.add_argument('--choose', action='store_true', help='choose messages at each proposal batch; timeout defers all')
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


def inbox_directories():
    """write_inbox destinations: per-flight mail/ and older per-mode mail/."""
    from . import modes, operator
    directories = set((operator.data_root() / 'working').glob('*/mail'))
    directories.update(operator.data_root().glob('**/mail'))
    directories.add(operator.ROOT / 'logs' / 'mail')
    for name in modes.KNOWN:
        mode = modes.resolve(name)
        directories.update(mode.arms.glob('*/mail'))
        directories.add(mode.arms.parent / 'mail')
    return sorted(directories)


def inbox_messages():
    found = {}
    for directory in inbox_directories():
        for path in sorted(directory.glob('*.b2f')):
            try:
                message = Message.parse(path.read_bytes())
            except (OSError, ValueError) as error:
                print(f'Cannot read {path}: {error}', file=sys.stderr)
                continue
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
            print('No saved check. Use console <mode> fly GATEWAY --check.')
            return 0
        print(f'Last check: {record["checked_utc"]} via {record["gateway"]}'
              + ('' if record['complete'] else ' (incomplete session)'))
        print('MID\tFrom\tSubject\tSize (bytes)')
        for row in record['messages']:
            print(f'{row["mid"]}\t{row["sender"]}\t{row["subject"]}\t{row["size"]}')
        return 0
    state = read_state()
    print('MID\tFrom\tSubject\tDate\tSize (bytes)\tState')
    for mid, (message, path) in sorted(inbox_messages().items(), key=lambda item: (item[1][0].get('Date'), item[0])):
        print(f'{mid}\t{message.sender}\t{message.subject}\t{message.get("Date")}\t'
              f'{path.stat().st_size}\t{"read" if mid in state else "unread"}')
    return 0


def display_message(message):
    headers = '\n'.join(f'{key}: {value}' for key, value in message.headers)
    text = headers + '\n\n' + message.body.decode('latin-1').replace('\r\n', '\n')
    if message.attachments:
        text += '\n\nAttachments (save with --save DIR):\n'
        text += '\n'.join(f'{a.name}\t{len(a.data)} bytes' for a in message.attachments)
    # Keep mail from controlling the operator terminal (including less -R).
    return ''.join(c if c in '\n\t' or c.isprintable() else f'\\x{ord(c):02x}' for c in text) + '\n'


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


def save_attachments(message, directory):
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    for attachment in message.attachments:
        name = attachment.name.replace('\\', '/').rsplit('/', 1)[-1]
        if name in ('', '.', '..') or any(ord(c) < 32 for c in name):
            raise ValueError(f'Unsafe attachment name: {attachment.name!r}')
        target = directory / name
        with target.open('xb') as output:
            output.write(attachment.data)
        print(f'Saved {target} ({len(attachment.data)} bytes)')


def response_template(message, *, forward=False, to=()):
    prefix = 'Fwd:' if forward else 'Re:'
    subject = message.subject if message.subject.lower().startswith(prefix.lower()) else f'{prefix} {message.subject}'
    recipients = list(to) if forward else [message.sender.removeprefix('SMTP:')]
    quoted = '\n'.join('> ' + line for line in display_message(message).rstrip().splitlines())
    return template(recipients, subject=subject) + '\n' + quoted + '\n'


def run_namespace(argv):
    if argv[:1] == ['mail']:
        return run(argv[1:])
    parser = argparse.ArgumentParser(prog='console wl', description='Winlink mail: `console wl mail --help` lists the commands.')
    parser.add_argument('function', choices=['mail'])
    parser.parse_args(argv)
    return 0


def run(argv):
    if argv[:1] == ['listen']:
        from . import capability, chat
        options = ['--mail', *argv[1:]]
        capability.flight('chat', chat.parser(None).parse_args(options))
        return chat.run(options, protocol=None)
    parser = argparse.ArgumentParser(prog='console wl mail', description='Read and write Winlink mail offline, or answer stations that call with it.')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('listen', help='answer P2P mail beside chat on one multimode listener')
    new = sub.add_parser('new', help='edit a plain To/Cc/Subject/body template in EDITOR')
    new.add_argument('--to', nargs='+', action='extend', default=[], metavar='CALL_OR_ADDR')
    new.add_argument('--cc', nargs='+', action='extend', default=[], metavar='CALL_OR_ADDR')
    new.add_argument('--subject', default='', metavar='TEXT')
    sub.add_parser('list', help='show queued messages, oldest first')
    inbox = sub.add_parser('inbox', help='received messages across all flights')
    inbox.add_argument('--pending', action='store_true', help='show the last CMS check')
    read = sub.add_parser('read', help='read a message through PAGER, less, or plain output')
    read.add_argument('mid', metavar='MID')
    read.add_argument('--save', metavar='DIR', help='save attachments, without overwriting files')
    reply = sub.add_parser('reply', help='edit and queue a quoted reply')
    reply.add_argument('mid', metavar='MID')
    forward = sub.add_parser('forward', help='edit and queue a quoted forward')
    forward.add_argument('mid', metavar='MID')
    forward.add_argument('--to', nargs='+', default=[], metavar='CALL_OR_ADDR')
    args = parser.parse_args(argv)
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
    paths = queued()
    print(f'Outbox: {outbox_directory()}')
    if not paths:
        print('No queued messages.')
    else:
        print('MID\tTo\tSubject\tSize (bytes)\tAge')
        now = datetime.now(timezone.utc).timestamp()
        for path in paths:
            data = path.read_bytes()
            message = Message.parse(data)
            age = max(0, int(now - path.stat().st_mtime))
            print(f'{message.mid}\t{", ".join(message.get_all("To"))}\t{message.subject}\t'
                  f'{len(data)}\t{age // 86400}d {age // 3600 % 24}h {age // 60 % 60}m')
    return 0
