# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost mail: the station's account, its queue and inbox, and calls."""
import argparse
import base64
from datetime import datetime, timezone
import json
import mimetypes
from pathlib import Path
import time
import urllib.error
import urllib.request

from hfmodem.core import config
from hfmodem.radiopost.errors import RadioPostError
from hfmodem.radiopost.identity import (GATEWAY, RECEIVE, SEND, DeviceKey, OfficeKey, base_call, callsign,
                                        issue, key_id, lowercase)
from hfmodem.radiopost.message import (EMERGENCY, HELD, PRIORITY, ROUTINE, Message, display_body, id_bytes,
                                       id_text)
from hfmodem.radiopost.session import AUTO, Caller
from hfmodem.radiopost.store import Store
from hfmodem.winlink.message import Attachment

from . import mail
from .operator import data_root, station_file

POST_OFFICE = 'https://po.radiopost.org/rp/v1'
PRIORITIES = dict(routine=ROUTINE, priority=PRIORITY, emergency=EMERGENCY)


def store():
    return Store(data_root() / 'radiopost' / 'station.db')


def when(stamp):
    try:
        return datetime.fromtimestamp(stamp, timezone.utc).strftime('%Y-%m-%d %H:%MZ')
    except (OverflowError, OSError, ValueError):
        return str(stamp)


def hexadecimal(written, size=None):
    try:
        value = bytes.fromhex(written)
    except ValueError:
        value = b''
    if not value or size not in (None, len(value)):
        raise ValueError(f'Expected {size or "some"} bytes in hexadecimal, got {written[:20]!r}.')
    return value


def account(held):
    credential = held.credential
    if credential is None:
        raise ValueError('This station has no RadioPost credential yet: give `console rp key` to your post '
                         'office, then `console rp credential` what it returns.')
    return credential


# -- reading and writing

def one_line(text):
    """A sender's text in one field of ours, whatever line breaks and tabs it holds."""
    return mail.printable(text).replace('\n', ' ').replace('\t', ' ')


def display(message, *, session_account=None):
    lines = [f'From: {one_line(message.sender)}', f'To: {one_line(", ".join(message.to))}']
    if message.cc:
        lines.append(f'Cc: {one_line(", ".join(message.cc))}')
    lines += [f'Date: {when(message.date)}', f'Subject: {one_line(message.subject)}', f'ID: {message.id}']
    if message.priority:
        lines.append('Priority: ' + {PRIORITY: 'priority', EMERGENCY: 'emergency'}.get(
            message.priority, str(message.priority)))
    if message.reply_to:
        lines.append(f'In reply to: {id_text(message.reply_to)}')
    if session_account is not None and not message.sender.lower() == session_account.address.lower():
        lines.append(f'Handed over by: {session_account.address}')
    text = '\n'.join(lines) + '\n\n' + display_body(message)
    if message.files:
        text += '\n\nAttachments (save with --save DIR):\n'
        text += '\n'.join(f'{one_line(item[1])}\t{len(item[3])} bytes' for item in message.files)
    if (message.flags or 0) & HELD and message.held:
        text += '\n\nHeld at the post office:\n'
        text += '\n'.join(f'{one_line(item[1])}\t{item[3]} bytes' for item in message.held)
    return mail.printable(text) + '\n'


def find(held, prefix):
    found = [row for row in held.inbox() if id_text(row.id).startswith(prefix.lower())]
    if len(found) != 1:
        raise ValueError(f'{len(found)} received messages have an ID that starts with {prefix!r}.')
    return found[0]


def attachments(paths):
    for path in map(Path, paths):
        kind = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        yield path.name, kind, path.expanduser().read_bytes()


def write(held, original, *, files=(), priority=ROUTINE, reply_to=None):
    credential, files = account(held), list(attachments(files))
    # Attachments too large are refused before the message is written, not after.
    Message.compose(credential.address, [credential.address], '', '', files=files)
    with mail.edited(original, 'radiopost-') as parsed:
        if parsed is None:
            return 0
        for address in parsed['to'] + parsed['cc']:
            if not all(address.partition('@')[::2]):
                raise ValueError(f'{address!r} is not an address: RadioPost mail goes to name@domain.')
        message = Message.compose(credential.address, files=files, priority=priority, reply_to=reply_to, **parsed)
        air = message.air()
        held.queue(message, air)
    print(f'ID: {message.id}\nTo: {", ".join(message.recipients)}\nSubject: {message.subject}\n'
          f'Size on the air: {len(air)} bytes\nSend: console rp mail call CALL')
    return 0


def response(message, *, forward=False, to=()):
    prefix = 'Fwd:' if forward else 'Re:'
    subject = one_line(message.subject)
    if not subject.lower().startswith(prefix.lower()):
        subject = f'{prefix} {subject}'
    return (mail.template(to if forward else [one_line(message.sender)], subject=subject) + '\n'
            + mail.quoted(display(message)))


def list_queue(held):
    queue = held.queued()
    print('ID\tTo\tSubject\tSize (bytes)\tDate' if queue else 'No queued messages.')
    for item in queue:
        print(f'{item.message.id}\t{one_line(", ".join(item.waiting_for))}\t{one_line(item.message.subject)}\t'
              f'{len(item.air)}\t{when(item.message.date)}')
    for content_id in held.unreadable:
        print(f'{id_text(content_id)}\tcannot be read, so it is never offered: withdraw it')
    return 0


def list_inbox(held):
    rows = held.inbox()
    print('ID\tFrom\tSubject\tReceived' if rows else 'No received messages.')
    for row in rows:
        print(f'{"" if row.read else "* "}{row.message.id}\t{one_line(row.message.sender)}\t'
              f'{one_line(row.message.subject)}\t{when(row.received)}')
    return 0


def read(held, args):
    row = find(held, args.id)
    mail.page(display(row.message, session_account=held.sender_account(row.session)))
    if args.save:
        saved = [Attachment(item[1], item[3]) for item in row.message.files or ()]
        mail.save_attachments(argparse.Namespace(attachments=saved), args.save)
    held.mark_read(row.id)
    return 0


# -- on the air

def report(session, *, say=print):
    for line in session.log_lines:
        say(f'RadioPost: {mail.printable(line)}')
    say(f'RadioPost: {len(session.sent)} sent, {len(session.received)} received'
        + (f'; {session.failure}' if session.failure else ''))


def answer(listener, *, say=print):
    """RadioPost callers answered on the station listener; the caller closes it."""
    from hfmodem.station.listener_radiopost import RadioPostAnswer
    held = store()
    try:
        credential = account(held)
        service = RadioPostAnswer(listener, held, finished=lambda link, session: report(session, say=say))
    except BaseException:
        held.close()
        raise
    say(f'RadioPost: taking mail for {credential.address}')
    return service


def modem(args):
    """The station's running VARA or ARDOP host, as `hfhost` names it."""
    from hfhost.config import ModemConfig
    from hfmodem.core.config import load
    path = station_file()
    if not path.is_file():
        raise ValueError('Set HFMODEM_STATION to your station.toml; it names the modem to call through.')
    station = load(path)
    found = [name for name in ('vara', 'ardop', 'aether')
             if (lane := station.protocols.get(name)) is not None and lane.enabled and lane.cmd_port]
    if args.mode:
        found = [name for name in found if name == args.mode]
    if not found:
        raise ValueError(f'{path} enables no {args.mode or "VARA, ARDOP or Aether HF"} host with a cmd_port.')
    lane = station.protocols[found[0]]
    return station.station.mycall, ModemConfig(
        found[0], lane.cmd_port, lane.data_port or lane.cmd_port + 1, dialect='ardop' if found[0] == 'ardop' else 'vara',
        bandwidth=str(args.bw or 500))


def gateways(mode=None, band=None):
    from .directory import stations
    from .gateways import RADIOPOST
    return [one for one in stations(mode=mode, band=band)
            if not one.get('inactive_since') and RADIOPOST in one.get('sources', ())]


def gateway_call(peer, args):
    import console
    from . import claim, modes
    mode = modes.resolve(peer['mode'])
    words = ['fly', peer['id'], '--mail', 'rp', '--sense', '--execute' if args.execute else '--dry-run']
    if args.bw and mode.name not in ('pactor', 'rpr'):
        words += ['--bw', str(args.bw)]
    flight = console.parser_for(mode).parse_args(words)
    flight.console_argv = [mode.name, *words]
    if args.auto != AUTO or args.want:
        for value in args.want:
            id_bytes(value)
        flight.post_receive = dict(auto=args.auto, want=args.want)
    claim.hardware.reserve()
    return console.dispatch(mode, flight)


def fly(held, args):
    from hfhost.client import AttachError
    from hfhost.link import open_link
    from hfhost.transcript import Transcript
    from hfmodem.radiopost.link import call
    credential = account(held)
    if args.host is None and (args.mode not in ('vara', 'ardop') or args.gateway or args.band):
        matches = [peer for peer in gateways(args.mode, args.band) if peer['call'] == args.call.upper()]
        for peer in matches:
            if args.bw in (None, peer.get('bw_hz')):
                return gateway_call(peer, args)
        if matches or args.band or args.mode in ('mercury', 'data2g', 'ion', 'pactor', 'rpr'):
            raise ValueError(f'No matching RadioPost channel for {args.call}. Run console peers refresh.')
    args.host = args.host or '127.0.0.1'
    mycall, config = modem(args)
    if base_call(mycall) != base_call(credential.operator):
        print(f'warning: the station is {mycall}, and the credential is for {credential.operator}')
    if time.time() >= credential.expires:
        print(f'warning: the credential expired {when(credential.expires)}')
    session = Caller(held, args.call, direct=not args.gateway, auto=args.auto,
                     want=[id_bytes(value) for value in args.want])
    print(f'{credential.address} calls {session.called} through {config.name} at {args.host}:{config.cmd_port}, '
          f'{config.bandwidth} Hz, with {len(held.queued())} queued')
    if not args.execute:
        print('Nothing was sent. Add --execute to call on the frequency the station is on now.')
        return 0
    directory = data_root() / 'radiopost' / 'calls'
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    link = open_link(config, args.host, Transcript(directory / f'{stamp}-{config.name}.jsonl'))
    try:
        link.configure(mycall)
        try:
            link.attach()
        except AttachError as error:
            raise ValueError(f'No {config.name} modem answers at {args.host}:{config.cmd_port}; '
                             'start the station first.') from error
        call(link, session, say=lambda text: print(text, flush=True))
    finally:
        link.close()
    report(session)
    return 1 if session.failure else 0


def listen(argv):
    from . import capability, chat
    options = ['--radiopost', *argv]
    capability.flight('chat', chat.parser(None).parse_args(options))
    return chat.run(options, protocol=None)


# -- the account

def show_credential(credential):
    rights = [name for name, flag in (('send', SEND), ('receive', RECEIVE), ('gateway', GATEWAY))
              if credential.flags & flag]
    print(f'Address: {credential.address}\nOperator: {credential.operator}\nSerial: {credential.serial}\n'
          f'Valid: {when(credential.issued)} to {when(credential.expires)}\nRights: {", ".join(rights)}\n'
          f'Signed by key: {credential.kid.hex()} of {credential.domain}')


def keep_credential(held, written):
    path = Path(written).expanduser()
    # A file from a post office holds the hexadecimal form or the bytes themselves.
    data = path.read_bytes() if len(written) < 256 and path.is_file() else written.encode()
    try:
        data = hexadecimal(data.decode('ascii').strip())
    except (UnicodeError, ValueError):
        if not path.is_file():
            raise
    credential = held.keep_credential(data)
    try:
        held.offices.verify(credential.raw, time.time())
    except RadioPostError as error:
        print(f'warning: kept, but {error}')
    show_credential(credential)


def ask(url, body=None):
    request = urllib.request.Request(url, headers={'Content-Type': 'application/json'} if body else {},
                                     data=json.dumps(body).encode() if body else None)
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        try:
            said = json.load(error)
        except ValueError:
            said = {}
        why = mail.printable(str(said.get('detail') or said.get('title') or error.reason))
        raise ValueError(f'The post office refused: {said.get("code", error.code)}, {why}') from None


def apply(held, args):
    """Ask a post office for an account (RP-5 §6.7), or ask how that stands."""
    if args.address:
        if not (args.name and args.contact):
            raise ValueError('An application needs --name, as on the licence, and --contact, an e-mail address.')
        address, office = lowercase(args.address), args.office.rstrip('/')
        operator = base_call(callsign(args.operator or config.load(station_file()).station.mycall))
        body = dict(address=address, operator=operator, name=args.name, contact=args.contact,
                    device=unpadded(held.device.public),
                    signature=unpadded(held.device.sign_application(address, operator, office)))
        print(f'To: {office}\nAddress: {address}\nCallsign: {operator}\nName: {args.name}\nContact: {args.contact}')
        if not args.execute:
            print('Nothing sent. Add --execute to apply.')
            return
        answer = ask(f'{office}/applications', body)
        held.keep_application(office, answer['application'])
    elif held.application:
        office, application = held.application
        answer = ask(f'{office}/applications/{application}')
    else:
        raise ValueError('No application has been made from this station.')
    status = mail.printable(str(answer['status']))
    print(f'Application: {status}' + (f', until {when(answer["expires"])}' if 'expires' in answer else ''))
    if answer.get('text'):
        print(mail.printable(answer['text']))
    if 'credential' in answer:
        raw = answer['credential']
        keep_credential(held, base64.urlsafe_b64decode(raw + '=' * (-len(raw) % 4)).hex())


def unpadded(data):
    return base64.urlsafe_b64encode(data).decode().rstrip('=')


def issue_credential(held, args):
    """A private post office, for stations that exchange mail only by radio."""
    address, operator = args.address, callsign(args.operator)
    name, _, domain = address.partition('@')
    if not name or not domain:
        raise ValueError(f'{address!r} is not an address.')
    key, serial = held.office(domain)
    now = int(time.time())
    raw = issue(DeviceKey(key), serial=serial, address=address, operator=operator,
                device=hexadecimal(args.key, 32), issued=now, expires=now + args.days * 86400)
    public = DeviceKey(key).public
    held.trust(domain, OfficeKey(public))
    print(f'Give {operator} these two commands:\n'
          f'console rp trust {domain} {public.hex()}\nconsole rp credential {raw.hex()}')


def build_parser():
    parser = argparse.ArgumentParser(prog='hfmodem rp', description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('peers', help='list saved RadioPost gateways')
    sub.add_parser('key', help="this station's public key, for a post office to sign")
    credential = sub.add_parser('credential', help='show or keep the credential a post office issued')
    credential.add_argument('value', nargs='?', metavar='HEX|FILE',
                            help='what the post office returned, or a file that holds it; without it, show the one kept')
    ask_for = sub.add_parser('apply', help='ask a post office for an account; with no arguments, ask how that stands')
    ask_for.add_argument('address', nargs='?', help='the address wanted, such as n0call@radiopost.org')
    ask_for.add_argument('--name', help='your name as on your licence')
    ask_for.add_argument('--contact', metavar='EMAIL', help='where the post office may write about the application')
    ask_for.add_argument('--operator', metavar='CALL', help="your callsign; default the station's")
    ask_for.add_argument('--office', default=POST_OFFICE, metavar='URL', help='default %(default)s')
    ask_for.add_argument('--execute', action='store_true', help='send it; without this it is only shown')
    trust = sub.add_parser('trust', help='accept accounts of a post office; with no arguments, list those trusted')
    trust.add_argument('domain', nargs='?', help='the domain in its addresses')
    trust.add_argument('key', nargs='?', metavar='KEYHEX', help='its public key')
    trust.add_argument('not_before', nargs='?', type=int, help='first Unix time the key is good for')
    trust.add_argument('not_after', nargs='?', type=int, help='last Unix time the key is good for')
    distrust = sub.add_parser('distrust', help='stop accepting accounts of a post office')
    distrust.add_argument('domain', help='the domain in its addresses')
    office = sub.add_parser('issue', help='sign a credential as a private post office of your own')
    office.add_argument('address', help='the RadioPost address the account gets')
    office.add_argument('operator', metavar='CALL', help='the callsign it is for')
    office.add_argument('key', metavar='KEYHEX', help="what that station's `console rp key` prints")
    office.add_argument('--days', type=int, default=365, help='days the credential is good for (default %(default)s)')
    box = sub.add_parser('mail', help='write, read and exchange mail').add_subparsers(
        dest='mail', help='what to do; without one, show the inbox and the queue')
    new = box.add_parser('new', help='edit a plain To/Cc/Subject/body template in EDITOR')
    for name, text in (('--to', 'who gets it'), ('--cc', 'who gets a copy')):
        new.add_argument(name, nargs='+', action='extend', default=[], metavar='ADDR', help=text)
    new.add_argument('--subject', default='', metavar='TEXT', help='the subject line')
    box.add_parser('list', help='messages waiting to be sent')
    box.add_parser('inbox', help='received messages; * marks unread')
    reads = box.add_parser('read', help='read a message through PAGER, less, or plain output')
    reads.add_argument('--save', metavar='DIR', help='save attachments, without overwriting files')
    reply = box.add_parser('reply', help='edit and queue a quoted reply')
    forward = box.add_parser('forward', help='edit and queue a quoted forward')
    forward.add_argument('--to', nargs='+', default=[], metavar='ADDR', help='who gets it')
    withdraw = box.add_parser('withdraw', help='take a message off the queue')
    for command in (reads, reply, forward, withdraw):
        command.add_argument('id', metavar='ID', help='a content ID, or its first letters')
    for command in (new, reply, forward):
        command.add_argument('--file', nargs='+', action='extend', default=[], metavar='PATH', help='attach files')
        command.add_argument('--priority', choices=PRIORITIES, default='routine',
                             help='how soon it should go (default %(default)s)')
    flight = box.add_parser('call', help='tune a listed gateway or call through a running modem')
    flight.add_argument('call', metavar='CALL', help='the station to call')
    from .modes import KNOWN
    flight.add_argument('--mode', choices=KNOWN,
                        help='the mode to call in')
    flight.add_argument('--band', type=int, help='choose a listed gateway channel on this band in metres')
    flight.add_argument('--bw', type=int, metavar='HZ', help='bandwidth (default listed width or 500)')
    flight.add_argument('--host', help='use this running modem host instead of tuning a listed channel')
    flight.add_argument('--gateway', action='store_true', help='CALL is a RadioPost gateway, not another station')
    flight.add_argument('--auto', type=int, default=AUTO, metavar='BYTES',
                        help=f'fetch waiting messages up to this size (default {AUTO})')
    flight.add_argument('--want', nargs='+', default=[], metavar='ID', help='fetch these larger messages too')
    flight.add_argument('--execute', action='store_true', help='call now; without it the plan is only printed')
    box.add_parser('listen', help='answer RadioPost callers beside chat; takes `console chat` options')
    return parser


def run(argv):
    if argv[:2] == ['mail', 'listen']:
        return listen(argv[2:])
    args = build_parser().parse_args(argv)
    if args.action == 'peers':
        from .bbs import post_list
        peers = gateways()
        print('\n'.join(post_list(peers)) if peers else 'No RadioPost gateways. Run console peers refresh.')
        return 0
    held = store()
    try:
        return _run(held, args) or 0
    finally:
        held.close()


def _run(held, args):
    if args.action == 'key':
        print(held.device.public.hex())
    elif args.action == 'credential':
        if args.value:
            keep_credential(held, args.value)
        else:
            show_credential(account(held))
    elif args.action == 'apply':
        apply(held, args)
    elif args.action == 'trust':
        if args.key:
            public = hexadecimal(args.key, 32)
            held.trust(args.domain, OfficeKey(public, args.not_before, args.not_after))
            print(f'{args.domain}: key {key_id(public).hex()} trusted')
        else:
            for domain, keys in held.offices.keys.items():
                print(f'{domain}: {", ".join(kid.hex() for kid in keys)}')
    elif args.action == 'distrust':
        print(f'{held.distrust(args.domain)} key(s) of {args.domain} dropped')
    elif args.action == 'issue':
        issue_credential(held, args)
    elif not args.mail:
        list_inbox(held)
        return list_queue(held)
    elif args.mail == 'new':
        return write(held, mail.template(args.to, args.cc, args.subject), files=args.file,
                     priority=PRIORITIES[args.priority])
    elif args.mail == 'list':
        return list_queue(held)
    elif args.mail == 'inbox':
        return list_inbox(held)
    elif args.mail == 'read':
        return read(held, args)
    elif args.mail in ('reply', 'forward'):
        row, forward = find(held, args.id), args.mail == 'forward'
        return write(held, response(row.message, forward=forward, to=getattr(args, 'to', ())), files=args.file,
                     priority=PRIORITIES[args.priority], reply_to=None if forward else row.id)
    elif args.mail == 'withdraw':
        found = [content_id for content_id in [*(item.id for item in held.queued()), *held.unreadable]
                 if id_text(content_id).startswith(args.id.lower())]
        if len(found) != 1:
            raise ValueError(f'{len(found)} queued messages have an ID that starts with {args.id!r}.')
        held.withdraw(found[0])
        print(f'{id_text(found[0])} will not be sent')
    elif args.mail == 'call':
        return fly(held, args)
