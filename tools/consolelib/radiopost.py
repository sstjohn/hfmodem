# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost mail: the station's account, its queue and inbox, and calls."""
import argparse
import base64
from contextlib import closing, contextmanager, ExitStack
from datetime import datetime, timezone
import json
import mimetypes
from pathlib import Path
import time
import urllib.error
import urllib.request

from hfmodem.core import config
from hfmodem.radiopost import signing
from hfmodem.radiopost.errors import RadioPostError
from hfmodem.radiopost.identity import (GATEWAY, RECEIVE, SEND, DeviceKey, OfficeKey, base_call, callsign,
                                        issue, key_id, lowercase)
from hfmodem.radiopost.message import (EMERGENCY, HELD, PRIORITY, ROUTINE, Message, display_body, id_bytes,
                                       id_text)
from hfmodem.radiopost.session import AUTO
from hfmodem.mailroom.doors import Caller
from hfmodem.winlink.message import Attachment

from . import mail, mailsystem
from .operator import data_root, station_file

POST_OFFICE = 'https://po.radiopost.org/rp/v1'
PRIORITIES = dict(routine=ROUTINE, priority=PRIORITY, emergency=EMERGENCY)


def store():
    return mail.room(root=data_root())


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


def display(message, *, session_account=None, status='', date=None, save_with='--save DIR'):
    lines = [f'From: {one_line(message.sender)}', f'To: {one_line(", ".join(message.to))}']
    if message.cc:
        lines.append(f'Cc: {one_line(", ".join(message.cc))}')
    lines += [f'Date: {date or when(message.date)}', f'Subject: {one_line(message.subject)}', f'ID: {message.id}']
    if message.priority:
        lines.append('Priority: ' + {PRIORITY: 'priority', EMERGENCY: 'emergency'}.get(
            message.priority, str(message.priority)))
    if message.reply_to:
        lines.append(f'In reply to: {id_text(message.reply_to)}')
    if session_account is not None and not message.sender.lower() == session_account.address.lower():
        lines.append(f'Handed over by: {one_line(session_account.address)}')
    if status:
        lines.append(one_line(status))
    text = '\n'.join(lines) + '\n\n' + display_body(message)
    if message.files:
        text += f'\n\nAttachments (save with {save_with}):\n'
        text += '\n'.join(f'{one_line(item[1])}\t{len(item[3])} bytes' for item in message.files)
    if (message.flags or 0) & HELD and message.held:
        text += '\n\nHeld at the post office:\n'
        text += '\n'.join(f'{one_line(item[1])}\t{item[3]} bytes' for item in message.held)
    return mail.printable(text) + '\n'


def find(held, prefix):
    found = [row for row in held.rp_inbox() if id_text(row.id).startswith(prefix.lower())]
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
        message, air = held.queue(held.sign(message))
    print(f'ID: {message.id}\nTo: {", ".join(message.recipients)}\nSubject: {message.subject}\n'
          f'Size on the air: {len(air)} bytes\nSend: hfmodem rp mail CALL')
    show_status(held, message, outgoing=True)
    return 0


def response_fields(message, *, forward=False, to=()):
    prefix = 'Fwd:' if forward else 'Re:'
    subject = one_line(message.subject)
    if not subject.lower().startswith(prefix.lower()):
        subject = f'{prefix} {subject}'
    sender = one_line(message.sender)
    body = ('\n' + mail.quoted(display(message)) if forward else
            f'\nOn {when(message.date)}, {sender} wrote:\n' + mail.quoted(mail.printable(display_body(message))))
    return dict(to=to if forward else [sender], subject=subject, body=body)


def response(message, *, forward=False, to=()):
    fields = response_fields(message, forward=forward, to=to)
    return mail.template(fields['to'], subject=fields['subject']) + fields['body']


def show_status(held, message, *, outgoing=False):
    if status := held.signature_status(message, outgoing=outgoing):
        print(one_line(status))


def list_queue(held):
    from hfmodem.radiopost.session import queue_state
    deferred = held.deferred()
    queue = held.queued()
    print('ID\tTo\tSubject\tSize (bytes)\tDate' if queue else 'No queued messages.')
    for item in queue:
        print(f'{item.message.id}\t{one_line(", ".join(item.waiting_for))}\t{one_line(item.message.subject)}\t'
              f'{len(item.air)}\t{when(item.message.date)}')
        if item.id in deferred:
            gateway, at = deferred[item.id]
            print(f'  {queue_state(at, held.clock())} at {gateway} since {when(at)}')
        show_status(held, item.message, outgoing=True)
    for content_id in held.unreadable:
        print(f'{id_text(content_id)}\tcannot be read, so it is never offered: withdraw it')
    return 0


def list_inbox(held):
    rows = held.rp_inbox()
    print('ID\tFrom\tSubject\tDate\tReceived' if rows else 'No received messages.')
    for row in rows:
        print(f'{"" if row.read else "* "}{row.message.id}\t{one_line(row.message.sender)}\t'
              f'{one_line(row.message.subject)}\t{when(row.message.date)}\t{when(row.received)}')
        show_status(held, row.message)
    return 0


def read(held, args, *, date=None):
    row = find(held, args.id)
    mail.page(display(row.message, date=date, session_account=held.sender_account(row.session),
                      status=held.signature_status(row.message)))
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


def gateway_store():
    from hfmodem.rpoffice.spool import Spool
    return Spool(data_root() / 'radiopost' / 'gateway.db')


def office_routes(room, now):
    import sqlite3
    from hfmodem.mailroom.route import Step
    from hfmodem.radiopost.identity import Credential, same_address
    from hfmodem.rpoffice import partners

    path = data_root() / 'radiopost' / 'gateway.db'
    if not path.is_file() or not room.credential:
        return []
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        row = db.execute("SELECT value FROM account WHERE name='gateway'").fetchone()
        if not row or (settings := json.loads(row[0]))['domain'] != room.credential.domain:
            return []
        raw = db.execute("SELECT value FROM account WHERE name='credential'").fetchone()
        if not raw or not same_address(Credential.parse(raw[0]).address, room.credential.address):
            return []
        cut = db.execute("SELECT value FROM account WHERE name='cut'").fetchone()
    steps = [Step('office', settings['call'], protocol='rp', when=now,
                  reason=f"Local gateway to {settings['domain']} over the Internet.",
                  needs='Office was unreachable.' if cut and cut[0] else '')]
    plan = partners.read(path.with_name('partners.toml'))
    if plan.get('automatic'):
        for peer, link in plan.get('partners', {}).items():
            if link.get('forward') and (w := link.get('window')):
                start = partners.opens(w, int(now.timestamp()))
                steps.append(Step('relay', peer, w['dials'][0], w['mode'], 'rp',
                                  datetime.fromtimestamp(start, timezone.utc), width=w['width'],
                                  reason='The running gateway handles this partner window.'))
    return steps


def exchange_office(room):
    from hfmodem.rpoffice.gateway import Gateway
    with closing(gateway_store()) as spool:
        session = Gateway(spool, owner=room).exchange_owner()
        report(session)
        return int(bool(session.failure) or not session.online)


def gateway_command(args):
    from hfmodem.rpoffice.gateway import Gateway, register
    with closing(gateway_store()) as spool:
        if args.operation == 'setup':
            with closing(store()) as operator:
                credential = account(operator)
                call = args.call or spool.settings.get('call') or credential.operator.partition('-')[0]
                register(spool, operator, args.office, call, args.country.upper(), args.resolver,
                         status=not args.no_status)
        from hfmodem.rpoffice.partners import Schedule, read
        gateway = Gateway(spool)
        settings = gateway.settings
        plan = read(spool.path.with_name('partners.toml'))
        if plan.get('carry') or plan.get('use_carriers'):
            from hfmodem.rpoffice.carriage import Network
            spool.network = Network(gateway, plan)
        if args.operation in ('hold', 'retry', 'drop'):
            spool.control(args.operation, args.id)
        schedule = Schedule(gateway)
        if plan:
            print('Automatic calls ' + ('enabled' if plan.get('automatic') else 'off'))
            if network := spool.network:
                print(json.dumps(dict(carry=plan.get('carry', False), use_carriers=plan.get('use_carriers', False),
                                      beacon_dials=network.dials or 'auto')))
                for row in network.status():
                    if 'neighbour' in row:
                        row.update(schedule.history(row['neighbour']))
                    print(json.dumps(row))
        for host in [settings['domain'], *(h for h, c in plan.get('offices', {}).items() if c.get('api'))]:
            up = spool._get('up ' + host)
            state = 'unknown' if up is None else 'up' if up and spool._now() - up < 60 else 'down'
            print(json.dumps(dict(office=host, state=state)))
        for peer, partner in plan.get('partners', {}).items():
            online = {0: False, 1: True}.get(spool._get('online ' + peer))
            print(json.dumps(dict(partner=peer, **partner, last_online=online, **schedule.history(peer))))
        for host, link in spool.links().items():
            print(json.dumps(dict(office=host, partner=link['partner'], window=link['window'])))
        for row in spool.status():
            print(json.dumps(row))
        print(f"{settings['call']} serves {settings['domain']}. Credential expires {when(spool.credential.expires)}.")
        print(', '.join(f'{n} {name}' for name, n in spool.counts().items()))
        return int(bool(spool.counts()['refused']))


def partner_calls(listener, gateway, settings, declared_control=None):
    import math
    from hfmodem.rpoffice import partners

    schedule = partners.attach(gateway, settings)
    listen = settings.get('listen', [])
    if not listen and not gateway.automatic and not gateway.network:
        return
    cfg = listener.station.cfg
    country = gateway.settings['country']
    controlled = cfg.station.control == 'automatic'
    if cfg.station.transmit is not True:
        raise ValueError('Mail announcements and partner windows need [station] transmit = true.')
    windows = [p['window'] for p in gateway.partners.values() if gateway.automatic and 'window' in p]
    scheduled = windows if gateway.network else listen or gateway.automatic
    if scheduled and (
            declared_control not in (None, 'automatic') or not controlled):
        raise ValueError('Partner windows need [station] control = "automatic" and transmit = true.')
    restricted = cfg.profile.name == 'part97' and controlled
    if restricted and country and country != 'US':
        raise ValueError('Check the gateway country for part97.')
    from .ale_gateway import Fixed, span
    local = Fixed(listener)
    if gateway.network:
        local.control = cfg.control
    gateway.windows = []
    for index, window in enumerate([*listen, *windows]):
        mode, width = window['mode'], window['width']
        if (width, mode) not in local.widths:
            raise ValueError(f'Enable {mode} at {width} Hz for partner windows.')
        lo, hi = span(mode, width)
        for dial in window['dials']:
            occupied = [math.floor(dial + lo), math.ceil(dial + hi)]
            if restricted and country and not partners.permitted(country, occupied):
                raise ValueError(f'{dial} Hz outside the {country} forwarding segments.')
            local.check(dial, mode, width)
            if index < len(listen):
                channel = dict(dial_hz=dial, mode='USB', bandwidth_hz=width, occupied_hz=occupied,
                               modem={'vara': 'vara-hf', 'packet': 'ax25'}.get(mode, mode))
                gateway.windows.append(dict(channel=channel, every_s=window['every_s'],
                                            at_s=window['at_s'], length_s=window['length_s']))
            if dial not in local.working:
                local.working.append(dial)
    if gateway.network:
        from hfmodem.core.regulatory import NotPermitted

        def allowed(dial, mode, width):
            if (width, mode) not in local.widths:
                return False
            lo, hi = span(mode, width)
            if restricted and country and not partners.permitted(country, [math.floor(dial+lo), math.ceil(dial+hi)]):
                return False
            try:
                local.check(dial, mode, width)
            except NotPermitted:
                return False
            return True

        gateway.network.channel = allowed
    if windows or gateway.network and gateway.automatic:
        schedule.local = local
        return schedule


@contextmanager
def gateway_answer(listener, *, direct=False, say=print, declared_control=None):
    from hfmodem.rpoffice.answering import GatewaySession
    from hfmodem.rpoffice.gateway import Gateway, Maintenance
    from hfmodem.station.listener import TYPED
    from hfmodem.station.listener_radiopost import RadioPostAnswer

    with ExitStack() as stack:
        spool = stack.enter_context(closing(gateway_store()))
        operator = stack.enter_context(closing(store()))
        gateway = Gateway(spool, owner=operator)
        if direct:
            account(operator)
        from hfmodem.rpoffice.partners import read
        schedule = partner_calls(listener, gateway, read(spool.path.with_name('partners.toml')), declared_control)
        upkeep = Maintenance(gateway, operator, say)
        service = RadioPostAnswer(listener, spool, gateway=lambda call: GatewaySession(gateway, call),
                                  maintenance=upkeep, direct=operator if direct else None,
                                  finished=lambda link, session: report(session, say=say))
        service.schedule = schedule
        stack.callback(service.close)
        modes = ', '.join(mode for mode in listener.hosts if mode not in TYPED)
        say(f"RadioPost gateway {service.call} for {gateway.settings['domain']} on {modes}")
        if operator.credential and lowercase(operator.credential.address) == lowercase(spool.credential.address):
            say(f'RadioPost: {operator.credential.address} also exchanges mail on {service.call}')
        yield service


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


def listed_gateway(call):
    return any(peer['call'] == call.upper() for peer in gateways())


def gateway_call(peer, args):
    import console
    from . import claim, modes
    mode = modes.resolve(peer['mode'])
    words = ['fly', peer['id'], '--mail', 'rp', '--sense', '--execute' if args.execute else '--dry-run']
    if args.bw and mode.name not in ('pactor', 'rpr'):
        words += ['--bw', str(args.bw)]
    words += mail.call_options(args)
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
    if args.host is None and not args.direct:
        matches = [peer for peer in gateways(args.mode, args.band) if peer['call'] == args.call.upper()]
        for peer in matches:
            if args.bw in (None, peer.get('bw_hz')):
                return gateway_call(peer, args)
        if matches or args.band or args.mode in ('mercury', 'data2g', 'ion', 'ohf2800', 'modem73', 'pactor', 'rpr', 'sabir'):
            raise ValueError(f'No matching RadioPost channel for {args.call}. Run console peers refresh.')
    args.host = args.host or '127.0.0.1'
    mycall, config = modem(args)
    if base_call(mycall) != base_call(credential.operator):
        print(f'warning: the station is {mycall}, and the credential is for {credential.operator}')
    if time.time() >= credential.expires:
        print(f'warning: the credential expired {when(credential.expires)}')
    direct = args.direct or not (args.gateway or listed_gateway(args.call))
    now = datetime.now(timezone.utc)
    directory = data_root() / 'radiopost' / 'calls'
    args.post_receive = dict(auto=args.auto, want=args.want, direct=direct)
    mailsystem.select_post(args)
    plan = mailsystem.post_plan(args, config.name, dict(call=args.call.upper()), directory, now, sender=mycall)
    options = args.post_receive
    want = [id_bytes(value) for value in options['want']]
    print('Mail: RadioPost, chosen with rp call.')
    for line in mailsystem.post_lines(plan):
        print(line)
    if args.execute:
        directory.mkdir(parents=True, exist_ok=True)
        mailsystem.file_post(held, plan)
    session = Caller(held, args.call, direct=direct, auto=options['auto'], want=want, offer=options.get('offer'))
    print(f'{credential.address} calls {session.called} through {config.name} at {args.host}:{config.cmd_port}, '
          f'{config.bandwidth} Hz, with {len(held.queued())} queued')
    if not args.execute:
        print('Nothing was sent. Add --execute to call on the frequency the station is on now.')
        return 0
    stamp = now.strftime('%Y%m%dT%H%M%SZ')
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
        session.link_lost()
        link.close()
    report(session)
    return 1 if session.failure else 0


def listen(argv):
    from . import capability, chat
    options = ['--radiopost', *argv]
    capability.flight('chat', chat.parser(None).parse_args(options))
    return chat.run(options, protocol=None)


# -- the account

def contact(held, args):
    address = lowercase(args.address) if args.address is not None else None
    if address is None:
        contacts = held.contacts()
        if not contacts:
            print('No contact keys.')
        for (sender, public), added in contacts.items():
            print(f'{sender}\t{signing.fingerprint(public)}\tadded {signing.added_on(added)}')
        return
    check = ''.join(args.fingerprint).replace(' ', '').lower()
    if args.action == 'forget':
        matches = [key for sender, key in held.contacts()
                   if sender == address and signing.fingerprint(key).replace(' ', '') == check]
        if len(matches) != 1:
            raise ValueError('No unique match. Use the address and full fingerprint from hfmodem rp contact.')
        held.forget_contact(address, matches[0])
        print(f'Removed {signing.fingerprint(matches[0])} for {address}.')
        return
    if not args.key:
        raise ValueError('Give the address and the public key together.')
    public = signing.parse_key(args.key)
    fingerprint = signing.fingerprint(public)
    if args.fingerprint and fingerprint.replace(' ', '') != check:
        raise ValueError('The fingerprint does not match. No key added.')
    held.add_contact(address, public)
    print(f'{address}\t{fingerprint}\tadded {signing.added_on(held.contacts()[address, public])}')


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
    gateway = sub.add_parser('gateway', help='answer radio calls for one post office')
    actions = gateway.add_subparsers(dest='operation', required=True)
    registration = actions.add_parser('setup', help='register this gateway with the station account')
    registration.add_argument('call', nargs='?', metavar='CALL',
                              help='default to the registered call or the account’s plain call')
    registration.add_argument('--office', required=True, help='office HTTPS base URL ending in /rp/v1')
    registration.add_argument('--country', default='', help='third-party rules (US or GB, otherwise hold all)')
    registration.add_argument('--resolver', default='', help='HTTPS DNS resolver for the office TXT records')
    registration.add_argument('--no-status', action='store_true', help='withhold live gateway status')
    actions.add_parser('status', help='show partners, paths, receipts and queued mail')
    for name in ('hold', 'retry', 'drop'):
        action = actions.add_parser(name, help=f'{name} a queued record or transfer')
        action.add_argument('id', help='record or message ID from gateway status')
    actions.add_parser('run', help='answer for the office and your own account beside chat')
    service = sub.add_parser('office', help='run a RadioPost post office')
    ops = service.add_subparsers(dest='operation', required=True)

    def operation(name, help):
        parser = ops.add_parser(name, help=help)
        parser.add_argument('directory', type=Path, help='private office directory')
        return parser

    for name in ('hold', 'retry', 'drop'):
        operation(name, help=f'{name} outgoing mail for all remaining recipients').add_argument(
            'id', help='outgoing message ID')
    setup = operation('setup', help='create the office and show its DNS records')
    setup.add_argument('domain', help='domain for office addresses')
    setup.add_argument('operator', help='callsign of the office operator')
    setup.add_argument('--api', help='public HTTPS base URL ending in /rp/v1')
    operation('dns', help='show the DNS records')
    rotate = operation('rotate', help='start signing with a new key')
    rotate.add_argument('--revoke', metavar='KID', help='also revoke this office key')
    serve = operation('run', help='serve the office')
    serve.add_argument('--bind', default='127.0.0.1', help='local address to listen on')
    serve.add_argument('--port', type=int, default=8787, help='office API port')
    serve.add_argument('--cert', type=Path, help='TLS certificate file')
    serve.add_argument('--key', type=Path, help='TLS private key file')
    serve.add_argument('--smtp', type=int, metavar='PORT', help='local SMTP port and private LMTP handoff')
    operation('status', help='count accounts, applications, codes and sessions')
    operation('accounts', help='list accounts and credential serials')
    operation('applications', help='list applications')
    for action in ('approve', 'decline', 'postcard'):
        decision = operation(action, 'decide an application')
        decision.add_argument('id', help='application ID from rp office applications')
        decision.set_defaults(reason='')
        if action == 'decline':
            decision.add_argument('reason', help='reason for declining the application')
    code = operation('code', help='issue an enrollment code')
    code.add_argument('address', help='mail address for the new account')
    code.add_argument('operator', help='callsign of the account holder')
    code.add_argument('--name', default='', help='name of the account holder')
    code.add_argument('--operates', action='store_true', help='allow office operator rights')
    revoke = operation('revoke', help='revoke every credential of this device')
    revoke.add_argument('serial', type=int, help='credential serial from rp office accounts')
    sub.add_parser('peers', help='list saved and heard RadioPost gateways')
    sub.add_parser('key', help="this station's public key, for a post office to sign")
    sign = sub.add_parser('sign', help='make or show your personal key and sign all new RadioPost mail',
                          allow_abbrev=False)
    sign.add_argument('--new', action='store_true', help='replace a lost or exposed signing key')
    add = sub.add_parser('contact', help='list contact keys or add one you have checked')
    add.add_argument('address', nargs='?', help='RadioPost address for the contact key')
    add.add_argument('key', nargs='?', help='personal public key from rp sign')
    add.add_argument('fingerprint', nargs='*', help='check this fingerprint before adding the key')
    forget = sub.add_parser('forget', help='remove one contact key')
    forget.add_argument('address', help='RadioPost address whose key to remove')
    forget.add_argument('fingerprint', nargs='+', help='full fingerprint from rp contact')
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
    box = sub.add_parser('mail', help='write, read and exchange mail',
                         description='Use hfmodem rp mail CALL to exchange personal and office mail. '
                                     'Add --execute to call.').add_subparsers(
        dest='mail', help='what to do; without one, show the inbox and the queue')
    from . import mailgate
    mailgate.arguments(box)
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
    flight = box.add_parser('call', help='exchange personal and office mail in one call')
    flight.add_argument('call', metavar='CALL', help='the station to call')
    from .modes import KNOWN
    flight.add_argument('--mode', choices=KNOWN,
                        help='the mode to call in')
    flight.add_argument('--band', type=int, help='choose a listed gateway channel on this band in metres')
    flight.add_argument('--bw', type=int, metavar='HZ', help='bandwidth (default listed width or 500)')
    flight.add_argument('--host', help='use this running modem host instead of tuning a listed channel')
    role = flight.add_mutually_exclusive_group()
    role.add_argument('--gateway', action='store_true',
                      help='trust an unlisted gateway with all queued mail')
    role.add_argument('--direct', action='store_true',
                      help='use a running modem and require a signed direct answer')
    flight.add_argument('--auto', type=int, default=AUTO, metavar='BYTES',
                        help=f'fetch waiting messages up to this size (default {AUTO})')
    flight.add_argument('--want', nargs='+', default=[], metavar='ID', help='fetch these larger messages too')
    mail.call_arguments(flight)
    action = flight.add_mutually_exclusive_group()
    action.add_argument('--dry-run', action='store_true', help='show the plan only')
    action.add_argument('--execute', action='store_true', help='call now; without it the plan is only printed')
    box.add_parser('listen', help='answer RadioPost callers beside chat; takes `console chat` options')
    parser.mail_commands = box.choices
    return parser


def run(argv):
    if argv[:1] == ['call']:
        argv = ['mail', *argv]
    if argv[:2] == ['gateway', 'run']:
        from . import capability, chat
        options = ['--rp-gateway', *argv[2:]]
        args = chat.parser(None).parse_args(options)
        capability.flight('chat', args)
        with closing(gateway_store()) as spool:
            if not spool.settings:
                raise ValueError('Run hfmodem rp gateway setup first.')
            from hfmodem.rpoffice.partners import read
            plan = read(spool.path.with_name('partners.toml'))
            if args.dry_run and plan:
                extra = {}
                if plan.get('carry') or plan.get('use_carriers'):
                    from hfmodem.contact.chat_roam import advertise_words, carrier_dials
                    dials = plan.get('beacon_dials')
                    if not dials:
                        named, *_ = advertise_words((args.advertise or '').split(), chat.channel_lookup(args.channels))
                        dials = carrier_dials(chat.start_channel(args).band, named)
                    extra = dict(carry=plan.get('carry', False), use_carriers=plan.get('use_carriers', False),
                                 beacon_dials=dials)
                print(json.dumps(dict(automatic=plan.get('automatic', False), listen=plan.get('listen', []),
                                      partners=plan.get('partners', {}), **extra), indent=2))
        return chat.run(options, protocol=None)
    if argv[:2] == ['mail', 'listen']:
        return listen(argv[2:])
    parser = build_parser()
    if len(argv) > 1 and argv[0] == 'mail' and not argv[1].startswith('-') and argv[1] not in parser.mail_commands:
        argv = ['mail', 'call', *argv[1:]]
    args = parser.parse_args(argv)
    if args.action == 'gateway':
        return gateway_command(args)
    if args.action == 'office':
        from hfmodem.rpoffice.command import run
        return run(args)
    if args.action == 'mail' and args.mail == 'heard':
        from . import mailgate
        return mailgate.run(args, 'rp')
    if args.action == 'peers':
        from . import mailgate
        from .bbs import post_list
        peers = gateways()
        if peers:
            print('\n'.join(post_list(peers)))
        if not mailgate.book().show(print, 'rp') and not peers:
            print('No RadioPost gateways. Run console peers refresh.')
        return 0
    if args.action == 'mail' and args.mail == 'call':
        if (args.check or args.fetch or args.choose) and (args.want or args.auto != AUTO):
            raise ValueError('Use either --auto and --want or --check and --fetch.')
        if not args.execute:
            with mailsystem.preview() as held:
                return fly(held, args)
        if not mailsystem.has_account():
            raise ValueError(mailsystem.NO_ACCOUNT)
    held = store()
    try:
        return _run(held, args) or 0
    finally:
        held.close()


def replace_key(public):
    print(f'This replaces your signing key, fingerprint {signing.fingerprint(public)}.\n'
          'Until your contacts add the new one, they will see a warning on your mail.')
    try:
        return input('Type replace to go on: ').strip().lower() == 'replace'
    except EOFError:
        print()
        return False


def _run(held, args):
    if args.action == 'key':
        print(held.device.public.hex())
    elif args.action == 'sign':
        if args.new and (known := held.signing_public) and not replace_key(known):
            print('Nothing changed.')
            return 1
        public = held.signing_key(create=True, new=args.new).public
        print(signing.key_text(public))
        print(f'Fingerprint {signing.fingerprint(public)}')
        print(f'All new mail will be signed. Keep {held.signing_path} private.')
        if args.new:
            print('Give your contacts the new rp1- line and ask them to forget the old key.')
            print(f'Your old key is kept in {held.signing_path.parent}.')
        if any(signing.SIGNATURE not in item.message.fields for item in held.queued()):
            print('Warning! Previously queued mail will still go out unsigned. Check hfmodem rp mail list.')
    elif args.action in ('contact', 'forget'):
        contact(held, args)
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
        show_status(held, row.message)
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
