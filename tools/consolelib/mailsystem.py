# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which mail system a call uses.

`--mail` decides, then the station lists when they have
the peer for one system alone, then `[station] mail_system`.
"""
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import sys

from hfmodem.core import ending
from hfmodem.core.config import MAIL_SYSTEMS, load
from hfmodem.core.session_transcript import one_line

from . import gateways, mail, operator


def add_choice(parser):
    parser.add_argument('--mail', choices=tuple(MAIL_SYSTEMS),
                        help='the mail system: ' + ', '.join(f'{short} is {name}' for short, name in MAIL_SYSTEMS.items())
                             + '. Otherwise use the only system listed for this channel, then [station] mail_system. '
                               'RadioPost sends queued messages and fetches waiting mail.')


def post_flags(args):
    options = dict(getattr(args, 'post_receive', {}))
    if getattr(args, 'direction', None) == 'rx':
        options['send'] = False
    return ['--mail-radiopost'] + (['--mail-receive', json.dumps(options)] if options else [])


def password_file(args):
    if args.mail_password_file and getattr(args, 'mail_system', None) != 'rp':
        return str(Path(args.mail_password_file).expanduser().resolve())


def setting():
    path = operator.station_file()
    return load(path).station.mail_system if path.is_file() else ''


def choose(mode, peer, args):
    """dict(system, why) for this call, with `ends` where the choice is a default on its way out.

    None for a call that carries no mail.
    """
    if mode.mails and not mode.mails(args):
        return None
    listed, saved, ends = gateways.systems(peer), setting(), None
    if system := args.mail:
        why = 'chosen with --mail'
    elif len(listed) == 1:
        system, why = listed[0], f'the only system {peer["call"]} is listed for'
    elif saved:
        system, why = saved, 'set in the station file'
    elif row := ending.default('--mail'):
        system, why, ends = row.new.split()[1], 'because none was chosen', ending.after(row)
    else:
        raise ValueError('No mail system is chosen for this call: ' + ', or '.join(ways(mode)) + '.')
    if system == 'rp' and 'rp' not in listed:
        args.post_receive = dict(getattr(args, 'post_receive', {}), direct=True)
    if system == 'rp':
        if not has_account():
            raise ValueError(NO_ACCOUNT)
        select_post(args)
    return dict(system=system, why=why, **(dict(ends=ends) if ends else {}))


def select_post(args):
    from hfmodem.radiopost.message import id_bytes
    if getattr(args, 'choose', False):
        raise ValueError('RadioPost cannot choose during a call. Use --check, then --fetch ID.')
    if getattr(args, 'check', False) or getattr(args, 'fetch', None):
        want = getattr(args, 'fetch', None) or []
        for value in want:
            id_bytes(value)
        args.post_receive = dict(getattr(args, 'post_receive', {}), auto=0, want=want)
    if getattr(args, 'send', None) and getattr(args, 'direction', None) == 'rx':
        raise ValueError('--direction rx sends nothing. Use --direction tx to send.')


def ways(mode):
    """The two ways to choose, each as a command to the reader."""
    return ('add ' + ' or '.join(f'--mail {system}' for system in mode.mail) + ' to the command',
            'put ' + ' or '.join(f'mail_system = "{system}"' for system in mode.mail)
            + ' under [station] in the station file')


def spelled(peer, chosen):
    """The plan's line on it, and a warning where the lists disagree."""
    said = f'Mail: {MAIL_SYSTEMS[chosen["system"]]}, {chosen["why"]}.'
    listed = gateways.systems(peer)
    if listed and chosen['system'] not in listed:
        said += (f'\nwarning: {peer["call"]} is listed for '
                 + ' and '.join(MAIL_SYSTEMS[system] for system in listed) + ' only.')
    return said


def warn(mode, chosen):
    """On stderr, where it does not mix with the plan. A call that needs no warning prints nothing."""
    if not chosen or 'ends' not in chosen:
        return
    rule = '!' * 78
    print(f'\n{rule}\n'
          f'WARNING: no mail system was chosen, so this call uses {MAIL_SYSTEMS[chosen["system"]]}.\n'
          f'From {chosen["ends"]} the same command will stop with an error. To choose now:\n'
          f'  {"\n  or ".join(ways(mode))}\n{rule}\n', file=sys.stderr, flush=True)


def left_out(peer, args):
    """Why a campaign passes this channel by, or None: its mail is for another system."""
    listed = gateways.systems(peer)
    wanted = getattr(args, 'mail', None)
    if listed and wanted and wanted not in listed:
        return f'not listed for {MAIL_SYSTEMS[wanted]}'
    if listed == ('rp',) and not wanted and not has_account():
        return 'listed for RadioPost only. ' + NO_ACCOUNT
    return None


NO_ACCOUNT = 'No RadioPost account. Run hfmodem rp apply to get one.'


@contextmanager
def preview():
    from hfmodem.mailroom.room import Room
    for name in ('mailroom/room.db', 'radiopost/station.db'):
        path = operator.data_root() / name
        if path.is_file():
            with closing(Room.preview(path, operator.station_file())) as room:
                if room.credential:
                    yield room
                    return
    raise ValueError(NO_ACCOUNT)


def has_account():
    try:
        with preview():
            return True
    except ValueError:
        return False


def post_box(value):
    from hfmodem.mailroom.address import parse
    address = value[5:] if value.upper().startswith('SMTP:') else value
    if address.lower().startswith('rp:') or '@' in address:
        return parse(address)
    raise ValueError(f'RadioPost cannot deliver to Winlink mailbox {value}. Use --mail wl.')


def post_message(room, record):
    from hfmodem.mailroom.address import routed, to_rp_wire
    from hfmodem.radiopost.message import Message
    from hfmodem.radiopost.session import MAX_AIR
    if 'source' in record:
        original = mail.Message.parse(Path(record['source']).read_bytes())
    else:
        original = mail.rebuild(dict(record, mid=record['test_mid']))
    to, cc = (tuple(map(post_box, original.get_all(field))) for field in ('To', 'Cc'))
    files = [(a.name, 'application/octet-stream', a.data) for a in original.attachments]
    message = Message.compose(room.credential.address, list(map(to_rp_wire, to)), original.subject,
                              mail.body_text(original), cc=list(map(to_rp_wire, cc)), files=files,
                              date=record['date'])
    message = room.sign(routed(message, (*to, *cc)))
    air = message.air()
    if len(air) > MAX_AIR:
        raise ValueError(f'RadioPost takes at most {MAX_AIR} bytes. This message needs {len(air)}.')
    return message, air, to, cc


def post_record(message, air):
    native = message.content_id.hex()
    return dict(mid='rp:' + native, native=native, id=message.id, subject=message.subject,
                to=', '.join(message.recipients), rendered_bytes=len(air), sha256=hashlib.sha256(air).hexdigest())


def post_waiting(room, batch=None, *, called='', direct=False):
    from hfmodem.mailroom.doors import post_offers
    if batch == {}:
        return []
    if not room._rows("SELECT 1 FROM sqlite_master WHERE name='copy'"):
        return [post_record(item.message, item.air) for item in room.queued()] if batch is None else []
    allowed = {row['native'] for row in post_offers(room, called, direct, batch or (), preview=True)}
    records = []
    for item in room.queued(offer=batch or ()):
        native = item.id.hex()
        if native not in allowed:
            continue
        record = post_record(item.message, item.air)
        if batch is not None and batch[native] != record['sha256']:
            raise ValueError(f'RadioPost message {item.message.id} changed.')
        records.append(record)
    return records


def post_again(batch=None, **route):
    with preview() as room:
        if batch is not None:
            return post_waiting(room, batch, **route)
        for offers in room.post_batches():
            if rows := post_waiting(room, offers, **route):
                return rows
    raise ValueError('No unfinished RadioPost mail to send.')


def post_batch(records):
    return {row['native']: row['sha256'] for row in records}


def post_plan(args, mode, peer, directory, now, **options):
    named = args.send
    if not named:
        return {}
    test = None
    route = dict(called=peer['call'], direct=getattr(args, 'post_receive', {}).get('direct', False))
    if named == mail.AGAIN:
        records = post_again(getattr(args, 'post_retry', None), **route)
        if not records:
            raise ValueError('No unfinished RadioPost mail to send.')
    elif named == mail.OUTBOX:
        with preview() as room:
            records = post_waiting(room, **route)
    else:
        with preview() as room:
            path, test = mail.outbound(mode, peer, named, directory, now, **options)
            record = dict(test, test_mid=test['mid']) if test else dict(source=str(path))
            record.update(date=int(now.timestamp()))
            message, air, _, _ = post_message(room, record)
            record.update(post_record(message, air))
            record['path'] = str(directory / (message.id + '.rp'))
            records = [record]
    args.post_receive = dict(getattr(args, 'post_receive', {}), offer=list(post_batch(records)))
    return dict(delivery=records[0]) if test else dict(post=records)


def post_rows(plan):
    return [plan['delivery']] if plan.get('delivery') else plan.get('post', [])


def post_lines(plan):
    for row in post_rows(plan):
        yield one_line(f'Sending "{row["subject"]}" to {row["to"]} ({row["rendered_bytes"]} bytes).')


def file_post(room, plan):
    records = post_rows(plan)
    batch = post_batch(records)
    with room._change():
        for record in records:
            if 'path' in record:
                message, air, to, cc = post_message(room, record)
                if post_record(message, air)['sha256'] != record['sha256']:
                    raise ValueError('The RadioPost message changed while preparing this call.')
                Path(record['path']).write_bytes(air)
                room.queue(message, air, to=to, cc=cc, for_call=True)
        if batch:
            stored = {item.id.hex(): hashlib.sha256(item.air).hexdigest() for item in room.queued(offer=batch)}
            if stored != batch:
                raise ValueError('RadioPost mail changed. Check the plan again.')
            room.post_call(batch)
