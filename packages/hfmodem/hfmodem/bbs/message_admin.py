# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local operator tools for BBS messages; never a caller privilege check."""
import argparse
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import sys
import uuid

from .config import load
from .presentation import plain
from .store import Store


def _line(value):
    return plain(str(value)).replace('\n', ' ')


def _body(path):
    with Path(path).open('rb') as source:
        data = source.read(2049)
    if len(data) > 2048:
        raise ValueError('reply body exceeds 2048 UTF-8 bytes')
    return data.decode('utf-8')


def build_parser():
    parser = argparse.ArgumentParser(prog='hfmodem bbs messages', description=__doc__)
    parser.add_argument('--config', required=True, help='BBS configuration; stop its service before administration')
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('areas', help='list configured public areas')
    listing = sub.add_parser('list', help='list at most ten headers; * means unread by the operator')
    listing.add_argument('--area', default='sysop', help='sysop inbox or public area slug')
    listing.add_argument('--after', type=int, default=0, help='continue after this stable message ID')
    for action in ('read', 'hide', 'unhide'):
        command = sub.add_parser(action)
        command.add_argument('id')
    reply = sub.add_parser('reply', help='store a reply in a caller\'s sysop thread')
    reply.add_argument('id')
    reply.add_argument('--body-file', required=True)
    reply.add_argument('--subject')
    reply.add_argument('--request-key', help='reuse the printed key to retry an uncertain submission')
    return parser


def _private(room, args, root):
    from ..mailroom.address import show
    from ..mailroom.room import Draft, target
    from .mail import operator, refusal, sender
    from .messages import message_text

    rows = [row for row in room.inbox() if row['target_net'] == 'bbs' and row['form'] == 'text'
            and row['target_name'] in (room.mycall, 'SYSOP')]
    if args.operation == 'list':
        page = sorted((row for row in rows if row['id'] > args.after), key=lambda r: r['id'])
        for row in page[:10]:
            mark = '*' if row['state'] == 'unread' else ' '
            print(f"{mark} M{row['id']} {_line(show(sender(row)))}: {_line(row['subject'])}")
        if not page:
            print('No messages.')
        elif len(page) > 10:
            print(f"Continue: list --after {page[9]['id']}")
        return
    legacy = f"{root / 'players.sqlite'}:{args.id}"
    row = next((r for r in rows if args.id == f"M{r['id']}" or r['native'] == legacy), None)
    if row is None:
        raise ValueError('No such operator mail.')
    if args.operation == 'read':
        print(f"M{row['id']} {_line(show(sender(row)))}: {_line(row['subject'])}")
        print(plain(row['raw'].decode()), flush=True)
        room.read(row['id'], target(row))
        return
    body = message_text(_body(args.body_file), 2048, multiline=True)
    subject = message_text(args.subject if args.subject is not None else row['subject'], 72)
    key = args.request_key or uuid.uuid4().hex
    if not re.fullmatch(r'[A-Za-z0-9._:-]{1,128}', key):
        raise ValueError('Invalid request key.')
    print(f'Request key: {key}', flush=True)
    address = sender(row)
    if reason := refusal(None, address):
        raise ValueError(reason)
    draft = Draft('text', 'sysop:' + key, body.encode(), operator(room), 'operator',
                  subject, room._now(), (address,), answers=row['id'])
    with room._change():
        filed = room.file(draft, door='operator')
        if filed.duplicate and not room._rows("""SELECT 1 FROM message WHERE id=? AND answers=?
                AND subject=? AND raw=?""", filed.id, draft.answers, subject, draft.raw):
            raise ValueError('Request key already used for other mail.')
    print(f'Reply stored: M{filed.id}')


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load(args.config)
        if args.operation == 'areas':
            for key, title in config.message_areas.items():
                print(f'{key}: {_line(title)}')
            return 0
        from .messages import OperatorMessages
        with Store(config.state_root) as store:
            if (args.operation == 'list' and args.area == 'sysop' or args.operation == 'reply'
                    or args.operation == 'read' and (args.id.startswith('M') or store.db.execute(
                        "SELECT 1 FROM messages WHERE id=? AND scope='sysop'", (args.id,)).fetchone())):
                from .mail import open_room
                with closing(open_room(config.state_root)) as room:
                    _private(room, args, config.state_root)
                return 0
            messages = OperatorMessages(store, config.message_areas)
            if args.operation != 'list':
                args.id = int(args.id)
            if args.operation == 'list':
                result = messages.list_public(args.area, after=args.after)
                for message in result.messages:
                    parent = f' (re {message.parent_id})' if message.parent_id is not None else ''
                    print(f'{" " if message.read else "*"} {message.id} '
                          f'{_line(message.byline)}: {_line(message.subject)}{parent}')
                if not result.messages:
                    print('No messages.')
                if result.next_cursor is not None:
                    print(f'Continue: list --area {_line(args.area)} --after {result.next_cursor}')
            elif args.operation == 'read':
                message = messages.get(args.id)
                hidden = ' [hidden]' if message.hidden else ''
                print(f'{message.id} {_line(message.byline)}: {_line(message.subject)}{hidden}')
                print(plain(message.body))
                sys.stdout.flush()
                messages.mark_read(message.id)
            else:
                getattr(messages, args.operation)(args.id)
                print(f'Message {args.id}: {args.operation}.')
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f'BBS messages: {_line(error)}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
