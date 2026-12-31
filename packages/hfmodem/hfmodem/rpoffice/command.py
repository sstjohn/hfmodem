# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local operator commands. The private office directory is the authority."""
from datetime import datetime, timezone
import json
import sqlite3

from .accounts import admin
from .common import BAD, encode
from .server import Server
from .store import Office


def run(args):
    try:
        return execute(args) or 0
    except BAD + (sqlite3.Error, OSError) as e:
        if isinstance(e, (KeyError, TypeError, AttributeError)):
            raise ValueError('Check the office configuration and arguments.') from None
        raise ValueError(str(e)) from None


def execute(args):
    action = args.operation
    if action == 'setup':
        from hfmodem.core.public_data import data_root
        office = Office.setup(args.directory, args.domain, args.operator, args.api,
                              room_path=data_root() / 'mailroom' / 'room.db')
    else:
        office = Office(args.directory)
    if action == 'run':
        from .network import connect
        from .transport import bridge
        with Server(office, args.bind, args.port, args.cert, args.key) as server, connect(office, args.smtp), bridge(office, args.smtp):
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    with office.transaction() as tx:
        if action in ('setup', 'rotate', 'dns'):
            if action == 'rotate':
                since = datetime.fromtimestamp(tx.rotate(args.revoke), timezone.utc)
            output = '\n'.join(tx.dns())
            if action == 'rotate':
                output += f'\nNew key signs from {since:%Y-%m-%d %H:%M:%S} UTC.'
        elif action in ('hold', 'retry', 'drop'):
            state = {'drop': 'withdrawn', 'hold': 'held', 'retry': 'waiting'}[action]
            tx.room.sql('update copy set state=?,changed=? where id in (select copy from outgoing where id=?)',
                        state, tx.now, args.id)
            if action == 'drop':
                changed = tx.room.sql('delete from outgoing where id=?', args.id)
            else:
                changed = tx.room.sql('update outgoing set retry=?,attempts=0 where id=?',
                                 -1 if action == 'hold' else 0, args.id)
            if action == 'hold':
                tx.room.sql('delete from relays where id=?', args.id)
            if not changed.rowcount:
                raise ValueError('No outgoing mail with that ID.')
            tx.dirty = True
            output = f'{args.id} {action} ({changed.rowcount} recipients)'
        elif action == 'code':
            code = admin(tx, 'POST', ['codes'], dict(address=args.address, operator=args.operator,
                                                     name=args.name, operates=args.operates))
            output = code['code']
        elif action in ('approve', 'decline', 'postcard'):
            result = admin(tx, 'POST', ['applications', args.id], dict(decision=action, text=args.reason))
            output = result.get('code', result['status'])
        elif action == 'revoke':
            raw = tx.one('select device from credentials where serial=?', args.serial)
            if not raw:
                raise ValueError('No such credential.')
            output = json.dumps(admin(tx, 'POST', ['revoke'], dict(device=encode(raw[0]))))
        else:
            data = admin(tx, 'GET', [action], {})
            if action == 'status':
                from .network import health
                from .relay import links
                from .common import digest
                data.update(health(tx))
                data.update(links(tx))
                data['fingerprints'] = [digest(r['public'])[:8].hex() for r in tx.current()]
                data['outgoing'] = [dict(id=r[0], recipient=r[1], network=r[4],
                                         state='held' if r[2] < 0 else 'unconfirmed' if r[5] == 'unconfirmed' else
                                         'retry' if r[2] > tx.now else 'waiting', retry=r[2], path=json.loads(r[3]))
                                    for r in tx.room.sql("""select o.id,o.recipient,o.retry,
                                      coalesce(json_extract(s.proof,'$.path'),'[]'),c.net,c.state from outgoing o
                                      left join sent s using(id) join copy c on c.id=o.copy order by o.rowid""")]
            if action == 'applications':
                for app in data['applications']:
                    app.pop('code', None)
            output = json.dumps(data, indent=2)
    print(output)
    if action == 'status' and data.get('stopped'):
        return 1
