# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Board sign-in. Spend each counter in the same transaction that checks it."""
import base64
import hmac
import secrets

from .address import Box

ATTEMPTS = 3
DAILY_FAILURES = 10
REST_SECONDS = 3600
# Codes a caller may have generated and lost to a bad link before one gets through.
AHEAD = 10


def hotp(key: bytes, counter: int) -> str:
    mac = hmac.digest(key, counter.to_bytes(8, 'big'), 'sha1')
    offset = mac[-1] & 15
    return str((int.from_bytes(mac[offset:offset + 4], 'big') & 0x7fffffff) % 1000000).zfill(6)


def _match(key, first, code):
    return next((n for n in range(first, first + AHEAD)
                 if code.isascii() and hmac.compare_digest(hotp(key, n), code)), None)


def homes(room):
    return [Box(*row) for row in room._rows('SELECT net,name,office FROM home ORDER BY net,office,name')]


def add(room, box):
    if box.net not in ('bbs', 'rp'):
        raise ValueError('Give bbs:CALL or rp:OFFICE/CALL.')
    key = secrets.token_bytes(20)
    kind = 'board' if box.net == 'bbs' else 'account'
    with room._change() as db:
        if not db.execute('INSERT OR IGNORE INTO home(net,name,office,kind,hotp) VALUES(?,?,?,?,?)',
                          (*box, kind, key)).rowcount:
            raise ValueError('Mailbox already exists. Remove it first to replace its code.')
    return base64.b32encode(key).decode()


def remove(room, box):
    with room._change() as db:
        if not db.execute("DELETE FROM home WHERE (net,name,office)=(?,?,?) AND hotp IS NOT NULL", box).rowcount:
            raise ValueError('No code for this mailbox.')


class Authority:
    def __init__(self, call, *, ssh=False):
        self.call = call
        self.ssh = ssh
        self.account = None
        self.wrong = 0

    @property
    def proven(self):
        return self.ssh or self.account is not None

    def login(self, room, code):
        now = room._now()
        with room._change() as db:
            rows = room._rows('SELECT * FROM home WHERE upper(name)=? AND hotp IS NOT NULL', self.call)
            db.execute('DELETE FROM signin_failure WHERE at<=?', (now - 86400,))
            count, last = db.execute('SELECT count(*),max(at) FROM signin_failure WHERE call=?',
                                     (self.call,)).fetchone()
            if count >= DAILY_FAILURES:
                if now < last + REST_SECONDS:
                    return f'Try again in {(last + REST_SECONDS - now + 59) // 60} min.'
                db.execute('DELETE FROM signin_failure WHERE call=?', (self.call,))
            matches = [(Box(*row[:3]), counter + 1) for row in rows
                       if (counter := _match(row['hotp'], row['counter'], code)) is not None]
            if len(matches) != 1:
                self.wrong += 1
                if rows:
                    db.execute('INSERT INTO signin_failure VALUES(?,?)', (self.call, now))
                return 'Wrong code.'
            box, spent = matches[0]
            db.execute('UPDATE home SET counter=? WHERE (net,name,office)=(?,?,?)', (spent, *box))
        self.account = box
        return 'Signed in.'
