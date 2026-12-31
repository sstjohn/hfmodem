# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""TLS submission and read-only IMAP collection."""
from contextlib import closing, suppress
from datetime import datetime, timezone
from email.errors import MessageError
from email.utils import parsedate_to_datetime
import imaplib
import os
from pathlib import Path
import re
import smtplib
import ssl

from . import cross, internet
from .address import internet_address, show
from .room import target

TIMEOUT = 25
BATCH = 100
NETWORK = (OSError, imaplib.IMAP4.error, ValueError, EOFError)


def password(account):
    try:
        if account.password_env:
            value = os.environ.get(account.password_env, '')
        else:
            with Path(account.password_file).open(encoding='utf-8') as file:
                value = file.read(4097).rstrip('\r\n')
        if value and len(value) <= 4096 and value.isprintable():
            return value
    except (OSError, ValueError):
        pass
    raise ValueError('Internet password unavailable. Check password_file or password_env.')


def fallback(room, row):
    """Replace one unsent envelope in place, retaining its copy number and history."""
    via = room.mail.email_via
    if (row['answers'] or 'internet' not in via or row['size'] > internet.SMALL
            or room._rows("SELECT 1 FROM copy WHERE message=? AND id!=?", row['id'], row['copy_id'])):
        return
    form = cross.service(room, [n for n in via[via.index('internet') + 1:] if n != 'internet'])
    if not form:
        return
    msg = internet.parse(row['raw'])
    body, files = internet.contents(msg)
    if files:
        return
    try:
        native, raw = cross._encode(room, form, target(row), str(msg['Subject']), body, [], room._now())
    except ValueError:
        return
    if row['operator'] is not None:
        room._db.execute('UPDATE rendering SET form=?,native=?,raw=? WHERE copy=?',
                         (form, native, raw, row['copy_id']))
    else:
        room._db.execute("INSERT INTO rendering VALUES(?,?,?,?,'[]',NULL,'','email','')",
                         (row['copy_id'], form, native, raw))
    if not row['operator']:
        sender = room.rp_box(room.credential.address) if form == 'rp' else (form, room.mycall, '')
        room._db.execute('UPDATE message SET net=?,name=?,office=? WHERE id=?', (*sender, row['id']))
    room._db.execute("UPDATE copy SET route='gateway' WHERE id=?", (row['copy_id'],))
    return form


def submit(room, row, server):
    recipient = show(internet_address(show(target(row))))
    for command, args, expected in ((server.mail, (room.mail.internet.address,), (250,)),
                                    (server.rcpt, (recipient,), (250, 251, 252)),
                                    (server.docmd, ('DATA',), (354,))):
        code, _ = command(*args)
        if code not in expected:
            raise smtplib.SMTPResponseException(code, b'')
    server.send(re.sub(br'(?m)^\.', b'..', row['raw']))
    # The terminating dot can commit the message even if we never see the reply.
    room._progress(row['copy_id'], 'internet', row['size'], room.mail.internet.smtp_host, 'submission')
    try:
        server.send(b'.\r\n')
        code, _ = server.getreply()
    except NETWORK:
        code = -1
    if code == 250:
        return 'taken', 'Sent by Internet.'
    if 400 <= code < 600:
        raise smtplib.SMTPResponseException(code, b'')
    return 'unconfirmed', 'May have been sent. No final SMTP reply.'


def send(room, server, say, *, offline=False):
    ok = True
    for candidate in room.headers():
        if candidate['box'] != 'out' or candidate['form'] != 'internet' or candidate['state'] != 'waiting':
            continue
        number = candidate['copy_id']
        with room._change():
            row = room.copy(number)
            if row['form'] != 'internet' or row['state'] != 'waiting' or row['why'] == 'paused':
                continue
            if why := internet.blocked(room, row):
                say(f'Copy {number}: {why}')
                ok = False
                continue
            if not room._claim([row], radio=None):
                continue
        try:
            if server is None:
                outcome, detail = 'no-link', 'SMTP unavailable. Waiting for Internet.'
            else:
                outcome, detail = submit(room, row, server)
        except smtplib.SMTPResponseException as error:
            outcome = 'refused' if 500 <= error.smtp_code < 600 else 'dropped'
            detail = f'SMTP reply {error.smtp_code}. ' + ('Refused.' if outcome == 'refused' else 'Waiting for Internet.')
            server = None
        except NETWORK:
            outcome, detail = 'dropped', 'SMTP connection lost. Waiting for Internet.'
            offline, server = True, None
        if outcome == 'unconfirmed':
            server = None
        with room._change():
            room.settle(number, outcome, station=room.mail.internet.smtp_host, kind='submission',
                        bytes=row['size'] if outcome in ('taken', 'unconfirmed') else 0, detail=detail, door='internet')
            if offline and outcome in ('no-link', 'dropped') and (form := fallback(room, row)):
                detail = f'Internet offline. Queued for {form}.'
                room._db.execute('UPDATE copy SET why=? WHERE id=?', (detail, number))
        say(f'Copy {number}: {detail}')
        ok &= outcome == 'taken'
    return ok


def outgoing(room, secret, check, say):
    account = room.mail.internet
    start = account.smtp_port == 587
    context = ssl.create_default_context()
    stage = 'connection'
    try:
        client = smtplib.SMTP if start else smtplib.SMTP_SSL
        options = {} if start else {'context': context}
        with closing(client(account.smtp_host, account.smtp_port, local_hostname='localhost',
                            timeout=TIMEOUT, **options)) as server:
            server.set_debuglevel(0)
            if start:
                stage = 'STARTTLS'
                server.starttls(context=context)
            stage = 'login'
            server.login(account.username or account.address, secret)
            say('SMTP login OK.')
            return check or send(room, server, say)
    except NETWORK as error:
        failed = 'TLS' if isinstance(error, ssl.SSLError) else stage
        say(f'SMTP {failed} failed.')
        if not check:
            send(room, None, say, offline=failed == 'connection' and not isinstance(error, smtplib.SMTPException))
        return False


class Inbox(imaplib.IMAP4_SSL):
    def read(self, size):
        if size > internet.MAX_EMAIL:
            raise self.abort('IMAP literal too large')
        return super().read(size)


def fetch(client, uid, fields):
    status, data = client.uid('FETCH', str(uid), '(' + fields + ')')
    if status == 'OK':
        for i, item in enumerate(data):
            meta, raw = item if isinstance(item, tuple) else (item, None)
            if raw is not None and i + 1 < len(data) and isinstance(data[i + 1], bytes):
                meta += data[i + 1]
            if meta and re.search(rb'\bUID ' + str(uid).encode() + rb'\b', meta, re.I):
                return meta, raw
    raise ValueError('IMAP fetch failed')


def read_one(room, client, uid, since):
    meta, _ = fetch(client, uid, 'UID INTERNALDATE RFC822.SIZE')
    stamp = re.search(br'INTERNALDATE "([^"]+)"', meta, re.I)
    size = re.search(br'RFC822\.SIZE (\d+)', meta, re.I)
    if not stamp or not size:
        raise ValueError('Missing message size or date')
    arrived = int(parsedate_to_datetime(stamp[1].decode()).timestamp())
    if arrived < since:
        return 0, 0
    length = int(size[1])
    if length > internet.MAX_EMAIL:
        return 0, 1
    _, raw = fetch(client, uid, 'UID BODY.PEEK[]')
    if raw is None or len(raw) != length:
        raise ValueError('Incomplete message')
    try:
        return int(internet.receive(room, raw, arrived)), 0
    except (MessageError, ValueError, KeyError, IndexError, AttributeError, TypeError, RecursionError, OverflowError):
        return 0, 1


def collect(room, client, validity, older, say):
    account = room.mail.internet
    mailbox = f'{account.imap_host}:{account.imap_port}/{account.address}'
    key = f'internet/{"older" if older else "new"}/{mailbox}/{validity}'
    since = 0 if older else internet.setup(room)
    last = int(room._get(key) or 0)
    criteria = ['UID', f'{last + 1}:*']
    if since:
        day = datetime.fromtimestamp(since - 86400, timezone.utc)
        criteria += ['SINCE', f'{day.day:02}-{imaplib.Months[day.month]}-{day.year}']
    status, data = client.uid('SEARCH', None, *criteria)
    if status != 'OK' or not data or data[0] is None:
        raise ValueError('IMAP search failed')
    uids = sorted({int(n) for n in data[0].split() if int(n) > last})
    count = skipped = 0
    for uid in uids[:BATCH]:
        added, ignored = read_one(room, client, uid, since)
        count += added
        skipped += ignored
        with room._change():
            room._set(key, str(max(uid, int(room._get(key) or 0))))
    say(f'IMAP collected {count}.')
    if skipped:
        say(f'Left {skipped} oversized or unreadable messages on the server.')
    if len(uids) > BATCH:
        say('More mail remains. Run the same command again.')


def incoming(room, secret, check, older, say):
    account = room.mail.internet
    stage = 'connection'
    try:
        client = Inbox(account.imap_host, account.imap_port, ssl_context=ssl.create_default_context(), timeout=TIMEOUT)
        try:
            stage = 'login'
            client.debug = 0
            client.login(client._quote(account.username or account.address), secret)
            stage = 'INBOX'
            if client.select(readonly=True)[0] != 'OK':
                raise ValueError('Cannot examine INBOX')
            validity = int(client.response('UIDVALIDITY')[1][0] or 0)
            if not validity:
                raise ValueError('Missing UIDVALIDITY')
            say('IMAP login and read-only INBOX OK.')
            if not check:
                stage = 'collection'
                collect(room, client, validity, older, say)
            return True
        finally:
            with suppress(*NETWORK):
                client.logout()
    except NETWORK as error:
        failed = 'TLS' if isinstance(error, ssl.SSLError) else stage
        say(f'IMAP {failed} failed.')
        return False


def run(room, *, check=False, older=False, say=print):
    account = room.mail.internet
    say(internet.describe(account))
    secret = password(account)
    sent = outgoing(room, secret, check, say)
    received = incoming(room, secret, check, older, say)
    return 0 if sent and received else 1
