# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Internet envelopes for station mail."""
from datetime import datetime, timezone
from email import policy
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import format_datetime, make_msgid
import base64
import hashlib
import json
import uuid
import re

from ..rpoffice.common import MAX_EMAIL
from ..rpoffice.inbound import Html, parse, text
from .address import internet_address, show
from .room import Draft, target, _ROWS

SMALL = 8192
_ID = re.compile(r'<[^<>\s@]{1,200}@[^<>\s@]{1,253}>')


def index_inbox(room, ident=None):
    """Match the office Message-ID only for the same pair of mailboxes."""
    from ..radiopost.message import id_text
    db = room._db
    duplicate = False
    with room._change():
        for row in room._rows(_ROWS + """WHERE c.box='in' AND m.form IN ('rp','internet')
                AND (? IS NULL OR m.id=?) AND NOT EXISTS
                (SELECT 1 FROM mailbox_id WHERE message=m.id) ORDER BY m.id""", ident, ident):
            source = row['name'] + '@' + row['office']
            box = target(row)
            dest = box.name + '@' + box.office
            if row['form'] == 'rp':
                mid = f"<{id_text(bytes.fromhex(row['native']))}@{row['office']}>"
            else:
                mid = row['native'].partition('/')[2]
            prior = db.execute("""SELECT m.id,m.thread FROM mailbox_id i JOIN message m ON m.id=i.message
                WHERE identity=? AND sender=? AND recipient=? AND m.form!=?""",
                (mid, source, dest, row['form'])).fetchone()
            db.execute('INSERT OR IGNORE INTO mailbox_id VALUES(?,?,?,?)', (row['id'], mid, source, dest))
            if prior and mid:
                db.execute("UPDATE copy SET box='mirror' WHERE id=?", (row['copy_id'],))
                db.execute('UPDATE message SET thread=? WHERE id=?', (prior[1], row['id']))
                duplicate = True
    return duplicate


def pack(body, files, *metadata):
    return json.dumps([body, [(n, k, base64.b64encode(data).decode()) for n, k, data in files], *metadata]).encode()


def queue(room, box, role, subject, body, files, parent):
    from .address import Box
    internet_address(show(box))
    if len(body.encode()) + sum(len(f[2]) for f in files) > MAX_EMAIL:
        raise ValueError('Internet mail takes at most 10 MiB.')
    raw = pack(body, files)
    draft = Draft('email', uuid.uuid4().hex, raw, Box('email', '', ''), 'operator', subject,
                  room._now(), (box,), answers=parent, files=len(files))
    filed = room.file(draft, door='operator')
    room._db.execute("UPDATE copy SET role=?,route='gateway' WHERE message=?", (role, filed.id))


def unpack(raw):
    body, files, *metadata = json.loads(raw)
    return body, [(name, kind, base64.b64decode(data)) for name, kind, data in files], *metadata


def prepare(room):
    """Cache the current plan until the first attempt fixes its envelope."""
    from . import cross
    from .address import Box, rp_account
    query = _ROWS + """WHERE m.form='email' AND c.state='waiting'
        AND NOT EXISTS (SELECT 1 FROM attempt WHERE copy=c.id)"""
    with room._change() as db:
        for row in room._rows(_ROWS + "WHERE r.form='email' AND c.state='waiting' AND c.why!='paused'"):
            body, files, form, subject = unpack(row['raw'])
            if form not in room.mail.email_via:
                db.execute("UPDATE copy SET why='Held by [mail] email_via.' WHERE id=?", (row['copy_id'],))
                continue
            try:
                native, raw = cross._encode(room, form, target(row), subject, body, files, row['arrived'])
            except ValueError as error:
                db.execute('UPDATE copy SET why=? WHERE id=?', (str(error), row['copy_id']))
                continue
            db.execute('UPDATE rendering SET form=?,native=?,raw=? WHERE copy=?',
                       (form, native, raw, row['copy_id']))
            db.execute("UPDATE copy SET why='' WHERE id=?", (row['copy_id'],))
        for row in room._rows(query):
            parent = db.execute("SELECT * FROM message WHERE id=?", (row['answers'],)).fetchone()
            via = [parent['form']] if parent else room.mail.email_via
            form = cross.service(room, via)
            if not form:
                continue
            if form == 'internet':
                author = internet_address(room.mail.internet.address)
            elif form == 'rp':
                author = rp_account(room.credential.address)
            else:
                author = Box(form, room.mycall)
            if form == row['form'] and author == Box(row['net'], row['name'], row['office']):
                continue
            body, files = unpack(db.execute('SELECT raw FROM message WHERE id=?', (row['id'],)).fetchone()[0])
            try:
                native, raw = cross._encode(room, form, target(row), row['subject'], body, files,
                                            row['date'], carried=False, parent=parent)
            except ValueError as error:
                db.execute('DELETE FROM rendering WHERE copy=?', (row['copy_id'],))
                db.execute('UPDATE copy SET why=? WHERE id=?', (str(error), row['copy_id']))
                continue
            if db.execute('SELECT 1 FROM rendering WHERE form=? AND native=? AND copy!=?',
                          (form, native, row['copy_id'])).fetchone():
                db.execute("UPDATE copy SET why='Identical envelope already queued.' WHERE id=?", (row['copy_id'],))
                continue
            db.execute("""INSERT INTO rendering VALUES(?,?,?,?,'[]',NULL,'','email','')
                ON CONFLICT(copy) DO UPDATE SET form=excluded.form,native=excluded.native,raw=excluded.raw""",
                       (row['copy_id'], form, native, raw))
            db.execute('UPDATE message SET net=?,name=?,office=? WHERE id=?', (*author, row['id']))
            db.execute("UPDATE copy SET why='' WHERE id=? AND why!='paused'", (row['copy_id'],))


def describe(account):
    if not account:
        raise ValueError('Set up [mail.internet] in the station file first.')
    tls = 'STARTTLS' if account.smtp_port == 587 else 'TLS'
    return (f'Internet mail for {account.address}\n'
            f'SMTP {account.smtp_host}:{account.smtp_port} {tls}\n'
            f'IMAP {account.imap_host}:{account.imap_port} TLS, read-only INBOX')


def blocked(room, row):
    account = room.mail.internet
    if row['state'] == 'unconfirmed':
        return 'May have been sent. Check with the recipient before writing again.'
    if not account or sender(parse(row['raw'])) != internet_address(account.address):
        return 'Restore the Internet account that wrote this copy.'
    if 'internet' not in room.mail.email_via and not row['answers']:
        return 'Held by [mail] email_via.'
    from . import cross
    return cross.blocked(room, row, None)


def setup(room):
    key = 'internet/start/' + room.mail.internet.address
    with room._change():
        if room._get(key) is None:
            room._set(key, str(room._now()))
        return int(room._get(key))


def ids(message, field):
    return _ID.findall(str(message.get(field, '')))


def compose(account, to, cc, subject, body, files, date, parent=None, *, carried=False):
    sender = internet_address(account.address)
    msg = EmailMessage(policy=policy.SMTP)
    msg['From'] = Address(account.display_name, sender.name, sender.office)
    for field, group in (('To', to), ('Cc', cc)):
        if group:
            recipients = [internet_address(show(box)) for box in group]
            msg[field] = [Address(username=box.name, domain=box.office) for box in recipients]
    if subject and not subject.isprintable():
        raise ValueError('The subject must fit on one line.')
    msg['Subject'] = subject
    msg['Date'] = format_datetime(datetime.fromtimestamp(date, timezone.utc))
    native = make_msgid(domain=sender.office)
    msg['Message-ID'] = native
    if carried:
        msg['Auto-Submitted'] = 'auto-generated'
    if parent:
        original = parse(parent['raw'])
        if refs := ids(original, 'Message-ID'):
            msg['In-Reply-To'] = refs[0]
            msg['References'] = ' '.join([*ids(original, 'References')[-12:], refs[0]])
    if len(body) + sum(len(data) for _, _, data in files) > MAX_EMAIL:
        raise ValueError('Internet mail takes at most 10 MiB.')
    msg.set_content(body, cte='quoted-printable')
    for name, kind, data in files:
        if not name or not name.isprintable():
            raise ValueError('Give each attachment a name on one line.')
        if not re.fullmatch(r'(?:application|audio|image|text|video)/[a-zA-Z0-9.+_-]+', kind):
            kind = 'application/octet-stream'
        main, sub = kind.split('/')
        msg.add_attachment(data, maintype=main, subtype=sub, filename=name)
    raw = msg.as_bytes()
    if len(raw) > MAX_EMAIL:
        raise ValueError('Internet mail takes at most 10 MiB including headers and encoding.')
    return Draft('internet', native, raw, sender, 'operator', subject, date, to, cc, files=len(files))


def contents(message):
    part = message.get_body(('plain', 'html'))
    body = text(part) if part else ''
    if part and part.get_content_type() == 'text/html':
        html = Html()
        html.feed(body)
        body = html.plain()
    files = []
    names = set()
    suffixes = {}

    def visit(item):
        if item is part:
            return
        kind = item.get_content_type()
        if item.is_multipart() and item.get_content_maintype() == 'multipart':
            for child in item.iter_parts():
                visit(child)
            return
        name = item.get_filename()
        if not name and not item.is_attachment() and kind in ('text/plain', 'text/html'):
            return
        if item.is_multipart():
            data = b''.join(child.as_bytes() for child in item.iter_parts())
        else:
            data = item.get_payload(decode=True) or b''
        name = (name or 'attachment').replace('\\', '/').rsplit('/', 1)[-1]
        name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', '_', name or 'attachment')[:160].strip(' .') or 'attachment'
        original = name
        suffix = suffixes.get(original.casefold(), 1)
        while name.casefold() in names:
            suffix += 1
            name = f'{suffix}-{original}'
        suffixes[original.casefold()] = suffix
        names.add(name.casefold())
        files.append((name, kind, data))

    visit(message)
    return body.replace('\r\n', '\n'), files


def sender(message):
    field, = message.get_all('From', [])
    address, = field.addresses
    return internet_address(address.addr_spec)


def verdict(account, msg, source):
    """The receiving host must strip incoming results bearing its own ID."""
    if not account.authserv_id:
        return 'none'
    results = [v.split(';') for v in msg.get_all('Authentication-Results', ())]
    trusted = [parts[1:] for parts in results if parts[0].strip().lower() == account.authserv_id.lower()]
    if len(trusted) == 1:
        checks = [part.strip().lower() for part in trusted[0] if part.strip().lower().startswith('dmarc=')]
        if len(checks) == 1 and re.fullmatch(
                r'dmarc=pass(?:\s+\([^()]*\))?\s+header\.from=' + re.escape(source.office), checks[0]):
            return 'dmarc'
    return 'none'


def receive(room, raw, arrived):
    account = room.mail.internet
    msg = parse(raw)
    source = sender(msg)
    box = internet_address(account.address)
    prefix = account.address + '/'
    native = prefix + next(iter(ids(msg, 'Message-ID')), hashlib.sha256(raw).hexdigest())
    if room.known('internet', native):
        return False
    _, files = contents(msg)
    subject = ' '.join(str(msg.get('Subject', '')).splitlines())
    parent = None
    for ref in (ids(msg, 'In-Reply-To') + ids(msg, 'References')[::-1])[:32]:
        rows = room._rows("""SELECT id FROM message WHERE form='internet'
                           AND native IN (?,?) UNION ALL SELECT c.message FROM rendering r
                           JOIN copy c ON c.id=r.copy WHERE r.form='internet' AND r.native=? LIMIT 1""", ref, prefix + ref, ref)
        if rows:
            parent = rows[0][0]
            break
    draft = Draft('internet', native, raw, source, verdict(account, msg, source), subject, arrived, (box,),
                  answers=parent, files=len(files))
    return not room.file(draft, door='email').duplicate
