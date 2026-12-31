# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A crossing keeps the original and makes one stable envelope per destination."""
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import re
import secrets
import uuid

from ..radiopost import signing
from ..radiopost.identity import base_call
from ..radiopost.message import Message, display_body, normal_text, open_air
from ..rpoffice.third_party import permitted
from . import evidence
from .address import NETWORKS, SERVICES, Box, parse, routed, rp_account, show, to_rp_wire, wl_address

NO_CARRY = 'This station does not carry mail between networks.'

SCHEMA = """
CREATE TABLE IF NOT EXISTS rendering(
    copy INTEGER PRIMARY KEY REFERENCES copy(id),
    form TEXT NOT NULL, native TEXT NOT NULL, raw BLOB NOT NULL, lost TEXT NOT NULL,
    reference TEXT UNIQUE, owner TEXT NOT NULL, network TEXT NOT NULL, operator TEXT NOT NULL,
    UNIQUE(form,native));
CREATE VIEW IF NOT EXISTS "returning" AS
    SELECT c.message,r.form,r.native,r.reference,r.owner,r.network,
           m.net,m.name,m.office,c.net AS dest,c.name AS recipient,c.office AS domain
    FROM rendering r JOIN copy c ON c.id=r.copy JOIN message m ON m.id=c.message
    WHERE r.reference IS NOT NULL;
"""

_AUTO = re.compile(r'^(?:notice:|\[RP receipt\]|auto(?:matic)?[ -]?(?:reply|response)|out of office|'
                   r'delivery (?:status|failure|receipt|report)|read receipt|undeliverable|returned mail|'
                   r'not delivered|message (?:delivered|read)|read:|not read:)', re.I)
_BLOCK = re.compile(r'^(?:From \S+ by way of \S+\.|[A-Z0-9/-]+ via [A-Z0-9/-]+\nRadioPost: )', re.I)
_ENCRYPTED = re.compile(r'-----BEGIN PGP MESSAGE-----|^Content-Type:\s*(?:multipart/encrypted|'
                        r'application/(?:x-)?pkcs7-mime)', re.I | re.M)
_REFERENCE = re.compile(r'\b(?:Reference\s+)?([A-Z0-9/-]+-[0-9A-F]{16})\b', re.I)


def carried(body):
    return bool(_BLOCK.match(normal_text(body).lstrip()))


def reply_subject(subject):
    return _REFERENCE.sub('', subject).strip()


def automatic(subject, body, headers=None):
    subject = re.sub(r'^(?:(?:re|fw|fwd):\s*)+', '', subject.strip(), flags=re.I)
    if _AUTO.match(subject) or body.lstrip().lower().startswith('[rp receipt]'):
        return True
    if headers is None:
        return False
    return (any(v.strip().lower() != 'no' for v in headers.get_all('Auto-Submitted') or ())
            or any(v.lower() in ('bulk', 'list', 'junk') for v in headers.get_all('Precedence') or ())
            or any(v.lower() != 'private' for v in headers.get_all('Type') or ())
            or any(headers.get_all(h) for h in ('X-Autoreply', 'X-Autorespond', 'List-Id')))


def _allowed(room, owner, network):
    rules = room.mail.carry
    return network in rules.get('to', ()) and any(
        owner == (value if value == 'board' else show(parse(value))) for value in rules.get('from', ()))


def permission(room, sender, door, network):
    if door == 'bbs' and _allowed(room, 'board', network):
        return 'board'
    if _allowed(room, show(sender), network):
        return show(sender)


def blocked(room, row, radio):
    """None denotes an Internet handover. An unknown radio callsign fails closed."""
    if row['via_door'] == 'email' and row['operator'] and row['target_net'] != 'bbs' and radio is not None and row['proof'] != 'dmarc':
        return 'The receiving mail server did not verify the sender.'
    if row['operator'] == '' and not row['answers'] and row['form'] not in room.mail.email_via:
        return 'Held by [mail] email_via.'
    if not row['operator']:
        return ''
    why = ''
    if row['operator'] != room.mycall or not _allowed(room, row['owner'], row['network']):
        why = 'Held by [mail.carry].'
    elif row['target_net'] == 'email' and row['form'] not in room.mail.email_via:
        why = 'Held by [mail] email_via.'
    elif row['reference'] and row['target_net'] != 'lx' and radio is not None and (
            not radio or '@' in radio or not permitted(room.mail.country, radio)):
        why = f'Third-party mail held for {radio or "unknown station"} under [mail] country.'
    return why


def eligible(room, row, radio):
    if row['operator'] is None:
        return True
    why = blocked(room, row, radio)
    if why != row['why'] and row['state'] in ('waiting', 'unconfirmed', 'offered'):
        room._db.execute('UPDATE copy SET why=? WHERE id=?', (why, row['copy_id']))
    return not why


def _content(draft):
    if draft.form == 'internet':
        from .internet import contents, parse
        msg = parse(draft.raw)
        return (*contents(msg), msg)
    if draft.form == 'rp':
        msg = open_air(draft.raw)
        return display_body(msg), [(f[1], f[2], f[3]) for f in msg.files or ()], msg
    if draft.form == 'wl':
        from ..winlink import Message as B2F, decompress
        msg = B2F.parse(decompress(draft.raw))
        return normal_text(msg.body.decode('latin-1')), [
            (a.name, 'application/octet-stream', a.data) for a in msg.attachments], msg
    if draft.form == 'lx':
        from ..lxmf.mail import Message as Letter
        msg = Letter.read(draft.raw)
        body = msg.content.decode('utf-8', 'replace')
        if body.startswith('To: ') and draft.to and draft.to[0].net != 'lx':
            body = body.partition('\n')[2]
        return body, [], msg
    if draft.form == 'chat':
        return normal_text(json.loads(draft.raw)['body']), [], None
    return normal_text(draft.raw.decode()), [], None


def _check(room, draft, body, files, msg):
    sender = draft.sender
    if not room.mycall:
        raise ValueError('Set station.mycall before carrying mail.')
    if (parse(show(sender)) != sender or NETWORKS[sender.net].peer == 'call'
            and base_call(sender.name) == base_call(room.mycall)
            or sender.net == 'rp' and room.credential and sender == rp_account(room.credential.address)):
        raise ValueError('The station cannot carry its own mail.')
    if draft.form == 'lx' and (not msg or sender != Box('lx', msg.source.hex())
                               or draft.proof != 'lx-signed' or msg.source == room.lx.address):
        raise ValueError('Reticulum forwarding needs a signed message from another mailbox.')
    if draft.form == 'wl' and (len(msg.get_all('From')) != 1 or wl_address(msg.sender) != sender):
        raise ValueError('Winlink needs one sender.')
    if draft.form == 'rp' and sender.net == 'rp' and rp_account(msg.sender) != sender:
        raise ValueError('RadioPost sender mismatch.')
    if draft.form == 'internet':
        from .internet import SMALL, internet_address
        if (sender == internet_address(room.mail.internet.address) or files or len(draft.raw) > SMALL
                or len(body.encode()) > SMALL
                or msg.get_content_type() == 'multipart/report' or msg.get('Return-Path') == '<>'
                or msg.get('X-Auto-Response-Suppress') or msg.get('X-Loop')):
            raise ValueError('Keep this Internet message in the inbox.')
    headers = msg if draft.form in ('wl', 'internet') else None
    original = msg.body if draft.form == 'rp' else body
    if automatic(draft.subject, original, headers) or carried(original):
        raise ValueError('Automatic and already carried mail stops here.')
    if (draft.subject and not draft.subject.isprintable() or '\0' in body or _ENCRYPTED.search(body)
            or headers and _ENCRYPTED.search('Content-Type: ' + headers.get('Content-Type', ''))
            or any(not name.isprintable() or _ENCRYPTED.search('Content-Type: ' + kind)
                   for name, kind, _ in files)):
        raise ValueError('Only plain text can cross networks.')


def _proof(room, draft, msg, door, session):
    if draft.form == 'internet':
        from .internet import verdict
        return verdict(room.mail.internet, msg, draft.sender)
    if draft.form == 'lx' and door == 'lx':
        return draft.proof
    if NETWORKS[draft.sender.net].peer == 'call':
        return 'callsign'
    if draft.sender.net == 'rp':
        if draft.proof == 'office' and door in ('office', 'bbs'):
            return 'office'
        if draft.form == 'rp':
            account = room.sender_account(session)
            if account and rp_account(account.address) == draft.sender:
                return 'rp-session'
            if signing.status(msg, room.contacts()).startswith('Signed by '):
                return 'rp-signed'
    return 'none'


def service(room, via):
    for form in via:
        if form == 'internet':
            if room.mail.internet:
                return form
        elif (room.credential if form == 'rp' else room.mycall):
            return form


def _form(room, box):
    if box.net == 'email':
        if form := service(room, room.mail.email_via):
            return form
        raise ValueError('Set [mail] email_via to an available route for e-mail.')
    return NETWORKS[box.net].forms[0]


def _encode(room, form, box, subject, body, files, date, *, carried=True, parent=None):
    if form == 'lx':
        return room.lx.encode(box, subject, body)
    if form == 'internet':
        from .internet import compose
        draft = compose(room.mail.internet, (box,), (), subject, body, files, date, parent, carried=carried)
        return draft.native, draft.raw
    if form == 'rp':
        from ..radiopost.session import MAX_AIR
        if not room.credential:
            raise ValueError('RadioPost needs a station account.')
        reply = bytes.fromhex(parent['native']) if parent and parent['form'] == 'rp' else None
        msg = Message.compose(room.credential.address, [to_rp_wire(box)], subject, body, files=files,
                              date=date, reply_to=reply)
        msg = routed(msg, (box,))
        if not carried:
            msg = room.sign(msg)
        raw = msg.air()
        if len(raw) > MAX_AIR:
            raise ValueError(f'RadioPost takes at most {MAX_AIR} bytes.')
        return msg.content_id.hex(), raw
    if form == 'text':
        return uuid.uuid4().hex, body.encode()
    when = datetime.fromtimestamp(date, timezone.utc)
    name = show(box) if box.net == 'email' else box.name
    if form == 'wl':
        from ..winlink.message import Attachment, compose
        from .room import winlink
        try:
            (subject + body + name + ''.join(f[0] for f in files)).encode('latin-1')
        except UnicodeEncodeError:
            raise ValueError('Winlink takes only Latin-1 text.') from None
        letter = winlink(compose(room.mycall, name, subject, body, date=when,
                                 attachments=[Attachment(n, data) for n, _, data in files]))
        return letter.native, letter.raw
    from ..contact.mail_parking import validate_content
    from ..contact.vchat import VMail
    body = body.replace('\n', '\r\n')
    validate_content(subject, body)
    stamp = when.strftime('%Y-%m-%d %H:%M:%S')
    mail = VMail(subject, body, room.mycall, name, stamp)
    native = hashlib.sha256(mail.wire().encode()).hexdigest()
    raw = json.dumps({'from': room.mycall, 'to': name, 'utc': stamp, 'subject': subject, 'body': body}).encode()
    return native, raw


def _subject_space(form, text):
    if form == 'chat':
        return NETWORKS[form].limit - len(text.replace('\n', '\r\n'))
    if form in SERVICES:
        return SERVICES[form].subject


def render(room, draft, box, content, *, defer=False):
    form = _form(room, box)
    body, files, msg = content
    lost = []
    if draft.form == 'rp':
        if signing.SIGNATURE in msg.fields:
            lost.append('RadioPost signature')
        if draft.proof == 'rp-session':
            lost.append('RadioPost session proof')
        if msg.form:
            lost.append('form template')
        lost.extend(f'{f[1]} ({f[3]} bytes held at the office)' for f in msg.held or ())
    if draft.proof == 'office':
        lost.append('office proof')
    if not NETWORKS[box.net].files or form in SERVICES and not SERVICES[form].files:
        lost.extend(f'{name} ({len(data)} bytes)' for name, _, data in files)
        files = []
    if evidence.verified(draft.proof):
        proof = 'Verified here only.'
    elif draft.sender.net in ('email', 'rp'):
        proof = 'Sender not verified.'
    else:
        proof = 'Callsign not verified.'
    reference = f'{room.mycall}-{secrets.token_hex(8).upper()}'
    subject = reply_subject(draft.subject) if draft.answers else draft.subject
    tag = f'Reference {reference}'

    def text():
        return (f'From {show(draft.sender)} by way of {room.mycall}. {proof}\n'
                f'Not carried: {", ".join(lost) or "nothing"}.\n{tag}\n\n')

    block = text()
    limit = _subject_space(form, block + body)
    if limit is not None and subject and len(subject) + 1 + len(tag) > limit:
        lost.append('end of subject')
        block = text()
        subject = subject[:max(0, _subject_space(form, block + body) - len(tag) - 1)].rstrip()
        if not subject:
            lost[-1] = 'subject'
            block = text()
    subject = f'{subject} {tag}'.strip()
    if defer and box.net == 'email':
        from .internet import internet_address, pack
        internet_address(show(box))
        pending = pack(block + body, files, form, subject)
        return 'email', uuid.uuid4().hex, pending, lost, reference
    native, raw = _encode(room, form, box, subject, block + body, files, room._now())
    return form, native, raw, lost, reference


def _prepare(room, draft, door, session, content):
    _check(room, draft, *content)
    return replace(draft, proof=_proof(room, draft, content[2], door, session))


def preview(room, draft, door):
    box, = draft.to
    content = _content(draft)
    draft = _prepare(room, draft, door, None, content)
    form, _, _, lost, _ = render(room, draft, box, content)
    return form, lost


def _return_box(row):
    if row['via_door'] == 'bbs' and row['via_peer']:
        return Box('bbs', row['via_peer'])
    return Box(row['net'], row['name'], row['office'])


def reply_to(room, sender, subject, body, parent=None, *, system='rp'):
    refs = set(_REFERENCE.findall((subject + '\n' + '\n'.join(body.splitlines()[:6])).upper()))
    parent = parent if isinstance(parent, str) else parent.hex() if parent else ''
    if len(refs) > 1 or not (refs or parent):
        return
    rows = room._rows("""SELECT r.*,m.via_door,m.via_peer FROM "returning" r
                      JOIN message m ON m.id=r.message WHERE (r.form=? AND r.native=?) OR r.reference=?""",
                      system, parent, next(iter(refs), ''))
    if len(rows) == 1:
        row = rows[0]
        if (sender == Box(row['dest'], row['recipient'], row['domain'])
                and (not refs or row['reference'] in refs)
                and (not parent or row['form'] == system and row['native'] == parent)):
            return row


def _save(room, ident, box, rendered, owner, network):
    copy, = room._db.execute("""SELECT id FROM copy WHERE message=? AND box='out'
                             AND (net,name,office)=(?,?,?)""", (ident, *box)).fetchone()
    form, native, raw, lost, reference = rendered
    room._db.execute('INSERT INTO rendering VALUES(?,?,?,?,?,?,?,?,?)',
                     (copy, form, native, raw, json.dumps(lost), reference, owner, network, room.mycall))
    if box.net == 'email':
        room._db.execute("UPDATE copy SET route='gateway' WHERE id=?", (copy,))


def file(room, draft, door, peer, session):
    from .room import Filed
    boxes = dict.fromkeys((*draft.to, *draft.cc))
    crossed = [b for b in boxes if b.net != door]
    reply = None
    try:
        if not crossed:
            if not room.mail.carry or not room._rows('SELECT 1 FROM rendering WHERE reference IS NOT NULL LIMIT 1'):
                return
            content = _content(draft)
            body, _, msg = content
            parent = msg.reply_to if draft.form == 'rp' else None
            if draft.form == 'internet':
                from .internet import ids
                parent = next(iter(ids(msg, 'In-Reply-To')), None)
            if draft.form == 'lx' and isinstance(msg.fields.get(0x30), bytes):
                parent = msg.fields[0x30]
            reply = reply_to(room, draft.sender, draft.subject, body, parent, system=draft.form)
            if draft.form == 'internet' and reply and reply['form'] != 'internet':
                return
            if not reply or not _allowed(room, reply['owner'], reply['network']):
                return
            box = _return_box(reply)
            if draft.form == 'internet' and (box.net == 'email' or box.net != 'bbs' and draft.proof != 'dmarc'):
                return
            draft = replace(draft, to=(box,), cc=(), answers=reply['message'])
            crossed = [box]
        else:
            if not room.mail.carry:
                raise ValueError(NO_CARRY + ' Ask the operator about [mail.carry].')
            content = _content(draft)
        draft = _prepare(room, draft, door, session, content)
        envelopes = {}
        for box in crossed:
            if draft.form == 'internet' and box.net != 'bbs' and draft.proof != 'dmarc':
                raise ValueError('The receiving mail server did not verify the sender.')
            if parse(show(box)) != box:
                raise ValueError('Give the exact destination mailbox.')
            owner, network = ((reply['owner'], reply['network']) if reply else
                              (permission(room, draft.sender, door, box.net), box.net))
            if not owner:
                raise ValueError(f'[mail.carry] does not allow {show(draft.sender)} to send to {network}.')
            envelopes[box] = render(room, draft, box, content, defer=True), owner, network
    except ValueError as error:
        if reply or not crossed:
            return  # A reply we cannot carry remains addressed to this station.
        return Filed(None, {b: str(error) if b in crossed else '' for b in boxes})
    filed = room._file(draft, door, peer, session)
    for box, envelope in envelopes.items():
        _save(room, filed.id, box, *envelope)
    for box in set((*draft.to, *draft.cc)) - envelopes.keys():
        room._db.execute("""UPDATE copy SET box='in',state='unread'
                          WHERE message=? AND (net,name,office)=(?,?,?)""", (filed.id, *box))
    room._remember(draft.sender, 'mail')
    return filed


def notice(room, row, state, detail=''):
    from .room import Draft, target
    if not row['reference']:
        return
    box = _return_box(row)
    subject = f'Notice: {show(target(row))} {state}'
    body = f'Reference {row["reference"]}\n{detail}'.strip()
    draft = Draft('text', uuid.uuid4().hex, body.encode(), Box('bbs', row['operator']),
                  'operator', subject, room._now(), (box,), answers=row['id'])
    try:
        form = _form(room, box) if row['operator'] == room.mycall else 'text'
        native, raw = _encode(room, form, box, subject, body, [], draft.date)
        if room._rows('SELECT 1 FROM rendering WHERE form=? AND native=?', form, native):
            return
    except ValueError:
        form = 'text'
    filed = room._file(draft, 'operator', incoming=form == 'text')
    if form != 'text':
        _save(room, filed.id, box, (form, native, raw, [], None), row['owner'], row['network'])
