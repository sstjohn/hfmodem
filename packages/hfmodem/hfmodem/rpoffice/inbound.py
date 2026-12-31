# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-6 incoming envelope policy, MIME conversion and delivery."""
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
import json
import re

from hfmodem.core import cbor
from hfmodem.radiopost.identity import lowercase
from hfmodem.radiopost.message import HELD, INFLATE_LIMIT, TRIMMED, Message, normal_text, open_air
from . import accounts, groups, mail, relay
from .common import MAX_AIR, MAX_EMAIL, address, digest

OK, TAKEN = '250 2.1.5', '250 2.0.0'
DENY, RETRY, LARGE, UNSAFE = '550 5.7.1', '451 4.7.1', '552 5.3.4', '554 5.7.1'
EXECUTABLE = tuple('.' + x for x in 'exe com scr pif bat cmd msi js jse vbs vbe wsf hta jar ps1 lnk'.split())


class TooLarge(ValueError):
    pass


def parse(raw):
    return BytesParser(policy=policy.SMTP).parsebytes(raw)


def matches(row, sender):
    entries = json.loads(row['entries'])
    return sender in entries or '@' + sender.rpartition('@')[2] in entries


def known(tx, sender):
    return sender.rpartition('@')[2] in tx.trust().keys


def rcpt(tx, envelope, addr, login=None):
    if login:
        return OK
    if group := groups.load_list(tx, addr):
        return OK if envelope in group['senders'] else DENY
    row = tx.account(addr)
    return OK if not row or not envelope or matches(row, envelope) or known(tx, envelope) else DENY


def unsafe(email):
    for part in email.walk():
        mime = part.get_content_type()
        if mime in ('multipart/encrypted', 'application/x-msdownload', 'application/x-dosexec', 'application/x-msi'):
            return True
        if mime in ('application/pkcs7-mime', 'application/x-pkcs7-mime') and part.get_param('smime-type') != 'signed-data':
            return True
        if (part.get_filename() or '').strip().lower().endswith(EXECUTABLE):
            return True
        if part.get_content_maintype() == 'text' and '-----BEGIN PGP MESSAGE-----' in text(part):
            return True
    return False


def addresses(email, header):
    result = []
    for field in email.get_all(header, []):
        for item in field.addresses:
            try:
                result.append(address(item.addr_spec))
            except ValueError:
                if header == 'From':
                    raise
    return result


def sent(tx, mid):
    if mid and (row := tx.room.one('select air from sent where mid=?', str(mid))):
        return open_air(row[0])


def failed(tx, email):
    if email.get_content_type() != 'multipart/report' or email.get_param('report-type') != 'delivery-status':
        return
    original, lines = None, []
    for part in email.iter_parts():
        if part.get_content_type() == 'message/delivery-status':
            for block in part.get_payload()[1:]:
                if block.get('Action', '').lower() == 'failed':
                    target = block.get('Final-Recipient', '').partition(';')[2].strip()
                    reason = block.get('Diagnostic-Code', '').partition(';')[2].strip() or block.get('Status')
                    lines.append(f'{target}: {reason}\n')
        if part.get_content_type() == 'text/rfc822-headers':
            original = sent(tx, parse(part.get_payload(decode=True)).get('Message-ID'))
        if part.get_content_type() == 'message/rfc822':
            original = sent(tx, part.get_payload(0).get('Message-ID'))
    if original and lines:
        return bounce(tx, original, ''.join(lines))


def bounce(tx, original, reason, *, confirmed=True):
    subject = 'Not delivered: ' if confirmed else 'Delivery not confirmed: '
    return Message.compose('postmaster@' + tx.domain, [original.sender], subject + original.subject,
                           reason, reply_to=original.content_id, date=tx.now)


def check(tx, email, size, envelope, targets, *, dmarc=None, dkim=None, login=None, limit=MAX_EMAIL):
    for addr in targets:
        group, row = groups.load_list(tx, addr), tx.account(addr)
        if not group and not row:
            continue
        if not login:
            if dmarc not in ('pass', 'fail', 'none') or dkim is None:
                return RETRY
            if dmarc == 'fail':
                return DENY
        try:
            sender, = addresses(email, 'From')
        except (ValueError, AttributeError):
            return DENY
        signed = sender.rpartition('@')[2] in (dkim or ())
        if group:
            if sender not in group['senders'] or not (login == sender if login else signed or dmarc == 'pass'):
                return DENY
        elif not login:
            if not envelope:
                report = failed(tx, email)
                if not report or not report.addressed_to(addr):
                    return DENY
            elif not (matches(row, sender) or known(tx, sender) and signed):
                return DENY
        if not login and size > limit:
            return LARGE
        if unsafe(email):
            return UNSAFE
    return TAKEN


class Html(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.links, self.hidden = [], [], 0
        self.href = None

    def handle_starttag(self, tag, attrs):
        if tag in ('head', 'style', 'script'):
            self.hidden += 1
        if tag in ('p', 'br', 'div', 'li'):
            self.parts.append('\n\n' if tag == 'p' else '\n')
        if tag == 'a':
            self.href = dict(attrs).get('href')

    def handle_endtag(self, tag):
        if tag in ('head', 'style', 'script'):
            self.hidden = max(0, self.hidden - 1)
        if tag == 'a' and self.href:
            self.links.append(self.href)
            self.parts.append(f' [{len(self.links)}]')
            self.href = None

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(re.sub(r'\s+', ' ', data))

    def plain(self):
        self.close()
        return ''.join(self.parts).strip() + '\n\n' + '\n'.join(
            f'[{i}] {url}' for i, url in enumerate(self.links, 1))


def text(part):
    data = part.get_payload(decode=True) or b''
    try:
        return data.decode(part.get_content_charset() or 'utf-8', errors='replace')
    except LookupError:
        return data.decode(errors='replace')


def trimmed(part):
    body = text(part) if part else ''
    if part and part.get_content_type() == 'text/html':
        html = Html()
        html.feed(body)
        body = html.plain()
    lines = [line.rstrip() for line in normal_text(body).rstrip().split('\n')]
    end = len(lines)
    while end and (not lines[end - 1] or lines[end - 1].startswith('>')):
        end -= 1
    if not any(line.startswith('>') for line in lines[end:]):
        end = len(lines)
    for i, line in enumerate(lines[:end]):
        if line == '-----Original Message-----':
            end = i
            break
        if line.startswith('From:') and any(s.startswith('Sent:') for s in lines[i+1:i+4]):
            end = i - 1 if i and re.fullmatch('_+', lines[i-1]) else i
            break
        if line.startswith('On ') and end - i <= 2 and lines[end-1].endswith('wrote:'):
            end = i
            break
    return '\n'.join(lines[:end]).rstrip() + '\n', TRIMMED if end < len(lines) else 0


def convert(tx, email, attach, limit=MAX_AIR, ref=None, *, arrived=None):
    try:
        date = int(parsedate_to_datetime(str(email['Date'])).timestamp())
    except (ValueError, OverflowError, TypeError, OSError):
        date = tx.now if arrived is None else arrived
    part = email.get_body(('plain', 'html'))
    body, flags = trimmed(part)
    fields = {1: 1, 2: addresses(email, 'From')[0], 3: addresses(email, 'To'), 5: max(0, date),
              6: normal_text(str(email.get('Subject', ''))), 7: body}
    if cc := addresses(email, 'Cc'):
        fields[4] = cc
    if original := sent(tx, email.get('In-Reply-To')):
        fields[10] = original.content_id
    if flags:
        fields[11] = flags
    files, saved = [], {}
    for item in email.walk():
        if item is part or item.is_multipart() or item.get_content_type() == 'application/radiopost-message':
            continue
        if item.get_content_maintype() == 'text' and not (item.get_filename() or item.is_attachment()):
            continue
        files.append({1: normal_text(item.get_filename() or 'attachment'), 2: item.get_content_type(),
                      3: item.get_payload(decode=True) or b''})
    if files:
        fields[8] = files
        if len(Message(fields, cbor.encode(fields)).air()) > min(limit, attach):
            del fields[8]
            fields.update({11: flags | HELD, 12: []})
            for item in files:
                data = item[3]
                key = ref() if ref else digest(data + len(saved).to_bytes(4, 'big'))[:8]
                saved[key] = data
                info = {1: item[1], 2: item[2], 3: len(data), 4: key}
                if len(Message({}, data).air()) > limit:
                    info[5] = True
                fields[12].append(info)
    canonical = cbor.encode(fields)
    if len(canonical) > INFLATE_LIMIT:
        raise TooLarge
    return Message.decode(canonical), saved


def receive(tx, raw, envelope, targets, **auth):
    try:
        with mail.atomic(tx):
            return receive_mail(tx, raw, envelope, targets, **auth)
    except TooLarge:
        return LARGE


def receive_mail(tx, raw, envelope, targets, **auth):
    email = parse(raw)
    login = auth.get('login')
    targets = [address(a) for a in targets]
    envelope = lowercase(envelope)
    tx.meet(envelope.rpartition('@')[2])
    if login:
        for target in targets:
            tx.meet(target.rpartition('@')[2])
    for addr in targets:
        if rcpt(tx, envelope, addr, login) != OK:
            return DENY
    verdict = check(tx, email, len(raw), envelope, targets, **auth)
    if verdict != TAKEN:
        return verdict
    if login and tx.account(login):
        accounts.accepts(tx, login, dict(add=targets), sent=True)
    if not envelope and not login:
        if report := failed(tx, email):
            mail.deliver(tx, report.to[0], report, third=True)
        return TAKEN
    sender = addresses(email, 'From')[0]
    recipients, lists, copies = groups.expand(tx, sender, targets)
    local = {a: row for a in recipients if (row := tx.account(a))}
    if not local and not lists:
        return TAKEN
    previous = tx.room.one('select received from originals where hash=?', digest(raw))
    arrived = previous[0] if previous else tx.now
    limits = {a: json.loads(row['settings']).get('attach_bytes', MAX_AIR) for a, row in local.items()}
    if lists:
        limit = min(limits.values(), default=MAX_AIR)
        msg, saved = convert(tx, email, limit, arrived=arrived)
        if len(msg.air()) > MAX_AIR:
            raise TooLarge
        groups.record(tx, lists, msg)
    for addr in local:
        verified = relay.mime(tx, email, addr) if not login else None
        if not verified and not lists:
            msg, saved = convert(tx, email, limits[addr], arrived=arrived)
            if len(msg.air()) > MAX_AIR:
                raise TooLarge
        serial = mail.deliver(tx, addr, verified or msg, third=not verified,
                              mid=str(email.get('Message-ID', '')), original=raw, proven=bool(verified))
        if serial and not verified:
            for key, data in saved.items():
                tx.room.sql('insert into files values(?,?,?,?)', addr, serial, key, data)
    if copies:
        from .outbound import list_copy
        named = addresses(email, 'To') + addresses(email, 'Cc')
        for addr, group in copies.items():
            if addr not in named:
                mail.store_message(tx.room.db, msg, msg.air(), tx.now, third=True)
                mail.enqueue(tx, msg, addr, raw=list_copy(raw, email, group), email=True)
    return TAKEN
