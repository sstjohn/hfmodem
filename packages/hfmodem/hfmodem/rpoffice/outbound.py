# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-6 Internet mail and form text."""
from datetime import datetime, timezone
from email import policy
from email.message import EmailMessage
from email.utils import formataddr, format_datetime
import json
import re

from hfmodem.core import cbor
from hfmodem.radiopost.message import display_body, id_text, open_air
from .forms import fills
from .common import BAD, address, decode

FOOTER = ('-- \nSent by amateur radio through RadioPost. Please reply in plain text, under 20 kB.\n'
          'Amateur radio carries no business content.\n')


def utc(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc)


def zoom(distance):
    return next(z for threshold, z in ((100000, 6), (10000, 9), (1000, 12), (100, 15), (0, 17))
                if (distance or 0) >= threshold)


def position(coords, label, maps):
    lat, lon, *extra = coords
    radius = extra[0] if extra else 0
    x = min(lon + 1800000000, 3599999999)
    y = min(lat + 900000000, 1799999999)
    grid = (chr(65 + x // 200000000) + chr(65 + y // 100000000)
            + str(x // 20000000 % 10) + str(y // 10000000 % 10)
            + chr(97 + x % 20000000 * 24 // 20000000) + chr(97 + y % 10000000 * 24 // 10000000))
    a, b = (f'{v / 1e7:.7f}'.rstrip('0').removesuffix('.') for v in (lat, lon))
    a, b = (v if '.' in v else v + '.0' for v in (a, b))
    maps.append(f'{label}: https://www.openstreetmap.org/?mlat={a}&mlon={b}#map={zoom(radius)}/{a}/{b} '
                + f'geo:{a},{b}' + (f';u={radius}' if radius else ''))
    shown = f'{a}, {b} ({grid})'
    if radius >= 1000:
        shown += f' ±{(radius + 50) // 100 / 10:g} km'
    elif radius:
        shown += f' ±{radius} m'
    return shown


def show(f, value, label, maps):
    kind = f[3]
    if kind in (2, 3, 8):
        return utc(value * (86400 if kind == 2 else 60)).strftime(
            {2: '%Y-%m-%d', 3: '%H:%M UTC', 8: '%Y-%m-%d %H:%M UTC'}[kind])
    if kind == 4:
        digits = f'{abs(value):0{f.get(8, 0) + 1}d}'
        if scale := f.get(8):
            digits = digits[:-scale] + '.' + digits[-scale:]
        return ('-' if value < 0 else '') + digits + (' ' + f[9] if 9 in f else '')
    if kind == 5:
        return f[5][value]
    if kind == 6:
        return 'Yes' if value else 'No'
    if kind == 7:
        return position(value, label, maps)
    if kind == 9:
        return ', '.join(v for i, v in enumerate(f[5]) if value & 1 << i)
    if kind == 10:
        lines = [' | '.join(c[2] for c in f[10])]
        for i, row in enumerate(value, 1):
            lines.append(' | '.join(show(c, row[c[1]], f'{label}, row {i}, {c[2]}', maps)
                                    if c[1] in row else '' for c in f[10]).rstrip())
        return '\n'.join(lines)
    return value


def body(tx, msg):
    if not msg.form:
        return msg.body
    row = tx.one('select data from forms where id=?', msg.form[1].hex())
    if not row:
        return display_body(msg)
    template = cbor.decode_canonical(row[0])
    if not fills(template[2], msg.form[2]):
        return display_body(msg)
    values = dict(msg.form[2])
    lines, maps, heading = [template[1], ''], [], None
    bound = {1: msg.subject, 2: msg.date // 86400, 3: msg.date // 60 % 1440}
    try:
        for f in template[2]:
            if f[3] == 11:
                heading = f[2]
                continue
            value = bound[f[6]] if 6 in f else values.pop(f[1], None)
            if value is None or value == '':
                if f.get(4):
                    return display_body(msg)
                continue
            if heading:
                if len(lines) > 2:
                    lines.append('')
                lines.append(heading)
                heading = None
            prefix = ':\n' if f[3] in (1, 10) else ': '
            lines.append(f[2] + prefix + show(f, value, f[2], maps))
    except BAD + (OSError,):
        return display_body(msg)
    if values:
        return display_body(msg)
    if maps:
        lines.extend(['', 'Maps:', *maps])
    return '\n'.join(lines) + '\n' + ('\n' + msg.body if msg.body else '')


def make(tx, air, proof, *, part=False):
    msg = open_air(air)
    sender = address(msg.sender)
    row = tx.account(sender)
    email = EmailMessage(policy=policy.SMTP)
    email['From'] = formataddr((row['name'] if row else '', sender))
    for header, values in [('To', msg.to), ('Cc', msg.cc)]:
        if values:
            email[header] = ', '.join(address(v) for v in values)
    email['Date'] = format_datetime(utc(msg.date))
    email['Subject'] = ' '.join(msg.subject.splitlines())
    email['Message-ID'] = f'<{msg.id}@{sender.split("@")[1]}>'
    if msg.reply_to:
        parent = id_text(msg.reply_to)
        row = tx.room.one('select mid from mail where id=? and address=? and mid!=""', parent, sender)
        row = row or tx.room.one('select mid from sent where id=?', parent)
        if row and re.fullmatch(r'<[^<>\s]+>', row[0]):
            email['In-Reply-To'] = email['References'] = row[0]
    if proof:
        operator = cbor.decode_canonical(decode(proof['statement']))[2]
        path = ' via '.join([operator, *proof['path']])
        email['Radio-Path'] = f'{path}; at={utc(proof["started"]):%Y-%m-%dT%H:%M:%SZ}; session={proof["session"]}'
    if msg.priority in (1, 2):
        email['Importance'] = 'high'
    plain = body(tx, msg).rstrip('\n') + '\n' + FOOTER
    ascii_text = plain.isascii() and all(len(line) <= 998 for line in plain.splitlines())
    email.set_content(plain, charset='utf-8', cte='7bit' if ascii_text else 'quoted-printable')
    for f in msg.files or []:
        mime = f[2] if re.fullmatch(r'[\w+.-]+/[\w+.-]+', f[2]) else 'application/octet-stream'
        main, sub = mime.split('/')
        email.add_attachment(f[3], maintype=main, subtype=sub, filename=' '.join(f[1].splitlines()))
    if part and proof:
        data = {1: air, 2: decode(proof['credential']), 3: decode(proof['statement']),
                4: decode(proof['signature']), 5: proof['started']}
        email.add_attachment(cbor.encode(data), maintype='application', subtype='radiopost-message')
    return email.as_bytes()


def list_copy(raw, email, group):
    addr, name = group['address'], group['name']
    sender = email['From'].addresses[0]
    headers = EmailMessage(policy=policy.SMTP)
    headers['From'] = formataddr((f'{sender.display_name or sender.addr_spec} via {name or addr}', addr))
    if 'Reply-To' not in email:
        headers['Reply-To'] = sender.addr_spec
    headers['List-Id'] = (name + ' ' if name else '') + '<' + addr.replace('@', '.') + '>'
    old, _, content = raw.partition(b'\r\n\r\n')
    keep = [line for line in re.split(br'\r\n(?![ \t])', old)
            if line.partition(b':')[0].lower() not in (b'from', b'list-id', b'sender', b'return-path', b'dkim-signature')]
    return headers.as_bytes()[:-2] + b'\r\n'.join(keep) + b'\r\n\r\n' + content


def prepare(tx, row):
    if row['raw']:
        return 'postmaster@' + tx.domain, row['raw']
    sent = tx.room.one('select air,proof from sent where id=?', row['id'])
    msg = open_air(sent['air'])
    peer = row['recipient'].rpartition('@')[2]
    part = (row['net'] == 'rp' and peer != tx.domain and peer in tx.trust().keys
            and msg.addressed_to(row['recipient']))
    return msg.sender, make(tx, sent['air'], json.loads(sent['proof']), part=part)
