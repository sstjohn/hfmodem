# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private LMTP delivery from the local MTA and an SMTP submission queue."""
from contextlib import contextmanager
import json
import logging
import os
import re
import smtplib
import socketserver
import threading

from hfmodem.core.paths import unix_address
from hfmodem.radiopost.message import open_air
from . import inbound, mail, outbound
from .common import BAD, DAY, MAX_EMAIL, address, domain


def handoff(tx, raw, sender, targets, submission):
    # These fields belong to the local MTA. It must strip inbound copies before adding them.
    headers, sep, body = raw.partition(b'\r\n\r\n')
    fields, keep = {}, []
    for line in re.split(br'\r\n(?![ \t])', headers):
        name, _, value = line.partition(b':')
        if name.lower() in (b'x-rp-dmarc', b'x-rp-dkim', b'x-rp-login'):
            if name.lower() in fields:
                return inbound.RETRY
            fields[name.lower()] = value.strip().decode('ascii')
        else:
            keep.append(line)
    login = fields.get(b'x-rp-login')
    if submission != bool(login):
        return inbound.RETRY
    dkim = fields.get(b'x-rp-dkim')
    return inbound.receive(tx, b'\r\n'.join(keep) + sep + body, sender, targets,
                           dmarc=fields.get(b'x-rp-dmarc'),
                           dkim=[domain(d) for d in dkim.split()] if dkim is not None else None,
                           login=address(login) if login else None)


class Delivery(socketserver.StreamRequestHandler):
    timeout = 60

    def reply(self, line):
        self.wfile.write(line.encode() + b'\r\n')

    def handle(self):
        self.reply('220 localhost RadioPost LMTP')
        sender, targets = None, []
        while line := self.rfile.readline(4096):
            if not line.endswith(b'\r\n'):
                return
            verb, _, arg = line[:-2].decode('ascii').partition(' ')
            try:
                match verb.upper():
                    case 'QUIT':
                        self.reply('221 done')
                        return
                    case 'LHLO' | 'RSET':
                        sender, targets = None, []
                        self.reply('250 localhost')
                    case 'NOOP':
                        self.reply('250 OK')
                    case 'RPPICKED':
                        user, mid = arg.split(' ', 1)
                        with self.server.office.transaction() as tx:
                            picked = tx.room.one('select 1 from mail where address=? and mid=? and picked is not null',
                                            address(user), mid)
                        self.reply('250 picked' if picked else '550 not picked')
                    case 'RPREAD':
                        user, mid = arg.split(' ', 1)
                        with self.server.office.transaction() as tx:
                            mark_read(tx, address(user), mid)
                        self.reply(inbound.TAKEN)
                    case 'MAIL':
                        sender, targets = None, []
                        value = re.fullmatch(r'FROM:\s*<([^>]*)>(?: .*)?', arg, re.I)[1]
                        sender = address(value) if value else ''
                        self.reply('250 2.1.0')
                    case 'RCPT' if sender is not None:
                        target = address(re.fullmatch(r'TO:\s*<([^>]+)>', arg, re.I)[1])
                        if not self.server.submission:
                            with self.server.office.transaction() as tx:
                                tx.meet(sender.rpartition('@')[2])
                                verdict = inbound.rcpt(tx, sender, target)
                            if verdict != inbound.OK:
                                self.reply(verdict)
                                continue
                        if len(targets) >= 1000:
                            self.reply('452 too many recipients')
                        else:
                            targets.append(target)
                            self.reply(inbound.OK)
                    case 'DATA' if targets:
                        self.reply('354 send mail')
                        raw = bytearray()
                        while True:
                            piece = self.rfile.readline(65537)
                            if not piece or len(piece) > 65536:
                                return
                            if piece == b'.\r\n':
                                break
                            if len(raw) <= MAX_EMAIL * 2:
                                raw += piece[1:] if piece.startswith(b'.') else piece
                        try:
                            verdict = self.accept(bytes(raw), sender, targets)
                        except Exception:
                            verdict = inbound.RETRY
                        for _ in targets:
                            self.reply(verdict)
                        sender, targets = None, []
                    case _:
                        self.reply('503 command out of sequence')
            except BAD:
                self.reply('501 invalid argument')

    def accept(self, raw, sender, targets):
        if len(raw) > MAX_EMAIL * 2:
            return inbound.LARGE
        with self.server.office.transaction() as tx:
            with mail.atomic(tx):
                result = handoff(tx, raw, sender, targets, self.server.submission)
                if result != inbound.TAKEN:
                    tx.sql('rollback to item')
                    tx.room.sql('rollback to item')
                return result


def mark_read(tx, user, mid):
    row = tx.account(user)
    if row and json.loads(row['settings']).get('radio_skips_read'):
        serials = [r[0] for r in tx.room.sql('select serial from mail where address=? and mid=?', user, mid)]
        mail.pickup(tx, user, serials)


class NotConnected(OSError):
    pass


def submit(port, sender, recipient, data):
    try:
        server = smtplib.SMTP('127.0.0.1', port, local_hostname='localhost', timeout=30)
    except OSError as error:
        raise NotConnected from error
    try:
        server.sendmail(sender, [recipient], data)
    finally:
        server.close()


def finish(tx, row, reason=None, door='smtp'):
    ident, target = row['id'], row['recipient']
    if not tx.room.sql('delete from outgoing where id=? and recipient=?', ident, target).rowcount:
        return
    state = 'refused' if reason else 'taken'
    tx.room.sql('update copy set state=?,changed=?,why=? where id=?', state, tx.now, reason or '', row['copy'])
    tx.room.sql("insert into attempt(copy,at,door,kind,outcome,detail) values(?,?,?,'office',?,?)",
                row['copy'], tx.now, door, state, reason or '')
    tx.dirty = True
    if not reason or row['raw']:
        return
    if tx.account(target) and tx.room.one("select net from copy where id=?", row['copy'])[0] == 'rp':
        return
    try:
        original = open_air(tx.room.one('select air from sent where id=?', ident)[0])
        sender = address(original.sender)
        if not tx.account(sender):
            raise ValueError('Unknown sender')
        copies = []
        if reason == 'Delivery expired after seven days.' and tx.room.one(
                "select 1 from sqlite_master where type='table' and name='carriers'"):
            copies = tx.room.sql("""select peer,datetime(at,'unixepoch') from carriers
                                 where id=? and host=? order by at""", ident, row['peer']).fetchall()
        offered = reason == 'Delivery expired after seven days.' and tx.room.one(
            "select 1 from sqlite_master where name='offered'") and tx.room.one(
            'select 1 from offered where id=? and host=?', ident, row['peer'])
        if copies or offered:
            reason = 'Delivery was not confirmed. The message may still arrive.\n' + '\n'.join(
                f'{peer} took a copy from this office on {at} UTC.' for peer, at in copies)
            if not copies:
                reason += 'No station reported taking a copy from this office.'
        report = inbound.bounce(tx, original, f'{target}: {reason[:512]}\n', confirmed=not (copies or offered))
        with mail.atomic(tx):
            mail.deliver(tx, sender, report, third=True)
    except BAD + (OSError,) as error:
        logging.error('RadioPost could not file a delivery notice (%s).', type(error).__name__)


def flush(office, port, deliver=submit):
    with office.transaction() as tx:
        rows = tx.room.sql("""select o.*,c.net from outgoing o join copy c on c.id=o.copy
            where retry between 0 and ? order by o.rowid limit 100""", tx.now).fetchall()
    for row in rows:
        ident, target = row['id'], row['recipient']
        try:
            with office.transaction() as tx:
                if not tx.room.sql('update outgoing set retry=? where id=? and recipient=? and retry between 0 and ?',
                              tx.now + 300, ident, target, tx.now).rowcount:
                    continue
                if tx.now >= row['queued'] + 7 * DAY:
                    finish(tx, row, 'Delivery expired after seven days.')
                    continue
                from .relay import reserve
                if not reserve(tx, ident, target, 'smtp', 60):
                    continue
                sender, raw = outbound.prepare(tx, row)
                # A lost final reply is tried again. The Message-ID stays the same.
                tx.room.sql("update copy set state='unconfirmed',changed=? where id=?", tx.now, row['copy'])
            deliver(port, sender, target, raw)
        except BAD + (OSError,) as error:
            if isinstance(error, smtplib.SMTPRecipientsRefused):
                code, reason = error.recipients[target]
            elif isinstance(error, smtplib.SMTPResponseException):
                code, reason = error.smtp_code, error.smtp_error
            elif isinstance(error, (NotConnected, ConnectionRefusedError)):
                code, reason = 451, b''
            elif isinstance(error, OSError):
                continue
            else:
                code, reason = 554, b'Message cannot be converted to email.'
        else:
            code, reason = 250, b''
        with office.transaction() as tx:
            if 400 <= code < 500:
                if tx.room.sql('update outgoing set retry=? where copy=? and retry>=0',
                               tx.now + 300, row['copy']).rowcount:
                    tx.room.sql("update copy set state='waiting',changed=? where id=?", tx.now, row['copy'])
                continue
            finish(tx, row, f'{code} {reason.decode(errors="replace")}' if code >= 500 else None)


def worker(office, port, stop):
    while not stop.is_set():
        try:
            flush(office, port)
        except Exception:
            print('RadioPost could not process the outgoing queue.')
        stop.wait(15)


@contextmanager
def listener(office, submission=False):
    path = office.root / ('submit.sock' if submission else 'lmtp.sock')
    if path.is_socket():
        path.unlink()
    with unix_address(path) as name, socketserver.ThreadingUnixStreamServer(name, Delivery) as server:
        server.office, server.submission = office, submission
        os.chmod(path, 0o600)
        incoming = threading.Thread(target=server.serve_forever, daemon=True)
        incoming.start()
        try:
            yield
        finally:
            server.shutdown()
            path.unlink(missing_ok=True)


@contextmanager
def bridge(office, port):
    if port is None:
        yield
        return
    if not 1 <= port <= 65535:
        raise ValueError('Give an SMTP port from 1 to 65535.')
    stop = threading.Event()
    with listener(office), listener(office, submission=True):
        outgoing = threading.Thread(target=worker, args=(office, port, stop), daemon=True)
        outgoing.start()
        try:
            yield
        finally:
            stop.set()
            outgoing.join(32)
