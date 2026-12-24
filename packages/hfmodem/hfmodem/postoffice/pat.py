# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pat as the gateway's B2F client to BPQMail through LinBPQ's telnet port.

Each mailbox has a private Pat home under the gateway state. Submitted mail
goes into Pat's outbox as a Winlink message whose MID is the gateway mail ID;
``pat connect postoffice`` runs one B2F exchange, in which BPQMail takes the
outbox and hands over the mailbox's waiting mail, and Pat files what it sent
under ``sent``. ``post_office`` is ``host:port/CALL``: LinBPQ's telnet port
and the BPQMail BBS callsign. Pat's telnet login answers prompts beginning ``Callsign`` and
``Password``, so the LinBPQ telnet port sets ``LOGINPROMPT=Callsign :`` and
``PASSWORDPROMPT=Password :``, with ``USER=CALL,password,CALL,BBS`` for each
mailbox. That password is local to this host and never crosses the air.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

from ..winlink.message import Message, MessageError, compose
from ..winlink.store import remove_abandoned, write_durably
from .gateway import GatewayError

FOLDERS = ('in', 'out', 'sent', 'archive')


class PatBackend:
    def __init__(self, pat, root, post_office, mailboxes, *, timeout=120):
        self.pat, self.root = tuple(pat), Path(root)
        self.post_office, self.mailboxes, self.timeout = post_office, mailboxes, timeout

    def home(self, call):
        home = self.root / call
        password = self.mailboxes[call].password
        aliases = {} if password is None else {
            'postoffice': f'telnet://{call}:{quote(password, safe="")}@{self.post_office}'}
        text = json.dumps(dict(
            mycall=call, version_reporting_disabled=True, auto_download_size_limit=-1,
            listen=[], schedule={}, hamlib_rigs={}, connect_aliases=aliases,
            gpsd=dict(enable_http=False, allow_forms=False, update_locator=False)))
        config = home / 'config.json'
        try:
            if config.read_text() == text:
                return home
        except FileNotFoundError:
            for directory in ('config', 'data', 'state/pat', 'cache', 'forms', 'prehooks',
                              *(f'mbox/{call}/{folder}' for folder in FOLDERS)):
                (home / directory).mkdir(mode=0o700, parents=True, exist_ok=True)
            # The Post Office is not the Winlink system; skip Pat's account check.
            (home / f'state/pat/.account-confirmed_{call}.json').write_text(
                json.dumps(datetime.now(timezone.utc).isoformat()))
        config.touch(mode=0o600)
        config.write_text(text)
        return home

    def _folder(self, call, folder):
        return self.home(call) / 'mbox' / call / folder

    @staticmethod
    def _summary(message, path):
        return {'mail_id': message.mid or path.stem, 'from': message.sender, 'to': message.recipients,
                'subject': message.subject, 'date': message.get('Date'), 'bytes': len(message.body),
                'body': message.body.decode('latin-1').replace('\r\n', '\n')}

    def inbox(self, call):
        messages = []
        for path in self._folder(call, 'in').glob('*.b2f'):
            try:
                messages.append(self._summary(Message.parse(path.read_bytes()), path))
            except (MessageError, OSError):
                continue
        return sorted(messages, key=lambda m: (m['date'], m['mail_id']), reverse=True)

    def message(self, call, mail_id):
        path = self._folder(call, 'in') / f'{mail_id}.b2f'
        try:
            return self._summary(Message.parse(path.read_bytes()), path)
        except (FileNotFoundError, MessageError):
            return None

    def post(self, call, record):
        name = f'{record["mail_id"]}.b2f'
        outbox = self._folder(call, 'out')
        if (outbox / name).exists() or (self._folder(call, 'sent') / name).exists():
            return
        message = compose(call, record['to'], record['subject'], record['body'], mid=record['mail_id'],
                          date=datetime.fromtimestamp(record['accepted_at'], timezone.utc))
        remove_abandoned(outbox)
        write_durably(outbox / name, message.render())

    def posted(self, call, mail_id):
        return (self._folder(call, 'sent') / f'{mail_id}.b2f').exists()

    def exchange(self, call):
        if self.mailboxes[call].password is None:
            raise GatewayError('unavailable', 'No Post Office login configured for this mailbox.')
        home = self.home(call)
        env = {key: value for key, value in os.environ.items() if not key.startswith('PAT_')}
        env.update({f'XDG_{key}_HOME': str(home / directory) for key, directory in
                    (('CONFIG', 'config'), ('DATA', 'data'), ('STATE', 'state'), ('CACHE', 'cache'))})
        command = [*self.pat, '--config', str(home / 'config.json'), '--mbox', str(home / 'mbox'),
                   '--forms', str(home / 'forms'), '--prehooks', str(home / 'prehooks'),
                   '--event-log', str(home / 'events.json'), '--log', str(home / 'pat.log'),
                   'connect', 'postoffice']
        with (home / 'exchange.log').open('a') as log:
            try:
                result = subprocess.run(command, cwd=home, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                raise GatewayError('unavailable', 'Post Office exchange timed out.') from None
            except OSError:
                raise GatewayError('unavailable', 'Pat is not installed for the Post Office.') from None
        if result.returncode:
            raise GatewayError('unavailable', 'Post Office exchange failed.')
