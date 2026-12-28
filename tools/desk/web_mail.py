# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Winlink mail on the station page: the same inbox, drafts, outbox and calls as the terminal's.

Everything here is read from and written to the station's own files by the terminal's own
functions. A page keeps nothing. A call is the console command `hfmodem wl mail` would run,
started by the station's one page command (`web_run`), and only by a POST that names a gateway.
"""
from __future__ import annotations

import base64
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import threading
from urllib.parse import parse_qs, quote, urlsplit

from consolelib import drafts, mail, odds, onboarding, outcomes, planner, roster, station
from consolelib.modes import resolve
from hfmodem.core import claim, config
from hfmodem.winlink.lzhuf import MAX_MESSAGE, compress
from hfmodem.winlink.message import Message, MessageError

PREFIX = '/mail'
#: Attachments travel as base64 in JSON.
MOST = MAX_MESSAGE * 3 // 2
SENT_SHOWN = 200
#: What Winlink takes in one message unless its owner has changed it.
USUAL_LIMIT = 120_000
PLAN_S = 90


class Refusal(ValueError):
    """A request that does not fit what the station holds now."""


class WebMail:
    def __init__(self, service):
        self.service = service
        self._lock = threading.Lock()
        self._read, self._calls = {}, {}
        self._places = None

    # What there is

    def inbox(self, everywhere=False):
        """The received mail. The first look, and one asked for, search every folder; the others are quick."""
        with self._lock:
            found = set(mail.inbox_directories(everywhere=everywhere or self._places is None))
            self._places = found | (self._places or set())
            return mail.inbox_messages(sorted(self._places), known=self._read)

    def box(self, everywhere=False):
        seen = mail.read_state()
        inbox = [dict(_row(message), unread=mid not in seen, files=len(message.attachments))
                 for mid, (message, _) in self.inbox(everywhere).items()]
        inbox.sort(key=lambda row: (row['date'], row['mid']), reverse=True)
        paths = mail.queued()
        with self._lock:
            calls = mail.carried(paths, known=self._calls)
        return dict(inbox=inbox, drafts=[_draft(row) for row in drafts.listing()],
                    queue=[dict(_file(path), **_standing(calls.get(path.stem, []))) for path in reversed(paths)],
                    older=[_file(path) for path in mail.left_behind()],
                    sent=[_file(path) for path in self.sent()[:SENT_SHOWN]], held=self.held(), busy=self.busy())

    def busy(self):
        """What has the radio now, other than a call a page started."""
        if self.service.web.chat is not None:
            return 'A chat is running. A mail call can start when the chat has ended.'
        holder = None if self.service.run.running() else claim.current_holder()
        if holder is None or holder.pid == os.getpid():
            return None
        return (f'The radio is in use by {holder.operation} (pid {holder.pid}). '
                'A mail call can start when it has let go.')

    @staticmethod
    def sent():
        return sorted((mail.outbox_directory() / 'sent').glob('*.b2f'), key=lambda p: p.stat().st_mtime, reverse=True)

    @staticmethod
    def held():
        """Mail kept here for other stations: how much and for whom, as the terminal tells it."""
        store = mail.held_store()
        if store is None:
            return None
        with closing(store):
            store.tidy()
            return dict(status=store.status_line(), rows=[
                {**{key: mail.printable(str(row[key])) for key in ('mid', 'recipient', 'sender', 'subject', 'state')},
                 'size': row['csize']} for row in store.listing()])

    def message(self, box, mid):
        if box == 'inbox':
            found = self.inbox().get(mid)
            message = found and found[0]
        else:
            kept = {'queue': mail.queued, 'sent': self.sent, 'older': mail.left_behind}.get(box)
            path = next((p for p in kept() if p.stem == mid), None) if kept else None
            message = path and Message.parse(path.read_bytes())
        if not message:
            raise LookupError(f'No message {mid} there now.')
        return message

    # Writing

    def save(self, sent):
        fields = {key: _text(sent.get(key, '')) for key in drafts.TEXT}
        files = [each if isinstance(each, str) else drafts.attached(_text(each['name']), each['data'])
                 for each in sent.get('files', [])]
        return self._saved(drafts.save(fields, files, sent.get('id'), sent.get('rev', 0), _text(sent.get('by', ''))))

    @staticmethod
    def _saved(draft):
        """The draft as a page shows it, with what it will cost to send."""
        files, fields = drafts.attachments(draft), {key: draft[key] for key in drafts.TEXT}
        message = mail.written(dict(fields, to=mail.addresses(draft['to']) or ['N0CALL'],
                                    cc=mail.addresses(draft['cc']), subject=' '.join(draft['subject'].split())),
                               files, call='N0CALL')
        data = message.render()
        return dict(_draft(draft), body=draft['body'], size=len(data), csize=len(compress(data)), limit=USUAL_LIMIT,
                    lost=mail.lost(*fields.values(), *(file.name for file in files))[:40])

    def respond(self, mid, forward):
        message = self.message('inbox', mid)
        fields = mail.response(message, forward=forward)
        kept = [drafts.attached(_name(each), _base64(each.data)) for each in message.attachments] if forward else []
        return self._saved(drafts.save(dict(fields, to=', '.join(fields['to']), cc=''), kept))

    @staticmethod
    def queue(name, rev):
        with drafts.finishing(name, rev) as draft:
            fields = mail.envelope(*(draft[key] for key in drafts.TEXT))
            if not fields['to'] or not fields['subject'].strip():
                raise ValueError('A message needs somebody in To, and a subject.')
            message = mail.written(fields, drafts.attachments(draft), mid=name)
            # The draft names its message. One that was queued before the draft could be removed is
            # not queued twice, and one changed since is another message.
            path = mail.outbox_directory() / f'{name}.b2f'
            before = next((p for p in (path, path.parent / 'sent' / path.name) if p.exists()), None)
            if before is None:
                mail.queue(message)
            elif _said(Message.parse(before.read_bytes())) != _said(message):
                message = mail.written(fields, drafts.attachments(draft))
                mail.queue(message)
        return dict(mid=message.mid)

    def take_back(self, mid):
        """A waiting message that no gateway has been offered becomes a draft again."""
        path = next((p for p in mail.queued() if p.stem == mid), None)
        if path is None:
            raise LookupError(f'{mid} is not waiting any more.')
        if self.service.run.running() or self.busy():
            raise Refusal('The radio is in use, and this message may be going out. Try again when the call has ended.')
        if any(row['fate'] != 'refused' for row in mail.carried([path]).get(mid, ())):
            raise Refusal('A gateway may have this message already, so it stays as it is.')
        with mail._mail_lock(path.with_suffix('.lock')):
            message = Message.parse(path.read_bytes())
            draft = drafts.save(dict(to=_names(message, 'To'), cc=_names(message, 'Cc'),
                                     subject=message.subject, body=mail.body_text(message)),
                                [drafts.attached(_name(each), _base64(each.data)) for each in message.attachments])
            path.unlink()
        return self._saved(draft)

    # Calling

    def setup(self):
        cfg = self._config()
        return dict(mycall=cfg.station.mycall, transmit=cfg.station.transmit, receive_only=onboarding.RECEIVE_ONLY,
                    modes=[dict(id=mode, name=name, password=not _password())
                           for name, mode in onboarding.MAIL_MODEMS],
                    unconfirmed=mail.UNCONFIRMED.format('This button') + '.')

    def _config(self):
        return config.load(Path(self.service.station_file))

    def stations(self, mode, band=None):
        """The gateways a terminal would offer for this mode and band now, the likeliest first."""
        if mode not in dict(map(reversed, onboarding.MAIL_MODEMS)):
            raise ValueError(f'No mail mode {mode!r}.')
        now, cfg, profile = datetime.now(timezone.utc), self._config(), resolve(mode)
        every = roster.peers(profile)
        peers = onboarding.eligible(every, cfg, mode)
        bands = sorted({peer['band_m'] for peer in peers}, reverse=True)
        steps = [dict(peer=peer, do='call', mode=mode, call=peer['call'].upper(), band_m=peer['band_m'],
                      hours=peer.get('hours') or '') for peer in peers if band in (None, peer['band_m'])]
        known = planner.evidence(outcomes.read())
        planner.score(dict(steps=[]), steps, known, now)
        called = {odds.station_of(past.call) for past in known.outcomes}
        steps.sort(key=planner.turn)
        compiled = roster.compiled_utc(profile)
        age = (now - planner.parse(compiled)).days if compiled else None
        return dict(bands=bands, listed=len(every), age=age,
                    stations=[dict(id=step['peer']['id'], call=step['peer']['call'], band_m=step['band_m'],
                                   dial_hz=step['peer']['dial_hz'], qth=step['peer'].get('qth') or '',
                                   chance=planner.in_ten(step['chance']), why=step['why'],
                                   called=odds.station_of(step['call']) in called) for step in steps])

    def _asked(self, sent):
        """The call a page described: its peer, its words and what it does, all as the terminal has them."""
        mode, send = sent.get('mode'), sent.get('send') or None
        if mode not in dict(map(reversed, onboarding.MAIL_MODEMS)):
            raise ValueError('Choose a mail mode.')
        cfg = self._config()
        peer = next((p for p in roster.peers(resolve(mode)) if p['id'] == sent.get('peer')), None)
        if peer is None:
            raise ValueError('Choose a gateway from the list.')
        if send and send != mail.OUTBOX:
            path = next((p for p in mail.queued() if p.stem == send), None)
            if path is None:
                raise Refusal('That message is not waiting any more.')
            send = path
        slow = station.vox_warning(mode, cfg)
        return (mode, peer, onboarding.call_words(mode, peer, send),
                [*([slow] if slow else []), *onboarding.call_plan(cfg, mode, peer, send)])

    def plan(self, sent):
        """What the terminal shows before this call. Nothing is opened and nothing is sent."""
        _, _, words, said = self._asked(sent)
        try:
            ran = subprocess.run([*self.service.run.command, *words, '--dry-run'], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=PLAN_S,
                                 env=dict(os.environ, HFMODEM_STATION=self.service.station_file))
        except subprocess.TimeoutExpired:
            raise Refusal(f'The plan was not ready in {PLAN_S} s.') from None
        return dict(said=said, ready=ran.returncode == 0,
                    detail=mail.printable(ran.stdout.decode('utf-8', 'replace').replace('\r\n', '\n')))

    def call(self, sent):
        mode, peer, words, _ = self._asked(sent)
        if not self._config().station.transmit:
            raise Refusal(onboarding.RECEIVE_ONLY)
        password = _text(sent.get('password') or '')
        if not password and not _password():
            raise Refusal('A Winlink password is needed.')
        why = self.service.run.start([*words, '--execute'], f'{mode.upper()} mail call to {peer["call"]}',
                                     env={config.PASSWORD_ENV: password, config.PASSWORD_TYPED_ENV: '1'} if password else None,
                                     kind='mail', mode=mode, peer=peer['id'], call=peer['call'], send=sent.get('send'))
        if why is not None:
            raise Refusal(f'Not started: {why}.')
        return {}

    def refresh(self, sent):
        """Bring one mode's station list up to date, as `console peers refresh` does."""
        if (mode := sent.get('mode')) not in dict(map(reversed, onboarding.MAIL_MODEMS)):
            raise ValueError('Choose a mail mode.')
        if (why := self.service.run.start(['peers', 'refresh', mode], f'{mode.upper()} station list update',
                                          kind='peers', mode=mode)) is not None:
            raise Refusal(f'Not started: {why}.')

    # The wire

    def handle(self, request):
        url = urlsplit(request.path)
        path, asked = url.path.removeprefix(PREFIX), {k: v[0] for k, v in parse_qs(url.query).items()}
        if not self.service.web.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        try:
            if request.command == 'GET':
                return self._get(request, path, asked)
            if request.command != 'POST' or path not in self.POSTS:
                return request.reply(404, {'error': 'not found'})
            if (sent := self.service.web.body(request, MOST)) is None:
                return
            answer = self.POSTS[path](self, sent)
            request.reply(200, answer or {})
        except drafts.Changed as error:
            request.reply(409, {'error': str(error)})
        except Refusal as error:
            request.reply(409, {'error': str(error)})
        except LookupError as error:
            request.reply(404, {'error': str(error)})
        except MessageError as error:
            request.reply(400, {'error': str(error)})

    def _get(self, request, path, asked):
        if path == '/setup':
            return request.reply(200, self.setup())
        if path == '/box':
            return request.reply(200, self.box('all' in asked))
        if path == '/message':
            return request.reply(200, _whole(self.message(asked.get('box'), asked.get('mid'))))
        if path == '/draft':
            return request.reply(200, self._saved(drafts.find(asked.get('id', ''))))
        if path == '/stations':
            return request.reply(200, self.stations(asked.get('mode'), int(asked['band']) if 'band' in asked else None))
        if path == '/file':
            files = self.message(asked.get('box'), asked.get('mid')).attachments
            number = int(asked.get('n', -1))
            if not 0 <= number < len(files):
                raise LookupError('No such attachment.')
            return _download(request, files[number])
        request.reply(404, {'error': 'not found'})

    POSTS = {
        '/read': lambda self, sent: mail.mark_read(self.message('inbox', sent.get('mid')).mid),
        '/save': lambda self, sent: self.save(sent),
        '/discard': lambda self, sent: drafts.delete(_text(sent.get('id')), sent.get('rev')),
        '/respond': lambda self, sent: self.respond(sent.get('mid'), sent.get('forward') is True),
        '/queue': lambda self, sent: self.queue(_text(sent.get('id')), sent.get('rev')),
        '/back': lambda self, sent: self.take_back(sent.get('mid')),
        '/plan': lambda self, sent: self.plan(sent),
        '/call': lambda self, sent: self.call(sent),
        '/refresh': lambda self, sent: self.refresh(sent),
    }


def _text(value):
    if not isinstance(value, str):
        raise ValueError('expected text')
    return value


def _base64(data):
    return base64.b64encode(data).decode()


def _name(attachment):
    try:
        return mail.attachment_name(attachment)
    except ValueError:
        return 'attachment'


def _password():
    """Whether a call finds a password on the station."""
    return bool(os.environ.get(config.PASSWORD_ENV) or config.password_file())


def _standing(calls):
    """How a waiting message stands: its last call, and whether it may be changed, which one that may have arrived may not."""
    return dict(last=calls[-1] if calls else None, free=all(row['fate'] == 'refused' for row in calls))


def _said(message):
    return ([message.get_all(name) for name in ('To', 'Cc', 'Subject')], message.body,
            [(each.name.encode('latin-1', 'replace'), each.data) for each in message.attachments])


def _names(message, header):
    return ', '.join(name.removeprefix('SMTP:') for name in message.get_all(header))


def _row(message):
    say = mail.printable
    return dict(mid=message.mid, sender=say(message.sender.removeprefix('SMTP:')), subject=say(message.subject),
                to=say(_names(message, 'To')), cc=say(_names(message, 'Cc')), date=say(message.get('Date') or ''))


def _file(path):
    try:
        message = Message.parse(path.read_bytes())
    except (OSError, ValueError) as error:
        return dict(mid=path.stem, sender='', to='', cc='', date='', size=0, files=0,
                    subject=f'This file cannot be read: {error}', broken=True)
    return dict(_row(message), mid=path.stem, size=path.stat().st_size, files=len(message.attachments))


def _whole(message):
    return dict(_row(message), body=mail.printable(mail.body_text(message)),
                files=[dict(name=mail.printable(_name(each)), size=len(each.data)) for each in message.attachments])


def _draft(draft):
    files = [dict(key=row['key'], name=mail.printable(row['name']), size=len(row['data']) * 3 // 4 - row['data'].count('='))
             for row in draft['attachments']]
    return dict({key: draft[key] for key in ('id', 'rev', 'saved', 'to', 'cc', 'subject')}, files=files)


def _download(request, attachment):
    """An attachment as a file to save, never as a page to show."""
    request.send_response(200)
    request.send_header('Content-Type', 'application/octet-stream')
    request.send_header('Content-Disposition', f"attachment; filename*=UTF-8''{quote(_name(attachment), safe='')}")
    request.send_header('Content-Security-Policy', "default-src 'none'; sandbox")
    request.send_header('Cache-Control', 'no-store')
    request.send_header('Content-Length', str(len(attachment.data)))
    request.end_headers()
    request.wfile.write(attachment.data)
