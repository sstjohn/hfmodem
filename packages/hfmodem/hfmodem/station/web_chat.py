# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The running chat, served to browsers by the station console.

The chat is its own process with its own terminal. This follows it through
`chat_port`, keeps what it said, and answers every browser from here, so a slow
or absent browser costs the chat nothing. The page is given its key by the
loopback page itself; an address on the home network asks for it.
"""
from __future__ import annotations

from collections import deque, namedtuple
import hmac
from itertools import islice
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

from hfmodem.core import claim, down
from . import chat_port, ending

PREFIX = '/messages'
#: What the calling channels of each mode that has them are named after.
CHANNEL = {'vara': 'vchat', 'pactor': 'pchat', 'js8': 'js8'}
KEPT = 2000
BATCH = 200
STREAMS = 8
#: How long a STOP waits to hear that the chat took it.
STOP_S = 2
SESSION = re.compile(r'[\w-]+')
#: A message of nothing but <TAG>s and <TAG>fields</TAG> is the two programs talking, not the two operators.
TAGS = re.compile(r'(?:\s*(?:<(\w+)>[^<]*</\1>|<[^<>]*>))+\s*')

DOOR = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Station console</title><style>body{font:16px system-ui;margin:2em}input{font:inherit;width:100%;max-width:24em}</style>
<h1>Station console</h1><form><label>Key <input name="key" autocomplete="off"></label> <button>Open</button></form>
<p id="why">The Chat page on the station computer has a link with the key in it.</p><script>
const enter = key => fetch('login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({key})})
  .then(r => { if (r.ok) location.replace('./'); else document.getElementById('why').textContent = 'That key is not right.'; });
document.forms[0].onsubmit = e => { e.preventDefault(); enter(e.target.key.value.trim()); };
const key = new URLSearchParams(location.hash.slice(1)).get('key');
if (key) enter(key);
</script>'''


def key():
    """The console's key, kept from one start to the next so an open page stays open."""
    path = claim.state_dir() / 'web.key'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='ascii') as stream:
            stream.write(secrets.token_urlsafe(24))
    except FileExistsError:
        pass
    found = path.read_text(encoding='ascii').strip()
    if len(found) < 32:
        raise ValueError(f'{path} holds no key; remove it and start again')
    return found


#: Whether a STOP took effect, what to tell the operator, and the claim the radio was held under for the chat.
Stopped = namedtuple('Stopped', 'done detail held')


def ours(chat, held):
    """Whether this very claim is the announced chat's: its console's, or one it took itself."""
    return [held.pid, held.started, held.nonce] == chat['claim'] or (
        (held.pid, held.started) == (chat['pid'], chat['started']))


class WebChat:
    def __init__(self, service, *, command=None, sessions=None, bands=None):
        self.service, self.command = service, command
        self.bands = bands or {}
        self.sessions = Path(sessions) if sessions is not None else None
        self.key = key()
        self.epoch = uuid.uuid4().hex[:12]
        self.seq = 0
        self.chat = self.state = None
        #: The status line, sent to a page whenever it changes and never kept.
        self.air = None
        #: What the history has already dropped, reduced to what is so: a page replays this first.
        self._before = {}
        self._log = deque(maxlen=KEPT)
        self._changed = threading.Condition()
        self._socket = None
        self._sending = threading.Lock()
        self._starting = threading.Lock()
        self._child = None
        self._stopping = threading.Lock()
        self.down = [sys.executable, '-m', 'hfmodem', 'down', '--prove-only', service.station_file]
        self._streams = threading.BoundedSemaphore(STREAMS)
        self._past = {}
        threading.Thread(target=self._follow, name='web-chat', daemon=True).start()

    # -- the chat's side --------------------------------------------------------

    def _publish(self, record):
        with self._changed:
            self.seq += 1
            if len(self._log) == KEPT:
                self._drop(self._log[0][1])
            self._log.append((self.seq, record))
            self._changed.notify_all()

    def _drop(self, record):
        kind = record['kind']
        if kind in ('starting', 'chat', 'gone'):
            self._before = {'chat': record}
        elif kind in ('state', 'link', 'stopped'):
            self._before.pop(kind, None)
            self._before[kind] = record
        elif kind == 'game':
            self._before[f'game {record["id"]}'] = record

    def _follow(self):
        token, seen = None, 0
        while not self.service.closing.wait(1):
            self._watch_child()
            try:
                found = json.loads(chat_port.announcement().read_text(encoding='utf-8'))
                if found['token'] != token:
                    token, seen = found['token'], 0
                with socket.create_connection(('127.0.0.1', found['port']), timeout=2) as connection:
                    connection.sendall(json.dumps({'token': token, 'after': seen}).encode() + b'\n')
                    for record in self._records(connection):
                        if record['kind'] == 'hello':
                            self.chat, self._socket = found, connection
                            self._publish(dict(kind='chat', mycall=found['mycall'], session=Path(found['session']).name,
                                               contact=record['contact'], stops=record['stops']))
                            if record['state'] is not None:
                                self.state = record['state']
                                self._publish(dict(record['state'], kind='state'))
                            continue
                        if record['kind'] == 'air':
                            with self._changed:
                                self.air = record
                                self._changed.notify_all()
                            continue
                        seen = record.pop('seq')
                        if record['kind'] == 'state':
                            self.state = record
                        self._publish(record)
            except (OSError, ValueError, KeyError, TypeError):
                pass
            finally:
                if self._socket is not None:
                    with self._sending:
                        self._socket = self.chat = self.state = self.air = None
                    self._publish(dict(kind='gone'))

    def _records(self, connection):
        held = b''
        while not self.service.closing.is_set():
            try:
                if not (block := connection.recv(65536)):
                    return
            except TimeoutError:
                continue
            *lines, held = (held + block).split(b'\n')
            yield from map(json.loads, lines)

    def _watch_child(self):
        child = self._child
        if child is None or self.chat is not None or child.poll() is None:
            return
        self._child = None
        if child.returncode:
            try:
                said = self._log_path().read_text(encoding='utf-8', errors='replace').strip().splitlines()[-3:]
            except OSError:
                said = []
            self._publish(dict(kind='line', text='\n'.join(['The chat ended with an error.', *said])))
        self._publish(dict(kind='gone'))

    # -- the browsers' side -----------------------------------------------------

    def cookie(self):
        return f'{self._cookie}={self.key}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict'

    @property
    def _cookie(self):
        # Cookies do not tell ports apart, and two consoles can share a computer.
        return f'hfmodem-{self.service.port}'

    def admits(self, headers):
        sent = [pair.partition('=')[2] for pair in headers.get('Cookie', '').split('; ')
                if pair.partition('=')[0] == self._cookie]
        return any(hmac.compare_digest(value.encode(), self.key.encode()) for value in sent)

    def door(self, request, path):
        """What a home-network address answers before it has been given the key."""
        if request.command == 'GET' and path == '/':
            body = DOOR.encode()
            request.send_response(200)
            request.send_header('Content-Type', 'text/html; charset=utf-8')
            request.send_header('Content-Length', str(len(body)))
            request.end_headers()
            request.wfile.write(body)
        elif request.command == 'POST' and path == '/login':
            sent = self.body(request)
            if sent is None:
                return
            if not hmac.compare_digest(str(sent.get('key')).encode(), self.key.encode()):
                return request.reply(403, {'error': 'wrong key'})
            request.cookie = self.cookie()
            request.reply(200, {})
        else:
            request.reply(401, {'error': 'this address needs the key'})

    @staticmethod
    def body(request, most=6 * chat_port.MAX_LINE):
        """A same-origin JSON object, or None once the request has been answered with what is wrong."""
        origin = request.headers.get('Origin')
        if origin is not None and urlsplit(origin).netloc != request.headers.get('Host'):
            return request.reply(403, {'error': 'origin mismatch'})
        if request.headers.get_content_type() != 'application/json':
            return request.reply(415, {'error': 'expected application/json'})
        size = int(request.headers.get('Content-Length', '0'))
        if not 0 < size <= most:
            return request.reply(413, {'error': 'too long'})
        body = json.loads(request.rfile.read(size))
        if not isinstance(body, dict):
            raise ValueError('expected an object')
        return body

    def handle(self, request):
        url = urlsplit(request.path)
        path = url.path.removeprefix(PREFIX)
        if not self.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        if request.command == 'GET' and path == '/live':
            return self._stream(request, request.headers.get('Last-Event-ID', ''))
        if request.command == 'GET' and path == '/past':
            wanted = parse_qs(url.query).get('id')
            return request.reply(200, self.conversation(wanted[0]) if wanted else self.conversations())
        if request.command == 'GET' and path == '/setup':
            lan = self.service.lan
            return request.reply(200, {
                'bands': self.bands,
                'link': f'http://{lan}:{self.service.port}/#key={self.key}' if lan else None})
        if request.command != 'POST' or path not in ('/send', '/start', '/stop'):
            return request.reply(404, {'error': 'not found'})
        if (body := self.body(request)) is None:
            return
        if path == '/stop':
            return request.reply(200, self.service.stop())
        problem = self.send(body) if path == '/send' else self.start(body)
        request.reply(409 if problem else 202, {'error': problem} if problem else {})

    def send(self, body):
        """Hand a line to the chat, which answers `taken` or `refused` in the stream. Returns why it could not."""
        ident, line, session, peer, contact, stops = (
            body.get(k) for k in ('id', 'line', 'session', 'peer', 'contact', 'stops'))
        if (not isinstance(ident, str) or not chat_port.IDENT.fullmatch(ident) or not isinstance(line, str)
                or not isinstance(session, str) or not isinstance(peer, str | None)
                or type(contact) is not int or type(stops) is not int):
            raise ValueError('expected id, line, session, peer, contact and stops')
        if '\n' in line or '\r' in line or len(line) > chat_port.MAX_LINE:
            raise ValueError(f'expected one line of at most {chat_port.MAX_LINE} characters')
        with self._sending:
            if self._socket is None:
                return 'no chat is running'
            try:
                self._socket.sendall(json.dumps(dict(id=ident, line=line, session=session, peer=peer,
                                                     contact=contact, stops=stops)).encode() + b'\n')
            except OSError:
                return 'the chat did not take it'

    def stop(self):
        """STOP for the chat, running or starting: what became of it, or None when it has no part in this.

        One that does not say it took the STOP is ended, if it is what has the radio.
        """
        with self._stopping:
            chat, child, held = chat_port.announced(), self._child, None
            starting = child is not None and child.poll() is None
            try:
                held = claim.published()
                if chat is not None and chat.get('quiet'):
                    if chat_port.alive(chat):
                        return self._end_quiet(chat)
                    if not starting:
                        return None
                if chat is not None and chat_port.alive(chat):
                    return self._stop_running(chat)
                if chat is not None and starting and held is not None and held.pid == child.pid and ours(chat, held):
                    # It crashed. The console this service started for it does nothing else with the radio.
                    return self._proof('the chat had ended', held, lambda: down.end_and_prove(
                        self.service.station_file, held.nonce, lambda: None))
                if starting:
                    return self._stop_starting(child)
                if chat is not None and held is not None and ours(chat, held):
                    return self._stop_ended(held)
            except (OSError, claim.ClaimError, subprocess.SubprocessError) as error:
                who = (f'chat (pid {chat["pid"]})' if chat is not None else
                       f'chat that was starting (pid {child.pid})' if starting else 'chat')
                return Stopped(False, f'the {who} did not stop, and may still be transmitting: {error}. '
                                      f'Run: hfmodem down "{self.service.station_file}"', held)

    def _end_quiet(self, chat):
        """End a chat that cannot transmit. Reading the transmitter would open the port that keys it."""
        held = self._held_for(chat)
        ending.end_quiet(ending.process(chat['pid'], chat['started']))
        return Stopped(True, 'the quiet session was ended; it does not transmit', held)

    def _stop_running(self, chat):
        if chat_port.stop(chat, STOP_S):
            sending = (self.state or {}).get('transmitting')
            return Stopped(True, 'the chat took it' + (' and stops after the frame it is sending' if sending else ''),
                           self._held_for(chat))
        held = self._held_for(chat)
        if held is None:
            return Stopped(True, 'the chat does not answer, but does not have the radio', None)
        process = ending.process(chat['pid'], chat['started'])
        return self._proof('the chat did not answer and was ended', held, lambda: down.end_and_prove(
            self.service.station_file, held.nonce,
            lambda: ending.end_chat(process, lambda: self._held_for(chat) == held)), process)

    def _proof(self, what, held, prove, process=None):
        """The answer once `prove` has read the transmitter. `held` is the claim of a console that may still be there."""
        try:
            prove()
        except (OSError, claim.ClaimError, subprocess.SubprocessError) as error:
            if process is not None and process.alive():
                raise
            return Stopped(False, f'{what}, but whether the transmitter is off is not confirmed: {error}. '
                                  f'Run: hfmodem down "{self.service.station_file}"', held)
        console = claim.find_holder() if held is not None else None
        left = '' if console is None or console != held else (
            f'. Its console (pid {held.pid}) still has the radio and lets go when it has cleaned up. If it does not, '
            f'run: {ending.force_command(held.pid)}')
        return Stopped(True, f'{what}; the transmitter is off{left}', held)

    def _stop_starting(self, child):
        began, started = time.time(), claim.process_started(child.pid)

        def claimed():
            held = claim.published()
            return held is not None and (held.pid, held.started) == (child.pid, started)
        if not claimed():
            claim.refuse(child.pid, started)
            child.terminate()
            if not claimed():
                return Stopped(True, 'the chat that was starting will not get the radio', None)
            claim.pardon(child.pid)
        ending.end_start(child)
        return self._proof('the chat that was starting was ended', None,
                           lambda: ending.proved(began) or ending.prove(self.down))

    def _stop_ended(self, held):
        """The chat is gone and left its claim. Whoever holds that may have gone on to something else, so
        nothing is ended: it is given time to clean up, and the transmitter is read once the radio is free."""
        if not ending.wait(lambda: claim.published() != held or claim.find_holder() is None, ending.CONSOLE_S):
            return Stopped(False, f'the chat had ended, but the session it ran in (pid {held.pid}) still has the radio '
                                  'and was not ended. Stop it where it runs, or run: '
                                  f'{ending.force_command(held.pid)}', held)
        if claim.published() in (None, held):
            return self._proof('the chat had ended', None, lambda: ending.prove(self.down))

    def _chat_left(self):
        """Whether the console this service started has had its chat, and that is gone."""
        chat, held = chat_port.announced(), claim.published()
        return (chat is not None and held is not None and held.pid == self._child.pid and ours(chat, held)
                and not chat_port.alive(chat))

    @staticmethod
    def _held_for(chat):
        """The claim, if the radio is held for this chat."""
        held = claim.published()
        return held if held is not None and ours(chat, held) else None

    def start(self, body):
        """Start `console chat` with no terminal. Returns why it could not."""
        if self.command is None:
            return 'this console cannot start a chat; run hfmodem console chat'
        band, mode, dial = body.get('band'), body.get('mode', 'vara'), body.get('dial_hz')
        if type(band) is not int or mode not in CHANNEL or not (dial is None or type(dial) is int):
            raise ValueError('expected band, mode and dial_hz')
        with self._starting:
            if self.chat is not None:
                return 'a chat is already running'
            if self.service.run is not None and self.service.run.running():
                return f'{self.service.run.run["what"]} is still running'
            if self._child is not None:
                return (f'the console of the last chat (pid {self._child.pid}) has not ended yet. If it does not, '
                        f'run: {ending.force_command(self._child.pid)}' if self._chat_left() else
                        'a chat is already starting')
            holder = claim.current_holder()
            if holder is not None and holder.pid != os.getpid():
                return f'the radio is in use by {holder.operation} (pid {holder.pid})'
            argv = [*self.command, '--band', str(band)]
            argv += (['--dial', str(dial)] if dial is not None else
                     ['--channel', f'{CHANNEL[mode]}{band}'])
            path = self._log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('wb') as log:
                self._child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    start_new_session=True, env=dict(os.environ, HFMODEM_STATION=self.service.station_file,
                                                     HFMODEM_CHAT_HEADLESS='1', PYTHONUNBUFFERED='1'))
        self._publish(dict(kind='starting', band=band))

    def _log_path(self):
        return claim.state_dir() / 'web-chat.log'

    def _stream(self, request, last):
        if not self._streams.acquire(blocking=False):
            return request.reply(429, {'error': 'too many pages are open'}, retry_after=5)
        try:
            request.send_response(200)
            request.send_header('Content-Type', 'text/event-stream')
            request.send_header('Cache-Control', 'no-store')
            request.end_headers()
            epoch, _, seq = last.partition('-')
            with self._changed:
                after, before = int(seq) if epoch == self.epoch and seq.isdigit() else -1, ()
                if not self.seq - len(self._log) <= after <= self.seq:
                    after = self.seq - len(self._log)
                    before = [{'kind': 'reset'}, *self._before.values()]
            for record in before:
                request.wfile.write(f'data: {json.dumps(record, ensure_ascii=False)}\n\n'.encode('utf-8', 'replace'))
            late, shown = True, None
            while not self.service.closing.is_set():
                if late and self.seq == after:
                    late = False
                    # Everything kept has been sent: the page may repeat what was not taken.
                    request.wfile.write(b'data: {"kind":"now"}\n\n')
                with self._changed:
                    if self.seq == after and self.air is shown:
                        self._changed.wait(15)
                    air = self.air
                    start = max(0, len(self._log) - (self.seq - after))
                    fresh = list(islice(self._log, start, start + BATCH))
                if air is not shown and air is not None:
                    request.wfile.write(f'data: {json.dumps(air, ensure_ascii=False)}\n\n'.encode('utf-8', 'replace'))
                shown = air
                request.wfile.write(b''.join(
                    f'id: {self.epoch}-{seq}\ndata: {json.dumps(record, ensure_ascii=False)}\n\n'.encode('utf-8', 'replace')
                    for seq, record in fresh) or b': still here\n\n')
                if fresh:
                    after = fresh[-1][0]
        finally:
            self._streams.release()

    def links(self):
        """Who is connected, in which mode and to which service."""
        state = self.state
        if not state or not state.get('linked'):
            return []
        return [dict(peer=state['peer'], mode=state['mode'], service='chat', dial_hz=state['dial_hz'])]

    # -- past conversations -----------------------------------------------------

    def _session(self, name):
        path = self.sessions / name / 'events.jsonl'
        stat = path.stat()
        mark = (stat.st_mtime_ns, stat.st_size)
        if self._past.get(name, (None,))[0] != mark:
            self._past[name] = (mark, conversations(path))
        return self._past[name][1]

    def conversations(self, most=200):
        found = []
        names = sorted((p.name for p in self.sessions.iterdir()), reverse=True) if (
            self.sessions is not None and self.sessions.is_dir()) else []
        for name in names:
            try:
                talks = self._session(name)
            except OSError:
                continue
            found += [dict({k: v for k, v in talk.items() if k != 'text'}, id=f'{name}.{n}', lines=len(talk['text']))
                      for n, talk in reversed(list(enumerate(talks))) if talk['text']]
            if len(found) >= most:
                break
        return found[:most]

    def conversation(self, ident):
        name, _, n = ident.partition('.')
        if self.sessions is None or not SESSION.fullmatch(name) or not n.isdigit():
            raise ValueError('no such conversation')
        try:
            return self._session(name)[int(n)]
        except (OSError, IndexError):
            raise ValueError('no such conversation') from None


def conversations(path):
    """Each contact in a session's events.jsonl, with what the two stations said."""
    talks, now = [], None
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if not any(f'"kind": "{kind}"' in line for kind in ('link', 'contact', 'rx', 'tx')):
                continue
            try:
                record = json.loads(line)
                kind = record['kind']
                if kind == 'link' and record['event'] == 'connected':
                    now = dict(peer=record['peer'], mode=record.get('mode'), dial_hz=None, started=record['utc'],
                               ended=None, text=[])
                    talks.append(now)
                elif now is None:
                    continue
                elif kind == 'link':
                    now['ended'], now = record['utc'], None
                elif kind == 'contact':
                    now['dial_hz'] = record['dial_hz']
                elif record.get('text') and not TAGS.fullmatch(record['text']):
                    now['text'].append(dict(utc=record['utc'], ours=kind == 'tx', text=record['text'].rstrip()))
            except (ValueError, KeyError, TypeError):
                continue
    return talks
