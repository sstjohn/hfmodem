# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The chat session's side of the browser chat: what it says and does, for a console to follow.

The chat keeps the radio's timing, so nothing here can hold it up. `publish`
appends to a bounded log and returns; each follower's own thread encodes and
writes, and a follower that does not read is dropped. Lines from a follower
wait in a bounded queue until the chat asks for the next operator line, which
is where a line typed at the terminal arrives too. Each says which contact it was
written in and how many STOPs there had been; a later contact never gets it, and
nothing written before a STOP is taken after it.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import suppress
from datetime import datetime, timezone
import hmac
from itertools import islice
import json
import os
from pathlib import Path
import queue
import secrets
import re
import socket
import threading
import time
import unicodedata

from hfmodem.core import claim
from hfmodem.core.native import NativeChild

#: Records kept for a console that connects late; the session's own files keep everything.
KEPT = 2000
FOLLOWERS = 4
#: Connections that have not shown the token yet. The oldest makes way for a new one.
GREETING = 16
MAX_LINE = 4096
WRITE_S = 5.0
POLL_S = .1
#: Read at once from a follower: enough that a STOP never waits behind a full queue of long lines.
READ = 1 << 18
BATCH = 200

IDENT = re.compile(r'[\w-]{1,64}', re.ASCII)


def announcement():
    """The file that says where the running chat listens, and the token it wants."""
    return claim.state_dir() / 'chat.json'


def announced():
    """The announcement of the last chat, or None. One that crashed leaves it behind; see `alive`."""
    try:
        found = json.loads(announcement().read_text(encoding='utf-8'))
        return found if {'pid', 'started', 'claim', 'port', 'token'} <= found.keys() else None
    except (OSError, ValueError, AttributeError):
        return None


def alive(chat):
    """Whether the announced process itself is still there. Raises when that cannot be told."""
    return NativeChild(chat['pid'], chat['started'], None, None, None).alive()


def stop(chat, seconds):
    """Give the chat a STOP over a connection of its own, and say whether it took it in time."""
    ident, deadline = f'stop-{secrets.token_hex(8)}', time.monotonic() + seconds
    line = dict(id=ident, line='/stop', session='', peer=None, contact=0, stops=0)
    while (left := deadline - time.monotonic()) > 0:
        try:
            with socket.create_connection(('127.0.0.1', chat['port']), timeout=left) as connection:
                connection.sendall(b''.join(json.dumps(r).encode() + b'\n' for r in (
                    {'token': chat['token'], 'after': -1, 'stop': True}, line)))
                held = b''
                while (left := deadline - time.monotonic()) > 0:
                    connection.settimeout(left)
                    if not (block := connection.recv(65536)):
                        break
                    *records, held = (held + block).split(b'\n')
                    if any(r.get('id') == ident and r['kind'] == 'taken' for r in map(json.loads, records)):
                        return True
        except (OSError, ValueError):
            pass
        time.sleep(.05)
    return False


def readable(text):
    """The text without control characters or halves of a character, which could drive a terminal."""
    return ''.join(c for c in text.replace('\t', ' ') if unicodedata.category(c) not in ('Cc', 'Cs'))


class ChatPort:
    def __init__(self, **about):
        self.about = about
        self.session = Path(about['session']).name
        self.token = secrets.token_urlsafe(24)
        self.seq = 0
        self._log = deque(maxlen=KEPT)
        self._lock = threading.Lock()
        self._lines = queue.Queue(maxsize=64)
        self._pending_stops = deque()
        self._taking = threading.Lock()
        #: Counted from the start of the chat: contacts begun or ended, and STOPs.
        self.contact = self.stops = 0
        self._peer = None
        self._answers = OrderedDict()
        self._state = None
        #: The status line, which changes with every burst: only the latest is kept.
        self._air = None
        self._closed = False
        self._slots = threading.BoundedSemaphore(FOLLOWERS)
        self._greeting = deque()
        self._listener = socket.create_server(('127.0.0.1', 0))
        threading.Thread(target=self._accept, name='chat-port', daemon=True).start()
        path = announcement()
        path.parent.mkdir(parents=True, exist_ok=True)
        # The console this chat runs under holds the rig claim for it. The nonce is this
        # claim's alone: the same process claiming again later is not running this chat.
        held = claim.current_holder() if os.environ.get('RIG_CLAIMED') else None
        draft = path.with_name(f'{path.name}.{os.getpid()}')
        with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as stream:
            json.dump(dict(about, port=self._listener.getsockname()[1], token=self.token, pid=os.getpid(),
                           started=claim.process_started(os.getpid()),
                           claim=held and [held.pid, held.started, held.nonce]), stream)
        os.replace(draft, path)

    # -- called by the chat -----------------------------------------------------

    def publish(self, kind, **fields):
        with self._lock:
            if self._closed:
                return
            self.seq += 1
            self._log.append((self.seq, dict(fields, kind=kind, utc=datetime.now(timezone.utc).isoformat(
                timespec='milliseconds'))))

    def state(self, state):
        if 'linked' in state:
            self._meet(state['peer'] if state['linked'] else None)
        state = dict(state, contact=self.contact, stops=self.stops)
        if state != self._state:
            self._state = state
            self.publish('state', **state)

    def air(self, status):
        if self._air is None or status != self._air:
            self._air = dict(status)

    def link(self, event, peer, mode):
        self._meet(peer if event == 'connected' else None, fresh=True)
        self.publish('link', event=event, peer=peer, mode=mode, contact=self.contact)

    def _meet(self, peer, fresh=False):
        if fresh or peer != self._peer:
            self._peer = peer
            self.contact += 1

    def stopped(self):
        """A STOP, from wherever it came: what waits here goes back unsent, and so does what comes late."""
        with self._taking:
            self._stopped()

    def _stopped(self):
        self.stops += 1
        self.publish('stopped', stops=self.stops)
        while True:
            try:
                ident, line, *_ = self._lines.get_nowait()
            except queue.Empty:
                return
            self._answer(ident, line, 'STOP came first')

    @property
    def waiting(self):
        return bool(self._pending_stops) or not self._lines.empty()

    def next_line(self):
        """The next (id, line) a browser sent, or None. `state` must first hold what is so now."""
        if self._pending_stops:
            ident = self._pending_stops.popleft()
            self._answer(ident, '/stop')
            return ident, '/stop'
        while True:
            try:
                ident, line, session, peer, contact = self._lines.get_nowait()
            except queue.Empty:
                return None
            why = self._misdirected(session, peer, contact)
            self._answer(ident, line, why)
            if why is None:
                return ident, line

    def _misdirected(self, session, peer, contact):
        if session != self.session:
            return 'it was written for an earlier chat'
        if self._state is not None and 'linked' not in self._state:
            return 'the chat cannot tell who is connected'
        if peer != self._peer:
            return (f'it was written for {peer}, and {self._peer or "nobody"} is connected now' if peer else
                    f'it was written before {self._peer} connected')
        if contact != self.contact:
            return f'the contact with {peer} it was written in has ended' if peer else 'there has been a contact since'

    def _answer(self, ident, line, why=None):
        answer = dict(kind='taken', id=ident, line=line) if why is None else dict(
            kind='refused', id=ident, line=line, why=why)
        self._answers[ident] = answer
        self.publish(**answer)

    def close(self):
        self.publish('ended')
        self._closed = True
        self._listener.close()
        try:
            if json.loads(announcement().read_text(encoding='utf-8')).get('token') == self.token:
                announcement().unlink()
        except (OSError, ValueError):
            pass

    # -- followers --------------------------------------------------------------

    def _accept(self):
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            with self._lock:
                self._greeting.append(connection)
                oldest = self._greeting.popleft() if len(self._greeting) > GREETING else None
            if oldest is not None:
                with suppress(OSError):
                    oldest.shutdown(socket.SHUT_RDWR)
            threading.Thread(target=self._follow, args=(connection,), name='chat-follower', daemon=True).start()

    def _greeted(self, connection):
        with self._lock:
            if connection in self._greeting:
                self._greeting.remove(connection)

    def _follow(self, connection):
        slot = False
        try:
            with connection:
                connection.settimeout(WRITE_S)
                received = b''
                while b'\n' not in received and len(received) <= MAX_LINE:
                    if not (block := connection.recv(MAX_LINE)):
                        return
                    received += block
                hello, _, received = received.partition(b'\n')
                hello = json.loads(hello)
                if not hmac.compare_digest(str(hello.get('token')).encode(), self.token.encode()):
                    return
                self._greeted(connection)
                # A STOP is taken however many follow already.
                if not hello.get('stop'):
                    slot = self._slots.acquire(blocking=False)
                    if not slot:
                        return
                sent = int(hello.get('after', 0))
                if sent < 0:
                    sent = self.seq  # Only what comes from now on.
                connection.sendall(json.dumps(dict(
                    kind='hello', state=self._state, contact=self.contact, stops=self.stops)).encode() + b'\n')
                shown = None
                while True:
                    if (air := self._air) is not shown:
                        shown = air
                        connection.settimeout(WRITE_S)
                        connection.sendall(json.dumps(dict(kind='air', status=air)).encode() + b'\n')
                    fresh = self._after(sent)
                    if fresh:
                        sent = fresh[-1][0]
                        connection.settimeout(WRITE_S)
                        connection.sendall(b''.join(
                            json.dumps(dict(record, seq=seq), ensure_ascii=False).encode('utf-8', 'replace') + b'\n'
                            for seq, record in fresh))
                    elif self._closed:
                        return
                    # A line can have come with the token.
                    if b'\n' not in received:
                        connection.settimeout(POLL_S)
                        try:
                            if not (block := connection.recv(READ)):
                                return
                        except TimeoutError:
                            continue
                        received += block
                    *lines, received = received.split(b'\n')
                    if len(received) > 6 * MAX_LINE:
                        return
                    for line in lines:
                        self._take(json.loads(line))
                    # A flood of lines is read at this pace, whatever the sender's.
                    time.sleep(POLL_S)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
        finally:
            self._greeted(connection)
            if slot:
                self._slots.release()

    def _after(self, seq):
        with self._lock:
            waiting = min(max(0, self.seq - seq), len(self._log))
            start = len(self._log) - waiting
            return list(islice(self._log, start, start + BATCH))

    def _take(self, sent):
        with self._taking:
            self._take_one(sent)

    def _take_one(self, sent):
        ident, line, session, peer, contact, stops = (
            sent[k] for k in ('id', 'line', 'session', 'peer', 'contact', 'stops'))
        if not IDENT.fullmatch(ident) or len(line) > MAX_LINE or '\n' in line:
            raise ValueError('expected an id and one line')
        line, peer = readable(line).strip(), peer and readable(peer)
        # A console repeats a line whose answer it missed; the first copy is the one that counts.
        if ident in self._answers:
            if (answer := self._answers[ident]) is not None:
                self.publish(**answer)
            return
        self._answers[ident] = None
        while len(self._answers) > KEPT:
            self._answers.popitem(last=False)
        if line == '/stop':
            self._stopped()
            self._pending_stops.append(ident)
        elif not line:
            self._answer(ident, line, 'there is nothing in it to send')
        elif stops < self.stops:
            self._answer(ident, line, 'it was written before the last STOP')
        else:
            try:
                self._lines.put_nowait((ident, line, session, peer, contact))
            except queue.Full:
                self._answer(ident, line, 'the chat has too many lines waiting')
