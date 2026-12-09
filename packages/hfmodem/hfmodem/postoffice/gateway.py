# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local mail gateway between the BBS and the Post Office.

The BBS never holds a mailbox key, never reads the Post Office's files and
never speaks B2F. It asks this gateway, on behalf of the caller currently on
the board, over a Unix socket.

Socket
    A stream socket in a directory owned by the gateway's user with mode 0700;
    the socket itself is 0600, so only that user's processes can connect. One
    request per connection.

Framing
    One UTF-8 JSON object ending in LF each way: requests at most 8 KiB,
    responses at most 32 KiB.

    request  {"v": 1, "id": "<1-64 chars>", "op": "...",
              "caller": {"call": "K1ABC-2", "session": "<board session>", "entrance": "ptc"},
              "grant": "<token, for mailbox operations>", "args": {...}}
    response {"v": 1, "id": "<same>", "ok": true, "result": {...}}
             {"v": 1, "id": "<same>", "ok": false, "error": {"code": "...", "message": "..."}}

    Error codes: bad-request, version, unauthorized, ended, not-found, refused,
    conflict, busy, unavailable, internal. Messages are short and safe to show
    a caller.

Authorization
    A callsign alone never opens a mailbox. The operator provisions each
    mailbox in the gateway configuration (mode 0600) with an RFC 4226 HOTP
    key and gives the same key to its owner. The caller's link callsign, with
    its numeric SSID folded, names the only mailbox it may open.

    challenge {} -> {"mailbox": "K1ABC", "challenge": "48213907", "expires_s": 300}
    login {"challenge", "response"} -> {"grant", "expires_s"}

    The response is the six-digit HOTP of the key with the challenge as its
    counter (``oathtool --hotp --base32 -c 48213907 KEY``). Only the challenge
    and the one-time response cross the air; the key never does, and nothing
    is encrypted. A challenge serves one login for its board session and
    expires after five minutes. The third wrong response in a board session
    ends it (``ended``), and the board hangs up. The on-air callsign proves
    nothing, so failures never lock the owner out: ten in a day rest the
    mailbox for an hour, recorded under the state directory so a restart
    keeps the rest. A grant is bound to the mailbox and the board session
    that logged in, and lapses after an hour.

Configuration (TOML, mode 0600; relative paths are beside it)
    socket = "run/mail.sock"
    state = "state"
    pat = "/usr/local/bin/pat"
    post_office = "127.0.0.1:8010/N0BPQ-10"   # LinBPQ telnet port / BPQMail BBS call
    poll_seconds = 600
    recipients = []    # callsigns mailed beyond these mailboxes

    [mailboxes.K1ABC]
    hotp_secret = "<base32, at least 80 bits>"
    post_office_password = "<this mailbox's LinBPQ telnet USER password>"

Mailbox operations, each with the grant
    list {"offset", "limit" <= 10} -> {"messages": [{"mail_id", "from", "subject", "date", "bytes"}], "total"}
    read {"mail_id"} -> {"mail_id", "from", "to", "subject", "date", "body", "truncated"}
    submit {"submission_id", "to", "subject", "body"} -> {"mail_id", "state"}
    status {"mail_id"} -> {"mail_id", "state", "detail", "to", "subject"}

    Submit is idempotent. The mail ID derives from the mailbox and submission
    ID, so a repeat returns the original record and different content under
    the same submission ID is a conflict. The mail ID is also the Winlink
    message ID, which the Post Office deduplicates as well.

    ``accepted`` means the gateway holds the mail durably; ``posted`` means
    the Post Office took it in a B2F exchange. Neither is delivery to the
    recipient, which the gateway cannot observe. Recipients are bare callsigns:
    the configured mailboxes and ``recipients``; anything else is ``refused``,
    so nothing forwards beyond the Post Office unless the operator lists it.
"""
import argparse
import base64
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import stat
import tempfile
import threading
import time
import tomllib

from ..bbs.config import normalize_address

log = logging.getLogger(__name__)

VERSION = 1
MAX_REQUEST = 8192
MAX_RESPONSE = 32768
LIST_LIMIT = 10
SUBJECT_BYTES = 72
BODY_BYTES = 2048
READ_BYTES = 8192
CHALLENGE_SECONDS = 300
GRANT_SECONDS = 3600
ATTEMPTS = 3
DAILY_FAILURES = 10
REST_SECONDS = 3600
RETRY_SECONDS = 60
OPS = frozenset({'challenge', 'login', 'list', 'read', 'submit', 'status'})
_TOKEN = re.compile(r'[A-Za-z0-9_.:-]{1,64}')
_MAIL_ID = re.compile(r'[A-Z0-9]{1,12}')
# sun_path holds 104 bytes on macOS (108 on Linux), the terminating NUL included.
SUN_PATH = 104


@contextmanager
def unix_address(path):
    """``path`` as an AF_UNIX address, through a private short alias of its directory when it is too long."""
    path = os.path.abspath(path)
    if len(os.fsencode(path)) < SUN_PATH:
        yield path
        return
    with tempfile.TemporaryDirectory(prefix='hfmodem-', dir='/tmp') as alias:
        os.symlink(os.path.dirname(path), os.path.join(alias, 'd'))
        yield os.path.join(alias, 'd', os.path.basename(path))


class GatewayError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def _store(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as output:
        json.dump(value, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def hotp(key: bytes, counter: int, digits=6) -> str:
    mac = hmac.digest(key, counter.to_bytes(8, 'big'), 'sha1')
    offset = mac[-1] & 15
    return str((int.from_bytes(mac[offset:offset + 4], 'big') & 0x7fffffff) % 10 ** digits).zfill(digits)


def base32_key(text):
    text = text.replace(' ', '').upper()
    return base64.b32decode(text + '=' * (-len(text) % 8))


@dataclass(frozen=True)
class Mailbox:
    call: str
    key: bytes = field(repr=False)
    password: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Settings:
    socket: Path
    state: Path
    mailboxes: dict
    post_office: str
    pat: tuple = ('pat',)
    poll_seconds: float = 600
    recipients: tuple = ()


def load(path) -> Settings:
    """Read a gateway configuration that only its owner may read."""
    path = Path(path).expanduser().resolve()
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError(f'{path} holds mailbox keys; chmod 600 it')
    data = tomllib.loads(path.read_text())
    mailboxes = {}
    for call, entry in data.pop('mailboxes', {}).items():
        canonical = normalize_address(call)
        if canonical in mailboxes:
            raise ValueError(f'mailbox {canonical} is configured twice')
        key = base32_key(entry['hotp_secret'])
        if len(key) < 10:
            raise ValueError(f'mailbox {canonical}: hotp_secret needs at least 80 bits')
        mailboxes[canonical] = Mailbox(canonical, key, entry.get('post_office_password'))
    for name in ('socket', 'state'):
        value = Path(data[name]).expanduser()
        data[name] = value if value.is_absolute() else path.parent / value
    if isinstance(data.get('pat'), str):
        data['pat'] = (data['pat'],)
    data['recipients'] = tuple(normalize_address(call) for call in data.get('recipients', ()))
    return Settings(mailboxes=mailboxes, **{key: tuple(value) if key == 'pat' else value
                                            for key, value in data.items()})


class Authority:
    """Challenges, the failure budgets and session-bound grants."""

    def __init__(self, mailboxes, path, clock=time.time):
        self.mailboxes, self.path, self.clock = dict(mailboxes), Path(path), clock
        self._lock = threading.Lock()
        self._challenges = {}
        self._grants = {}
        self._wrong = {}
        try:
            self._failures = defaultdict(list, json.loads(self.path.read_text()))
        except FileNotFoundError:
            self._failures = defaultdict(list)

    def _mailbox(self, call, session):
        if self._wrong.get((call, session), 0) >= ATTEMPTS:
            raise GatewayError('ended', 'Three wrong codes. Goodbye.')
        mailbox = self.mailboxes.get(call)
        if mailbox is None:
            raise GatewayError('unauthorized', 'No mailbox for this callsign.')
        now = self.clock()
        failures = [t for t in self._failures[call] if now - t < 86400]
        if len(failures) >= DAILY_FAILURES:
            if now < failures[-1] + REST_SECONDS:
                minutes = math.ceil((failures[-1] + REST_SECONDS - now) / 60)
                raise GatewayError('unauthorized', f'Mailbox resting after wrong codes; try in {minutes} min.')
            failures = []
        if failures != self._failures[call]:
            self._failures[call] = failures
            _store(self.path, self._failures)
        return mailbox

    def challenge(self, call, session):
        with self._lock:
            self._mailbox(call, session)
            value = f'{secrets.randbelow(10 ** 8):08d}'
            self._challenges[call] = dict(value=value, session=session, expires=self.clock() + CHALLENGE_SECONDS)
            return value

    def login(self, call, session, challenge, response):
        with self._lock:
            mailbox = self._mailbox(call, session)
            now = self.clock()
            pending = self._challenges.get(call)
            if (not pending or pending['session'] != session or pending['expires'] <= now
                    or not hmac.compare_digest(pending['value'], challenge)):
                raise GatewayError('unauthorized', 'No current challenge; MAIL asks again.')
            if hmac.compare_digest(hotp(mailbox.key, int(challenge)), response):
                del self._challenges[call]
                self._grants = {token: grant for token, grant in self._grants.items() if grant[2] > now}
                while len(self._grants) >= 256:
                    del self._grants[next(iter(self._grants))]
                token = secrets.token_urlsafe(18)
                self._grants[token] = (call, session, now + GRANT_SECONDS)
                return token
            self._failures[call].append(now)
            _store(self.path, self._failures)
            while len(self._wrong) >= 256:
                del self._wrong[next(iter(self._wrong))]
            wrong = self._wrong[call, session] = self._wrong.pop((call, session), 0) + 1
            if wrong >= ATTEMPTS:
                del self._challenges[call]
                raise GatewayError('ended', 'Three wrong codes. Goodbye.')
            raise GatewayError('unauthorized', 'Wrong response.')

    def check(self, call, session, token):
        with self._lock:
            grant = self._grants.get(token) if isinstance(token, str) else None
            if not grant or grant[:2] != (call, session) or grant[2] <= self.clock():
                raise GatewayError('unauthorized', 'Mailbox not open; MAIL logs in.')


class Spool:
    """Durable submissions, one JSON record per mail ID."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def mail_id(mailbox, submission_id):
        digest = hashlib.sha256(f'{mailbox}\0{submission_id}'.encode()).digest()
        return base64.b32encode(digest).decode()[:12]

    def get(self, mail_id):
        try:
            return json.loads((self.root / f'{mail_id}.json').read_text())
        except FileNotFoundError:
            return None

    def _put(self, record):
        _store(self.root / f'{record["mail_id"]}.json', record)

    def submit(self, mailbox, submission_id, to, subject, body, now):
        digest = hashlib.sha256(json.dumps([to, subject, body]).encode()).hexdigest()
        mail_id = self.mail_id(mailbox, submission_id)
        with self._lock:
            record = self.get(mail_id)
            if record is None:
                record = dict(mail_id=mail_id, mailbox=mailbox, submission_id=submission_id, digest=digest,
                              to=to, subject=subject, body=body, state='accepted', detail='',
                              handed=False, accepted_at=now)
                self._put(record)
            elif record['mailbox'] != mailbox or record['digest'] != digest:
                raise GatewayError('conflict', 'That submission ID already holds different mail.')
            return record

    def update(self, mail_id, **changes):
        with self._lock:
            record = self.get(mail_id)
            record.update(changes)
            self._put(record)
            return record

    def accepted(self):
        with self._lock:
            records = [json.loads(path.read_text()) for path in sorted(self.root.glob('*.json'))]
        return [record for record in records if record['state'] == 'accepted']


def _text(args, name, limit):
    value = args.get(name)
    try:
        size = len(value.encode('latin-1'))
    except (AttributeError, UnicodeError):
        raise GatewayError('bad-request', f'{name} must be Latin-1 text.') from None
    if not 0 < size <= limit:
        raise GatewayError('bad-request', f'{name} must be 1-{limit} bytes.')
    return value


def _number(args, name, low, high, default):
    value = args.get(name, default)
    if type(value) is not int or not low <= value <= high:
        raise GatewayError('bad-request', f'{name} must be {low}-{high}.')
    return value


def _token(value, name):
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise GatewayError('bad-request', f'{name} must be 1-64 plain characters.')
    return value


def _mail_id(args):
    value = args.get('mail_id')
    if not isinstance(value, str) or not _MAIL_ID.fullmatch(value):
        raise GatewayError('bad-request', 'mail_id is 1-12 letters or digits.')
    return value


def _header(text):
    if any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise GatewayError('bad-request', 'Subject cannot hold control characters.')
    return text


def _refusal(code, message, request_id=None):
    return (json.dumps(dict(v=VERSION, id=request_id, ok=False, error=dict(code=code, message=message)),
                       separators=(',', ':')) + '\n').encode()


class Gateway:
    """Request dispatch, the socket listener and the delivery worker.

    ``state`` holds the spool and the failure record. ``backend`` holds the
    mailboxes: ``inbox(call)`` newest first, ``message(call, mail_id)``,
    ``post(call, record)``, ``posted(call, mail_id)`` and ``exchange(call)``,
    one B2F session with the Post Office.
    """

    def __init__(self, mailboxes, state, backend, *, clock=time.time, poll_seconds=600,
                 retry_seconds=RETRY_SECONDS, recipients=()):
        state = Path(state)
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.authority = Authority(mailboxes, state / 'failures.json', clock)
        self.spool = Spool(state / 'spool')
        self.recipients = frozenset(self.authority.mailboxes) | frozenset(recipients)
        self.backend, self.clock = backend, clock
        self.poll_seconds, self.retry_seconds = poll_seconds, retry_seconds
        self._locks = {call: threading.Lock() for call in self.authority.mailboxes}
        self._wake, self._stop = threading.Event(), threading.Event()
        self._slots = threading.BoundedSemaphore(8)
        self._threads = []
        self._listener = self._path = None

    def handle(self, line: bytes) -> bytes:
        request_id = None
        try:
            try:
                request = json.loads(line)
            except (ValueError, UnicodeError):
                raise GatewayError('bad-request', 'Request is not JSON.') from None
            if not isinstance(request, dict):
                raise GatewayError('bad-request', 'Request is not an object.')
            request_id = request['id'] if isinstance(request.get('id'), str) and _TOKEN.fullmatch(request['id']) else None
            if request.get('v') != VERSION:
                raise GatewayError('version', f'This gateway speaks version {VERSION}.')
            _token(request.get('id'), 'id')
            op, caller, args = request.get('op'), request.get('caller'), request.get('args', {})
            if op not in OPS:
                raise GatewayError('bad-request', 'Unknown operation.')
            if not isinstance(caller, dict) or not isinstance(args, dict):
                raise GatewayError('bad-request', 'caller and args must be objects.')
            try:
                call = normalize_address(caller.get('call'))
            except ValueError:
                raise GatewayError('bad-request', 'caller.call is not a callsign.') from None
            session = _token(caller.get('session'), 'caller.session')
            if op not in ('challenge', 'login'):
                self.authority.check(call, session, request.get('grant'))
            result = getattr(self, '_' + op)(call, session, args)
            response = dict(v=VERSION, id=request_id, ok=True, result=result)
        except GatewayError as error:
            response = dict(v=VERSION, id=request_id, ok=False, error=dict(code=error.code, message=error.message))
        except Exception:
            log.exception('mail gateway request %s failed', request_id)
            response = dict(v=VERSION, id=request_id, ok=False, error=dict(code='internal', message='Gateway error.'))
        data = (json.dumps(response, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
        return data if len(data) <= MAX_RESPONSE else _refusal('internal', 'Response too large.', request_id)

    @contextmanager
    def _mailbox(self, call):
        lock = self._locks[call]
        if not lock.acquire(timeout=2):
            raise GatewayError('busy', 'Mailbox is exchanging with the Post Office; try again.')
        try:
            yield
        finally:
            lock.release()

    def _challenge(self, call, session, args):
        return dict(mailbox=call, challenge=self.authority.challenge(call, session),
                    expires_s=CHALLENGE_SECONDS)

    def _login(self, call, session, args):
        challenge, response = args.get('challenge'), args.get('response')
        if not (isinstance(challenge, str) and re.fullmatch(r'\d{8}', challenge)
                and isinstance(response, str) and re.fullmatch(r'\d{6}', response)):
            raise GatewayError('bad-request', 'Challenge is 8 digits and response 6.')
        return dict(grant=self.authority.login(call, session, challenge, response), expires_s=GRANT_SECONDS)

    def _list(self, call, session, args):
        offset = _number(args, 'offset', 0, 100000, 0)
        limit = _number(args, 'limit', 1, LIST_LIMIT, LIST_LIMIT)
        with self._mailbox(call):
            messages = self.backend.inbox(call)
        return dict(total=len(messages), messages=[
            {key: message[key] for key in ('mail_id', 'from', 'subject', 'date', 'bytes')}
            for message in messages[offset:offset + limit]])

    def _read(self, call, session, args):
        mail_id = _mail_id(args)
        with self._mailbox(call):
            message = self.backend.message(call, mail_id)
        if message is None:
            raise GatewayError('not-found', 'No such mail in this mailbox.')
        body = message['body'].encode()
        truncated = len(body) > READ_BYTES
        return dict({key: message[key] for key in ('mail_id', 'from', 'to', 'subject', 'date')},
                    body=body[:READ_BYTES].decode(errors='ignore'), truncated=truncated)

    def _submit(self, call, session, args):
        submission_id = _token(args.get('submission_id'), 'submission_id')
        try:
            to = normalize_address(args.get('to'))
        except ValueError:
            raise GatewayError('bad-request', 'Address mail to one callsign.') from None
        if to not in self.recipients:
            raise GatewayError('refused', f'This board does not forward mail to {to}.')
        subject = _header(_text(args, 'subject', SUBJECT_BYTES))
        body = _text(args, 'body', BODY_BYTES)
        record = self.spool.submit(call, submission_id, to, subject, body, time.time())
        self._wake.set()
        return dict(mail_id=record['mail_id'], state=record['state'])

    def _status(self, call, session, args):
        record = self.spool.get(_mail_id(args))
        if record is None or record['mailbox'] != call:
            raise GatewayError('not-found', 'No such mail from this mailbox.')
        return {key: record[key] for key in ('mail_id', 'state', 'detail', 'to', 'subject')}

    def exchange(self, call, records=()):
        """Hand accepted mail to the backend and run one Post Office exchange."""
        with self._locks[call]:
            try:
                for record in records:
                    if not record['handed']:
                        self.backend.post(call, record)
                        self.spool.update(record['mail_id'], handed=True)
                self.backend.exchange(call)
            except Exception as error:
                if not isinstance(error, GatewayError):
                    log.exception('Post Office exchange for %s failed', call)
                detail = getattr(error, 'message', 'Post Office exchange failed.')
                for record in records:
                    self.spool.update(record['mail_id'], detail=detail + ' Retrying.')
                return
            for record in records:
                if self.backend.posted(call, record['mail_id']):
                    self.spool.update(record['mail_id'], state='posted', detail='', posted_at=time.time())
                else:
                    self.spool.update(record['mail_id'], detail='Not yet taken by the Post Office. Retrying.')

    def _deliver(self):
        polled = {}
        while not self._stop.is_set():
            self._wake.clear()
            try:
                accepted = self.spool.accepted()
            except Exception:
                log.exception('mail spool unreadable')
                accepted = None
            due = defaultdict(list)
            for record in accepted or ():
                due[record['mailbox']].append(record)
            for call in self.authority.mailboxes:
                now = self.clock()
                if not self._stop.is_set() and (due[call] or now - polled.get(call, -self.poll_seconds) >= self.poll_seconds):
                    polled[call] = now
                    try:
                        self.exchange(call, due[call])
                    except Exception:
                        log.exception('mail delivery for %s failed', call)
            self._wake.wait(self.poll_seconds if accepted == [] else self.retry_seconds)

    def start(self, path):
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = path.parent.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError(f'{path.parent} must be owned by this user with mode 0700')
        if path.is_socket():
            path.unlink()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with unix_address(path) as address:
            mask = os.umask(0o177)
            try:
                listener.bind(address)
            finally:
                os.umask(mask)
        listener.listen(8)
        listener.settimeout(.25)
        self._listener, self._path = listener, path
        for target, name in ((self._accept, 'mail-gateway'), (self._deliver, 'mail-delivery')):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def _accept(self):
        listener = self._listener
        while not self._stop.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            if self._slots.acquire(blocking=False):
                threading.Thread(target=self._serve, args=(connection,), daemon=True).start()
            else:
                with connection:
                    connection.settimeout(1)
                    try:
                        connection.sendall(_refusal('busy', 'Gateway busy; try again.'))
                    except OSError:
                        pass

    def _serve(self, connection):
        try:
            with connection:
                connection.settimeout(5)
                data = bytearray()
                while b'\n' not in data and len(data) <= MAX_REQUEST:
                    chunk = connection.recv(4096)
                    if not chunk:
                        return
                    data += chunk
                line, newline, _ = bytes(data).partition(b'\n')
                connection.sendall(self.handle(line) if newline and len(line) <= MAX_REQUEST
                                   else _refusal('bad-request', 'Request too large.'))
        except OSError:
            pass
        finally:
            self._slots.release()

    def close(self):
        self._stop.set()
        self._wake.set()
        if self._listener is not None:
            listener, self._listener = self._listener, None
            listener.close()
            try:
                if self._path.is_socket():
                    self._path.unlink()
            except OSError:
                pass
        for thread in self._threads:
            thread.join(5)
        self._threads.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Serve authorized Post Office mailboxes to the local BBS.')
    parser.add_argument('config', type=Path)
    args = parser.parse_args(argv)
    settings = load(args.config)
    from .pat import PatBackend
    backend = PatBackend(settings.pat, settings.state / 'pat', settings.post_office, settings.mailboxes)
    gateway = Gateway(settings.mailboxes, settings.state, backend, poll_seconds=settings.poll_seconds,
                      recipients=settings.recipients)
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    gateway.start(settings.socket)
    try:
        stop.wait()
    finally:
        gateway.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
