# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""MAIL: the caller's Post Office mailbox, through the local mail gateway.

The contract and its authorization live in ``hfmodem.postoffice.gateway``.
The board presents the caller's canonical callsign and board session, relays
the gateway's challenge and the caller's one-time response, and keeps only
the resulting grant for this session. Gateway work runs on its own worker
with a short deadline, so a slow or absent gateway costs MAIL alone; doors,
messages and menus never wait for it. Link loss drops the session's view and
draft; mail the gateway already accepted stays accepted. When the gateway
ends a session after wrong codes, the board closes it the ordinary way, so
the entrance still says goodbye and identifies the station.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import socket
import time
import uuid

from ..postoffice.gateway import unix_address
from .config import normalize_address

VERSION = 1
MAX_RESPONSE = 32768
PAGE = 5
BODY_BYTES = 2048


class MailError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class GatewayClient:
    """One bounded request per connection, within ``timeout`` seconds overall."""

    def __init__(self, path, *, timeout=3.0):
        self.path, self.timeout = str(path), timeout

    def call(self, op, caller, args=None, grant=None):
        request_id = uuid.uuid4().hex
        request = dict(v=VERSION, id=request_id, op=op, caller=caller, args=args or {})
        if grant is not None:
            request['grant'] = grant
        deadline = time.monotonic() + self.timeout
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(self.timeout)
                with unix_address(self.path) as address:
                    connection.connect(address)
                connection.sendall((json.dumps(request, separators=(',', ':')) + '\n').encode())
                data = bytearray()
                while b'\n' not in data:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or len(data) > MAX_RESPONSE:
                        raise TimeoutError()
                    connection.settimeout(remaining)
                    chunk = connection.recv(4096)
                    if not chunk:
                        raise ConnectionError()
                    data += chunk
        except OSError:
            raise MailError('unavailable', 'Post Office unavailable.') from None
        try:
            response = json.loads(bytes(data).partition(b'\n')[0])
            if response['v'] != VERSION or response['id'] not in (request_id, None):
                raise ValueError()
            if response['ok']:
                return response['result']
            error = response['error']
            raise MailError(str(error['code']), str(error['message'])[:120])
        except (ValueError, KeyError, TypeError):
            raise MailError('unavailable', 'Post Office gave an unreadable reply.') from None


@dataclass
class MailDraft:
    to: str
    subject: str
    key: str = field(default_factory=lambda: uuid.uuid4().hex)
    lines: list = field(default_factory=list)
    attempted: bool = False

    @property
    def body(self):
        return '\n'.join(self.lines)


@dataclass
class _State:
    session: str
    grant: str | None = None
    challenge: str | None = None
    listing: list = field(default_factory=list)
    offset: int = 0
    total: int = 0
    draft: MailDraft | None = None
    sent: list = field(default_factory=list)
    request: object = None


def _code(text):
    return text.isascii() and text.isdigit()


class MailUI:
    def __init__(self, core, client=None):
        self.core = core
        path = getattr(core.config, 'mail_socket', None)
        self.client = client or (GatewayClient(path) if path else None)
        self.state = None
        self._executor = None
        self._future = None

    @property
    def busy(self):
        return self._future is not None

    @property
    def drafting(self):
        s = self.core.session
        return bool(self.state and s and self.state.session == s.id and self.state.draft)

    def attach(self):
        self.state = _State(self.core.session.id)
        self._future = None

    def invalidate(self):
        self.state, self._future = None, None

    def _display(self, text, budget=512):
        self.core._display(text, budget=budget)

    def _caller(self):
        s = self.core.session
        return dict(call=s.callsign, session=s.id, entrance=s.mode)

    def _request(self, operation, op, args=None, *, context=None, grant=True):
        if self._future is not None:
            self._display('Mail request pending; wait for its answer.')
            return False
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bbs-mail')
        token = self.state.grant if grant else None
        self._future = (self.state, operation, context,
                        self._executor.submit(self.client.call, op, self._caller(), args, token))
        self.core._busy()
        return True

    def tick(self):
        if self._future is None or not self._future[3].done():
            return
        state, operation, context, future = self._future
        self._future = None
        s = self.core.session
        if state is not self.state or not s or s.state != 'lobby' or s.id != state.session:
            return
        try:
            self._complete(operation, future.result(), context)
        except MailError as error:
            self._failed(operation, error, context)
        except Exception:
            self._failed(operation, MailError('internal', 'Mail failed.'), context)

    def shutdown(self):
        self.invalidate()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def command(self, command):
        """Return None unless the command is MAIL."""
        word, _, rest = command.strip().partition(' ')
        if word.upper() != 'MAIL':
            return None
        if self.client is None:
            self._display('Mail is not offered on this board.')
            return False
        verb, _, arg = rest.strip().partition(' ')
        verb, arg = verb.upper(), arg.strip()
        state = self.state
        if verb in ('?', 'HELP'):
            self._display('MAIL lists; MAIL LOGIN code; MAIL READ n; MAIL SEND call subject; '
                          'MAIL STATUS [id]; MAIL NEXT.')
            return True
        if verb == 'LOGIN':
            if not (state.challenge and len(arg) == 6 and _code(arg)):
                self._display('MAIL first for a challenge, then MAIL LOGIN with its 6-digit code.')
                return False
            return self._request('login', 'login', dict(challenge=state.challenge, response=arg), grant=False)
        if state.grant is None:
            if verb not in ('', 'LIST'):
                self._display('Mailbox not open. MAIL starts a login.')
                return False
            return self._request('challenge', 'challenge', grant=False)
        if verb in ('', 'LIST', 'NEXT'):
            if arg or verb == 'NEXT' and state.offset + PAGE >= state.total:
                self._display('No more mail.' if not arg else 'MAIL, MAIL LIST or MAIL NEXT.')
                return False
            offset = state.offset + PAGE if verb == 'NEXT' else 0
            return self._request('list', 'list', dict(offset=offset, limit=PAGE), context=offset)
        if verb == 'READ':
            if not (_code(arg) and 1 <= int(arg) <= len(state.listing)):
                self._display('MAIL READ n, numbered from the last list.')
                return False
            return self._request('read', 'read', dict(mail_id=state.listing[int(arg) - 1]))
        if verb == 'SEND':
            to, _, subject = arg.partition(' ')
            try:
                to = normalize_address(to)
                if not subject.strip() or len(subject.strip().encode('latin-1')) > 72:
                    raise ValueError()
            except (ValueError, UnicodeError):
                self._display('MAIL SEND call subject (subject 1-72 Latin-1 bytes).')
                return False
            state.draft = MailDraft(to, subject.strip())
            self._display(f'Mail to {to}: text lines; .send submits; .preview; .blank; .cancel.')
            return True
        if verb == 'STATUS':
            mail_id = arg.upper() or (state.sent[-1] if state.sent else '')
            if not mail_id:
                self._display('MAIL STATUS id; nothing sent this session.')
                return False
            return self._request('status', 'status', dict(mail_id=mail_id))
        self._display('Unknown MAIL command. MAIL HELP lists them.')
        return False

    def draft_input(self, action):
        state, draft = self.state, self.state.draft
        control = action.strip().lower()
        if control == '.cancel':
            state.draft = None
            self._display('Mail draft cancelled; mail already accepted stays accepted.'
                          if draft.attempted else 'Mail draft discarded.')
            return True
        if self._future is not None:
            self._display('Mail request pending; wait for its answer.')
            return False
        if control == '.preview':
            self._display(f'To: {draft.to}\nSubject: {draft.subject}\n\n{draft.body}')
            return True
        if control == '.send':
            if not draft.body.strip():
                self._display('Mail draft is empty; add text or .cancel.')
                return False
            draft.attempted = True
            return self._request('submit', 'submit', dict(submission_id=draft.key, to=draft.to,
                                 subject=draft.subject, body=draft.body), context=draft.key)
        if draft.attempted:
            self._display('Mail submitted; .send retries it, .cancel discards.')
            return False
        upper = action.strip().upper()
        if upper.startswith('BBS ') or upper.split()[:1] in (['Q'], ['G'], ['EXIT'], ['GOODBYE'], ['MAIL']):
            self._display('Draft pending. .cancel before leaving or choosing another service.')
            return False
        line = '' if control == '.blank' else action
        try:
            candidate = '\n'.join([*draft.lines, line]).encode('latin-1')
        except UnicodeError:
            self._display('Mail text must be Latin-1.')
            return False
        if len(candidate) > BODY_BYTES:
            self._display(f'Mail limit: {BODY_BYTES} bytes. .send or .cancel.')
            return False
        draft.lines.append(line)
        return True

    def _complete(self, operation, result, context):
        state = self.state
        if operation == 'challenge':
            state.challenge = result['challenge']
            self._display(f'Mailbox {result["mailbox"]}. Challenge {state.challenge}.\n'
                          'Reply MAIL LOGIN with your 6-digit code.')
        elif operation == 'login':
            state.challenge, state.grant = None, result['grant']
            self._display('Mailbox open.')
            self._request('list', 'list', dict(offset=0, limit=PAGE), context=0)
        elif operation == 'list':
            state.offset, state.total = context, result['total']
            state.listing = [message['mail_id'] for message in result['messages']]
            rows = [f'{n} {m["from"][:10]} {m["date"][5:10]} {m["subject"][:20]}'
                    for n, m in enumerate(result['messages'], 1)]
            more = ' MAIL NEXT: more.' if context + PAGE < state.total else ''
            self._display(f'Mail {context + 1 if rows else 0}-{context + len(rows)} of {state.total}\n'
                          + ''.join(row + '\n' for row in rows) + 'MAIL READ n.' + more,
                          budget=256 if self.core.session.prefs.get('expert', True) else 384)
        elif operation == 'read':
            self._display(f'From {result["from"]} {result["date"]}\nSubject: {result["subject"]}\n\n'
                          f'{result["body"]}' + ('\n[truncated]' if result['truncated'] else ''))
        elif operation == 'submit':
            if state.draft and state.draft.key == context:
                state.draft = None
            state.sent = [*state.sent[-7:], result['mail_id']]
            self._display(f'Mail {result["mail_id"]} accepted, not yet delivered. MAIL STATUS checks.')
        elif operation == 'status':
            detail = f'\n{result["detail"]}' if result['detail'] else ''
            self._display(f'Mail {result["mail_id"]} to {result["to"]}: {result["state"]}.{detail}')

    def _failed(self, operation, error, context):
        state = self.state
        if error.code == 'ended':
            self.core.close(state.session, error.message)
            return
        if error.code == 'unauthorized' and operation not in ('challenge', 'login'):
            state.grant = None
        if error.code == 'refused' and state.draft and state.draft.key == context:
            state.draft = None
            self._display(f'{error.message} Draft discarded.')
        elif operation == 'submit' and state.draft and state.draft.key == context:
            self._display(f'{error.message} Not confirmed; .send retries the same mail.')
        else:
            self._display(error.message + (' The board is unaffected.' if error.code == 'unavailable' else ''))
