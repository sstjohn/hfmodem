# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import stat
import sys
import tempfile
import textwrap
import time

import pytest

from hfmodem.postoffice.gateway import (Gateway, GatewayError, Mailbox, hotp, load,
                                        MAX_REQUEST, READ_BYTES)
from hfmodem.postoffice.pat import PatBackend
from hfmodem.winlink.message import Message, compose

KEY = b'12345678901234567890'
SECRET = base64.b32encode(KEY).decode()


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


class MemoryBackend:
    """The Post Office double: an inbox per mailbox and an exchange that takes the outbox."""

    def __init__(self):
        self.inboxes, self.outboxes, self.sent = {}, {}, {}
        self.down = self.hold = False
        self.exchanges = 0

    def deliver(self, call, mail_id, sender, subject, body, date='2026/12/08 12:00'):
        self.inboxes.setdefault(call, []).append({'mail_id': mail_id, 'from': sender, 'to': [call],
            'subject': subject, 'date': date, 'bytes': len(body), 'body': body})

    def inbox(self, call):
        return sorted(self.inboxes.get(call, []), key=lambda m: (m['date'], m['mail_id']), reverse=True)

    def message(self, call, mail_id):
        return next((m for m in self.inboxes.get(call, []) if m['mail_id'] == mail_id), None)

    def post(self, call, record):
        self.outboxes.setdefault(call, {})[record['mail_id']] = record

    def posted(self, call, mail_id):
        return mail_id in self.sent.get(call, {})

    def exchange(self, call):
        self.exchanges += 1
        if self.down:
            raise GatewayError('unavailable', 'Post Office exchange failed.')
        if self.hold:
            return
        outbox = self.outboxes.pop(call, {})
        self.sent.setdefault(call, {}).update(outbox)
        for record in outbox.values():
            self.deliver(record['to'], record['mail_id'], call, record['subject'], record['body'])


def request(gateway, op, call='K1ABC', session='s1', grant=None, **args):
    line = json.dumps(dict(v=1, id='r1', op=op, caller=dict(call=call, session=session, entrance='test'),
                           grant=grant, args=args)).encode()
    response = json.loads(gateway.handle(line))
    assert response['v'] == 1
    return response


def ok(response):
    assert response['ok'], response
    return response['result']


def code(response):
    assert not response['ok'], response
    return response['error']['code']


def login(gateway, call='K1ABC', session='s1'):
    challenge = ok(request(gateway, 'challenge', call, session))['challenge']
    key = gateway.authority.mailboxes[call.split('-')[0]].key
    return ok(request(gateway, 'login', call, session, challenge=challenge,
                      response=hotp(key, int(challenge))))['grant']


@pytest.fixture
def short_dir():
    # Tests bind raw sockets here too, and TMPDIR can be long enough to push them past sun_path.
    with tempfile.TemporaryDirectory(prefix='po', dir='/tmp') as directory:
        yield Path(directory)


@pytest.fixture
def gateway(tmp_path):
    backend = MemoryBackend()
    clock = Clock()
    mailboxes = {'K1ABC': Mailbox('K1ABC', KEY), 'W2XYZ': Mailbox('W2XYZ', b'abcdefghijabcdefghij')}
    gateway = Gateway(mailboxes, tmp_path, backend, clock=clock)
    gateway.test_clock, gateway.test_backend = clock, backend
    return gateway


def test_hotp_matches_rfc4226_vectors():
    assert [hotp(KEY, n) for n in (0, 1, 9)] == ['755224', '287082', '520489']


def test_callsign_alone_opens_nothing(gateway):
    assert code(request(gateway, 'list')) == 'unauthorized'
    assert code(request(gateway, 'list', grant='guess')) == 'unauthorized'
    assert code(request(gateway, 'challenge', 'N0NE')) == 'unauthorized'
    assert code(request(gateway, 'submit', submission_id='a', to='W2XYZ', subject='s', body='b')) == 'unauthorized'


def test_login_binds_grant_to_mailbox_and_session(gateway):
    grant = login(gateway, 'K1ABC-7')
    assert ok(request(gateway, 'list', 'K1ABC', grant=grant)) == dict(total=0, messages=[])
    assert code(request(gateway, 'list', 'K1ABC', 's2', grant=grant)) == 'unauthorized'
    assert code(request(gateway, 'list', 'W2XYZ', grant=grant)) == 'unauthorized'
    gateway.test_clock.now += 3601
    assert code(request(gateway, 'list', grant=grant)) == 'unauthorized'


def wrong_code(gateway, session='s1', challenge=None):
    challenge = challenge or ok(request(gateway, 'challenge', session=session))['challenge']
    right = hotp(KEY, int(challenge))
    return request(gateway, 'login', session=session, challenge=challenge, response=f'{(int(right) + 1) % 10 ** 6:06d}')


def test_challenge_is_single_session_single_use_and_expires(gateway):
    challenge = ok(request(gateway, 'challenge'))['challenge']
    right = hotp(KEY, int(challenge))
    assert code(request(gateway, 'login', session='other', challenge=challenge, response=right)) == 'unauthorized'
    assert ok(request(gateway, 'login', challenge=challenge, response=right))['grant']
    assert code(request(gateway, 'login', challenge=challenge, response=right)) == 'unauthorized'
    challenge = ok(request(gateway, 'challenge'))['challenge']
    gateway.test_clock.now += 301
    assert code(request(gateway, 'login', challenge=challenge, response=hotp(KEY, int(challenge)))) == 'unauthorized'
    assert code(request(gateway, 'login', challenge='1234', response='12')) == 'bad-request'


def test_third_wrong_code_ends_the_board_session_not_the_mailbox(gateway):
    challenge = ok(request(gateway, 'challenge'))['challenge']
    assert wrong_code(gateway, challenge=challenge)['error']['message'] == 'Wrong response.'
    assert wrong_code(gateway)['error']['message'] == 'Wrong response.'
    assert wrong_code(gateway)['error'] == dict(code='ended', message='Three wrong codes. Goodbye.')
    assert code(request(gateway, 'challenge')) == 'ended'
    assert code(request(gateway, 'login', challenge=challenge, response=hotp(KEY, int(challenge)))) == 'ended'
    assert login(gateway, session='s2')


def test_ten_failures_rest_the_mailbox_for_an_hour_across_restarts(gateway, tmp_path):
    for n in range(10):
        wrong_code(gateway, session=f'caller{n // 3}')
    refused = request(gateway, 'challenge', session='owner')['error']
    assert refused == dict(code='unauthorized', message='Mailbox resting after wrong codes; try in 60 min.')
    assert login(gateway, 'W2XYZ')
    restarted = Gateway(gateway.authority.mailboxes, tmp_path, MemoryBackend(), clock=gateway.test_clock)
    gateway.test_clock.now += 3599
    assert request(restarted, 'challenge', session='owner')['error']['message'].endswith('try in 1 min.')
    gateway.test_clock.now += 2
    assert login(restarted, session='owner')
    assert wrong_code(restarted, session='later')['error']['message'] == 'Wrong response.'
    assert login(restarted, session='owner2')


def test_submit_is_idempotent_durable_and_distinct_from_delivery(gateway, tmp_path):
    grant = login(gateway)
    mail = dict(submission_id='draft-1', to='w2xyz-3', subject='Hello', body='Line one\nLine two')
    first = ok(request(gateway, 'submit', grant=grant, **mail))
    assert first['state'] == 'accepted' and len(first['mail_id']) == 12
    assert ok(request(gateway, 'submit', grant=grant, **mail)) == first
    assert code(request(gateway, 'submit', grant=grant, **dict(mail, body='Other'))) == 'conflict'
    status = ok(request(gateway, 'status', grant=grant, mail_id=first['mail_id']))
    assert status == dict(mail_id=first['mail_id'], state='accepted', detail='', to='W2XYZ', subject='Hello')
    reopened = Gateway(gateway.authority.mailboxes, tmp_path, MemoryBackend())
    assert ok(request(reopened, 'submit', grant=login(reopened), **mail)) == first

    gateway.exchange('K1ABC', gateway.spool.accepted())
    assert ok(request(gateway, 'status', grant=grant, mail_id=first['mail_id']))['state'] == 'posted'
    other = login(gateway, 'W2XYZ')
    assert code(request(gateway, 'status', 'W2XYZ', grant=other, mail_id=first['mail_id'])) == 'not-found'
    inbox = ok(request(gateway, 'list', 'W2XYZ', grant=other))
    assert inbox['messages'][0]['mail_id'] == first['mail_id'] and inbox['messages'][0]['from'] == 'K1ABC'


def test_outage_keeps_mail_accepted_with_a_reason(gateway):
    grant = login(gateway)
    gateway.test_backend.down = True
    mail_id = ok(request(gateway, 'submit', grant=grant, submission_id='d', to='W2XYZ', subject='S', body='B'))['mail_id']
    gateway.exchange('K1ABC', gateway.spool.accepted())
    status = ok(request(gateway, 'status', grant=grant, mail_id=mail_id))
    assert status['state'] == 'accepted' and 'Retrying' in status['detail']
    gateway.test_backend.down = False
    gateway.exchange('K1ABC', gateway.spool.accepted())
    assert ok(request(gateway, 'status', grant=grant, mail_id=mail_id))['state'] == 'posted'


def test_submit_validation(gateway):
    grant = login(gateway)
    base = dict(submission_id='v', to='W2XYZ', subject='S', body='B')
    for change in (dict(to='W2XYZ@example.org'), dict(subject=''), dict(subject='x' * 73),
                   dict(subject='a\tb'), dict(body='☃'), dict(body='b' * 2049), dict(submission_id='a b')):
        assert code(request(gateway, 'submit', grant=grant, **dict(base, **change))) == 'bad-request'


def test_recipients_are_the_local_mailboxes_and_the_operator_list(gateway, tmp_path):
    grant = login(gateway)
    base = dict(subject='S', body='B')
    for n, to in enumerate(('ALL', 'SYSOP', 'WINLINK', 'N0CALL')):
        refused = request(gateway, 'submit', grant=grant, submission_id=f'x{n}', to=to, **base)['error']
        assert refused == dict(code='refused', message=f'This board does not forward mail to {to}.')
    assert not gateway.spool.accepted()
    for to in ('W2XYZ', 'K1ABC-4'):
        assert ok(request(gateway, 'submit', grant=grant, submission_id=to, to=to, **base))['state'] == 'accepted'
    listed = Gateway(gateway.authority.mailboxes, tmp_path / 'listed', MemoryBackend(), recipients=('N0CALL',))
    assert ok(request(listed, 'submit', grant=login(listed), submission_id='n', to='n0call-1', **base))


def test_list_pages_and_read_truncates(gateway):
    grant = login(gateway)
    for n in range(12):
        gateway.test_backend.deliver('K1ABC', f'M{n:02d}', 'W2XYZ', f'Subject {n}', 'Body', date=f'2026/12/{n + 1:02d} 00:00')
    gateway.test_backend.deliver('K1ABC', 'BIG', 'W2XYZ', 'Big', 'x' * (READ_BYTES + 5), date='2026/11/01 00:00')
    page = ok(request(gateway, 'list', grant=grant, offset=0, limit=10))
    assert page['total'] == 13 and [m['mail_id'] for m in page['messages'][:2]] == ['M11', 'M10']
    assert 'body' not in page['messages'][0]
    assert code(request(gateway, 'list', grant=grant, limit=11)) == 'bad-request'
    big = ok(request(gateway, 'read', grant=grant, mail_id='BIG'))
    assert big['truncated'] and len(big['body']) == READ_BYTES
    assert code(request(gateway, 'read', grant=grant, mail_id='NOPE')) == 'not-found'
    assert code(request(gateway, 'read', grant=grant, mail_id='../x')) == 'bad-request'


def test_framing_errors_echo_the_request_id(gateway):
    assert json.loads(gateway.handle(b'not json'))['error']['code'] == 'bad-request'
    response = json.loads(gateway.handle(json.dumps(dict(v=2, id='abc', op='list')).encode()))
    assert response['id'] == 'abc' and response['error']['code'] == 'version'
    assert code(request(gateway, 'delete')) == 'bad-request'
    assert code(request(gateway, 'challenge', call='not a call')) == 'bad-request'


def raw(path, data):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(5)
        connection.connect(str(path))
        connection.sendall(data)
        received = b''
        while not received.endswith(b'\n'):
            chunk = connection.recv(4096)
            if not chunk:
                break
            received += chunk
        return json.loads(received)


def test_socket_is_owner_only_and_bounded(gateway, short_dir):
    path = short_dir / 'run' / 'mail.sock'
    gateway.start(path)
    try:
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        line = json.dumps(dict(v=1, id='x1', op='challenge', caller=dict(call='K1ABC', session='s'))) + '\n'
        assert raw(path, line.encode())['result']['mailbox'] == 'K1ABC'
        assert raw(path, b'{' + b' ' * MAX_REQUEST + b'}\n')['error']['code'] == 'bad-request'
    finally:
        gateway.close()
    assert not path.exists()
    loose = short_dir / 'loose'
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    with pytest.raises(ValueError):
        Gateway({}, short_dir / 'state', MemoryBackend()).start(loose / 'mail.sock')


def test_delivery_worker_posts_after_submit(gateway, short_dir):
    gateway.start(short_dir / 'mail.sock')
    try:
        grant = login(gateway)
        mail_id = ok(request(gateway, 'submit', grant=grant, submission_id='w', to='W2XYZ', subject='S', body='B'))['mail_id']
        for _ in range(500):
            if gateway.spool.get(mail_id)['state'] == 'posted':
                break
            time.sleep(.01)
        assert gateway.spool.get(mail_id)['state'] == 'posted'
    finally:
        gateway.close()


def test_delivery_worker_survives_a_failed_round(tmp_path, short_dir):
    class Flaky(MemoryBackend):
        failures = 1

        def posted(self, call, mail_id):
            if self.failures:
                self.failures -= 1
                raise OSError('sent folder unreadable')
            return super().posted(call, mail_id)

    gateway = Gateway({'K1ABC': Mailbox('K1ABC', KEY), 'W2XYZ': Mailbox('W2XYZ', KEY)}, tmp_path, Flaky(),
                      retry_seconds=.05)
    gateway.start(short_dir / 'mail.sock')
    try:
        grant = login(gateway)
        mail_id = ok(request(gateway, 'submit', grant=grant, submission_id='f', to='W2XYZ', subject='S', body='B'))['mail_id']
        for _ in range(500):
            if gateway.spool.get(mail_id)['state'] == 'posted':
                break
            time.sleep(.01)
        assert gateway.spool.get(mail_id)['state'] == 'posted' and not gateway.backend.failures
        assert all(thread.is_alive() for thread in gateway._threads)
    finally:
        gateway.close()


def test_load_requires_owner_only_config(tmp_path):
    path = tmp_path / 'gateway.toml'
    path.write_text(textwrap.dedent(f'''
        socket = "run/mail.sock"
        state = "state"
        pat = "/opt/pat"
        post_office = "127.0.0.1:8010/N0BPQ-10"
        recipients = ["n0call-2"]
        [mailboxes.k1abc-1]
        hotp_secret = "{SECRET.lower()}"
        post_office_password = "local"
    '''))
    os.chmod(path, 0o644)
    with pytest.raises(ValueError, match='chmod 600'):
        load(path)
    os.chmod(path, 0o600)
    settings = load(path)
    assert settings.socket == tmp_path / 'run/mail.sock' and settings.pat == ('/opt/pat',)
    assert settings.mailboxes['K1ABC'].key == KEY and settings.recipients == ('N0CALL',)
    assert 'local' not in repr(settings) and SECRET not in repr(settings)


FAKE_PAT = '''\
import json, os, shutil, sys
from pathlib import Path
args = sys.argv[1:]
mbox = Path(args[args.index('--mbox') + 1])
config = json.loads(Path(args[args.index('--config') + 1]).read_text())
call = config['mycall']
Path(os.environ['XDG_STATE_HOME'], 'argv.json').write_text(json.dumps(dict(args=args, aliases=config['connect_aliases'])))
if os.environ.get('FAKE_PAT_FAIL'):
    sys.exit(1)
for path in (mbox / call / 'out').glob('*.b2f'):
    shutil.move(path, mbox / call / 'sent' / path.name)
'''


def test_pat_backend_uses_the_outbox_and_sent_folders(tmp_path, monkeypatch):
    script = tmp_path / 'pat.py'
    script.write_text(FAKE_PAT)
    mailboxes = {'K1ABC': Mailbox('K1ABC', KEY, 'p@ss word'), 'W2XYZ': Mailbox('W2XYZ', KEY)}
    backend = PatBackend((sys.executable, str(script)), tmp_path / 'pat', '127.0.0.1:8010/N0BPQ-10', mailboxes)
    record = dict(mail_id='ABCDEF234567', to='W2XYZ', subject='Hello', body='One\nTwo', accepted_at=0)
    backend.post('K1ABC', record)
    outbound = tmp_path / 'pat/K1ABC/mbox/K1ABC/out/ABCDEF234567.b2f'
    message = Message.parse(outbound.read_bytes())
    assert (message.mid, message.sender, message.recipients, message.body) == (
        'ABCDEF234567', 'K1ABC', ['W2XYZ'], b'One\r\nTwo')
    assert stat.S_IMODE((tmp_path / 'pat/K1ABC/config.json').stat().st_mode) == 0o600
    assert not backend.posted('K1ABC', 'ABCDEF234567')
    backend.exchange('K1ABC')
    assert backend.posted('K1ABC', 'ABCDEF234567')
    backend.post('K1ABC', record)
    assert not outbound.exists()
    seen = json.loads((tmp_path / 'pat/K1ABC/state/argv.json').read_text())
    assert seen['args'][-2:] == ['connect', 'postoffice']
    assert seen['aliases'] == {'postoffice': 'telnet://K1ABC:p%40ss%20word@127.0.0.1:8010/N0BPQ-10'}
    monkeypatch.setenv('FAKE_PAT_FAIL', '1')
    with pytest.raises(GatewayError, match='exchange failed'):
        backend.exchange('K1ABC')
    with pytest.raises(GatewayError, match='No Post Office login'):
        backend.exchange('W2XYZ')
    mailboxes['K1ABC'] = Mailbox('K1ABC', KEY, 'changed')
    config = json.loads((backend.home('K1ABC') / 'config.json').read_text())
    assert config['connect_aliases'] == {'postoffice': 'telnet://K1ABC:changed@127.0.0.1:8010/N0BPQ-10'}
    assert stat.S_IMODE((tmp_path / 'pat/K1ABC/config.json').stat().st_mode) == 0o600

    inbound = tmp_path / 'pat/K1ABC/mbox/K1ABC/in'
    for mid, day in (('OLDER0000001', 1), ('NEWER0000001', 2)):
        date = datetime(2026, 12, day, 10, tzinfo=timezone.utc)
        (inbound / f'{mid}.b2f').write_bytes(compose('W2XYZ', 'K1ABC', 'Re: ' + mid, 'Reply\n', mid=mid, date=date).render())
    (inbound / 'BROKEN.b2f').write_bytes(b'garbage')
    assert [m['mail_id'] for m in backend.inbox('K1ABC')] == ['NEWER0000001', 'OLDER0000001']
    read = backend.message('K1ABC', 'OLDER0000001')
    assert (read['from'], read['subject'], read['body']) == ('W2XYZ', 'Re: OLDER0000001', 'Reply\n')
    assert backend.message('K1ABC', 'MISSING') is None
