# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
import socket
import threading
import time
import uuid

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.mail import GatewayClient, MailError
from hfmodem.bbs.store import Store
from hfmodem.postoffice.gateway import Gateway, Mailbox, Spool, hotp
from hfmodem.tests.bbs.test_core import Clock, Game, drain
from hfmodem.tests.postoffice.test_gateway import KEY, MemoryBackend, short_dir  # noqa: F401


def settle_mail(core):
    for _ in range(3000):
        core.tick()
        if not core.mail.busy and not core._jobs:
            return
        time.sleep(.002)
    pytest.fail('mail request did not complete')


def command(core, sid, text):
    accepted = core.input(sid, uuid.uuid4().hex, text)
    settle_mail(core)
    return accepted, drain(core, sid)


@pytest.fixture
def post_office(short_dir):  # noqa: F811
    backend = MemoryBackend()
    mailboxes = {'K1ABC': Mailbox('K1ABC', KEY), 'W2XYZ': Mailbox('W2XYZ', b'abcdefghijabcdefghij')}
    backend.hold = True
    gateway = Gateway(mailboxes, short_dir / 'po', backend, poll_seconds=3600)
    path = short_dir / 'run' / 'mail.sock'
    gateway.start(path)
    gateway.test_backend, gateway.path = backend, path
    yield gateway
    gateway.close()


@pytest.fixture
def board(tmp_path, post_office):
    clock = Clock()
    store = Store(tmp_path / 'state')
    config = BBSConfig(state_root=store.root, mail_socket=post_office.path)
    core = BBSCore(config, store, games={'game': Game}, clock=clock, utcnow=clock.utc)
    sid = core.open('K1ABC-2')
    drain(core, sid)
    yield core, sid
    core.shutdown()
    settle_mail(core)
    store.close()


def open_mailbox(core, sid):
    _, text = command(core, sid, 'MAIL')
    challenge = text.split('Challenge ')[1][:8]
    return command(core, sid, f'MAIL LOGIN {hotp(KEY, int(challenge))}')


def test_mail_needs_a_configured_gateway(tmp_path):
    store = Store(tmp_path / 'state')
    core = BBSCore(BBSConfig(state_root=store.root), store, clock=Clock())
    sid = core.open('K1ABC')
    drain(core, sid)
    assert command(core, sid, 'MAIL') == (False, 'Mail is not offered on this board.')
    core.shutdown()
    store.close()


def test_callsign_alone_gets_a_challenge_not_a_mailbox(board, post_office):
    core, sid = board
    post_office.test_backend.deliver('K1ABC', 'SECRET000001', 'W2XYZ', 'Private', 'body')
    accepted, text = command(core, sid, 'MAIL')
    assert accepted and 'Mailbox K1ABC. Challenge ' in text and 'Private' not in text
    _, text = command(core, sid, 'MAIL READ 1')
    assert text == 'Mailbox not open. MAIL starts a login.'
    challenge = core.mail.state.challenge
    wrong = f'{(int(hotp(KEY, int(challenge))) + 1) % 10 ** 6:06d}'
    _, text = command(core, sid, f'MAIL LOGIN {wrong}')
    assert text == 'Wrong response.' and core.mail.state.grant is None
    accepted, text = command(core, sid, f'MAIL LOGIN {hotp(KEY, int(challenge))}')
    assert accepted and text.startswith('Mailbox open.') and 'Private' in text


def test_third_wrong_code_hangs_up_through_the_board_close(board):
    core, sid = board
    for n in range(3):
        _, text = command(core, sid, 'MAIL')
        challenge = core.mail.state.challenge
        wrong = f'{(int(hotp(KEY, int(challenge))) + 1) % 10 ** 6:06d}'
        core.input(sid, uuid.uuid4().hex, f'MAIL LOGIN {wrong}')
        settle_mail(core)
        if n < 2:
            assert drain(core, sid) == 'Wrong response.'
    events = core.poll(sid)
    assert [(event.kind, event.text) for event in events] == [('close', 'Three wrong codes. Goodbye.')]
    assert core.session.state == 'closed' and core.mail.state is None


def test_refused_recipient_discards_the_draft(board):
    core, sid = board
    open_mailbox(core, sid)
    command(core, sid, 'MAIL SEND ALL Hello everyone')
    command(core, sid, 'Body')
    _, text = command(core, sid, '.send')
    assert text == 'This board does not forward mail to ALL. Draft discarded.'
    assert len(text.encode()) <= 120 and not core.mail.drafting
    assert command(core, sid, 'M')[0]


def test_list_pages_within_the_terse_budget_and_reads_one(board, post_office):
    core, sid = board
    for n in range(7):
        post_office.test_backend.deliver('K1ABC', f'MID{n:09d}', 'W2XYZ-10', 'A subject that runs long ' * 3,
                                         f'Body {n}', date=f'2026/12/0{n + 1} 08:00')
    _, text = open_mailbox(core, sid)
    listing = text.split('Mailbox open.\n', 1)[1]
    assert listing.startswith('Mail 1-5 of 7') and 'MAIL NEXT' in listing
    assert len(listing.replace('\n', '\r\n').encode()) <= 256
    _, text = command(core, sid, 'MAIL READ 1')
    assert 'From W2XYZ-10 2026/12/07 08:00' in text and 'Body 6' in text
    _, text = command(core, sid, 'MAIL NEXT')
    assert text.startswith('Mail 6-7 of 7') and 'MAIL NEXT' not in text
    _, text = command(core, sid, 'MAIL READ 2')
    assert 'Body 0' in text
    assert command(core, sid, 'MAIL NEXT') == (False, 'No more mail.')


def test_compose_preview_submit_status_and_acceptance_is_not_delivery(board, post_office):
    core, sid = board
    open_mailbox(core, sid)
    assert command(core, sid, 'MAIL SEND W2XYZ Board test')[0]
    assert command(core, sid, 'Hello from the board.')[0]
    assert command(core, sid, '.blank')[0]
    assert command(core, sid, 'G') == (False, 'Draft pending. .cancel before leaving or choosing another service.')
    assert command(core, sid, 'Go well.')[0]
    _, text = command(core, sid, '.preview')
    assert text == 'To: W2XYZ\nSubject: Board test\n\nHello from the board.\n\nGo well.'
    _, text = command(core, sid, '.send')
    assert text.endswith('accepted, not yet delivered. MAIL STATUS checks.')
    mail_id = text.split()[1]
    assert not core.mail.drafting
    _, text = command(core, sid, 'MAIL STATUS')
    assert text.startswith(f'Mail {mail_id} to W2XYZ: accepted.')
    post_office.test_backend.hold = False
    post_office.exchange('K1ABC', post_office.spool.accepted())
    _, text = command(core, sid, f'MAIL STATUS {mail_id}')
    assert text == f'Mail {mail_id} to W2XYZ: posted.'
    assert post_office.test_backend.message('W2XYZ', mail_id)['body'] == 'Hello from the board.\n\nGo well.'


def test_send_retry_after_an_outage_is_the_same_mail(board, post_office):
    core, sid = board
    open_mailbox(core, sid)
    command(core, sid, 'MAIL SEND W2XYZ Retry')
    command(core, sid, 'Body')
    good = core.mail.client
    core.mail.client = GatewayClient(post_office.path.parent / 'absent.sock')
    _, text = command(core, sid, '.send')
    assert text == 'Post Office unavailable. Not confirmed; .send retries the same mail.'
    assert command(core, sid, 'more text') == (False, 'Mail submitted; .send retries it, .cancel discards.')
    key = core.mail.state.draft.key
    core.mail.client = good
    _, text = command(core, sid, '.send')
    mail_id = text.split()[1]
    caller = dict(call='K1ABC', session=sid, entrance='local')
    repeat = good.call('submit', caller, dict(submission_id=key, to='W2XYZ', subject='Retry', body='Body'),
                       grant=core.mail.state.grant)
    assert repeat == dict(mail_id=mail_id, state='accepted')


def test_link_loss_cancels_the_view_not_accepted_mail(board, post_office):
    core, sid = board
    open_mailbox(core, sid)
    command(core, sid, 'MAIL SEND W2XYZ Lost link')
    command(core, sid, 'Body')
    mail_id = Spool.mail_id('K1ABC', core.mail.state.draft.key)
    core.input(sid, uuid.uuid4().hex, '.send')
    core.close(sid, 'link lost')
    for _ in range(500):
        if post_office.spool.get(mail_id):
            break
        time.sleep(.01)
    settle_mail(core)
    assert post_office.spool.get(mail_id)['subject'] == 'Lost link'
    assert core.mail.state is None and not core.mail.busy
    sid = core.open('K1ABC')
    drain(core, sid)
    assert command(core, sid, 'MAIL READ 1')[1] == 'Mailbox not open. MAIL starts a login.'


def test_gateway_down_or_hung_leaves_the_board_usable(board, post_office, short_dir):  # noqa: F811
    core, sid = board
    post_office.close()
    assert command(core, sid, 'MAIL') == (True, 'Post Office unavailable. The board is unaffected.')
    assert 'Doors' in command(core, sid, 'D')[1]
    assert command(core, sid, 'Q')[0]

    hung = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    hung.bind(str(short_dir / 'hung.sock'))
    hung.listen(1)
    try:
        core.mail.client = GatewayClient(short_dir / 'hung.sock', timeout=1)
        started = time.monotonic()
        assert core.input(sid, uuid.uuid4().hex, 'MAIL')
        assert core.mail.busy
        assert core.input(sid, uuid.uuid4().hex, 'D')
        doors = drain(core, sid)
        assert not core.input(sid, uuid.uuid4().hex, 'MAIL LIST')
        assert drain(core, sid) == 'Mail request pending; wait for its answer.'
        assert 'Doors' in doors and time.monotonic() - started < .8
        settle_mail(core)
        assert drain(core, sid) == 'Post Office unavailable. The board is unaffected.'
        assert time.monotonic() - started < 3
        _, text = command(core, sid, '1')
        assert 'A room.' in text
    finally:
        hung.close()


def test_mail_draft_holds_the_caller_in_the_lobby(board):
    core, sid = board
    open_mailbox(core, sid)
    command(core, sid, 'MAIL SEND W2XYZ Draft')
    assert core.mail.drafting
    assert command(core, sid, 'BBS GOODBYE') == (False, 'Draft pending. .cancel before leaving or choosing another service.')
    assert command(core, sid, '.cancel') == (True, 'Mail draft discarded.')
    assert command(core, sid, 'M')[0]


def test_a_socket_path_past_the_unix_limit_still_serves_the_board(tmp_path):
    path = tmp_path / ('d' * 100) / 'mail.sock'
    gateway = Gateway({'K1ABC': Mailbox('K1ABC', KEY)}, tmp_path / 'po', MemoryBackend(), poll_seconds=3600)
    gateway.start(path)
    try:
        assert path.is_socket()
        assert GatewayClient(path).call('challenge', dict(call='K1ABC', session='s'))['mailbox'] == 'K1ABC'
    finally:
        gateway.close()
    assert not path.exists()


def test_client_refuses_unreadable_or_mismatched_replies(short_dir):  # noqa: F811
    path = short_dir / 'odd.sock'
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(2)
    replies = [b'garbage\n', json.dumps(dict(v=1, id='other', ok=True, result={})).encode() + b'\n']

    def serve():
        for reply in replies:
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(reply)
    worker = threading.Thread(target=serve)
    worker.start()
    try:
        for _ in replies:
            with pytest.raises(MailError, match='unreadable'):
                GatewayClient(path).call('challenge', dict(call='K1ABC', session='s'))
    finally:
        worker.join(5)
        listener.close()
