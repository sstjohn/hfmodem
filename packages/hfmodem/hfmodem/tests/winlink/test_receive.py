# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive selection through fake CMS sessions; no transport or hardware."""
from types import SimpleNamespace
import threading

import pytest

from hfmodem.winlink import B2FSession, MailClient, compose, write_inbox
from hfmodem.winlink.receive import (ReceivePolicy, TerminalChoice, match_prefixes,
                                     parse_choice, parse_pending, session_options)
from hfmodem.tests.winlink.test_client import _pump


def proposals(*mids):
    lines = [f'FC EM {mid} 100 80 0' for mid in mids]
    checksum = -sum(sum(line.encode()) + 13 for line in lines) & 255
    return ('\r'.join(lines) + f'\rF> {checksum:02X}\r').encode()


def caller(policy=None):
    session = B2FSession('N0CALL', receive=policy)
    session.feed(b'[test-1-B2FHM$]\rN0CMS>\r')
    return session


def test_pending_recorded_line():
    line = ';PM: W9SSJ 69NWV6236KKU 1698 someone@example.test Fwd: lorem!'
    expected = dict(call='W9SSJ', mid='69NWV6236KKU', size=1698,
                    sender='someone@example.test', subject='Fwd: lorem!')
    assert parse_pending(line) == expected
    session = caller(ReceivePolicy(check=True))
    session.feed((line + '\r').encode())
    assert session.pending['69NWV6236KKU'] == expected
    assert parse_pending(';PM: N0CALL ABC bad sender subject') is None


@pytest.mark.parametrize('policy,answer', [(ReceivePolicy(check=True), b'=='),
    (ReceivePolicy(fetch=['SECOND']), b'=Y'), (None, b'++')])
def test_answer_chosen_and_deferred(policy, answer):
    session = caller(policy)
    assert session.feed(proposals('FIRST0000001', 'SECOND000001')).startswith(b'FS ' + answer + b'\r')
    assert not session.failure


def test_prefix_unique_and_ambiguous():
    assert match_prefixes(['sec'], ['FIRST0000001', 'SECOND000001']) == {'SECOND000001'}
    with pytest.raises(ValueError, match='Ambiguous'):
        match_prefixes(['FIRST'], ['FIRST0000001', 'FIRST0000002'])
    session = caller(ReceivePolicy(fetch=['FIRST']))
    assert session.feed(proposals('FIRST0000001', 'FIRST0000002')).startswith(b'FS ==\r')
    assert 'Ambiguous' in session.log_lines[-1]


def test_prefix_ambiguity_across_batches_from_pending():
    session = caller(ReceivePolicy(fetch=['FIRST']))
    session.feed(b';PM: N0CALL FIRST0000001 100 one@example.test first\r'
                 b';PM: N0CALL FIRST0000002 100 two@example.test second\r')
    assert session.feed(proposals('FIRST0000001')).startswith(b'FS =\r')


@pytest.mark.parametrize('text,expected', [('1,3', {0, 2}), ('all', {0, 1, 2}), ('none', set()), ('', set())])
def test_choice_parser(text, expected):
    assert parse_choice(text, 3) == expected


@pytest.mark.parametrize('text', ['0', '4', '1,no', '-1'])
def test_bad_choices(text):
    with pytest.raises(ValueError):
        parse_choice(text, 3)


def test_choose_poll_timeout_defers_without_blocking(monkeypatch):
    now = [0.]
    class Terminal:
        closed = False
        def close(self): self.closed = True
    terminal = Terminal()
    monkeypatch.setattr('hfmodem.winlink.receive.open', lambda *a, **kw: terminal, raising=False)
    monkeypatch.setattr('hfmodem.winlink.receive.select.select', lambda *a: ([], [], []))
    prompt = lambda rows, timeout: TerminalChoice(rows, timeout, clock=lambda: now[0])
    session = caller(ReceivePolicy(choose=True, timeout=60, prompt=prompt))
    sent = []
    client = MailClient(session, sent.append)
    client.on_link_data(proposals('FIRST0000001', 'SECOND000001'))
    assert sent == [] and session.stage == 'choosing messages'
    assert not client.done and sent == []
    assert session.empty_turn() == b''  # no invented on-air keepalive
    now[0] = 60
    assert not client.done
    assert sent == [b'FS ==\rFF\r'] and terminal.closed
    client.on_link_data(b'FF\r')
    assert client.done and sent[-1] == b'FQ\r'


def test_choose_selected_set():
    prompt = lambda rows, timeout: SimpleNamespace(poll=lambda: {0, 2})
    session = caller(ReceivePolicy(choose=True, prompt=prompt))
    assert session.feed(proposals('FIRST0000001', 'SECOND000001', 'THIRD0000001')) == b'FS Y=Y\r'


def test_choose_poll_does_not_hold_client_lock_while_waiting_to_send():
    choice = [None]
    policy = ReceivePolicy(choose=True, prompt=lambda *a: SimpleNamespace(poll=lambda: choice[0]))
    session = caller(policy)
    modem_lock = threading.RLock()
    sending, receiving, received = threading.Event(), threading.Event(), threading.Event()
    sent = []

    def send(data):
        sending.set()
        with modem_lock:
            sent.append(data)

    client = MailClient(session, send)
    client.on_link_data(proposals('FIRST0000001'))
    choice[0] = set()

    def receive():
        with modem_lock:
            receiving.set()
            assert sending.wait(2)
            client.on_link_data(b'\n')
            received.set()

    # Hold the transport before poll attempts its FS send, as receive_frames does.
    callback = threading.Thread(target=receive, daemon=True)
    callback.start()
    assert receiving.wait(2)
    polling = threading.Thread(target=client.poll, daemon=True)
    polling.start()
    polling.join(2)
    callback.join(2)
    assert not polling.is_alive() and not callback.is_alive()
    assert received.is_set() and sent == [b'FS =\rFF\r']


def test_choose_poll_drains_saved_mid_and_partial_resume_decisions():
    choice = [None]
    policy = ReceivePolicy(choose=True, prompt=lambda *a: SimpleNamespace(poll=lambda: choice[0]))
    session = caller(policy)
    session.inbox_store.mids.add('FIRST0000001')
    prefix = b'\0\0' + (100).to_bytes(4, 'little')
    session.inbox_store.partials['SECOND000001'] = prefix
    sent = []
    client = MailClient(session, sent.append)
    client.on_link_data(proposals('FIRST0000001', 'SECOND000001', 'THIRD0000001'))
    assert not sent and session.stage == 'choosing messages'
    choice[0] = {0, 1}
    client.poll()
    assert sent == [b'FS -!6=\r']
    header = b'resume\0' + b'6\0'
    client.on_link_data(bytes((1, len(header))) + header)
    assert sent == [b'FS -!6=\r']
    assert session.partial_block == prefix
    assert session.in_flight[0] == 'SECOND000001'
    assert not session.failure


@pytest.mark.parametrize('policy,count', [(None, 7), (ReceivePolicy(check=True), 0),
                                         (ReceivePolicy(fetch=['MSG000000002', 'MSG000000006']), 2)])
def test_fetch_all_or_selected_closes_and_defers_rest(policy, count, tmp_path):
    messages = [compose('N0CMS', 'N0CALL', str(i), 'body', mid=f'MSG{i:09}') for i in range(7)]
    a = B2FSession('N0CALL', target='N0CMS', receive=policy)
    b = B2FSession('N0CMS', role='answering', outbox=messages)
    _pump(a, b)
    assert a.done and b.done and not a.failure and not b.failure
    assert len(a.inbox) == count
    assert sum(p.status == 'deferred' for p in b.proposals) == 7 - count
    assert all(p.status != 'rejected' for p in b.proposals)
    write_inbox(a, tmp_path)
    if policy and policy.check:
        import json
        record = json.loads((tmp_path / 'pending.json').read_text())
        assert record['complete'] and len(record['messages']) == 7
        assert not list(tmp_path.glob('*.b2f'))


def test_wait_budget_margin():
    options = session_options(SimpleNamespace(mail_receive='{"choose": true, "timeout": 60}',
                                              mail_timeout=120, p3_mail_progress_seconds=40))
    assert options['receive'].timeout == 20
    for timeout in (0, -1, 61, float('nan')):
        with pytest.raises(ValueError):
            ReceivePolicy(choose=True, timeout=timeout)


def test_choose_opens_preserved_terminal_after_session_detach(monkeypatch):
    import io
    opened = []
    def open_terminal(path, *args, **kwargs):
        opened.append(path)
        return io.StringIO('1\n')
    monkeypatch.setattr('hfmodem.winlink.receive.open', open_terminal, raising=False)
    monkeypatch.setattr('hfmodem.winlink.receive.select.select', lambda read, *args: (read, [], []))
    session = caller(ReceivePolicy(choose=True, terminal='/dev/ttys999'))
    assert session.feed(proposals('FIRST0000001', 'SECOND000001')) == b'FS Y=\r'
    assert opened == ['/dev/ttys999']
