# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json

import pytest

from hfmodem.station.client import Client, ClientError
from hfmodem.station.chat_transport import TokenBucket
from hfmodem.station.service import ReadBusy, Service


@pytest.fixture
def service(tmp_path):
    config = tmp_path / 'station.toml'
    config.write_text('[station]\n')
    result = Service(config, port=0)
    yield result
    result.close()


def command(kind='own', id='start', **fields):
    return {'kind': kind, 'id': id, 'client': 'client', 'args': {}, **fields}


def test_direct_envelope_size_cannot_bypass_http_limit(service):
    with pytest.raises(ValueError, match='4096'):
        service.submit(command(args={'text': '\x00' * 1000}))
    assert service.events.seq == 0 and service.commands.empty()


def test_bulk_reads_share_concurrency_and_actual_utf8_budget(service):
    service._bulk_budget = TokenBucket.bulk(clock=lambda: 0)
    service._result(command(), 'done', detail='😀')
    query = {'incarnation': [service.incarnation], 'client': ['client'], 'id': ['start']}
    body = service.read_bulk('/commands/result', query)
    assert body == json.dumps(json.loads(body), ensure_ascii=False, separators=(',', ':')).encode()
    assert service._bulk_budget.retry_after(service._bulk_budget.burst) > 0
    with pytest.raises(ReadBusy):
        service.read_bulk('/commands/result', query)
    service._bulk_budget = TokenBucket.bulk(clock=lambda: 0)
    assert service._bulk_lock.acquire(False)
    try:
        with pytest.raises(ReadBusy):
            service.read_bulk('/commands/result', query)
    finally:
        service._bulk_lock.release()


def test_terminal_result_get_identity_and_subscriber_limit(service):
    service._result(command(), 'failed', reason='startup-failed')
    query = {'incarnation': [service.incarnation], 'client': ['client'], 'id': ['start']}
    assert json.loads(service.read_bulk('/commands/result', query))['result']['reason'] == 'startup-failed'
    assert [service._sse_slots.acquire(False) for _ in range(8)] == [True] * 8
    assert not service._sse_slots.acquire(False)
    for _ in range(8):
        service._sse_slots.release()


def test_client_resolves_gap_from_terminal_lookup_without_retry(monkeypatch):
    client = object.__new__(Client)
    client.client_id, client.timeout, client.snapshot = 'client', 2, None
    calls = []
    def request(method, path, body=None, **kwargs):
        calls.append((method, path))
        if method == 'POST':
            return {'id': 'start', 'seq': 1, 'incarnation': 'inc'}
        return {'status': 'found', 'result': {'id': 'start', 'client': 'client', 'state': 'done'}}
    monkeypatch.setattr(client, '_json', request)
    def events(*args, **kwargs):
        yield {'type': 'gap'}
    monkeypatch.setattr(client, 'events', events)
    assert client.command('release', command_id='start', wait=True)['state'] == 'done'
    assert [method for method, _ in calls] == ['POST', 'GET']
    assert 'incarnation=inc' in calls[-1][1]
    monkeypatch.setattr(client, 'command_result', lambda *a, **k: {'status': 'expired'})
    with pytest.raises(ClientError, match='outcome unknown'):
        client.command('release', command_id='start', wait=True)


def test_client_waits_past_gap_before_terminal_result_exists(monkeypatch):
    client = object.__new__(Client)
    client.client_id, client.timeout, client.snapshot = 'client', 2, None
    posts = []
    def request(*args, **kwargs):
        posts.append(args)
        return {'id': 'pending', 'seq': 1, 'incarnation': 'inc'}
    monkeypatch.setattr(client, '_json', request)
    monkeypatch.setattr(client, 'command_result', lambda *a, **k: {'status': 'expired'})
    def events(*args, **kwargs):
        yield {'type': 'gap'}
        yield {'type': 'command', 'data': {'id': 'pending', 'state': 'running'}}
        yield {'type': 'command', 'data': {'id': 'pending', 'state': 'done'}}
    monkeypatch.setattr(client, 'events', events)
    assert client.command('release', command_id='pending', wait=True)['state'] == 'done'
    assert len(posts) == 1
