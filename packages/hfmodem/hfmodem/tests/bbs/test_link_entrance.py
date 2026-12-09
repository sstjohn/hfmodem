# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import threading
import time

import pytest

from hfhost import hostapi
from hfhost.link import BUFFER, CONNECTED, DETACHED, DISCONNECTED, OTHER, LinkEvent
from hfmodem.bbs.frontends.link import LinkEntrance


class FakeLink:
    """A modem host that drains every write unless told to hold the evidence."""

    def __init__(self, dialect, *, drains=True):
        self.dialect, self.drains = dialect, drains
        self.subs, self.sent, self.calls = [], [], []
        self.rx = bytearray()
        self.lock = threading.Lock()
        self.connected = False
        self.hangs = False
        self.abort_error = None

    def emit(self, kind, fields=None, raw=None):
        for q in list(self.subs):
            q.put(LinkEvent(kind, 'fake', fields or {}, raw))

    def subscribe(self, q):
        self.subs.append(q)

    def configure(self, mycall):
        self.calls.append(('configure', mycall))

    def set_listen(self, on):
        self.calls.append(('listen', on))

    def attach(self):
        self.calls.append('attach')

    def close(self):
        self.calls.append('close')

    def call_in(self, peer='K1ABC'):
        self.connected = True
        self.emit(CONNECTED, {'peer': peer})

    def drop(self):
        self.connected = False
        self.emit(DISCONNECTED)

    def disconnect(self):
        self.calls.append('disconnect')
        if not self.hangs:
            self.drop()

    def abort(self):
        self.calls.append('abort')
        if self.abort_error is not None:
            raise self.abort_error
        self.drop()

    def send_id(self):
        self.calls.append('send_id')

    def query_state(self):
        return 'IRS' if self.connected else 'DISC'

    def send(self, data, label='', msg_id=None):
        self.sent.append((bytes(data), msg_id))
        if self.drains:
            self.evidence(len(data), msg_id)

    def evidence(self, size, msg_id=None):
        if self.dialect == 'ardop':
            self.emit(BUFFER, {'queue_bytes': size})
            self.emit(BUFFER, {'queue_bytes': 0})
        else:
            for fields in (dict(sent=size, total=size, delivered=False), dict(delivered=True)):
                self.emit(OTHER, {}, {'m': hostapi.SEND_PROGRESS, 'id': msg_id, **fields})

    def feed(self, data):
        with self.lock:
            self.rx += data

    def recv(self, n=None, timeout=30.0, epoch=None, cancel=None):
        with self.lock:
            data, self.rx[:] = bytes(self.rx), b''
        if not data:
            time.sleep(min(timeout, .005))
        return data

    def bump_epoch(self):
        return self.recv(timeout=0)

    def received(self):
        return b''.join(data for data, _ in self.sent).decode('ascii')


def until(predicate, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('condition not reached')


@pytest.fixture
def board(tmp_path):
    from hfmodem.bbs.config import BBSConfig
    from hfmodem.bbs.service import Service
    from hfmodem.station.bbs import StationBBS

    owner = StationBBS(opener=lambda: Service(BBSConfig(state_root=tmp_path / 'state'), games={}))
    entrances = []

    def start(link):
        events = []
        entrance = LinkEntrance(owner, link, 'N0BBS-1', observe=events.append)
        entrances.append(entrance)
        assert entrance.ready.wait(5) and entrance.failure is None
        return entrance, events
    yield start
    for entrance in entrances:
        if entrance.failure is None:
            entrance.close(deadline=time.monotonic() + 5)
    owner.close()


def kinds(events, kind):
    return [event for event in events if event['kind'] == kind]


@pytest.mark.parametrize('dialect', ['ardop', 'hostapi'])
def test_contact_reaches_menu_and_reconnect_gets_a_new_epoch(board, dialect):
    link = FakeLink(dialect)
    entrance, events = board(link)
    assert link.calls == [('configure', 'N0BBS-1'), ('listen', True), 'attach']
    link.call_in()
    until(lambda: 'Main: D doors; ? help' in link.received())
    link.feed(b'?\r')
    until(lambda: len(kinds(events, 'drain')) >= 2)
    link.drop()
    until(lambda: kinds(events, 'down'))
    link.call_in()
    until(lambda: link.received().count('Main: D doors; ? help') == 2)
    assert [event['epoch'] for event in kinds(events, 'up')] == [1, 2]
    if dialect == 'hostapi':
        assert all(msg_id is not None for _, msg_id in link.sent)


@pytest.mark.parametrize('dialect', ['ardop', 'hostapi'])
def test_page_completes_only_on_fresh_evidence(board, dialect):
    link = FakeLink(dialect, drains=False)
    entrance, events = board(link)
    link.call_in()
    until(lambda: link.sent)
    if dialect == 'ardop':
        link.emit(BUFFER, {'queue_bytes': 0})
    else:
        link.emit(OTHER, {}, {'m': hostapi.SEND_PROGRESS, 'id': link.sent[0][1] + 1, 'delivered': True})
    link.feed(b'?\r')
    time.sleep(.3)
    assert len(link.sent) == 1 and not kinds(events, 'drain')
    link.evidence(len(link.sent[0][0]), link.sent[0][1])
    until(lambda: kinds(events, 'drain') and len(link.sent) == 2)


def test_disconnect_zeroed_queue_never_completes_the_old_page(board):
    link = FakeLink('ardop', drains=False)
    entrance, events = board(link)
    link.call_in()
    until(lambda: link.sent)
    link.emit(BUFFER, {'queue_bytes': len(link.sent[0][0])})
    link.drop()
    link.emit(BUFFER, {'queue_bytes': 0})
    until(lambda: kinds(events, 'settled'))
    assert kinds(events, 'settled')[0]['value'] == 'discarded'
    assert not kinds(events, 'drain') and kinds(events, 'down')
    link.call_in()
    until(lambda: len(link.sent) == 2)
    link.evidence(len(link.sent[1][0]))
    until(lambda: kinds(events, 'drain'))
    assert kinds(events, 'drain')[0]['epoch'] == 2


def test_goodbye_drains_then_disconnects(board):
    link = FakeLink('hostapi')
    entrance, events = board(link)
    link.call_in()
    until(lambda: 'Main:' in link.received())
    link.feed(b'G\r\n')
    until(lambda: 'disconnect' in link.calls)
    until(lambda: kinds(events, 'down'))
    assert 'abort' not in link.calls and 'send_id' not in link.calls
    assert len(kinds(events, 'drain')) == len(link.sent)


@pytest.mark.parametrize('abort_error', [None, ConnectionResetError('host gone')])
def test_failed_disconnect_falls_back_to_abort_then_keys_id(board, abort_error):
    link = FakeLink('ardop')
    link.hangs = True
    link.abort_error = abort_error
    entrance, events = board(link)
    entrance.disconnect_s = .2
    link.call_in()
    until(lambda: 'Main:' in link.received())
    link.feed(b'G\r')
    until(lambda: 'send_id' in link.calls)
    assert link.calls[-3:] == ['disconnect', 'abort', 'send_id']
    assert kinds(events, 'down')[0]['value'] == 'disconnect deadline expired'
    assert len(kinds(events, 'abort-failed')) == (abort_error is not None)


def test_detached_host_mid_contact_aborts_then_keys_id(board):
    link = FakeLink('ardop')
    entrance, events = board(link)
    link.call_in()
    until(lambda: 'Main:' in link.received())
    link.emit(DETACHED)
    until(lambda: 'close' in link.calls)
    assert link.calls[-3:] == ['abort', 'send_id', 'close']
    with pytest.raises(RuntimeError, match='retirement failed'):
        entrance.close(deadline=time.monotonic() + 5)


def test_operator_stop_hangs_up_a_contact_before_returning_the_lease(board):
    link = FakeLink('ardop')
    entrance, events = board(link)
    link.call_in()
    until(lambda: 'Main:' in link.received())
    entrance.close(deadline=time.monotonic() + 10)
    assert link.calls[-2:] == ['disconnect', 'close'] and 'abort' not in link.calls


def test_early_bytes_join_the_next_contact_only_while_fresh(board):
    link = FakeLink('hostapi')
    entrance, events = board(link)
    link.feed(b'stale\r')
    time.sleep(1.3)
    link.call_in()
    until(lambda: kinds(events, 'up'))
    link.drop()
    until(lambda: kinds(events, 'down'))
    link.feed(b'?\r')
    time.sleep(.05)
    link.call_in()
    until(lambda: len(kinds(events, 'data')) == 1)
    data = kinds(events, 'data')
    assert data[0]['epoch'] == 2 and bytes.fromhex(data[0]['value']) == b'?\r'
    assert kinds(events, 'discarded')
