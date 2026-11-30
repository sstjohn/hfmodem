# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
import time

import pytest

from hfmodem.bbs.config import BBSConfig, Limits
from hfmodem.bbs.model import BusyError
from hfmodem.bbs.service import Service
from hfmodem.bbs.frontends import stream as stream_module
from hfmodem.bbs.frontends.stream import Drain, StreamPump, TOO_LONG, TYPED_AHEAD


class Writer:
    def __init__(self):
        self.data = bytearray()
        self.sent = bytearray()
        self.limit = 7
        self.sequence = 0
        self.allow_drain = True
        self.aborted = []

    def begin(self, token, output_id, size):
        self.data.clear()

    def write(self, token, output_id, data):
        n = min(self.limit, len(data))
        self.data.extend(data[:n])
        self.sent.extend(data[:n])
        return n

    def drain(self, token, output_id):
        if self.allow_drain:
            self.sequence += 1
            return Drain(token, output_id, len(self.data), len(self.data), self.sequence)

    def abort(self, token, reason):
        self.aborted.append((token, reason))


@pytest.fixture
def stream(tmp_path):
    with Service(BBSConfig(state_root=tmp_path), games={}) as service:
        writer = Writer()
        pump = StreamPump(service.core, writer)
        pump.up('ptc', 1, 'K1ABC-1', {'utf8': True})
        yield pump, writer


def settled(pump):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        pump.tick()
        s = pump.core.session
        if not pump.core._jobs and not s.pending and not s.outstanding and not pump.lines:
            return
        time.sleep(.001)
    pytest.fail('stream did not settle')


def test_split_crlf_utf8_and_editing(stream):
    pump, _ = stream
    token = pump.token
    for chunk in (b'caf\xc3', b'\xa9\r', b'\nD\rX\x08Y\x7fZ\n', b'\r', b'\n'):
        pump.receive(token, chunk)
    assert [line.raw for line in pump.lines] == ['café'.encode(), b'D', b'Z', b'']
    pump.lines.clear()
    pump.receive(token, 'é'.encode() + b'\x08A\n')
    assert [line.raw for line in pump.lines] == [b'A']


def test_256_accepted_257_discards_whole_line_with_notice_keeps_session(stream):
    pump, writer = stream
    token = pump.token
    pump.receive(token, b'a' * 256 + b'\r\n' + b'b' * 257)
    assert [line.raw for line in pump.lines] == [b'a' * 256]
    assert pump.discard and not pump.partial
    pump.receive(token, b'\x08discard\nD\n')
    assert [line.raw for line in pump.lines] == [b'a' * 256, b'D']
    settled(pump)
    assert writer.sent.count(TOO_LONG.encode()) == 1
    assert pump.token == token and pump.core.session.view == 'doors'


def test_flood_bounds_and_invalid_encoding_notify_once(stream):
    pump, writer = stream
    pump.receive(pump.token, (b'x' * 256 + b'\n') * 10000 + b'z' * 10000)
    assert len(pump.lines) == 4
    assert sum(map(len, pump.lines)) == 1024
    assert not pump.partial and pump.discard
    pump.lines.clear()
    pump.receive(pump.token, b'\nD\n\xff\n')
    settled(pump)
    assert pump.token is not None
    assert writer.sent.count(TYPED_AHEAD.encode()) == 1
    assert writer.sent.count(b'Command is not valid UTF-8 text.') == 1


def test_partial_writes_correlated_drain_and_stale_ids(stream):
    pump, writer = stream
    writer.allow_drain = False
    end = time.monotonic() + 2
    while not pump.event and time.monotonic() < end:
        pump.tick()
        time.sleep(.001)
    event, token = pump.event, pump.token
    payload = pump.pending
    evidence = Drain(token, event.output_id, len(payload), len(payload), 1)
    assert not pump.drained(token, event.output_id, evidence)
    while pump.offset < len(payload):
        pump.tick()
    assert bytes(writer.data) == payload
    assert b'\r\n' in payload and len(payload) <= 512
    assert not pump.drained(replace(token, epoch=0), event.output_id, evidence)
    assert not pump.drained(token, 'stale', evidence)
    assert not pump.drained(token, event.output_id, replace(evidence, confirmed=0))
    assert pump.drained(token, event.output_id, evidence)
    assert not pump.drained(token, event.output_id, evidence)


def test_epoch_fence_busy_and_reconnect(stream):
    pump, writer = stream
    settled(pump)
    old = pump.token
    with pytest.raises(BusyError):
        pump.up('other', 2, 'K2ABC')
    pump.receive(old, b'partial')
    assert pump.down(old)
    assert not pump.receive(old, b'D\n')
    new = pump.up('ptc', 2, 'K1ABC-2')
    assert new != old and not pump.partial and not pump.lines
    assert not pump.down(old)
    assert not pump.submit(old, 'late', 'D')
    settled(pump)
    assert pump.core.session.callsign == 'K1ABC'
    assert writer.aborted[0][0] == old


def test_deadline_ticks_during_stalled_writer(stream, monkeypatch):
    pump, writer = stream
    monkeypatch.setattr(stream_module, 'GOODBYE_S', 0)
    now = [100.0]
    pump.core.clock = lambda: now[0]
    s = pump.core.session
    s.connection.limits = Limits(idle_seconds=1, connection_seconds=2)
    s.connection.started = 100
    writer.limit = 0
    now[0] += 10000
    pump.tick()
    assert pump.core.session.state == 'closed'
    pump.tick()
    assert pump.token is None and writer.aborted


def test_empty_enter_repeat_and_duplicate_input(stream, monkeypatch):
    pump, _ = stream
    settled(pump)
    actions = []
    original = pump.core.input
    def record(sid, iid, action):
        actions.append(action)
        return original(sid, iid, action)
    monkeypatch.setattr(pump.core, 'input', record)
    pump.receive(pump.token, b'\r\nREPEAT\r\nBBS ENTER\r\n')
    settled(pump)
    assert actions == ['BBS MORE', 'BBS REPEAT']  # ENTER arrived without a game request.
    assert pump.submit(pump.token, 'duplicate', 'D')
    assert not pump.submit(pump.token, 'duplicate', 'D')


def test_invalidated_door_output_cannot_continue_writing(stream):
    pump, writer = stream
    writer.limit = 0
    end = time.monotonic() + 2
    while pump.event is None and time.monotonic() < end:
        pump.tick()
        time.sleep(.001)
    pump.core.session.outstanding = replace(pump.event, run_id='new-run')
    pump.tick()
    assert pump.token is None and not writer.data


def test_utf8_ingress_is_independent_of_ascii_output(stream, monkeypatch):
    pump, writer = stream
    settled(pump)
    pump.encoding = 'ascii'
    received = []
    monkeypatch.setattr(pump, 'submit', lambda token, iid, line: received.append(line))
    pump.receive(pump.token, 'café\nD\n'.encode())
    settled(pump)
    assert received == ['café', 'D']
    assert b'Command is not plain ASCII text.' not in writer.sent


def test_board_goodbye_drains_before_link_down(stream):
    pump, writer = stream
    settled(pump)
    token = pump.token
    pump.receive(token, b'G\r\n')
    end = time.monotonic() + 3
    while pump.token is not None and time.monotonic() < end:
        pump.tick()
        time.sleep(.001)
    assert pump.token is None and writer.sent.endswith(b'goodbye\r\n')
    assert writer.aborted == [(token, 'goodbye')]


def test_undrained_goodbye_ends_at_deadline(stream, monkeypatch):
    pump, writer = stream
    settled(pump)
    token = pump.token
    monkeypatch.setattr(stream_module, 'GOODBYE_S', 0)
    writer.allow_drain = False
    pump.receive(token, b'G\r\n')
    end = time.monotonic() + 3
    while pump.token is not None and time.monotonic() < end:
        pump.tick()
        time.sleep(.001)
    assert writer.aborted == [(token, 'goodbye deadline expired')]


def test_page_over_wire_limit_hangs_up(stream):
    pump, writer = stream
    token = pump.token
    pump.page_bytes = 10
    end = time.monotonic() + 3
    while pump.token is not None and time.monotonic() < end:
        pump.tick()
        time.sleep(.001)
    assert pump.token is None and writer.aborted == [(token, 'wire page limit exceeded')]


@pytest.mark.parametrize('command', [b'G', b'EXIT'])
def test_classic_stream_goodbye_delivers_summary_and_retains_reason(stream, command):
    pump, writer = stream
    settled(pump)
    token = pump.token
    pump.core.session.prefs['expert'] = False
    pump.receive(token, command + b'\r\n')
    end = time.monotonic() + 3
    while pump.token is not None and time.monotonic() < end:
        pump.tick()
        time.sleep(.001)
    assert pump.token is None
    assert b'Goodbye, K1ABC.\r\nSession:' in writer.sent
    assert b'doors: 0 sec.\r\n73.\r\n' in writer.sent
    assert writer.aborted == [(token, 'goodbye' if command == b'G' else 'exit')]
