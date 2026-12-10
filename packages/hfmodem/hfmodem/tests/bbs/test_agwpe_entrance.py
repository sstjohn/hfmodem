# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The AGWPE entrance against the real RPR host and AX.25 engines, with RF replaced by a wire."""
import queue
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from hfmodem.ax25.connected import Connection, State, callsign
from hfmodem.ax25.frame import parse
from hfmodem.bbs.frontends.agwpe import AgwpeEntrance
from hfmodem.brubru.host.agwpe import Decoder
from hfmodem.brubru.host.connected_server import AgwServer
from hfmodem.brubru.host.runtime import PacketRuntime
from hfmodem.station.arbiter import RequestState

BOARD = 'N0BBS-1'


class Wire:
    """The board's RPR lane and a caller's AX.25 engine joined without a channel."""

    def __init__(self, caller='K1ABC-7'):
        self.host = self.packet_engine = None
        self.txdelay, self.level, self.drive_scale = 100, 0, 1.
        self.access = SimpleNamespace(persistence=32, slot_ms=10, _lock=threading.Lock())
        self._condition = threading.Condition()
        self.board_frames = []
        self.lost = lambda frame: False
        self.inbox = queue.Queue()
        self.actions = queue.Queue()
        self.received = bytearray()
        self.stop = threading.Event()
        self.callers = {}
        self.caller = self.add(caller)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def add(self, call):
        engine = Connection(call, lambda raw: self.host.send_frame(raw) or True,
                            receive=self.received.extend)
        engine.t2 = .1
        self.callers[call] = engine
        return engine

    def enqueue(self, frame):
        self.board_frames.append(frame)
        if not self.lost(frame):
            self.inbox.put(frame)
        return SimpleNamespace(frame=frame, completion=('sent', ''), state=RequestState())

    def drop_pending(self):
        pass

    def do(self, action):
        """Run on the wire thread, which owns the caller engines."""
        done = Future()
        self.actions.put((action, done))
        return done.result(5)

    def _run(self):
        while not self.stop.wait(.005):
            while not self.actions.empty():
                action, done = self.actions.get()
                try:
                    done.set_result(action())
                except Exception as error:
                    done.set_exception(error)
            while not self.inbox.empty():
                frame = self.inbox.get()
                for engine in list(self.callers.values()):
                    engine.on_frame(frame)
            for engine in list(self.callers.values()):
                engine.tick()

    def text(self):
        return self.received.decode('ascii', 'replace')


def until(predicate, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('condition not reached')


def kinds(events, kind):
    return [event for event in events if event['kind'] == kind]


@pytest.fixture
def board(tmp_path):
    from hfmodem.bbs.config import BBSConfig
    from hfmodem.bbs.service import Service
    from hfmodem.station.bbs import StationBBS

    owner = StationBBS(opener=lambda: Service(BBSConfig(state_root=tmp_path / 'state'), games={}))
    wire = Wire()
    runtime = PacketRuntime(wire, mycall='NOCALL')
    server = AgwServer(runtime, port=0)
    server.start()
    events = []
    entrance = AgwpeEntrance(owner, '127.0.0.1', server.port, BOARD, observe=events.append)
    assert entrance.ready.wait(5) and entrance.failure is None
    yield SimpleNamespace(entrance=entrance, events=events, wire=wire, runtime=runtime, owner=owner)
    try:
        entrance.close(deadline=time.monotonic() + 5)
    finally:
        wire.stop.set()
        server.stop()
        owner.close()


def test_addressed_caller_reaches_the_menu_as_its_canonical_player(board):
    caller = board.wire.caller
    board.wire.do(lambda: caller.connect(BOARD))
    until(lambda: 'Main: D doors; ? help' in board.wire.text())
    until(lambda: kinds(board.events, 'drain'))
    assert kinds(board.events, 'up')[0]['value'] == 'K1ABC-7'
    session = board.entrance.pump.core.session
    assert session.peer == 'K1ABC-7' and session.callsign == 'K1ABC'
    settled = kinds(board.events, 'settled')[0]
    counts = [e['value'] for e in kinds(board.events, 'outstanding') if e['output_id'] == settled['output_id']]
    assert counts[0] > 0 and counts[-1] == 0 and settled['value'] == 'drained'
    board.wire.do(lambda: caller.write(b'?\r'))
    until(lambda: len(kinds(board.events, 'drain')) >= 2)


def test_the_host_reads_each_page_with_its_outstanding_query(board):
    feed, reads = board.runtime.feed, []

    def record(attachment, data):
        reads.append([packet.kind for packet in Decoder().feed(data)])
        return feed(attachment, data)

    # Read apart, the caller could acknowledge the page before the query is answered.
    board.runtime.feed = record
    board.wire.do(lambda: board.wire.caller.connect(BOARD))
    until(lambda: kinds(board.events, 'drain'))
    pages = [read for read in reads if 'D' in read]
    assert pages and all(read[-2:] == ['D', 'y'] for read in pages)
    assert [e['value'] for e in kinds(board.events, 'settled')] == ['drained']


def test_a_query_read_apart_from_its_page_still_drains(board):
    runtime, feed, decoder = board.runtime, board.runtime.feed, Decoder()

    def apart(attachment, data):
        # A page larger than one host read can leave its query for the next, answered after the acknowledgement.
        for packet in decoder.feed(data):
            if packet.kind == 'y':
                until(lambda: not runtime.engine.outstanding_frames, 5)
            feed(attachment, packet.encode())

    runtime.feed = apart
    board.wire.do(lambda: board.wire.caller.connect(BOARD))
    until(lambda: kinds(board.events, 'drain'))
    settled = kinds(board.events, 'settled')[0]
    counts = [e['value'] for e in kinds(board.events, 'outstanding') if e['output_id'] == settled['output_id']]
    assert counts == [0] and settled['value'] == 'drained'
    assert not kinds(board.events, 'disconnect')


def test_unacknowledged_page_never_drains_and_a_disconnect_discards_it(board):
    wire = board.wire
    wire.lost = lambda frame: parse(frame).control & 1 == 0
    wire.do(lambda: wire.caller.connect(BOARD))
    until(lambda: kinds(board.events, 'sent'))
    until(lambda: len(kinds(board.events, 'outstanding')) >= 3)
    assert all(e['value'] > 0 for e in kinds(board.events, 'outstanding'))
    assert not kinds(board.events, 'drain')
    wire.do(wire.caller.disconnect)
    until(lambda: kinds(board.events, 'down'))
    assert [e['value'] for e in kinds(board.events, 'settled')] == ['discarded']
    assert not kinds(board.events, 'drain')


def test_ui_frames_and_other_addressees_never_open_a_caller(board):
    wire = board.wire
    wire.do(lambda: wire.caller.unproto(BOARD, b'D\r'))
    wire.do(lambda: wire.add('K2XYZ').connect('N0BBS-2'))
    time.sleep(1)
    assert not kinds(board.events, 'up') and not kinds(board.events, 'data')
    # The board stays silent: not even a DM to a station that called someone else.
    assert not wire.board_frames


def test_goodbye_drains_then_the_board_keys_its_disconnect(board):
    wire = board.wire
    wire.do(lambda: wire.caller.connect(BOARD))
    until(lambda: 'Main:' in wire.text())
    wire.do(lambda: wire.caller.write(b'G\r'))
    until(lambda: kinds(board.events, 'down'))
    assert kinds(board.events, 'down')[0]['value'] == 'link disconnected'
    assert kinds(board.events, 'disconnect') and not kinds(board.events, 'abort')
    last = parse(wire.board_frames[-1])
    # The board's last frame of the contact names it: DISC, its station ID on this path.
    assert callsign(last.addresses[1]) == BOARD and last.control & 0xEF == 0x43
    assert wire.caller.state is State.DISCONNECTED


def test_unanswered_disconnect_falls_back_to_abort(board):
    wire = board.wire
    board.entrance.disconnect_s = .5
    wire.do(lambda: wire.caller.connect(BOARD))
    until(lambda: 'Main:' in wire.text())
    until(lambda: kinds(board.events, 'drain'))
    wire.do(lambda: wire.caller.write(b'G\r'))
    until(lambda: 'goodbye' in wire.text().lower())
    wire.lost = lambda frame: True
    until(lambda: kinds(board.events, 'down'))
    assert kinds(board.events, 'abort')
    assert kinds(board.events, 'down')[0]['value'] == 'disconnect deadline expired'
    until(lambda: not board.runtime.engine.active)


def test_operator_stop_hangs_up_before_returning_the_lease(board):
    wire = board.wire
    wire.do(lambda: wire.caller.connect(BOARD))
    until(lambda: 'Main:' in wire.text())
    until(lambda: kinds(board.events, 'drain'))
    board.entrance.close(deadline=time.monotonic() + 10)
    assert kinds(board.events, 'down') and not kinds(board.events, 'abort')
    until(lambda: wire.caller.state is State.DISCONNECTED)
