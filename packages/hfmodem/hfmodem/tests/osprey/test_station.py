# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from collections import deque
import multiprocessing
import os
import signal
from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import childproc
from hfmodem.core.rates import CARD_RATE_HZ as CARD
from hfmodem.core.resample import for_card
from hfmodem.osprey import coding, words
from hfmodem.osprey.frames import Control
from hfmodem.osprey.link import Burst
from hfmodem.osprey.modem import WAVEFORMS, Waveform
from hfmodem.osprey.profile import CONTROL, LADDERS
from hfmodem.osprey.sequences import patterns
from hfmodem.osprey.station_runtime import MercuryRuntime
from hfmodem.station.link import OspreyLink


class Contact:
    receive_boundary = (0, 0)
    token = None
    free = True

    def __init__(self):
        self.closings = []      # who ended each contact, as the arbiter is told

    def admit(self, **binding):
        if self.free:
            self.token = self.token or object()
        return self.free

    def release_if(self, idle, *, peer_closed=None):
        if self.token is not None and idle():
            self.closings.append(peer_closed)
            self.close()

    def close(self):
        self.token = None


class Observer:
    def __init__(self):
        self.events = []
        self.data = bytearray()

    def modem_data_received(self, blob):
        self.data.extend(blob)

    def __getattr__(self, name):
        return lambda *args: self.events.append((name, *args))


class Station:
    def __init__(self, call):
        self.sent = deque()
        self.runtime = MercuryRuntime(self.emit, contact=Contact())
        self.runtime.state.prepare()
        self.runtime.ready.set()
        self.modem = self.runtime.attach()
        self.host = Observer()
        self.modem.start(self.host)
        self.modem.set_bandwidth("500")
        self.modem.set_mycall([call])
        self.modem.set_listen(True)

    def emit(self, audio, bandwidth, latest, responding, on_ptt, **kw):
        start = round(self.runtime.now*CARD)
        assert bandwidth == 500 and (latest is None or start <= latest)
        on_ptt(True)
        self.sent.append((start, for_card(audio, 8000)))
        on_ptt(False)
        return start+6*len(audio), None

    def send_to(self, peer):
        when = self.runtime.state.when
        assert when < 1000
        self.runtime.step(round(when*CARD), np.zeros(96))
        at, samples = self.sent.popleft()
        peer.runtime.step(at, samples)


def test_runtime():
    a, b = Station("N0CALL"), Station("W1AW")
    a.runtime.contact.free = False
    with pytest.raises(ValueError):
        a.modem.connect("N0CALL", "W1AW")
    a.runtime.contact.free = True
    a.modem.connect("N0CALL", "W1AW")
    a.send_to(b)
    b.send_to(a)
    assert a.modem.connected
    a.modem.transmit(b"3 BBS")
    assert a.modem.unacknowledged == 5 and a.modem.room == 65536-5
    a.send_to(b)
    assert b.modem.connected and b.host.data == b"3 BBS"
    b.modem.reply(b"7 Welcome")
    for _ in range(5):
        b.send_to(a)
        if a.host.data:
            break
        a.send_to(b)
    assert a.host.data == b"7 Welcome"
    a.modem.disconnect()
    for _ in range(10):
        if not a.runtime.active:
            break
        (b if b.runtime.state.when < a.runtime.state.when else a).send_to(
            a if b.runtime.state.when < a.runtime.state.when else b)
    said = [[args for name, *args in station.host.events if name == "modem_told"] for station in (a, b)]
    assert said[0][0] == ["tx", "call W1AW, 190 Hz QPSK 1/3, 3.6 s"]
    assert said[0][1][1].startswith("accepts the call, 190 Hz QPSK 1/3, 3.6 s, ")
    assert any(way == "tx" and text.startswith("data, ") and "1 part" in text for way, text in said[0])
    assert any(way == "rx" and text.startswith("data, ") and ", 5 bytes" in text for way, text in said[1])
    assert any(way == "rx" and "hears us at " in text and "has all we sent" in text for way, text in said[0])
    assert ["link", "closed by us"] in said[0] and ["link", "closed by N0CALL"] in said[1]
    assert (a.runtime.contact.closings, b.runtime.contact.closings) == ([False], [True])
    for station in a, b:
        assert not station.runtime.active
        assert station.host.events[-2:] == [("modem_over", True, 0), ("modem_disconnected",)]
        assert station.runtime.contact.token is None
        station.modem.stop()


def told(station):
    return [tuple(args) for name, *args in station.host.events if name == "modem_told"]


def test_short_tones_are_shown_as_answers():
    a, b = Station("N0CALL"), Station("W1AW")
    a.modem.connect("N0CALL", "W1AW")
    a.send_to(b)
    b.send_to(a)
    a.modem.transmit(b"3 BBS")
    while not a.runtime.state.last_round:
        a.send_to(b)
        if not a.runtime.state.last_round:
            b.send_to(a)
    peer = b.runtime.state
    ack = tuple(patterns(peer.seed, peer.waves[CONTROL].tables)[0])
    peer.linked_burst = lambda: Burst(peer.pattern_mode, (), pattern=ack)
    b.send_to(a)
    line = "answer, 500 Hz short tones: carry on with new data at this speed"
    assert told(b)[-1] == ("tx", line + " ack=5+0")
    assert told(a)[-1] == ("rx", line + " ack=0")
    for station in a, b:
        station.modem.stop()


def test_the_receipt_in_a_reply_precedes_the_data_that_queues_more_bytes():
    runtime = MercuryRuntime(None, contact=Contact())
    state = runtime.state
    state.tx = SimpleNamespace(window={0: object()}, left=81)

    def reply(*args):
        state.tx.left = 0
        state.events.extend([("buffer", 0), ("data_received", b"FS +\r")])

    state.heard = reply
    runtime._hear(CONTROL, SimpleNamespace(payload=b"", snr=10), 0.)
    assert list(state.events) == [("arrived", 0), ("buffer", 0), ("data_received", b"FS +\r")]


def test_pieces_that_arrive_are_reported_before_their_block_is_whole():
    a, b = Station("N0CALL"), Station("W1AW")
    a.modem.connect("N0CALL", "W1AW")
    a.send_to(b)
    b.send_to(a)
    a.modem.transmit(bytes(6000))
    for _ in range(3):
        a.send_to(b)
        b.send_to(a)
    left = [args[0] for name, *args in a.host.events if name == "modem_arrived"]
    held = [args[0] for name, *args in a.host.events if name == "modem_buffer"]
    assert any(line.endswith(f' ack={6000 - left[-1]}') for way, line in told(a) if way == 'rx')
    assert left == sorted(left, reverse=True) and 0 < left[-1] < 6000 == held[-1] == a.modem.unacknowledged
    for station in a, b:
        station.modem.stop()


def test_a_narrower_answer_is_told():
    said = lambda bandwidth: words.accepts(SimpleNamespace(active=True, bandwidth=bandwidth, width=2300))
    assert said(2300) == "accepts the call"
    assert said(500) == "accepts the call at 500 Hz, narrower than our 2300"


def test_an_acknowledgement_that_asks_for_nothing_expects_no_reply():
    a = SimpleNamespace(state="linked", ladder=LADDERS[500])
    burst = lambda **kw: Burst(CONTROL, (Control(0, snr=9, **kw).pack(),), 0xc03c)
    assert words.sent(a, burst(rung=0, count=0)).endswith(": got it, asks for nothing")
    assert words.asks(a, burst(rung=0, count=0)) is None
    assert words.asks(a, burst(rung=1, count=2)) == "request"
    assert words.waveform("PSKC").startswith("1400 Hz ")


def test_an_unanswered_call_says_so():
    a, b = Station("N0CALL"), Station("W1AW")
    a.modem.connect("N0CALL", "W1AW")
    for _ in range(2):
        a.runtime.step(round(a.runtime.state.when*CARD), np.zeros(96))
    told = [args for name, *args in a.host.events if name == "modem_told"]
    assert [text.split(",")[0] for _, text in told] == ["call W1AW", "no answer to our call", "call W1AW"]
    for station in a, b:
        station.modem.stop()


def test_aborted_link_reports_pending_bytes_before_disconnect():
    caller, peer = Station("N0CALL"), Station("W1AW")
    caller.modem.connect("N0CALL", "W1AW")
    caller.send_to(peer)
    peer.send_to(caller)
    caller.modem.transmit(b"unsent")
    caller.modem.abort()
    assert caller.host.events[-2:] == [("modem_over", False, 6), ("modem_disconnected",)]
    assert caller.modem.unacknowledged == 0
    caller.modem.stop()
    peer.modem.stop()


def test_link_value_error_releases_station_and_worker_keeps_running(monkeypatch):
    caller, peer = Station("N0CALL"), Station("W1AW")
    caller.modem.connect("N0CALL", "W1AW")
    caller.send_to(peer)
    peer.send_to(caller)
    caller.modem.transmit(b"unsent")
    runtime = caller.runtime
    ended = Event()
    caller.modem.fault = lambda reason: ended.set()

    def disconnected():
        caller.host.events.append(("modem_disconnected",))
        ended.set()

    def fail(now):
        raise ValueError("invalid grant")

    caller.host.modem_disconnected = disconnected
    runtime.start()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(runtime.state, "due", fail)
            runtime.feed(round(runtime.state.when*CARD), np.zeros(96))
            assert ended.wait(2)
        assert runtime.failure is None and runtime._thread.is_alive()
        assert not runtime.active and runtime.contact.token is None
        assert runtime.contact.closings == [None] and runtime.state.listening
        assert caller.host.events[-4:] == [("modem_warning", "invalid grant"),
                                          ("modem_told", "link", "ended without a close from W1AW"),
                                          ("modem_over", False, 6), ("modem_disconnected",)]
        peer.modem.abort()
        caller.modem.connect("N0CALL", "W1AW")
        caller.send_to(peer)
        peer.send_to(caller)
        assert caller.modem.connected
        assert caller.host.events.count(("modem_disconnected",)) == 1
    finally:
        runtime.stop()


def test_a_link_the_sound_card_ended_stops_with_its_reason():
    from hfmodem.core.audio import AudioError

    caller, peer = Station("N0CALL"), Station("W1AW")
    caller.modem.connect("N0CALL", "W1AW")
    caller.send_to(peer)
    peer.send_to(caller)
    runtime, told, ended = caller.runtime, [], Event()
    caller.modem.fault = lambda reason: (told.append(reason), ended.set())

    def emit(*args, **kw):
        raise AudioError("the computer fell 3.0 s behind the sound card")

    runtime.emit = emit
    runtime.start()
    runtime.feed(round(runtime.state.when*CARD), np.zeros(96))
    assert ended.wait(5)
    caller.modem.stop()
    runtime.stop()
    peer.modem.stop()
    assert told == ["the computer fell 3.0 s behind the sound card"]
    assert not runtime.active and runtime.contact.token is None and runtime.attached is None


def test_mfsk_preparation_does_not_block_start(monkeypatch):
    from hfmodem.osprey import t1
    from hfmodem.osprey.tables import Tables

    started, resume = Event(), Event()
    load = t1.load

    def observe():
        started.set()
        assert resume.wait(3)
        return load()

    monkeypatch.setattr(t1, "load", observe)
    tables = Tables()
    waves = {n: Waveform(w.mode, tables) for n, w in WAVEFORMS.items() if w.mode.n == 1600}
    runtime = MercuryRuntime(None, contact=Contact(), waves=waves)
    runtime.start()
    try:
        assert started.wait(2)
        assert not runtime.ready.is_set()
        resume.set()
        assert runtime.ready.wait(5)
        assert runtime.state.available == set(waves)
        assert len({w.graph for w in waves.values()}) == 1
    finally:
        resume.set()
        runtime.stop()


def _stall(pairs, pipe):
    time.sleep(10)


def _die_after_one(pairs, pipe):
    pipe.send(coding.code(*pairs[0]))
    raise SystemExit(1)


def _hang_after_one(pairs, pipe):
    pipe.send(coding.code(*pairs[0]))
    if os.name == "posix":
        # A four-byte length followed by only half the payload.
        os.write(pipe.fileno(), b"\x00\x00\x00\x04ab")
    time.sleep(10)


def _interrupt_build(pairs, pipe):
    def interrupted():
        yield pairs[0]
        signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGINT])
        os.kill(os.getpid(), signal.SIGINT)
        yield from pairs[1:]

    coding._build(interrupted(), pipe)


def _start_station():
    waves = {name: Waveform(wave.mode) for name, wave in WAVEFORMS.items()}
    runtime = MercuryRuntime(None, contact=Contact(), waves=waves)
    runtime.start()
    try:
        assert runtime.ready.wait(40), runtime.failure
        assert runtime.state.available == set(waves)
        return {name: wave.graph for name, wave in waves.items()}
    finally:
        runtime.stop()


def test_graph_cache_across_starts(tmp_path, monkeypatch):
    from hfmodem.core import paths

    monkeypatch.setattr(coding, "_graphs", {})
    monkeypatch.setattr(coding, "BUILT", tmp_path / "graphs.dat")
    starts = []
    start = coding._start

    def observe(child):
        start(child)
        starts.append(child.pid)

    monkeypatch.setattr(coding, "_start", observe)
    target = coding._cache_path()
    assert not target.exists()
    built = _start_station()
    assert len(starts) == 1 and target.is_file()
    assert set(coding._read(target)) == {
        (g.n, g.k, coding.TABLES) for g in built.values() if g.n not in (1600, 16200)}

    coding._graphs.clear()
    loaded = _start_station()
    assert len(starts) == 1
    for name, graph in loaded.items():
        original = built[name]
        assert graph is not original
        assert (graph.n, graph.k, graph.rows) == (original.n, original.k, original.rows)
        for field in ("bits", "start", "edges", "index", "offset"):
            np.testing.assert_array_equal(getattr(graph, field), getattr(original, field), strict=True)

    coding.BUILT.write_bytes(target.read_bytes())
    coding._graphs.clear()
    monkeypatch.setattr(paths, "cache_dir", lambda: pytest.fail("package accessed cache"))
    _start_station()
    assert len(starts) == 1


def _psk_runtime(tmp_path, monkeypatch, graphs):
    monkeypatch.setattr(coding, "BUILT", tmp_path / "graphs.dat")
    monkeypatch.setattr(coding, "_graphs", graphs)
    waves = {name: Waveform(WAVEFORMS[name].mode) for name in ("PSKC", "PSK3")}
    return MercuryRuntime(None, contact=Contact(), waves=waves)


@pytest.fixture
def cold_runtime(tmp_path, monkeypatch):
    return _psk_runtime(tmp_path, monkeypatch, {})


@pytest.fixture
def partial_runtime(tmp_path, monkeypatch):
    from hfmodem.core import paths

    graphs = {(n, k, coding.TABLES): coding.code(n, k)
              for n, k in coding._SLOW if n not in (648, 2172)}
    monkeypatch.setattr(paths, "cache_dir", lambda: tmp_path)
    return _psk_runtime(tmp_path, monkeypatch, graphs)


def test_stop_during_preparation(cold_runtime, monkeypatch):
    runtime = cold_runtime
    started = Event()
    start = childproc.start_single_threaded
    children = []

    def observe(child):
        start(child)
        children.append(child.pid)
        started.set()

    monkeypatch.setattr(coding, "_build", _stall)
    monkeypatch.setattr(childproc, "start_single_threaded", observe)
    runtime.start()
    try:
        assert started.wait(3)
        assert not runtime.ready.is_set()
    finally:
        before = time.monotonic()
        runtime.stop()
    assert time.monotonic()-before < 2
    assert not runtime._thread.is_alive()
    assert children[0] not in {p.pid for p in multiprocessing.active_children()}
    assert not coding._graphs and runtime.failure is None


@pytest.mark.parametrize("spawn", ["refused", "partial", "timeout", "complete"])
def test_graph_fallback_and_restart(partial_runtime, monkeypatch, spawn):
    runtime = partial_runtime
    target = coding._cache_path()
    assert not target.exists()
    starts, local = [], []
    start, grow = childproc.start_single_threaded, coding.grow

    def launch(child):
        if spawn == "refused":
            starts.append(None)
            raise OSError("cannot spawn")
        start(child)
        starts.append(child.pid)

    def observe(n, k):
        assert not target.exists()
        local.append(n)
        return grow(n, k)

    if spawn == "partial":
        monkeypatch.setattr(coding, "_build", _die_after_one)
    elif spawn == "timeout":
        monkeypatch.setattr(coding, "_BUILD_TIMEOUT", 2)
        monkeypatch.setattr(coding, "_build", _hang_after_one)
    monkeypatch.setattr(childproc, "start_single_threaded", launch)
    monkeypatch.setattr(coding, "grow", observe)
    for _ in range(2):
        runtime.start()
        try:
            assert runtime.ready.wait(5), runtime.failure
            assert starts[0] not in {p.pid for p in multiprocessing.active_children()}
            assert runtime._thread.is_alive()
            assert runtime.state.available == set(runtime.state.waves)
            for wave in runtime.state.waves.values():
                assert wave.graph is coding.code(wave.mode.n, wave.mode.k)
        finally:
            runtime.stop()
    assert len(starts) == 1
    assert local == {"refused": [648, 2172], "partial": [2172], "timeout": [2172], "complete": []}[spawn]
    assert set(coding._read(target)) == set(coding._graphs)


def test_cache_write_failure(partial_runtime, monkeypatch):
    target = coding._cache_path()
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(True)
        raise OSError("disk full")

    monkeypatch.setattr(coding, "NamedTemporaryFile", fail)
    partial_runtime.start()
    try:
        assert partial_runtime.ready.wait(5), partial_runtime.failure
        assert partial_runtime.state.available == set(partial_runtime.state.waves)
        assert attempts == [True] and not target.exists()
    finally:
        partial_runtime.stop()


def test_damaged_graph_cache(partial_runtime):
    other_graphs = coding._graphs.copy()
    for wave in partial_runtime.state.waves.values():
        coding.code(wave.mode.n, wave.mode.k)
    target = coding._cache_path()
    good = target.read_bytes()
    target.write_bytes(good[:10])
    assert not coding._read(target)
    target.write_bytes(good.replace(b"[0,", b"[1,", 1))
    assert not coding._read(target)
    coding._graphs.clear()
    coding._graphs.update(other_graphs)
    partial_runtime.start()
    try:
        assert partial_runtime.ready.wait(5), partial_runtime.failure
        assert target.read_bytes() == good
    finally:
        partial_runtime.stop()


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot send SIGINT by pid")
def test_graph_builder_ignores_sigint(cold_runtime, monkeypatch, capfd):
    monkeypatch.setattr(coding, "_build", _interrupt_build)
    waves = cold_runtime.state.waves.values()
    coding.prepare_graphs(waves, Event())
    assert capfd.readouterr().err == ""
    assert set(coding._graphs) == {(w.mode.n, w.mode.k, coding.TABLES) for w in waves}


def test_owner():
    runtime = MercuryRuntime(None, contact=Contact(), waves={})
    runtime.start()
    try:
        assert runtime.ready.wait(1)
        host = runtime.attach()
        with pytest.raises(RuntimeError):
            runtime.attach()
        with pytest.raises(ValueError):
            host.connect("N0CALL", "W1AW")
        assert not runtime.active and runtime.contact.token is None
        host.stop()
    finally:
        runtime.stop()


def test_mail_with_builtin_waveforms(monkeypatch, capsys):
    from hfmodem.osprey.profile import MODES, NARROW
    from hfmodem.station import mail_call
    from hfmodem.winlink import B2FSession, compose

    rig = SimpleNamespace(max_key_s=25, ptt=SimpleNamespace(settle_s=.02))
    cfg = SimpleNamespace(protocols={}, rig=rig, profile=SimpleNamespace(max_bandwidth_hz=2800))
    lane = OspreyLink(SimpleNamespace(arbiter=None, cfg=cfg, audio=SimpleNamespace(samples=0)))
    lane.runtime.contact = Contact()
    state = lane.runtime.state
    peer = Station("W1AW")
    inbox = B2FSession("W1AW", role="answering", target="N0CALL")
    peer.modem.start(mail_call.MailCall(peer.modem, inbox, "mercury"))
    message = compose("N0CALL", "W1AW", "Test", b"Hello\r\n")
    session = B2FSession("N0CALL", target="W1AW", outbox=[message])

    def transmit(audio, *, on_ptt, **kw):
        at = round(lane.runtime.now*CARD)
        on_ptt(True)
        peer.runtime.step(at, for_card(audio, 8000))
        on_ptt(False)
        return at+6*len(audio)

    def advance(seconds):
        if peer.runtime.state.when < state.when:
            before = len(session.sent_mids)
            peer.send_to(lane)
            if len(session.sent_mids) > before:
                call = lane.runtime.attached.observer
                first, last = session.proposals[0].span
                assert call.confirmed() == first < last
                assert f"0/{last - first} bytes confirmed" in call.client.screen.describe()
        else:
            assert state.when < 1000
            lane.runtime.step(round(state.when*CARD), np.zeros(96))

    lane.transmit = transmit
    lane.start()
    try:
        assert lane.runtime.ready.wait(mail_call.START_S)
        assert state.available == set(MODES)
        assert not state.can_send(NARROW)
        monkeypatch.setattr(mail_call, "time", SimpleNamespace(monotonic=lambda: lane.runtime.now, sleep=advance))
        assert mail_call.run_exchange(lane, session, "W1AW", 500) == 0
        assert [m.render() for m in inbox.inbox] == [message.render()]
        out = capsys.readouterr().out
        assert "MFSK500" in lane.advice and "max_key_s" in lane.advice
        assert out.count(lane.advice) == 1 and out.index(lane.advice) < out.index("PTT ON")
        assert "table" not in out.lower()
    finally:
        lane.stop()
        peer.modem.stop()


def test_mercury_host_replies_once_with_its_version():
    from hfmodem.osprey.profile import VERSION
    from hfmodem.station.hosts import _build_one

    runtime = MercuryRuntime(None, contact=Contact(), waves={})
    lane = SimpleNamespace(runtime=runtime, modem_factory=runtime.attach)
    station = SimpleNamespace(lanes={"mercury": lane}, rig=None, arbiter=None)
    server = _build_one("mercury", SimpleNamespace(cmd_port=0, data_port=0), station).server
    replies = []
    host = server.session_class(SimpleNamespace(sendall=replies.append), None, runtime.attach())
    host._dispatch("VERSION")
    assert replies == [f"VERSION MERCURY HF v4.9.0 (Mercury v{VERSION})\r".encode()]


def test_a_finished_cq_gives_the_contact_back():
    """The arbiter then asks for the closing ID, as after any contact that keyed."""
    station = Station("N0CALL")
    contact = station.runtime.contact
    station.modem.send_cq("N0CALL", 500)
    station.runtime.step(0, np.zeros(48))
    assert len(station.sent) == 1 and not station.runtime.active
    assert contact.closings == [None] and contact.token is None


def test_a_built_in_modem_is_offered_only_once_it_is_ready():
    lane = SimpleNamespace(runtime=SimpleNamespace(failure=None, ready=Event()))
    assert not OspreyLink.revive(lane)
    lane.runtime.ready.set()
    assert OspreyLink.revive(lane)


def test_a_built_in_modem_that_stops_while_it_starts_is_reported_then_started_again():
    runtime = SimpleNamespace(failure='its process ended', ready=Event(), told=False)
    restarts = []
    lane = SimpleNamespace(runtime=runtime, restart=lambda: restarts.append(1))
    with pytest.raises(ConnectionAbortedError, match='the built-in modem stopped: its process ended'):
        OspreyLink.revive(lane)
    assert not restarts and not OspreyLink.revive(lane) and restarts
