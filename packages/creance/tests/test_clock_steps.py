# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Creance's timed waits keep their monotonic deadlines through wall-clock steps."""
import queue
import threading
import time
from types import SimpleNamespace as NS

from creance import conformance, scenarios
from creance.chat import _Peer
from creance.config import Config, InitiatorConfig, ModemConfig, ResponderConfig, SiteConfig
from creance.initiator import run_session
from creance.monitor.driver import ModemMonitor
from creance.responder import Responder
from creance.selftest import Selftest
from hfhost.testing.clock_steps import step_backward, step_forward

LINGER_S = 0.1


def lingering():
    """A started thread that outlives the first 5 ms of any join on it."""
    thread = threading.Thread(target=time.sleep, args=(LINGER_S,), daemon=True)
    thread.start()
    return thread


def test_bidir_waits_out_its_tx_thread_through_a_forward_step(monkeypatch):
    step_forward(monkeypatch, joins=True)
    s = NS(client=NS(name='a'), cancel=threading.Event(), stall_timeout_s=1.0,
           tx_sha256='', payload_tx=0, payload_rx=0, await_end=lambda: None,
           send_frames_paced=lambda frames, label: time.sleep(LINGER_S),
           send_end=lambda *args: None)
    assert scenarios._bidir(s, {'size': 1}, 'S1').outcome == 'failed:end_missing'


def test_selftest_teardown_waits_out_the_responder_through_a_forward_step(monkeypatch):
    step_forward(monkeypatch, joins=True)
    selftest = object.__new__(Selftest)
    selftest.responder, selftest.procs, selftest.keep, selftest.tmp = NS(stop=lambda: None), [], True, None
    selftest.say = lambda msg: None
    selftest._responder_thread = lingering()
    selftest.teardown()
    assert not selftest._responder_thread.is_alive()


def test_initiator_watchdog_keeps_its_budget_through_a_forward_step(monkeypatch, tmp_path):
    step_forward(monkeypatch)
    config = Config(site=SiteConfig(name='home', mycall='N0AAA', results_dir=str(tmp_path)),
                    responder=ResponderConfig(), initiator=InitiatorConfig(),
                    modems=(ModemConfig(name='a', cmd_port=1, data_port=2),))
    ensured, acquired = [], []

    def ensure(name):
        ensured.append(name)
        time.sleep(0.05)
        return len(ensured) > 1

    def acquire(name):
        acquired.append(name)
        raise OSError('stop here')
    supervisor = NS(ensure=ensure, acquire=acquire, release=lambda name: None)
    run_session(config, 'a', 'K7XYZ', 'unidir', supervisor=supervisor, max_session_s=5.0)
    assert acquired == ['a'], 'the watchdog cancelled a session well inside its budget'


def test_chat_waits_out_its_receive_pump_through_a_forward_step(monkeypatch):
    step_forward(monkeypatch, joins=True)
    received = []
    peer = object.__new__(_Peer)
    peer.mycall = 'N0AAA'
    peer.out, peer._stop = NS(write=lambda text: None, flush=lambda: None), threading.Event()
    peer._pump_out = lambda: None
    peer._pump_in = lambda: (time.sleep(LINGER_S), received.append(True))
    peer.run()
    assert received


def test_collector_stop_waits_out_its_reader_through_a_forward_step(monkeypatch):
    class Slow:
        def get(self, timeout):
            time.sleep(LINGER_S)
            raise queue.Empty

        def empty(self):
            return True
    client = NS(name='a', subscribe=Slow, unsubscribe=lambda q: None)
    collector = conformance._Collector(client)
    step_forward(monkeypatch, joins=True)
    collector.stop()
    assert not collector._thread.is_alive()


def bare_responder():
    responder = object.__new__(Responder)
    responder._stop, responder._cancel = threading.Event(), threading.Event()
    responder._events = queue.Queue()
    responder.tick_s, responder.join_timeout_s = 0.02, 5.0
    return responder


def test_responder_stop_waits_out_its_threads_through_a_forward_step(monkeypatch):
    responder = bare_responder()
    responder._session_start_lock = threading.Lock()
    responder._worker, responder._ticker, responder._sweeper = lingering(), lingering(), lingering()
    responder._links, responder._held, responder._closing = {}, set(), []
    responder._session_t, responder._owns_supervisor = None, False
    responder.transcript = NS(close=lambda: None)
    threads = (responder._worker, responder._ticker, responder._sweeper)
    step_forward(monkeypatch, joins=True)
    responder.stop()
    assert not any(thread.is_alive() for thread in threads)


def test_responder_drain_waits_out_its_worker_through_a_forward_step(monkeypatch):
    responder = bare_responder()
    stuck = []
    responder._winner, responder._links, responder._sweep_seen = None, {}, {}
    responder._worker, responder._session_t = lingering(), NS(conf=lambda *args, **kw: None)
    responder._cancel_reason = 'complete'
    responder._finalize = lambda modem, t, was_stuck: stuck.append(was_stuck)
    responder._closing, responder._pending = [], {}
    step_forward(monkeypatch, joins=True)
    responder._drain()
    assert stuck == [False]


def test_responder_ticks_through_a_backward_step(monkeypatch):
    responder = bare_responder()
    step_backward(monkeypatch)
    ticker = threading.Thread(target=responder._tick_loop, daemon=True)
    ticker.start()
    time.sleep(0.3)
    responder._stop.set()
    ticker.join(5)
    assert responder._events.qsize() >= 3


def test_monitor_stop_waits_out_its_reader_through_a_forward_step(monkeypatch):
    monitor = object.__new__(ModemMonitor)
    monitor.alive, monitor._closing, monitor._cv = True, False, threading.Condition()
    monitor.proc = NS(wait=lambda timeout: 0)
    monitor._writer, monitor._reader = lingering(), lingering()
    step_forward(monkeypatch, joins=True)
    assert monitor.stop(grace=5.0)
    assert not monitor._writer.is_alive() and not monitor._reader.is_alive()
