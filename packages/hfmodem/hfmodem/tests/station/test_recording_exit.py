# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A recording seals on the way out: panic, fatal shutdown, a close under a deadman, interpreter exit.

The unkey comes first and says its verdict; the seal takes what the deadman
leaves, and a deadman that fires during it exits as the verdict said.
"""
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import time
import weakref

import pytest

from hfmodem.tests.timing import within

from hfhost.recordings import _session_holds, audio_info
from hfmodem.core import posix, rig as rig_module, wav
from hfmodem.core.rig import Rig
from hfmodem.tests.core.fakerig import FakePtt
from hfmodem.tests.station.recording_support import (
    RATE, TIMEOUT, bounded, flush, index, module, pcm, push, shown,
)

FS = 1000
HEADER = 44
CHILD = r'''
import os, sys, threading, time
from types import SimpleNamespace as NS
import numpy as np
from hfmodem.core import recording
from hfmodem.core.rig import Rig
from hfmodem.tests.core.fakerig import FakePtt
rec = recording.RecordingSession('everything', sys.argv[1], report=lambda message: None)
lane = rec.stream('rx', rate=8000, clock='card')
def push(start, stop):
    for first in range(start, stop, 800):
        lane.push(first, (np.arange(first, first + 800) % 30000 / 32768).astype(np.float32))
push(0, 8000)
written = threading.Event()
rec.after_pending(written.set)
assert written.wait(5)
push(8000, 16000)   # still queued when the exit path seals
rig = Rig(model='fake', cat=NS(emergency_unkey=lambda: False), ptt=FakePtt(), transmit=True,
          profile=None, control=None)
'''


@pytest.fixture
def headers(monkeypatch):
    """Header writes per segment file: a 44-byte write at offset 0."""
    writes = {}
    opener = Path.open

    class Watched(io.FileIO):
        def write(self, data):
            if self.tell() == 0 and len(data) == HEADER:
                writes[Path(self.name).name] = writes.get(Path(self.name).name, 0) + 1
            return super().write(data)

    def watched(path, mode='r', buffering=-1, *args, **kwargs):
        if path.suffix == '.wav' and mode == 'xb':
            raw = Watched(path, mode)
            return raw if buffering == 0 else io.BufferedWriter(raw)
        return opener(path, mode, buffering, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', watched)
    return writes


@pytest.fixture
def alarm():
    """SIGALRM recorded rather than fatal, and no itimer left behind."""
    fired = []
    prior = signal.signal(signal.SIGALRM, lambda *_: fired.append(time.monotonic()))
    try:
        yield fired
    finally:
        posix.cancel_itimer()
        signal.signal(signal.SIGALRM, prior)


def child(script, *args, env=None, **kwargs):
    return subprocess.Popen([sys.executable, '-c', CHILD + script, *map(str, args)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, **kwargs)


def finished(process, timeout=20):
    try:
        out, err = process.communicate(timeout=timeout)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    return process.returncode, out, err


def sealed(root):
    files = sorted(Path(root).rglob('*.wav'))
    assert files and all(wav.sealed(path) for path in files), [
        (path.name, wav.sealed(path)) for path in files]
    return files


def feed(rec, lane, start, stop, block=100):
    """Shown every half second, well inside the lane's two-second queue."""
    for first in range(start, stop, block):
        lane.push(first, pcm(first, first + block))
        if (first + block - start) % (FS // 2) == 0:
            shown(rec)
    shown(rec)


def held_storage(rec):
    held, release = threading.Event(), threading.Event()
    rec._enqueue(lambda: held.set() or release.wait(TIMEOUT))
    assert held.wait(TIMEOUT)
    return release


def closing(rec):
    def close():
        try:
            rec.close()
        except TimeoutError:
            pass
    thread = threading.Thread(target=close, daemon=True)
    thread.start()
    return thread


def watch_waits(rec, name, waited, *, by):
    """Replace event `name` with one that sets `waited` when a thread `by` accepts waits on it."""
    event = getattr(rec, name)
    class Watched:
        def __getattr__(self, attr):
            return getattr(event, attr)
        def wait(self, timeout=None):
            if by(threading.current_thread()):
                waited.set()
            return event.wait(timeout)
    setattr(rec, name, Watched())


def wait_for(predicate, timeout=TIMEOUT):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(.005)
    return True


def finish_with_a_header_queued(rec, lane, *, timeout=TIMEOUT):
    """The drainer ends at `_finish_session` with a segment's header queued behind a held storage job.

    A close's seal round hands every open segment to storage ahead of its hop,
    so this state is forced: a block written after settle, the reseal round
    taken as done, and storage held from the moment close is posted.
    """
    blocked, release = threading.Event(), threading.Event()
    settle, handle = rec._settled, rec._handle
    def late():
        settle()
        blocked.set()
        release.wait(timeout)
    def watched(action, *args):
        result = handle(action, *args)
        if action == 'settle':
            # Written in this pass, not queued: a close taken in the same pass would end it unread.
            handle('pcm', lane, 1500, pcm(1500, 1700))
        return result
    rec._settled, rec._handle, rec._resealed = late, watched, True
    return blocked, release


# -- the exit paths ------------------------------------------------------------

@pytest.mark.realtime
def test_a_killed_panic_unkeys_seals_every_header_and_exits_zero(tmp_path):
    root = tmp_path / 'capture'
    status, _, err = finished(child('rig.panic()\n', root))
    assert status == 0, err
    assert b'confirmed down' in err
    sealed(root)
    facts = index(root)
    assert facts['exit']['why'] == 'signal'
    assert all(lane['closed'] for lane in facts['lanes'].values())
    assert sum(d['samples'] for d in facts['segments'] if d['lane'] == 'rx') == 16000


@pytest.mark.realtime
def test_a_seal_overrun_after_a_confirmed_unkey_exits_as_the_verdict_said(tmp_path):
    script = 'recording.seal_open = lambda why, total: time.sleep(10)\nrig.panic()\n'
    status, _, err = finished(child(script, tmp_path / 'capture'))
    assert status == 0, err
    assert b'confirmed down' in err and b'recording seal cut short' in err


@pytest.mark.realtime
def test_the_deadman_after_a_settled_verdict_exits_with_it():
    """On Windows this is the deadman worker's exit; elsewhere the itimer's."""
    script = ('from hfmodem.core import rig as r\n'
              'r._settled = (0, b"settled\\n")\nr.arm_deadman(0.2)\ntime.sleep(10)\n')
    status, _, err = finished(subprocess.Popen([sys.executable, '-c', 'import time\n' + script],
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE))
    assert status == 0 and err == b'settled\n'


@pytest.mark.realtime
def test_a_fatal_shutdown_seals_after_its_verdict_and_exits_one(tmp_path):
    script = '''
from hfmodem.station.process import Station
from hfmodem.tests.station.test_process import configuration
st = Station(configuration(protocols={'ale': NS(enabled=True)}))
st.rig = rig
st.fatal_shutdown('test')
'''
    root = tmp_path / 'capture'
    status, _, err = finished(child(script, root, env=dict(os.environ, HFMODEM_DATA_DIR=str(tmp_path / 'data'))))
    assert status == 1, err
    assert b'fatal_shutdown confirmed=true reason=test' in err
    sealed(root)
    facts = index(root)
    assert facts['exit']['why'] == 'fatal: test'
    assert sum(d['samples'] for d in facts['segments'] if d['lane'] == 'rx') == 16000


@pytest.mark.realtime
def test_a_second_signal_during_the_seal_after_a_confirmed_unkey_exits_zero(tmp_path):
    script = '''
from hfmodem.station.process import Station
from hfmodem.tests.station.test_process import configuration
def held(why, total):
    os.write(1, b'sealing\\n')
    threading.Event().wait()
recording.seal_open = held
st = Station(configuration(protocols={'ale': NS(enabled=True)}))
st.rig = rig
def start():
    os.write(1, b'ready\\n')
    threading.Event().wait()
st._start = start
st.run()
'''
    process = child(script, tmp_path / 'capture', env=dict(os.environ, HFMODEM_DATA_DIR=str(tmp_path / 'data')))
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(10) and process.stdout.readline() == b'ready\n'
            process.send_signal(signal.SIGTERM)
            assert selector.select(5) and process.stdout.readline() == b'sealing\n'
            process.send_signal(signal.SIGINT)
    finally:
        status, _, err = finished(process)
    assert status == 0, err
    assert b'asked again: unkey confirmed; recording seal cut short' in err
    assert b'unconfirmed' not in err


@pytest.mark.realtime
def test_the_first_signal_after_a_watchdogs_confirmed_panic_settles_and_seals(tmp_path):
    root = tmp_path / 'capture'
    status, _, err = finished(child('rig.panic_unkey("watchdog")\nrig.panic()\n', root))
    assert status == 0, err
    assert b'asked again' not in err
    sealed(root)
    facts = index(root)
    assert facts['exit']['why'] == 'signal'
    assert sum(d['samples'] for d in facts['segments'] if d['lane'] == 'rx') == 16000


@pytest.mark.realtime
def test_a_second_signal_while_the_panic_seals_exits_as_it_settled(tmp_path):
    script = '''
sealing = threading.Event()
def held(why, total):
    sealing.set()
    threading.Event().wait()
recording.seal_open = held
from hfmodem.core.rig import arm_deadman
arm_deadman()   # on the main thread first, as the station's signal path does
threading.Thread(target=rig.panic, daemon=True).start()
assert sealing.wait(5)
rig.panic()
'''
    status, _, err = finished(child(script, tmp_path / 'capture'))
    assert status == 0, err
    assert b'asked again: unkey confirmed; recording seal cut short' in err
    assert b'unconfirmed' not in err


def test_a_second_signal_between_the_confirmed_unkey_and_its_settling_exits_zero(monkeypatch, capfd):
    """`panic_unkey` confirms before `panic` settles; a signal in that gap must not exit 1."""
    r = Rig(model='fake', cat=None, ptt=FakePtt(), profile=None, control=None)
    r._panic_exiting = r._panicked = r._panic_confirmed = True
    def exit_(status):
        raise SystemExit(status)
    monkeypatch.setattr(rig_module.os, '_exit', exit_)
    with pytest.raises(SystemExit) as exited:
        r.panic()
    assert exited.value.code == 0
    err = capfd.readouterr().err
    assert 'unkey confirmed' in err and 'unconfirmed' not in err


@pytest.mark.realtime
def test_the_asynchronous_cat_panic_seals_after_its_cleanup_and_exits_one(tmp_path):
    script = '''
cleaned = []
line = NS(asynchronous=True, release=lambda: None)
rig = Rig(model='fake', cat=NS(close=lambda: cleaned.append('closed'), emergency_unkey=lambda: False),
          ptt=line, transmit=True, profile=None, control=None)
rig._drain_cat = lambda **kwargs: cleaned.append('drained')
def seal(why, total, seal_open=recording.seal_open):
    os.write(1, ','.join(cleaned).encode() + b'\\n')
    seal_open(why, total)
recording.seal_open = seal
rig.panic()
'''
    root = tmp_path / 'capture'
    status, out, err = finished(child(script, root))
    assert status == 1, err
    assert out == b'drained,closed\n'
    sealed(root)
    assert index(root)['exit']['why'] == 'signal'


def test_atexit_seals_a_session_left_open(tmp_path):
    root = tmp_path / 'capture'
    status, _, err = finished(child('sys.exit(0)\n', root))
    assert status == 0, err
    sealed(root)
    facts = index(root)
    assert facts['exit']['why'] == 'interpreter exit'
    assert sum(d['samples'] for d in facts['segments'] if d['lane'] == 'rx') == 16000


# -- the emergency itself ------------------------------------------------------

def test_interpreter_exit_leaves_new_segments_pending_for_recovery(sessions, monkeypatch):
    recording = module()
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 500)
    release = held_storage(rec)
    monkeypatch.setattr(recording, '_OPEN', _Ordered([rec]))
    try:
        recording.seal_open('interpreter exit', 2.0)
        assert rec._seal_done.is_set()
        [descriptor] = index(root)['segments']
        assert descriptor['state'] == 'pending'
        assert descriptor['actual'] == [0, 500]
        sealed(root)
    finally:
        release.set()
    bounded(rec.close)
    recovered = recording.recover(root, report=lambda message: None)
    [descriptor] = recovered['segments']
    assert descriptor['state'] == 'pending' and descriptor['samples'] == 500


def test_a_header_queued_behind_a_held_store_is_written_once(sessions, monkeypatch, headers):
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    entered, release = threading.Event(), threading.Event()
    store = wav.store
    def held(path, **kwargs):
        entered.set()
        release.wait()  # Only the finally block releases this synthetic hold.
        return store(path, **kwargs)
    monkeypatch.setattr(wav, 'store', held)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    try:
        feed(rec, lane, 0, 1000)
        # The first store must hold before the second segment fills, or storage
        # seals that segment's header ahead of the first store.
        assert entered.wait(TIMEOUT)
        feed(rec, lane, 1000, 2000)
        feed(rec, lane, 2000, 2500)
        assert rec._seals, 'the second segment is not queued behind the store'
        assert rec.seal('test', TIMEOUT)
        sealed(root)
    finally:
        release.set()
    bounded(rec.close)
    assert len(headers) == 3 and set(headers.values()) == {1}, headers
    assert index(root)['exit']['why'] == 'test'


@pytest.mark.parametrize('stage', ['settle', 'waited', 'resealed', 'finished'])
def test_an_emergency_at_each_close_stage_seals_every_header_once(sessions, monkeypatch, headers, stage):
    if stage == 'waited':
        # A kept candidate that activates after settle, its audio waiting for candidate storage.
        rec, root = sessions(publish=lambda row: None, report=lambda message: None)
        lane = rec.stream('rx', rate=FS, clock='card')
        release = held_storage(rec)
        rec.begin('c1', {'card': 100 * FS}, provisional=True)
        shown(rec)
        lane.push(100 * FS, pcm(100 * FS, 101 * FS))
        shown(rec)
        rec.end('c1', {'card': 101 * FS}, keep=True)
    elif stage == 'resealed':
        # A kept candidate's audio, waiting while storage lags, resumes after the seal into new segments.
        rec, root = sessions(publish=lambda row: None, report=lambda message: None)
        lane = rec.stream('rx', rate=RATE, clock='card')
        rec.begin('c1', {'card': 0}, provisional=True)
        push(rec, lane, 0, 60 * RATE)
        release = held_storage(rec)
        for first in range(60 * RATE, 200 * RATE, RATE):
            lane.push(first, pcm(first, first + RATE))
            shown(rec)
        rec.end('c1', {'card': 200 * RATE}, keep=True)
    else:
        monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
        rec, root = sessions('everything', report=lambda message: None)
        lane = rec.stream('rx', rate=FS, clock='card')
        feed(rec, lane, 0, 2500 if stage == 'settle' else 1500)
        flush(rec)
        if stage == 'settle':
            release = held_storage(rec)
        else:
            blocked, release = finish_with_a_header_queued(rec, lane)
    reached, after_settle, settled = threading.Event(), threading.Event(), threading.Event()
    settle, handle = rec._settled, rec._handle
    def late():
        try:
            settle()
        finally:
            settled.set()
    def watched(action, *args):
        if action == 'ready':
            settled.wait(TIMEOUT)
        result = handle(action, *args)
        if action == 'settle':
            after_settle.set()
        # After the waited hop, once the resumed candidate has written into a segment.
        here = (action == 'candidate-ready' and rec._waited) if stage == 'waited' else result == stage
        if here and not reached.is_set():
            # The emergency lands right behind this stage.
            reached.set()
            wait_for(lambda: any(item[0] == 'emergency' for item in list(rec._pcm.queue)))
        return result
    if stage != 'finished':
        rec._settled, rec._handle = late, watched
    closer = closing(rec)
    try:
        if stage == 'finished':
            assert blocked.wait(TIMEOUT)
            rec._pcm_thread.join(TIMEOUT)
            assert not rec._pcm_thread.is_alive() and rec._seals
        else:
            if stage != 'settle':
                assert after_settle.wait(TIMEOUT)
                release.set()
            assert reached.wait(TIMEOUT)
        assert rec.seal('test', TIMEOUT)
        sealed(root)
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert not closer.is_alive()
    sealed(root)
    assert headers and set(headers.values()) == {1}, headers


def test_a_provisional_candidate_stays_undecided_with_its_audio(sessions):
    rec, root = sessions(report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0}, provisional=True)
    for first in range(0, 3 * FS, 100):
        lane.push(first, pcm(first, first + 100))
        flush(rec)
    assert rec.seal('test', TIMEOUT)
    directory = root / index(root)['contacts']['c1']['directory']
    assert json.loads((directory / 'candidate.json').read_text())['state'] == 'undecided'
    audio = sealed(directory)
    assert sum(audio_info(path)[1] for path in audio) == 3 * FS
    assert index(root)['contacts']['c1']['state'] != 'partial'
    bounded(rec.close)
    assert json.loads((directory / 'candidate.json').read_text())['state'] == 'undecided'
    assert sealed(directory) == audio


@pytest.mark.realtime
def test_a_seal_behind_a_busy_drainer_returns_false_within_its_budget(sessions, monkeypatch, capfd):
    entered, release = threading.Event(), threading.Event()
    write = wav._Pcm._write
    def busy(self, data):
        entered.set()
        release.wait(TIMEOUT)
        return write(self, data)
    monkeypatch.setattr(wav._Pcm, '_write', busy)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    try:
        lane.push(0, pcm(0, FS))
        rec.after_pending(lambda: None)
        assert entered.wait(TIMEOUT)
        start = time.monotonic()
        assert rec.seal('test', .3) is False
        elapsed = time.monotonic() - start
    finally:
        release.set()
    assert elapsed < .35
    assert 'recording not sealed: drainer busy' in capfd.readouterr().err
    assert (root / 'recording.lock').exists() and rec._lock


def crash(rec, lane):
    """The drainer raises past `_handle` and stops, woken by one more block.

    An idle drainer takes no pass, so without the block it would live on and a
    close would take its ordinary path.
    """
    def broken(samples):
        raise RuntimeError('synthetic drainer fault')
    rec._make_room = broken
    lane.push(lane.position, pcm(lane.position, lane.position + 100))
    rec._pcm_thread.join(TIMEOUT)
    assert not rec._pcm_thread.is_alive()


def test_a_dead_drainer_seals_inline(sessions):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    assert rec.seal('test', TIMEOUT)
    sealed(root)
    facts = index(root)
    assert facts['exit']['why'] == 'test' and facts['lanes']['rx']['closed']
    # The block that woke the dead drainer was admitted but never written.
    assert facts['exit']['positions'] == {'card': 1500}


def test_a_drainer_crash_names_where_recording_stopped_and_counts_what_it_drops(sessions):
    reports = []
    rec, root = sessions('everything', report=reports.append)
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    lane.push(1600, pcm(1600, 1700))
    assert lane.dropped == 100
    bounded(rec.close)
    assert any('RECORDING STOPPED' in r and 'rx at 1500' in r for r in map(str, reports)), reports
    sealed(root)
    facts = index(root)
    assert facts['lanes']['rx']['closed'] and facts['exit']['why'] == 'recording stopped'
    assert sum(d['samples'] for d in facts['segments']) == 1500


def test_a_close_after_a_drainer_crash_holds_the_lock_through_storage_and_publishes_its_contacts(sessions):
    published = []
    rec, root = sessions('everything', publish=published.append, report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    release = held_storage(rec)
    closer = closing(rec)
    try:
        # Past the drainer, close is waiting on storage.
        assert wait_for(lambda: not rec._visible_thread.is_alive())
        assert rec._lock and _session_holds(root)
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert not closer.is_alive()
    assert [row['id'] for row in published] == ['c1']
    facts = index(root)
    assert facts['exit']['why'] == 'recording stopped' and facts['contacts']['c1']['state'] != 'ongoing'
    assert not _session_holds(root)


class _Announced:
    """The state lock, saying when a named thread first asks for it."""

    def __init__(self, lock, name):
        self._lock, self._name, self.asked = lock, name, threading.Event()

    def __getattr__(self, attr):
        return getattr(self._lock, attr)

    def acquire(self, *args, **kwargs):
        if threading.current_thread().name == self._name:
            self.asked.set()
        return self._lock.acquire(*args, **kwargs)

    def release(self):
        self._lock.release()

    __enter__ = acquire

    def __exit__(self, *exc):
        self._lock.release()


def test_a_seal_that_ends_the_session_while_a_close_waits_for_state_is_not_overwritten(sessions):
    published = []
    rec, root = sessions('everything', publish=published.append, report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    rec._state_lock = state = _Announced(rec._state_lock, 'closer')
    with state:
        closer = threading.Thread(target=rec.close, name='closer', daemon=True)
        closer.start()
        # Close has found the session unfinished and waits for state; the panic's seal ends it first.
        assert state.asked.wait(TIMEOUT)
        assert rec.seal('signal', TIMEOUT)
    closer.join(TIMEOUT)
    assert not closer.is_alive()
    facts = index(root)
    assert facts['exit']['why'] == 'signal'
    assert facts['contacts']['c1']['reason'] == 'process exit: signal'
    assert published == []


@pytest.mark.realtime
def test_a_second_signal_after_a_confirmed_fatal_verdict_exits_one(tmp_path):
    script = '''
from hfmodem.station.process import Station
from hfmodem.tests.station.test_process import configuration
def held(why, total):
    os.write(1, b'sealing\\n')
    threading.Event().wait()
recording.seal_open = held
st = Station(configuration(protocols={'ale': NS(enabled=True)}))
st.rig = rig
st._install_signals()
st.fatal_shutdown('test')
'''
    process = child(script, tmp_path / 'capture', env=dict(os.environ, HFMODEM_DATA_DIR=str(tmp_path / 'data')))
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(10) and process.stdout.readline() == b'sealing\n'
            process.send_signal(signal.SIGINT)
    finally:
        status, _, err = finished(process)
    assert status == 1, err
    assert b'fatal_shutdown confirmed=true' in err
    assert b'asked again: unkey confirmed' in err


def test_a_failed_emergency_says_why_and_ends_without_waiting_out_its_budget(sessions, capfd):
    rec, root = sessions(report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    flush(rec)
    reconcile = rec._reconcile
    def broken(contact):
        raise RuntimeError('synthetic reconcile fault')
    rec._reconcile = broken
    try:
        start = time.monotonic()
        assert rec.seal('test', 2.0) is False
        assert time.monotonic() - start < 1.0
    finally:
        rec._reconcile = reconcile
    err = capfd.readouterr().err
    assert 'synthetic reconcile fault' in err and 'drainer busy' not in err
    rec._pcm_thread.join(TIMEOUT)
    assert not rec._pcm_thread.is_alive()


class _Ordered(list):
    """`_OPEN` in a fixed order."""

    def add(self, session):
        if session not in self:
            self.append(session)

    def discard(self, session):
        if session in self:
            self.remove(session)


def test_seal_open_seals_an_idle_session_behind_a_busy_one(sessions, monkeypatch, capfd):
    recording = module()
    busy, _ = sessions('everything', report=lambda message: None)
    idle, idle_root = sessions('everything', report=lambda message: None)
    feed(idle, idle.stream('rx', rate=FS, clock='card'), 0, 500)
    entered, release = threading.Event(), threading.Event()
    write = wav._Pcm._write
    def held(self, data):
        if threading.current_thread() is busy._pcm_thread and not release.is_set():
            entered.set()
            release.wait(TIMEOUT)
        return write(self, data)
    monkeypatch.setattr(wav._Pcm, '_write', held)
    lane = busy.stream('rx', rate=FS, clock='card')
    monkeypatch.setattr(recording, '_OPEN', _Ordered([busy, idle]))
    try:
        lane.push(0, pcm(0, FS))
        busy.after_pending(lambda: None)
        assert entered.wait(TIMEOUT)
        recording.seal_open('test', .3)
    finally:
        release.set()
    assert idle._seal_done.is_set()
    assert wait_for(lambda: index(idle_root).get('exit', {}).get('why') == 'test')
    err = capfd.readouterr().err
    assert 'drainer busy' in err and 'budget ran out' not in err


def test_two_seals_and_a_close_overlapping_seal_once(sessions, monkeypatch, headers):
    entered, release = threading.Event(), threading.Event()
    write = wav._Pcm._write
    def busy(self, data):
        if not release.is_set():
            entered.set()
            release.wait(TIMEOUT)
        return write(self, data)
    monkeypatch.setattr(wav._Pcm, '_write', busy)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    runs = []
    emergency = rec._emergency
    rec._emergency = lambda exit: (rec._exit is None and runs.append(exit), emergency(exit))
    results, waiting = [], set()
    def sealer():
        results.append(rec.seal('test', TIMEOUT))
    done, drainer = rec._seal_done, rec._pcm_thread
    class Done:
        def __getattr__(self, attr):
            return getattr(done, attr)
        def wait(self, timeout=None):
            waiting.add(threading.current_thread().name)
            return done.wait(timeout)
    class Drainer:
        def __getattr__(self, attr):
            return getattr(drainer, attr)
        def join(self, timeout=None):
            waiting.add(threading.current_thread().name)
            return drainer.join(timeout)
    threads = [threading.Thread(target=fn, name=name)
               for fn, name in ((sealer, 'sealer-1'), (sealer, 'sealer-2'), (rec.close, 'closer'))]
    try:
        lane.push(0, pcm(0, FS))
        assert entered.wait(TIMEOUT)
        rec._seal_done, rec._pcm_thread = Done(), Drainer()
        for thread in threads:
            thread.start()
        # All three are in: admission closed, the emergency queued, each waiting while the drainer writes.
        assert wait_for(lambda: waiting >= {'sealer-1', 'sealer-2', 'closer'})
        assert all(thread.is_alive() for thread in threads)
    finally:
        release.set()
    for thread in threads:
        thread.join(TIMEOUT)
    assert results == [True, True] and len(runs) == 1
    sealed(root)
    assert headers and set(headers.values()) == {1}, headers


@pytest.mark.realtime
def test_close_under_an_armed_itimer_seals_before_it_fires(sessions, alarm):
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 1500)
    release = held_storage(rec)
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        with pytest.raises(TimeoutError):
            rec.close()
        assert posix.itimer_left() > 0 and not alarm
        sealed(root)
    finally:
        release.set()
    assert index(root)['exit']['why'] == 'close cut short'


@pytest.mark.realtime
def test_close_cut_short_after_finish_session_seals_the_headers_still_queued(sessions, monkeypatch, alarm):
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 1500)
    flush(rec)
    blocked, release = finish_with_a_header_queued(rec, lane)
    try:
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        closer = closing(rec)
        started = time.monotonic()
        closer.join(18)
        assert not closer.is_alive()
        within(time.monotonic() - started, 'cut-short recording close', at_most=1.8)
        assert not alarm
        sealed(root)
    finally:
        release.set()


@pytest.mark.realtime
def test_live_close_under_the_unwind_deadman_leaves_the_capture_drain_its_budget(tmp_path, monkeypatch, alarm):
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike.test_stream_recording import _open, _plant
    live = _open(monkeypatch, _plant(10 * 128, 1), tmp_path / 'session')
    release = held_storage(live._rec)
    try:
        signal.setitimer(signal.ITIMER_REAL, onair.UNWIND_REST_S)
        closer = threading.Thread(target=live.close, daemon=True)
        closer.start()
        started = time.monotonic()
        closer.join(10 * (onair.REC_JOIN_S + 1.5))
        assert not closer.is_alive()
        within(time.monotonic() - started, 'live recording close', at_most=onair.REC_JOIN_S + 1.5)
        assert posix.itimer_left() >= onair.CAPTURE_DRAIN_S and not alarm
        # Storage still runs in this living process, so the cut-short close's seal keeps the lock.
        assert live._rec._lock and _session_holds(live._rec._root)
    finally:
        release.set()
    bounded(live._rec.close)
    assert live._rec._lock is False


def test_off_seals_without_writing_a_directory(tmp_path):
    root = tmp_path / 'off'
    rec = module().RecordingSession('off', root)
    lane = rec.stream('rx', rate=FS, clock='card')
    lane.push(0, pcm(0, FS))
    assert rec.seal('test', 1)
    assert not root.exists()
    bounded(rec.close)
    assert not root.exists()


@pytest.mark.skipif(shutil.which('flac') is None, reason='no flac on PATH')
def test_a_normal_close_with_no_deadman_stores_every_segment_as_flac(tmp_path, monkeypatch):
    monkeypatch.setattr(wav, 'SEGMENT_SAMPLES', 48000)
    store = wav.store
    monkeypatch.setattr(wav, 'store', lambda path, **kwargs: (time.sleep(.05), store(path, **kwargs))[1])
    recording = module()
    seals = []
    monkeypatch.setattr(recording.RecordingSession, 'seal', lambda self, *args: seals.append(args))
    rec = recording.RecordingSession('everything', tmp_path / 'long')
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 4500)
    bounded(rec.close)
    segments = index(tmp_path / 'long')['segments']
    assert len(segments) == 5 and not seals
    assert all(d['state'] == 'finalized' and d['source'].endswith('.flac') for d in segments), segments
    assert 'exit' not in index(tmp_path / 'long')


def test_a_close_that_gets_in_while_the_emergency_writes_leaves_the_session_to_its_seal(sessions, monkeypatch):
    published = []
    rec, root = sessions('everything', publish=published.append, report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    # The emergency's segment writes run with the state lock released: hold it in one.
    writing, release = threading.Event(), threading.Event()
    flush = wav._Pcm.flush
    def held(self):
        if rec._exit is not None and not writing.is_set():
            writing.set()
            release.wait(TIMEOUT)
        return flush(self)
    monkeypatch.setattr(wav._Pcm, 'flush', held)
    sealed_ok = []
    sealer = threading.Thread(target=lambda: sealed_ok.append(rec.seal('signal', TIMEOUT)), daemon=True)
    sealer.start()
    assert writing.wait(TIMEOUT)
    waiting = threading.Event()
    for name in ('_seal_done', '_ended'):
        if hasattr(rec, name):
            watch_waits(rec, name, waiting, by=lambda thread: thread is not sealer)
    closer = closing(rec)
    try:
        # Either close waits for the seal, or it has taken the session over.
        assert wait_for(lambda: waiting.is_set() or not closer.is_alive())
    finally:
        release.set()
    sealer.join(TIMEOUT)
    closer.join(TIMEOUT)
    assert sealed_ok == [True] and not closer.is_alive()
    facts = index(root)
    assert facts['exit']['why'] == 'signal'
    assert facts['contacts']['c1']['reason'] == 'process exit: signal'
    assert published == []


def test_seals_leave_recording_lock_to_close(sessions, monkeypatch):
    recording = module()
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 500)
    unlocks, unlock = [], recording._unlock_directory
    def counted(handle):
        unlocks.append(handle)
        unlock(handle)
    monkeypatch.setattr(recording, '_unlock_directory', counted)
    results = []
    finishers = [threading.Thread(target=lambda: results.append(rec.seal('test', TIMEOUT)), daemon=True)
                 for _ in range(2)]
    for thread in finishers:
        thread.start()
    for thread in finishers:
        thread.join(TIMEOUT)
    assert results == [True, True] and unlocks == [] and rec._lock
    bounded(rec.close)
    assert len(unlocks) == 1 and rec._lock is False


def test_seal_open_seals_the_rest_when_one_seal_raises(monkeypatch, capfd):
    recording = module()
    posts, steps, calls = [], [], []
    class Session:
        policy = 'off'
        _root = Path('/nonexistent')
        def __init__(self, fails):
            self.fails = fails
        def _interrupted(self):
            return False
        def _post_emergency(self, why, left):
            posts.append(self)
            return why
        def _within(self):
            return nullcontext()
        def _seal_step(self, exit, left):
            steps.append(self)
        def seal(self, why, budget, *, exit=None):
            calls.append(self)
            if self.fails:
                raise RuntimeError('synthetic seal fault')
            return True
    sessions = [Session(True), Session(False)]
    open_ = weakref.WeakSet(sessions)
    monkeypatch.setattr(recording, '_OPEN', open_)
    recording.seal_open('test', TIMEOUT)
    assert sorted(posts, key=id) == sorted(sessions, key=id)
    assert sorted(steps, key=id) == sorted(sessions, key=id)
    assert sorted(calls, key=id) == sorted(sessions, key=id)
    err = capfd.readouterr().err
    assert err.count('recording not sealed: RuntimeError: synthetic seal fault') == 1, err


@pytest.mark.parametrize('stage', ['_post_emergency', '_seal_step'])
def test_seal_open_seals_the_rest_when_a_preliminary_step_raises(sessions, monkeypatch, capfd, stage):
    recording = module()
    broken, _ = _off_session(sessions)
    other, other_root = sessions('everything', report=lambda message: None)
    feed(other, other.stream('rx', rate=FS, clock='card'), 0, 500)
    calls = []
    def fail(*args):
        calls.append(args)
        raise RuntimeError(f'synthetic {stage} fault')
    # Keep the failure in place through all three passes, with the broken session first.
    with monkeypatch.context() as patch:
        patch.setattr(recording, '_OPEN', _Ordered([broken, other]))
        patch.setattr(broken, stage, fail)
        recording.seal_open('test', 3 * TIMEOUT)
    assert len(calls) == 2
    assert other._seal_done.is_set()
    sealed(other_root)
    assert index(other_root)['exit']['why'] == 'test'
    assert f'recording not sealed: RuntimeError: synthetic {stage} fault' in capfd.readouterr().err


def test_a_seal_during_closes_own_finish_leaves_the_end_to_close(sessions, monkeypatch, headers):
    published = []
    rec, root = sessions('everything', publish=published.append, report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    # Close finishes the session itself, and its segment writes run with the state lock released.
    writing, release = threading.Event(), threading.Event()
    flush = wav._Pcm.flush
    def held(self):
        if threading.current_thread().name == 'closer' and not writing.is_set():
            writing.set()
            release.wait(TIMEOUT)
        return flush(self)
    monkeypatch.setattr(wav._Pcm, 'flush', held)
    closer = threading.Thread(target=rec.close, name='closer', daemon=True)
    closer.start()
    assert writing.wait(TIMEOUT)
    looked, results = threading.Event(), []
    watch_waits(rec, '_seal_done', looked, by=lambda thread: thread.name == 'sealer')
    sealer = threading.Thread(target=lambda: results.append(rec.seal('signal', TIMEOUT)),
                              name='sealer', daemon=True)
    sealer.start()
    try:
        assert wait_for(lambda: looked.is_set() or not sealer.is_alive())
    finally:
        release.set()
    sealer.join(TIMEOUT)
    closer.join(TIMEOUT)
    assert not sealer.is_alive() and not closer.is_alive()
    assert results == [True]
    sealed(root)
    assert headers and set(headers.values()) == {1}, headers
    facts = index(root)
    assert facts['exit']['why'] == 'recording stopped'
    assert facts['contacts']['c1']['reason'] == 'owner teardown'
    assert [row['id'] for row in published] == ['c1']


def test_a_close_after_a_failed_emergency_returns_at_once_reports_it_and_lets_the_lock_go(sessions):
    reports = []
    rec, root = sessions(report=reports.append)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    flush(rec)
    reconcile = rec._reconcile
    def broken(contact):
        raise RuntimeError('synthetic reconcile fault')
    rec._reconcile = broken
    try:
        assert rec.seal('test', 2.0) is False
        # The fault stays in place until the drainer has run the emergency.
        assert wait_for(lambda: rec._seal_failure is not None and not rec._pcm_thread.is_alive())
    finally:
        rec._reconcile = reconcile
    assert rec._lock and _session_holds(root)
    start = time.monotonic()
    bounded(rec.close)
    assert time.monotonic() - start < 1.0
    assert any('Recording not sealed: RuntimeError: synthetic reconcile fault' in str(r) for r in reports), reports
    assert rec._lock is False and not _session_holds(root)


def test_a_seal_after_the_drainers_close_leaves_recording_lock_to_close(sessions):
    reports = []
    rec, root = sessions('everything', report=reports.append)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    # The drainer has finished the session; close's own storage is held behind this job.
    held, release = threading.Event(), threading.Event()
    enqueue = rec._enqueue
    def enqueuing(*args, **kwargs):
        if threading.current_thread().name == 'closer' and not held.is_set():
            enqueue(lambda: held.set() or release.wait(TIMEOUT))
        return enqueue(*args, **kwargs)
    rec._enqueue = enqueuing
    closer = threading.Thread(target=rec.close, name='closer', daemon=True)
    closer.start()
    try:
        assert held.wait(TIMEOUT)
        assert rec._ended.is_set() and rec._exit is None
        assert rec.seal('signal', TIMEOUT)
        assert rec._lock and _session_holds(root)
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert not closer.is_alive() and rec._lock is False
    facts = index(root)
    assert 'exit' not in facts
    assert not [d for d in facts['segments'] if d['state'] == 'storing'], facts['segments']
    assert not [r for r in map(str, reports) if 'Recording storage' in r], reports


def test_a_seal_takes_over_an_end_that_raised_under_the_drainers_close(sessions):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    end = rec._end
    def broken(*args):
        raise RuntimeError('synthetic end fault')
    rec._end = broken
    # What close posts, without close itself, which would retry the end inline.
    with rec._input_lock:
        rec._closing = True
        rec._pcm.put(('seal',))
        rec._pcm.put(('settle',))
    rec._pcm_thread.join(TIMEOUT)
    assert not rec._pcm_thread.is_alive() and not rec._ended.is_set()
    rec._end = end
    assert rec.seal('signal', TIMEOUT)
    sealed(root)
    assert index(root)['exit']['why'] == 'signal'
    assert rec._lock
    bounded(rec.close)
    assert rec._lock is False



def _seal_timed(rec, timings):
    seal = rec.seal
    def timed(why, budget, **kwargs):
        start = time.monotonic()
        try:
            return seal(why, budget, **kwargs)
        finally:
            timings.append(time.monotonic() - start)
    rec.seal = timed


def test_a_seal_takes_over_an_end_that_raised_after_handing_writers_off(sessions, monkeypatch, headers):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    update = rec._update_contacts
    def broken(*args, closing=False, **kwargs):
        if closing:
            # The lane writers are closed and handed off by now; the contact's are not.
            raise RuntimeError('synthetic end fault')
        return update(*args, **kwargs)
    rec._update_contacts = broken
    with rec._input_lock:
        rec._closing = True
        rec._pcm.put(('seal',))
        rec._pcm.put(('settle',))
    rec._pcm_thread.join(TIMEOUT)
    assert not rec._pcm_thread.is_alive() and not rec._ended.is_set()
    rec._update_contacts = update
    assert rec.seal('signal', TIMEOUT)
    sealed(root)
    assert headers and set(headers.values()) == {1}, headers
    assert index(root)['exit']['why'] == 'signal'


def _off_session(sessions):
    rec, root = sessions('off', report=lambda message: None)
    rec.begin('c1', {'card': 0})
    assert wait_for(lambda: 'c1' in index(root).get('contacts', {}) if (root / 'recording.json').exists() else False)
    return rec, root


def test_an_off_seal_after_closes_end_publishes_its_rows(sessions):
    rec, root = _off_session(sessions)
    held, release = threading.Event(), threading.Event()
    enqueue = rec._enqueue
    def enqueuing(*args, **kwargs):
        result = enqueue(*args, **kwargs)
        if args and args[0] == rec._finish_off:
            # Close's end runs; its index job is held behind this.
            enqueue(lambda: held.set() or release.wait(TIMEOUT))
        return result
    rec._enqueue = enqueuing
    closer = closing(rec)
    try:
        assert held.wait(TIMEOUT) and rec._ended.is_set()
        assert rec.seal('signal', TIMEOUT)
        assert index(root)['contacts']['c1']['reason'] == 'owner teardown'
        assert rec._lock
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert not closer.is_alive() and rec._lock is False


def test_an_off_seal_takes_over_an_end_close_claimed_that_raises(sessions):
    rec, root = _off_session(sessions)
    release = held_storage(rec)
    def broken():
        raise RuntimeError('synthetic end fault')
    rec._finish_session = broken
    closer = closing(rec)
    try:
        assert wait_for(lambda: rec._ending == 'close')
        release.set()
        # Close's end raised and gave its claim up.
        assert wait_for(lambda: rec._ending is None)
        start = time.monotonic()
        assert rec.seal('signal', 2.0)
        assert time.monotonic() - start < 1.0
        assert rec._ending == 'exit'
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert not closer.is_alive() and rec._lock is False


def test_an_off_seal_with_storage_held_returns_and_the_next_session_seals(sessions, monkeypatch):
    recording = module()
    rec, root = _off_session(sessions)
    other, other_root = sessions('everything', report=lambda message: None)
    feed(other, other.stream('rx', rate=FS, clock='card'), 0, 500)
    monkeypatch.setattr(recording, '_OPEN', weakref.WeakSet([rec, other]))
    release = held_storage(rec)
    closer = closing(rec)
    timings = []
    try:
        assert wait_for(lambda: rec._ending == 'close')
        _seal_timed(rec, timings)
        recording.seal_open('signal', 2.0)
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert timings and timings[0] < .5, timings
    assert other._seal_done.is_set() and index(other_root)['exit']['why'] == 'signal'


def test_a_seal_that_gave_up_on_a_busy_drainer_leaves_the_lock_to_the_close_after(sessions, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    write = wav._Pcm._write
    def busy(self, data):
        if not release.is_set():
            entered.set()
            release.wait(TIMEOUT)
        return write(self, data)
    monkeypatch.setattr(wav._Pcm, '_write', busy)
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    try:
        lane.push(0, pcm(0, FS))
        rec.after_pending(lambda: None)
        assert entered.wait(TIMEOUT)
        assert rec.seal('test', .2) is False
    finally:
        release.set()
    # The drainer then runs the emergency the seal queued.
    assert rec._ended.wait(TIMEOUT) and rec._seal_failure is None
    assert rec._lock and _session_holds(root)
    bounded(rec.close)
    assert rec._lock is False and not _session_holds(root)

def test_a_seal_that_interrupts_closes_own_finish_returns_at_once_and_the_next_session_seals(
        sessions, monkeypatch, capfd):
    recording = module()
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    rec.begin('c1', {'card': 0})
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    other, other_root = sessions('everything', report=lambda message: None)
    feed(other, other.stream('rx', rate=FS, clock='card'), 0, 500)
    monkeypatch.setattr(recording, '_OPEN', weakref.WeakSet([rec, other]))
    timings, results = [], []
    _seal_timed(rec, timings)
    end = rec._end
    def interrupted(*args):
        # A signal handler on this thread, inside close's own end of the session.
        if not results:
            results.append(recording.seal_open('signal', 2.0))
        return end(*args)
    rec._end = interrupted
    rec.close()
    assert timings and timings[0] < .1, timings
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == 1
    assert other._seal_done.is_set() and index(other_root)['exit']['why'] == 'signal'


def test_a_seal_that_interrupts_a_holder_of_input_returns_at_once_and_the_next_session_seals(
        sessions, monkeypatch, capfd):
    recording = module()
    rec, root = sessions('everything', report=lambda message: None)
    feed(rec, rec.stream('rx', rate=FS, clock='card'), 0, 500)
    other, other_root = sessions('everything', report=lambda message: None)
    feed(other, other.stream('rx', rate=FS, clock='card'), 0, 500)
    monkeypatch.setattr(recording, '_OPEN', weakref.WeakSet([rec, other]))
    timings = []
    _seal_timed(rec, timings)
    with rec._input_lock:
        recording.seal_open('signal', 2.0)
    assert timings and timings[0] < .1, timings
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == 1
    assert other._seal_done.is_set() and index(other_root)['exit']['why'] == 'signal'


@pytest.mark.realtime
def test_a_panic_inside_the_recorder_exits_at_once_and_recovery_keeps_what_was_written(tmp_path):
    root = tmp_path / 'capture'
    script = r'''
import signal
pcm = rec._pcm
class Interrupting:
    def __getattr__(self, attr):
        return getattr(pcm, attr)
    def put(self, item, **kwargs):
        if item[0] == 'begin':
            # Delivered here, on the main thread, while _control holds the input lock.
            os.write(2, f't0 {time.time()}\n'.encode())
            os.kill(os.getpid(), signal.SIGUSR1)
            time.sleep(5)
        return pcm.put(item, **kwargs)
rec._pcm = Interrupting()
signal.signal(signal.SIGUSR1, lambda *args: rig.panic())
rec.begin('c1', {'card': 8000})
'''
    status, _, err = finished(child(script, root))
    done = time.time()
    assert status == 0, err
    [t0] = [float(line.split()[1]) for line in err.decode().splitlines() if line.startswith('t0 ')]
    assert done - t0 < 1.0, err
    assert b'confirmed down' in err and b'recording not sealed: interrupted inside the recorder' in err
    recovered = module().recover(root, report=lambda message: None)
    assert sum(d['samples'] for d in recovered['segments'] if d['lane'] == 'rx') >= 8000


def _reentering(rec, name, inner):
    """Patch `name` so its first call on the main thread runs a signal handler's seal first."""
    original = getattr(rec, name)
    def call(*args, **kwargs):
        if not inner and threading.current_thread() is threading.main_thread():
            start = time.monotonic()
            inner.append(rec.seal('signal', 1.0))
            inner.append(time.monotonic() - start)
        return original(*args, **kwargs)
    setattr(rec, name, call)


def test_a_seal_reentering_the_seals_own_index_flush_returns_at_once(sessions, capfd):
    rec, root = sessions('everything', report=lambda message: None)
    feed(rec, rec.stream('rx', rate=FS, clock='card'), 0, 500)
    inner = []
    _reentering(rec, '_flush_index', inner)
    assert rec.seal('signal', TIMEOUT)
    assert inner[0] is False and inner[1] < .1, inner
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == 1


@pytest.mark.parametrize('all_open', [False, True])
def test_a_seal_reentering_closes_directory_unlock_returns_at_once_and_the_next_session_seals(
        sessions, monkeypatch, capfd, all_open):
    recording = module()
    rec, _ = sessions('everything', report=lambda message: None)
    feed(rec, rec.stream('rx', rate=FS, clock='card'), 0, 500)
    other, other_root = sessions('everything', report=lambda message: None)
    feed(other, other.stream('rx', rate=FS, clock='card'), 0, 500)
    monkeypatch.setattr(recording, '_OPEN', _Ordered([rec, other]))
    inner = []
    seal = rec.seal
    def timed(*args, **kwargs):
        start = time.monotonic()
        result = seal(*args, **kwargs)
        inner.append((result, time.monotonic() - start))
        return result
    monkeypatch.setattr(rec, 'seal', timed)
    unlock = recording._unlock_directory
    def signalled(handle):
        if handle is rec._lock:
            assert threading.current_thread() is threading.main_thread()
            if all_open:
                recording.seal_open('signal', 1.0)
            else:
                rec.seal('signal', 1.0)
                recording.seal_open('signal', 1.0)
        return unlock(handle)
    monkeypatch.setattr(recording, '_unlock_directory', signalled)
    rec.close()
    assert inner and all(result is False and elapsed < .1 for result, elapsed in inner), inner
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == len(inner)
    assert other._seal_done.is_set() and index(other_root)['exit']['why'] == 'signal'


def test_a_seal_reentering_closes_commit_returns_at_once_without_changing_the_end(
        sessions, monkeypatch, capfd):
    recording = module()
    rec, root = _off_session(sessions)
    release = held_storage(rec)
    inner, states = [], []
    def get(self):
        return self.__dict__.get('_test_close_committed', False)
    def put(self, value):
        if self is rec and value and not inner:
            assert threading.current_thread() is threading.main_thread()
            states.append((self._ending, self._ended.is_set(), self._close_committed))
            start = time.monotonic()
            try:
                inner.append((self.seal('signal', 1.0), time.monotonic() - start))
                states.append((self._ending, self._ended.is_set(), self._close_committed))
            finally:
                release.set()
        self.__dict__['_test_close_committed'] = value
    monkeypatch.setattr(recording.RecordingSession, '_close_committed', property(get, put), raising=False)
    try:
        rec.close()
    finally:
        release.set()
    assert inner[0][0] is False and inner[0][1] < .1, inner
    assert states == [('close', False, False)] * 2, states
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == 1
    assert index(root)['contacts']['c1']['reason'] == 'owner teardown'


def test_a_seal_reentering_closes_finished_publication_returns_at_once(sessions, capfd):
    rec, _ = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 500)
    crash(rec, lane)
    inner = []
    _reentering(rec, '_publish_finished', inner)
    rec.close()
    assert inner[0] is False and inner[1] < .1, inner
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == 1


@pytest.mark.parametrize('step', ['_save', '_flush_index'])
def test_a_seal_reentering_closes_final_index_job_returns_at_once(sessions, monkeypatch, capfd, step):
    rec, _ = _off_session(sessions)
    inner = []
    entered = threading.Event()
    original = getattr(rec, step)
    def signalled(*args, **kwargs):
        if rec._ended.is_set() and not entered.is_set() and threading.current_thread() is rec._storage_thread:
            entered.set()
            start = time.monotonic()
            inner.append((rec.seal('signal', 1.0), time.monotonic() - start))
        return original(*args, **kwargs)
    monkeypatch.setattr(rec, step, signalled)
    rec.close()
    assert inner and inner[0][0] is False and inner[0][1] < .1, inner
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == 1


def test_a_seal_reentering_the_seals_own_header_writes_returns_at_once(sessions, capfd):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 1500)
    flush(rec)
    blocked, release = finish_with_a_header_queued(rec, lane)
    closer = closing(rec)
    inner = []
    try:
        assert blocked.wait(TIMEOUT)
        rec._pcm_thread.join(TIMEOUT)
        assert rec._ended.is_set() and rec._seals
        _reentering(rec, '_sealed', inner)
        assert rec.seal('signal', TIMEOUT)
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert inner[0] is False and inner[1] < .1, inner
    assert capfd.readouterr().err.count('recording not sealed: interrupted inside the recorder') == 1


def test_close_waits_on_state_no_longer_than_its_timeout(sessions):
    rec, root = _off_session(sessions)
    held, release = threading.Event(), threading.Event()
    def holder():
        with rec._state_lock:
            held.set()
            release.wait(TIMEOUT)
    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    try:
        assert held.wait(TIMEOUT)
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            rec.close(.3)
        assert time.monotonic() - start < 1.0
    finally:
        release.set()
    thread.join(TIMEOUT)


def test_a_push_after_a_normal_close_is_not_counted_as_dropped(sessions):
    rec, root = sessions('everything')
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 500)
    bounded(rec.close)
    lane.push(500, pcm(500, 600))
    assert lane.dropped == 0


@pytest.mark.realtime
def test_an_unkey_during_a_blocked_seal_completes_at_once(sessions, monkeypatch):
    from types import SimpleNamespace as NS
    entered, release = threading.Event(), threading.Event()
    write = wav._Pcm._write
    def busy(self, data):
        if not release.is_set():
            entered.set()
            release.wait(TIMEOUT)
        return write(self, data)
    monkeypatch.setattr(wav._Pcm, '_write', busy)
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    ptt = FakePtt()
    rig = Rig(model='fake', cat=NS(emergency_unkey=lambda: False), ptt=ptt, transmit=True,
              profile=None, control=None)
    sealer = threading.Thread(target=lambda: rec.seal('test', 1.0), daemon=True)
    try:
        lane.push(0, pcm(0, FS))
        rec.after_pending(lambda: None)
        assert entered.wait(TIMEOUT)
        sealer.start()
        start = time.monotonic()
        rig.panic_unkey('test')
        assert time.monotonic() - start < .1
        assert sealer.is_alive(), 'the seal was not blocked while the unkey ran'
    finally:
        release.set()
    sealer.join(TIMEOUT)


def test_a_second_signal_during_the_asynchronous_panics_seal_is_asked_again(monkeypatch, capfd):
    from types import SimpleNamespace as NS
    r = Rig(model='fake', cat=NS(close=lambda: None, emergency_unkey=lambda: False),
            ptt=NS(asynchronous=True, release=lambda: None), transmit=True, profile=None, control=None)
    r._drain_cat = lambda **kwargs: None
    armed, exits, signalled = [], [], []
    monkeypatch.setattr(rig_module, 'arm_deadman', lambda *args, **kwargs: armed.append(args))
    class Exited(BaseException):
        pass
    def exit_(status):
        exits.append(status)
        raise Exited
    monkeypatch.setattr(rig_module.os, '_exit', exit_)
    def second(why):
        if not signalled:
            signalled.append(why)
            r.panic()
    monkeypatch.setattr(rig_module, 'seal_recordings', second)
    with pytest.raises(Exited):
        r.panic()
    assert armed == [(5.0,)] and exits[0] == 1, (armed, exits)
    assert 'asked again during a panic' in capfd.readouterr().err


def test_the_exit_positions_include_a_push_already_past_the_closing_check(sessions, monkeypatch):
    recording = module()
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 500)
    inside, waiting, pushed = threading.Event(), threading.Event(), threading.Event()
    gap = recording._gap
    def held(*args):
        # The push holds input, past its closing check, with its position not yet advanced.
        if threading.current_thread().name == 'pusher':
            inside.set()
            waiting.wait(3 * TIMEOUT)
        return gap(*args)
    monkeypatch.setattr(recording, '_gap', held)
    def push():
        lane.push(700, pcm(700, 800))
        pushed.set()
    pusher = threading.Thread(target=push, name='pusher', daemon=True)
    pusher.start()
    assert inside.wait(TIMEOUT)
    real = rec._input_lock._lock
    class Watched:
        def acquire(self, blocking=True, timeout=-1):
            if threading.current_thread() is threading.main_thread():
                waiting.set()
                # Let the admitted push finish before starting the real 50 ms acquire.
                assert pushed.wait(3 * TIMEOUT)
            return real.acquire(blocking, timeout)
        def release(self):
            real.release()
    rec._input_lock._lock = Watched()
    try:
        assert rec.seal('signal', 4 * TIMEOUT)
    finally:
        waiting.set()
        pusher.join(TIMEOUT)
    assert not pusher.is_alive()
    assert index(root)['exit']['positions'] == {'card': 800}


def test_seal_open_does_every_sessions_drainerless_work_before_waiting(sessions, monkeypatch, capfd):
    recording = module()
    busy, _ = sessions('everything', report=lambda message: None)
    crashed, crashed_root = sessions('everything', report=lambda message: None)
    lane = crashed.stream('rx', rate=FS, clock='card')
    feed(crashed, lane, 0, 1500)
    crash(crashed, lane)
    owed, owed_root = sessions('everything', report=lambda message: None)
    owed_lane = owed.stream('rx', rate=FS, clock='card')
    feed(owed, owed_lane, 0, 1500)
    flush(owed)
    blocked, unblock = finish_with_a_header_queued(owed, owed_lane, timeout=4 * TIMEOUT)
    closer = closing(owed)
    off, _ = _off_session(sessions)
    entered, release = threading.Event(), threading.Event()
    write = wav._Pcm._write
    def held(self, data):
        if threading.current_thread() is busy._pcm_thread and not release.is_set():
            entered.set()
            release.wait(4 * TIMEOUT)
        return write(self, data)
    monkeypatch.setattr(wav._Pcm, '_write', held)
    busy_lane = busy.stream('rx', rate=FS, clock='card')
    at_wait = []
    done = busy._seal_done
    class Watched:
        def __getattr__(self, attr):
            return getattr(done, attr)
        def wait(self, timeout=None):
            if threading.current_thread() is threading.main_thread():
                # Snapshot before releasing the busy drainer: all drainerless work must
                # already be done when seal_open first waits for any session.
                at_wait.append(tuple(rec._seal_done.is_set() for rec in (crashed, owed, off)))
                release.set()
            return done.wait(timeout)
    monkeypatch.setattr(busy, '_seal_done', Watched())
    try:
        assert blocked.wait(TIMEOUT)
        owed._pcm_thread.join(TIMEOUT)
        assert owed._ended.is_set() and owed._seals
        busy_lane.push(0, pcm(0, FS))
        busy.after_pending(lambda: None)
        assert entered.wait(TIMEOUT)
        monkeypatch.setattr(recording, '_OPEN', _Ordered([busy, crashed, owed, off]))
        recording.seal_open('signal', 3 * TIMEOUT)
        assert at_wait and all(all(states) for states in at_wait), at_wait
        assert crashed._seal_done.is_set() and owed._seal_done.is_set() and off._seal_done.is_set()
    finally:
        release.set()
        unblock.set()
    closer.join(TIMEOUT)
    err = capfd.readouterr().err
    assert 'recording not sealed' not in err and 'budget ran out' not in err, err
    assert index(crashed_root)['exit']['why'] == 'signal'
    sealed(owed_root)


@pytest.mark.wall_clock
def test_a_seal_in_the_input_locks_own_acquire_window_returns_at_once(sessions, capfd):
    rec, root = sessions('everything', report=lambda message: None)
    lane = rec.stream('rx', rate=FS, clock='card')
    feed(rec, lane, 0, 1500)
    crash(rec, lane)
    real, inner = rec._input_lock._lock, []
    class Signalled:
        """A signal handler's seal, the instant the pusher's acquire returns."""
        def acquire(self, blocking=True, timeout=-1):
            got = real.acquire(blocking, timeout)
            if got and not inner and threading.current_thread().name == 'pusher':
                start = time.monotonic()
                inner.append(rec.seal('signal', 1.0))
                inner.append(time.monotonic() - start)
            return got
        def release(self):
            real.release()
    rec._input_lock._lock = Signalled()
    pusher = threading.Thread(target=lambda: lane.push(1600, pcm(1600, 1700)), name='pusher', daemon=True)
    pusher.start()
    pusher.join(20)
    assert not pusher.is_alive(), 'the seal waited on the input lock its own thread holds'
    assert inner[0] is False, inner
    within(inner[1], 'a seal in the input locks own acquire window returns at once',
           at_most=0.1)
    assert 'recording not sealed: interrupted inside the recorder' in capfd.readouterr().err


def test_a_header_write_that_fails_on_the_exit_path_fails_the_seal(sessions, monkeypatch, capfd):
    rec, root = sessions('everything', report=lambda message: None)
    feed(rec, rec.stream('rx', rate=FS, clock='card'), 0, 1500)
    def broken(self):
        raise OSError('synthetic header fault')
    monkeypatch.setattr(wav._Pcm, 'close', broken)
    assert rec.seal('signal', TIMEOUT) is False
    assert 'recording not sealed: OSError: synthetic header fault' in capfd.readouterr().err


def test_an_off_seal_after_close_has_committed_leaves_the_end_to_close(sessions, capfd):
    rec, root = _off_session(sessions)
    release = held_storage(rec)
    committed = threading.Event()
    enqueue = rec._enqueue
    def enqueuing(*args, **kwargs):
        # Close's own index job is enqueued once it has decided who owns the end.
        if threading.current_thread().name == 'closer' and args and args[0] != rec._finish_off:
            committed.set()
        return enqueue(*args, **kwargs)
    rec._enqueue = enqueuing
    closer = threading.Thread(target=rec.close, name='closer', daemon=True)
    closer.start()
    try:
        assert committed.wait(TIMEOUT)
        assert rec.seal('signal', 1.0) is False
        assert 'recording not sealed: close still finishing' in capfd.readouterr().err
    finally:
        release.set()
    closer.join(TIMEOUT)
    assert not closer.is_alive() and rec._lock is False
    assert index(root)['contacts']['c1']['reason'] == 'owner teardown'


def test_a_close_after_an_off_seal_took_the_end_adds_nothing_and_publishes_nothing_after_release(sessions):
    rec, root = _off_session(sessions)
    assert rec.seal('signal', TIMEOUT)
    sealed_index = (root / 'recording.json').read_bytes()
    bounded(rec.close)
    assert rec._lock is False and (root / 'recording.json').read_bytes() == sealed_index
    # A late seal's publication after close released the lock writes nothing.
    rec.index['late'] = True
    rec._save()
    assert rec._flush_index(timeout=1)
    assert (root / 'recording.json').read_bytes() == sealed_index
