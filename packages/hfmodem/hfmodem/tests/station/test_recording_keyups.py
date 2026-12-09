# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Key-up bench: a slow disk never reaches the audio callback or a keyed edge.

A duplex callback on absolute 128-sample deadlines pushes RX, then TX while a
fake PTT is keyed (a key-up every 2 s; the TX lane's first block lands on the
first one, mid-session). A controller begins and keeps a contact and asks for a
barrier every second; segments roll over every 5 s. Every sync, and every write
to a segment WAV, can be held for a fixed delay.

The harness imports only the recorder, so the file can be copied into an older
tree and run there (`python test_recording_keyups.py --help`) to compare trees.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import gc
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

try:
    import fcntl
except ImportError:
    fcntl = None

RATE, BLOCK = 48000, 128
PERIOD_NS = BLOCK * 1e9 / RATE
KEY0, CYCLE, KEYED = 2.0, 2.0, 1.5
NS = time.perf_counter_ns
FULLFSYNC = getattr(fcntl, 'F_FULLFSYNC', None)


class _HeldFile(io.FileIO):
    delay = 0.0

    def write(self, data):
        time.sleep(self.delay)
        return super().write(data)


@contextmanager
def _slow_disk(sync_delay, write_delay, full_sync, synced, passes, hold_journal=False):
    """Hold every sync and segment-WAV write (and with `hold_journal`, journal write) for its delay;
    count syncs per thread and drainer WAV writes per pass."""
    fsync, fdatasync, fcntl_call, opener = os.fsync, getattr(os, 'fdatasync', None), \
        getattr(fcntl, 'fcntl', None), Path.open

    def held(fn):
        def call(fd, *args):
            synced.append(threading.get_ident())
            result = fn(fd, *args)
            time.sleep(sync_delay)
            return result
        return call

    def full(fd):
        try:
            fcntl_call(fd, FULLFSYNC)
        except OSError:
            fsync(fd)

    def control(fd, cmd, *args):
        if cmd == FULLFSYNC:
            return held(fcntl_call)(fd, cmd, *args)
        return fcntl_call(fd, cmd, *args)

    class Held(_HeldFile):
        delay = write_delay

        def write(self, data):
            if threading.current_thread().name == 'recording-pcm' and Path(self.name).suffix == '.wav':
                passes[-1] += 1
            return super().write(data)

    held_suffixes = ('.wav', '.extents') if hold_journal else ('.wav',)

    def open_(path, mode='r', buffering=-1, *args, **kwargs):
        if write_delay and path.suffix in held_suffixes and 'x' in mode and 'b' in mode:
            raw = Held(path, 'xb')
            return raw if buffering == 0 else io.BufferedWriter(raw)
        return opener(path, mode, buffering, *args, **kwargs)

    os.fsync = held(full if full_sync else fsync)
    if fdatasync is not None:
        os.fdatasync = held(fdatasync)
    if fcntl_call is not None:
        fcntl.fcntl = control
    Path.open = open_
    try:
        yield
    finally:
        Held.delay = 0.0
        os.fsync, Path.open = fsync, opener
        if fdatasync is not None:
            os.fdatasync = fdatasync
        if fcntl_call is not None:
            fcntl.fcntl = fcntl_call


def _realtime():
    """Give this thread the Mach time-constraint policy a CoreAudio IO thread runs under, shaped by
    one block: due every period, finished within it, half of it to compute.

    Elsewhere the thread keeps its default class, since SCHED_FIFO needs privilege."""
    if sys.platform != 'darwin':
        return 'default'

    class Policy(ctypes.Structure):
        _fields_ = [('period', ctypes.c_uint32), ('computation', ctypes.c_uint32),
                    ('constraint', ctypes.c_uint32), ('preemptible', ctypes.c_int)]

    class Timebase(ctypes.Structure):
        _fields_ = [('numer', ctypes.c_uint32), ('denom', ctypes.c_uint32)]

    libc = ctypes.CDLL(None)
    libc.pthread_self.restype = ctypes.c_void_p
    libc.pthread_mach_thread_np.argtypes = [ctypes.c_void_p]
    libc.pthread_mach_thread_np.restype = ctypes.c_uint
    libc.thread_policy_set.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    timebase = Timebase()
    if libc.mach_timebase_info(ctypes.byref(timebase)) or not timebase.numer:
        raise OSError('mach_timebase_info failed')
    ticks = lambda ns: round(ns * timebase.denom / timebase.numer)
    policy = Policy(ticks(PERIOD_NS), ticks(PERIOD_NS / 2), ticks(PERIOD_NS), 1)
    THREAD_TIME_CONSTRAINT_POLICY, COUNT = 2, ctypes.sizeof(Policy) // 4
    kr = libc.thread_policy_set(libc.pthread_mach_thread_np(libc.pthread_self()),
                                THREAD_TIME_CONSTRAINT_POLICY, ctypes.byref(policy), COUNT)
    if kr:
        raise OSError(f'thread_policy_set returned {kr}')
    return (f'time-constraint period {PERIOD_NS / 1e3:.0f} us, computation {PERIOD_NS / 2e3:.0f} us, '
            f'constraint {PERIOD_NS / 1e3:.0f} us')


def _sleep_until(deadline):
    remaining = deadline - NS()
    if remaining > 0:
        time.sleep(remaining / 1e9)


def run(root, *, policy='everything', sync_delay=0.0, write_delay=0.0, full_sync=False,
        duration=30.0, segment_seconds=5, hold_journal=False):
    import numpy as np
    from hfmodem.core import gil, recording, wav

    blocks = math.ceil(duration * RATE / BLOCK)
    keyed = np.zeros(blocks, bool)
    keyups = []
    t = KEY0
    while t + KEYED < duration - 0.5:
        a, b = round(t * RATE / BLOCK), round((t + KEYED) * RATE / BLOCK)
        keyed[a:b] = True
        keyups.append(a)
        t += CYCLE
    keyup_set = set(keyups)
    pcm = (np.arange(BLOCK) * 127 % 32768 / 32768).astype(np.float32)
    barriers, errors, reports, synced, passes, callback_policy = [], [], [], [], [0], [None]
    # Stamped in place: on macOS an append that grows its list past 32 or 64 KB
    # goes to the kernel, inside the very push window it was timing.
    begins, cpu_begins, cpu_ends, ends = ([0] * blocks for _ in range(4))
    pushed = [0]
    collections = []

    def collecting(phase, info):
        collections.append((threading.current_thread().name, info['generation'], NS()))
    segment_samples = wav.SEGMENT_SAMPLES
    wav.SEGMENT_SAMPLES = segment_seconds * RATE
    try:
        with _slow_disk(sync_delay, write_delay, full_sync, synced, passes, hold_journal), gil.breathing():
            rec = recording.RecordingSession(policy, root, report=reports.append,
                                             attached_children=False)
            take = rec._pcm.take

            def counted(timeout):
                passes.append(0)
                return take(timeout)
            rec._pcm.take = counted
            rx = rec.stream('rx', rate=RATE, clock='card')
            tx = rec.stream('submitted-tx', rate=RATE, clock='dac')
            # As StationAudio.open does, so a collection on the callback walks
            # only what the session allocates from here on.
            gc.collect()
            gc.freeze()
            gc.callbacks.append(collecting)
            start = NS() + 50_000_000

            def callback():
                position = 0
                try:
                    callback_policy[0] = _realtime()
                except Exception as exc:
                    callback_policy[0] = f'default ({exc})'
                    errors.append(f'callback policy: {exc}')
                try:
                    for i in range(blocks):
                        deadline = start + round(i * PERIOD_NS)
                        _sleep_until(deadline)
                        begins[i] = NS()
                        cpu_begins[i] = time.thread_time_ns()
                        rx.push(i * BLOCK, pcm)
                        if keyed[i]:
                            tx.push(position, pcm)
                            position += BLOCK
                        cpu_ends[i] = time.thread_time_ns()
                        ends[i] = NS()
                        pushed[0] = i + 1
                except BaseException as exc:
                    errors.append(f'callback: {type(exc).__name__}: {exc}')

            def controller():
                actions = [(float(s), 'barrier') for s in range(1, int(duration))]
                actions += [(1.0, 'begin'), (duration - 3.0, 'end')]
                try:
                    for offset, action in sorted(actions):
                        _sleep_until(start + round(offset * 1e9))
                        positions = {'card': rx.position, 'dac': tx.position}
                        if action == 'barrier':
                            asked, done = NS(), []
                            barriers.append(done)
                            rec.after_pending(lambda asked=asked, done=done: done.append(NS() - asked))
                        elif action == 'begin':
                            rec.begin('bench', positions)
                        else:
                            rec.end('bench', positions, keep=True)
                except BaseException as exc:
                    errors.append(f'controller: {type(exc).__name__}: {exc}')

            load = os.getloadavg()
            threads = [threading.Thread(target=callback, name='bench-callback'),
                       threading.Thread(target=controller, name='bench-controller')]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            closing = NS()
            try:
                rec.close()
            except Exception as exc:
                errors.append(f'close: {type(exc).__name__}: {exc}')
            close_ns = NS() - closing
        if errors and errors[-1].startswith('close:'):
            # A close that timed out under held I/O leaves the recorder's
            # threads writing; with the disk released they finish promptly.
            rec.close()
    finally:
        if collecting in gc.callbacks:
            gc.callbacks.remove(collecting)
        gc.unfreeze()
        wav.SEGMENT_SAMPLES = segment_samples
    for stamps in (begins, cpu_begins, cpu_ends, ends):
        del stamps[pushed[0]:]
    ms = lambda ns: round(ns / 1e6, 3)
    finished = [b[0] for b in barriers if b]
    deadlines = [start + round(i * PERIOD_NS) for i in range(len(ends))]
    lateness = [b - d for b, d in zip(begins, deadlines)]
    pushes = [e - b for b, e in zip(begins, ends)]
    push_cpu = [e - b for b, e in zip(cpu_begins, cpu_ends)]
    edges = [ends[i] - deadlines[i] for i in keyups if i < len(ends)]
    # A collection's start and stop land on one thread back to back, and it
    # holds the GIL throughout, so one on any thread stalls the callback.
    spans, opened = [], {}
    for name, gen, at in collections:
        if name in opened:
            spans.append((name, gen, opened.pop(name), at))
        else:
            opened[name] = at
    by_thread = {}
    for name, gen, begun, ended in spans:
        count, longest = by_thread.get(name, (0, 0))
        by_thread[name] = count + 1, max(longest, ms(ended - begun))

    def overlapping(lo, hi):
        return [f'{name} gen {gen} {ms(ended - begun)} ms' for name, gen, begun, ended in spans
                if begun < hi and ended > lo]

    def block(i):
        """One block's edge split into scheduler wake, collection inside the push, and the rest of the push."""
        gc_ns = sum(min(e, ends[i]) - max(s, begins[i]) for _, _, s, e in spans if s < ends[i] and e > begins[i])
        parts = dict(scheduler=lateness[i], gc=gc_ns, push=pushes[i] - gc_ns)
        return dict(block=i, keyup=i in keyup_set, edge_ms=ms(ends[i] - deadlines[i]), cpu_ms=ms(push_cpu[i]),
                    **{f'{k}_ms': ms(v) for k, v in parts.items()}, cause=max(parts, key=parts.get),
                    collections=overlapping(begins[i], ends[i]))

    worst = max(range(len(pushes)), key=pushes.__getitem__, default=None)
    missed = [i for i in keyups if i < len(ends) and ends[i] - deadlines[i] > PERIOD_NS]
    return dict(
        recording=recording.__file__, policy=policy, sync_delay=sync_delay, write_delay=write_delay,
        full_sync=full_sync, hold_journal=hold_journal, duration=duration, keyups=len(keyups),
        missed_keyups=sum(e > PERIOD_NS for e in edges) + len(keyups) - len(edges),
        keyup_max_ms=ms(max(edges, default=0)),
        drops=rx.dropped + tx.dropped,
        pass_writes_max=max(passes),
        push_max_ms=ms(max(pushes, default=0)),
        push_max_cpu_ms=ms(max(push_cpu, default=0)),
        push_slowest=None if worst is None else dict(wall_ms=ms(pushes[worst]), cpu_ms=ms(push_cpu[worst])),
        callback_policy=callback_policy[0],
        push_max_at_s=None if worst is None else round(worst * BLOCK / RATE, 3),
        push_max_collections=[] if worst is None else overlapping(begins[worst], ends[worst]),
        missed_keyup_collections={i: overlapping(deadlines[i], ends[i]) for i in missed},
        collections=by_thread,
        gc_max_ms=ms(max((e - s for _, _, s, e in spans), default=0)),
        gc_max_generation=max(((e - s, g) for _, g, s, e in spans), default=(0, None))[1],
        late_keyups=[block(i) for i in missed],
        slowest_pushes=[block(i) for i in sorted(range(len(pushes)), key=pushes.__getitem__)[-5:]],
        load_start=load, load_end=os.getloadavg(),
        lateness_max_ms=ms(max(lateness, default=0)),
        late_periods=sum(late > PERIOD_NS for late in lateness),
        barrier_max_ms=ms(max(finished, default=0)), barriers_unfinished=len(barriers) - len(finished),
        close_ms=ms(close_ns),
        callback_syncs=sum(ident == threads[0].ident for ident in synced),
        errors=errors, reports=reports[:5])


# Three held writes in one pass fit the 2 s queue at a 500 ms hold; four do not.
def check(result):
    from hfmodem.tests.timing import within

    assert not result['errors'], result
    assert result['callback_syncs'] == 0, result
    within(result['missed_keyups'], f'missed keyups: {result}', at_least=0, at_most=0)
    assert result['barriers_unfinished'] == 0, result
    assert result['pass_writes_max'] <= 3, result
    assert result['drops'] == 0, result
    # within includes its endpoint, so both bounds are strict. The push's own work
    # stays under 1 ms of CPU; its wall time must beat the callback period, the
    # real deadline, since a push still running at the next callback is an underrun.
    slowest = (f"slowest push {result['push_slowest']['wall_ms']} ms wall, "
               f"{result['push_slowest']['cpu_ms']} ms CPU (callback {result['callback_policy']}); {result}")
    within(result['push_max_cpu_ms'] / 1e3, f"push CPU: {slowest}",
           at_most=math.nextafter(.001, -math.inf))
    within(result['push_max_ms'] / 1e3, f"push wall: {slowest}",
           at_most=math.nextafter(BLOCK / RATE, -math.inf))


# Writes alone held: each control item once cost every lane a write, so barriers
# alone outran the queue bound.
ARMS = [dict(sync_delay=d, write_delay=d) for d in (0, .1, .5)] + [dict(write_delay=.5)]
if FULLFSYNC is not None:
    ARMS.append(dict(full_sync=True))

try:
    import pytest
except ImportError:
    pytest = None
else:
    @pytest.mark.wall_clock
    @pytest.mark.parametrize('policy', ['everything', 'contacts'])
    @pytest.mark.parametrize('arm', ARMS, ids=lambda arm: '-'.join(f'{k}={v}' for k, v in arm.items()))
    def test_a_slow_disk_never_reaches_a_keyup(tmp_path, record_property, policy, arm):
        result = run(tmp_path / 'session', policy=policy, **arm)
        record_property('keyups', json.dumps(result))
        check(result)

    @pytest.mark.wall_clock
    @pytest.mark.parametrize('policy', ['everything', 'contacts'])
    def test_writes_held_500_ms_drop_nothing(tmp_path, record_property, policy):
        result = run(tmp_path / 'session', policy=policy, write_delay=.5)
        record_property('keyups', json.dumps(result))
        assert result['drops'] == 0, result

    def test_a_close_that_times_out_leaves_nothing_running(tmp_path, monkeypatch):
        from hfmodem.core import recording
        monkeypatch.setattr(recording, '_CLOSE_TIMEOUT', 1.0)
        threads = set(threading.enumerate())
        result = run(tmp_path / 'session', sync_delay=.5, write_delay=.5, duration=4.0, segment_seconds=1)
        assert any(error.startswith('close: TimeoutError') for error in result['errors']), result
        assert not [t.name for t in threading.enumerate() if t not in threads and t.is_alive()]
        inodes = {(st.st_dev, st.st_ino) for st in map(os.stat, (tmp_path / 'session').rglob('*'))}
        held = []
        for fd in map(int, os.listdir('/dev/fd')):
            try:
                st = os.fstat(fd)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) in inodes:
                held.append(fd)
        assert not held

    @pytest.mark.wall_clock
    @pytest.mark.parametrize('policy', ['everything', 'contacts'])
    def test_pcm_held_in_the_recorder_stays_within_twice_the_queue(tmp_path, monkeypatch, policy):
        """Admission counts what waits for the drainer; what it has taken is bounded by what waited."""
        from hfmodem.core import recording
        handled, peak = {}, {}
        push, handle = recording.Lane._push, recording.RecordingSession._handle

        def pushed(lane, *args, **kwargs):
            result = push(lane, *args, **kwargs)
            live = lane.delivered - lane.dropped - handled.get(lane.name, 0)
            peak[lane.name] = max(peak.get(lane.name, 0), live)
            return result

        def counted(rec, action, *args):
            if action == 'pcm':
                handled[args[0].name] = handled.get(args[0].name, 0) + len(args[2])
            return handle(rec, action, *args)
        monkeypatch.setattr(recording.Lane, '_push', pushed)
        monkeypatch.setattr(recording.RecordingSession, '_handle', counted)
        run(tmp_path / 'session', policy=policy, write_delay=.5, duration=15)
        assert set(peak) == {'rx', 'submitted-tx'}
        assert all(samples <= 2 * 2 * RATE for samples in peak.values()), peak


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='JSON lines, one per run, appended')
    parser.add_argument('--label', required=True)
    parser.add_argument('--policies', default='everything,contacts')
    parser.add_argument('--sync-delays', default='0,0.1,0.5')
    parser.add_argument('--write-delays', default=None, help='default: the sync delays, paired')
    parser.add_argument('--full-sync', action='store_true', help='add one real F_FULLFSYNC arm per policy')
    parser.add_argument('--hold-journal', action='store_true', help='hold segment journal writes as well')
    parser.add_argument('--duration', type=float, default=30.0)
    args = parser.parse_args(argv)
    syncs = [float(d) for d in args.sync_delays.split(',')]
    writes = syncs if args.write_delays is None else [float(d) for d in args.write_delays.split(',')]
    arms = [dict(sync_delay=s, write_delay=w) for s, w in zip(syncs, writes)]
    if args.full_sync:
        arms.append(dict(full_sync=True))
    with tempfile.TemporaryDirectory(prefix='keyups-') as scratch:
        for policy in args.policies.split(','):
            for n, arm in enumerate(arms):
                result = run(Path(scratch) / f'{policy}-{n}', policy=policy, duration=args.duration,
                             hold_journal=args.hold_journal, **arm)
                result['label'] = args.label
                with args.out.open('a') as out:
                    out.write(json.dumps(result) + '\n')
                print(json.dumps({k: result[k] for k in ('label', 'policy', 'sync_delay', 'write_delay', 'full_sync',
                                                         'missed_keyups', 'drops', 'push_max_ms', 'close_ms')}),
                      file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
