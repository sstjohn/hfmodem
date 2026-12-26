# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Driving a modem's monitor decoder as an isolated subprocess.

Every decode is numpy work and creance itself stays stdlib-only, so a monitor
runs as a subprocess: creance feeds it raw s16le audio on stdin and reads
normalised detection JSON, one object per line, on stdout. numpy never enters
this process.

The runner on the far end of that pipe (``creance/monitor/runners/<modem>_runner.py``)
is the *only* per-modem code. It is the whole adapter: when a modem's monitor
interface shifts, the edit is to that one file. Everything here is
modem-agnostic.

A monitor that dies must not take the aggregator with it: a broken pipe marks
that monitor dead and the rest keep listening, the same resilience the harness
gives a modem that fails to come up. Neither may a monitor that merely runs slow
take the *stream* with it, which is what the bounded backlog below is for.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from hfhost.audio import FS, SAMPLE_WIDTH, CommandSource
from hfhost.waits import join

from .activity import Detection
from .switches import Switches
from .transport import MAX_SAMPLES, Record

RUNNERS = Path(__file__).resolve().parent / "runners"
#: source tree holding both the modem distribution and the shared field tools
#: the PACTOR-4 runner reads its chirp acquisition from
MODEM_ROOT = Path(__file__).resolve().parents[4]
#: What each runner decodes, by the names :mod:`.switches` takes.
MODES = {"kestrel": ("vara",), "shrike": ("p1", "p2", "p3"), "besra": ("ardop",),
         "p4": ("p4",), "lanner": ("rtty",)}


@dataclass(frozen=True, slots=True)
class MonitorSpec:
    """How to launch one modem's runner: which interpreter, which runner file,
    and the working directory it runs in."""
    name: str
    interpreter: str          # python that can import this modem's stack
    runner: str               # runner script path
    cwd: str                  # tree the runner resolves its inputs against
    args: tuple[str, ...] = ()
    indexed: bool = False     # runner accepts source-indexed records, not raw PCM
    modes: tuple[str, ...] = ()   # what it decodes; none means it is never switched off

    def for_recording(self) -> MonitorSpec:
        """Receiver options shared by whole-band and per-track replay."""
        if self.name == "p4" and not {"--exhaustive", "--recording"}.intersection(self.args):
            return replace(self, args=(*self.args, "--recording"))
        return self

    def available(self) -> bool:
        return not self.unavailable()

    def unavailable(self) -> str:
        """Why this monitor cannot run, or ``""`` if it can.

        The question is whether the runner RUNS, and only starting it answers
        that. Layout cannot: a runner file is on disk in every tree carrying
        creance, while what it imports is the modem's own business and need not
        be there — one of them reads its decode path out of a directory the
        publication boundary denies, so a distribution holds its file and not its
        import.

        Answered by layout, such a runner is launched, dies on its first import,
        and is retired, and the pass then reports that modem quiet rather than
        deaf. The resilience above is what makes that silent, so the cost of
        asking early is one short subprocess per modem.
        """
        if not Path(self.cwd).is_dir():
            return f"{self.cwd} is not a directory"
        if not Path(self.runner).exists():
            return f"no runner at {self.runner}"
        if not Path(self.interpreter).exists():
            return f"no interpreter at {self.interpreter}"
        return _probe(self)


#: how long the probe waits for a runner to answer definitively. Only a runner
#: still going at the bound costs the whole wait, and that one is answered
#: `available` anyway, so the bound can never report a working modem missing —
#: it only decides how long a definitive answer is waited for.
PROBE_S = 15.0


@lru_cache(maxsize=None)
def _probe(spec: "MonitorSpec") -> str:
    """Start ``spec``'s runner on an empty stream and report what stopped it.

    An empty stdin is immediate EOF, so the runner performs every import it owns,
    builds whatever it holds, flushes and exits — the whole startup path and none
    of the decoding.

    A runner still running at the bound has already done the part being asked
    about, so it passes. Blocking past EOF is a different fault with a different
    remedy: the driver kills it on ``stop`` and the pass is reported short, which
    a probe reading it as a missing modem would mask rather than mend.

    Cached because availability is asked once per spec per process and the answer
    costs a subprocess.
    """
    try:
        proc = subprocess.Popen([spec.interpreter, spec.runner, *spec.args,
                                 *(['--indexed-v1'] if spec.indexed else [])],
                                cwd=spec.cwd, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                start_new_session=True)
    except OSError as exc:
        return f"runner could not be started: {exc}"
    try:
        err = proc.communicate(timeout=PROBE_S)[1] or b""
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return ""
    if not proc.returncode:
        return ""
    lines = err.decode("utf-8", "replace").strip().splitlines()
    return (f"runner exited {proc.returncode}: "
            f"{lines[-1] if lines else 'no diagnostic'}")


def default_specs(base: str | Path | None = None,
                  deep: bool = False, no_rtty_usos: bool = False) -> list[MonitorSpec]:
    """The modems creance knows how to monitor. The set is a plain list — adding
    sabir later is one entry.

    The runners use the interpreter creance itself runs under. The PACTOR-4
    runner additionally needs the development tree's unshipped collector;
    the startup probe reports it unavailable when that is absent.
    ``CREANCE_MODEM_PYTHON`` points them at another interpreter — an external checkout of a modem, or a build with a
    different numpy — and ``base`` (or ``CREANCE_MODEM_ROOT``) moves the tree
    they resolve against.

    ``deep`` asks each runner for its expensive decode (kestrel's wideband over,
    which costs seconds of turbo decoding per burst). It is offline-only: on live
    audio the cost backs the stream up, so the CLI refuses it outside --wav.
    ``no_rtty_usos`` keeps lanner's RTTY receiver in figures across spaces.
    """
    root = Path(base or os.environ.get("CREANCE_MODEM_ROOT") or MODEM_ROOT)
    return [MonitorSpec(name, _interpreter(), str(RUNNERS / f"{name}_runner.py"),
                        str(root),
                        ("--deep",) if deep and name == "kestrel" else
                        ("--no-rtty-usos",) if no_rtty_usos and name == "lanner" else (),
                        indexed=name == "shrike", modes=MODES[name])
            for name in ("kestrel", "shrike", "besra", "p4", "lanner")]


def _interpreter() -> str:
    return os.environ.get("CREANCE_MODEM_PYTHON", sys.executable)


def device_source(device: str, *, descriptor=None) -> CommandSource:
    """Live rig audio, off a runner that opens the card through PortAudio.

    Same arrangement as a decode runner and for the same reason: the library and
    the device table live with the modems, not here. What it replaced was ffmpeg
    opening the card from inside creance, which cost an eighth of every live pass
    — see :mod:`creance.monitor.runners.capture_runner` for the six that measured
    it.
    """
    from .runners.claimed_source import ClaimedSource

    return ClaimedSource([_interpreter(),
                          str(RUNNERS / "capture_runner.py"), device], descriptor=descriptor)


def _spawn_thread(target) -> threading.Thread:
    t = threading.Thread(target=target, daemon=True)
    t.start()
    return t


class _Clock:
    """Where a runner's own sample count sits on the source's timeline.

    A runner counts only the samples it was handed, so the moment the feed drops
    any the two clocks separate and stay separated — and the runner has no way
    to know it. Every frame that actually reaches the runner is marked here with
    the source position and the wall time it arrived at, and a runner's
    timestamps are read back against those marks. That is what keeps a
    detection's position on the stream's clock instead of the runner's.
    """

    #: marks kept before the oldest are trimmed; 0.1 s frames, so ~10 minutes.
    #: Completed NAVTEX messages can refer to source-clock marks several minutes old.
    KEEP = 6000

    def __init__(self) -> None:
        self.fed = 0                     # samples handed to the runner so far
        self._marks: list[tuple[int, int, float]] = []   # (fed, source_t0, wall)

    def mark(self, t0: int, wall: float, samples: int) -> None:
        self._marks.append((self.fed, t0, wall))
        self.fed += samples
        if len(self._marks) > 2 * self.KEEP:
            del self._marks[:self.KEEP]

    def locate(self, runner_t: float) -> tuple[float, float]:
        """A runner timestamp -> (seconds into the source stream, unix time)."""
        pos = round(runner_t * FS)
        i = bisect.bisect_right(self._marks, pos, key=lambda m: m[0]) - 1
        if i < 0:
            wall = self._marks[0][2] if self._marks else time.time()
            return runner_t, wall
        fed, t0, wall = self._marks[i]
        into = (pos - fed) / FS
        return t0 / FS + into, wall + into


class ModemMonitor:
    """A running monitor subprocess: write audio to it, read detections back.

    Detections land on ``out`` (a shared queue the aggregator drains). Stderr is
    forwarded to this process's stderr so a runner's own diagnostics stay
    visible without polluting the detection stream.

    Audio reaches the runner through a bounded backlog and a writer thread, not
    a direct write. With a direct write, a runner that falls behind fills the
    pipe buffer, the blocking write stops the aggregate loop reading its source,
    ffmpeg's stdout backs up behind it and avfoundation discards the audio at
    the top of the chain.
    Measured that day, the live monitor kept 74.6% of real time where the
    recorder on the same input kept 91.0%, and none of the missing 16 points
    appeared anywhere in the output — they were lost in a process that had no
    idea they existed. A bounded backlog cannot conjure that audio back, but it
    moves the loss to the one place able to count it: ``dropped_samples`` here,
    reported by the aggregator at the end of every pass.

    That trade only pays where waiting costs audio, so ``lossy`` says whether it
    does. Over a recording the reader can wait as long as the runner needs and
    lose nothing, and a `--fast` sweep feeds far quicker than any runner decodes:
    dropping there would throw away most of the file to no purpose at all.
    """

    #: how far behind the stream a runner may fall before its backlog is full.
    #: Well past any runner's normal decode lag (0.04-0.4 s to flush at EOF) and
    #: short enough that a monitor never answers "what is on this frequency now"
    #: out of a channel that has since moved on.
    BACKLOG_S = 8.0
    #: Audio held while every mode a runner serves is off, and handed to it
    #: first when one comes back on, so it hears a transmission already under
    #: way: PACTOR-4's 3.3 s chirp, or a PACTOR block with its lookback. Under
    #: the backlog, so a resume never drops its own look-back.
    LOOKBACK_S = 6.0

    def __init__(self, spec: MonitorSpec, out: "queue.Queue[Detection]", *,
                 backlog_s: float = BACKLOG_S, lossy: bool = True,
                 switches: Switches | None = None) -> None:
        self.spec = spec
        self.out = out
        self.switches = switches if spec.modes else None
        #: whether every mode this runner serves is off, so it is fed nothing
        self.paused = False
        self._held: deque[tuple[int, bytes]] = deque()
        self._held_n = 0
        #: the modes the runner decodes from the next record on; an indexed
        #: runner is told when they change, and it starts with all it serves
        self._modes = frozenset(spec.modes)
        self.proc: subprocess.Popen | None = None
        self.alive = False
        #: whether a full backlog drops audio or waits for room; see :meth:`feed`
        self.lossy = lossy
        #: audio this monitor never saw because its backlog was full
        self.dropped_samples = 0
        self.gaps = self.lost_samples = 0
        self.queue_age_seconds = 0.0
        self.runner_stats: dict = {}
        self.indexed = spec.indexed
        self._source_epoch = 0
        self._source_end = None
        self._source_start = None
        self._cap = int(backlog_s * FS) * SAMPLE_WIDTH
        self._cv = threading.Condition()
        self._pending: deque[tuple[int, int, float, bytes]] = deque()
        self._dropped: deque[tuple[int, int, int]] = deque()
        self._queued = 0
        self._closing = False
        self._clock = _Clock()
        self._reader: threading.Thread | None = None
        self._errpump: threading.Thread | None = None
        self._writer: threading.Thread | None = None
        self._decoded: float | None = None

    def start(self) -> None:
        # Its own session (on Windows, its own process group), so a terminal's
        # ^C reaches only this process: the operator's first interrupt is the
        # console's to turn into a drain, and a runner that took it too died
        # mid-block with a traceback.
        self.proc = subprocess.Popen(
            [self.spec.interpreter, self.spec.runner, *self.spec.args,
             *(['--indexed-v1'] if self.indexed else [])],
            cwd=self.spec.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, bufsize=0, start_new_session=True,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        self.alive = True
        self._reader = _spawn_thread(self._read)
        self._errpump = _spawn_thread(self._pump_err)
        self._writer = _spawn_thread(self._write)

    @property
    def decoded_s(self) -> float | None:
        """Where on the source's clock the runner has said everything it will
        say about the audio before: its last ``{"heard": s}`` line, infinite once
        it has exited, None while it has said neither or is paused."""
        return None if self.paused else self._decoded

    def _switched(self, t0: int, pcm: bytes) -> list[tuple[int, bytes]]:
        """The frames to queue now: none while paused, the held look-back first
        on the frame that resumes."""
        modes = self.switches.wants(self.spec.modes)
        self._modes = modes
        if not modes:
            self.paused = True
            self._held.append((t0, pcm))
            self._held_n += len(pcm) // SAMPLE_WIDTH
            while self._held_n - len(self._held[0][1]) // SAMPLE_WIDTH >= self.LOOKBACK_S * FS:
                self._held_n -= len(self._held.popleft()[1]) // SAMPLE_WIDTH
            return []
        if not self.paused:
            return [(t0, pcm)]
        frames = [*self._held, (t0, pcm)]
        self._held.clear()
        self._held_n = 0
        self._decoded = None           # what it said before the pause is stale
        self.paused = False
        return frames

    def feed(self, t0: int, pcm: bytes) -> None:
        """Queue one audio frame for the runner.

        ``t0`` is the frame's sample index in the source stream, which is the
        clock every detection is reported on.

        What a full backlog does is the whole point, and it turns on one question
        the caller answers with ``lossy``: can the source lose audio while this
        waits? On a live capture it can and does, so the oldest frame is dropped
        and counted — a real loss, reported as one, where waiting would instead
        stall the reader and push a *larger* loss upstream into a device that
        counts nothing. Over a recording nothing is at stake but time, so the
        feed waits for room as long as the runner lives, and never drops: a
        30 s give-up used to, and a loaded machine reached it, dropping 0.3 s of
        shrike's feed on a replay of the 2026-07-26 recording.
        """
        if not self.alive:
            return
        if len(pcm) % SAMPLE_WIDTH:
            raise ValueError('partial PCM sample')
        for frame in self._switched(t0, pcm) if self.switches else [(t0, pcm)]:
            self._queue(*frame)

    def _queue(self, t0: int, pcm: bytes) -> None:
        arrived = time.time()
        with self._cv:
            if self._source_start is None:
                self._source_start = t0
            if self._source_end is not None and t0 < self._source_end:
                self._source_epoch += 1
            self._source_end = t0 + len(pcm) // SAMPLE_WIDTH
            if not self.lossy:
                self._cv.wait_for(lambda: (self._queued + len(pcm) <= self._cap
                                           or not self._pending or not self.alive))
                if not self.alive:
                    return
            while self._pending and self._queued + len(pcm) > self._cap:
                old_epoch, old_t0, _, old = self._pending.popleft()
                self._queued -= len(old)
                count = len(old) // SAMPLE_WIDTH
                self.dropped_samples += count
                if self.indexed and count:
                    if (self._dropped and self._dropped[-1][0] == old_epoch
                            and sum(self._dropped[-1][1:]) == old_t0):
                        e, start, lost = self._dropped.pop()
                        self._dropped.append((e, start, lost + count))
                    else:
                        self._dropped.append((old_epoch, old_t0, count))
            self._pending.append((self._source_epoch, t0, arrived, pcm))
            self._queued += len(pcm)
            self._cv.notify_all()

    def _write(self) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        stdin = self.proc.stdin
        epoch, expected = 0, None
        told = frozenset(self.spec.modes)      # what the runner decodes unless told

        def gap(t0, count, source_epoch):
            self.gaps += 1
            self.lost_samples += count
            while count > MAX_SAMPLES:
                Record('gap', source_epoch, t0, MAX_SAMPLES).write_to(stdin)
                t0 += MAX_SAMPLES
                count -= MAX_SAMPLES
            Record('gap', source_epoch, t0, count).write_to(stdin)

        while True:
            with self._cv:
                while not self._pending and not self._closing:
                    self._cv.wait()
                if not self._pending:
                    break
                source_epoch, t0, arrived, pcm = self._pending.popleft()
                dropped = list(self._dropped)
                self._dropped.clear()
                self._queued -= len(pcm)
                self._clock.mark(t0, arrived, len(pcm) // SAMPLE_WIDTH)
                self._cv.notify_all()          # a lossless feed may be waiting
            try:
                self.queue_age_seconds = max(self.queue_age_seconds, time.time() - arrived)
                if self.indexed:
                    if self._modes != told:
                        told = self._modes
                        said = ",".join(sorted(told)).encode()
                        Record('modes', source_epoch, t0, len(said), said).write_to(stdin)
                    if expected is None:
                        expected = self._source_start
                    for lost_epoch, start, count in dropped:
                        end = start + count
                        if lost_epoch == epoch and start >= expected:
                            start = expected
                        gap(start, end - start, lost_epoch)
                        epoch, expected = lost_epoch, end
                    if source_epoch != epoch:
                        gap(t0, 0, source_epoch)
                    elif t0 != expected:
                        gap(min(t0, expected), abs(t0 - expected), source_epoch)
                    count = len(pcm) // SAMPLE_WIDTH
                    for at in range(0, count, MAX_SAMPLES):
                        chunk = pcm[at * SAMPLE_WIDTH:(at + MAX_SAMPLES) * SAMPLE_WIDTH]
                        Record('pcm', source_epoch, t0 + at,
                               len(chunk) // SAMPLE_WIDTH, chunk, arrived).write_to(stdin)
                    epoch, expected = source_epoch, t0 + count
                else:
                    stdin.write(pcm)
                stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                self._retire()
                return
        try:
            if self.indexed:
                end = self._source_end or 0
                if expected is not None and end != expected:
                    gap(min(end, expected), abs(end - expected), self._source_epoch)
                Record('eof', self._source_epoch, end, 0).write_to(stdin)
                stdin.flush()
            stdin.close()          # EOF: the runner flushes what it still owes
        except (BrokenPipeError, OSError, ValueError):
            pass

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue                       # a stray print is not a detection
            if "heard" in obj and "t" not in obj:
                with self._cv:
                    if 'p2_stats' in obj:
                        self.runner_stats = obj['p2_stats']
                    self._decoded = (float(obj["heard"]) if self.indexed else
                                     self._clock.locate(float(obj["heard"]))[0])
                continue
            obj.setdefault("modem", self.spec.name)
            try:
                d = Detection.from_json(obj)
            except (KeyError, ValueError, TypeError):
                continue
            with self._cv:
                stream_t, wall = self._clock.locate(d.t)
                if self.indexed:
                    stream_t = d.t
                    marks = [m for m in self._clock._marks if m[1] <= round(d.t * FS)]
                    if marks:
                        _, at, arrival = marks[-1]
                        wall = arrival + d.t - at / FS
                if d.t_start is not None and not self.indexed:
                    d = replace(d, t_start=self._clock.locate(d.t_start)[0])
            self.out.put(replace(d, t=stream_t, wall=wall))
        self._decoded = math.inf
        self._retire()

    def _retire(self) -> None:
        """Mark this monitor dead and wake anything waiting on it, so a feed
        holding out for backlog room does not wait on a runner that has gone."""
        with self._cv:
            self.alive = False
            self._cv.notify_all()

    def _pump_err(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        prefix = f"[{self.spec.name}] "
        for line in self.proc.stderr:
            text = line.decode("utf-8", "replace").rstrip()
            if text:
                print(prefix + text, file=sys.stderr, flush=True)

    def stop(self, grace: float = 0.0) -> bool:
        """Drain the backlog, send EOF, and give the runner ``grace`` seconds in
        total to finish on its own.

        A runner is always behind the stream by its own decode window, and
        anything it has not yet emitted when it is killed is lost. That loss is
        not a random sample: it is the end of the capture, which for an ARQ
        recording is the answering station's reply, the data phase and the
        disconnect. What it needs is only the tens of milliseconds to flush
        that window on EOF — measured at 0.04-0.4 s for all three runners on a
        five-minute file — so ``grace`` is a backstop for a wedged runner, not
        an expected wait.

        The writer thread owns stdin and closes it once the backlog is out, so
        the deadline covers the drain and the flush together; closing it from
        here instead would race a thread that may be blocked writing to it.

        Returns False if the deadline ran out and the runner had to be killed,
        so the caller can report a short sweep instead of letting it read as a
        quiet band.
        """
        self.alive = False
        if self.proc is None:
            return True
        deadline = time.monotonic() + grace
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        if self._writer:
            join(self._writer, deadline)
        clean = True
        try:
            self.proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            clean = False
            self.proc.terminate()          # also unblocks a writer mid-write
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._reader:
            join(self._reader, time.monotonic() + 2)   # everything it read is on the queue
        return clean
