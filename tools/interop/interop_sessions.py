# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Session and host compatibility tests between open VARA implementations.

Stations exchange generated PCM on a clean sample timeline. Each adapter exposes
host lines, delivered bytes and link state. A pass shows agreement between the
selected implementations for the tested case.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import select
import struct
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Callable
from unittest.mock import patch
import wave

from interop_kit import CAPS, INTEROP, kestrel_provenance, sha256, validate_kestrel_imports
validate_kestrel_imports()

import numpy as np

RATE, BLOCK = 48000, 480
CABLE = 2400
SHARED_FILES = ('interop_kit.py', 'interop_sessions.py', 'interop_checks.py',
                'interop_pair.py', 'cli.py', 'check.sh')


def read_exact(pipe, n, timeout=30, *, deadline=None):
    end, chunks = deadline if deadline is not None else time.monotonic() + timeout, []
    while n:
        left = end - time.monotonic()
        if left <= 0 or not select.select([pipe], [], [], max(0, left))[0]:
            raise TimeoutError('peer adapter did not reply')
        chunk = os.read(pipe.fileno(), n)
        if not chunk:
            raise EOFError('peer adapter exited mid-response')
        chunks.append(chunk)
        n -= len(chunk)
    return b''.join(chunks)


def write_all(pipe, blob, timeout=30, *, deadline=None):
    """Bound the entire write, including a peer that stops consuming stdin."""
    end = deadline if deadline is not None else time.monotonic() + timeout
    fd = pipe.fileno()
    blocking = os.get_blocking(fd)
    os.set_blocking(fd, False)
    try:
        remaining = memoryview(blob)
        while remaining:
            left = end - time.monotonic()
            if left <= 0 or not select.select([], [pipe], [], max(0, left))[1]:
                raise TimeoutError('peer adapter did not consume its request')
            try:
                written = os.write(fd, remaining)
            except BlockingIOError:
                continue
            if not written:
                raise EOFError('peer adapter stopped consuming its request')
            remaining = remaining[written:]
    finally:
        os.set_blocking(fd, blocking)


class Endpoint:
    """What a session reads from a station: host lines, delivered bytes, link state."""
    host_interface = True

    def connected(self):
        return any(line.startswith('CONNECTED ') for line in self.messages)

    def disconnected(self):
        return 'DISCONNECTED' in self.messages

    def driving(self):
        return nullcontext()


class Pipe(Endpoint):
    """An adapter process: one request line (plus f64le PCM for STEP), one u32le-sized event reply."""
    def __init__(self, argv, log, *, env=None, timeout=30):
        with open(log, 'wb') as console:
            self.process = subprocess.Popen([str(part) for part in argv], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=console, bufsize=0, env=env)
        self.got, self.messages = bytearray(), []
        self.timeout, self._closed = timeout, False

    def request(self, line, samples=None):
        if self._closed:
            raise ValueError('peer adapter is closed')
        deadline = time.monotonic() + self.timeout
        try:
            write_all(self.process.stdin, line.encode() + b'\n', deadline=deadline)
            if samples is not None:
                write_all(self.process.stdin, np.asarray(samples, '<f8').tobytes(), deadline=deadline)
            size, = struct.unpack('<I', read_exact(self.process.stdout, 4, deadline=deadline))
            if size >= 1_000_000:
                raise ValueError('peer adapter returned an oversized event response')
            for event in read_exact(self.process.stdout, size, deadline=deadline).decode().splitlines():
                self.event(event)
            if samples is not None:
                return np.frombuffer(read_exact(self.process.stdout, len(samples) * 8, deadline=deadline),
                                     '<f8').copy()
        except BaseException:
            self.close()
            raise

    def exchange(self, heard, at):
        return self.request(f'STEP {len(heard)}', heard)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            try:
                self.process.stdin.close()
            except OSError:
                pass  # A dead child's broken input must not bypass reaping it.
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        finally:
            self.process.stdout.close()


class HostPorts(Pipe):
    """An unchanged peer behind its own VARA host ports: HOST lines and DATA bytes cross its host server."""
    def __init__(self, argv, args, bw, trace, call, remote, log, *, env=None, timeout=30):
        super().__init__(argv, log, env=env, timeout=timeout)
        self.trace, self.call, self.remote = trace, call, remote
        for line in ('VERSION', f'MYCALL {call}', f'BW{bw}', f'COMPRESSION {args.compression}', 'LISTEN ON'):
            self.request(f'HOST {line}')

    def event(self, event):
        if event.startswith('DATA:'):
            self.got.extend(bytes.fromhex(event[5:]))
            self.trace(event)
        elif event.startswith('CMD:'):
            self.messages.append(event[4:])
            self.trace(event[4:])

    def command(self, line):
        if line == 'CONNECT':
            line = f'CONNECT {self.call} {self.remote}'
        self.request(f'DATA {line[5:]}' if line.startswith('SEND ') else f'HOST {line}')


@dataclass(frozen=True)
class Station:
    """A station kind: its name in reports, its caller label and how to open one on the air."""
    name: str
    label: str
    open: Callable  # (args, bw, trace, call, remote, log, resources) -> Endpoint
    log: str = 'peer'


def peer_station(name, label, kit, *, env=None, timeout=30):
    """A kit's adapter behind its peer's host ports; `env` builds the adapter's environment."""
    def open_station(args, bw, trace, call, remote, log, resources):
        station = HostPorts(kit.station_argv(bw, call, args.registered), args, bw, trace, call, remote, log,
                            env=env and env(), timeout=timeout)
        resources.callback(station.close)
        return station
    return Station(name, label, open_station)


class Cable:
    """A clean 50 ms path: blocks arrive CABLE samples after they were sent."""
    def __init__(self):
        self.blocks = deque(np.zeros(BLOCK) for _ in range(CABLE // BLOCK))

    def process(self, samples):
        self.blocks.append(np.asarray(samples, float).copy())

    def next_block(self):
        return self.blocks.popleft()


class Timeline:
    """Schedule synchronous Kestrel TX without advancing the sample channel."""
    def __init__(self):
        self.n = self.blocked_until = 0
        self.tx = deque()

    def clock(self):
        return 1000 + max(self.n, self.blocked_until) / RATE

    def emit(self, samples):
        start = max(self.n, self.blocked_until)
        x = np.asarray(samples, float).copy()
        self.blocked_until = start + len(x)
        self.tx.append((start, x))

    def output(self, start, n):
        out = np.zeros(n)
        while self.tx:
            at, x = self.tx[0]
            if at >= start + n:
                break
            lo, hi = max(start, at), min(start + n, at + len(x))
            if hi > lo:
                out[lo - start:hi - start] += x[lo - at:hi - at]
            if at + len(x) > start + n:
                break
            self.tx.popleft()
        return out


class ImmediateQueue(queue.Queue):
    def get(self, *args, **kwargs):
        return super().get(block=False)


from hfmodem.kestrel.host.station_runtime import StationTransport, ECHO_GUARD


class ReceivePath(StationTransport):
    def __init__(self, clock=lambda: 0):
        self.clock = clock
        self.contact = SimpleNamespace(receive_boundary=(0, 0))
        self._init_receive_state()
        self.frames = ImmediateQueue()

    @property
    def link(self):
        return SimpleNamespace(station=SimpleNamespace(audio=SimpleNamespace(samples=self.clock())))


class Kestrel(Endpoint):
    """The real host session and audio runtime on a clean sample timeline."""
    def __init__(self, args, bw, trace, call, remote, resources):
        from hfmodem.kestrel.vara import vara_arq as arq
        from hfmodem.kestrel.host.audio_runtime import AudioHostRuntime
        from hfmodem.kestrel.host.server import HostSession
        self.t, self.got, self.messages = Timeline(), bytearray(), []
        self.history, self.burst, self.quiet = deque(maxlen=50), [], 0
        self.rx = ReceivePath(lambda: self.t.n)
        self.arq = arq
        owner = self

        class Transport(arq.VaraIO):
            input_clock = property(lambda self: owner.rx.input_clock)
            tune_epoch = property(lambda self: owner.rx.tune_epoch)
            burst_start = property(lambda self: owner.rx.burst_start)
            burst_backlog = property(lambda self: owner.rx.burst_backlog)
            receive_epoch = property(lambda self: owner.rx.receive_epoch)
            receiving = property(lambda self: bool(owner.burst))

            @property
            def receive_context(self):
                return getattr(owner.rx, 'receive_context', None)

            @receive_context.setter
            def receive_context(self, context):
                owner.rx.bind_receive_context(context)

            def bind_receive_context(self, context):
                owner.rx.bind_receive_context(context)

            def before_step(self):
                owner.rx.before_step()

            @property
            def cq_sink(self):
                return owner.rx.cq_sink

            @cq_sink.setter
            def cq_sink(self, sink):
                owner.rx.cq_sink = sink

            def retuned(self):
                owner.rx.retuned()

            @property
            def hs(self):
                return owner.rx.hs

            @hs.setter
            def hs(self, value):
                owner.rx.hs = value

            def tx_metadata(self, **details):
                pass

            def tx(self, samples):
                samples = np.asarray(samples, float)
                rms = np.sqrt(np.mean(samples * samples))
                owner.t.emit(samples * (.12 / rms) if rms else samples)
                owner.rx._reset_rx(owner.t.n)
                owner.rx._skip_before = max(owner.rx._skip_before, owner.t.blocked_until + ECHO_GUARD)

            def log(self, text):
                trace(text)

            def next_rx_burst(self, timeout, hs):
                return None

        class Sink:
            def __init__(self, data=False):
                self.data = data

            def sendall(self, blob):
                if self.data:
                    owner.got.extend(blob)
                    trace('DATA:' + blob.hex())
                else:
                    for line in blob.decode('ascii').split('\r'):
                        if line:
                            owner.messages.append(line)
                            trace(line)

        self.wire = Transport()
        self.runtime = AudioHostRuntime(self.wire, high_speed=args.registered, clock=self.t.clock)
        self.modem = self.runtime.modem_factory()
        self.host = HostSession(Sink(), Sink(True), self.modem)
        resources.callback(self.modem.stop)
        self.modem.start(self.host)
        self.rx.hs = self.modem.station
        self.connect = f'CONNECT {call} {remote}'
        for line in ('VERSION', f'MYCALL {call}', f'BW{bw}', f'COMPRESSION {args.compression}', 'LISTEN ON'):
            self.host._dispatch(line)
            self.modem.poll()

    def driving(self):
        return patch.object(self.arq, 'time', SimpleNamespace(monotonic=self.t.clock))

    def command(self, line):
        if line.startswith('SEND '):
            self.modem.transmit(bytes.fromhex(line[5:]))
        else:
            self.host._dispatch(self.connect if line == 'CONNECT' else line)
            self.modem.poll()

    def output(self, at):
        return self.t.output(at, BLOCK)

    def exchange(self, heard, at):
        out = self.output(at)
        self.step(heard, at)
        return out

    def step(self, heard, at):
        """Feed one heard block; the clean path hands each burst over once it falls quiet."""
        t = self.t
        t.n = at + len(heard)
        self.rx.input_clock = max(self.rx.input_clock, t.n)
        if t.n < t.blocked_until:
            self.history.clear()
            self.burst, self.quiet = [], 0
            return
        emitting = bool(np.max(np.abs(heard)) > .001)
        if emitting:
            if not self.burst:
                self.burst = list(self.history)
            self.quiet = 0
        if self.burst:
            self.burst.append(heard.copy())
            self.quiet = 0 if emitting else self.quiet + len(heard)
        self.history.append(heard.copy())
        self.modem.station.on_rx_stream(heard, sample_start=at)
        if self.burst and self.quiet >= 12000:
            burst = np.concatenate(self.burst)
            self.modem.station.on_rx_audio(burst, sample_start=t.n - len(burst))
            self.burst, self.quiet = [], 0
        self.runtime.step(0)


KESTREL = Station('Kestrel', 'kestrel',
                  lambda args, bw, trace, call, remote, log, resources:
                  Kestrel(args, bw, trace, call, remote, resources), log='kestrel')


def payloads(size, names=('Kestrel', 'the peer')):
    a, b = names
    return tuple((text * ((size + len(text) - 1) // len(text)))[:size] for text in
                 (f'Hello {b} from {a}. 0123456789\r\n'.encode(),
                  f'Hello {a} from {b}. abcdefghij\r\n'.encode()))


class DeliveryError(Exception):
    pass


def check_prefix(actual, expected):
    if len(actual) > len(expected) or not expected.startswith(bytes(actual)):
        raise DeliveryError('corrupt or duplicate application delivery')


def unanswered_idles(log):
    """Times at which a peer keyed its 11-symbol IDLE and read no answer
    before keying it again: a link that only holds by retrying."""
    out, waiting = [], None
    for line in log.splitlines():
        words = line.split()
        if len(words) < 4 or words[1] not in ('rx', 'tx') or not words[2].startswith('c'):
            continue
        if words[1] == 'rx' and waiting is not None:
            waiting = None
        elif words[1] == 'tx' and words[2] == 'c50':
            if waiting is not None:
                out.append(waiting)
            waiting = float(words[0]) if words[3] == 'f2' else None
    return out


def classify(error, phase, link_up, corruption):
    """Classify the tested session; pass means its delivery and close checks completed."""
    if corruption:
        return 'corruption'
    if error is None:
        return 'pass'
    if not isinstance(error, DeliveryError):
        return 'invalid'
    if 'disconnected' in str(error):
        return 'early-disconnect'
    if phase == 'disconnect':
        return 'missing-orderly-close'
    return 'transfer-timeout' if link_up else 'no-connect'


BITRATE = re.compile(r'BITRATE \((\d+)\)\s+(\d+) bps (TX|RX)')


def levels(messages):
    found = {'TX': [], 'RX': []}
    for line in messages:
        if match := BITRATE.fullmatch(line):
            found[match[3]].append(int(match[1]))
    return {side.lower(): dict(highest=max(v) if v else None, final=v[-1] if v else None)
            for side, v in found.items()}


def host_checks(messages, *, caller, answerer, bw, answering, sent):
    """What each side's VARA host interface reported, judged against the link that ran."""
    expected = f'CONNECTED {caller} {answerer} {bw}'
    lines = [line for line in messages if line.startswith('CONNECTED ')]
    up = messages.index(lines[0]) if lines else len(messages)
    buffers = [line for line in messages if line.startswith('BUFFER ')]
    checks = {'connected_line': lines == [expected],
              'pending_before_connected': 'PENDING' in messages[:up] if answering else None,
              'buffer_drained': buffers[-1] == 'BUFFER 0' if sent and buffers else None,
              'one_disconnected': messages.count('DISCONNECTED') == 1,
              'no_wrong': 'WRONG' not in messages}
    return dict(checks=checks, ok=all(v is not False for v in checks.values()),
                connected_lines=lines, expected_connected=expected)


def callers(a, b):
    return (a.label, b.label) if a.label != b.label else ('a', 'b')


def run_case(args, bw, caller, a, b):
    """One link on the clean air: connect, optional idle, A->B, gap, B->A, DISCONNECT from A."""
    tag = f'bw{bw}-{caller}-{"registered" if args.registered else "limited"}-{args.call_a}-{args.call_b}'
    directory = args.out / tag
    directory.mkdir(parents=True, exist_ok=True)
    from hfmodem.kestrel.arq.phy import HOST_BPS
    transfer = 60 + 3 * 8 * args.bytes / HOST_BPS[str(bw)][0]
    pa, pb = payloads(args.bytes, (a.name, b.name))
    now, phase, error, corruption = 0, 'connect', None, None
    phases = {}
    cables = (Cable(), Cable())
    calling = 'a' if caller == callers(a, b)[0] else 'b'
    row = dict(bw=bw, caller=caller, stations=dict(a=a.name, b=b.name), call_a=args.call_a, call_b=args.call_b,
               dial=args.dial, idle=args.idle, application_gap=args.application_gap,
               registered=args.registered, compression=args.compression,
               ok=False, phases=phases, trace=str(directory / 'trace.jsonl'))
    start = time.monotonic()
    ea = eb = None
    with ExitStack() as resources:
        log = resources.enter_context((directory / 'trace.jsonl').open('w'))
        recordings = []
        if args.record_audio:
            for name in ('a-to-b', 'b-to-a'):
                wav = resources.enter_context(wave.open(str(directory / f'{name}.wav'), 'wb'))
                wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                recordings.append(wav)

        def tracer(side):
            return lambda event: log.write(json.dumps(dict(sample=now, seconds=now / RATE, side=side,
                                                           event=event)) + '\n')
        try:
            ea = a.open(args, bw, tracer('a'), args.call_a, args.dial or args.call_b,
                        directory / f'{a.log}-a.log', resources)
            eb = b.open(args, bw, tracer('b'), args.call_b, args.dial or args.call_a,
                        directory / f'{b.log}-b.log', resources)

            def step():
                nonlocal now, corruption
                heard_a, heard_b = cables[1].next_block(), cables[0].next_block()
                oa, ob = ea.exchange(heard_a, now), eb.exchange(heard_b, now)
                cables[0].process(oa)
                cables[1].process(ob)
                for wav, pcm in zip(recordings, (oa, ob)):
                    wav.writeframesraw((np.clip(pcm, -1, 1) * 32767).round().astype('<i2').tobytes())
                now += BLOCK
                for endpoint, expected, receiver in ((eb, pa, 'b'), (ea, pb, 'a')):
                    try:
                        check_prefix(endpoint.got, expected)
                    except DeliveryError:
                        corruption = receiver
                        raise

            def wait(done, name, seconds):
                nonlocal phase
                phase = name
                end = now + round(seconds * RATE)
                while now < end:
                    if done():
                        phases[name] = now / RATE
                        return
                    if name not in ('connect', 'disconnect', 'post-close') and (ea.disconnected()
                                                                                or eb.disconnected()):
                        raise DeliveryError('cleanly disconnected before full delivery')
                    step()
                if name in ('idle', 'application-gap'):
                    phases[name] = now / RATE
                    return
                raise DeliveryError(f'{name} deadline')

            with ea.driving(), eb.driving():
                for _ in range(100):
                    step()
                phases['connect-submitted'] = now / RATE
                (ea if calling == 'a' else eb).command('CONNECT')
                wait(lambda: ea.connected() and eb.connected(), 'connect', 75)
                if args.idle:
                    marks = [len(ea.messages), len(eb.messages)]
                    wait(lambda: False, 'idle', args.idle)
                    row['idle_ptt'] = {side: endpoint.messages[mark:].count('PTT ON') for side, endpoint, mark
                                       in (('a', ea, marks[0]), ('b', eb, marks[1]))}
                phases['a-send'] = now / RATE
                ea.command('SEND ' + pa.hex())
                wait(lambda: bytes(eb.got) == pa, 'a-to-b', transfer)
                if args.application_gap:
                    wait(lambda: False, 'application-gap', args.application_gap)
                phases['b-send'] = now / RATE
                eb.command('SEND ' + pb.hex())
                wait(lambda: bytes(ea.got) == pb, 'b-to-a', transfer)
                for _ in range(500):
                    step()
                ea.command('DISCONNECT')
                wait(lambda: ea.disconnected() and eb.disconnected(), 'disconnect', 60)
                phase = 'post-close'
                for _ in range(500):
                    step()
                row['ok'] = True
        except Exception as exc:
            error = exc
            row['error'] = repr(exc)
            (directory / 'exception.txt').write_text(traceback.format_exc())
    row['outcome'] = classify(error, phase, ea is not None and ea.connected(), corruption)
    row['corruption_receiver'] = corruption
    row['failed_phase'] = phase if error is not None else None
    row['received'] = {}
    for side, endpoint, want in (('a', ea, pb), ('b', eb, pa)):
        got = bytes(endpoint.got) if endpoint is not None else b''
        row['received'][side] = dict(expected_length=len(want), received_length=len(got),
                                     expected_sha256=hashlib.sha256(want).hexdigest(),
                                     received_sha256=hashlib.sha256(got).hexdigest())
    own = {'a': args.call_a, 'b': args.call_b}
    row['host'] = {side: host_checks(endpoint.messages, caller=own[calling],
                                     answerer=args.dial or own['b' if calling == 'a' else 'a'], bw=bw,
                                     answering=side != calling, sent=True)
                   for side, endpoint in (('a', ea), ('b', eb)) if endpoint is not None and endpoint.host_interface}
    row['host_ok'] = (all(endpoint is not None for endpoint in (ea, eb))
                      and all(v['ok'] for v in row['host'].values()))
    row['ok'] = row['ok'] and row['host_ok']
    row['unanswered_idles'] = {side: unanswered_idles(path.read_text(errors='replace'))
                               for side, station in (('a', a), ('b', b))
                               if (path := directory / f'{station.log}-{side}.log').is_file()
                               and station.log != 'kestrel'}
    if any(row['unanswered_idles'].values()) and row['ok']:
        row['outcome'], row['ok'] = 'idle-unanswered', False
    row['levels'] = {side: levels(endpoint.messages) for side, endpoint in (('a', ea), ('b', eb))
                     if endpoint is not None}
    row.update(simulated_seconds=now / RATE, elapsed_seconds=time.monotonic() - start,
               transfer_deadline_seconds=transfer)
    row['timing'] = {}
    if 'connect-submitted' in phases:
        row['timing']['connect_seconds'] = phases.get('connect', now / RATE) - phases['connect-submitted']
    for direction, begin in (('a-to-b', 'a-send'), ('b-to-a', 'b-send')):
        duration = phases.get(direction, now / RATE) - phases[begin] if begin in phases else None
        delivered = row['received']['b' if direction == 'a-to-b' else 'a']['received_length']
        row['timing'][direction] = dict(seconds=duration, delivered_bytes=delivered,
                                        goodput_bps=delivered * 8 / duration if duration else None)
    (directory / 'result.json').write_text(json.dumps(row, indent=2) + '\n')
    print(f'{tag} {a.name}/{b.name}: {row["outcome"]}'
          f'{"" if row["host_ok"] else " (host interface check failed)"}', flush=True)
    return row


HOST_COMMANDS = (
    'DRIVELEVEL -5', 'DRIVELEVEL 0', 'DRIVELEVEL -30', 'DRIVELEVEL -31', 'DRIVELEVEL 3', 'DRIVELEVEL x',
    'RETRIES 5', 'RETRIES 0', 'RETRIES 255', 'RETRIES 256', 'RETRIES x',
    'TUNE ?', 'TUNE -10', 'TUNE ?', 'TUNE OFF', 'TUNE 5', 'TUNE OFF',
    'IGNOREKISSDCD ON', 'IGNOREKISSDCD OFF', 'IGNOREKISSDCD x',
    'GATEWAY ON', 'GATEWAY OFF',
    'CWID ON', 'CWID OFF', 'PUBLIC ON', 'COMPRESSION ON', 'COMPRESSION OFF', 'CLEANTXBUFFER',
    'version', 'LISTEN on', 'bw2300', 'VERSION ', 'BW2300 ', 'LISTEN  ON', 'NOSUCH')
QUIET = ('IAMALIVE', 'BUSY ON', 'BUSY OFF')


def host_case(args, bw, stations):
    """Each host command goes to every station's host server; replies are compared line for line."""
    directory = args.out / f'host-bw{bw}-{args.call_a}-{args.call_b}'
    directory.mkdir(parents=True, exist_ok=True)
    now, rows = 0, []
    keys = [station.label for station in stations]
    with ExitStack() as resources:
        log = resources.enter_context((directory / 'trace.jsonl').open('w'))

        def tracer(side):
            return lambda event: log.write(json.dumps(dict(sample=now, side=side, event=event)) + '\n')
        endpoints = [station.open(args, bw, tracer(key), *((args.call_a, args.call_b) if i == 0
                                                           else (args.call_b, args.call_a)),
                                  directory / f'{station.log}-{key}.log', resources)
                     for i, (station, key) in enumerate(zip(stations, keys))]
        silence = np.zeros(BLOCK)

        def idle(blocks):
            nonlocal now
            for _ in range(blocks):
                for endpoint in endpoints:
                    endpoint.exchange(silence, now)
                now += BLOCK

        with ExitStack() as driving:
            for endpoint in endpoints:
                driving.enter_context(endpoint.driving())
            # Start-up status lines arrive on their own timers; let them pass before comparing replies.
            idle(1000)
            for line in HOST_COMMANDS:
                marks = [len(endpoint.messages) for endpoint in endpoints]
                for endpoint in endpoints:
                    endpoint.command(line)
                idle(50)
                replies = [[m for m in endpoint.messages[mark:] if m not in QUIET]
                           for endpoint, mark in zip(endpoints, marks)]
                rows.append(dict(command=line, **dict(zip(keys, replies)),
                                 agree=all(r == replies[0] for r in replies)))
    result = dict(bw=bw, call_a=args.call_a, call_b=args.call_b, stations=keys, commands=rows,
                  ok=all(r['agree'] for r in rows))
    (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    width = max(len(repr(r['command'])) for r in rows)
    (directory / 'summary.txt').write_text('\n'.join(
        f'{r["command"]!r:<{width}}  {"agree " if r["agree"] else "DIFFER"}  '
        + '  '.join(f'{key}={" | ".join(r[key]) or "-"}' for key in keys)
        for r in rows) + '\n')
    print(f'host bw{bw}: {sum(r["agree"] for r in rows)}/{len(rows)} commands agree', flush=True)
    return result


def host_cases(args, stations):
    results = [host_case(args, bw, stations) for bw in args.bw or [2300]]
    (args.out / 'result.json').write_text(json.dumps(dict(provenance=args.provenance, kind='host',
                                                          cases=results), indent=2) + '\n')
    return all(r['ok'] for r in results)


def summary(result, out, legend):
    def number(value):
        return '-' if value is None else f'{value:.2f}'

    rows = [('bw', 'caller', 'outcome', 'host', 'connect s', 'A->B s', 'B->A s', 'A->B level', 'B->A level')]
    failed = []
    for row in result['cases']:
        def heard(side):
            found = row['levels'].get(side, {}).get('rx', {})
            return f'{found.get("highest") or "-"}/{found.get("final") or "-"}'
        rows.append((row['bw'], row['caller'], row['outcome'], 'ok' if row['host_ok'] else 'FAIL',
                     number(row['timing'].get('connect_seconds')),
                     number(row['timing'].get('a-to-b', {}).get('seconds')),
                     number(row['timing'].get('b-to-a', {}).get('seconds')),
                     heard('b'), heard('a')))
        for side, host in row['host'].items():
            bad = [name for name, value in host['checks'].items() if value is False]
            if bad:
                failed.append(f'bw={row["bw"]} caller={row["caller"]} side={side}: {", ".join(bad)}')
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = ['  '.join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    lines += ['', legend,
              'Levels are highest/final as the receiving side reported them in BITRATE RX lines.']
    if failed:
        lines += ['', 'Host interface checks failed:'] + failed
    lines += ['', 'Traces:'] + [row['trace'] for row in result['cases']]
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')


def session_cases(args, kind, a, b):
    start = time.monotonic()
    frozen = [(bw, caller) for bw in args.bw or [500, 2300, 2750] for caller in args.caller or callers(a, b)]
    print(json.dumps(dict(inventory=frozen)), flush=True)
    rows = []
    for bw, caller in frozen:
        rows.append(run_case(args, bw, caller, a, b))
        if not rows[-1]['ok'] and not args.keep_going:
            break
    result = dict(provenance=args.provenance, kind=kind, stations=dict(a=a.name, b=b.name), cases=rows,
                  inventory=frozen, complete=len(rows) == len(frozen), ok=all(r['ok'] for r in rows),
                  elapsed_seconds=time.monotonic() - start)
    (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    summary(result, args.out, f'A is {a.name}; B is {b.name}.')
    return result['ok']


def parser(doc, kinds, labels):
    """Options every kit takes; `kinds` maps each run kind to its caller labels (none for host)."""
    p = argparse.ArgumentParser(description=doc)
    p.add_argument('kind', choices=list(kinds))
    p.add_argument('--bw', type=int, choices=[500, 2300, 2750], action='append')
    p.add_argument('--caller', choices=labels, action='append', help='which station calls; see the README')
    p.add_argument('--registered', action='store_true', help='high speed capable at both stations')
    p.add_argument('--call-a', default='N0CALL', help='A station call')
    p.add_argument('--call-b', default='N1CALL', help='B station call')
    p.add_argument('--dial', help="spelling the caller dials, when it differs from the answerer's MYCALL")
    p.add_argument('--idle', type=float, default=0,
                   help='seconds the link idles after CONNECTED before the first payload')
    p.add_argument('--application-gap', type=float, default=0,
                   help='seconds between the A->B delivery and B sending')
    p.add_argument('--compression', choices=['OFF', 'TEXT', 'FILES'], default='OFF')
    p.add_argument('--bytes', type=int, default=256)
    p.add_argument('--record-audio', action='store_true')
    p.add_argument('--keep-going', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    return p


def checked(p, kinds, argv=None):
    args = p.parse_args(argv)
    for name in ('bw', 'caller'):
        if getattr(args, name):
            setattr(args, name, list(dict.fromkeys(getattr(args, name))))
    allowed = kinds[args.kind]
    if args.caller and not set(args.caller) <= set(allowed):
        p.error(f'{args.kind} callers are {" and ".join(allowed) or "not selectable"}')
    if args.bytes < 1 or not 0 <= args.idle < 3600 or not 0 <= args.application_gap < 3600:
        p.error('--bytes must be positive and --idle and --application-gap from 0 to 3600 seconds')
    args.out = args.out.expanduser().resolve()
    return args


def provenance(kits):
    """Kestrel's source, every peer kit's pinned selection and the harness files that ran."""
    return dict(kestrel_provenance(),
                peers={kit.KIT: kit.provenance() for kit in kits},
                harness_sha256={**{name: sha256(INTEROP / name) for name in SHARED_FILES},
                                **{f'{kit.KIT}/{name}': sha256(kit.HERE / name) for kit in kits
                                   for name in kit.HARNESS_FILES}},
                platform=sys.platform, python=sys.version,
                process_nice=os.getpriority(os.PRIO_PROCESS, 0), argv=sys.argv,
                thread_caps={k: os.environ.get(k) for k in CAPS})


def start(args, kits):
    if args.out.exists():
        raise RuntimeError('--out must be a fresh directory')
    for kit in kits:
        kit.validate()
    args.out.mkdir(parents=True)
    args.provenance = provenance(kits)
