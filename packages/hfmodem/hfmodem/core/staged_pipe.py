# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Framing and the sample clock for private staged-sample pipes."""
import argparse
import json
import math
import struct
import sys
from dataclasses import asdict, dataclass, is_dataclass

import numpy as np

from .rates import CARD_RATE_HZ as RATE

# The sweep's bulk case admits 64 KiB encoded as hex plus its HOST envelope.
MAX_REQUEST_BYTES = 2 * 65536 + 256
V1, V2 = 'staged-sample/1', 'staged-sample/2'


def mode_table(data, controls):
    return {name: 'data' for name in data} | {'control:'+name: 'control' for name in controls}


def mode_lines(owner, width):
    if width not in owner.modes:
        raise ValueError('unknown bandwidth')
    return [f'{name} data {owner.window_bytes(width, name)}' if role == 'data' else f'{name} {role}'
            for name, role in owner.modes[width].items()] + [f'compression {owner.compression}']


def read_exact(stream, count):
    result = bytearray()
    while len(result) < count:
        part = stream.read(count-len(result))
        if not part:
            raise EOFError('truncated staged PCM')
        result.extend(part)
    return bytes(result)


def event_line(name, args, kwargs=()):
    if name == 'modem_connected':
        return 'CONNECTED '+' '.join(map(str, args))
    if name == 'modem_disconnected':
        return 'DISCONNECTED'
    if name == 'modem_ptt':
        return 'PTT '+('ON' if args[0] else 'OFF')
    if name == 'modem_buffer':
        return f'BUFFER {args[0]}'
    if name == 'log':
        return 'LOG '+str(args[0]).replace('\n', ' ')
    values = [asdict(value) if is_dataclass(value) else value for value in args]
    return 'EVENT '+json.dumps([name, values, kwargs], sort_keys=True)


class Pipe:
    flow = None
    protocol = V1

    def __init__(self, remote):
        self.remote = remote
        self.transmissions = []
        self.consumed = 0

    def request(self, line, stream):
        fields = line.split()
        events, pcm = [], b''
        if fields[0] == 'STAGE' and len(fields) == 4:
            sample, stage, count = int(fields[1]), fields[2], int(fields[3])
            if not 0 <= count <= 480 or (stage != 'RX' and count):
                raise ValueError('invalid stage PCM count')
            if stage == 'COMPLETE' and sample != self.consumed:
                raise ValueError('COMPLETE must follow consumed TX interval')
            if stage not in ('COMPLETE', 'TX-COMPLETE', 'RX', 'HOST', 'TIMERS'):
                raise ValueError('unknown admission stage')
            samples = np.frombuffer(read_exact(stream, count*8), '<f8') if stage == 'RX' else None
            events.extend(self.stage(sample, stage, samples))
            events.append(f'STAGE-ACK {sample} {stage}')
        elif fields[0] == 'HOST' and len(fields) >= 4:
            sample, sequence = int(fields[1]), int(fields[2])
            command, *args = fields[3:]
            if command == 'CONNECT':
                name, arguments = 'connect', (self.remote,)
            elif command == 'SEND' and len(args) == 1:
                name, arguments = 'send', (bytes.fromhex(args[0]),)
            elif command in ('DISCONNECT', 'ABORT') and not args:
                name, arguments = command.lower(), ()
            else:
                raise ValueError('unsupported staged host command')
            events.extend(self.host(sample, sequence, name, *arguments))
            events.append(f'HOST-ACK {sample} {sequence}')
        elif fields[0] == 'BARRIER' and len(fields) == 2:
            sample = int(fields[1])
            events.extend(self.stage(sample, 'BARRIER', None))
            next_sample = self.next_event_sample()
            events.append(f'BARRIER-ACK {sample} {"none" if next_sample is None else next_sample}')
        elif fields[0] == 'MODES' and len(fields) == 2 and self.protocol == V2:
            events.extend(mode_lines(self, int(fields[1])))
        elif fields[0] == 'FLOW' and len(fields) == 2 and self.flow is not None:
            if int(fields[1]) != self.sample:
                raise ValueError('FLOW must be at the current sample')
            pending, arq, free, storage = self.flow()
            events.append(f'FLOW {self.sample} {pending} {arq} {free} {self.admitted} {storage}')
        elif fields[0] == 'TX' and len(fields) == 3:
            sample, count = int(fields[1]), int(fields[2])
            if sample != self.sample or sample != self.consumed or not 0 < count <= 480:
                raise ValueError('TX must read the next frozen interval')
            next_sample = self.next_event_sample()
            if next_sample is not None and next_sample < sample+count:
                raise ValueError('TX interval crosses a pending native event')
            out = np.zeros(count, dtype='<f8')
            for tx in self.transmissions:
                lo, hi = max(sample, tx.start_sample), min(sample+count, tx.end_sample)
                if hi > lo:
                    out[lo-sample:hi-sample] += tx.pcm[lo-tx.start_sample:hi-tx.start_sample]
            pcm = out.tobytes()
            self.consumed = sample+count
        else:
            raise ValueError('unknown staged pipe request')
        return ('\n'.join(events)+'\n' if events else '').encode(), pcm


def run(argv, owner_factory, widths, description, *, catalog=None):
    parser = argparse.ArgumentParser(description=description)
    if catalog is not None:
        parser.add_argument('--modes', type=int, choices=widths)
        if argv is None:
            argv = sys.argv[1:]
        if any(arg.partition('=')[0] == '--modes' for arg in argv):
            print(*mode_lines(catalog, parser.parse_args(argv).modes), sep='\n')
            return 0
        parser.add_argument('--protocol', choices=(V1, V2), default=V2)
        parser.add_argument('--hold-mode')
    parser.add_argument('bandwidth', choices=tuple(map(str, widths)))
    parser.add_argument('call')
    parser.add_argument('remote')
    parser.add_argument('registered', choices=('true', 'false'))
    parser.add_argument('compression', choices=('OFF', 'TEXT', 'FILES'))
    args = parser.parse_args(argv)
    options = {}
    if catalog is not None:
        if args.hold_mode is not None and catalog.modes[int(args.bandwidth)].get(args.hold_mode) != 'data':
            parser.error('--hold-mode must name a data mode for this bandwidth')
        options.update(protocol=args.protocol, hold_mode=args.hold_mode)
    owner = owner_factory(args.bandwidth, args.call, args.remote, args.registered == 'true', args.compression,
                          **options)
    try:
        while line := sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1):
            if len(line) > MAX_REQUEST_BYTES or not line.endswith(b'\n'):
                raise ValueError('invalid staged request line')
            events, pcm = owner.request(line.decode('ascii').strip(), sys.stdin.buffer)
            sys.stdout.buffer.write(struct.pack('<I', len(events))+events+pcm)
            sys.stdout.buffer.flush()
    finally:
        owner.close()
    return 0


def at(seconds):
    """First sample whose float clock reaches a native deadline."""
    if not math.isfinite(seconds):
        return seconds
    sample = round(seconds*RATE)
    return sample + (sample/RATE < seconds)


def elapsed(start, delay, *, strict=False):
    sample = round((start+delay)*RATE)
    age = sample/RATE-start
    return sample + (age <= delay if strict else age < delay)


@dataclass(frozen=True)
class Transmission:
    start_sample: int
    end_sample: int
    pcm: np.ndarray


class SessionPipe(Pipe):
    """One synchronous session. Only HOST and TIMERS can start keying."""

    stages = ('COMPLETE', 'TX-COMPLETE', 'RX', 'HOST', 'TIMERS', 'BARRIER')
    rx_block = 4800

    def __init__(self, bandwidth, call, remote, registered, compression, *, protocol=V2, hold_mode=None):
        super().__init__(remote.upper())
        self.protocol, self.hold_mode = protocol, hold_mode
        self.call = call.upper()
        self.sample = self.rank = self.sequence = self.admitted = self.taken = 0
        self.rx_end = self.muted_until = 0
        self.partial = np.empty(0)
        self.events = []
        self.session = self.open_session(int(bandwidth), compression)
        self.reset_rx(0)

    @property
    def now(self):
        return self.sample/RATE

    def admit(self, sample, stage):
        if sample != self.sample:
            raise ValueError('admit COMPLETE before work at a new sample')
        rank = self.stages.index(stage)
        if rank < self.rank:
            raise ValueError('stage order must be COMPLETE, TX-COMPLETE, RX, HOST, TIMERS, BARRIER')
        self.rank = rank

    def host(self, sample, sequence, name, *args):
        self.admit(sample, 'HOST')
        if sequence != self.sequence:
            raise ValueError('host sequence must be the next unused sequence')
        if name == 'send':
            data, = args
            if len(data) > self.flow()[2]:
                raise ValueError('SEND exceeds native free space')
            self.send(data)
            self.admitted += len(data)
        elif name == 'connect':
            if self.transmissions:
                raise ValueError('transmission in progress')
            self.connect()
            self.admitted = self.taken = 0
            self.dispatch()
        elif name == 'disconnect':
            self.disconnect()
        else:
            self.abort()
        self.sequence += 1
        return self.collect()

    def next_event_sample(self):
        if self.transmissions:
            return self.transmissions[0].end_sample
        deadline = self.deadline()
        return max(self.sample, deadline) if math.isfinite(deadline) else None

    def stage(self, sample, stage, samples):
        if stage == 'COMPLETE':
            self.sample, self.rank = sample, 0
        self.admit(sample, stage)
        if stage == 'TX-COMPLETE' and self.transmissions and self.transmissions[0].end_sample == sample:
            self.transmissions.pop()
            self.notify('ptt', False)
            self.sent()
            self.reset_rx(sample)
        elif stage == 'RX':
            self.receive(samples)
        elif stage == 'TIMERS':
            self.dispatch()
        return self.collect()

    def receive(self, samples):
        start = self.sample-len(samples)
        if start < self.rx_end:
            raise ValueError('RX must be ordered PCM from an admitted interval')
        if start > self.rx_end and start > self.muted_until:
            self.partial = np.empty(0)
            self.reset_rx(start)
        self.rx_end = self.sample
        if self.transmissions or self.sample <= self.muted_until:
            return
        samples = samples[max(0, self.muted_until-start):]
        # Present identical detector windows and timestamps for every IPC cut.
        if len(self.partial):
            samples = np.concatenate((self.partial, samples))
        if len(samples) >= self.rx_block:
            self.hear(samples[:self.rx_block], self.sample-len(samples)+self.rx_block)
            samples = samples[self.rx_block:]
        self.partial = samples

    def dispatch(self):
        for _ in range(16):
            if self.transmissions or self.deadline() > self.sample:
                return
            pcm = self.due()
            if pcm is not None:
                self.muted_until = self.sample+len(pcm)
                self.transmissions.append(Transmission(self.sample, self.muted_until, pcm))
                self.partial = np.empty(0)
                self.notify('ptt', True)
                return
        raise RuntimeError('native timer dispatch did not quiesce')

    def notify(self, name, *args, **kwargs):
        if name == 'connected':
            self.admitted = self.taken = 0
        self.events.append((name, args, tuple(sorted(kwargs.items()))))

    def rounds(self):
        sizes = {}
        fresh = None
        for mode, size in self.frames():
            sizes[mode] = sizes.get(mode, 0)+size
            # Retransmissions precede any newly cut frames.
            if not mode.startswith('control:'):
                fresh = mode
        # A recut can return previously counted bytes to the queue.
        taken = max(0, self.admitted-self.flow()[0]-self.taken) if fresh else 0
        self.taken += taken
        for mode, size in sizes.items():
            yield f'ROUND {self.sample} {mode} {taken if mode == fresh else 0} {size}'

    def collect(self):
        lines, data = [], bytearray()
        for name, args, kwargs in self.events:
            if name == 'data_received':
                data.extend(args[0])
            elif name == 'warning':
                lines.append(event_line('log', args))
            else:
                lines.append(event_line('modem_'+name, args, kwargs))
                if name == 'ptt' and args[0] and self.protocol == V2:
                    lines.extend(self.rounds())
        self.events.clear()
        if data:
            lines.append('DATA:'+data.hex())
        return lines

    def close(self):
        self.transmissions.clear()
