# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private, device-free staged-sample/1 pipe for interoperability sweeps.

Usage: python -m hfmodem.kestrel.host.staged_pipe BW CALL REMOTE REGISTERED COMPRESSION
PCM is the native, unscaled float64 waveform. TX requests only read frozen PCM;
they cannot advance the clock or dispatch a continuation.
"""
import argparse
import json
import struct
import sys
from dataclasses import asdict, is_dataclass

import numpy as np

from .staged_runtime import StagedHostRuntime

# The sweep's bulk case admits 64 KiB encoded as hex plus its HOST envelope.
MAX_REQUEST_BYTES = 2 * 65536 + 256


def read_exact(stream, count):
    result = bytearray()
    while len(result) < count:
        part = stream.read(count-len(result))
        if not part:
            raise EOFError('truncated staged PCM')
        result.extend(part)
    return bytes(result)


class PipeOwner:
    def __init__(self, bandwidth, call, remote, registered, compression):
        self.runtime = StagedHostRuntime(mycall=call, bandwidth=bandwidth,
            high_speed=registered, compression=compression)
        self.remote = remote
        self.transmissions = []
        self.consumed = 0
        self.runtime.modem.set_listen(True)
        self.runtime.modem._poll(timers=False)

    def collect(self, ack):
        self.transmissions.extend(ack.transmissions)
        events = []
        for _, name, args, kwargs in ack.callbacks:
            if name == 'modem_data_received':
                continue
            if name == 'modem_connected':
                events.append('CONNECTED '+' '.join(map(str, args)))
            elif name == 'modem_disconnected':
                events.append('DISCONNECTED')
            elif name == 'modem_ptt':
                events.append('PTT '+('ON' if args[0] else 'OFF'))
            elif name == 'modem_buffer':
                events.append(f'BUFFER {args[0]}')
            elif name == 'log':
                events.append('LOG '+str(args[0]).replace('\n', ' '))
            else:
                values = [asdict(value) if is_dataclass(value) else value for value in args]
                events.append('EVENT '+json.dumps([name, values, kwargs], sort_keys=True))
        if ack.delivery:
            events.append('DATA:'+ack.delivery.hex())
        return events

    def request(self, line, stream):
        fields = line.split()
        runtime = self.runtime
        events, pcm = [], b''
        if fields[0] == 'STAGE' and len(fields) == 4:
            sample, stage, count = int(fields[1]), fields[2], int(fields[3])
            if not 0 <= count <= 480 or (stage != 'RX' and count):
                raise ValueError('invalid stage PCM count')
            if stage == 'COMPLETE':
                if sample != self.consumed:
                    raise ValueError('COMPLETE must follow consumed TX interval')
                ack = runtime.complete_interval(sample)
            elif stage == 'TX-COMPLETE':
                runtime._admit(sample, stage)
                for tx in tuple(self.transmissions):
                    if tx.end_sample == sample:
                        events.extend(self.collect(runtime.complete_tx(tx.token, sample, 'sent')))
                self.transmissions = [tx for tx in self.transmissions if tx.end_sample > sample]
                ack = runtime._ack(stage)
            elif stage == 'RX':
                samples = np.frombuffer(read_exact(stream, count*8), '<f8')
                ack = runtime.receive(sample, samples, sample_start=sample-count)
            elif stage == 'HOST':
                ack = runtime.dispatch_host(sample)
            elif stage == 'TIMERS':
                ack = runtime.dispatch_timers(sample)
            else:
                raise ValueError('unknown admission stage')
            events.extend(self.collect(ack))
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
            events.extend(self.collect(runtime.admit_host(sample, sequence, name, *arguments)))
            events.append(f'HOST-ACK {sample} {sequence}')
        elif fields[0] == 'BARRIER' and len(fields) == 2:
            sample = int(fields[1])
            ack = runtime.barrier(sample)
            events.extend(self.collect(ack))
            next_sample = runtime.next_event_sample()
            events.append(f'BARRIER-ACK {sample} {"none" if next_sample is None else next_sample}')
        elif fields[0] == 'TX' and len(fields) == 3:
            sample, count = int(fields[1]), int(fields[2])
            if sample != runtime.sample or sample != self.consumed or not 0 < count <= 480:
                raise ValueError('TX must read the next frozen interval')
            next_sample = runtime.next_event_sample()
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

    def close(self):
        runtime = self.runtime
        if runtime._tx is not None:
            runtime.complete_interval(runtime.sample)
            runtime.complete_tx(runtime._tx[0].token, runtime.sample, 'cancelled')


def main(argv=None, *, owner_factory=PipeOwner):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bandwidth', choices=('500', '2300', '2750'))
    parser.add_argument('call')
    parser.add_argument('remote')
    parser.add_argument('registered', choices=('true', 'false'))
    parser.add_argument('compression', choices=('OFF', 'TEXT', 'FILES'))
    args = parser.parse_args(argv)
    owner = owner_factory(args.bandwidth, args.call, args.remote, args.registered == 'true', args.compression)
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


if __name__ == '__main__':
    raise SystemExit(main())
