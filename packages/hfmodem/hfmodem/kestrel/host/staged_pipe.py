# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private, device-free staged-sample/1 pipe for interoperability sweeps.

Usage: python -m hfmodem.kestrel.host.staged_pipe BW CALL REMOTE REGISTERED COMPRESSION
PCM is the native, unscaled float64 waveform. TX requests only read frozen PCM;
they cannot advance the clock or dispatch a continuation.
"""
from hfmodem.core.staged_pipe import MAX_REQUEST_BYTES, Pipe, event_line, read_exact, run
from .staged_runtime import StagedHostRuntime

__all__ = ['MAX_REQUEST_BYTES', 'PipeOwner', 'main', 'read_exact']


class PipeOwner(Pipe):
    def __init__(self, bandwidth, call, remote, registered, compression):
        super().__init__(remote)
        self.runtime = StagedHostRuntime(mycall=call, bandwidth=bandwidth,
            high_speed=registered, compression=compression)
        self.runtime.modem.set_listen(True)
        self.runtime.modem._poll(timers=False)

    @property
    def sample(self):
        return self.runtime.sample

    def next_event_sample(self):
        return self.runtime.next_event_sample()

    def collect(self, ack):
        self.transmissions.extend(ack.transmissions)
        events = [event_line(name, args, kwargs) for _, name, args, kwargs in ack.callbacks
                  if name != 'modem_data_received']
        if ack.delivery:
            events.append('DATA:'+ack.delivery.hex())
        return events

    def host(self, sample, sequence, name, *arguments):
        return self.collect(self.runtime.admit_host(sample, sequence, name, *arguments))

    def stage(self, sample, stage, samples):
        runtime = self.runtime
        if stage == 'COMPLETE':
            ack = runtime.complete_interval(sample)
        elif stage == 'TX-COMPLETE':
            runtime._admit(sample, stage)
            events = []
            for tx in tuple(self.transmissions):
                if tx.end_sample == sample:
                    events.extend(self.collect(runtime.complete_tx(tx.token, sample, 'sent')))
            self.transmissions = [tx for tx in self.transmissions if tx.end_sample > sample]
            return events + self.collect(runtime._ack(stage))
        elif stage == 'RX':
            ack = runtime.receive(sample, samples, sample_start=sample-len(samples))
        elif stage == 'HOST':
            ack = runtime.dispatch_host(sample)
        elif stage == 'TIMERS':
            ack = runtime.dispatch_timers(sample)
        else:
            ack = runtime.barrier(sample)
        return self.collect(ack)

    def close(self):
        runtime = self.runtime
        if runtime._tx is not None:
            runtime.complete_interval(runtime.sample)
            runtime.complete_tx(runtime._tx[0].token, runtime.sample, 'cancelled')


def main(argv=None, *, owner_factory=PipeOwner):
    return run(argv, owner_factory, (500, 2300, 2750), __doc__)


if __name__ == '__main__':
    raise SystemExit(main())
