# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Two stations on one simulated channel, run on the sample clock."""
import numpy as np

FS, DELAY = 48000, 2400


def carry(ends, data, rng, *, seconds, sender=0, step=960,
          noise=np.sqrt(8 / 10 ** 2.5)):
    """What of ``data`` arrives at the far end when the first station calls the second
    and ``sender`` has it to send."""
    sent = 0

    def commands(host, at, got):
        nonlocal sent
        if sent < len(data) and all(end.modem.connected for end in ends):
            host(sender, at, 'send', data[sent:sent + 4096])
            sent += 4096
        return len(got[1 - sender]) >= len(data)

    got = exchange(ends, rng, commands, seconds=seconds, step=step, noise=noise)
    return bytes(got[1 - sender])


def _mix(samples, at, local, peer):
    stop = at + len(samples)
    for tx, pcm in peer:
        first = tx.start_sample + DELAY
        lo, hi = max(at, first), min(stop, tx.end_sample + DELAY)
        if hi > lo:
            samples[lo - at:hi - at] += pcm[lo - first:hi - first]
    for tx, _ in local:
        lo, hi = max(at, tx.start_sample), min(stop, tx.end_sample)
        if hi > lo:
            samples[lo - at:hi - at] = 0


def exchange(ends, rng, commands, *, seconds, step=960, noise=np.sqrt(8 / 10 ** 2.5),
             channel=None, observe=None):
    """Run until the host script finishes, applying channel impairments once per burst."""
    keyed, got, count = [[], []], [bytearray(), bytearray()], [0, 0]

    def record(i, ack):
        if observe:
            observe(i, ack)
        for tx in ack.transmissions:
            pcm = np.asarray(tx.pcm)
            power = np.mean(pcm[pcm != 0] ** 2) if np.any(pcm) else 1.
            pcm = pcm / np.sqrt(power)
            keyed[i].append((tx, channel(i, tx, pcm) if channel else pcm))
        got[i].extend(ack.delivery)

    def host(i, at, *command):
        record(i, ends[i].admit_host(at, count[i], *command))
        count[i] += 1

    for i, end in enumerate(ends):
        end.complete_interval(0)
        host(i, 0, 'listen', True)
        record(i, end.dispatch_timers(0))
    for end in ends:
        end.complete_interval(137)
    host(0, 137, 'connect', 'W1AW')
    for i, end in enumerate(ends):
        record(i, end.dispatch_timers(137))
    at = 137
    while at < seconds * FS:
        due = [n for end in ends if (n := end.next_event_sample()) is not None and n > at]
        stop = min([at + step, *due])
        air = [rng.normal(size=stop - at) * noise for _ in ends]
        for i in range(2):
            _mix(air[i], at, keyed[i], keyed[1 - i])
        done = [[tx for tx, _ in bursts if tx.end_sample == stop] for bursts in keyed]
        for i in range(2):
            keyed[i] = [item for item in keyed[i] if item[0].end_sample + DELAY > stop]
        for end in ends:
            end.complete_interval(stop)
        for i, end in enumerate(ends):
            for tx in done[i]:
                record(i, end.complete_tx(tx.token, stop, 'sent'))
        for i, end in enumerate(ends):
            record(i, end.receive(stop, .1 * air[i], sample_start=at))
        finished = commands(host, stop, got)
        for i, end in enumerate(ends):
            for run in (end.dispatch_host, end.dispatch_timers, end.barrier):
                record(i, run(stop))
        at = stop
        if finished:
            break
    return got
