# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A CHAT OFF caller hangs up after the first over of the peer's delivery."""
import numpy as np
import pytest

from hfmodem.kestrel.host.staged_runtime import StagedHostRuntime
from .two_stations import DELAY, FS


def contact(bw, *, silent=False):
    rng = np.random.default_rng(1)
    data = rng.bytes(600)
    ends = [StagedHostRuntime(mycall=call, bandwidth=bw, chat=False, high_speed=False)
            for call in ('W9SSJ', 'W1AW')]
    keyed = [[], []]
    sequence = [0, 0]
    got, overs, down = bytearray(), [], {}

    def record(i, ack):
        for tx in ack.transmissions:
            pcm = np.asarray(tx.pcm)
            power = np.mean(pcm[pcm != 0] ** 2) if np.any(pcm) else 1.
            keyed[i].append((tx, pcm / np.sqrt(power)))
        if ack.delivery:
            assert i == 0
            got.extend(ack.delivery)
            overs.append(ack.sample)
        for at, name, *_ in ack.callbacks:
            if name == 'modem_disconnected':
                down[i] = at

    def host(i, at, *command):
        record(i, ends[i].admit_host(at, sequence[i], *command))
        sequence[i] += 1

    for i, end in enumerate(ends):
        end.complete_interval(0)
        host(i, 0, 'listen', True)
        record(i, end.dispatch_timers(0))
    at = 137
    for end in ends:
        end.complete_interval(at)
    host(0, at, 'connect', 'W1AW')
    for i, end in enumerate(ends):
        record(i, end.dispatch_timers(at))

    sent = hung_up = False
    while at < 120 * FS:
        due = [n for end in ends if (n := end.next_event_sample()) is not None and n > at]
        stop = min([at + 960, *due])
        air = rng.normal(0, np.sqrt(8 / 10 ** 2.5), (2, stop - at))
        for end in ends:
            end.complete_interval(stop)
        for i, end in enumerate(ends):
            for tx, pcm in keyed[i].copy():
                first = tx.start_sample + DELAY
                lo, hi = max(at, first), min(stop, tx.end_sample + DELAY)
                if hi > lo and not (silent and i == 1 and len(overs) >= 2):
                    air[1 - i, lo - at:hi - at] += pcm[lo - first:hi - first]
                if tx.end_sample == stop:
                    record(i, end.complete_tx(tx.token, stop, 'sent'))
            keyed[i] = [item for item in keyed[i] if item[0].end_sample + DELAY > stop]
        for i, end in enumerate(ends):
            record(i, end.receive(stop, .1 * air[i], sample_start=at))
        if not sent and all(end.modem.connected for end in ends):
            host(1, stop, 'send', data)
            sent = True
        if overs and not hung_up:
            assert len(overs) == 1 and len(got) < len(data)
            host(0, stop, 'disconnect')
            hung_up = True
        for i, end in enumerate(ends):
            for run in (end.dispatch_host, end.dispatch_timers, end.barrier):
                record(i, run(stop))
        at = stop
        if 0 in down and (silent or 1 in down or at > down[0] + 5 * FS):
            break
    assert hung_up and 0 in down, (overs, down)
    assert all(not ends[i].modem.connected for i in down)
    return data, bytes(got), overs, down


@pytest.mark.parametrize('bw', ['2300', '500'])
def test_caller_waits_for_the_whole_delivery(bw):
    data, got, overs, down = contact(bw)
    assert got == data, (len(got), overs, down)
    assert 1 in down and abs(down[1] - down[0]) <= 5 * FS, down


def test_caller_closes_when_the_peer_falls_silent_after_two_overs():
    data, got, overs, down = contact('2300', silent=True)
    assert len(overs) == 2 and got == data[:len(got)]
    assert overs[1] + 6 * FS <= down[0] <= overs[0] + 60 * FS
