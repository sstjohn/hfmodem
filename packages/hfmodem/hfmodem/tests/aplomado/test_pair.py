# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two clocks on one simulated half-duplex path with noise and a fading echo."""
import random

import numpy as np
import pytest

from hfmodem.aplomado import messages, wave
from hfmodem.aplomado.receiver import Receiver
from hfmodem.aplomado.session import Driver, Session
from hfmodem.core.rates import CARD_RATE_HZ as RATE


@pytest.mark.parametrize('narrow', [False, True], ids=['2800', '500'])
def test_file_each_way(narrow):
    calls = ('A1AA', 'B2BB')
    ends = [Session(calls=[call], narrow=narrow, listening=True, rng=random.Random(i + 1))
            for i, call in enumerate(calls)]
    drivers = [Driver(end, Receiver(), lambda: now) for end in ends]
    files = [(f'{call}.bin', random.Random(i).randbytes(size))
             for i, (call, size) in enumerate(zip(calls, (431, 183)))]
    rng = np.random.default_rng(1)
    block = RATE // 20
    echo = RATE // 1000
    quiet = np.zeros(block, np.float32)
    air = [quiet, quiet]
    started = False
    ends[0].call(*calls)
    for at in range(0, 300 * RATE, block):
        now = (at + block) / RATE
        t = (at + np.arange(block)) / RATE
        for i, driver in enumerate(drivers):
            x = air[1-i]
            if len(air[i]) > echo:
                driver.feed(quiet)
                continue
            samples = rng.normal(0, .01, block)
            if len(x) > echo:
                samples += x[echo:echo+block] * (.75 + .5 * np.sin(2*np.pi*.11*t+i))
                samples += x[:block] * .5 * np.sin(2*np.pi*.07*t+1+i)
            driver.feed(samples)
        for i, driver in enumerate(drivers):
            air[i] = air[i][block:]
            if len(air[i]) > echo:
                continue
            if turn := driver.due():
                y = turn.burst.samples(wave)
                lead = RATE // 10
                air[i] = np.pad(y, (lead + echo, -(len(y) + echo) % block + echo))
                driver.sent(now + lead / RATE, now + (lead + len(y)) / RATE)
        if not started and all(end.connected for end in ends):
            for end, file in zip(ends, files):
                end.file(*file)
            started = True
        if started and all(not end.link.outbox.waiting() for end in ends):
            break
    for i, end in enumerate(ends):
        assert [event[1:] for event in end.events if event[0] == 'file'] == [files[1-i]]
        assert end.progress(messages.FILE) == (len(messages.file_transfer(*files[i])), 0)


@pytest.mark.parametrize('gap', [0, .1, .2])
def test_queued_data_waits_for_narrow_burst_following_short_ack(gap):
    from hfmodem.aplomado import frames as f
    from hfmodem.aplomado.session import Burst
    from .channel import Channel

    c = Channel(narrow=True)
    c.connect()
    c.a.write(b'first')
    c.run(lambda: c.sent(f.ACK))
    c.a.write(b'next')
    receiver = Receiver()
    driver = Driver(c.a, receiver, lambda: now, origin=c.now)
    now = c.now
    assert not driver.due()
    ack = c.sent(f.ACK)[0].samples(wave)
    part = f.Part(messages.MAIL, 0, 0, b'answer')
    frame = f.Frame(f.DATA, 'B2BB', 'A1AA', 7, c.a.peer.session, 0, messages.MAIL, part)
    reply = Burst(frame, 'N1', 1500.).samples(wave)
    samples = np.concatenate((ack, np.zeros(round(gap * RATE)), reply))
    samples += np.random.default_rng(3).normal(0, .08, len(samples))
    for i in range(0, len(samples), RATE // 20):
        block = samples[i:i + RATE // 20]
        now = c.now + (i + len(block)) / RATE
        driver.feed(block)
        assert driver.due() is None, (now - c.now, len(ack) / RATE)
    assert c.a.confirmed == 5
    assert ('data', b'answer') in c.a.events
