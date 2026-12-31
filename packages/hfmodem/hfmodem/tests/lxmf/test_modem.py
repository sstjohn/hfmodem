# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""No device I/O. Time includes every MODEM73 burst and change of direction."""
import random

import numpy as np
import pytest

from hfmodem.ax25 import frame
from hfmodem.lxmf import Monitor
from hfmodem.lxmf.interface import AX25, Modem73, unframe
from hfmodem.modem73 import Modem, Packet
from .test_station import NOTICE, pair


def body(size):
    words = ('station morning wind low rain clearing night arrival signal road open '
             'north crew ready departure tomorrow water return route traffic radio '
             'weather office test message call report received contact check mail').split()
    return ' '.join(random.Random(size).choices(words, k=size)).encode()[:size]


def channel(samples, rng, db, fading):
    power = np.mean(samples[40800:]**2)
    noise = rng.normal(size=len(samples)) * np.sqrt(8*power*10**(-db/10))
    if fading:
        t = np.arange(len(samples))/48000
        samples = samples*(.93 + .27*np.sin(2*np.pi*.47*t+rng.uniform(0, 2*np.pi)))
    return samples+noise


def simulate(mode, size, db, fading, *, lose=None, repeat=False, reverse=False):
    rng = np.random.default_rng(917+size+db)
    a, z = pair(mode)
    left, right = (Modem73(call, 'R1', ui='CQ') for call in ('K1ABC', 'K2ABC'))
    a.bitrate, z.bitrate = left.bitrate, right.bitrate
    content = body(size)
    raw = a.compose(z.address, content, b'Test')
    a.send(raw)
    listener = Monitor()
    turns = count = total = frames = 0
    elapsed = 0.
    last = None
    for _ in range(50):
        if not a.queue and not z.queue:
            times = [s.deadline for s in (a, z) if s.deadline]
            if not times:
                break
            wait = max(0, min(times)-a.clock())+.01
            elapsed += wait
            a.clock.now += wait
            a.tick()
            z.tick()
        for tx, rx, src, dest in ((left, right, a, z), (right, left, z, a)):
            if not src.queue:
                continue
            packets = src.take()
            if reverse:
                packets.reverse()
            if repeat:
                packets = [p for raw_packet in packets for p in (raw_packet, raw_packet)]
            if tx != last:
                turns += 1
                last = tx
                elapsed += tx.turnaround
                a.clock.now += tx.turnaround
                tx.feed(np.zeros(round(48000*tx.turnaround)), elapsed)
            while tx.modem.busy:
                gap = max(.05, tx.modem.busy_until-tx.modem.time+.01)
                elapsed += gap
                a.clock.now += gap
                tx.feed(np.zeros(round(48000*gap)), elapsed)
            waves = tx.send(packets, elapsed)
            for packet, samples in zip(packets, waves, strict=True):
                duration = len(samples)/48000
                assert duration == pytest.approx(tx.seconds(len(packet)), abs=1e-8)
                elapsed += duration
                a.clock.now += duration
                count += len(packet)
                total += len(tx.frame(packet))
                frames += 1
                y = channel(samples, rng, db, fading)
                decoded = rx.feed(np.zeros_like(y) if frames == lose else y, elapsed)
                for received in decoded:
                    assert rx.last_call == tx.call
                    assert received == packet
                    listener.feed(received)
                    dest.feed(received)
            src.sent(a.clock())
    assert a.status == 'delivered'
    told = [NOTICE] if mode == 'open' else []
    assert [m.content for m in z.received] == [*told, content]
    assert z.received[-1].wire == raw and z.received[-1].verified
    if not lose:
        assert [m.content for m in listener.received] == ([] if mode == 'private' else [*told, content])
    return count, total, turns, round(elapsed, 2), frames, left.bitrate


@pytest.mark.parametrize('db,fading', [(0, False), (0, True), (6, False), (6, True)])
@pytest.mark.parametrize('mode', ['private', 'open', 'plain'])
@pytest.mark.parametrize('size', [500, 4096])
def test_modem(mode, size, db, fading):
    simulate(mode, size, db, fading)


def test_short_ax25_control(monkeypatch):
    adapter = Modem73('K1ABC')
    ua = bytes.fromhex('966282848640609664b0b2b440e173')
    packet = Packet(ua + b'\xa3\xf9', 'R0', None, 22.7, 0.)
    monkeypatch.setattr(adapter.modem, 'feed', lambda _: [packet])
    assert adapter.feed([], 0.) == [ua]
    monkeypatch.setattr(adapter.modem, 'send', lambda raw: raw)
    with pytest.raises(ValueError):
        adapter.send([bytes(15)], 4.)
    assert adapter.send([ua], 4.) == [ua]


PADDED = bytes.fromhex('82a0b4a49ca660ae6282ae20206703f0')


def test_a_short_callsign_padded_with_plain_spaces():
    raw = b'\x08'+bytes(499)
    assert unframe(PADDED+raw) == (raw, 'W1AW-3')
    assert unframe(raw) == (raw, None)
    with pytest.raises(ValueError):
        frame.parse(PADDED+raw)
    rx, tx = Modem73('K1ABC'), Modem('W1AW', 'O17', fragment=True)
    samples = tx.send(PADDED+raw)
    assert rx.feed(samples, len(samples)/48000) == [raw]
    assert rx.last_call == 'W1AW-3'


def test_answers_use_the_framing_that_was_heard():
    raw = b'\x08'+bytes(120)
    near, far = Modem73('K1ABC'), Modem73('K2ABC', ui=AX25)
    now = 0.
    for tx, rx, heard in ((near, far, []), (far, near, [raw]), (near, far, [raw])):
        now = max(now, tx.turn_at)+4
        tx.feed(np.zeros(4*48000), now)
        samples, = tx.send([raw], now)
        now += len(samples)/48000
        assert rx.feed(samples, now) == heard
    assert near.ui == AX25 and far.last_call == 'K1ABC'
    assert near.frame(raw)[:16] == bytes.fromhex('82a0b4a49ca6e09662828486406103f0')
    near.feed(Modem73('K3ABC').send([raw], 0)[0], now+60)
    assert near.ui is None


def test_the_kiss_port_sees_the_frame_itself():
    rx, tx = Modem73('K1ABC', passthrough=True), Modem('W1AW', 'O17', fragment=True)
    raw = PADDED+b'\x08'+bytes(499)
    samples = tx.send(raw)
    assert rx.feed(samples, len(samples)/48000) == [raw]
    rx.feed(np.zeros(4*48000), 60)
    assert len(rx.send([raw], 60)) == 1


def test_raw_ofdm():
    tx, rx = Modem73('K1ABC'), Modem73('K2ABC')
    raw = b'\x08'+bytes(499)
    samples, = tx.send([raw], 0)
    assert len(samples)/48000 == pytest.approx(tx.seconds(len(raw)))
    with pytest.raises(BlockingIOError):
        tx.send([raw], 1)
    assert rx.feed(samples, len(samples)/48000) == [raw]
    assert rx.last_call == 'K1ABC'
    with pytest.raises(ValueError):
        Modem73('K1ABC', 'R1')


@pytest.mark.slow
@pytest.mark.parametrize('mode', ['private', 'open', 'plain'])
def test_waveform_retries(mode):
    frames = simulate(mode, 4096, 6, False)[4]
    for i in range(1, frames+1):
        simulate(mode, 4096, 0 if i % 2 else 6, i % 3 != 0, lose=i)
    simulate(mode, 4096, 0, True, repeat=True)
    simulate(mode, 4096, 0, True, reverse=True)
