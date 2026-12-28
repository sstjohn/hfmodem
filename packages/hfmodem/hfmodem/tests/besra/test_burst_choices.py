# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which formats a station sends at its default settings, whatever the path does."""
from collections import Counter

import numpy as np
import pytest

from hfmodem.besra.burst import wire
from hfmodem.besra.burst.formats import CONTROL_STEPS, format_at
from hfmodem.besra.burst.receiver import Frame, Word
from .test_burst import hear, key, payload, stream

SHORT = {50, 51, 52, *range(54, 64)}
CARRIERS = {
    500: {*range(1, 15), 24, 42},
    1000: {*range(1, 16), 24},
    2000: {0, 1, 2, *range(4, 16), 19, 24},
    2400: {0, 1, 2, *range(4, 16), 19, 24},
}
TONES = {
    500: {*range(33, 38), 39, 40, 41},
    1000: {*range(33, 38), 39, 40, 41},
    2000: {*range(32, 38), 39, 40, 41, 42},
    2400: {*range(32, 38), 39, 40, 41, 42},
}
WIDTHS = sorted(CARRIERS)


class Contact:
    """A sender, and what a peer on a made-up path lets it know."""

    def __init__(self, width, snr, size, rng, *, short, longest, wide_flags=False, wide=False):
        self.a = stream(width=width, snr=snr, outbound=payload(size), longest=longest, wide=wide)
        self.a.started = True
        self.width, self.rng, self.short, self.wide_flags = width, rng, short, wide_flags
        self.now, self.fading, self.silent, self.lost_42 = 0., False, 0, False
        self.synced = self.headed = False
        self.tone_run, self.data = (0, 0), Counter()

    @property
    def tones_open(self):
        return self.fading or self.silent > 1

    def controls(self, frames):
        for frame, _ in frames:
            if frame.fmt.control:
                assert frame.fmt.id in CONTROL_STEPS
                assert (frame.fmt.id == 38) <= self.tones_open

    def send(self):
        """The next data transmission, past any polls that nobody answers."""
        while True:
            keyed = key(self.a, self.now)
            if keyed is None:
                self.now += 1.
                continue
            frames, seconds = keyed
            self.now += seconds
            self.controls(frames)
            if not frames[-1][0].fmt.control:
                self.check(frames[-1][0])
                return frames[-1][0]

    def check(self, frame):
        fmt, room = frame.fmt, self.a._longest
        self.data[fmt.id] += 1
        if fmt.tone:
            assert self.tones_open and fmt.id in TONES[self.width]
            assert len(frame.words) <= 1
            if fmt.synced:
                assert fmt.id == 39 or self.synced
            elif self.synced and not self.headed:
                assert self.tone_run[0] == 42 or self.tone_run[1] >= 3
            else:
                assert self.headed or format_at(39, self.width).seconds(1) > room
        elif fmt.short:
            assert self.short and self.width >= 2000 and fmt.id in SHORT
        elif 25 <= fmt.id <= 31:
            assert self.a._wide and self.a._peer_wide
        else:
            assert fmt.id in CARRIERS[self.width]
            assert not (fmt.id == 42 and self.lost_42)

    def silence(self, frame):
        self.silent += not frame.fmt.tone
        self.lost_42 |= frame.fmt.id == 42 and not frame.fmt.tone

    def answer(self, frame, share, fading, snr):
        """The peer answers in the format it was asked for, and says how much arrived."""
        a, fmt = self.a, frame.fmt
        count = len(a._flight)
        got = round(share * count)
        if got and fmt.synced:
            self.synced = True
            last, count = self.tone_run
            self.tone_run = fmt.id, count + 1 if fmt.id == last else 1
        elif got and fmt.tone:
            self.headed = True
        self.silent = 0
        step = min(a._asked(), 5)
        reply = format_at(CONTROL_STEPS[step], self.width)
        if reply.id == 23:
            self.fading = fading
        said = bytearray(wire.Control(
            wire.ANSWERING, a.counter & 0xffff, (1 << got) - 1,
            a._flight[got - 1].end if got else a.base, 0, int(self.rng.integers(0, 5)),
            snr=snr, measured=bool(got), short=self.short).pack())
        said[2] |= 0x28 * self.wide_flags
        heard = Frame(reply, 0, 0., 0., 1, snr=snr, path_snr=snr,
                      fading=fading and not reply.tone)
        hear(a, [(heard, [Word(0, wire.pack_control(bytes(said), a.session), np.zeros(reply.n))])],
             self.now)


def run(width, snr, size, seed, *, loss, fades, sends=14, **kw):
    rng = np.random.default_rng([width, seed, round(snr) + 50, size])
    c = Contact(width, snr, size, rng, **kw)
    for _ in range(sends):
        frame = c.send()
        told, fading = snr + rng.normal(0, 2), rng.random() < fades
        what = rng.random()
        if what < loss / 2:
            c.silence(frame)
            continue
        share = 0. if what < loss else rng.choice([.5, 1., 1.])
        c.answer(frame, share, fading, float(told))
        if not c.a.out:
            break
    return c.data


@pytest.mark.parametrize('longest', [23., 34.])
@pytest.mark.parametrize('width', WIDTHS)
def test_only_formats_a_stock_station_sends_go_out_by_default(width, longest):
    seen = Counter()
    for snr in range(-16, 42, 3):
        for size in (20, 150, 390, 900, 5000, 30000):
            for seed, (loss, fades) in enumerate([(0., 0.), (.3, 0.), (.6, .5), (.95, 1.)]):
                for short in (False, True):
                    seen += run(width, float(snr), size, seed, loss=loss, fades=fades,
                                short=short, longest=longest, wide_flags=True)
    assert not set(range(25, 32)) & set(seen)
    # The sweep has reached what it is there to test.
    assert {1, 4, 8, 11, 13, 24} <= set(seen)
    assert any(f in TONES[width] and f not in CARRIERS[width] for f in seen)
    assert (39 in seen) == (longest > 29)
    assert bool(SHORT & set(seen)) == (width >= 2000)


@pytest.mark.parametrize('width', WIDTHS)
def test_an_unusual_length_or_loss_brings_no_other_format_from_the_table(width):
    for size in (1, 60, 399, 400, 1000, 9000):
        for snr in np.arange(-20., 45., .5):
            a = stream(width=width, snr=float(snr), outbound=payload(size))
            for room in (23., 17., 9.):
                for failures in (0, 1, 3):
                    a._failures = failures
                    fid = a._choose(size, room).id
                    assert fid in CARRIERS[width]
                    assert fid != 3 or size >= 400 or failures


@pytest.mark.parametrize('width', WIDTHS)
def test_fast_fading_seen_in_a_short_answer_asks_for_a_long_one_first(width):
    a = stream(width=width, snr=14., outbound=payload(5000), longest=34.)
    a.started = True

    def answered(fid, fading):
        frame = key(a, answered.now)[0][-1][0]
        fmt = format_at(fid, width)
        word = wire.pack_control(wire.Control(wire.ANSWERING, a.counter, snr=12.).pack(), a.session)
        hear(a, [(Frame(fmt, 0, 0., 0., 1, path_snr=12., fading=fading),
                  [Word(0, word, np.zeros(fmt.n))])], answered.now + 20)
        answered.now += 30
        return frame.fmt

    answered.now = 0.
    assert not answered(22, True).tone
    assert not a._spread and a._asked() == 4
    assert not answered(23, True).tone
    assert answered(38, False).id == 39


@pytest.mark.parametrize('width', [2000, 2400])
@pytest.mark.parametrize('ours,theirs', [(False, True), (True, False), (True, True)])
def test_wide_formats_want_both_stations(width, ours, theirs):
    a = stream(width=width, snr=14., outbound=payload(30000), wide=ours)
    a.started = True
    frame = key(a, 0.)[0][-1][0]
    assert not 25 <= frame.fmt.id <= 31
    a._take(wire.Control(wire.ANSWERING, a.counter, (1 << len(a._flight)) - 1, a.sent, snr=14.,
                         measured=True, wide=theirs), False)
    wide = {a._choose(30000, 23.).id for a.path in np.arange(8., 26.)} & set(range(25, 32))
    assert bool(wide) == (ours and theirs)
