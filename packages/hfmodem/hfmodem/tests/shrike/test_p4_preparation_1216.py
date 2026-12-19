# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Preparation reuse must preserve extent, carrier, pilots and ownership."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from hfmodem.shrike import p4prepare, p4rx, p4short
from hfmodem.shrike.p4receiver import P4Receiver


@p4prepare.reader
def signal(rx, audio, fs=48000, centre=1500.):
    return p4rx.audio_to_baseband(audio, fs, centre_hz=centre)


@p4prepare.reader
def pilots(rx, z, cfo=0., start=0, long=False):
    return (p4short.place_long(z, start, cfo) if long
            else p4short.place_short(z, start, cfo, acquisition=True))


def test_shared_readers_keep_immutable_exact_samples(monkeypatch):
    rx = P4Receiver()
    audio = np.random.default_rng(1216).normal(size=48000)
    expected = p4rx.audio_to_baseband(audio, 48000)
    calls = []
    original = p4rx.hilbert
    monkeypatch.setattr(p4rx, 'hilbert', lambda x: (calls.append(len(x)), original(x))[1])
    first = signal(rx, audio)
    second = signal(rx, audio.copy())
    assert first is second and calls == [48000]
    assert not first.flags.writeable
    np.testing.assert_array_equal(first, expected)
    with pytest.raises(ValueError):
        first[0] = 0
    assert p4rx.audio_to_baseband(audio, 48000).flags.writeable
    assert p4prepare._current.get() is None


@pytest.mark.parametrize('change', ['tail', 'extent', 'rate', 'centre'])
def test_changed_input_cannot_reuse_conversion(change):
    rx = P4Receiver()
    audio = np.random.default_rng(1217).normal(size=48000)
    first = signal(rx, audio)
    fs, centre = 48000, 1500.
    if change == 'tail':
        audio[-1] += 1
    elif change == 'extent':
        audio = audio[:-1]
    elif change == 'rate':
        fs = 44100
    else:
        centre += .1
    actual = signal(rx, audio, fs, centre)
    assert actual is not first
    np.testing.assert_array_equal(actual, p4rx.audio_to_baseband(audio, fs, centre_hz=centre))


def test_carrier_offset_and_form_keep_independent_pilots(monkeypatch):
    rx = P4Receiver()
    z = np.random.default_rng(1218).normal(size=100000).astype(complex)
    cases = [(0., 0, False), (.1, 0, False), (0., 2, False), (0., 0, True)]
    expected = [pilots.__wrapped__(rx, z, *case) for case in cases]
    calls = []
    original = p4rx._convolve
    monkeypatch.setattr(p4rx, '_convolve', lambda *a, **kw: (calls.append(1), original(*a, **kw))[1])
    actual = [pilots(rx, z, *case) for case in cases]
    assert actual == expected
    assert len(calls) == 2
    assert [pilots(rx, z, *case) for case in cases] == expected
    assert len(calls) == 2


def test_memory_bound_new_call_and_thread_ownership(monkeypatch):
    monkeypatch.setattr(p4prepare, '_LIMIT', 150000)
    receivers = [P4Receiver(), P4Receiver()]
    audio = np.random.default_rng(1219).normal(size=4800)
    with ThreadPoolExecutor(max_workers=2) as pool:
        values = list(pool.map(lambda rx: signal(rx, audio), receivers))
    assert values[0] is not values[1]
    np.testing.assert_array_equal(*values)
    rx = receivers[0]
    for _ in range(4):
        audio[-1] += 1
        signal(rx, audio)
        assert rx._signal_preparation.size <= p4prepare._LIMIT
    assert len(rx._signal_preparation.entries) == 1
    rx.new_call()
    assert not rx._signal_preparation.entries
    assert p4prepare._current.get() is None
