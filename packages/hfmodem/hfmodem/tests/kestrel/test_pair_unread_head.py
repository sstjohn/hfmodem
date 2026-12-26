# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The second frame of a pair never answers for a first one that was not read, on
the first copy or on a repeat of the pair behind our NAK."""
import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as VA
from . import test_idle_poll
from .test_receive_window_nonqam import (  # noqa: F401
    _body, _listening, _payload, _wave, clock, feed)

TURNAROUND = np.zeros(7200)
ROWS = [('2300', 1), ('2300', 2), ('2300', 4), ('2300', 6), ('2300', 9), ('2300', 10), ('2750', 11)]
GONE = 40.


def paired_station(monkeypatch, record_property, bw, level, expected='CERTAIN'):
    monkeypatch.setattr(test_idle_poll, '_BLOCK', 9600)
    monkeypatch.setattr(VA, '_EXPECT_EVERY', 1.0)
    h, io, *_ = _listening(monkeypatch, bw, level, 'responder', record_property)
    h._holds_any = VA._SINGLES_BEFORE_PAIR
    h._holds_epoch = VA._SINGLES_BEFORE_PAIR if expected == 'CERTAIN' else 0
    assert h._peer_double_verdict() == expected
    size = phy.body_size(bw, phy.level_key(bw, level)) - 1
    return h, io, [_payload(size, i) for i in (1, 2)]


def pair(h, level, payloads, fade):
    """The two frames in steady noise, the first ``fade`` dB below the second."""
    x = _wave(h.bw, level, tuple(_body(h, level, p, 0x99) for p in payloads))
    head = len(x) - (phy.burst_samples(h.bw, level, 2) - phy.burst_samples(h.bw, level))
    noise = .3 * x.std() * np.random.default_rng(3).standard_normal(len(x))
    x[:head] *= 10 ** (-fade / 20)
    return x + noise


@pytest.mark.parametrize('expected', ['CERTAIN', 'POSSIBLE'])
@pytest.mark.parametrize('bw,level', ROWS)
def test_no_first_frame_is_lost_silently(monkeypatch, record_property, bw, level, expected):
    h, io, payloads = paired_station(monkeypatch, record_property, bw, level, expected)
    for _ in range(2):
        feed(h, np.concatenate([TURNAROUND, pair(h, level, payloads, GONE)]))
        assert not io.host, io.msgs[-6:]


@pytest.mark.parametrize('refusals', [1, 2])
@pytest.mark.parametrize('bw,level', [('2300', 2), ('2300', 4), ('2300', 7)])
def test_a_single_behind_refused_pairs_is_taken(monkeypatch, record_property, bw, level, refusals):
    h, io, payloads = paired_station(monkeypatch, record_property, bw, level)
    for _ in range(refusals):
        keyed = len(io.sent)
        feed(h, np.concatenate([TURNAROUND, pair(h, level, payloads, GONE), np.zeros(24000)]))
        assert not io.host and len(io.sent) == keyed + 1, io.msgs[-6:]
    single = _wave(bw, level, (_body(h, level, payloads[0], 0x99),))
    feed(h, np.concatenate([TURNAROUND, single, np.zeros(48000)]))
    assert b''.join(io.host) == payloads[0], io.msgs[-6:]


def test_a_companion_read_on_its_own_joins_the_head_before_it(monkeypatch, record_property):
    h, io, payloads = paired_station(monkeypatch, record_property, '2300', 5, 'POSSIBLE')
    for _ in range(2):
        feed(h, np.concatenate([TURNAROUND, pair(h, 5, payloads, 24)]))
    assert b''.join(io.host) == b''.join(payloads), io.msgs[-6:]


def test_a_sender_that_repeats_a_refused_pair_still_falls_by_its_climb(monkeypatch, record_property):
    """It repeats at the same level behind a NAK it did not ask for; behind the next
    it falls 3, having climbed 6."""
    h, io, payloads = paired_station(monkeypatch, record_property, '2300', 9)
    h._rx_climb = 6, 9
    for _ in range(2):
        feed(h, np.concatenate([TURNAROUND, pair(h, 9, payloads, GONE), np.zeros(24000)]))
        assert not io.host and h._expect_level == 6, io.msgs[-6:]


def test_a_sender_that_missed_the_first_nak_falls_from_the_second():
    h = VA.VaraStationHandshake(['W9SSJ'], test_idle_poll._IO(), bw='2300')
    h._link_high_speed, h._expect_level, h._rx_climb = True, 9, (0, 9)
    for missing in (False, True):
        h._advance_resend(missing=missing)
    assert h._expect_level == 5
    assert VA._resend_level('2300', 9, (True,), 0) == 6 and 6 in h._rx_retry_rates
