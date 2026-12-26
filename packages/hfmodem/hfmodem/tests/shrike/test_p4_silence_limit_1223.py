# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How long a silent PACTOR-4 link is kept."""
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import (Clock, Expect, MAX_ERROR, MAX_ERROR_OFF,
                                       P4Receiver, UNANSWERED_CYCLES)
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame


def hear(rx, at):
    rx._live(ack_frame(at, b'data', 1))


def receiver(cycle_s, *, read=True, max_error=MAX_ERROR):
    rx = P4Receiver(FS, admitted=True)
    rx.max_error = max_error
    rx.clock = Clock(Expect.WORD, 10*FS, .925, cycle_s, 0.)
    if read:
        hear(rx, 10*FS)
        assert rx.peer_read
        assert rx.finish_cycle(10*FS) == 0
    return rx


def lost_after(rx, cadence=()):
    at = 10*FS
    for count in range(1, 400):
        if cadence:
            rx.clock.cycle_s = cadence[min(count, len(cadence))-1]
        at += round(rx.clock.cycle_s*FS)
        rx.finish_cycle(at)
        if rx.peer_lost():
            return count


@pytest.mark.parametrize('max_error, shorts, longs', [
    (30, 31, 11), (70, 71, 24), (90, 91, 31), (99, 100, 34), (254, 255, 85)])
def test_an_established_link_waits_out_maxerror(max_error, shorts, longs):
    assert lost_after(receiver(1.25, max_error=max_error)) == shorts
    assert lost_after(receiver(3.75, max_error=max_error)) == longs


def test_a_change_of_cycle_keeps_the_time_already_spent():
    assert lost_after(receiver(1.25), [1.25]*41+[3.75]) == 51


def test_maxerror_255_never_ends_an_established_link():
    rx = receiver(1.25, max_error=MAX_ERROR_OFF)
    assert lost_after(rx) is None and rx.silence_text() == '399/-'


@pytest.mark.parametrize('max_error', [30, 70, MAX_ERROR_OFF])
def test_a_peer_never_read_is_keyed_at_for_sixteen_cycles(max_error):
    rx = receiver(1.25, read=False, max_error=max_error)
    assert rx.silence_text() == '0/16'
    assert lost_after(rx) == UNANSWERED_CYCLES == 16


def test_a_decode_restarts_the_count():
    rx = receiver(1.25)
    for n in range(1, 41):
        rx.finish_cycle(round((10+1.25*n)*FS))
    assert rx.silence_text() == '40/71'
    at = round((10+1.25*41)*FS)
    hear(rx, at)
    assert rx.finish_cycle(at) == 0 and rx.silence_text() == '0/71'


def test_a_caller_that_has_sent_only_shorts_is_keyed_at_for_sixteen_cycles():
    rx = receiver(1.25, read=False)
    short = replace(ack_frame(10*FS, b'', 0).observation, kind=Kind.SHORT, frame=None, value=38,
                    walsh_peak=64, placed=True)
    rx.peer_onset = 10*FS
    rx._live(RegisteredObservation(short, Registered.NEW))
    assert rx.decoded_onsets == [10*FS] and not rx.peer_read
    assert rx.finish_cycle(10*FS) == 0
    assert lost_after(rx) == UNANSWERED_CYCLES
