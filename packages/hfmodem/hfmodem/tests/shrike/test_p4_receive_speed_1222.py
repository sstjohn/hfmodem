# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What the receiving side answers to a packet it cannot read, and when it
asks for another speed."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.shrike import test_p4_late_answer_1215 as flight
from hfmodem.tests.shrike.test_p4_downfix_1218 import answer, irs, packet
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame

K4MSU = 'onair-20261219T045229966234Z-a82fda02-8791-4481-9e00-dee81d4ccc59'


def normal_long(at, header, frame=None):
    obs = packet(at, sf8=False, frame=frame)
    return replace(obs, form='normal-long', speedlevel='SL5-long', header=header, coherence=.7)


def test_unread_copies_behind_a_twice_read_packet_are_refused():
    # VE3KPG-80 12-20 04:05Z: c2 read at 1106.416 and 1110.166, then a new
    # header at 1113.916 and repeats of it from 1117.667, none of them read.
    turn, _ = irs('V27')
    frame = ack_frame(round(1106.416*FS), b'c2', 2, Kind.LONG).observation.frame
    words = [answer(turn, normal_long(at, header, frame=known)).word for at, header, known in (
        (1106.416, 'rq', frame), (1110.166, 'rq', frame),
        (1113.916, 'new', None), (1117.667, 'rq', None), (1121.417, 'rq', None))]
    assert words == ['X27', 'X27', 'X27', 'Z27', 'Z27']
    assert b''.join(turn.delivered) == b'c2'


def test_unread_repeats_of_the_twice_read_packet_keep_its_word():
    turn, _ = irs('V27')
    frame = ack_frame(round(1106.416*FS), b'c2', 2, Kind.LONG).observation.frame
    words = [answer(turn, normal_long(at, 'rq', frame=known)).word for at, known in (
        (1106.416, frame), (1110.166, frame), (1113.916, None), (1117.667, None))]
    assert words == ['X27'] * 4


@pytest.mark.parametrize('at, copy', [(459.554, True), (463.304, True), (467.054, True), (None, False)])
def test_a_whole_faint_sf8_field_is_an_unread_copy(at, copy):
    # K4MSU-80 12-19 04:52Z repeated one SL4 packet from 452.054 on at a
    # coherence of 0.25-0.41. White noise stays under 0.15.
    with patch.dict(flight.CAPTURES, {'receive-speed-k4': K4MSU}):
        audio = flight.recording('receive-speed-k4')[1]
    onset = round((at or 459.554)*FS)
    origin = onset-round(.12*FS)
    window = audio[origin:onset+round(3.4*FS)]
    if at is None:
        window = np.random.default_rng(4).normal(0, np.std(window), len(window)).astype(window.dtype)
    rx = P4Receiver(FS, admitted=True)
    rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, 0.)
    obs = rx._sf8_long(window, origin)
    assert (obs is not None) == copy
    if copy:
        assert obs.sf8 and obs.frame is None and not obs.placed and obs.coherence < .30
        assert abs(obs.stream_sample-onset) < .01*FS


def test_faint_sf8_copies_are_refused():
    turn, _ = irs('T27')
    taken = ack_frame(round(448.304*FS), b'c2', 2, Kind.LONG).observation.frame
    assert answer(turn, packet(448.304, frame=taken)).word in ('X27', 'V27')
    held = turn.last.word
    copies = [replace(packet(at), placed=False, coherence=.27, extent_s=3.28)
              for at in (459.554, 463.304, 467.054)]
    assert [answer(turn, obs).word for obs in copies] == [held, 'Z27', 'Z27']


def chirp(at, data, counter):
    return ack_frame(round(at*FS), data, counter, Kind.CHIRP).observation


def test_the_second_clean_chirp_asks_up_and_the_plain_word_takes_the_long():
    # A gateway's own words to ours: WS8EOC 12-17 05:26Z X27 at 117.862, T27
    # at 121.612, then an SL2 long.
    turn, _ = irs('V27')
    words = [answer(turn, chirp(114.442, b'one', 1)).word,
             answer(turn, chirp(118.192, b'two', 2)).word]
    assert words == ['X27', 'T27']
    long = ack_frame(round(121.942*FS), b'three', 3, Kind.LONG).observation
    assert answer(turn, long).word == 'X27'
    assert b''.join(turn.delivered) == b'onetwothree'


def test_a_chirp_read_on_its_repeat_asks_nothing():
    # 4 of about 50 recorded repeats drew T27.
    turn, _ = irs('V27')
    second = chirp(118.192, b'two', 2)
    assert answer(turn, chirp(114.442, b'one', 1)).word == 'X27'
    assert answer(turn, replace(second, frame=None, provisional=True)).word == 'X27'
    assert answer(turn, replace(second, stream_sample=second.stream_sample+round(3.75*FS))).word == 'V27'
