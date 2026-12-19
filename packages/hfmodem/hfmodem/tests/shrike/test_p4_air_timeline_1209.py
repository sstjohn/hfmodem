# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG and WS8EOC 12-09: the stream index falls behind the air by every
entry of the air journal, and the P4 link keeps its indices on the air across
one. Our keys go to the output, which falls behind only as far as its own
stamps stepped (NC3Z 12-19)."""

import numpy as np

from hfmodem.shrike import onair

FS = 48000
CYCLE = round(1.25 * FS)
ANSWER = round(.925 * FS)
STEP = 220  # VE3KPG's largest stamp, at stream sample 1178240


class Stream:
    """A capture whose sample k holds the air's sample k plus what was lost before it."""

    def __init__(self, n):
        self.air = np.arange(1, n + 1, dtype=np.float32)
        self.pos, self.air_lost, self.air_at, self.lost_at = 0, 0, [], []

    def lose(self, at, step, *, stamped=True):
        self.air_at.append((at, step))
        self.air_lost += step
        if stamped:
            self.lost_at.append((at, step, 0.))

    def take_until(self, index):
        start, self.pos = self.pos, max(self.pos, index)
        lost = np.array([sum(step for at, step in self.air_at if at <= k)
                         for k in range(start, self.pos)], int)
        return self.air[np.arange(start, self.pos) + lost]

    def sample_now(self):
        return float(self.pos)


def link(n=4 * CYCLE):
    stream = Stream(n)
    return stream, onair._AirTimeline(stream)


def test_our_next_packet_is_keyed_the_stamped_samples_earlier_in_the_stream():
    stream, air = link()
    first = 6000
    held = air.from_output(first)
    stream.lose(first + 30000, STEP)
    assert air.to_output(held + CYCLE) == first + CYCLE - STEP
    assert air.to_stream(held + CYCLE) == first + CYCLE - STEP


def test_a_flagged_loss_with_no_stamp_step_leaves_our_next_packet_on_the_output():
    stream, air = link()
    first = 6000
    held = air.from_output(first)
    stream.lose(first + 30000, 128, stamped=False)
    assert air.to_output(held + CYCLE) == first + CYCLE
    assert air.to_stream(held + CYCLE) == first + CYCLE - 128


def test_an_answer_keeps_its_offset_from_an_onset_measured_after_the_loss():
    stream, air = link()
    stream.lose(20000, STEP)
    audio = air.take_until(2 * CYCLE)
    onset_in_stream = 50000
    onset = int(np.flatnonzero(audio == stream.air[onset_in_stream + STEP])[0])
    assert onset == onset_in_stream + STEP
    assert air.to_stream(onset + ANSWER) == onset_in_stream + ANSWER


def test_a_slot_predicted_from_before_the_loss_stays_on_the_peers_packet():
    stream, air = link()
    before = air.take_until(30000)
    previous = 10000
    assert before[previous] == stream.air[previous]
    stream.lose(40000, STEP)
    rest = air.take_until(2 * CYCLE)
    audio = np.concatenate((before, rest))
    # The peer keys one cycle of air later; the stream holds it STEP earlier.
    assert audio[previous + CYCLE] == stream.air[previous + CYCLE]
    assert stream.pos == 2 * CYCLE - STEP and air.pos == 2 * CYCLE


def test_a_packet_torn_by_the_loss_keeps_its_geometry_around_silence():
    stream, air = link()
    stream.lose(40000, STEP)
    audio = air.take_until(60000)
    assert len(audio) == 60000
    assert np.array_equal(audio[:40000], stream.air[:40000])
    assert not audio[40000:40000 + STEP].any()
    assert np.array_equal(audio[40000 + STEP:], stream.air[40000 + STEP:60000])


def test_a_stream_that_lost_nothing_reads_as_itself():
    stream, air = link()
    stream.lose(100, STEP)
    stream.pos = 200
    later = onair._AirTimeline(stream)
    assert later.pos == 200 and later.sample_now() == 200.
    assert later.to_stream(12345) == later.to_air(12345) == 12345
    assert np.array_equal(later.take_until(1000), stream.air[200 + STEP:1000 + STEP])


def test_a_step_stamped_ahead_of_the_reader_is_still_to_come():
    stream, _ = link()
    stream.lose(500, STEP)
    stream.pos = 200
    air = onair._AirTimeline(stream)
    audio = air.take_until(1000)
    assert not audio[300:300 + STEP].any() and air.pos == 1000 and stream.pos == 1000 - STEP
