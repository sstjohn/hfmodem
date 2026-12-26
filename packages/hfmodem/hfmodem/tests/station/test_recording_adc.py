# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ADC loss and timestamp noise have independent sample-clock effects."""
import os
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import recording
from hfmodem.tests.station.recording_support import TIMEOUT, bounded, close_drained, flush, pcm, samples


@pytest.fixture
def adc_child(sessions):
    controls = []
    def attach(parent):
        child, _ = sessions('off', attached_children=False)
        tap = child.stream('tap', rate=48000, clock='tap')
        tap.row.update(monotonic_origin=1000., clock_uncertainty_s=0.)
        rd, wr = os.pipe()
        sender = recording.ChildControlSender(wr)
        sender.bind(parent, anchors={})
        receiver = recording.ChildControlReceiver(child, rd)
        controls.append((sender, rd))
        def delivered():
            close_drained(sender, receiver)
            flush(child)
            return child.index['contacts']['loss']
        return delivered
    yield attach
    for sender, rd in controls:
        sender.close(timeout=TIMEOUT)
        os.close(rd)


@pytest.mark.parametrize('ppm', (-200., 200.))
def test_adc_irregular_jitter_does_not_accumulate_rate_error(sessions, ppm):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='adc')
    measured = lane.rate * (1 + ppm / 1e6)
    rng = np.random.default_rng(0)
    for n in range(2000):
        adc = 100. + (n * 128 + rng.uniform(-8., 8.)) / measured
        lane.push_adc(pcm(0, 128), NS(inputBufferAdcTime=adc, currentTime=adc),
                      captured_at=900. + adc)
    flush(rec)
    assert lane.position == 2000 * 128
    assert lane.gaps == []
    assert 'uncertain' not in lane.row


@pytest.mark.parametrize('reset', (False, True))
def test_adc_small_loss_before_rate_fit_keeps_exact_gap_and_bounds(sessions, adc_child, reset):
    rec, root = sessions('everything', attached_children=False)
    delivered = adc_child(rec)
    lane = rec.stream('rx', rate=48000, clock='adc')
    at = 0
    if reset:
        for at in range(0, 128 * 40, 128):
            lane.push_adc(pcm(at, at + 128), NS(inputBufferAdcTime=at / lane.rate),
                          captured_at=1000. + at / lane.rate)
            flush(rec)
        at += 128
        lane.push_adc(pcm(at, at + 128), NS(), captured_at=1000. + at / lane.rate)
        flush(rec)
        assert 'measured_rate' not in lane.row
        at += 128
    for offset in (0, 160, 288, 416):
        first = at + offset
        lane.push_adc(pcm(first, first + 128), NS(inputBufferAdcTime=first / lane.rate),
                      captured_at=1000. + first / lane.rate, overflow=offset == 160)
        flush(rec)
        assert 'measured_rate' not in lane.row
    rec.begin('loss', {'adc': at + 160})
    rec.end('loss', {'adc': at + 288})
    child = delivered()
    assert child['positions'] == {'tap': at + 160}
    assert child['end_positions'] == {'tap': at + 288}
    bounded(rec.close)
    assert lane.gaps == [[at + 128, at + 160]]
    assert lane.position == at + 544
    row = rec.index['contacts']['loss']
    assert row['positions'] == {'adc': at + 160}
    assert row['end_positions'] == {'adc': at + 288}
    assert row['lanes']['rx']['actual'] == [0, at + 544]
    assert len(samples(root, row['lanes']['rx'])) == at + 512


@pytest.mark.parametrize('ppm', (-200., 0., 200.))
@pytest.mark.parametrize('loss', (False, True))
def test_adc_jitter_and_drift_preserve_pcm_child_and_contact_bounds(sessions, ppm, loss):
    parent, root = sessions('everything', attached_children=False)
    child, _ = sessions('off', attached_children=False)
    rate, size = 48000, 128
    measured = rate * (1 + ppm / 1e6)
    lane = parent.stream('rx', rate=rate, clock='adc')
    tap = child.stream('tap', rate=rate, clock='tap')
    tap.row.update(monotonic_origin=1000., measured_rate=measured, clock_uncertainty_s=0.)
    rd, wr = os.pipe()
    sender = recording.ChildControlSender(wr)
    sender.bind(parent, anchors={})
    receiver = recording.ChildControlReceiver(child, rd)
    expected = []
    try:
        for n in range(400):
            first = n * size + (64 if loss and n >= 320 else 0)
            jitter = (0, 2, -2, 8, -8, -2, 2, 0)[n % 8]
            if n == 300:
                jitter = 20
            adc = 100. + (first + jitter) / measured
            block = pcm(first, first + size)
            lane.push_adc(block, NS(inputBufferAdcTime=adc, currentTime=adc),
                          captured_at=900. + adc, overflow=loss and n == 320)
            expected.append(np.round(block * 32768).astype('<i2'))
            flush(parent)
        first, last = 350 * size + (64 if loss else 0), 375 * size + (64 if loss else 0)
        parent.begin('jitter', {'adc': first})
        parent.end('jitter', {'adc': last})
        close_drained(sender, receiver)
        flush(child)
        bounded(parent.close)
        assert lane.position == 400 * size + (64 if loss else 0)
        assert lane.gaps == ([[320 * size, 320 * size + 64]] if loss else [])
        assert 'uncertain' not in lane.row
        row = child.index['contacts']['jitter']
        assert row['positions'] == {'tap': first}
        assert row['end_positions'] == {'tap': last}
        ref = parent.index['contacts']['jitter']['lanes']['rx']
        assert ref['actual'] == [0, lane.position]
        np.testing.assert_array_equal(samples(root, ref), np.concatenate(expected))
    finally:
        sender.close(timeout=TIMEOUT)
        os.close(rd)


class _SnapshotGate:
    """Holds the drainer inside its copy of the index until the callback has run."""

    def __init__(self):
        self.entered, self.release = threading.Event(), threading.Event()

    def __deepcopy__(self, memo):
        if threading.current_thread().name == 'recording-pcm' and not self.entered.is_set():
            self.entered.set()
            self.release.wait(TIMEOUT)
        return None


def test_adc_row_written_by_the_callback_does_not_break_the_index_snapshot(sessions):
    reports = []
    rec, _ = sessions('everything', attached_children=False, report=reports.append)
    lane = rec.stream('rx', rate=48000, clock='adc')

    def callback(first, adc):
        lane.push_adc(pcm(first, first + 128), NS(inputBufferAdcTime=adc, currentTime=adc),
                      captured_at=1000. + adc)

    callback(0, 0.)
    flush(rec)
    gate = lane.row['gate'] = _SnapshotGate()
    callback(128, 128 / lane.rate)
    if not gate.entered.wait(TIMEOUT):
        raise TimeoutError('the drainer never copied the index')
    # An overflow without stamps makes the callback add 'uncertain' to the
    # row the drainer is part way through.
    lane.push_adc(pcm(256, 384), None, overflow=True, captured_at=1001.)
    gate.release.set()
    flush(rec)
    bounded(rec.close)
    assert 'uncertain' in lane.row
    assert not [r for r in reports if 'changed size during iteration' in r]
    assert lane.gaps == [[256, 257]]


def test_an_empty_push_publishes_timing_alone(sessions):
    rec, _ = sessions('everything', attached_children=False)
    lane = rec.stream('tx', rate=48000, clock='output')
    lane.push(0, pcm(0, 128))
    marker = dict(from_sample=0, to_sample=128, reason='output underrun')
    lane.push(lane.position, pcm(0, 0), timing=dict(uncertain=marker))
    assert lane.timing()['uncertain'] == marker
    assert (lane.origin, lane.position) == (0, 128)
    lane.push(128, pcm(128, 256))
    flush(rec)
    bounded(rec.close)
    assert lane.row['uncertain'] == marker
    assert lane.gaps == [] and lane.position == 256


def test_overflow_flag_the_stamps_account_for_adds_no_gap(sessions):
    """CoreAudio flags an overflow blocks after the stall its stamps already show."""
    rec, _ = sessions('everything', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='adc')
    flagged = {1, 40, 43}
    for n in range(80):
        first = n * 128 + (184 if n >= 41 else 0)
        adc = first / lane.rate
        lane.push_adc(pcm(first, first + 128), NS(inputBufferAdcTime=adc, currentTime=adc),
                      overflow=n in flagged, captured_at=1000. + adc)
    flush(rec)
    assert lane.gaps == [[43 * 128, 43 * 128 + 184]]
    assert 'uncertain' not in lane.row


def test_overflow_flag_without_stamps_is_still_loss(sessions):
    rec, _ = sessions('everything', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='adc')
    for n in range(4):
        lane.push_adc(pcm(0, 128), None, overflow=n == 2, captured_at=1000. + n * 128 / 48000)
    flush(rec)
    assert lane.gaps == [[256, 257]]
    assert lane.row['uncertain']['reason'] == 'input loss length unknown'


def test_a_flagged_loss_below_the_jitter_tolerance_is_still_a_gap(sessions):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='adc')
    for n in range(1000):
        first = n * 128 + (8 if n >= 400 else 0)
        adc = first / lane.rate
        lane.push_adc(pcm(first, first + 128), NS(inputBufferAdcTime=adc, currentTime=adc),
                      overflow=n == 400, captured_at=1000. + adc)
    assert lane.gaps == [[400 * 128, 400 * 128 + 8]]
    assert lane.position == 128008


@pytest.mark.parametrize('stamps,extra', [(True, 0), (True, 64), (False, 0)])
@pytest.mark.parametrize('overflow', [False, True])
def test_ring_loss_is_exact_and_not_counted_again_by_adc_stamps(sessions, stamps, extra, overflow):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    times = lambda n: NS(inputBufferAdcTime=n / lane.rate, currentTime=n / lane.rate) if stamps else None
    lane.push_adc(pcm(0, 128), times(0), captured_at=1000.)
    first = 384 + extra
    lane.push_adc(pcm(first, first + 128), times(first), captured_at=1000. + first / lane.rate,
                  missing=256, overflow=overflow)
    flush(rec)
    assert lane.gaps == [[128, first]]
    assert lane.position == first + 128


# Where N5TW's call of 2026-12-23 booked capture gaps, in delivered samples, and
# how long each was: 101 in 79 s on an ALSA card that lost nothing.
N5TW_GAPS = [
    (432, 5), (864, 1), (2112, 5), (3792, 1), (6288, 1), (671808, 7), (708096, 7), (708528, 1),
    (903264, 20), (1067952, 18), (1314000, 1), (1655952, 12), (1746432, 2), (1758096, 4),
    (1759776, 5), (1761024, 1), (1761840, 9), (1763952, 1), (1851936, 3), (1867776, 11),
    (1868592, 1), (1869456, 8), (1870704, 1), (1871952, 6), (1872768, 1), (1873200, 5),
    (1876944, 1), (1877376, 5), (1930752, 1), (2002464, 15), (2002896, 1), (2014560, 7),
    (2205552, 1), (2226816, 7), (2313552, 4), (2329824, 3), (2333136, 1), (2333568, 3),
    (2334816, 1), (2336064, 7), (2337312, 1), (2520384, 1), (2536656, 16), (2539152, 5),
    (2539968, 1), (2540400, 5), (2541648, 5), (2544144, 1), (2544576, 5), (2545824, 1),
    (2547072, 5), (2548320, 1), (2549568, 9), (2639232, 5), (2648400, 6), (2649648, 1),
    (2650080, 8), (2743488, 7), (2872752, 3), (2874000, 1), (2895264, 3), (2903616, 7),
    (2904864, 1), (2906928, 9), (2992416, 11), (2995344, 1), (3125040, 2), (3167568, 2),
    (3178416, 12), (3273072, 13), (3273888, 1), (3282240, 10), (3369792, 3), (3391920, 9),
    (3394416, 1), (3396912, 5), (3397344, 1), (3401088, 5), (3488640, 3), (3509088, 5),
    (3510336, 5), (3510768, 1), (3511584, 5), (3513264, 1), (3514512, 6), (3517008, 1),
    (3587904, 3), (3613344, 9), (3620016, 1), (3621264, 5), (3622512, 1), (3624192, 9),
    (3711744, 4), (3740112, 16), (3740928, 4), (3741360, 1), (3742608, 1), (3743856, 4),
    (3748848, 5), (3749280, 1), (3750528, 9),
]


def cycles(gaps, end):
    """The (first, count, stamp error) blocks behind such gaps: each 432-sample
    cycle ends in a 16-sample block, and the stamps wander only between cycles.
    A gap of one was a stamp that stepped back."""
    at = error = 0
    for boundary, width in gaps + [(end, 0)]:
        while at < boundary:
            n = min(432, boundary - at)
            if n > 16:
                yield at, n - 16, error
            yield at + n - min(n, 16), min(n, 16), error
            at += n
        error = error + width if width > 1 else 0 if error > 2 else error - 3


def push(lane, first, n, error=0., **flags):
    adc = 100. + (first + error) / 48000
    lane.push_adc(np.zeros(n, np.float32), NS(inputBufferAdcTime=adc, currentTime=adc),
                  captured_at=1000. + adc, **flags)


@pytest.mark.parametrize('first_stamp,measured', [(False, False), (True, False), (False, True)])
def test_alsa_flag_without_a_stamp_pair_counts_only_unmeasured_loss(first_stamp, measured):
    from hfmodem.core.rates import AlsaLoss
    clock = recording.AdcClock(48000)
    clock.alsa_loss = AlsaLoss(128, clock.rate)
    if first_stamp:
        clock.push_adc(pcm(0, 128), None)
        push(clock, 128, 128, overflow=True)
    else:
        push(clock, 0, 128)
        clock.push_adc(pcm(128, 256), None, overflow=True, measured=measured)
    loss = 0 if measured else 1
    assert clock.position == 256 + loss
    if measured:
        assert 'uncertain' not in clock.timing()
    else:
        assert clock.timing()['uncertain'] == dict(from_sample=128, reason='input loss length unknown')
    for n in range(2, 210):
        push(clock, n * 128, 128)
    assert clock.position == 210 * 128 + loss


@pytest.mark.parametrize('alsa,steps,flagged', [
    (True, (100,), False), (True, (921,), True),
    (True, (100, 921), False), (False, (100, 921), False),
])
def test_adc_books_each_step_once(sessions, alsa, steps, flagged):
    from hfmodem.core.rates import AlsaLoss
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    if alsa:
        lane.alsa_loss = AlsaLoss(128, lane.rate)
    for n in range(400):
        rise = sum(step for i, step in enumerate(steps) if n >= 10 + 3 * i)
        push(lane, n * 128, 128, rise, overflow=flagged and n == 10)
        if alsa and not flagged and n < 10 + 187:
            assert lane.position == (n + 1) * 128
        if flagged and n == 10:
            assert lane.position == 11 * 128 + 921
    assert [end - start for start, end in lane.gaps] == list(steps)
    assert 'uncertain' not in lane.timing()


def test_producer_measured_gap_supersedes_a_pending_card_step():
    clock = recording.AdcClock(48000)
    for n in range(40):
        push(clock, n * 128, 128)
    push(clock, 40 * 128, 128, 300)
    assert 'measured_rate' in clock.timing()
    push(clock, 41 * 128, 128, 300, measured=True, missing=200, overflow=True)
    assert 'measured_rate' not in clock.timing()
    for n in range(42, 100):
        push(clock, n * 128, 128, 300)
    assert clock.position == 100 * 128 + 200
    assert 'uncertain' not in clock.timing()


def test_late_alsa_flag_after_a_producer_measured_gap_adds_no_loss():
    from hfmodem.core.rates import AlsaLoss
    clock = recording.AdcClock(48000)
    clock.alsa_loss = AlsaLoss(128, clock.rate)
    for n in range(230):
        rise = (921 if n >= 10 else 0) + (17 if n == 11 else 0)
        push(clock, n * 128, 128, rise, overflow=n == 11,
             measured=n == 10, missing=921 if n == 10 else 0)
    assert clock.position == 230 * 128 + 921
    assert 'uncertain' not in clock.timing()


def test_flag_during_a_backward_step_preserves_the_ring_gap_at_confirmation():
    clock = recording.AdcClock(48000)
    for n in range(64):
        first = n * 128 + (256 if n >= 18 else 0)
        push(clock, first, 128, -240 if n >= 10 else 0,
             overflow=n == 13, missing=256 if n == 18 else 0)
    assert clock.position == 64 * 128 + 256
    assert clock.timing()['uncertain'] == dict(from_sample=18 * 128, reason='input loss length unknown')


def test_alsa_stamp_wander_is_not_loss(sessions):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    end = 79 * 48000
    for first, n, error in cycles(N5TW_GAPS, end):
        push(lane, first, n, error)
    assert lane.gaps == [] and lane.position == end
    assert 'uncertain' not in lane.row


SIZES = pytest.mark.parametrize('size', [48, 128, 512, 1024])


@SIZES
def test_a_step_the_stamps_keep_is_one_gap_of_its_length(sessions, size):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    dropped, at = max(size, 96), 200 * size
    wander = np.random.default_rng(1).uniform(-4., 4., 600)
    for n in range(600):
        push(lane, n * size + (dropped if n >= 200 else 0), size, wander[n])
    (first, last), = lane.gaps
    assert abs(last - first - dropped) <= 12
    assert at < first <= at + 960 + 2 * size
    assert 'uncertain' not in lane.row


@SIZES
def test_a_step_the_stamps_take_back_is_not_loss(sessions, size):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    for n in range(300):
        push(lane, n * size, size, {100: 400., 200: -400.}.get(n, 0.))
    assert lane.gaps == [] and lane.position == 300 * size


@SIZES
def test_stamps_that_stay_early_move_the_clock_and_lose_nothing(sessions, size):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    for n in range(600):
        early = -4800 if n >= 100 else 0
        push(lane, n * size + (4000 if n >= 400 else 0), size, early)
    (first, last), = lane.gaps
    assert last - first == 4000 and first > 400 * size


@SIZES
def test_a_reported_overflow_is_placed_on_its_own_block(sessions, size):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    for n in range(300):
        push(lane, n * size + (20 if n >= 150 else 0), size, overflow=n == 150)
    assert lane.gaps == [[150 * size, 150 * size + 20]]


@SIZES
@pytest.mark.parametrize('ppm', [-200., 200.])
def test_slow_clock_drift_is_not_loss(sessions, size, ppm):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    blocks = 60 * 48000 // size
    for n in range(blocks):
        push(lane, n * size, size, n * size * ppm / 1e6)
    assert lane.gaps == [] and lane.position == blocks * size


BLOCKS = pytest.mark.parametrize('sizes', [(48,), (128,), (512,), (1024,), (416, 16)])


def stamped(lane, sizes, seconds, error):
    """Push `seconds` of blocks, each stamped `error(first)` samples off, where
    `first` counts delivered samples."""
    first = n = 0
    while first < seconds * 48000:
        size = sizes[n % len(sizes)]
        push(lane, first, size, error(first))
        first, n = first + size, n + 1
    return first


@BLOCKS
@pytest.mark.parametrize('apart', [240, 480, 900, 2400])
def test_two_losses_close_together_are_both_booked(sessions, sizes, apart):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    fed = stamped(lane, sizes, 3, lambda at: 500 * (at >= 48000) + 24000 * (at >= 48000 + apart))
    assert lane.position - fed == pytest.approx(24500, abs=2)
    assert lane.gaps[-1][1] - 24500 <= 48000 + apart + 2 * (960 + 2 * max(sizes))


@BLOCKS
def test_a_late_stamp_just_before_a_loss_hides_none_of_it(sessions, sizes):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    late = max(sizes)
    fed = stamped(lane, sizes, 3, lambda at: 24000 if at >= 48000 else 60 if at >= 48000 - late else 0)
    assert lane.position - fed == pytest.approx(24000, abs=2)


@BLOCKS
def test_an_early_outlier_as_the_clock_moves_back_is_not_loss(sessions, sizes):
    rec, _ = sessions('off', attached_children=False)
    for outlier in range(48000, 48000 + 2048, 16):
        lane = rec.stream(f'rx{outlier}', rate=48000, clock='card')
        fed = stamped(lane, sizes, 1.5, lambda at: (-400 if at <= outlier < at + min(sizes)
                                                    else -200 if at >= 48000 else 0))
        assert lane.gaps == [] and lane.position == fed


@SIZES
@pytest.mark.parametrize('lost,step', [(500, 0.), (0, .005), (0, 1.), (0, -.005), (0, -1.)])
def test_the_clock_still_tells_when_a_block_was_captured(sessions, size, lost, step):
    """Past a loss, and past a host clock set forward or back under the stamps."""
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    for n in range(4 * 48000 // size):
        at = n * size >= 2 * 48000
        heard = (n * size + lost * at) / 48000
        stamp = 100. + heard + step * at
        lane.push_adc(np.zeros(size, np.float32),
                      NS(inputBufferAdcTime=stamp, currentTime=stamp + .01),
                      captured_at=1000. + heard + .01)
    facts = lane.timing()
    first = lane.position - size
    assert (facts['monotonic_origin'] + first / facts['measured_rate']
            == pytest.approx(1000. + heard, abs=1e-4))


@SIZES
@pytest.mark.parametrize('missing', [0, 4800])
def test_an_overflow_on_a_stamp_that_steps_back_is_marked(sessions, size, missing):
    """The host lost audio and its stamps cannot say how much."""
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    at = 48000 // size
    for n in range(2 * at):
        late = n >= at
        push(lane, n * size + missing * late, size, -240. * late, overflow=n == at,
             missing=missing * (n == at))
    ring = [[at * size, at * size + missing]] if missing else []
    *known, (first, last) = lane.gaps
    assert known == ring and last - first == 1
    assert at * size + missing < first <= at * size + missing + 960 + 2 * size
    assert lane.position == 2 * at * size + missing + 1
    assert lane.timing()['uncertain'] == dict(from_sample=first, reason='input loss length unknown')


@SIZES
def test_an_overflow_on_a_stamp_taken_back_at_once_is_not_loss(sessions, size):
    rec, _ = sessions('off', attached_children=False)
    lane = rec.stream('rx', rate=48000, clock='card')
    for n in range(300):
        push(lane, n * size, size, -240. * (n == 150), overflow=n == 150)
    assert lane.gaps == [] and 'uncertain' not in lane.timing()
