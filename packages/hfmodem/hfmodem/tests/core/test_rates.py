# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The card timebase. Exactness is the whole property being asserted."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from hfmodem.tests import hermetic

from hfmodem.core.rates import (CARD_RATE_HZ, FloorLoss, clock_report, host_report,
                                lost_step, rate_fit, to_native)

PACKAGE = Path(__file__).resolve().parents[2]
TOOLS = PACKAGE.parents[2] / "tools"


def _wasapi_ahead(seconds=600, ppm=3.0, steps=()):
    count = round(seconds * CARD_RATE_HZ / 128)
    rng = np.random.default_rng(43)
    backlog = rng.uniform(0.0, 0.012, count)
    backlog[::10] = 0.0
    ahead = 100.0 + np.arange(count) * 128 / CARD_RATE_HZ * ppm * 1e-6 + backlog
    for callback, samples in steps:
        ahead[callback:] += samples / CARD_RATE_HZ
    return ahead


def _floor_bookings(ahead):
    detector = FloorLoss(128, CARD_RATE_HZ)
    booked = []
    for i, a in enumerate(ahead):
        lost, at = detector.update(float(a), i * 128, 128)
        if lost:
            booked.append((lost, at, i * 128))
    return booked


@pytest.mark.parametrize("ppm", [-50, 3, 50])
def test_wasapi_backlog_and_ten_minutes_of_drift_book_no_loss(ppm):
    ahead = _wasapi_ahead(ppm=ppm)
    assert _floor_bookings(ahead) == []
    ratcheted = sum(lost_step(float(a), float(prev), 128, CARD_RATE_HZ)
                    for prev, a in zip(ahead, ahead[1:]))
    assert ratcheted > 600 * CARD_RATE_HZ / 2


@pytest.mark.parametrize("steps", [((751, 4800),), ((751, 4800), (2000, 7200))])
def test_wasapi_steps_are_booked_once_at_the_last_old_floor(steps):
    ahead = _wasapi_ahead(steps=steps)
    booked = _floor_bookings(ahead)
    assert len(booked) == len(steps)
    for (lost, at, detected), (callback, samples) in zip(booked, steps):
        assert abs(lost - samples) <= 128
        old_floor = ahead[callback - 10:callback].min()
        near_floor = np.flatnonzero(
            np.abs(ahead[:callback] - old_floor) <= 64 / CARD_RATE_HZ)
        assert at == (near_floor[-1] + 1) * 128
        assert 0 <= detected - callback * 128 <= 2 * FloorLoss.WINDOW_S * CARD_RATE_HZ


@pytest.mark.parametrize("ppm", [-50, 50])
def test_floor_loss_does_not_accumulate_ten_minutes_of_crystal_drift(ppm):
    ahead = 100.0 + np.arange(225000) * 128 / CARD_RATE_HZ * ppm * 1e-6
    assert _floor_bookings(ahead) == []


@pytest.mark.parametrize("count", [1, 2, 5])
@pytest.mark.parametrize("backlog", [60, 240])
@pytest.mark.parametrize("jitter", [0, 0.01])
def test_floor_loss_coalesces_pre_loss_backlog(count, backlog, jitter):
    ahead = np.r_[np.zeros(188),
                  (backlog + np.arange(count) * jitter) / CARD_RATE_HZ,
                  np.full(750, 4800 / CARD_RATE_HZ)]
    booked = _floor_bookings(ahead)
    assert len(booked) == 1
    lost, at, detected = booked[0]
    assert abs(lost - 4800) <= 128
    if backlog > 64:
        assert lost == 4800
    last_good = 188 + (count if backlog < 64 else 0)
    assert at == last_good * 128
    assert 0 <= detected - (188 + count) * 128 <= 2 * FloorLoss.WINDOW_S * CARD_RATE_HZ


@pytest.mark.parametrize("offset", [0, 100])
def test_floor_loss_books_permanent_rise_with_small_post_loss_jitter(offset):
    p = np.arange(3750) % 200
    backlog = np.where(p == 0, 0, 5 + p / 10)
    ahead = offset + np.r_[np.zeros(188), (4800 + backlog) / CARD_RATE_HZ]
    booked = _floor_bookings(ahead)
    assert len(booked) == 1
    lost, at, detected = booked[0]
    assert abs(lost - 4800) <= 128
    assert at == 188 * 128
    assert 0 <= detected - 188 * 128 <= 2 * FloorLoss.WINDOW_S * CARD_RATE_HZ


@pytest.mark.parametrize("duration", [0.3, 0.8])
def test_floor_loss_cancels_backlog_when_old_floor_returns(duration):
    ahead = np.r_[np.zeros(188),
                  np.full(round(duration * CARD_RATE_HZ / 128), 4800 / CARD_RATE_HZ),
                  np.zeros(750)]
    assert _floor_bookings(ahead) == []


def test_floor_loss_windows_count_delivered_frames_despite_stamp_jumps():
    detector = FloorLoss(128, 1024)
    assert detector.update(0.0, 0, 128) == (0, 128)
    assert detector.update(10.0, 128, 511) == (0, 128)
    assert detector.update(0.5, 639, 1) == (0, 128)
    assert detector.update(0.25, 640, 511) == (0, 128)
    assert detector.update(0.5, 1151, 1) == (256, 128)
    assert detector.update(0.25, 1152, 128) == (0, 1280)


def test_floor_loss_drift_allowance_counts_since_previous_near_floor():
    detector = FloorLoss(128, 1024)
    assert detector.update(0.0, 0, 128) == (0, 128)
    assert detector.update(1.0, 128, 512) == (0, 128)
    assert detector.update(0.01, 640, 128) == (0, 768)
    assert detector._floor == pytest.approx(640 * 200e-6 / 1024)
    for n0 in range(768, 2816, 128):
        assert detector.update(0.0, n0, 128) == (0, n0 + 128)


def test_floor_loss_downward_step_lowers_reference_immediately():
    detector = FloorLoss(128, CARD_RATE_HZ)
    assert detector.update(1.0, 0, 128) == (0, 128)
    assert detector.update(0.0, 128, 128) == (0, 256)
    assert detector._floor == 0.0
    for i in range(2, 752):
        assert detector.update(0.0, i * 128, 128) == (0, (i + 1) * 128)


@pytest.mark.parametrize("ppm", [-50, 0, 50])
@pytest.mark.parametrize("phase", range(188))
def test_floor_loss_step_at_every_window_phase(phase, ppm):
    callback = 376 + phase
    ahead = _wasapi_ahead(seconds=3, ppm=ppm, steps=((callback, 4800),))
    booked = _floor_bookings(ahead)
    assert len(booked) == 1
    lost, at, detected = booked[0]
    assert abs(lost - 4800) <= 128
    old_floor = ahead[callback - 10:callback].min()
    near_floor = np.flatnonzero(
        np.abs(ahead[:callback] - old_floor) <= 64 / CARD_RATE_HZ)
    assert at == (near_floor[-1] + 1) * 128
    assert 0 <= detected - callback * 128 <= 2 * FloorLoss.WINDOW_S * CARD_RATE_HZ


def test_floor_reference_follows_downsteps_with_variable_callback_sizes():
    detector = FloorLoss(128, 1024)
    n0 = 0
    booked = []
    for ahead in (1.0, 0.0, 0.25):
        for frames in (64, 192, 128, 128, 64, 192, 128, 128):
            lost, at = detector.update(ahead, n0, frames)
            if lost:
                booked.append((lost, at))
            n0 += frames
    assert booked == [(256, 2048)]


def test_the_card_index_maps_exactly_onto_a_native_index():
    assert to_native(CARD_RATE_HZ, 12000) == 12000
    assert to_native(4800, 12000) == 1200
    assert to_native(0, 12000) == 0


@pytest.mark.parametrize("rate", [8000, 12000, 16000, 48000])
def test_a_whole_second_of_card_is_a_whole_second_of_the_lane(rate):
    assert to_native(CARD_RATE_HZ * 7, rate) == rate * 7


def test_the_cards_own_rate_is_the_identity():
    assert to_native(123_457, CARD_RATE_HZ) == 123_457


def test_a_card_index_between_native_samples_truncates():
    """Integer division, not rounding: the index names a sample that has already
    arrived. Rounding up would report a frame position the lane cannot yet have
    decoded."""
    assert to_native(5, 12000) == 1               # 1.25 native samples
    assert to_native(7, 12000) == 1


def test_a_ten_hour_session_stays_exact():
    """The reason this is integer arithmetic. Nothing accumulates — a position is
    always converted from the card count — so a long session is as exact as a
    short one, which a float scale factor would not be."""
    n = 48000 * 3600 * 10
    assert to_native(n, 12000) == 12000 * 3600 * 10


# --- the estimator the capture paths share -----------------------------------
#
# Two capture front ends read the same card: `core.audio.StationAudio` and
# shrike's `_LiveInput`. The lost-block detector and the rate fit were written
# once and copied, and then each copy was found wrong in a DIFFERENT term and
# corrected on its own -- `core` had the anchor right and reported microseconds
# of residual scatter as a ppm; `onair` had the standard error right and
# anchored on a term that was really callback lateness. Neither correction
# reached the other, and they still answered differently on identical data.


def _points(seconds: float, ppm: float = 2.4, fs: int = CARD_RATE_HZ,
            noise: float = 0.0, seed: int = 7):
    """One (ADC instant, sample index) pair a second off a card `ppm` fast."""
    rng = np.random.default_rng(seed)
    return [(n / fs / (1 + ppm * 1e-6) + rng.normal(0.0, noise), n)
            for n in range(0, int(seconds * fs) + 1, fs)]


def test_one_estimator_and_not_two():
    """The gate the divergence earned.

    A second copy of either of these is how the last two corrections came to
    apply to one capture path and not the other."""
    paths = (PACKAGE / "core" / "audio.py",
             PACKAGE / "shrike" / "onair.py",
             TOOLS / "kestrel_connect.py")
    if absent := [p for p in paths if not p.exists()]:
        pytest.skip(f"{absent[0]} is not in this tree: the distribution ships no "
                    "tools/, and kestrel's capture path lives there")
    offences = [
        f"{path.name}: {mark}"
        for path in paths
        for mark in ("lstsq", "np.linalg.inv", "blocksize / 2 /")
        if mark in path.read_text(encoding="utf-8")
    ]
    assert not offences, (
        "the clock fit and the lost-block detector live in core.rates, and every "
        "capture path calls them:\n  " + "\n  ".join(offences))


def test_a_short_baseline_answers_and_says_how_well():
    """One rule, and it is the sigma rather than a threshold.

    shrike refused to fit under 30 s of baseline and `core` did not, so
    `preflight` -- whose stream is a dozen seconds by the time the fit runs --
    printed a confident ppm off a baseline the other copy called unmeasurable.
    Refusing is not the fix: preflight's question is whether the card is running
    at 48000 at all, a device handing back 44100 reads -81000 ppm, and a line
    nothing could measure fails the whole run. The slope's standard error already
    carries the baseline, so it is what both of them report.
    """
    runs = {secs: [rate_fit(_points(secs, noise=200e-6, seed=s), CARD_RATE_HZ)
                   for s in range(40)]
            for secs in (5.0, 60.0)}
    for secs, fits in runs.items():
        assert all(np.isfinite(f).all() for f in fits), secs
        covered = sum(abs(ppm - 2.4) < sigma for ppm, sigma in fits)
        assert covered >= 24, (
            f"{secs} s: the error bar covered the planted crystal {covered}/40 "
            "times, which is not what one sigma means")
    short, long = (float(np.median([s for _, s in runs[secs]]))
                   for secs in (5.0, 60.0))
    assert short > 5 * long, (
        f"a 5 s baseline must not report a 60 s baseline's confidence: "
        f"sigma {short:.1f} against {long:.1f}")


def test_a_fit_with_no_residual_degrees_of_freedom_declines():
    assert all(np.isnan(rate_fit(_points(0.0), CARD_RATE_HZ)))
    assert all(np.isnan(rate_fit(_points(1.0), CARD_RATE_HZ)))


def test_the_fit_reads_the_crystal_and_not_the_startup():
    """Differencing the endpoints charges the ~0.1 s of stream startup during
    which the clock runs and no samples arrive to the crystal, which fabricates
    about -1700 ppm. A fixed offset belongs in the intercept."""
    pts = [(t + 0.1, n) for t, n in _points(60.0)]
    ppm, _ = rate_fit(pts, CARD_RATE_HZ)
    assert abs(ppm - 2.4) < 0.01, f"{ppm=:+.2f}"


def test_a_dropped_block_is_the_only_trace_a_starved_interpreter_leaves():
    """Eight pure-Python threads cost this station 87% of a 90 s capture with
    `input_overflow` false on every callback that ran."""
    fs, blk = CARD_RATE_HZ, 128
    assert lost_step(blk / fs, 0.0, blk, fs) == blk
    assert lost_step(3 * blk / fs, 0.0, blk, fs) == 3 * blk


def test_drift_can_never_accumulate_into_the_lost_count():
    """Half a block, not a block: a card 100 ppm out gains 0.0000128 s per 128
    samples and would otherwise be counted as loss the moment the sum crossed
    one."""
    fs, blk = CARD_RATE_HZ, 128
    assert lost_step(0.4 * blk / fs, 0.0, blk, fs) == 0
    assert lost_step(0.6 * blk / fs, 0.0, blk, fs) == round(0.6 * blk)


def test_the_first_callback_has_nothing_to_compare_against():
    assert lost_step(0.5, None, 128, CARD_RATE_HZ) == 0


def test_a_clean_line_says_only_what_it_can_see():
    """`lost` is anchored on the converter's own timestamps, so loss upstream of
    them is invisible to it. Only a second receiver could see such a hole, and the
    one witnessed arm does not show one: +260 ms against a counter justifying 295,
    once the aligner's 8300 ppm framing error is corrected. The bound rests on
    where the count is anchored, not on that arm."""
    clean = clock_report(samples=60 * CARD_RATE_HZ, lost=0, xruns=0, underruns=0,
                         points=_points(60.0), blocksize=128, fs=CARD_RATE_HZ)
    assert "capture clock:" in clean
    assert "no loss we can see" in clean
    assert "SPLICED" not in clean
    spliced = clock_report(samples=60 * CARD_RATE_HZ, lost=14924, xruns=0,
                           underruns=0, points=_points(60.0), blocksize=128,
                           fs=CARD_RATE_HZ)
    assert "SPLICED" in spliced and "311 ms" in spliced


@pytest.mark.parametrize("seconds", [5.0, 20.0, 29.9, 60.0])
def test_the_two_capture_paths_answer_alike_on_identical_data(seconds):
    """The divergence, as it was found.

        dur=    5 n=  5  core=-4860.42  onair=nan
        dur=   20 n= 20  core=-4859.82  onair=nan
        dur= 29.9 n= 30  core=-4859.99  onair=nan
        dur=   60 n= 60  core=-4860.00  onair=-4860.00

    One copy carried a 30 s baseline rule and the other did not, so the same
    stream was unmeasurable to shrike and a confident figure to `preflight` --
    whose own stream is a dozen seconds by the time it asks.
    """
    from hfmodem.core.audio import StationAudio                # noqa: PLC0415
    from hfmodem.shrike.onair import _LiveInput                # noqa: PLC0415

    pts = _points(seconds, ppm=-4860.0)
    core = StationAudio.__new__(StationAudio)
    core._fit = pts
    shrike = _LiveInput.__new__(_LiveInput)
    shrike._fit, shrike._fits, shrike.fs = pts, [], CARD_RATE_HZ

    assert core.clock_ppm()[0] == shrike.clock_ppm()
    assert abs(shrike.clock_ppm() + 4860.0) < 2.0, shrike.clock_ppm()


def test_the_count_is_one_way_and_says_what_that_costs():
    """Lost capture does not come back, so a down-step is not a credit.

    Which makes this a ratchet, and the ratchet is only harmless where `ahead`
    cannot swing: asking the built-in 44100 device for 48000 puts CoreAudio's
    rate converter in the path, sawtooths the timestamps +/-125 samples and banks
    2082 ms over 30 s of a stream `rate_fit` reads at -0.73 ppm. The station's
    codec is opened at the rate it runs at and has nothing to swing.
    """
    fs, blk = CARD_RATE_HZ, 128
    assert lost_step(0.0, 125 / fs, blk, fs) == 0, "a down-step is not a credit"
    saw, prev, banked = [0.0, 125 / fs] * 3 + [0.0], None, 0
    for a in saw:
        banked += lost_step(a, prev, blk, fs)
        prev = a
    assert banked == 375, (
        f"the sawtooth nets to zero and this banks {banked} -- true of the "
        "counter, and the reason a resampled stream must not be read off it")


# --- the host the reading was taken on ---------------------------------------
#
# The seven-day loss ramp -- daily medians 0.00 to 7.15 ms of air lost per second
# of stream, monotone across one boot session -- was reconstructed from file
# mtimes and `last reboot`, because no session said what machine it ran on.

HOST_LINE = re.compile(r"host: (\d+) s since boot, (\d+) threads in this process")


def test_the_host_line_says_the_two_things_the_ramp_could_not_separate():
    m = HOST_LINE.fullmatch(host_report())
    assert m, host_report()
    assert int(m.group(1)) > 0
    assert int(m.group(2)) == threading.active_count()


def test_the_uptime_is_the_machines_and_not_the_interpreters():
    """A clock that restarted with the process would read a few seconds on every
    arm ever run, which is a column of noise wearing the name of the variable."""
    child = subprocess.run(
        [sys.executable, "-c",
         "from hfmodem.core.rates import host_report; print(host_report())"],
        capture_output=True, text=True, check=True,
        env={"PYTHONPATH": os.pathsep.join([str(hermetic.GUARD), str(PACKAGE.parent)]),
             "PATH": "/usr/bin:/bin",
             **{key: os.environ[key] for key in ("HERMETIC_WORK", "HERMETIC_TAG")}})
    fresh = int(HOST_LINE.search(child.stdout).group(1))
    assert abs(fresh - int(HOST_LINE.search(host_report()).group(1))) <= 5, (
        f"a process seconds old reports {fresh} s since boot -- that is its own "
        "age, not the machine's")


def test_the_thread_count_is_this_processs_own():
    """What starves the callback is the GIL, so the count that can matter is the
    one inside this interpreter -- not the machine's run queue."""
    before = int(HOST_LINE.search(host_report()).group(2))
    stop = threading.Event()
    extra = threading.Thread(target=stop.wait)
    extra.start()
    try:
        assert int(HOST_LINE.search(host_report()).group(2)) == before + 1
    finally:
        stop.set()
        extra.join()


def test_every_capture_path_says_what_host_it_ran_on():
    """Three front ends record on this station, and a field on one of them is a
    column with holes in it: the ramp is read across sessions, so an arm that
    does not answer is an arm the regression drops."""
    paths = (PACKAGE / "shrike" / "onair.py",
             PACKAGE / "besra" / "host" / "run_server.py",
             TOOLS / "kestrel_connect.py")
    if absent := [p for p in paths if not p.exists()]:
        pytest.skip(f"{absent[0]} is not in this tree: the distribution ships no "
                    "tools/, and kestrel's capture path lives there")
    silent = [str(path) for path in paths
              if "host_report()" not in path.read_text(encoding="utf-8")]
    assert not silent, (
        "every capture path prints core.rates.host_report beside its own "
        "teardown:\n  " + "\n  ".join(silent))


def _alsa_card():
    from hfmodem.core.audio import StationAudio
    card = StationAudio(input_device='fake', output_device=None, blocksize=128)
    card.host_api = 'ALSA'
    card._callback_stamp_shift = lambda current, entered: 0.
    return card


def _deliver(card, block, offset, *, flags=0, delay=0):
    at = card.samples
    adc = 100. + (at + offset) / CARD_RATE_HZ
    now = 101. + (at + delay) / CARD_RATE_HZ
    card._block(at, flags, (adc, now, 0.), now, block, None)


def _jitter(i):
    # A short USB excursion every six blocks, with occasional larger returns.
    return (64 + i // 6 % 87 if i % 6 == 2 else 48 if i % 6 == 5 else 0)


def test_alsa_ten_minutes_of_returning_steps():
    card = _alsa_card()
    block = np.zeros(128, np.float32)
    for i in range(600 * CARD_RATE_HZ // len(block)):
        _deliver(card, block, _jitter(i))
    assert card.lost == card.air_lost == 0
    assert card.lost_at == card.air_at == []
    assert not card.overflows and not card.notices and not card.pending_loss


@pytest.mark.parametrize('size', [64, 100, 921, 5000])
def test_alsa_one_persistent_step_inside_jitter(size):
    from hfmodem.core.audio import StreamLane
    card = _alsa_card()
    lane = card.subscribe(StreamLane(CARD_RATE_HZ))
    block = np.zeros(128, np.float32)
    edge = 373
    for i in range(1100):
        _deliver(card, block, _jitter(i) + (size if i >= edge else 0),
                 delay=13 if i >= edge else 0)
        if i == edge:
            assert card.pending_loss == size
        if i < edge + 187:
            assert card.lost == 0 and not lane.faults
        else:
            assert card.lost == card.air_lost == size
    assert card.air_at == [(edge * 128, size)]
    (at, step, silence), = card.lost_at
    assert (at, step) == card.air_at[0]
    assert silence == pytest.approx(141 / CARD_RATE_HZ)
    assert [(f.index, f.cause) for f in lane.faults] == [(at, 'timestamp loss')]
    assert lane.resyncs == 0
    assert card._longest_fit[-1][1] < at <= card._fit[0][1]


def test_alsa_two_steps_fifty_ms_apart():
    card = _alsa_card()
    block = np.zeros(128, np.float32)
    _deliver(card, block, 0)
    _deliver(card, block, 100)
    for _ in range(17):
        _deliver(card, block, 100)
    _deliver(card, block[:96], 100)
    assert card.samples == 128 + 2400
    _deliver(card, block, 1021)
    assert card.pending_loss == 1021
    for _ in range(200):
        _deliver(card, block, 1021)
        if card.lost == 100:
            assert card.pending_loss == 921
    assert card.air_at == [(128, 100), (2528, 921)]
    assert card.lost == card.air_lost == 1021 and not card.pending_loss


def test_alsa_overrun_and_silence_keep_the_measured_step():
    from hfmodem.core import audio_io
    from hfmodem.core.audio import StreamLane
    card = _alsa_card()
    lane = card.subscribe(StreamLane(CARD_RATE_HZ))
    block = np.zeros(128, np.float32)
    _deliver(card, block, 0)
    _deliver(card, block, 921, flags=audio_io.INPUT_OVERFLOW)
    assert card.air_at == [(128, 921)]
    assert lane.resyncs == card.overflows == len(card.notices) == 1
    _deliver(card, block, 5921, delay=5100)
    assert card.air_at == [(128, 921), (256, 5000)]
    assert not card.pending_loss


def test_alsa_a_late_callback_does_not_vouch_for_a_small_step():
    card = _alsa_card()
    pcm = np.zeros(128, np.float32)
    for i in range(400):
        _deliver(card, pcm, 80 if 10 <= i < 60 else 0, delay=300 if i == 10 else 0)
        assert not card.lost and card.pending_loss == (80 if 10 <= i < 60 else 0)


@pytest.mark.parametrize('flagged', [9, 10, 11])
def test_alsa_a_flag_and_a_step_for_one_gap_count_once(flagged):
    from types import SimpleNamespace
    from hfmodem.core import audio_io
    from hfmodem.core.rates import AlsaLoss
    from hfmodem.core.recording import AdcClock
    card = _alsa_card()
    clock = AdcClock(CARD_RATE_HZ)
    clock.alsa_loss = AlsaLoss(128, CARD_RATE_HZ)
    pcm = np.zeros(128, np.float32)
    for i in range(400):
        rise = 921 if i >= 10 else 0
        _deliver(card, pcm, rise, flags=audio_io.INPUT_OVERFLOW if i == flagged else 0)
        clock.push_adc(pcm, SimpleNamespace(inputBufferAdcTime=100. + (i * 128 + rise) / CARD_RATE_HZ,
                                            currentTime=None), overflow=i == flagged)
        if i == flagged == 10:
            assert card.lost == 921 and not card.pending_loss
    assert card.air_at == [(1280, 921)]
    assert card.lost == card.air_lost == 921 and not card.pending_loss
    assert clock.position == card.samples + 921


def test_alsa_drift_and_slow_latency_rise_never_open_a_step():
    from hfmodem.core.rates import AlsaLoss
    detector = AlsaLoss(128, CARD_RATE_HZ)
    prev = None
    for n in range(0, 3600 * CARD_RATE_HZ, 128):
        ahead = 100. + n * 50e-6 / CARD_RATE_HZ + min(n / CARD_RATE_HZ, 30) * .004
        assert not detector.update(ahead, prev, n, 128)
        assert not detector.pending
        prev = ahead


def _frame_with_stamp_excursion(card, samples):
    pcm = np.pad(samples.astype(np.float32), (0, 24000 + (-len(samples)) % 128))
    middle = len(samples) // 256
    for i in range(0, len(pcm), 128):
        _deliver(card, pcm[i:i+128], 99 if middle <= i // 128 < middle + 12 else 0)


def test_burst_frame_through_alsa_stamp_excursion():
    from hfmodem.core import audio, resample
    from hfmodem.tests.besra.test_burst_frames import a_frame, read, BurstReceiver
    card = _alsa_card()
    lane = card.subscribe(audio.StreamLane(CARD_RATE_HZ))
    raw, frame = a_frame(4, 2400, 1, 77, np.random.default_rng(4))
    _frame_with_stamp_excursion(card, resample.to_card(np.pad(frame, (3600, 1200)), 12000))
    chunk, = lane.poll()
    assert not chunk.faults and not card.notices and not lane.resyncs
    events = read(BurstReceiver(2400, 77), resample.from_card(chunk.samples, 12000))
    assert [w.body for what, _, words in events if what == 'words' for w in words] == raw


def test_vara_frame_through_alsa_stamp_excursion():
    from hfmodem.kestrel.vara import vara_mfsk as mfsk, vara_frames as frames
    from hfmodem.station.link import KestrelLink
    from hfmodem.tests.kestrel.test_station_runtime import station
    st, _ = station()
    card = _alsa_card()
    link = KestrelLink(st)
    card.subscribe(link.lane)
    kind = frames.CR500
    burst = mfsk.synth_burst('W1AW', kind)
    _frame_with_stamp_excursion(card, burst)
    link.poll()
    transport = link.runtime.transport
    assert not any('capture gap' in m for m in transport.messages)
    assert not link.lane.faults and not transport.fault.is_set() and not card.notices
    heard = np.concatenate([transport.frames.get_nowait()[2]
                            for _ in range(transport.frames.qsize())])
    assert mfsk.demod_burst(heard, kind) == frames.handshake_tones('W1AW', kind)
    edge = card.samples
    for _ in range(188):
        _deliver(card, np.zeros(128, np.float32), 921)
    link.poll()
    assert sum(f'capture gap at sample {edge}:' in m for m in transport.messages) == 1


def test_alsa_an_excursion_can_end_on_top_of_a_real_loss():
    card = _alsa_card()
    pcm = np.zeros(128, np.float32)
    for i in range(500):
        rise = (99 if 60 <= i < 184 else 0) + (921 if i >= 80 else 0)
        _deliver(card, pcm, rise + (3 if i == 184 else 0))
        if i == 80:
            assert card.pending_loss == 1020
        if i == 184:
            assert card.pending_loss == 921
    assert card.air_at == [(80 * 128, 921)]


def test_alsa_return_on_the_last_callback_and_a_partial_return():
    card = _alsa_card()
    pcm = np.zeros(128, np.float32)
    for i in range(600):
        _deliver(card, pcm, 150 if 10 <= i < 197 or i == 210 else 100 if i > 210 else 0)
    assert card.air_at == [(210 * 128, 100)]


def test_alsa_downward_excursion_does_not_charge_the_rebound():
    card = _alsa_card()
    pcm = np.zeros(128, np.float32)
    for i in range(500):
        _deliver(card, pcm, -100 if 5 <= i < 129 else 0)
    assert not card.lost and not card.pending_loss


@pytest.mark.parametrize('stamps', [(-49, -49, 17, 17), (-48, -48, 27, 27),
                                    (-49,) * 6 + (29,) * 2])
def test_alsa_low_stamps_before_high_ones_are_not_a_loss(stamps):
    card = _alsa_card()
    pcm = np.zeros(128, np.float32)
    for i in range(500):
        rise = stamps[i - 100] if 100 <= i < 100 + len(stamps) else 0
        _deliver(card, pcm, rise)
        assert not card.lost and not card.pending_loss


def test_standalone_vara_recording_and_taps_use_the_same_gap(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from hfmodem.tests.kestrel.test_capture_clock import kestrel_connect as kc, _Times, _Status
    from hfmodem.core.recording import ResolvedRecording
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(
        InputStream=lambda **kw: SimpleNamespace(device=1, close=lambda: None),
        query_devices=lambda *args: {'max_output_channels': 1, 'hostapi': 1},
        query_hostapis=lambda api: {'name': 'ALSA'}))
    io = kc.AudioVaraIO('fake', 'fake', record=tmp_path / 'rx.wav',
                        resolved=ResolvedRecording('off', 'test'))
    gaps = []

    def tap(frame):
        pass

    tap.gap = gaps.append
    io.taps.append(tap)
    pcm = np.zeros((128, 1), np.float32)
    try:
        for i in range(850):
            rise = 99 if 10 <= i < 134 else 921 if i >= 300 else 0
            io._on_rx(pcm, 128, _Times((i * 128 + rise) / 48000), _Status())
            if i == 200:
                assert not io.lost and not gaps and not io._capture_gaps
        assert gaps == [921] and io.lost == 921
        assert list(io._capture_gaps) == [(38400, 39321)]
        assert io.rec.rx.gaps == [[38400, 39321]]
        assert io.rec.position == io.rec.rx.position == io.samples + io.lost
    finally:
        io.rec.close()
        io._stream.close()
