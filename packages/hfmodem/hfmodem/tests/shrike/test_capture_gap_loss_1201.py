# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which stamp steps and flagged blocks are air the stream never got.

WS8EOC-80 12-01: ALSA stamp holes must not leave SL1 ENTRY 119 ms late.
Measured grants and logged entry/gap counts are preserved in the fixture.
Reconstructed ADC transitions and synthetic flag variations are explicit;
on ALSA no association between a flag and a flight hole is required.

CoreAudio, duplex loopback, 12-09: data/evidence/a16ac585fc9b5952af92733e118b240c8d8ea636e03acc8d1cc0b5539cf250bc/slip128.log and
data/evidence/b82273d25455d15b150b1e4e3a78c9f36abe9bee825fc2d9a8d89f324005fd91 Every burst after a capture loss reached
the witness recording late by the running sum of what was lost while its onset
in our own capture did not move: lost capture is lost air, for keys and peer
slots alike. Those steps were whole blocks, unflagged, under callbacks silent
for slightly less than the step; the station's codec flags its overloads, so an
unflagged step counts only on the silence that covers it.

CoreAudio, USB codec, WS8EOC and VE3KPG 12-09: the gateway's packets stood one
block earlier in the stream per input-overflow callback, and an unflagged
164-sample step moved nothing. That host's cycle was one block, which its
callbacks show by each carrying a `currentTime` of its own. A flag is a block
there and nowhere else: K4MSU 11-07 04:51Z raised its first at sample 0, before
there was a grid to move.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, spec
from hfmodem.tests.shrike.test_clockfit import BLOCK, FS, _Status, _Times, _live_late

CASE = json.loads((Path(__file__).parent / 'fixtures/capture-gap-loss-1201.json').read_text())


def grid():
    return onair._MasterGrid(anchor=0, slot_n=60000, offset_n=8880,
                             packet_n=46080, cs_n=5760, d_max_n=6240)


def live_for_host(monkeypatch, host):
    # Exercise host policy initialization before the fake stream's first block.
    monkeypatch.setattr(onair, 'host_api_name', lambda stream: host)
    live, now = _live_late(monkeypatch)
    assert live.host_api == host
    return live, now


def callback(live, now, at, adc, wall, *, overflow=False):
    now['now'] = wall
    status = _Status()
    status.input_overflow = overflow
    live._stream.callback(np.zeros((BLOCK, 1), np.float32), BLOCK,
                          _Times(wall, adc), status)
    assert live.samples == at + BLOCK


@pytest.mark.parametrize('flags', ['none', 'at_gap', 'after_gap'])
def test_flight_holes_keep_entry_on_the_measured_1250_025_ms_raster(monkeypatch, flags):
    assert onair.RadioTx.entry_delay_n == CASE['entry_delay_n']
    live, now = live_for_host(monkeypatch, CASE['host_api'])
    g, old = grid(), grid()
    for raster in (g, old):
        raster.anchor = CASE['initial_anchor']
        raster.protocol, raster.sending = spec.Protocol.PACTOR3, True
        raster.entry_key_n = raster._first_entry_key_n = CASE['entries'][0]['audio_sample']
    ev = onair._CycleEvidence(live, SimpleNamespace(host=None), g, None)
    moved, total, gap_index = [], 0, 0
    old_phase, new_phase = {}, {}
    initial_phase = CASE['entries'][0]['audio_sample'] - CASE['entries'][0]['grant_sample']
    try:
        # Replay in capture order, projecting each scheduled entry using only
        # holes seen by that entry. Later holes must not repair earlier keys.
        for entry in CASE['entries']:
            while (gap_index < len(CASE['gaps'])
                   and CASE['gaps'][gap_index]['at'] < entry['grant_sample']):
                gap = CASE['gaps'][gap_index]
                at, step = gap['at'], gap['step']
                # Adjacent gaps can share a confirmation window.
                if not live.pending_loss:
                    live.samples, live._ahead = at - BLOCK, None
                    callback(live, now, at - BLOCK, (at - BLOCK + total) / FS, 1 + at / FS)
                callback(live, now, at, (at + total + step) / FS,
                         now['now'] + gap['silence_ms'] / 1000, overflow=flags == 'at_gap')
                total += step
                old.note_capture_step(step, at=at)
                gap_index += 1
                next_at = (CASE['gaps'][gap_index]['at'] if gap_index < len(CASE['gaps'])
                           else entry['grant_sample'])
                while True:
                    if ev.input_loss('flight-entry'):
                        moved.append(CASE['initial_anchor'] - g.anchor)
                    if live.samples >= next_at or live.samples >= at + 188 * BLOCK:
                        break
                    callback(live, now, live.samples, (live.samples + total) / FS,
                             now['now'] + BLOCK / FS,
                             overflow=flags == 'after_gap' and live.samples == at + BLOCK)

            # Preserve flown +4.875 ms and TX18's observed admission slip.
            delay = CASE['entry_delay_n'] + entry['admission_late_n']
            scheduled_old = old.boundary(entry['slot']) + delay
            scheduled_new = g.boundary(entry['slot']) + delay
            assert scheduled_old == entry['audio_sample']
            assert scheduled_new == scheduled_old - total
            assert entry['grant_sample'] == max(x for x in CASE['grants'] if x < scheduled_new)
            assert not any(entry['grant_sample'] <= gap['at'] < scheduled_old
                           for gap in CASE['gaps'])
            # First-block DAC estimate in the report: submitted onset + driver
            # offset + 7 ms chain correction. The scheduler cached 720 samples;
            # actual reported offset is 768 on a few blocks (a further +1 ms).
            dac_delta = (entry['submitted_onset'] + entry['driver_offset']
                         + CASE['chain_correction_n'] - entry['audio_sample'])
            old_phase[entry['tx']] = ((scheduled_old + dac_delta - entry['grant_sample'] - initial_phase)
                                     / FS * 1000)
            new_phase[entry['tx']] = ((scheduled_new + dac_delta - entry['grant_sample'] - initial_phase)
                                     / FS * 1000)
            assert old_phase[entry['tx']] == pytest.approx(entry['late_vs_initial_ms'], abs=0.01)
            assert abs(new_phase[entry['tx']]) < 3.0

        assert [old_phase[tx] for tx in (20, 23, 24, 25)] == pytest.approx([37, 57, 75, 120], abs=0.7)
        assert moved == [863, 1758, 2654, 3551, 4302, 4993, 5735]
        assert live.lost == live.air_lost == total == 5735
        assert live.air_at == [(gap['at'], gap['step']) for gap in CASE['gaps']]
        assert g.entry_key_n == g._first_entry_key_n == CASE['entries'][0]['audio_sample'] - total
        assert live.xruns == (0 if flags == 'none' else 7)
        assert not ev.input_loss('already-consumed')
        assert onair._loss_seen(live, details=True).count('air missing from the stream') == 7
        assert old.anchor == CASE['initial_anchor']

        # Independent PCM observations restore the flight's measured peer
        # period; the local scheduler intentionally retains its 60000-sample
        # slot, whose small clock difference is inside the phase bound above.
        grants = np.asarray(CASE['grants'])
        correction = np.array([sum(gap['step'] for gap in CASE['gaps'] if gap['at'] < x)
                               for x in grants])
        cycles = np.arange(len(grants))
        slope, origin = np.polyfit(cycles, grants + correction, 1)
        residual = (grants + correction - (origin + cycles * slope)) / FS * 1000
        assert slope / FS * 1000 == pytest.approx(1250.025, abs=0.002)
        assert np.sqrt(np.mean(residual ** 2)) < 0.6
        assert np.max(np.abs(residual)) < 1.7
    finally:
        live.close()


def test_first_hole_uses_the_flights_logged_adc_and_delivered_counts(monkeypatch):
    live, now = live_for_host(monkeypatch, CASE['host_api'])
    rows = CASE['first_gap_callbacks_sample_frames_wall_ms_adc_ms']
    live.samples, live._ahead = rows[0][0], None
    try:
        for at, frames, wall_ms, adc_ms in rows:
            assert frames == BLOCK
            callback(live, now, at, adc_ms / 1000, 1 + wall_ms / 1000)
        assert live.pending_loss == 863 and not live.lost
        for _ in range(187):
            adc_ms += BLOCK / FS * 1000
            callback(live, now, live.samples, adc_ms / 1000, now['now'] + BLOCK / FS)
        g = grid()
        assert onair._CycleEvidence(live, None, g, None).input_loss('logged-stamps')
        assert g.anchor == -863
        assert live.air_lost == live.lost == 863
        assert live.xruns == 0
    finally:
        live.close()


def steady(live, now, blocks=onair.HOST_CYCLE_RUN):
    """Callbacks a block apart, each on a host cycle of its own."""
    for _ in range(blocks):
        at = live.samples
        callback(live, now, at, (at + live.lost) / FS, now['now'] + BLOCK / FS)


@pytest.mark.parametrize('host', ['Core Audio', 'Windows WASAPI', 'ALSA', 'JACK Audio Connection Kit', None])
def test_a_flagged_block_is_one_block_of_air_whatever_its_stamps_stepped(monkeypatch, host):
    live, now = live_for_host(monkeypatch, host)
    g = grid()
    ev = onair._CycleEvidence(live, None, g, None)
    try:
        # Late callbacks with contiguous converter time lost no samples.
        now['now'] = 1
        steady(live, now)
        assert live.lost == live.air_lost == 0
        # 863 stamped on a flagged callback, and a second flag after it.
        at = live.samples
        callback(live, now, at, (at + 863) / FS, now['now'] + BLOCK / FS, overflow=True)
        callback(live, now, at + BLOCK, (at + BLOCK + 863) / FS,
                 now['now'] + BLOCK / FS, overflow=True)
        steady(live, now)
        moved = ev.input_loss('flagged')
        assert live.xruns == 2
        if host == 'ALSA':
            assert moved and g.anchor == -863
            assert live.lost == live.air_lost == 863
        elif host == 'Windows WASAPI':
            assert not moved and g.anchor == 0
            assert live.lost == live.air_lost == 0 and live.estimated_lost == 863
        elif host == 'Core Audio':
            assert moved and g.anchor == -2 * BLOCK
            assert live.lost == 863
            assert live.air_at == [(at, BLOCK), (at + BLOCK, BLOCK)]
            assert 'stream clock stepped' not in onair._loss_seen(live, details=True)
        else:
            # No flag on this host has been measured against the air: the
            # stamps stepped under callbacks that ran through, and that is all.
            assert not moved and g.anchor == 0 and g._p3_step.samples == 863
            assert live.lost == 863 and live.air_lost == 0
        if host in ('Core Audio', 'ALSA', 'Windows WASAPI'):
            # The flags account for the step: it is not also held for a frame check.
            assert g._p3_step is None
        assert not ev.input_loss('already-consumed')
    finally:
        live.close()


def test_a_flag_as_the_stream_starts_is_no_block_of_air(monkeypatch):
    # K4MSU 11-07 04:51Z: "1 driver xrun(s), first at sample 0".
    live, now = live_for_host(monkeypatch, 'Core Audio')
    try:
        for k in range(1, onair.HOST_CYCLE_RUN - 1):
            callback(live, now, k * BLOCK, k * BLOCK / FS, k * BLOCK / FS, overflow=k < 3)
        assert live.xruns == 2 and live.air_at == [] and live.air_lost == 0
    finally:
        live.close()


def test_a_flag_under_a_host_buffer_of_several_blocks_is_no_block_of_air(monkeypatch):
    # PortAudio stamps `currentTime` once a host buffer: two blocks share each.
    live, now = live_for_host(monkeypatch, 'Core Audio')
    try:
        for k in range(1, 41):
            callback(live, now, k * BLOCK, k * BLOCK / FS, (k // 2) * 2 * BLOCK / FS,
                     overflow=k in (30, 31))
        assert live.xruns == 2 and live.air_at == [] and live.air_lost == 0
    finally:
        live.close()


def stall(live, now, at, step, *, flags=0, silent=False, after=onair.FLAG_TRAIL + 2):
    """A stamp step ahead of the block at `at`, the callbacks silent for all of
    it or for none, then `flags` overflow callbacks trailing it by two blocks,
    as the codec's did, and `after` blocks from the step in all."""
    live.samples, live._ahead = at - (onair.HOST_CYCLE_RUN + 1) * BLOCK, None
    now['now'] += 1
    steady(live, now, onair.HOST_CYCLE_RUN + 1)
    ahead = live.lost
    for k in range(after):
        callback(live, now, at + k * BLOCK, (at + k * BLOCK + ahead + step) / FS,
                 now['now'] + (BLOCK + step * (silent and not k)) / FS,
                 overflow=2 <= k < 2 + flags)


@pytest.mark.parametrize('host', ['Core Audio', None])
@pytest.mark.parametrize('step', [164, 256, 7680])
def test_an_unflagged_step_the_callbacks_ran_through_leaves_the_grid_alone(
        monkeypatch, host, step, capsys):
    live, now = live_for_host(monkeypatch, host)
    g = grid()
    try:
        stall(live, now, 1647744, step)
        assert not onair._CycleEvidence(live, None, g, None).input_loss('codec')
        assert g.anchor == 0 and g._p3_step.samples == step
        assert live.lost == step and live.air_lost == 0 and live.air_at == []
        assert 'the grid holds' in capsys.readouterr().out
        assert 'stream clock stepped' in onair._loss_seen(live, details=True)
    finally:
        live.close()


def test_an_unflagged_step_the_callbacks_were_silent_for_is_air(monkeypatch):
    # 0921-1209 hold 84: no whole number of blocks, and no callback for all of it.
    live, now = live_for_host(monkeypatch, 'Core Audio')
    g, at, step = grid(), 5360000, 153904
    try:
        live.samples, live._ahead = at - BLOCK, None
        callback(live, now, at - BLOCK, (at - BLOCK) / FS, now['now'] + 1)
        callback(live, now, at, (at + step) / FS, now['now'] + (step + BLOCK) / FS)
        assert onair._CycleEvidence(live, None, g, None).input_loss('hold_84')
        assert live.air_at == [(at, step)] and g.anchor == -step
    finally:
        live.close()


@pytest.mark.parametrize('step, flags, silent, air', [
    (200, 2, False, 256), (268, 2, False, 256),   # the codec's: the flags are the loss
    (256, 1, False, 128),
    (256, 2, True, 256), (256, 1, True, 256),     # one event, not counted twice
    (256, 3, True, 384),                          # flags past the step add their blocks
])
def test_a_step_and_the_flags_trailing_it_are_one_event(
        monkeypatch, step, flags, silent, air):
    live, now = live_for_host(monkeypatch, 'Core Audio')
    g = grid()
    try:
        stall(live, now, 688384, step, flags=flags, silent=silent)
        assert onair._CycleEvidence(live, None, g, None).input_loss('codec')
        assert g.anchor == -air and g._p3_step is None
        assert live.lost == step and live.air_lost == air
    finally:
        live.close()


def test_a_flag_long_after_a_counted_step_is_its_own_block(monkeypatch):
    live, now = live_for_host(monkeypatch, 'Core Audio')
    try:
        stall(live, now, 213504, 7680, silent=True, after=onair.FLAG_TRAIL + 1)
        at = live.samples
        callback(live, now, at, (at + 7680) / FS, now['now'] + BLOCK / FS, overflow=True)
        assert live.air_at == [(213504, 7680), (at, BLOCK)]
    finally:
        live.close()


@pytest.mark.parametrize('step, air', [(200, 256), (268, 256)])
def test_a_read_between_a_step_and_its_flags_moves_the_grid_once(monkeypatch, step, air, capsys):
    """WS8EOC 12-09: the flags came two and three callbacks behind the stamps.
    Asked in between, the step is not yet the clock's or the air's."""
    live, now = live_for_host(monkeypatch, 'Core Audio')
    g, at = grid(), 688384
    ev = onair._CycleEvidence(live, None, g, None)
    try:
        stall(live, now, at, step, after=2)
        assert not ev.input_loss('pre-key') and g.anchor == 0 and g._p3_step is None
        assert 'clock' not in capsys.readouterr().out
        for k in (2, 3):
            callback(live, now, at + k * BLOCK, (at + k * BLOCK + step) / FS,
                     now['now'] + BLOCK / FS, overflow=True)
        assert ev.input_loss('window') and g.anchor == -air
        steady(live, now, onair.FLAG_TRAIL)
        assert not ev.input_loss('next') and g.anchor == -air and g._p3_step is None
        out = capsys.readouterr().out
        assert out.count('CAPTURE LOSS') == 1 and 'clock' not in out
        assert ev.lost == live.lost == step
    finally:
        live.close()


def test_a_step_no_flag_follows_is_called_the_clocks_once_its_flags_are_overdue(monkeypatch):
    live, now = live_for_host(monkeypatch, 'Core Audio')
    g, at = grid(), 1647744
    ev = onair._CycleEvidence(live, None, g, None)
    try:
        stall(live, now, at, 164, after=onair.FLAG_TRAIL - 1)
        assert not ev.input_loss('pre-key') and g._p3_step is None
        steady(live, now, 2)
        assert not ev.input_loss('window') and g._p3_step.samples == 164 and g.anchor == 0
    finally:
        live.close()


def test_a_reader_started_at_the_grid_leaves_what_came_before_it_behind(monkeypatch):
    live, now = live_for_host(monkeypatch, 'Core Audio')
    g = grid()
    ev = onair._CycleEvidence(live, None, g, None)
    try:
        stall(live, now, 213504, 256, flags=2)
        ev.loss.skip()
        assert not ev.input_loss('first') and g.anchor == 0
        stall(live, now, 413504, 256, flags=1)
        assert ev.input_loss('second') and g.anchor == -BLOCK
    finally:
        live.close()
