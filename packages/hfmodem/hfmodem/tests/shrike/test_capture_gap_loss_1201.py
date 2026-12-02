# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC-80 12-01: ALSA stamp holes must not leave SL1 ENTRY 119 ms late.

Measured grants and logged entry/gap counts are preserved in the fixture.
Reconstructed ADC transitions and synthetic flag variations are explicit;
classification requires no association between a flag and a flight hole.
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
                # Skip steady blocks between holes; keep previously lost time
                # in ADC coordinates. These transitions are reconstructed.
                live.samples, live._ahead = at - BLOCK, None
                adc = (at - BLOCK + total) / FS
                wall = adc + 1
                callback(live, now, at - BLOCK, adc, wall)
                callback(live, now, at, (at + total + step) / FS,
                         wall + gap['silence_ms'] / 1000, overflow=flags == 'at_gap')
                total += step
                # A contiguous recovery block, flagged or not, adds no loss.
                callback(live, now, at + BLOCK, (at + BLOCK + total) / FS,
                         now['now'] + BLOCK / FS, overflow=flags == 'after_gap')
                assert ev.input_loss('flight-entry')
                moved.append(CASE['initial_anchor'] - g.anchor)
                # Reference the original silence-only classifier: every flight
                # hole failed it, so its chronological grid stayed put.
                assert not onair._air_missing(step, gap['silence_ms'] / 1000, FS, BLOCK)
                old.note_capture_step(step, at=at)
                gap_index += 1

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
        assert g.entry_key_n == g._first_entry_key_n == CASE['entries'][0]['audio_sample'] - total
        assert live.xruns == (0 if flags == 'none' else 7)
        assert not ev.input_loss('already-consumed')
        assert 'ALSA ADC time advanced' in onair._loss_seen(live, details=True)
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
        g = grid()
        assert onair._CycleEvidence(live, None, g, None).input_loss('logged-stamps')
        assert g.anchor == -863
        assert live.air_lost == live.lost == 863
        assert live.xruns == 0
    finally:
        live.close()


@pytest.mark.parametrize('host', ['Core Audio', 'Windows WASAPI', 'ALSA', None])
def test_delayed_overflow_after_a_lossless_stall_cannot_override_host_policy(monkeypatch, host):
    live, now = live_for_host(monkeypatch, host)
    g = grid()
    ev = onair._CycleEvidence(live, None, g, None)
    try:
        # A late callback with contiguous converter time lost no samples.
        callback(live, now, BLOCK, BLOCK / FS, 1)
        callback(live, now, 2 * BLOCK, 2 * BLOCK / FS, 1 + BLOCK / FS)
        assert live.lost == live.air_lost == 0
        # Delayed overflow coincides with an on-time, harmless stamp re-anchor.
        # CoreAudio must keep it a step even with a flag on that very callback.
        callback(live, now, 3 * BLOCK, (3 * BLOCK + 863) / FS,
                 1 + 2 * BLOCK / FS, overflow=True)
        # Another delayed flag on contiguous audio must not double-count.
        callback(live, now, 4 * BLOCK, (4 * BLOCK + 863) / FS,
                 1 + 3 * BLOCK / FS, overflow=True)
        moved = ev.input_loss('delayed-overflow')
        assert live.xruns == 2
        if host == 'ALSA':
            assert moved and g.anchor == -863
            assert live.lost == live.air_lost == 863
        elif host == 'Windows WASAPI':
            assert not moved and g.anchor == 0 and g._p3_step is None
            assert live.lost == live.air_lost == 0 and live.estimated_lost == 863
        else:
            assert not moved and g.anchor == 0 and g._p3_step.samples == 863
            assert live.lost == 863 and live.air_lost == 0
            assert 'stream clock stepped' in onair._loss_seen(live, details=True)
        assert not ev.input_loss('already-consumed')
    finally:
        live.close()


@pytest.mark.parametrize('host', ['Core Audio', 'Windows WASAPI', None])
def test_other_host_apis_keep_the_existing_silence_rule(monkeypatch, host):
    live, now = live_for_host(monkeypatch, host)
    g = grid()
    try:
        callback(live, now, BLOCK, BLOCK / FS, 1)
        callback(live, now, 2 * BLOCK, (2 * BLOCK + 863) / FS,
                 1 + (863 + BLOCK) / FS)
        moved = onair._CycleEvidence(live, None, g, None).input_loss('wall-silence')
        if host == 'Windows WASAPI':
            assert not moved and g.anchor == 0
            assert live.lost == live.air_lost == 0 and live.estimated_lost == 863
        else:
            assert moved and g.anchor == -863
            assert live.lost == live.air_lost == 863
    finally:
        live.close()
