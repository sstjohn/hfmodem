# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A called PACTOR-1 station's transmitter follows its caller's clock, and nothing else."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, pactor1, rxfront, spec
from hfmodem.tests.shrike.test_ackplace import noisy_answer
from hfmodem.tests.shrike.test_p1peer import read_word

FS = onair.FS
CYCLES = 480                         # ten minutes at 1.25 seconds per cycle
DEADBAND = 96                        # 2 ms, independently fixed
LAG = 3                              # slots from the median's reading to the aim it steers
HOME = 2                             # slots from the link's first packet to the median of five


def _step(grid):
    """The most one slot may move: twice 100 ppm of the cycle."""
    return math.ceil(grid.slot_n * 200 / 1e6)


def _bound(grid, ppm):
    return DEADBAND + (LAG + HOME) * grid.slot_n * abs(ppm) / 1e6 + 2


def _grid(*, sending=False, variant="Normal"):
    grid = onair._called_grid(
        FS, p1rx.Connect(variant, "W9SSJ", False), 0.04, offset_n=0)
    for slot in (1, 2):
        grid.update([FS + slot * grid.slot_n], linked=True)
    assert grid.corroborated
    if sending:
        grid.reverse(to_iss=True)
    return grid


def _receiver(grid, *, linked=True):
    host = SimpleNamespace(
        peer=SimpleNamespace(raster=grid), protocol=spec.Protocol.PACTOR1,
        arq=SimpleNamespace(state=onair.State.CONNECTED if linked else onair.State.CONNECTING))
    rx = onair._SessionRx.__new__(onair._SessionRx)
    rx.host, rx.p1_memory, rx._scan_origin = host, None, None
    return rx


def _read(rx, grid, audio, origin, *, slot, packet_relock=True):
    rx.host.peer.slot = slot
    grid.apply_p1_clock(slot)        # the next aim precedes decoding in the driver
    rx._scan_origin = origin
    got = rx._p1_packet(audio)
    bursts = onair._peer_bursts(audio, origin)
    grid.update([a for a, _ in bursts], audio, origin, linked=True,
                bursts=bursts if packet_relock else ())
    return got


def _wave(baud=100, *, slot=0, breakin=False, **kw):
    render = pactor1.breakin_signal if breakin else pactor1.packet_signal
    return render(b"crystal", baud, packet_count=slot % 4,
                  invert=bool(slot & 1), lead_s=0.1, tail_s=0.19, **kw)


def _decoded():
    audio = _wave()
    ev = rxfront.decode_expected_p1_packet(audio)
    assert ev is not None and ev.packet[3]
    return ev, audio


def _feed(grid, offsets, *, start=0, peer=None, tx=None):
    """Aim each slot, then hear its packet `offset` samples off the nominal comb."""
    ev, audio = _decoded()
    peer = grid.rx_due(0) if peer is None else peer
    moves = []
    for slot, offset in enumerate(offsets, start):
        before = grid.anchor
        if tx is None:
            grid.apply_p1_clock(slot)
        else:
            assert tx.aim(grid, slot) == tx.boundary == grid.boundary(slot)
        moves.append(grid.anchor - before)
        if offset is not None:
            grid.note_p1_packet(ev, audio, peer + slot * grid.slot_n + round(offset) - FS // 10,
                                slot=slot, linked=True)
    return moves


@pytest.mark.parametrize("variant", ["Normal", "Longpath"])
@pytest.mark.parametrize("ppm", [-100, -95, -50, -24, 24, 50, 95, 100])
def test_tracks_caller_drift_for_two_hours_on_either_cycle(tmp_path, variant, ppm):
    # 5800 cycles: past the 104 minutes where a count of elapsed cycles slipped,
    # and on the 1.4 s cycle, where 100 ppm is 6.72 samples and not six.
    grid = _grid(variant=variant)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    anchor, rate = grid.anchor, grid.slot_n * ppm / 1e6
    moves = _feed(grid, [slot * rate for slot in range(5800)], tx=tx)
    errors = np.cumsum(moves) - np.arange(5800) * rate
    assert max(abs(errors)) <= _bound(grid, ppm)
    assert max(map(abs, moves)) <= _step(grid)
    assert abs(grid.anchor - anchor - 5799 * rate) <= _bound(grid, ppm)


@pytest.mark.parametrize("ppm", [-1, -.1, .1, 1])
def test_drift_inside_the_deadband_moves_nothing(ppm):
    grid = _grid()
    moves = _feed(grid, [slot * grid.slot_n * ppm / 1e6 for slot in range(CYCLES)])
    assert not any(moves)


@pytest.mark.parametrize("baud", [100, 200])
@pytest.mark.parametrize("ppm", [-100, -50, 50, 100])
def test_tracks_drift_through_decoded_noisy_audio(baud, ppm):
    grid = _grid()
    rx = _receiver(grid)
    anchor, peer = grid.anchor, grid.rx_due(0)
    rng = np.random.default_rng(1202)
    packets = [_wave(baud, slot=k) for k in range(4)]
    errors = []
    for slot in range(CYCLES + 1):
        drift = round(slot * grid.slot_n * ppm / 1e6)
        origin = peer + slot * grid.slot_n + drift - FS // 10
        audio = packets[slot % 4] + rng.normal(0, .003, packets[0].size)
        before = grid.anchor
        assert _read(rx, grid, audio, origin, slot=slot) is not None
        errors.append(grid.anchor - anchor - drift)
        assert abs(grid.anchor - before) <= _step(grid)
    assert max(map(abs, errors)) <= _bound(grid, ppm) + 4
    for error in (min(errors), max(errors)):
        reply, read_at = noisy_answer(error / FS * 1000, rng, noise=.003)
        assert read_word(reply, read_at) == pactor1.CONTROL_SIGNALS[pactor1.CS_ACK_A]


@pytest.mark.parametrize("jitter", ["periodic", "one_two_sample_late"])
def test_bounded_packet_jitter_never_moves_tx(tmp_path, jitter):
    grid = _grid()
    rx = _receiver(grid)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    rx.host.peer = tx
    anchor, peer = grid.anchor, grid.rx_due(0)
    audio = _wave()
    for slot in range(CYCLES + 1):
        tx.aim(grid, slot)
        offset = 3 * (slot % 33) if jitter == "periodic" else 2 * (slot == 4)
        assert _read(rx, grid, audio, peer + slot * grid.slot_n + offset - FS // 10, slot=slot)
        assert grid.anchor == anchor
    tx.aim(grid, CYCLES + 1)
    assert grid.anchor == anchor


@pytest.mark.parametrize("relock", [False, True])
def test_ramps_broken_by_fades_do_not_accumulate(relock):
    # 4 ms of sawtooth, each tooth followed by ten lost packets. It is wider
    # than the deadband, so the first tooth may take up the excess, once.
    grid = _grid()
    rx = _receiver(grid)
    anchor, peer = grid.anchor, grid.rx_due(0)
    audio = _wave()
    slot, after = 0, []
    for _ in range(10):
        for k in range(65):
            assert _read(rx, grid, audio, peer + slot * grid.slot_n + 3 * k - FS // 10,
                         slot=slot, packet_relock=relock)
            slot += 1
        for _ in range(10):
            grid.apply_p1_clock(slot)
            grid.update([], linked=True)
            slot += 1
        after.append(grid.anchor - anchor)
    assert 0 <= after[0] <= 192 - DEADBAND
    assert set(after) == {after[0]}


def test_sawtooth_about_the_link_start_moves_nothing():
    grid = _grid()
    teeth = [0] * 5 + [3 * (k % 65) - 96 for k in range(650)]
    assert not any(_feed(grid, teeth))


@pytest.mark.parametrize("sending", [False, True])
def test_unvalidated_bursts_never_move_tx(sending):
    grid = _grid(sending=sending)
    rx = _receiver(grid)
    peer = grid.rx_due(0)
    for slot in range(12):
        assert _read(rx, grid, _wave(breakin=sending),
                     peer + slot * grid.slot_n - FS // 10, slot=slot) is not None
    anchor = grid.anchor
    rng = np.random.default_rng(1202)
    for slot in range(12, CYCLES + 12):
        # A tone pair 19 ms past the CURRENT receive prediction, so the walk
        # stays inside the tracking band however far the receive window follows.
        audio = rng.normal(0, .001, grid.slot_n).astype(np.float32)
        t = np.arange(round(.15 * FS)) / FS
        tone = .15 * np.sin(2 * np.pi * 1400 * t)
        if slot % 2:
            tone += .15 * np.sin(2 * np.pi * 1600 * t)
        audio[FS // 10:FS // 10 + t.size] += tone
        bursts = onair._peer_bursts(audio, 0)
        assert len(bursts) == 1
        origin = grid.rx_due(slot) + round(.019 * FS) - bursts[0][0]
        assert 0 < grid._err(origin + bursts[0][0]) < onair.MAX_PULL_S * FS
        assert _read(rx, grid, audio, origin, slot=slot) is None
        assert grid.anchor == anchor
    for _ in range(grid.MAX_MISSES):
        grid.update([], linked=True)
        assert grid.anchor == anchor


def test_bare_onsets_walking_with_the_prediction_never_move_tx():
    grid = _grid()
    _feed(grid, [0] * 12)
    anchor = grid.anchor
    for slot in range(12, CYCLES + 12):
        grid.apply_p1_clock(slot)
        grid.update([grid.rx_due(slot) + round(.019 * FS)], linked=True)
        assert grid.anchor == anchor


@pytest.mark.parametrize("late_s", [-.019, .019])
@pytest.mark.parametrize("ppm", [0, 100])
def test_outlying_valid_packets_add_no_movement(late_s, ppm):
    # One, then two together: the median of five stands through both. On a
    # still clock nothing moves. On one being followed from the band's edge an
    # outlier hides a reading, so the tracker is at most that reading's cycle
    # of drift behind or ahead; the one among the first five does that to
    # where the link is taken to have started.
    rate = _grid().slot_n * ppm / 1e6
    late = round(late_s * FS)
    clean = np.cumsum(_feed(_grid(), [slot * rate for slot in range(200)]))
    moved = np.cumsum(_feed(_grid(), [slot * rate + late * (slot in (4, 90, 150, 151))
                                      for slot in range(200)]))
    assert max(abs(moved - clean)) <= 2 * math.ceil(rate)
    assert abs(moved[-1] - clean[-1]) <= math.ceil(rate)


def test_one_late_packet_among_decoded_jitter_is_rejected():
    grid = _grid()
    rx = _receiver(grid)
    anchor, peer = grid.anchor, grid.rx_due(0)
    for slot in range(120):
        jitter = 0 if slot < 20 else round(.0015 * FS) * (-1 if slot % 2 else 1)
        if slot == 60:
            jitter = round(.019 * FS)
        assert _read(rx, grid, _wave(slot=slot),
                     peer + slot * grid.slot_n + jitter - FS // 10, slot=slot) is not None
        assert grid.anchor == anchor


@pytest.mark.parametrize("walk", ["prediction+19ms", "1ms_per_cycle"])
def test_a_valid_packet_walk_faster_than_any_crystal_is_rate_bounded(walk):
    grid = _grid()
    rx = _receiver(grid)
    peer = grid.rx_due(0)
    audio = _wave()
    for slot in range(12):
        assert _read(rx, grid, audio, peer + slot * grid.slot_n - FS // 10, slot=slot) is not None
    for slot in range(12, 132):
        at = (grid.rx_due(slot) + round(.019 * FS) if walk == "prediction+19ms"
              else peer + slot * grid.slot_n + (slot - 11) * round(.001 * FS))
        before = grid.anchor
        # The packet re-lock owns phase steps; this isolates the clock tracker.
        assert _read(rx, grid, audio, at - FS // 10, slot=slot, packet_relock=False) is not None
        assert abs(grid.anchor - before) <= _step(grid)


@pytest.mark.parametrize("change", ["100_to_200", "200_to_100", "data_type"])
def test_stationary_waveform_change_does_not_move_anchor(change):
    grid = _grid()
    rx = _receiver(grid)
    anchor, peer = grid.anchor, grid.rx_due(0)
    for slot in range(120):
        changed = slot >= 60
        baud = 200 if ((changed and change == "100_to_200")
                       or (not changed and change == "200_to_100")) else 100
        wave = _wave(baud, data_type=spec.DataType.HUFFMAN if changed and change == "data_type"
                     else spec.DataType.ASCII_8BIT)
        assert _read(rx, grid, wave, peer + slot * grid.slot_n - FS // 10, slot=slot) is not None
        assert grid.anchor == anchor


def test_decode_cannot_move_an_aimed_ack(tmp_path, monkeypatch):
    grid = _grid()
    rx = _receiver(grid)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    rx.host.peer = tx
    anchor, peer = grid.anchor, grid.rx_due(0)
    emitted = []

    def emit(audio, what, **kwargs):
        emitted.append(tx.boundary)
        assert tx.boundary == grid.boundary(tx.slot)

    monkeypatch.setattr(tx, "_tx", emit)
    for slot in range(120):
        before_aim, rx_due = grid.anchor, grid.rx_due(slot)
        aimed = tx.aim(grid, slot)
        assert abs(grid.anchor - before_aim) <= _step(grid)
        assert grid.rx_due(slot) == rx_due  # a TX trim must not also pull RX
        before = grid.anchor
        assert _read(rx, grid, _wave(), peer + slot * 60003 - FS // 10, slot=slot)
        assert grid.anchor == before, "decode moved an already aimed slot"
        assert tx.aim(grid, slot) == aimed, "re-aim spent evidence in the same slot"
        tx.send_p1_cs(pactor1.CS_ACK_A)
        assert emitted[-1] == aimed == grid.boundary(slot)
    assert grid.anchor > anchor
    assert abs(grid.anchor - anchor - 119 * 3) <= _bound(grid, 50)


@pytest.mark.parametrize("gate", ["caller", "unlinked", "sending", "p2", "p3", "no_crc",
                                  "combined"])
def test_only_linked_callee_single_copy_p1_packets_feed_tx(gate):
    grid = _grid(sending=gate == "sending")
    ev, audio = _decoded()
    if gate == "caller":
        grid.called, grid.answer_n = False, None
    if gate in ("p2", "p3"):
        grid.protocol = spec.Protocol.PACTOR2 if gate == "p2" else spec.Protocol.PACTOR3
    if gate == "no_crc":
        ev = replace(ev, packet=(*ev.packet[:3], False))
    if gate == "combined":
        ev = replace(ev, start=None)
    anchor, peer = grid.anchor, grid.rx_due(0)
    for slot in range(120):
        grid.apply_p1_clock(slot)
        grid.note_p1_packet(ev, audio, peer + slot * (grid.slot_n + 3) - FS // 10,
                            slot=slot, linked=gate != "unlinked")
        grid.update([peer + slot * grid.slot_n + 48], linked=True)
    assert grid.anchor == anchor


def test_overlapping_reads_of_one_packet_count_once():
    grid = _grid()
    ev, audio = _decoded()
    peer = grid.rx_due(0)
    for slot in range(8):
        grid.apply_p1_clock(slot)
        for _ in range(5 if slot == 7 else 1):
            grid.note_p1_packet(ev, audio, peer + slot * grid.slot_n - FS // 10
                                + (912 if slot == 7 else 0), slot=slot, linked=True)
    assert not any(_feed(grid, [0] * 40, start=8, peer=peer))


def test_a_fade_holds_tx_and_its_drift_is_made_up_at_a_bounded_rate():
    grid = _grid()
    rate = 6
    live = [slot * rate for slot in range(80)]
    faded = [None] * 40
    back = [slot * rate for slot in range(120, 220)]
    moves = _feed(grid, live + faded + back)
    # The reading of slot 79 steers the aim of slot 80, and then nothing does.
    assert not any(moves[81:121])
    assert max(map(abs, moves)) <= _step(grid)
    assert abs(sum(moves) - 219 * rate) <= _bound(grid, 100)


def test_the_tracker_holds_through_our_own_sending_stint():
    grid = _grid()
    _feed(grid, [3 * slot for slot in range(80)])
    grid.apply_p1_clock(80)
    grid.reverse(to_iss=True)
    anchor = grid.anchor
    assert not any(_feed(grid, [3 * slot for slot in range(81, 140)], start=81))
    assert grid.anchor == anchor


def test_the_packet_relock_places_the_grid_and_the_tracker_starts_again():
    grid = _grid()
    rx = _receiver(grid)
    anchor, peer = grid.anchor, grid.rx_due(0)
    late = round(.06 * FS)
    for slot in range(12):
        assert _read(rx, grid, _wave(slot=slot), peer + slot * grid.slot_n - FS // 10, slot=slot)
    assert grid.anchor == anchor
    for slot in range(12, 60):
        assert _read(rx, grid, _wave(slot=slot),
                     peer + slot * grid.slot_n + late - FS // 10, slot=slot)
        if slot == 16:
            # Placed off the envelope, which is not where the first bit is: what
            # the tracker then holds is wherever this put the caller's packets.
            placed = grid.anchor
            assert abs(placed - anchor - late) <= round(.015 * FS)
        if slot > 16:
            assert grid.anchor == placed


@pytest.mark.parametrize("baud", [100, 200])
@pytest.mark.parametrize("breakin", [False, True])
@pytest.mark.parametrize("invert", [False, True])
def test_packet_clock_references_first_bit_with_different_crops_and_keying(baud, breakin, invert):
    render = pactor1.breakin_signal if breakin else pactor1.packet_signal
    wave = render(b"aBc123", baud, invert=invert, phase0=.37, lead_s=0, tail_s=0)
    for pad in (1501, 4807):
        # A preceding steady tone and an extended carrier tail must not become
        # the timing origin. They do not carry the CRC-qualified bit sequence.
        lead = .11 * np.sin(2 * np.pi * 1400 * np.arange(481) / FS)
        audio = np.concatenate((np.zeros(pad - lead.size), lead, wave, lead, np.zeros(2000)))
        ev = rxfront.decode_expected_p1_packet(audio)
        assert ev is not None and ev.packet[3] and ev.baud == baud
        assert abs(p1rx.packet_clock_start(audio, ev.start, baud) - pad) <= 1


def test_the_ack_guard_holds_a_decoded_packet_not_its_late_onset():
    """hfinterop speed-down-odd-hf (e98419b5a): hf's 100 Bd packets ended 13.4 ms
    before the answer the follower placed behind them, and the energy onset put
    each packet 17 ms later than its own bit clock. Held clear of the onset, the
    answer was refused three times in every four cycles, hf's retries ran out
    and the link was lost. A CRC-valid packet places its own air."""
    grid = _grid()
    ev, audio = _decoded()
    origin = 7 * grid.slot_n
    start = origin + round(p1rx.packet_clock_start(audio, ev.start, ev.baud))
    carrier = start + round(spec.P1_PACKET_S * FS) + 642
    grid.peer_onset = start + 834
    assert grid.key_refusal(carrier, round(spec.P1_CS_S * FS)) is not None
    grid.note_p1_packet(ev, audio, origin, slot=7, linked=True)
    assert grid.key_refusal(carrier, round(spec.P1_CS_S * FS)) is None
    assert grid.key_refusal(start + 10, round(spec.P1_CS_S * FS)) is not None
