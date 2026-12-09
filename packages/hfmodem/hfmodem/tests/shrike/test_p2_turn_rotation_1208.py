# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Answer a PACTOR-2 changeover on our own raster, 600 ms past our last packet.

`w6ids-20261208T072542-p2-gateway-turn.wav` is two slices of the RX stream of
capture 072542070188Z-9bd87c4a: samples 2322000-2340000, the marker of W6IDS's
last long frame before our break-in, and 2532000-2550000, its first answer to
that break-in. Both instants are on the gateway's own raster.

`kc0tps-20261208T164753-p2-turn.wav` is capture 164753827363Z-c6fa9bc9 from
the end of TX22, our last ISS packet (slot 22), through three copies of the
gateway's empty CS3-headed changeover. On air our CS1s stood 591.8-595.5 ms
past our own raster, placed off each copy's reading, and none was taken.
"""
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p2rx, pactor2, spec

from .onair_support import _CallbackBench, _Rig
from .p3_arq_support import cs_event
from .test_p2_entry_replies_1207 import FS, SLOT_N, _collect_reply, _finish_breakin
from .test_p2_granted_retry import granted

FIXTURES = Path(__file__).with_name("fixtures")
SLOT, END, LAST = 22, 1_363_489, 1_545_000
PHASE = END - 39_794
HEAD = 1_369_358


def _pcm(name):
    with wave.open(str(FIXTURES / name), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


def test_w6ids_answers_a_changeover_turn_n_past_its_own_last_packet():
    pcm = _pcm("w6ids-20261208T072542-p2-gateway-turn.wav")
    frame, answer = pcm[:18_000], pcm[18_000:]
    (end, _, k, _, _, _), = p2rx.find_markers(frame, threshold=0.93)
    assert k == 8
    packet = 2_322_000 + round((end - p2rx.MARKER_PHASE_LAG_S) * FS)
    word, errors, at = p2rx.control_signal_at(answer, 5_800, swapped=True, reach=(600, 600))
    assert (word, errors) == (arq.CS_REQUEST, 0)
    turn = (2_532_000 + at - packet) % SLOT_N
    assert turn == pytest.approx(onair.P2_TURN_N, abs=round(.002 * FS))


def test_kc0tps_changeover_copies_are_answered_on_our_own_raster(tmp_path, monkeypatch):
    host, _ = granted()
    host.on_rx_event(cs_event(arq.CS_ACK, spec.Protocol.PACTOR2))
    host.arq.dxcall = "KC0TPS"
    host.arq.cfg.max_sl = 1
    grid = onair._MasterGrid(PHASE - 900 - SLOT * SLOT_N, SLOT_N, 0,
                             packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.align(SLOT, False)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040, tr_switch_s=.070)
    tx.attach(host)
    host.peer = tx
    monkeypatch.setattr(onair.session, "write_wav", lambda *args: None)
    monkeypatch.setattr(onair.wav, "write", lambda *args, **kwargs: None)
    tx.aim(grid, SLOT)
    host.arq.on_host_over()
    tx.send_p2_packet(1, b"", 0x5b)
    assert grid._p2_keyed_reply.emitted_end == END

    live = _CallbackBench(seconds=0, blk=128, lat_in=788, holdback=916)
    live.LAT = live._lat = 756
    live.tx_latency_n = 336
    live.audio = np.zeros(LAST + 2 * SLOT_N, np.float32)
    live.audio[END:LAST] = _pcm("kc0tps-20261208T164753-p2-turn.wav")
    live.limit = LAST
    live.pos, live.now = END, END + live.lat_in
    tx.live, tx.rig, tx.transmit = live, _Rig(), True
    emitted = []
    transmit = live.transmit

    def submit(pcm, **kwargs):
        emitted.append(pcm)
        return transmit(pcm, **kwargs)

    monkeypatch.setattr(live, "transmit", submit)
    rx = onair._SessionRx(host, tag="REPLAY")

    for copy in range(3):
        slot = SLOT + 1 + copy
        tx.aim(grid, slot)
        token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
        heard, at, audio, origin = onair._read_held_window(live, grid, tx, rx, slot, audio, origin)
        if copy == 0:
            assert heard == arq.CS_BREAKIN and at == pytest.approx(HEAD, abs=120)
        assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
        assert host.arq.role == arq.IRS and host.arq.rx_seq == 0
        keyed = grid._p2_keyed_reply
        assert keyed.phase == PHASE + (slot - SLOT) * SLOT_N + onair.P2_TURN_N
        assert .880 * FS < keyed.phase - HEAD - copy * SLOT_N < .910 * FS
        assert keyed.swapped == (copy % 2 == 0)
        pad = round(.042 * FS)
        at = keyed.phase - (keyed.emitted_end - emitted[-1].size) + pad
        assert p2rx.control_signal_at(np.pad(emitted[-1], pad), at, swapped=keyed.swapped,
                                      reach=(120, 120))[:2] == (arq.CS_ACK, 0)
        live.pos = keyed.emitted_end
        live.now = live.pos + live.lat_in


def _irs_grid():
    grid = onair._MasterGrid(0, SLOT_N, 0, packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.reverse(to_iss=False)
    assert grid._p2_own_reply and grid.anchor == onair.P2_TURN_N
    return grid


def _follow(grid, phases):
    for k, phase in enumerate(phases):
        grid.note_p2_packet(round(phase))
        grid.cycles += 1
        grid.apply_p1_clock(k + 1)


@pytest.mark.parametrize("ppm", [-94, -24, 24, 94])
def test_p2_irs_follows_a_drifting_peer_by_rate_alone(ppm):
    grid = _irs_grid()
    lead = round(.892 * FS)
    cycles = 240                               # five minutes
    phases = [k * SLOT_N * (1 + ppm / 1e6) + onair.P2_TURN_N - lead + 20 * (-1) ** k
              for k in range(1, cycles + 1)]
    phases[cycles // 2] += round(.040 * FS)    # one wild reading moves nothing
    _follow(grid, phases)
    drifted = cycles * SLOT_N * ppm / 1e6
    assert abs(drifted) > 3 * onair.P1_TX_DEADBAND_N
    # The deadband, three cycles of median lag at the bound, and the jitter.
    lag = onair.P1_TX_DEADBAND_N + 3 * SLOT_N * onair.P1_TX_MAX_PPM / 1e6 + 20
    assert abs(grid.anchor - onair.P2_TURN_N - drifted) <= lag
    assert grid._p2_reply_shift(cycles + 1) is None


def test_p2_irs_holds_its_raster_against_a_steady_peer():
    grid = _irs_grid()
    lead = round(.892 * FS)
    _follow(grid, [k * SLOT_N + onair.P2_TURN_N - lead + 40 * (-1) ** k for k in range(1, 61)])
    assert grid.anchor == onair.P2_TURN_N


def test_p2_iss_receive_reference_rotates_by_the_turn():
    grid = onair._MasterGrid(0, SLOT_N, 0, packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.sending, grid.d_ref_n = False, 10_000
    grid.reverse(to_iss=True)
    assert grid.d_ref_n == 10_000 + onair.P2_TURN_N == 38_800


def test_unanswered_break_in_keeps_the_own_raster():
    grid = _irs_grid()
    grid.reverse(to_iss=True)
    assert not grid._p2_own_reply
    grid.turn_accepted = False
    grid.reverse(to_iss=False)
    assert grid._p2_own_reply and grid.anchor == onair.P2_TURN_N


def test_leaving_pactor_2_clears_the_own_raster():
    grid = _irs_grid()
    host = SimpleNamespace(protocol=spec.Protocol.PACTOR1,
                           arq=SimpleNamespace(state=None, role=None))
    assert onair._grid_reversal(grid, host) is None
    assert not grid._p2_own_reply


def test_w6ids_packets_are_answered_opposite_their_arrangement(tmp_path, monkeypatch):
    """W6IDS 2026-12-08 17:38Z, capture 173858436420Z-c7d9d81c, from TX20's end
    (slot 19) through its `RMS` changeover and its first ` Trim` packet. On
    air, at +600, it took our CS1 to the copy, keyed opposite, at once, and
    one of 32 answers keyed in its packets' own arrangement."""
    slot, end = 19, 1_183_494
    phase = end - 39_795
    host, _ = granted()
    host.on_rx_event(cs_event(arq.CS_ACK, spec.Protocol.PACTOR2))
    host.arq.dxcall = "W6IDS"
    host.arq.cfg.max_sl = 1
    host.arq.cfg.long_cycle = False             # the arm flew --no-long-cycle
    grid = onair._MasterGrid(phase - 900 - slot * SLOT_N, SLOT_N, 0,
                             packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.align(slot, True)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040, tr_switch_s=.070)
    tx.attach(host)
    host.peer = tx
    monkeypatch.setattr(onair.session, "write_wav", lambda *args: None)
    monkeypatch.setattr(onair.wav, "write", lambda *args, **kwargs: None)
    tx.aim(grid, slot)
    host.arq.on_host_over()
    tx.send_p2_packet(1, b"", 0x5b)
    assert grid._p2_keyed_reply.emitted_end == end

    pcm = _pcm("w6ids-20261208T173858-p2-turn.wav")
    live = _CallbackBench(seconds=0, blk=128, lat_in=788, holdback=916)
    live.LAT = live._lat = 756
    live.tx_latency_n = 336
    live.audio = np.zeros(end + pcm.size + 2 * SLOT_N, np.float32)
    live.audio[end:end + pcm.size] = pcm
    live.limit = live.audio.size
    live.pos, live.now = end, end + live.lat_in
    tx.live, tx.rig, tx.transmit = live, _Rig(), True
    emitted = []
    transmit = live.transmit

    def submit(pcm, **kwargs):
        emitted.append(pcm)
        return transmit(pcm, **kwargs)

    monkeypatch.setattr(live, "transmit", submit)
    rx = onair._SessionRx(host, tag="REPLAY")
    delivered = []
    monkeypatch.setattr(host.arq, "_hand_up", delivered.append)

    slot += 1
    tx.aim(grid, slot)
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    heard, _, audio, origin = onair._read_held_window(live, grid, tx, rx, slot, audio, origin)
    assert heard == arq.CS_BREAKIN and rx.cs_log[-1].carrier_swapped
    assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
    keyed = grid._p2_keyed_reply
    assert keyed.phase == phase + SLOT_N + onair.P2_TURN_N and not keyed.swapped

    live.pos = keyed.emitted_end
    live.now = live.pos + live.lat_in
    slot += 1
    tx.aim(grid, slot)
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    onair._receive_p2_irs(live, grid, tx, rx, slot, audio, origin, round(tx.settle * FS),
                          onair._p2_irs_phase(grid, slot))
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert b"".join(delivered) == b"RMS Trim"
    keyed = grid._p2_keyed_reply
    assert keyed.phase == phase + 2 * SLOT_N + onair.P2_TURN_N
    assert keyed.swapped
    pad = round(.042 * FS)
    at = keyed.phase - (keyed.emitted_end - emitted[-1].size) + pad
    assert p2rx.control_signal_at(np.pad(emitted[-1], pad), at, swapped=True,
                                  reach=(120, 120))[:2] == (arq.CS_REQUEST, 0)


@pytest.mark.parametrize("first_iss", ["stock", "ours"])
def test_the_answer_keys_its_slot_on_the_first_p2_iss_grid(first_iss, tmp_path, monkeypatch):
    """HB9AK's SCS-to-SCS packet at 14.33 s with us as the IRS. On the stock
    ISS's grid our CS2 shares the packet's cycle, so its arrangement, as
    HB9AK's own IRS answered; on a grid we opened it goes out opposite."""
    from .recorded_pcm import recorded_pcm
    from .test_p2_cs_read_1122 import CYCLE, _frame_phase, _irs_grid
    from . import test_p2session

    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    host, _ = test_p2session._linked()
    host.arq.dxcall = "HB9AK"
    host.protocol = spec.Protocol.PACTOR2
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    host.peer = tx
    tx.attach(host)
    raster = _irs_grid()
    raster.anchor += phase + round(.950 * FS) - raster.boundary(1)
    if first_iss == "ours":
        raster.note_p2_grid(True)
    expected = CYCLE["swapped"] ^ (first_iss == "ours")
    raster.align(1, not expected)
    tx.aim(raster, 1)
    written = []
    monkeypatch.setattr(onair.session, "write_wav", lambda path, a: written.append(a.copy()))
    rx = onair._SessionRx(host, tag="TEST")

    onair._scan_frame(rx, audio[:FS], 0, p2_phase_reach=(phase - 480, phase + 480))

    assert rx.frame_seen and len(written) == 1
    raw = onair.levels.at_drive(pactor2.control_signal(CYCLE["word"], swapped=expected),
                                tx.drive)
    np.testing.assert_array_equal(written[0], onair._trim_silence(raw))
    assert raster._p2_grid_ours is (first_iss == "ours")
