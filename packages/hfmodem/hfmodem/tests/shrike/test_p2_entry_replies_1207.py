# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Replay the immediate replies from the 2026-12-07 native P2 entries.

The WAVs concatenate mono PCM slices of the capture streams beginning at
each logged TX audio end and ending 57,036 samples after modeled TX phase.
W6IDS is capture 183740683430Z-9f9b5bf9 (TX19–22). KC0TPS is capture
185147305604Z-c2caa21c (TX14–15). Each row gives the keyed slot, modeled
phase, logged audio end, rendered carrier swap, and recorded reply time in
stream samples. The clipped reader can align a few milliseconds early.
The 20:13Z excerpt starts at TX8's audio end in capture
201354966270Z-63c79a32 and includes the first retransmitted CS3.
"""
from pathlib import Path
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p2rx, pactor2, spec

from .onair_support import _CallbackBench, _Rig
from .test_p2_granted_retry import granted
from .test_p3_offer import cs_event


FS = onair.FS
SLOT_N = 60_000
RECORDINGS = {
    "w6ids": (
        2,
        [(18, 1083695, 1123482, False, 1129056),
         (19, 1143695, 1183483, True, 1189056),
         (20, 1203695, 1243482, False, 1249104),
         (21, 1263695, 1303483, True, 1309056)],
    ),
    "kc0tps": (
        0,
        [(13, 783694, 823482, True, 829488),
         (14, 843694, 883481, False, 889488)],
    ),
}


def _recording(station, row):
    word, rows = RECORDINGS[station]
    slot, phase, emitted, swapped, reply = rows[row]
    ready = phase + 57_036
    path = Path(__file__).with_name("fixtures") / f"{station}-20261207-p2-entry-replies.wav"
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        assert wav.getnframes() == sum(p + 57_036 - end for _, p, end, _, _ in rows)
        wav.setpos(sum(p + 57_036 - end for _, p, end, _, _ in rows[:row]))
        clip = np.frombuffer(wav.readframes(ready - emitted), "<i2").astype(np.float32)
    clip /= 32768
    return clip, slot, phase, emitted, swapped, reply, ready, word


@pytest.fixture(params=[
    (station, row) for station, (_, rows) in RECORDINGS.items() for row in range(len(rows))
], ids=lambda case: f"{case[0]}-{case[1] + 1}")
def recorded_reply(request, tmp_path, monkeypatch):
    station, row = request.param
    clip, slot, phase, emitted, swapped, reply, ready, word = _recording(station, row)
    host, _ = granted()
    host.arq.dxcall = station.upper()
    grid = onair._MasterGrid(phase - 900 - slot * SLOT_N, SLOT_N, 0,
                             packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.align(slot, swapped)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040,
                       tr_switch_s=.070)
    tx.attach(host)
    host.peer = tx
    monkeypatch.setattr(onair.session, "write_wav", lambda *args: None)
    tx.aim(grid, slot)
    assert tx.invert == swapped
    tx.send_p2_packet(1, b"", 0x1a)
    assert grid._p2_keyed_reply[:4] == (slot, phase, emitted, SLOT_N)

    live = _CallbackBench(seconds=0, blk=128, lat_in=788, holdback=916)
    live.LAT = live._lat = 756
    live.tx_latency_n = 336
    live.audio = np.pad(clip, (emitted, 0))
    live.limit = grid.boundary(slot + 2)
    live.pos, live.now = emitted, emitted + live.lat_in
    tx.live = live
    tx.aim(grid, slot + 1)
    assert tx.invert != swapped
    rx = onair._SessionRx(host, tag="REPLAY")
    return live, grid, tx, rx, slot + 1, ready, word, reply


def _collect_reply(live, grid, tx, rx, slot, evidence=None):
    host = rx.host
    token = host.arq.begin_receive_opportunity()
    host.arq._receive_opportunity.capture_lost = onair._capture_air_lost(live)
    rx.new_cycle()
    if evidence is not None:
        tx.aim(grid, slot)
        evidence.input_loss("hold")
        tx.aim(grid, slot)
    deadline = tx.key_instant(grid, slot) - onair._prekey_lead(live, round(tx.settle * FS))
    window, origin, _ = onair._collect(live, rx, np.zeros(0), live.pos, deadline)
    return token, window, origin, deadline


def test_native_entry_reads_the_recorded_reply_before_key(recorded_reply, capsys):
    live, grid, tx, rx, slot, _, word, reply = recorded_reply
    own = grid.boundary(slot)
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    captured_end = origin + window.size
    assert rx.host.arq._inflight.seq == 2
    heard, at, window, origin = onair._read_held_window(
        live, grid, tx, rx, slot, window, origin)

    assert heard == word
    assert at == pytest.approx(reply, abs=round(.006 * FS))
    assert rx.cs_log[-1].protocol == spec.Protocol.PACTOR2
    assert "0 bit errors" in rx.cs_log[-1].text
    assert rx.host.protocol == spec.Protocol.PACTOR2
    assert not rx.host.arq.upgrade_unanswered
    if word == 2:
        assert rx.host.arq.role == arq.IRS
        onair._receive_changeover(
            live, grid, tx, rx.host, rx, slot, window, origin,
            np.zeros(0), origin, round(tx.settle * FS),
            reserve_s=onair.PREKEY_RESERVE_S)
        assert tx.boundary == own + onair.P2_TURN_N
        assert tx.invert != rx.cs_log[-1].carrier_swapped
    else:
        assert rx.host.arq.role == arq.ISS
    rx.host.tick()
    rx.host.arq.finish_receive_opportunity(token)
    assert tx.slots_used == [slot - 1, slot]
    if word == 2:
        assert "P2 CS2 REQ" in capsys.readouterr().out
    else:
        assert rx.host.arq._inflight.seq == 3
    assert not tx.listening
    assert origin + window.size == captured_end


def _finish_breakin(live, grid, tx, rx, slot, window, origin, token):
    settle = round(tx.settle * FS)
    onair._align_shift(grid, rx, tx, slot, rx.cs_at)
    window = onair._receive_changeover(
        live, grid, tx, rx.host, rx, slot, window, origin, np.zeros(0), origin,
        settle, reserve_s=onair.PREKEY_RESERVE_S)
    placed, _, _, _ = onair._regrid(live, grid, tx, rx.host, rx, slot, window,
                                    origin, settle)
    rx.host.tick()
    rx.host.arq.finish_receive_opportunity(token)
    return placed


def _callback_geometry(live, block):
    live._blk = block
    if block == 512:
        live.holdback = 1300
        live.LAT = live._lat = 1268


@pytest.mark.parametrize("block", [128, 512])
def test_w6ids_201354_breakin_keys_the_missing_slot(tmp_path, monkeypatch, block, capsys):
    origin, next_cs3 = 463489, 529020
    path = Path(__file__).with_name("fixtures") / "w6ids-20261207T201354-p2-breakin.wav"
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
    repeat = p2rx.control_signal_at(pcm, next_cs3 - origin, swapped=False, reach=(480, 480))
    assert repeat[:2] == (arq.CS_BREAKIN, 0)
    assert origin + repeat[2] == pytest.approx(next_cs3, abs=60)

    host, _ = granted()
    host.on_rx_event(cs_event(arq.CS_ACK, spec.Protocol.PACTOR2))
    host.arq.dxcall = "W6IDS"
    slot, phase = 8, 423694
    grid = onair._MasterGrid(phase - 900 - (slot - 1) * SLOT_N, SLOT_N, 0,
                             packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.align(slot - 1, True)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040,
                       tr_switch_s=.070)
    tx.attach(host)
    host.peer = tx
    monkeypatch.setattr(onair.session, "write_wav", lambda *args: None)
    tx.aim(grid, slot - 1)
    tx.send_p2_packet(1, b"", 0x5b)
    assert grid._p2_keyed_reply == (slot - 1, phase, origin, SLOT_N, True)

    live = _CallbackBench(seconds=0, blk=128, lat_in=788, holdback=916)
    live.LAT = live._lat = 756
    live.tx_latency_n = 336
    _callback_geometry(live, block)
    live.audio = np.pad(pcm, (origin, 0))
    live.limit = grid.boundary(slot + 3)
    live.pos, live.now = origin, origin + live.lat_in
    tx.live = live
    tx.aim(grid, slot)
    rx = onair._SessionRx(host, tag="REPLAY")

    token, window, start, _ = _collect_reply(live, grid, tx, rx, slot)
    heard, at, window, start = onair._read_held_window(live, grid, tx, rx, slot, window, start)
    assert heard == arq.CS_BREAKIN and at == pytest.approx(468949, abs=120)
    assert "0 bit errors" in rx.cs_log[-1].text
    assert _finish_breakin(live, grid, tx, rx, slot, window, start, token) == slot
    assert host.arq.role == arq.IRS and host.arq.state == arq.State.CONNECTED
    assert tx.slots_used == [7, 8]
    assert grid.boundary(slot) == phase - 900 + SLOT_N + onair.P2_TURN_N
    assert not tx.invert
    assert host.arq.rx_seq == 0
    assert "P2 CS1 ACK" in capsys.readouterr().out

    live.pos = tx.boundary + round(tx.last_dur * FS)
    live.now = live.pos + live.lat_in
    slot += 1
    tx.aim(grid, slot)
    token, window, start, _ = _collect_reply(live, grid, tx, rx, slot)
    onair._scan_frame(rx, window, start)
    placed, _, _, _ = onair._regrid(live, grid, tx, host, rx, slot, window, start,
                                    round(tx.settle * FS))
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert not rx.frame_seen
    assert host.arq.role == arq.IRS and host.arq.state == arq.State.CONNECTED
    assert placed == slot and tx.slots_used == [7, 8, 9]
    assert "P2 CS1 ACK" in capsys.readouterr().out


@pytest.fixture
def w6ids_203502():
    path = Path(__file__).with_name("fixtures") / "w6ids-20261207T203502-p2-turn.wav"
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        turn = wav.readframes(1352500 - 1123490)
        requests = wav.readframes(2071000 - 1814760)
        assert not wav.readframes(1)
    return (np.frombuffer(x, "<i2").astype(np.float32) / 32768
            for x in (turn, requests))


@pytest.mark.parametrize("recorded_reply", [("w6ids", 0)], indirect=True)
@pytest.mark.parametrize("block", [128, 512])
def test_w6ids_203502_acknowledges_the_recorded_breakin(
        recorded_reply, w6ids_203502, block, monkeypatch):
    live, grid, tx, rx, slot, *_ = recorded_reply
    turn, _ = w6ids_203502
    _callback_geometry(live, block)
    live.audio = np.pad(turn, (1123490, 0))
    live.limit = grid.boundary(slot + 6)
    grid.peer_onset = 1072723
    emitted = []
    monkeypatch.setattr(onair.session, "write_wav", lambda _, pcm: emitted.append(pcm))
    host = rx.host
    delivered = []
    monkeypatch.setattr(host.arq, "_hand_up", delivered.append)
    for copy in range(4):
        tx.aim(grid, slot)
        token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
        heard, at, audio, origin = onair._read_held_window(
            live, grid, tx, rx, slot, audio, origin)
        if copy == 0:
            assert heard == arq.CS_BREAKIN
            assert at == pytest.approx(1129000, abs=120)
        assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
        phase = grid._p2_keyed_reply.phase
        assert phase == RECORDINGS["w6ids"][1][0][1] + (copy + 1) * SLOT_N + onair.P2_TURN_N
        assert grid._p2_keyed_reply.swapped == (copy % 2 == 0)
        assert p2rx.control_signal_at(
            np.pad(emitted[-1], (2000, 2000)), phase - tx.boundary + 2000,
            swapped=copy % 2 == 0)[:2] == (arq.CS_ACK, 0)
        assert host.arq.rx_seq == 0
        assert host.arq.role == arq.IRS and host.arq.state == arq.State.CONNECTED
        assert tx.slots_used == list(range(18, slot + 1))
        live.pos = grid._p2_keyed_reply.emitted_end
        live.now = live.pos + live.lat_in
        slot += 1
    assert b"".join(delivered) == b"RMS"


@pytest.mark.parametrize("recorded_reply", [("w6ids", 0)], indirect=True)
def test_w6ids_203502_repeats_the_turn_field_until_confirmed(
        recorded_reply, w6ids_203502, monkeypatch):
    live, grid, tx, rx, slot, *_ = recorded_reply
    turn, requests = w6ids_203502
    host = rx.host
    live.audio = np.pad(turn, (1123490, 0))
    grid.peer_onset = 1072723
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    heard, _, audio, origin = onair._read_held_window(live, grid, tx, rx, slot, audio, origin)
    assert heard == arq.CS_BREAKIN
    assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
    assert host.arq.role == arq.IRS and host.arq.rx_seq == 0
    live.limit = grid.boundary(slot + 11)
    # 20:35Z broke in on an odd slot, the arrangement its recorded REQs answer.
    slot += 1
    live.pos = grid._p2_keyed_reply.emitted_end
    live.now = live.pos + live.lat_in
    tx.aim(grid, slot)
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
    assert host.arq.role == arq.IRS and host.arq.rx_seq == 0
    slot += 1
    host.arq.on_host_data(b"HELLO")
    host.arq.on_host_breakin()
    live.pos = grid._p2_keyed_reply.emitted_end
    live.now = live.pos + live.lat_in
    tx.aim(grid, slot)
    emitted = []
    monkeypatch.setattr(onair.session, "write_wav", lambda _, pcm: emitted.append(pcm))
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
    onair._grid_reversal(grid, host)
    opening = host.arq._inflight
    assert opening.breakin and opening.seq == 0 and opening.payload == b"HEL"
    initial_swap = grid._p2_keyed_reply.swapped

    for cycle in range(6):
        keyed = grid._p2_keyed_reply
        assert keyed.swapped == (initial_swap ^ bool(cycle % 2))
        turn_pcm = np.pad(emitted[-1], (2000, 2000))
        at = 2000 + keyed.phase - tx.boundary
        assert p2rx.control_signal_at(turn_pcm, at, swapped=keyed.swapped)[:2] == (
            arq.CS_BREAKIN, 0)
        field = p2rx.changeover_body(turn_pcm, at, bin_pair=12, swapped=keyed.swapped)
        assert field == pactor2.changeover_field(b"HEL", 0)

        if cycle < 5:
            offset = cycle * SLOT_N
            clip = requests[offset:offset + 15000]
            recorded_swap = cycle % 2 == 0
            word = p2rx.control_signal_at(clip, 3000, swapped=recorded_swap,
                                          reach=(400, 400))
            assert word[:2] == (arq.CS_REQUEST, 0)
            assert keyed.swapped == recorded_swap
            origin = keyed.nominal + round(.063 * FS) - word[2]
        else:
            clip = pactor2.control_signal(arq.CS_ACK, swapped=keyed.swapped)
            origin = keyed.nominal + round(.063 * FS) - pactor2.pulse_lead()
        live.audio = np.pad(clip, (origin, 0))
        live.pos = keyed.emitted_end
        live.now = live.pos + live.lat_in
        slot += 1
        tx.aim(grid, slot)
        token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
        heard, *_ = onair._read_held_window(live, grid, tx, rx, slot, audio, origin)
        assert heard == (arq.CS_REQUEST if cycle < 5 else arq.CS_ACK)
        host.tick()
        host.arq.finish_receive_opportunity(token)
        assert tx.slots_used == list(range(18, slot + 1))
        if cycle < 5:
            assert host.arq._inflight is opening
            assert host.arq.tx_acked_bytes == 7
    assert host.arq.state == arq.State.CONNECTED and host.arq.role == arq.ISS
    assert host.arq.tx_acked_bytes == 10
    assert host.arq._inflight.seq == 1 and host.arq._inflight.payload == b"LO"


@pytest.mark.parametrize("recorded_reply", [("w6ids", 0), ("kc0tps", 0)], indirect=True)
def test_clipped_cold_reply_finishes_before_dispatch(recorded_reply, capsys):
    live, grid, tx, rx, slot, _, word, reply = recorded_reply
    _callback_geometry(live, 512)
    live.limit = grid.boundary(slot + 3)
    keyed = grid._p2_keyed_reply
    if word == arq.CS_BREAKIN:
        slip = keyed.nominal + round(.070 * FS) - reply
        live.audio = np.pad(live.audio, (slip, 0))
        reply += slip
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    assert rx.control_signal_in(window, origin, grid)[0] is None
    first_end = live.pos
    heard, at, window, origin = onair._read_held_window(live, grid, tx, rx, slot, window, origin)
    assert heard == word and at == pytest.approx(reply, abs=120)
    assert live.pos > first_end
    if word == arq.CS_BREAKIN:
        assert _finish_breakin(live, grid, tx, rx, slot, window, origin, token) == slot
        assert tx.slots_used == [slot - 1, slot]
        assert "P2 CS2 REQ" in capsys.readouterr().out
    else:
        placed, _, _, _ = onair._regrid(live, grid, tx, rx.host, rx, slot, window,
                                        origin, round(tx.settle * FS))
        rx.host.tick()
        rx.host.arq.finish_receive_opportunity(token)
        assert rx.host.arq._inflight.seq == 3
        assert placed == slot and tx.slots_used == [slot - 1, slot]


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("complete", [False, True], ids=["short-source", "silence"])
def test_cold_continuation_distinguishes_truncation_from_silence(
        recorded_reply, complete, monkeypatch):
    live, grid, tx, rx, slot, _, _, _ = recorded_reply
    _callback_geometry(live, 512)
    if complete:
        live.audio.fill(0)
    else:
        monkeypatch.setattr(live, "take_until", lambda end: np.zeros(0, np.float32))
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    heard, _, window, origin = onair._read_held_window(live, grid, tx, rx, slot, window, origin)
    assert heard is None
    placed, _, _, _ = onair._regrid(live, grid, tx, rx.host, rx, slot, window,
                                    origin, round(tx.settle * FS))
    rx.host.tick()
    rx.host.arq.finish_receive_opportunity(token)
    assert placed == slot and tx.slots_used == [slot - 1, slot]
    assert rx.host.arq._unanswered_upgrade == int(complete)
    assert rx.host.arq._entry_truncated_windows == int(not complete)


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("replay_tx15", [True, False], ids=["recorded-repeat", "counter-3-ack"])
@pytest.mark.parametrize("erase_reply", [False, True], ids=["continuous", "one-erasure"])
def test_native_short_replies_keep_the_learned_delay(recorded_reply, replay_tx15, erase_reply):
    live, grid, tx, rx, slot, _, _, first_reply = recorded_reply
    host = rx.host
    host.arq.on_host_data(b"HELLO")
    first_slot = slot
    delay = first_reply - grid._p2_keyed_reply.nominal
    replies = [(0, 3)]
    if replay_tx15:
        replies.append((0, 3))
    if erase_reply:
        replies.append((None, 3))
    replies.extend([(1, 0), (0, 1), (1, 2)])
    for cycle, (word, next_counter) in enumerate(replies):
        keyed = grid._p2_keyed_reply
        at = keyed.nominal + delay
        if cycle:
            tx.aim(grid, slot)
            live.limit = grid.boundary(slot + 1)
            live.pos = keyed.emitted_end
            live.now = live.pos + live.lat_in
            if replay_tx15 and cycle == 1:
                clip, _, _, origin, swapped, recorded_at, _, _ = _recording("kc0tps", 1)
                assert (swapped, recorded_at) == (keyed.swapped, at)
            else:
                clip = (np.zeros(0) if word is None else
                        pactor2.control_signal(word, swapped=keyed.swapped))
                origin = at - pactor2.pulse_lead()
            live.audio = np.pad(clip, (origin, 0))
        token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot)
        if cycle == 1:
            assert origin == 883488
            assert origin + window.size == 899712
        heard, read, _, _ = onair._read_held_window(live, grid, tx, rx, slot, window, origin)
        assert heard == word
        if word is not None:
            assert read == pytest.approx(at, abs=round(.006 * FS))
            assert "0 bit errors" in rx.cs_log[-1].text
            assert rx._p2_answer_excess is not None
            assert rx._p2_answer_excess[0] == SLOT_N
            assert rx._p2_answer_excess[1] == pytest.approx(delay, abs=round(.006 * FS))
        host.tick()
        host.arq.finish_receive_opportunity(token)
        assert host.protocol == spec.Protocol.PACTOR2
        assert host.arq._inflight.seq == next_counter
        assert tx.slots_used == list(range(first_slot - 1, slot + 1))
        if next_counter == 3:
            assert host.arq._inflight.payload == b"HELLO"
            assert host.arq.tx_acked_bytes == 7
        else:
            assert host.arq.tx_acked_bytes == 12
        slot += 1


@pytest.mark.parametrize("recorded_reply", [("w6ids", 0)], indirect=True)
@pytest.mark.parametrize(("now", "body"), [(1141795, False), (1165000, False), (1168148, True)],
                         ids=["iss-deadline", "irs-listen-floor", "queued-body"])
def test_queued_cs3_can_rotate_an_iss_slot_past_its_key_deadline(
        recorded_reply, w6ids_203502, now, body, capsys):
    live, grid, tx, rx, slot, *_ = recorded_reply
    _callback_geometry(live, 512)
    if body:
        turn, _ = w6ids_203502
        live.audio = np.pad(turn, (1123490, 0))
    live.now = now
    live.limit += SLOT_N
    host = rx.host
    token = host.arq.begin_receive_opportunity()
    rx.new_cycle()
    settle = round(tx.settle * FS)
    assert live.clamp_late(grid.boundary(slot) - settle)
    first_irs_slot = slot
    slot, audio, origin = onair._hold_slot_search(live, grid, tx, rx, slot, settle)
    tx.aim(grid, slot)
    key = tx.key_instant(grid, slot)
    want = key - settle - live.holdback - round(onair.PREKEY_RESERVE_S * FS) - live.pos
    fresh = onair._listen_until_answer(live, want, host, rx, 0)
    audio, origin, _ = onair._held(rx, audio, origin, fresh, live.pos, 0)
    deadline = key - onair._prekey_lead(live, settle)
    audio, origin, _ = onair._collect(live, rx, audio, origin, deadline)
    _, _, audio, origin = onair._read_held_window(live, grid, tx, rx, slot, audio, origin)
    assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == first_irs_slot
    assert host.arq.role == arq.IRS and host.arq.state == arq.State.CONNECTED
    assert rx.cs_at == pytest.approx(1129062, abs=120)
    assert "0 bit errors" in rx.cs_log[-1].text
    assert tx.slots_used == [first_irs_slot - 1, first_irs_slot]
    assert rx.frame_seen == body
    assert ("P2 CS1 ACK" if body else "P2 CS2 REQ") in capsys.readouterr().out


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("split_loss", [False, True], ids=["single-gap", "successive-gaps"])
def test_capture_gap_crossing_tx_phase_cannot_promote_a_later_reply(
        recorded_reply, tmp_path, split_loss):
    live, grid, tx, rx, slot, *_ = recorded_reply
    lost = 2 * SLOT_N
    physical = np.pad(live.audio, (lost, 0))
    if split_loss:
        first_gap, first_loss, second_gap = 663680, 119808, 783616
        live.audio = np.concatenate((physical[:first_gap],
                                     physical[first_gap + first_loss:second_gap],
                                     physical[second_gap + lost - first_loss:]))
        live.lost_at = [(first_gap, first_loss, 2.6),
                        (second_gap - first_loss, lost - first_loss, .010)]
    else:
        gap = 783616
        live.audio = np.concatenate((physical[:gap], physical[gap + lost:]))
        live.lost_at = [(gap, lost, 2.6)]
    live.lost = live.air_lost = lost
    live.now = live.pos + live.lat_in
    rx.new_cycle()
    token = rx.host.arq.begin_receive_opportunity()
    rx.host.arq._receive_opportunity.capture_lost = lost
    evidence = onair._CycleEvidence(live, tx, grid, tmp_path)
    assert evidence.input_loss("hold")
    settle = round(tx.settle * FS)
    current = onair._keyable_slot(live, grid, slot, settle)
    assert current == slot + 2
    tx.aim(grid, current)
    deadline = tx.key_instant(grid, current) - onair._prekey_lead(live, settle)
    audio, origin, _ = onair._collect(live, rx, np.zeros(0), live.pos, deadline)
    assert origin == 823482 and origin + audio.size > 839400
    assert onair._read_held_window(live, grid, tx, rx, current, audio, origin)[0] is None
    rx.host.arq.finish_receive_opportunity(token)
    assert rx.host.arq.upgrade_unanswered


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("located", [True, False], ids=["journaled", "unlocated"])
def test_air_loss_queued_before_hold_cannot_count_as_peer_silence(recorded_reply, tmp_path, located):
    live, grid, tx, rx, slot, _, _, _ = recorded_reply
    host = rx.host
    host.arq._unanswered_upgrade = arq.UPGRADE_SILENCE_CYCLES - 1
    gap, lost = 833280, 1920
    live.audio = np.concatenate((live.audio[:gap], live.audio[gap + lost:]))
    live.now = gap + live._blk + live.lat_in
    live.lost_at = [(gap, lost, .050)] if located else []
    live.lost = live.air_lost = lost
    evidence = onair._CycleEvidence(live, tx, grid, tmp_path)
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot, evidence)
    assert grid.moved_n == -lost
    assert (origin, origin + window.size) == (823482, 837760)
    assert onair._read_held_window(live, grid, tx, rx, slot, window, origin)[0] is None
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert host.protocol == spec.Protocol.PACTOR2
    assert host.arq._unanswered_upgrade == arq.UPGRADE_SILENCE_CYCLES - 1
    assert host.arq._entry_truncated_windows == 1
    assert tx.slots_used == [slot - 1, slot]


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("corrected", [False, True], ids=["pending-grid", "corrected-grid"])
def test_air_loss_after_reply_does_not_discard_the_word(recorded_reply, tmp_path, corrected):
    live, grid, tx, rx, slot, _, _, reply = recorded_reply
    host = rx.host
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    gap = origin + window.size
    assert gap == 839680
    live.now = max(live.now, gap + live.lat_in)
    assert live.samples == gap + live._blk
    live.lost_at = [(gap, 128, .010)]
    live.lost = live.air_lost = 128
    evidence = onair._CycleEvidence(live, tx, grid, tmp_path)
    if corrected:
        assert evidence.input_loss("hold")
        assert grid.moved_n == -128
    heard, at, _, _ = onair._read_held_window(live, grid, tx, rx, slot, window, origin)
    assert heard == 0
    assert at == pytest.approx(reply, abs=round(.006 * FS))
    assert "0 bit errors" in rx.cs_log[-1].text
    if not corrected:
        assert evidence.input_loss("hold")
    tx.aim(grid, slot)
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert host.arq._entry_truncated_windows == 0
    assert host.arq._inflight.seq == 3
    assert tx.slots_used == [slot - 1, slot]


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("before_key", [False, True], ids=["after-key", "before-key"])
def test_air_loss_before_reply_support_preserves_its_measured_delay(
        recorded_reply, tmp_path, before_key):
    live, grid, tx, rx, slot, _, _, reply = recorded_reply
    host = rx.host
    gap, lost = (779520, 4096) if before_key else (824320, 128)
    live.audio = np.concatenate((live.audio[:gap], live.audio[gap + lost:]))
    if before_key:
        live.pos -= lost
    live.now = max(live.pos, gap + live._blk) + live.lat_in
    live.lost_at = [(gap, lost, .100 if before_key else .010)]
    live.lost = live.air_lost = lost
    evidence = onair._CycleEvidence(live, tx, grid, tmp_path)
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot, evidence)
    heard, at, _, _ = onair._read_held_window(live, grid, tx, rx, slot, window, origin)
    assert heard == 0
    assert at == pytest.approx(reply - lost, abs=round(.006 * FS))
    assert "0 bit errors" in rx.cs_log[-1].text
    keyed = grid._p2_keyed_reply
    assert rx._p2_answer_excess == (SLOT_N, at - (keyed.nominal - lost))
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert tx.slots_used == [slot - 1, slot]


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
def test_a_word_before_the_next_physical_key_cannot_credit_it(recorded_reply):
    live, grid, tx, rx, slot, _, _, _ = recorded_reply
    host = rx.host
    host.arq.on_host_data(b"HELLO")
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    tx.listening = True
    assert onair._read_held_window(live, grid, tx, rx, slot, window, origin)[0] == 0
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert tx.slots_used == [slot - 1]

    slot += 1
    tx.listening = False
    tx.aim(grid, slot)
    phase = grid.boundary(slot - 1) + onair.P2_PHASE_DELAY_N
    clip, _, _, emitted, _, reply, _, _ = _recording("w6ids", 3)
    start = phase + round(.945 * FS) - (reply - emitted)
    live.audio = np.pad(clip, (start, 0))
    token, window, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    heard, _, window, origin = onair._read_held_window(
        live, grid, tx, rx, slot, window, origin)
    assert heard is None
    host.tick()
    assert tx.slots_used == [slot - 2, slot]
    packet = host.arq._inflight
    assert packet.seq == 3 and packet.payload == b"HELLO"
    assert host.arq.tx_acked_bytes == 7
    onsets = [at for at, _ in onair._peer_bursts(window, origin)]
    assert onsets and max(onsets) < grid.boundary(slot)
    onair._read_codeword_at_bursts(rx, window, origin, onsets)
    host.arq.finish_receive_opportunity(token)

    assert host.arq.tx_acked_bytes == 7
    assert host.arq._inflight is packet
    assert host.arq.role == arq.ISS


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("late", [False, True], ids=["placeable", "past-placement"])
def test_silent_p2_fallback_keeps_p1_placement(recorded_reply, late, capsys, monkeypatch):
    live, grid, tx, rx, slot, _, _, _ = recorded_reply
    live.audio.fill(0)
    host = rx.host
    host.arq._unanswered_upgrade = arq.UPGRADE_SILENCE_CYCLES - 1
    token, window, origin, deadline = _collect_reply(live, grid, tx, rx, slot)
    assert onair._read_held_window(live, grid, tx, rx, slot, window, origin)[0] is None
    if late:
        live.wait_until(deadline + round(.080 * FS))
    assert bool(live.clamp_late(grid.boundary(slot))) == late
    expected_slot = slot + int(late)
    expected_start = grid.boundary(expected_slot)
    emitted = []
    monkeypatch.setattr(onair.session, "write_wav",
                        lambda _, pcm: emitted.append((tx.boundary, len(pcm))))
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert host.protocol == spec.Protocol.PACTOR1
    assert tx.slots_used == [slot - 1, expected_slot]
    assert tx.p1_seq == [2]
    assert emitted == [(expected_start, round(spec.P1_PACKET_S * FS) + onair.P1_PACKET_TAIL_N)]
    assert "P1 pkt#2 100Bd" in capsys.readouterr().out


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("block", [128, 512])
@pytest.mark.parametrize("offset", [-32, 0, 32])
def test_p2_fallback_does_not_wait_for_another_callback(recorded_reply, block, offset):
    live, grid, tx, rx, slot, *_ = recorded_reply
    _callback_geometry(live, block)
    grid.anchor += offset
    keyed = grid._p2_keyed_reply
    grid._p2_keyed_reply = keyed._replace(phase=keyed.phase + offset,
                                         emitted_end=keyed.emitted_end + offset)
    live.pos += offset
    live.now += offset
    live.audio.fill(0)
    tx.rig, tx.transmit = _Rig(), True
    tx.aim(grid, slot)
    host = rx.host
    host.arq._unanswered_upgrade = arq.UPGRADE_SILENCE_CYCLES - 1
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    now = live.sample_now()

    heard, _, audio, origin = onair._read_held_window(live, grid, tx, rx, slot, audio, origin)
    assert heard is None
    assert live.sample_now() == now
    assert live.clamp_late(grid.boundary(slot)) == 0
    placed, _, _, _ = onair._regrid(live, grid, tx, host, rx, slot, audio, origin,
                                    round(tx.settle * FS))
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert host.protocol == spec.Protocol.PACTOR1
    assert placed == slot and tx.slots_used == [slot - 1, slot]
    assert tx.p1_seq == [2]
    assert tx.boundary == tx.tx_audio_start == 842794 + offset
    assert live.emissions == [(842794 + offset, 889354 + offset)]


@pytest.mark.parametrize("recorded_reply", [("kc0tps", 0)], indirect=True)
@pytest.mark.parametrize("failure", ["muted", "lost-air", "stamp-step"])
def test_only_readable_entry_windows_can_charge_silence(recorded_reply, failure, monkeypatch):
    live, grid, tx, rx, slot, ready, _, _ = recorded_reply
    if failure == "muted":
        tx.tr_switch_s = .140
    elif failure == "lost-air":
        gap = 833328
        lost = 1920
        live.audio = np.concatenate((live.audio[:gap], live.audio[gap + lost:]))
    else:
        live.audio.fill(0)
    live.lost = live.air_lost = 0
    deliver = live._hand_over

    def hand_over(a, b):
        if a <= 833328 < b and failure != "muted":
            live.lost += 1920
            if failure == "lost-air":
                live.air_lost += 1920
            else:
                live.lost_at = [(833328, 1920, .002)]
        return deliver(a, b)

    monkeypatch.setattr(live, "_hand_over", hand_over)
    host = rx.host
    host.arq._unanswered_upgrade = arq.UPGRADE_SILENCE_CYCLES - 1
    rx.new_cycle()
    token = host.arq.begin_receive_opportunity()
    host.arq._receive_opportunity.capture_lost = onair._capture_air_lost(live)
    window, origin, _ = onair._take(live, rx, np.zeros(0), live.pos, ready)
    assert origin + window.size == ready
    assert onair._read_held_window(live, grid, tx, rx, slot, window, origin)[0] is None
    host.tick()
    host.arq.finish_receive_opportunity(token)

    if failure == "stamp-step":
        assert host.protocol == spec.Protocol.PACTOR1
        assert host.arq._entry_truncated_windows == 0
    else:
        assert host.protocol == spec.Protocol.PACTOR2
        assert host.arq._unanswered_upgrade == arq.UPGRADE_SILENCE_CYCLES - 1
        assert host.arq._entry_truncated_windows == 1


def test_cut_short_entry_windows_do_not_count_as_silence(tmp_path, monkeypatch):
    host, _ = granted()
    grid = onair._MasterGrid(0, SLOT_N, 0, packet_n=46_080, cs_n=5_760,
                             d_max_n=6_240)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, tr_switch_s=.070)
    tx.attach(host)
    monkeypatch.setattr(onair.session, "write_wav", lambda *args: None)
    rx = onair._SessionRx(host, tag="REPLAY")
    for slot in range(arq.UPGRADE_SILENCE_CYCLES):
        tx.aim(grid, slot)
        tx.send_p2_packet(1, b"", 0x1a)
        _, phase, emitted, _ = grid._p2_keyed_reply[:4]
        rx.new_cycle()
        cut = phase + round(1.165 * FS)
        assert rx.control_signal_in(np.zeros(cut - emitted), emitted, grid)[0] is None
        host.tick()

    assert host.protocol == spec.Protocol.PACTOR2
    assert host.arq.upgrade_unanswered
    assert host.arq._unanswered_upgrade == 0

    slot += 1
    tx.aim(grid, slot)
    tx.send_p2_packet(1, b"", 0x1a)
    _, phase, emitted, _ = grid._p2_keyed_reply[:4]
    rx.new_cycle()
    assert rx.control_signal_in(np.zeros(phase + 57_036 - emitted), emitted, grid)[0] is None
    host.tick()
    assert host.arq._unanswered_upgrade == 1
