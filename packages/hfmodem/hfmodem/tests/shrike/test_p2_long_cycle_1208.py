# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Follow W6IDS onto the long cycle with its greeting, 2026-12-08 07:25Z, 80 m.

The WAV is the RX stream of capture 072542070188Z-9bd87c4a, samples
1183682-1410000: the third copy of the gateway's CS3-headed `RMS` changeover
(head 1189060), then its first SL1-long frame, counter 1, phase 1249000,
` Trimode 1.4.4.5 Welcome to the W6ID`. On air our IRS stayed on the short
cycle, keyed CS1 twice inside each 3.28 s frame, never read one, and broke in
after five repeats of counter 1. Here the IRS takes the frame's header, reads
it whole and answers CS2 on our own raster, with no key inside it, at the
arm's 128-sample callbacks, in our raster's parity, opposite the frame. So
does a break-in keyed there: W6IDS read the CS3 head of each such one on air
(TX42-46) and requested the body again every cycle, and at 17:53Z ran its
stint on over nine keyed in its packet's own arrangement.
"""
from pathlib import Path
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p2rx, pactor2, spec

from .onair_support import _CallbackBench, _Rig
from .p3_arq_support import cs_event
from .test_p2_entry_replies_1207 import FS, SLOT_N, _collect_reply, _finish_breakin
from .test_p2_granted_retry import granted

PCM = Path(__file__).with_name("fixtures") / "w6ids-20261208T072542-p2-long.wav"
START, END = 1_183_682, 1_410_000
SLOT, PHASE, HEAD, FRAME = 19, 1_143_887, 1_189_060, 1_249_000
FRAME_SWAPPED = False
GREETING = b" Trimode 1.4.4.5 Welcome to the W6ID"


def _recording():
    with wave.open(str(PCM), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        assert wav.getnframes() == END - START
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


def _after_turn(tmp_path, monkeypatch):
    host, _ = granted()
    host.on_rx_event(cs_event(arq.CS_ACK, spec.Protocol.PACTOR2))
    host.arq.dxcall = "W6IDS"
    host.arq.cfg.max_sl = 1
    grid = onair._MasterGrid(PHASE - 900 - SLOT * SLOT_N, SLOT_N, 0,
                             packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.align(SLOT, True)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040, tr_switch_s=.070)
    tx.attach(host)
    host.peer = tx
    monkeypatch.setattr(onair.session, "write_wav", lambda *args: None)
    monkeypatch.setattr(onair.wav, "write", lambda *args, **kwargs: None)
    tx.aim(grid, SLOT)
    host.arq.on_host_over()
    tx.send_p2_packet(1, b"", 0x5b)
    start = grid._p2_keyed_reply.emitted_end
    assert start == START

    live = _CallbackBench(seconds=0, blk=128, lat_in=788, holdback=916)
    live.LAT = live._lat = 756
    live.tx_latency_n = 336
    live.audio = np.zeros(FRAME + 4 * SLOT_N, np.float32)
    live.audio[START:END] = _recording()
    live.limit = live.audio.size
    live.pos, live.now = start, start + live.lat_in
    tx.live, tx.rig, tx.transmit = live, _Rig(), True
    emitted = []
    transmit = live.transmit

    def submit(pcm, **kwargs):
        emitted.append(pcm)
        return transmit(pcm, **kwargs)

    monkeypatch.setattr(live, "transmit", submit)
    rx = onair._SessionRx(host, tag="REPLAY")
    delivered = []
    deliver = host.deliver
    monkeypatch.setattr(host, "deliver", lambda blob: (delivered.append(blob), deliver(blob)))
    settle = round(tx.settle * FS)

    slot = SLOT + 1
    tx.aim(grid, slot)
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    heard, at, audio, origin = onair._read_held_window(live, grid, tx, rx, slot, audio, origin)
    assert heard == arq.CS_BREAKIN and at == pytest.approx(HEAD, abs=240)
    assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
    assert host.arq.role == arq.IRS and host.arq.rx_seq == 0
    onair._grid_reversal(grid, host)
    grid.cycles += 1
    live.pos = grid._p2_keyed_reply.emitted_end
    live.now = live.pos + live.lat_in

    return host, grid, tx, live, rx, emitted, delivered, settle, slot + 1


def _read_frame(host, grid, tx, live, rx, settle, slot):
    tx.aim(grid, slot)
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    phase = onair._p2_irs_phase(grid, slot)
    assert phase == pytest.approx(FRAME, abs=240)
    _, _, answered = onair._receive_p2_irs(live, grid, tx, rx, slot, audio, origin,
                                           settle, phase)
    host.tick(elapsed_ticks=answered - slot + 1, cycle_ticks=grid.ticks)
    host.arq.finish_receive_opportunity(token)
    assert answered == slot + arq.LONG_TICKS - 1
    assert host.arq.cycle_long and grid.cycle_long
    assert host.arq.rx_seq == 1
    assert tx.slots_used == [SLOT, SLOT + 1, answered]
    keyed = grid._p2_keyed_reply
    assert keyed.phase == PHASE + (answered - SLOT) * SLOT_N + onair.P2_TURN_N
    return keyed


def _keyed_at(keyed, pcm):
    pad = round(.042 * FS)
    return np.pad(pcm, pad), keyed.phase - (keyed.emitted_end - pcm.size) + pad


def test_w6ids_long_greeting_is_read_and_answered_on_its_cycle(tmp_path, monkeypatch):
    host, grid, tx, live, rx, emitted, delivered, settle, slot = _after_turn(tmp_path, monkeypatch)
    keyed = _read_frame(host, grid, tx, live, rx, settle, slot)
    assert b"".join(delivered) == b"RMS" + GREETING
    assert keyed.swapped != FRAME_SWAPPED
    replay, at = _keyed_at(keyed, emitted[-1])
    assert p2rx.control_signal_at(replay, at, swapped=not FRAME_SWAPPED,
                                  reach=(120, 120))[:2] == (arq.CS_REQUEST, 0)


def test_w6ids_break_in_keys_our_raster_parity(tmp_path, monkeypatch):
    host, grid, tx, live, rx, emitted, delivered, settle, slot = _after_turn(tmp_path, monkeypatch)
    host.arq.on_host_disconnect()
    keyed = _read_frame(host, grid, tx, live, rx, settle, slot)
    replay, at = _keyed_at(keyed, emitted[-1])
    assert p2rx.control_signal_at(replay, at, swapped=not FRAME_SWAPPED,
                                  entries=(arq.CS_BREAKIN,),
                                  reach=(120, 120))[:2] == (arq.CS_BREAKIN, 0)
    body = p2rx.changeover_body(replay, at, bin_pair=12, swapped=not FRAME_SWAPPED)
    assert body == pactor2.changeover_field(b"", 0)
    assert keyed.swapped != FRAME_SWAPPED
