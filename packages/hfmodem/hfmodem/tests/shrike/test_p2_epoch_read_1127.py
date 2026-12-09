# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native P2's shifted TX epoch must keep the stock peer-relative reads."""

from types import SimpleNamespace

import numpy as np

from hfmodem.core.rigs import RIGS
from hfmodem.shrike import onair, p2rx
from hfmodem.tests.shrike.onair_support import _CallbackBench
from hfmodem.tests.shrike.test_p2_cs_read_1122 import (
    CYCLE, FS, SLOT_N, _delayed, _frame_phase, _irs_grid, _iss,
)
from hfmodem.tests.shrike.recorded_pcm import recorded_pcm


def test_irs_collects_the_recorded_hb9ak_packet_before_its_reply():
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    grid = _irs_grid()
    grid.note_p2_packet(phase)
    grid.p3_reply_shift(4)
    reply = phase + round(.892 * FS)
    assert (grid.boundary(4) + onair.P2_PHASE_DELAY_N - reply) % SLOT_N == 0

    tx = SimpleNamespace(host=_iss().host, breakin_due=False)
    key = onair.RadioTx.key_instant(tx, grid, 4)
    key -= round((key - (reply - onair.P2_PHASE_DELAY_N)) / SLOT_N) * SLOT_N
    close = key - round(.040 * FS)  # the replay's 40 ms PTT settle
    assert close == phase + round(.83325 * FS)
    assert p2rx.decode_expected_burst(audio[:close]) is not None


def test_iss_reads_recorded_hb9ak_cs2_with_ftdx10_callback_deadline():
    profile = RIGS["ftdx10"]
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    audio = _delayed(audio, phase, 20)
    emitted_end = phase + round(.818 * FS)
    rx = _iss()
    rx.host.peer.tr_switch_s = profile["tr_switch_s"]
    rx.host.peer.invert = CYCLE["swapped"]
    live = _CallbackBench(seconds=0, blk=512, lat_in=788, holdback=1300)
    live.LAT = live._lat = 1268
    live.tx_latency_n = round(profile["tx_latency_ms"] * FS / 1000)
    live.audio, live.limit = audio, audio.size
    live.pos, live.now = emitted_end, emitted_end + live.lat_in
    # The stored phase is the emitted reference. The next grid boundary is
    # 18.75 ms before its next reference after the one-epoch TX change.
    grid = SimpleNamespace(
        _p2_keyed_reply=onair._P2KeyedReply(1, phase, emitted_end, SLOT_N, CYCLE["swapped"]),
        _p3_keyed_reply=None, keyed_slot=1, sending=True,
        rx_due_in=lambda *args: None,
        boundary=lambda slot: phase + SLOT_N - onair.P2_PHASE_DELAY_N,
    )
    tx = SimpleNamespace(host=rx.host, breakin_due=False)
    key = onair.RadioTx.key_instant(tx, grid, 2)
    close = key - onair._prekey_lead(live, round(profile["settle"] * FS))
    window, origin, _ = onair._collect(live, rx, np.zeros(0), emitted_end, close)
    assert origin == emitted_end
    full = _iss()
    full.host.peer.tr_switch_s = profile["tr_switch_s"]
    full.host.peer.invert = CYCLE["swapped"]
    assert full.control_signal_in(audio[emitted_end:], emitted_end, grid)[0] == CYCLE["word"]
    assert rx.control_signal_in(window, origin, grid)[0] == CYCLE["word"]


def test_p2sl1_entry_read_window_reaches_the_shifted_key_instant():
    boundary = 10 * SLOT_N
    host = SimpleNamespace(
        protocol=onair.Protocol.PACTOR3,
        arq=SimpleNamespace(entry_pending=True, entry_variant="p2sl1"),
    )
    tx = SimpleNamespace(host=host, breakin_due=False)
    grid = SimpleNamespace(boundary=lambda slot: boundary)
    assert onair.RadioTx.key_instant(tx, grid, 10) == boundary
