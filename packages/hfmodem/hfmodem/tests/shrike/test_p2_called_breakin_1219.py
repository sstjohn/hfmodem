# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A called station reads the answer to its PACTOR-2 changeover.

NC3Z called on 20 m, 2026-12-19 20:11Z, and sent `18 de NC`. We broke in on it 70
times; it broke back in every cycle with the rest of its line, in the other tone
arrangement than ours, and none was read.
`nc3z-20261219T201154-p2-answer-to-breakin.wav` is station samples 185426884 on,
one of those answers in a cycle we did not key over.
"""
from pathlib import Path
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p2rx, pactor1, spec

from .p3_arq_support import cs_event
from .test_p2_granted_retry import granted
from .test_p2_irs_breakin_1219 import AWQ, NC3Z_TURN, chat_link, run

FS, SLOT_N = 48_000, 60_000
ORIGIN = 185_426_884
PACKET = 185_220_024                # the phase reference of NC3Z's last packet
BREAKIN = 185_262_660               # our slot boundary
MEASURED = round(.106 * FS)         # the PACTOR-1 turnaround the link came in with


def _answers(at):
    grid = onair._MasterGrid(BREAKIN, SLOT_N, 0, packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol, grid.sending = spec.Protocol.PACTOR2, False
    grid.d_ref_n, grid.d_n = 5_760, MEASURED
    if at is not None:
        grid.note_p2_packet(at)
    grid.reverse(to_iss=True)
    return grid


def _pcm():
    path = Path(__file__).with_name("fixtures") / "nc3z-20261219T201154-p2-answer-to-breakin.wav"
    with wave.open(str(path), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


@pytest.mark.parametrize("ours, heard", [(False, arq.CS_BREAKIN), (True, None)])
def test_the_opener_answers_in_the_other_arrangement(ours, heard):
    host, _ = granted()
    host.on_rx_event(cs_event(arq.CS_ACK, spec.Protocol.PACTOR2))
    rx, grid = onair._SessionRx(host, tag="REPLAY"), _answers(None)
    grid.note_p2_grid(ours)
    start = BREAKIN + 224 + 2 * SLOT_N          # its samples 185382884 and 40472 on
    keyed = onair._P2KeyedReply(0, start + onair.P2_PHASE_DELAY_N, start + 40_472, SLOT_N, True)
    window = _pcm()[:start + SLOT_N - ORIGIN]
    assert rx._read_p2_reply(window, ORIGIN, grid, keyed)[0] == heard


def test_nc3z_is_read_where_its_own_raster_puts_it():
    pcm, due = _pcm(), _answers(PACKET).rx_due(2) - ORIGIN
    word, errors, head = p2rx.control_signal_at(pcm, due)
    assert (word, errors) == (arq.CS_BREAKIN, 0)
    assert head == pytest.approx(due, abs=round(.002 * FS))
    field = p2rx.changeover_body(pcm, head, bin_pair=12, swapped=False, level=2)
    assert spec.field_payload(field[:-3], field[-3]) == b"3Z <S:VEBC"


def test_without_a_packet_heard_the_reference_only_rotates():
    assert _answers(None).rx_due(0) == BREAKIN + 5_760 + onair.P2_TURN_N + MEASURED


def test_the_answer_counts_as_one_in_the_answer_band():
    grid = _answers(PACKET)
    answer = PACKET + 3 * SLOT_N + onair.P2_TURN_N
    assert round(onair.D_MIN_S * FS) <= grid._gap(answer) <= grid.d_max_n


def test_a_pactor_1_changeover_inside_a_pactor_2_packet_is_not_the_peers():
    """Nor does it take the cycle's one event: the packet it was read out of, or
    the peer's own changeover, still has its turn."""
    host, seam = chat_link()
    run(host, seam, NC3Z_TURN[:4])
    assert (host.protocol, host.arq.role) == (spec.Protocol.PACTOR2, arq.IRS)
    rx = onair._SessionRx(host, tag="REPLAY")
    rx._on(cs_event(pactor1.CS_CHANGEOVER, spec.Protocol.PACTOR1))
    assert not rx.cs_seen and not rx.cs_log and not rx.words_at
    rx._on(AWQ)
    assert rx.count == 1
    assert (host.protocol, host.arq.role) == (spec.Protocol.PACTOR2, arq.IRS)
