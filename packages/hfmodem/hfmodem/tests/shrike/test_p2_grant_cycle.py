# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import arq, onair, pactor1, rxfront, spec
from hfmodem.tests.shrike.test_answer_grant import _announce, _answering


@pytest.mark.parametrize("result", [None, arq.REFUSED, arq.UNKEYED],
                         ids=["sent", "refused", "unkeyed"])
def test_only_keyed_cs6_changes_cycle_after_a_repeated_grant(tmp_path, monkeypatch, result):
    host, keys = _answering("2", grant_pactor2=True)
    for _ in range(2):
        _announce(host, 0x11)
        host.tick()
    assert keys.p1[-2:] == [pactor1.CS_6A9] * 2

    slot_n = round(1.25 * onair.FS)
    grid = onair._MasterGrid(51_420, slot_n, 0, packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.sending = False
    # The P1 announcement preceded the entry by one cycle. The entry
    # decoded behind the repeated grant, so its answer goes in slot 7.
    phase = 362_460
    grid.peer_onset = phase - slot_n - onair.P2_PHASE_DELAY_N
    grid.note_p2_packet(phase)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040, tr_switch_s=.055)
    tx.attach(host)
    host.peer = tx
    tx.aim(grid, 7)
    answers = []

    def key(audio, what, **kwargs):
        answers.append(what)
        settle = round(tx.settle * onair.FS)
        if result == arq.UNKEYED:
            return arq.UNKEYED
        tx.refused = result == arq.REFUSED or grid.key_refusal(
            tx.boundary - settle, settle + len(audio)) is not None

    monkeypatch.setattr(tx, "_tx", key)
    host.on_rx_event(rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR2,
                                   packet=(1, 0x22, b"", True), cycle_long=False))
    assert len(answers) == 1 and answers[0].startswith("P2 CS6")
    assert tx.refused == (result == arq.REFUSED)
    assert host.arq.cycle_long == (result is None)
    slot, _ = onair._regear_next_slot(grid, 8, host.arq.cycle_long)
    assert slot == 8 and onair._p2_irs_phase(grid, slot) == phase + 2 * slot_n
