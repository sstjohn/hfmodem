# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Granted entry must not spend silence budgets on a readable grant train."""
import json
from pathlib import Path

import numpy as np
import pytest

from hfmodem.tests.shrike.recorded_pcm import recorded_pcm

from hfmodem.shrike import arq, onair, pactor1
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.p3_arq_support import calling_station, cs_event, grant, granted, repeat

GRANTS_PATH = Path(__file__).with_name("fixtures") / "ve3kpg-0909-grants.json"


def test_four_grants_fail_down_after_three_entries_without_ending_contact():
    host, keyed = granted()
    queued, credit = bytes(host.arq._outbuf), host.sent_total
    for _ in range(4):
        repeat(host)
    assert host.protocol is Protocol.PACTOR1 and not host.arq.entry_pending
    assert host.arq.state is arq.State.CONNECTED and len(keyed.p3) == 3
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == queued
    assert host.sent_total == credit


def test_grants_separate_silent_runs_and_allow_a_late_breakin():
    host, _ = granted()
    repeat(host)
    assert host.arq._unanswered_upgrade == 0
    host.on_rx_event(cs_event(arq.CS_BREAKIN, Protocol.PACTOR3))
    assert host.arq.role == arq.IRS
    assert not host.arq.entry_pending and not host.arq.upgrade_unanswered


def test_entry_requests_remain_live_without_claiming_incompatibility():
    host, keyed = granted()
    for _ in range(3 * arq.ENTRY_GRANT_CYCLES):
        repeat(host)
        assert host.arq.state is arq.State.CONNECTED and not host.arq.terminal_pending
    assert len(keyed.p3) == 3 and host.protocol is Protocol.PACTOR1
    assert any('FAILDOWN' in line for line in host.log_lines)

def test_a_permanently_granting_peer_reaches_the_new_floor():
    host, keyed = granted()
    for _ in range(arq.ENTRY_GRANT_CYCLES - 1):
        repeat(host)
    assert host.protocol is Protocol.PACTOR1 and not host.arq.entry_pending
    assert len(keyed.p3) == 3 and host.arq.state is arq.State.CONNECTED


def test_a_permanently_granting_peer_keeps_the_campaign():
    host, keyed = granted()
    for _ in range(4 * arq.ENTRY_GRANT_CYCLES):
        repeat(host)
        assert host.arq.state is arq.State.CONNECTED and not host.arq.terminal_pending
    assert len(keyed.p3) == 3
    assert all(proto is Protocol.PACTOR1 for proto, _ in keyed.packets[-4:])

def test_only_quiet_beyond_the_recorded_peer_timeout_ends_entry():
    host, keyed = granted()
    for _ in range(3):
        host.tick()
    assert host.protocol is Protocol.PACTOR1 and len(keyed.p3) == 3
    host.tick()  # consume the last decoded grant's cycle credit
    for _ in range(69):
        host.tick()
        assert not host.arq.terminal_pending
    assert host.arq._p1_silent_cycles == 69
    host.tick()
    assert host.arq.p1_link_lost or host.arq.state in (arq.State.DISCONNECTING, arq.State.DISCONNECTED)

def test_silence_after_grants_does_not_erase_the_recorded_answers():
    host, keyed = granted()
    repeat(host)
    host.arq.note_entry_window_observed()
    host.tick()
    assert host.protocol is Protocol.PACTOR3 and host.arq._upgrade_requests == 1
    host.tick()
    assert host.protocol is Protocol.PACTOR1 and len(keyed.p3) == 3
    assert not host.arq.terminal_pending

def test_refused_transmissions_do_not_exhaust_entry_budgets():
    # Six counted refusal cycles stay below the eight-cycle placement ceiling.
    # This pins the two air budgets; the permanent-refusal test pins the ceiling.
    # Refused keys consume neither an owned grant nor measured peer silence.
    # Refuse at the send seam: overwriting _refused_burst after granted() would
    # mislabel an emitted entry whose late grant still owns a campaign charge.
    host, keyed = calling_station()
    keyed.send_packet = lambda *a, **kw: arq.REFUSED
    host.on_rx_event(grant())
    host.tick()
    for _ in range(3):
        repeat(host)
        assert host.protocol is Protocol.PACTOR3
        assert host.arq._upgrade_requests == 0
        # _on_nak consumes the old refusal; this new refused send sets it again.
        assert host.arq._refused_burst
    for _ in range(3):
        host.tick()
        assert host.protocol is Protocol.PACTOR3
        assert host.arq._unanswered_upgrade <= 3
    assert not keyed.p3
    assert not host.arq._upgrade_reply_owed


def test_transmit_seam_refusal_then_success_charges_only_keyed_entries():
    host, keyed = calling_station()
    send = keyed.send_packet
    keyed.send_packet = lambda *args, **kwargs: arq.REFUSED
    host.on_rx_event(grant())
    host.tick()
    for _ in range(6):
        repeat(host)
        assert host.protocol is Protocol.PACTOR3
        assert host.arq._upgrade_requests == 0
    keyed.send_packet = send
    repeat(host)  # First entry that the transmitter actually accepts.
    assert host.arq._upgrade_requests == 0
    repeat(host)  # Its answer can now spend one request.
    assert host.arq._upgrade_requests == 1
    assert host.arq._inflight.retries == 1


def test_optional_next_entry_starts_after_three_keyed_copies():
    host, keyed = granted()
    host.arq.cfg.entry_ladder = ('template', 'data')
    for _ in range(3):
        repeat(host)
    assert host.arq.entry_variant == 'data' and len(keyed.p3) == 4
    for _ in range(3):
        repeat(host)
    assert len(keyed.p3) == 6 and host.protocol is Protocol.PACTOR1
    assert host.arq.state is arq.State.CONNECTED


@pytest.mark.skipif(not GRANTS_PATH.exists(),
                    reason=f"the recorded VE3KPG grants {GRANTS_PATH.name} "
                           "are not installed")
def test_recorded_ve3kpg_grants_keep_the_entry_in_flight():
    """Replay the actual initial grant and four replies that caused TX18 P1."""
    rows = json.loads(GRANTS_PATH.read_text())
    host, keyed = calling_station()
    host.p1_grant_only = True
    for i, row in enumerate(rows):
        samples = recorded_pcm(row)
        event = onair._SessionRx._p1_cs(samples, row["anchor"])
        assert event is not None and event.spare == pactor1.CS_59A
        assert event.sense == row["sense"]
        assert onair._SessionRx._p1_cs(np.zeros_like(samples),
                                      row["anchor"]) is None
        host.on_rx_event(event)
        host.tick()
        assert host.protocol is (Protocol.PACTOR3 if i < 3 else Protocol.PACTOR1)
        assert host.arq.entry_pending == (i < 3)
    assert len(keyed.p3) == 3
    assert host.arq.state is arq.State.CONNECTED


def test_an_entry_that_was_never_keyed_proves_no_quiet():
    for answered in (False, True):
        host, keyed = granted()
        keyed.send_packet = lambda *a, **kw: arq.REFUSED
        for _ in range(2 * arq.ENTRY_PEER_QUIET_CYCLES):
            if answered:
                host.on_rx_event(grant())
            host.arq.note_entry_window_observed()
            host.tick()
        assert host.arq.state is arq.State.CONNECTED
        assert not any("placement budget exhausted" in line for line in host.log_lines)

def test_silence_diagnostics_keep_collision_evidence_after_a_grant():
    host, _ = granted()
    repeat(host)
    host.arq.note_burst(-38)
    host.tick()
    assert host.arq._entry_quiet_cycles == 0
    assert host.arq.entry_pending and host.arq._upgrade_bursts == [-38]


def test_a_granted_entry_replaces_a_refused_p1_send_before_the_answered_tick():
    host, keyed = calling_station()
    keyed.send_p1_packet = lambda *a, **kw: arq.REFUSED
    host.tick()
    assert host.arq._refused_burst
    # The grant starts a new packet through _on_ack, bypassing _on_nak's
    # refusal consumption. The answered tick must not retain the old P1 refusal.
    host.on_rx_event(grant())
    host.tick()
    assert host.protocol is Protocol.PACTOR3 and keyed.p3
    assert not host.arq._refused_burst
    repeat(host)
    assert host.arq._upgrade_requests == 1
