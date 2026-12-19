# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A CS5 to the bridge's callsign packet repeats it at level 1.

KB3PCY on 20 m, 2026-12-19 17:02Z, answered our robust call with entry 0 at
two bit errors, ended the k9 opening with P2 CS1, and then answered the
level-2 callsign packet CS1, silence, CS1, CS1 and CS5 six times. The bridge
kept keying level 2 through all ten cycles and the call failed.
"""
import numpy as np

from hfmodem.shrike import p1rx, pactor2, robust, session
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Keyed
from hfmodem.tests.shrike.test_robust_answer_0923 import _air, _burst, _keyed

FS = 48000
SLOT = 60000
KB3PCY = [0, 0, None, 0, 0, 4, 4, 6, 6]
"""P2 words a slot apart from the opening's answer: KB3PCY's sequence to its
second CS5, then the repeated grant a level-1 packet draws behind entry 3."""


def _peer(tmp_path, entries):
    x = np.zeros((len(entries) + 12) * SLOT)
    answer = _burst(p1rx.ROBUST_CS_WORDS[0], bits=20)
    at = round(.991 * FS)
    x[at:at + len(answer)] = answer
    for slot, entry in enumerate(entries, 1):
        if entry is None:
            continue
        wave = pactor2.control_signal(entry, swapped=bool((slot - 1) % 2))
        at = slot * SLOT + round(.971 * FS) - pactor2.pulse_lead()
        x[at:at + len(wave)] = wave * .15
    session.write_wav(str(tmp_path / 'peer.wav'), x)


def test_a_cs5_drops_the_bridge_to_level_1_once():
    bridge = robust.Bridge('W9SSJ', 0)
    bridge.packets[False] = 'stale'
    assert bridge.drop() and not bridge.packets
    assert (bridge.path, bridge.payload, bridge.tail) == (pactor2.PATHS[0], b'\x1e\x1ew9s', b'sj\r')
    assert (bridge.status, bridge.marker) == (0x01, 0)
    assert not bridge.drop()
    assert not robust.Bridge('W9SSJ', 0, fsk_entry=3).drop()


def test_the_host_continues_at_level_1_after_the_drop():
    host = PtcHost(peer=Keyed(), mycall='W9SSJ')
    host.arq.on_host_connect('W9SSJ', '%KB3PCY')
    host.arq.on_rx_robust_answer(0)
    assert host.enter_robust_bridge() and host.arq.speed_level == 2
    host.take_bridge_drop()
    assert host.take_bridge_ack(1, tail=b'sj\r')
    assert host.arq.speed_level == 1
    assert bytes(host.arq._inflight.payload).startswith(b'sj\r')


def test_kb3pcys_cs5_takes_the_callsign_packet_to_level_1(tmp_path, monkeypatch):
    _peer(tmp_path, KB3PCY)
    keyed = _keyed(monkeypatch)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-max', '10',
               '--robust-call-text', 'pmc', '--robust-p2-marker-flag', 'inverted',
               '--robust-p2-opening', 'k9')
    assert 'robust answer entry 0 -> PACTOR-2 bridge at counter 1, level 2' in log, log
    assert log.count('bridge CS5 -> callsign packet repeats at level 1') == 1, log
    bridge = [w for _, w, _ in keyed if 'ROBUST BRIDGE' in w]
    level1 = pactor2.build_field(bytes.fromhex('1e1e773973') + b'\x01', pactor2.PATHS[0]).hex()
    form = ['marker=0' in w and f'field={level1}' in w for w in bridge]
    assert form == [False] * 5 + [True] * 3, bridge
    assert "the bridge's entry 6: PACTOR-2 -> PACTOR-3 entry packet at counter 2" in log, log
    assert any('ENTRY' in w for _, w, _ in keyed), log
