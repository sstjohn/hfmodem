# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from dataclasses import replace
from types import SimpleNamespace

from hfmodem.shrike import p4oracle
from hfmodem.shrike.p4host import P4Host, source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.ledger import Packet, check, observed
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_self_pair_1215 import connected_pair
from hfmodem.tests.shrike.test_p4turn import FS, machine


def ws8eoc_0602_receipts():
    capture = OPERATOR_DATA / 'captures' / flights.CAPTURES['ws8eoc-80-1211-0602']
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    audio, submitted = tape(capture), tape(capture, 'submitted-tx.json')
    turn, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925)
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    turn.seed_opening([probe['emissions'][0]], [])
    for at in (588547, 3257397):
        if at == 3257397:
            # Class B, rows 3/46 / WS8EOC-80 12-11 06:02Z: the V27 run
            # at 977338/1037365 owns our ladder at 1052951. The later
            # body answers the flown normal at 3212951, not that new chirp
            # raster; rule 7 preserves its unresolved source across this key.
            first = next(e for e in probe['emissions'] if e['audio_start'] == 1172951)
            start = first['output_enqueue_sample']
            short = p4oracle.robust_at(submitted[start-4800:start+42000], FS, .1, 0.)
            assert (short['p4_value'], short['p4_hdr']) == (13, 'A')
            turn._next = Proposal(Kind.SHORT, first['audio_start'], value=13,
                                  header='A', state=State.ISS_LADDER)
            turn.keyed()
            assert turn.adapter._source_suspended
            entry = next(e for e in probe['emissions'] if e['audio_start'] == 3212951)
            packet = decode(submitted, entry['output_enqueue_sample'], Kind.NORMAL, previous=0)
            assert (packet.frame.status.byte, source_payload(packet.frame.status, packet.frame.data)) == (1, b'')
            assert entry['header'] == 'B'
            turn._next = Proposal(Kind.NORMAL, entry['audio_start'], status=1,
                                  header='B', state=State.ISS_HOLD)
            turn.keyed()
        row = next(h for h in probe['heard'] if h['kind'] == Kind.BODY and h['onset_sample'] == at)
        body = replace(decode(audio, at, Kind.BODY, row['cfo_hz']), stream_sample=at)
        turn.observe(RegisteredObservation(body, Registered.ENRICHED,
                     responds_to=row['responds_to']), now=row['received_at_sample'])
    sent, received = check(source=b'', emissions=[Packet.proposal(p) for p in turn._emissions.values()],
        words=[], peer_packets=observed(turn), delivered=b''.join(delivered), name='ws8eoc-80-1211-0602')
    assert queue.tx_acked_bytes == 0
    return [dict(committed=len(sent), delivered=len(received))]


def test_ws8eoc_0602_unresolved_body_survives_local_turn(monkeypatch):
    copies, counts = [], []
    accept = P4Host._accept

    def accepted(self, frame, **kwargs):
        result = accept(self, frame, **kwargs)
        context = kwargs.get('receipt_context')
        if context is not None and context.kind == Kind.BODY:
            copies.append((context.receipt.root[1], source_payload(frame.status, frame.data),
                           result, self.result.duplicate))
        return result

    monkeypatch.setattr(P4Host, '_accept', accepted)
    counts.extend(ws8eoc_0602_receipts())
    bodies = [row for row in copies if row[1]]
    assert [row[0] for row in bodies] == [588547, 3257397]
    # Rule 7: this unresolved greeting remains one source
    # across our turn, as required by the WS8EOC-80 12-11 06:02Z ledger.
    assert bodies[0][1] == bodies[1][1] == b'RMS Trimode 1.4.4.0\r\nW9SSJ has '
    assert bodies[0][2:] == (bodies[0][1], False)
    assert bodies[1][2:] == (b'', True)
    assert counts == [dict(committed=0, delivered=31)]


def test_committed_peer_turn_allows_identical_new_application_writes():
    pair = connected_pair(delay=0, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
    payload = b'RMS Trimode 1.4.4.0\r\nW9SSJ has '
    for side in (0, 1, 0, 1):
        pair.command(side, 'data', payload)
        expected = bytes(pair.sources[side])
        # A new write after the peer's committed turn owns
        # new bytes even when its text repeats; both directions use the ledger.
        pair.until(lambda: bytes(pair.received[1-side]) == expected
                   and pair.stations[side].flow().confirmed_original == len(expected), seconds=120)
    assert bytes(pair.received[0]) == bytes(pair.received[1]) == payload * 2
