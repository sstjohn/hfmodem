# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike import test_p4_shared_turns_1215 as shared
from hfmodem.tests.shrike.test_p4_faildown_1215 import sender, recording
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_slot_api_1216 import ledger
from hfmodem.tests.shrike.test_p4_grant_flights_1212 import later
from hfmodem.tests.shrike import test_p4_ws8eoc_0524_1216 as w05


@pytest.mark.parametrize('extent', [None, .796, .244])
def test_expired_y27_publication_keeps_the_bundles_measured_body_protection(extent):
    # Rule 1 / W05 05:24Z: Y27 6915072 owns its body even when
    # local publication expires; the old 6930722 word cannot overlap it.
    turn, queue, delivered = shared.receiver()
    turn._next = Proposal(Kind.WORD, 6870722, word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    slot = 6930722
    head = read_word(w05.recording()[1], 6915072, -2.02)
    assert head.word == 'Y27'
    head = replace(head, extent_s=extent)
    fallback = turn.arm(slot)
    before = ledger(turn, queue)
    assert turn.replace(slot, [(RegisteredObservation(head, Registered.NEW), 6930000)],
        now=6930000, publishable=lambda: False) is fallback
    assert turn.peer_packet_fits(fallback, n(.244)) is (extent == .244)
    turn.cancel_slot(replay=False)
    assert turn.peer_packet_fits(fallback, n(.244)) is (extent == .244)
    assert ledger(turn, queue) == before and delivered == []


def test_bare_word_refinement_releases_only_the_queued_y27_body_span():
    # Rule 1 / W05 05:24Z: the bundle requires a measured bare-word
    # extent before releasing Y27's body; no tape covers local expiry.
    turn, queue, delivered = shared.receiver()
    turn._next = Proposal(Kind.WORD, 6870722, word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    slot = 6930722
    head = replace(read_word(w05.recording()[1], 6915072, -2.02), extent_s=None)
    fallback = turn.arm(slot)
    turn.replace(slot, [(RegisteredObservation(head, Registered.NEW), 6929000)],
        now=6929000, publishable=lambda: False)
    assert not turn.peer_packet_fits(fallback, n(.244))
    whole = replace(head, extent_s=.244)
    turn.replace(slot, [(RegisteredObservation(whole, Registered.CONFIRMED, replaced=head),
        6930000)], now=6930000, publishable=lambda: False)
    assert turn.peer_packet_fits(fallback, n(.244))
    assert turn.peer_span_fits(fallback, n(.244), n(.1))
    assert queue.tx_acked_bytes == 0 and delivered == []


def test_staged_faildown_keeps_three_copies_the_exact_cut_and_counter():
    # FAILDOWN / rows 7/11: K0NTS 21:11Z's 69-byte c2 cut spends
    # three SL3 copies before the same-counter 40-byte SL2 re-cut keys.
    turn, queue = sender()
    source = recording()[1]
    for expected_level in (3, 3, 2):
        due = turn._own_slot()
        before = ledger(turn, queue)
        proposal = turn.arm(due)
        assert ledger(turn, queue) == before
        assert (proposal.kind, proposal.level, proposal.status, proposal.payload) == (
            Kind.LONG, expected_level, 0x62, source if expected_level == 3 else source[:40])
        assert turn.keyed() == proposal
        assert turn.outbox.inflight + bytes(queue._outbuf) == source
        assert turn.counter == 2 and queue.tx_acked_bytes == 0
    assert turn.close_context is None


def test_calibrated_notice_is_charged_once_before_the_k4msu_grant():
    # Rule 1 / rows 26/33/39, K4MSU 12-12 04:44Z: a calibrated
    # notice already includes TX lead; the checked 123.182 answer still fits.
    probe = later('k4msu-80-1212-0444', True)
    at = 5912755
    decision, = [e for e in probe.link_events
                  if e['event'] == 'Decision' and e.get('proposed_at') == at]
    admission, = [e for e in probe.link_events
                   if e['event'] == 'KeyAdmission' and e['at'] == at]
    sent, = [e for e in probe.link_events if e['event'] == 'Keyed' and e['at'] == at]
    assert decision['admission_at'] == admission['admission_at'] == at-1796
    assert decision['published_at_sample'] <= admission['admission_at']
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: this checked
    # c1 repeats the packet taken with T27 at 108.182, so it keeps T27.
    taking = next(e for e in probe.link_events if e['event'] == 'Keyed'
                  and e.get('ack_identity') == sent['ack_identity'])
    assert taking['word'] == sent['word'] == 'T27' and sent['current_slot_accepted']
    first = next(e for e in probe.link_events if e['event'] == 'Keyed'
                 and e['kind'] == Kind.SHORT and e['at'] > n(146))
    assert (first['at'], first['value'], first['header']) == (7052744, 13, 'A')
