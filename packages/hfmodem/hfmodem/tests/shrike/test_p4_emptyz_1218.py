# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Z27 to an empty offer turns the turn back instead of re-cutting nothing."""
import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4_cutcount_1218 import answer, reachable, recording, row_at, seed
from hfmodem.tests.shrike.test_p4turn import FS, Registered, RegisteredObservation, word

# VE3KPG-40 12-18 15:46Z: c1 0x41 carries the FC proposal and the offer bit.
VE3KPG = '20261218T154602'
C1 = 45.042042


def heard(prefix, seconds):
    return next(h['word'] for h in recording(prefix)[1]['heard']
                if h.get('onset_sample') is not None and abs(h['onset_sample']/FS-seconds) < .002)


def test_record_walked_an_empty_offer_from_sl5_to_chirp_under_z27():
    rows = [row_at(VE3KPG, t) for t in (52.542042, 56.292042, 60.042042, 63.792042,
                                        67.542042, 71.292042, 75.042042)]
    assert [(r['kind'], r['level'], r['status'], r['payload']) for r in rows] == [
        ('long', 5, 0x42, ''), ('long', 4, 0x42, ''), ('long', 3, 0x42, ''),
        ('long', 2, 0x42, ''), ('chirp', None, 0x42, ''), ('chirp', None, 0x42, ''),
        ('chirp', None, 0x42, '')]
    assert [heard(VE3KPG, t) for t in (48.468, 52.218, 55.967, 59.717, 63.469,
                                       67.218, 70.969, 74.719, 78.468)] == (
        ['T27', 'X27'] + ['Z27']*7)


@pytest.mark.parametrize('partial', [False, True])
def test_z27_to_the_empty_offer_after_fc_offers_the_turn_back(partial):
    c1 = row_at(VE3KPG, C1)
    turn, queue, source, _ = seed(c1, tail=b'')
    turn._heard = 'T27'
    assert (turn.last.kind, turn.last.level, turn.last.status) == (Kind.LONG, 5, 0x41)

    # Rule 3 / row 7: the same T27 again does not take c1.
    again = answer(turn, 'T27', partial)
    assert (again.kind, again.level, again.status, again.payload) == (Kind.LONG, 5, 0x41, source)
    assert queue.tx_acked_bytes == 0

    # Row 23 policy: X27 takes c1; nothing is queued, so c2 is the empty offer.
    fill = answer(turn, 'X27', partial)
    assert (fill.kind, fill.level, fill.status, fill.payload, fill.purpose) == (
        Kind.LONG, 5, 0x42, b'', 'fill')
    assert queue.tx_acked_bytes == len(source)

    # Rows 18/20 (k0003 1488.061): the refused empty offer becomes the 0x40
    # normal short at c2; rule 4, Z27 takes nothing. The record keyed SL4.
    keys = p4waveforms.reachable_keys(turn)
    back = answer(turn, 'Z27', partial)
    assert (back.kind, back.level, back.status, back.payload, back.header, back.state) == (
        Kind.NORMAL, None, 0x42, b'', 'A', State.ISS_HOLD)
    assert back.stream_sample == fill.stream_sample + round(3.75*FS)
    assert turn.counter == 2 and queue.tx_acked_bytes == len(source)
    reachable(turn, back, keys)

    # Row 43: the peer, owing FS, asks on the offer and takes the turn.
    head = word('Y27', back.stream_sample + round(.925*FS), extent=.8).observation
    turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=back.stream_sample),
                 now=back.stream_sample + round(1.185*FS))
    assert turn.state == State.IRS_ANSWER


def test_z27_to_an_empty_offering_chirp_offers_the_turn_back():
    # The record's floor: c2 0x42 chirps drew Z27 three times (67.218-74.719).
    # Here the offer reaches the chirp unanswered, three copies per form.
    c1 = row_at(VE3KPG, C1)
    turn, queue, source, _ = seed(c1, tail=b'')
    turn._heard = 'T27'
    answer(turn, 'T27')
    fill = answer(turn, 'X27')
    forms = [(fill.kind, fill.level)]
    while turn.last.kind != Kind.CHIRP and len(forms) < 16:
        packet = answer(turn, 'X27')
        forms.append((packet.kind, packet.level))
        assert (packet.status, packet.payload) == (0x42, b'')
    assert forms == [(Kind.LONG, 5)]*3 + [(Kind.LONG, 4)]*3 + [(Kind.LONG, 3)]*3 + [
        (Kind.LONG, 2)]*3 + [(Kind.CHIRP, None)]
    back = answer(turn, 'Z27')
    assert (back.kind, back.status, back.payload, back.state) == (
        Kind.NORMAL, 0x42, b'', State.ISS_HOLD)
    assert turn.counter == 2 and queue.tx_acked_bytes == len(source)


def test_z27_to_a_refused_cut_with_bytes_still_recuts_them():
    # CUTCOUNT unchanged: rule 4 / S2 78.712 -> 82.470 keeps the bytes and counter.
    c1 = row_at(VE3KPG, C1)
    turn, queue, source, _ = seed(c1, tail=b'')
    turn._heard = 'X27'
    assert answer(turn, 'Z27').repeat
    cut = answer(turn, 'Z27')
    assert (cut.kind, cut.level, cut.status, cut.payload) == (Kind.LONG, 4, 0x41, source)
    assert queue.tx_acked_bytes == 0
