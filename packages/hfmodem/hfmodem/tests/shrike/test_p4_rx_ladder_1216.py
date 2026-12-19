# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.shrike import compress, p4longrates
from hfmodem.shrike.arq import State as ArqState
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import LONG_BYTES, P4Turn, Proposal, State
from hfmodem.shrike.staged_p4 import GatewayTurn, _Receiver
from hfmodem.tests.shrike import test_p4_late_answer_1215 as flight
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_self_pair_1215 import P4Pair
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.shrike import p4_ladder_cells_1215 as cells


K4 = 'onair-20261212T125247009633Z-fd990176-e73f-4199-955d-67bfcfdaf5a8'
n = flight.n


@cache
def greeting():
    with patch.dict(flight.CAPTURES, {'rx39-k4': K4}):
        probe, audio, submitted = flight.recording('rx39-k4')
    result = []
    for second in (33.508875, 37.258917, 41.008917, 44.758875, 48.508875,
                   52.258729, 71.008375):
        at = n(second)
        origin = at - n(.12)
        rx = P4Receiver(FS, admitted=True)
        rx.clock = Clock(Expect.PACKET, at, .33, 3.75, 1.09)
        obs, _ = rx._long(audio[origin:at + n(3.4)], origin)
        assert obs is not None and obs.frame is not None and not obs.provisional
        assert obs.speedlevel == '3' and abs(obs.stream_sample-at) < n(.003)
        result.append(obs)
    assert [o.frame.status.byte for o in result] == [0x62, 0x62, 0x62, 0x63, 0x63, 0x80, 0x41]
    assert result[0].frame.data == result[1].frame.data == result[2].frame.data
    assert result[3].frame.data == result[4].frame.data
    entry = next(e for e in probe['emissions'] if abs(e['audio_start']/FS-48.183875) < .003)
    assert flight.read_word(submitted, entry['output_enqueue_sample'], 0.).word == 'X27'
    return tuple(result)


@cache
def staged_long(second, level):
    at = n(second + .05)
    origin = at-n(.12)
    rx = _Receiver(FS, admitted=True)
    rx.clock = Clock(Expect.PACKET, at, .33, 3.75, 0.)
    window = cells.long_window(second, level)
    obs = rx._sf8_long(window, origin) if level == 4 else rx._normal_long(window, origin)[0]
    assert obs is not None and obs.frame is not None and not obs.provisional
    assert obs.speedlevel == f'SL{level}-long'
    data, status = cells.field(second)
    assert (obs.frame.data, obs.frame.status.byte) == (data, status)
    return obs


def receiver(cls):
    turn, _ = machine(data='long', role='irs', normal_long=True, breakin='stock',
                      answer_offset=.925, long_answer_offset=3.425)
    if cls is GatewayTurn:
        turn = cls(turn.outbox, turn.adapter, data='long', normal_long=True,
                   answer_offset=.925, long_answer_offset=3.425)
    return turn


def accept(turn, obs, **pending):
    row = dict(receive_epoch=turn._receive_epoch, source_root=None, **pending)
    answer = turn._accepted_answer(obs, row)
    assert answer.stream_sample == obs.stream_sample+n(3.425)
    turn._register = answer.word
    return answer


@pytest.mark.parametrize('cls', [P4Turn, GatewayTurn])
def test_k4msu_second_clean_sf16_draws_t27_at_the_long_answer(cls):
    # Row 39, K4MSU-80 12-12 12:52Z: the accepted c3 at 48.509 and
    # c0 at 52.259 are distinct clean SL3 packets. Stop at the new T27;
    # later flown packets cannot answer a word absent from their exchange.
    first, second = greeting()[4:6]
    turn = receiver(cls)
    turn._register = 'X27'
    answers = []
    for obs in (first, second):
        due = obs.stream_sample+n(3.425)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
        answer = turn.decide(due-turn.lead)
        assert answer.stream_sample == due and answer.current_slot_accepted
        answers.append(turn.keyed().word)
    assert answers == ['V27', 'T27']


@pytest.mark.parametrize('cls', [P4Turn, GatewayTurn])
def test_repeats_loss_form_turn_and_offer_do_not_supply_a_second_clean_long(cls):
    # Rows 34/35/39/43, K4MSU 12:52Z c2 copies at 33.509/37.259/41.009,
    # next c3 at 44.759 and offer at 71.008; an interrupted run resets
    # locally (no stock interruption cadence). Rule 2 requires changed T27.
    a, repeat, _, b, _, c, offer = greeting()
    turn = receiver(cls)
    assert accept(turn, a).word == 'X27'
    assert accept(turn, a).word == 'V27'
    assert accept(turn, repeat).word == 'X27'
    assert accept(turn, b).word == 'V27'  # the 41.009 slot was unread
    assert accept(turn, c).word == 'X27'  # the 48.509 slot was unread
    turn = receiver(cls)
    assert accept(turn, b).word == 'X27'
    assert accept(turn, greeting()[4]).word == 'V27'  # same c3
    assert accept(turn, c).word == 'T27'
    assert accept(turn, c).word == 'X27'
    assert accept(turn, offer, offer_request=True).word == 'V27'
    turn._close_receive_epoch('peer handoff')
    turn._open_receive_epoch(offer.stream_sample)
    assert accept(turn, c).word == 'X27'


@pytest.mark.parametrize('cls', [P4Turn, GatewayTurn])
def test_recorded_second_clean_sf8_asks_up(cls):
    # Rows 39/9, VE3KPG 15:45Z c0/c1: two clean SF8s draw X/T.
    # IAB 20.4485/24.1985 supplies the neighbouring checked fields.
    turn = receiver(cls)
    fields = [staged_long(t, 4) for t in (20.4485, 24.1985)]
    assert [accept(turn, obs).word for obs in fields] == ['X27', 'T27']


@pytest.mark.parametrize('cls', [P4Turn, GatewayTurn])
@pytest.mark.parametrize('enabled,cached', [(True, True), (False, True), (True, False)])
def test_recorded_normal_longs_share_the_cache_gated_receiver_policy(cls, enabled, cached, monkeypatch):
    # Row 39 supplies the normal-long trigger; IAB 27.9485/31.6985 are
    # clean SL5. Above-SL5 negotiation is local policy without stock tape.
    fields = [staged_long(t, 5) for t in (27.9485, 31.6985)]
    changed = staged_long(35.4485, 6)
    turn = receiver(cls)
    turn.speed_ladder = enabled
    monkeypatch.setattr(p4longrates, 'available', lambda level: cached)
    assert [accept(turn, obs).word for obs in fields] == [
        'X27', 'T27' if enabled and cached else 'V27']
    turn = receiver(cls)
    assert accept(turn, fields[1]).word == 'X27'
    assert accept(turn, changed).word == 'V27'


@pytest.mark.parametrize('ack', [None, 'T27'])
def test_iab_silent_sl10_goes_three_per_form_and_held_t27_keeps_its_form(ack):
    # Class B, FAILDOWN: three is policy;
    # k0029 / row 11 supplies same-counter descent, not a silence count.
    # Row 7's S2 67.460 T27 keeps its form.
    # IAB Q supplies exact bytes; descent above SL4 has no stock tape.
    obs = staged_long(87.9485, 10)
    turn, queue = machine(data='long', normal_long=True,
                          breakin='stock', long_answer_offset=3.425)
    turn.long_level = 10
    raw = compress.Supervisor().feed(obs.frame.data)
    assert compress.transparent(raw) == obs.frame.data
    # Row 7: recorded Q is continuing 0x62, so more is queued behind it.
    queue.on_host_data(raw*2)
    turn._first_data = False
    turn._heard = 'T27'
    turn.counter = obs.frame.status.counter
    turn._data(n(87.9485))
    first = turn.keyed()
    assert (first.status, first.payload) == (obs.frame.status.byte, obs.frame.data)
    turn.peer_emitted(n(87.673125))
    for copy in range(1, 30 if ack is None else 13):
        turn._repeat(silent=ack is None, heard=ack)
        following = turn.keyed()
        level = max(1, 10 - copy//3) if ack is None else 10
        assert (following.kind, following.level, following.status, following.payload) == (
            Kind.CHIRP if level == 1 else Kind.LONG,
            None if level == 1 else level, first.status,
            first.payload[:22 if level == 1 else LONG_BYTES[level]])
        assert following.repeat is (ack is not None or copy % 3 != 0 or level == 1 and copy > 27)
        assert following.stream_sample == first.stream_sample+n(copy*3.75)
        assert queue.tx_acked_bytes == 0
        assert turn.close_context is None


def test_iab_explicit_z27_reforms_on_the_second_copy():
    # Row 11/rule 4: Z27 refuses without taking bytes; IAB Q is the
    # neighbouring checked SL10 field (higher-profile descent is local policy).
    # The first Z27 to a form keys it again (S3 1.850-4.350).
    obs = staged_long(87.9485, 10)
    turn, queue = machine(data='long', normal_long=True,
                          breakin='stock', long_answer_offset=3.425)
    turn.long_level = 10
    queue.on_host_data(compress.Supervisor().feed(obs.frame.data))
    turn._first_data = False
    turn.counter = obs.frame.status.counter
    turn._data(n(87.9485))
    # Row 11: refusal owns the recorded continuing 0x62, not a new offer.
    turn._next = replace(turn._next, status=obs.frame.status.byte, final=False)
    first = turn.keyed()
    answer = word('Z27', first.stream_sample+n(3.425), responds_to=first.stream_sample)
    again = heard(turn, answer.observation, False)
    assert (again.level, again.repeat, again.payload) == (10, True, first.payload)
    answer = word('Z27', again.stream_sample+n(3.425), responds_to=again.stream_sample)
    following = heard(turn, answer.observation, False)
    assert (following.level, following.status, following.payload, queue.tx_acked_bytes) == (
        9, first.status, first.payload[:LONG_BYTES[9]], 0)
    assert following.stream_sample == again.stream_sample+n(3.75)


@pytest.mark.parametrize('sender', [0, 1], ids=['A-to-B', 'B-to-A'])
def test_clean_staged_recorded_sf16_turn_climbs_in_both_directions(sender, record_property):
    # Rows 39/9: K4MSU 12:52Z supplies the SL3 starting field;
    # VE3KPG 15:45Z c0/c1 asks up after two clean SF8s.
    # This long-turn window excludes A11's separate staged short-counter fault.
    seed = greeting()[4]
    pair = P4Pair(delay=0, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
    began = seed.stream_sample
    pair.sample = began-n(.1)
    for i, station in enumerate(pair.stations):
        station._rx_due = None
        station.complete(pair.sample)
        station._origin = pair.sample
        station._rx_end = pair.sample
        # Entry is here, not at the pair's zero: every empty slot since the
        # entry clock counts toward the stock 16-slot link loss.
        station._last_packet = pair.sample
        station.ptc.arq.state = ArqState.CONNECTED
        station._enter_p4(False)
        if i == 0:
            station.p4 = P4Turn(station.p4.outbox, station.p4.adapter, role='irs',
                data='long', normal_long=True, speed_ladder=True,
                managed_application=True, prekey_lead=0., wall_clock=station.clock,
                response_late_s=.130)
        if i != sender:
            # Rule 1 / K4MSU 12:52Z: the recorded X27 at 48.183875
            # precedes this c3 copy. Its keyed receive history owns the
            # next answer timer; a mid-turn receiver is not a fresh caller.
            at = n(48.183875)
            station.p4._next = Proposal(Kind.WORD, at, word='X27', state=State.IRS_ANSWER)
            station.p4.keyed()
            station.p4.acked_counter = station.p4rx.acked_counter = 3
            station.p4rx.note_emission(Emission(Kind.WORD, Role.IRS, at, .244, word='X27'))
        station.p4rx.clock = Clock(Expect.PACKET, began, .33, 3.75, 0.)
        station._p4_read_schedule()
    payload = source_payload(seed.frame.status, seed.frame.data)*100
    pair.command(sender, 'data', payload)
    turn = pair.stations[sender].p4
    turn._first_data = False
    turn._heard = pair.stations[1-sender].p4._register
    turn.counter = seed.frame.status.counter
    turn._data(began)
    pair.stations[sender]._p4_drive()
    pair.until(lambda: pair.sample >= began+n(60), seconds=61)
    labels = [label for side, label in pair.labels if side == sender and 'LONG' in label]
    # Row 39: two distinct clean SL3s ask up to SF8 on the established turn.
    assert labels[:3] == ['P4 SL3 LONG']*2 + ['P4 SL4 LONG'], (
        labels, [e for _, _, e in pair.trace if e[0] == 'p4-rx'][:16])
    assert {'P4 SL3 LONG', 'P4 SL4 LONG', 'P4 SL5 LONG'} <= set(labels)
    assert labels[2:5] == ['P4 SL4 LONG']*2 + ['P4 SL5 LONG']
    delivered = bytes(pair.received[1-sender])
    assert delivered == payload[:len(delivered)]
    assert len(delivered)*8/60 > 181.33333333333334
    assert pair.stations[sender].flow().confirmed_original > 0
    assert all(s.ptc.arq.state == ArqState.CONNECTED for s in pair.stations)
    record_property('clean_long_goodput_bps', len(delivered)*8/60)
