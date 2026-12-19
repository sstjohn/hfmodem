# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike import placement, spec
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word


ONSET = round(174.988 * FS)
CYCLE = round(3.750 * FS)
TEXT = b'A' * 22 + b'B' * 22 + b'C' * 22 + b'D' * 22


def sending(payload=TEXT):
    m, a = machine(data='chirp', breakin='stock', answer_offset=.925,
                   long_answer_offset=3.425)
    a.on_host_data(payload)
    m._first_data = False
    m._heard = 'U27'
    m.counter = 1
    m._data(ONSET)
    return m, a, m.keyed()


def provisional(m, name):
    sent = m.last
    at = sent.stream_sample + round(3.420 * FS)
    reg = word(name, at, partial=True, responds_to=sent.stream_sample)
    m.observe(reg, now=at + round(.215 * FS))
    return reg


def whole(m, partial, name, *, keyed=None):
    m.observe(word(name, partial.observation.stream_sample,
                   outcome=Registered.CONFIRMED if name == partial.observation.word
                   else Registered.CONTRADICTED,
                   replaced=partial.observation,
                   answered=keyed.stream_sample if keyed is not None else None,
                   responds_to=partial.responds_to),
              now=(keyed.stream_sample + round(.020 * FS) if keyed is not None
                   else partial.observation.stream_sample + round(.250 * FS)))


def answer(m, name):
    sent = m.last
    at = sent.stream_sample + round(3.420 * FS)
    m.observe(word(name, at, responds_to=sent.stream_sample),
              now=at + round(.250 * FS))
    return m.keyed()


def advance_on_provisional(name):
    m, a, first = sending()
    partial = provisional(m, name)
    assert m.armed_repeat() == first.stream_sample + CYCLE
    assert a.tx_acked_bytes == 0
    nxt = m.keyed()
    assert (nxt.kind, nxt.status, nxt.payload, nxt.repeat, nxt.chirp_slot) == (
        Kind.CHIRP, 0x62, b'B' * 22, False, 1)
    assert nxt.stream_sample == first.stream_sample + CYCLE
    assert m._last_chirp == (nxt.status, nxt.payload)
    assert m._data_packet is first and m.outbox.inflight == first.payload
    assert a.tx_acked_bytes == 0
    whole(m, partial, name, keyed=nxt)
    assert m._waiting_ack is None
    assert a.tx_acked_bytes == 22
    assert m._data_packet is nxt and m.outbox.inflight == nxt.payload
    assert m.counter == 2 and m._heard == name
    return m, a, nxt


def test_row06_x27_to_a_chirp_keys_the_next_chirp_on_the_provisional_read():
    advance_on_provisional('X27')


def test_row06_v27_to_a_chirp_keys_the_next_chirp_on_the_provisional_read():
    advance_on_provisional('V27')


@pytest.mark.parametrize('keyed', [False, True])
@pytest.mark.parametrize('payload', [TEXT, b'FQ\r'])
@pytest.mark.parametrize('name', ['X27', 'T27'])
def test_row06_a_whole_read_that_disagrees_keys_the_same_chirp_again(keyed, payload, name):
    # Class B / row 7, rule 3, ede2a637 and the flutter cells: an already
    # keyed successor owns the retry while both loans remain unsettled.
    # The old predecessor rollback had no stock disagreeing-read tape.
    m, a, first = sending(payload)
    partial = provisional(m, name)
    ahead = m.keyed() if keyed else None
    whole(m, partial, 'U27', keyed=ahead)
    assert a.tx_acked_bytes == 0
    assert m._data_packet is first and m.outbox.inflight == first.payload
    if m._next is None:
        m.silence(m._own_slot() - m.lead)
    again = m.keyed()
    owed = ahead if keyed else first
    assert (again.kind, again.status, again.payload, again.repeat) == (
        owed.kind, owed.status, owed.payload, True)
    assert again.stream_sample == (ahead or first).stream_sample + CYCLE
    assert again.chirp_slot == (2 if keyed else 1)
    assert m._last_chirp == ((owed.status, owed.payload) if owed.kind == Kind.CHIRP
                            else (first.status, first.payload))
    nxt = answer(m, 'X27')
    if not keyed:
        assert (nxt.status, nxt.payload, nxt.repeat) == (
            (0x62, b'B' * 22, False) if payload == TEXT else (0x42, b'', False))
        assert a.tx_acked_bytes == len(first.payload)
    elif name == 'X27':
        assert (nxt.kind, nxt.status, nxt.payload, nxt.repeat) == (
            owed.kind, owed.status, owed.payload, True)
        assert a.tx_acked_bytes == len(first.payload) and m.outbox.inflight == owed.payload
    else:
        # Class B, S2 63-86: X after the inferred taking T rejects
        # the trial (saved V), rather than crediting its whole SL2 field.
        # Extending the trial to this lost-confirmation case is inference.
        assert (nxt.kind, nxt.level, nxt.status, nxt.payload, nxt.repeat) == (
            Kind.CHIRP, None, 0x62 if payload == TEXT else 0x42,
            b'B'*22 if payload == TEXT else b'', False)
        assert a.tx_acked_bytes == len(first.payload) and m.counter == 2
        assert m.outbox.inflight + bytes(a._outbuf) == payload[len(first.payload):]


def test_row09_t27_to_a_chirp_steps_up_to_sl2():
    # No chirp -> SL2 tape. Rule 4, WS8EOC-80 12-13 15:21Z 39.108:
    # T27 took c2; new c3 in the old chirp form drew T27 again.
    m, a, first = sending()
    partial = provisional(m, 'T27')
    nxt = m.keyed()
    assert (nxt.kind, nxt.level, nxt.status, nxt.payload, nxt.repeat, nxt.chirp_slot) == (
        Kind.LONG, 2, 0x62, b'B' * 22 + b'C' * 18, False, 0)
    assert nxt.stream_sample == first.stream_sample + CYCLE
    assert m._last_chirp == (first.status, first.payload)
    assert m._data_packet is first and m.outbox.inflight == first.payload
    assert a.tx_acked_bytes == 0
    whole(m, partial, 'T27', keyed=nxt)
    assert m._waiting_ack is None
    assert a.tx_acked_bytes == 22
    assert m._data_packet is nxt and m.outbox.inflight == nxt.payload
    assert m.counter == 2 and m._heard == 'T27'
    again = answer(m, 'T27')
    assert (again.kind, again.level, again.status, again.payload, again.repeat) == (
        Kind.LONG, 2, nxt.status, nxt.payload, True)
    assert again.stream_sample == nxt.stream_sample + CYCLE


@pytest.mark.parametrize('payload', [b'FQ\r', b'$]\r\rde N9VC>\r', b'A' * 22])
def test_rule6_the_chirp_that_empties_the_queue_offers_the_turn_padded_with_idle(payload):
    m, a, first = sending(b'A' * 22 + payload)
    assert not first.final and first.status == 0x61
    partial = provisional(m, 'X27')
    last = m.keyed()
    assert (last.kind, last.status, last.final, last.payload, last.repeat) == (
        Kind.CHIRP, 0x42, True, payload, False)
    assert placement.field_info(last.payload, 22, last.status) == (
        payload.ljust(22, bytes([spec.IDLE])) + b'\x42')
    whole(m, partial, 'X27', keyed=last)
    assert a.tx_acked_bytes == 22 and not m.outbox.queued
    assert m.outbox.inflight == payload and m._offers_turn(last)
    m.silence(m._own_slot() - m.lead)
    again = m.keyed()
    assert (again.status, again.payload, again.final, again.repeat, again.chirp_slot) == (
        0x42, payload, True, True, 2)
    assert again.stream_sample == last.stream_sample + CYCLE


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('name', ['X27', 'V27'])
def test_row23_a_plain_word_to_the_offering_chirp_draws_fill_chirps_every_3750ms(partial, name):
    # Row 23 has no SCS plain-word-to-offer tape; gateway longs keep their form.
    m, a, last = sending(b'FQ\r')
    assert last.final and last.status == 0x41
    for slot in range(1, 11):
        if partial:
            reg = provisional(m, name)
            fill = m.keyed()
            whole(m, reg, name, keyed=fill)
        else:
            fill = answer(m, name)
        assert (fill.kind, fill.status, fill.payload, fill.final, fill.purpose,
                fill.repeat, fill.chirp_slot) == (
            Kind.CHIRP, 0x40 | ((1 + slot) % 4), b'', True, 'fill', False, slot)
        assert fill.stream_sample == last.stream_sample + CYCLE
        assert m._data_packet is fill and not m.outbox.inflight
        assert m._last_chirp == (fill.status, fill.payload)
        assert a.tx_acked_bytes == 3 and a._buffer_raw == 0
        last = fill
        name = 'V27' if name == 'X27' else 'X27'
    for slot in range(11, 21):
        if slot % 2:
            again = answer(m, m._heard)
        else:
            m.silence(m._own_slot() - m.lead)
            again = m.keyed()
        assert (again.status, again.payload, again.repeat, again.chirp_slot) == (
            last.status, b'', True, slot)
        assert again.stream_sample == last.stream_sample + CYCLE
        assert m.close_context is None and m.state == State.ISS_DATA
        last = again


def test_row23_a_queue_empty_at_a_chirp_boundary_never_keys_a_normal_short():
    m, a, last = sending(b'A' * 22)
    fill = answer(m, 'X27')
    assert (fill.kind, fill.status, fill.payload, fill.final) == (
        Kind.CHIRP, 0x42, b'', True)
    assert fill.stream_sample == last.stream_sample + CYCLE
    assert a.tx_acked_bytes == 22
    assert all(p.kind == Kind.CHIRP for p in m._emissions.values())


@pytest.mark.parametrize('kind', [Kind.CHIRP, Kind.LONG])
def test_row23_an_empty_long_class_cut_keeps_its_form(kind):
    m, _ = machine(data='chirp' if kind == Kind.CHIRP else 'long', breakin='stock')
    m._first_data = False
    m.counter = 2
    m._data(ONSET)
    fill = m.keyed()
    assert (fill.kind, fill.status, fill.payload, fill.final, fill.purpose) == (
        kind, 0x42, b'', True, 'fill')
    assert fill.level == (m.long_level if kind == Kind.LONG else None)
    assert m._data_packet is fill


@pytest.mark.parametrize('name', ['X27', 'V27', 'T27', 'U27'])
def test_row07_the_previous_word_repeats_the_chirp_with_marker9(name):
    m, a, first = sending()
    m._heard = name
    again = answer(m, name)
    assert replace(again, stream_sample=first.stream_sample, repeat=False,
                   chirp_slot=0) == first
    assert again.repeat and again.chirp_slot == 1
    assert a.tx_acked_bytes == 0 and m.outbox.inflight == first.payload


def test_row08_a_changed_u27_still_repeats_the_chirp():
    m, a, first = sending()
    m._heard = 'X27'
    again = answer(m, 'U27')
    assert (again.status, again.payload, again.repeat) == (first.status, first.payload, True)
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('fill', [False, True])
@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('status,payload', [(0x40, b''), (0x40, b'FS YY\r'), (0, b'FS YY\r')])
@pytest.mark.parametrize('queued', [False, True])
def test_row22_row43_y27_and_body_to_an_offering_chirp_accepts_it(fill, partial, payload, status, queued):
    m, a, offered = sending(b'FQ\r')
    if fill:
        offered = answer(m, 'X27')
    delivered = []

    def deliver(data):
        assert a.tx_acked_bytes == 3
        delivered.append(data)
        if queued:
            a.on_host_data(b'next turn')

    m.adapter.host = SimpleNamespace(deliver=deliver, supervisor=lambda *args: None)
    at = offered.stream_sample + round(3.425 * FS)
    m.observe(word('Y27', at, partial=partial, extent=.8, responds_to=offered.stream_sample),
              now=at + round(.250 * FS))
    if partial:
        assert a.tx_acked_bytes == (3 if fill else 0)
        assert at in m.pending and m.decide(at + round(.250 * FS)) is None
    m.observe(replace(body(at, payload, status), responds_to=offered.stream_sample),
              now=at + round(.810 * FS))
    grant = m.decide(at + round(.925 * FS) - m.lead)
    # Rows 22/43: k0003 1488.986's data request draws V27 at 1489.910;
    # K4MSU-80 12-16 05:28Z 100.356 is empty and also needs V27 when
    # nothing waits. No stock tape supports an empty-body grant here.
    # Class B / rows 22/25/44, k0003 1488.986: bytes queued by
    # receiving the request do not replace its V27 with another counter.
    assert (grant.kind, grant.word, grant.state) == (Kind.WORD, 'V27', State.IRS_ANSWER)
    assert grant.stream_sample == at + round(.925 * FS)
    assert grant.stream_sample >= at + round(.810 * FS)
    assert all(not (at <= p.stream_sample < at + round(.810 * FS))
               for p in m._emissions.values())
    m.keyed()
    assert m.state == grant.state and a.tx_acked_bytes == 3
    assert delivered == ([payload] if payload else [])
    assert a._buffer_raw == (len(b'next turn') if payload and queued else 0)
    assert not m.outbox.inflight


def silent_fill(kind, *, rolled=False, missing=False):
    from contextlib import redirect_stdout
    from io import StringIO

    import numpy as np

    from hfmodem.shrike import onair
    from hfmodem.shrike.p4receiver import Emission, Role
    from hfmodem.shrike.p4turn import P4Turn
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx

    cycle = round((3.75 if kind == Kind.CHIRP else 1.25) * FS)
    stream = Stream(np.zeros(12 * cycle, dtype=np.float32))
    stream.pos = stream.wall = round((3.33 if kind == Kind.CHIRP else .84) * FS)
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.key_notice = round(.007 * FS)
    stream.transmit = True
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    take = stream.take_until

    def capture(end):
        part = take(end)
        stream.wall = max(stream.wall, stream.pos + round(.008 * FS))
        return part

    stream.take_until = capture
    tx = Tx(stream)
    tx.p4_link_options.p4_data = 'chirp' if kind == Kind.CHIRP else 'body'
    tx.p4_link_options.p4_breakin = 'stock'
    tx.p4_link_options.p4_answer_offset = .925
    tx.p4_link_options.p4_long_answer_offset = 3.425
    tx.p4_link_options.p4_link_timeout = 10 * cycle / FS
    rx = tx.sessrx.p4
    reads, machines = [], []

    def read(*args, **kwargs):
        # Rule 1: the re-cut changes the slot's class. These declared
        # late-read costs are fixture policy, not stock timing.
        long = rx.clock is not None and rx.clock.cycle_s == 3.75
        stream.wall = stream.sample_now() + round((.110 if long else .080) * FS)
        reads.append(stream.sample_now())
        return []

    def seed(m, *args, **kwargs):
        m._first_data = False
        m._heard = 'X27'
        m.counter = 2
        if kind == Kind.CHIRP:
            m._data(0)
        else:
            m.state = State.ISS_HOLD
            m._idle(0, offer=True)
        first = m.keyed()
        rx.note_emission(Emission(kind, Role.ISS, 0, stream.pos / FS))
        machines.append((m, first))

    decide = P4Turn.decide

    def select(m, now):
        if not rolled and not missing:
            return decide(m, now)
        if missing:
            return None
        # Rule 1: even an unexpectedly late decision must expose the owed slot.
        p = decide(m, m._own_slot() + round(.010 * FS))
        if p is None:
            m._repeat(m._own_slot() + round(.010 * FS))
        m._next = replace(m._next, stream_sample=m.next_raster(m._own_slot() + round(.010 * FS)))
        return m._next

    output = StringIO()
    with pytest.MonkeyPatch.context() as patch, redirect_stdout(output):
        patch.setattr(P4Turn, 'seed_opening', seed)
        patch.setattr(P4Turn, 'decide', select)
        patch.setattr(rx, 'read_partial', read)
        patch.setattr(rx, 'read_window', read)
        patch.setattr(onair, '_prekey_lead', lambda *args: round(.030 * FS))
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    return tx.p4_probe, machines[0], reads, output.getvalue()


@pytest.mark.parametrize('rolled,missing', [(False, False), (True, False), (False, True)])
def test_rule1_a_silent_read_past_the_due_keys_the_hold_fill_in_its_slot(rolled, missing):
    # Class B, FAILDOWN: nine normal offers
    # was untaped policy. Three copies spend a form, and a normal short
    # goes down behind v11 and v58 (row 12, S1 93.350-95.849), whose A/B
    # copies then walk down under silence (rows 3/46).
    probe, (m, first), reads, output = silent_fill(Kind.NORMAL, rolled=rolled, missing=missing)
    sent = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert [(e['at'], e['kind'], e['status'], e['payload'], e['header']) for e in sent[:2]] == [
        (round(t * FS), Kind.NORMAL, first.status, '', 'B') for t in (1.25, 2.5)]
    assert [(e['at'], e['value'], e['header']) for e in sent[2:4]] == [
        (round(3.75 * FS), 11, 'A'), (round(5 * FS), 11, 'B')]
    if not missing:
        assert [e['at'] for e in sent] == [round(1.25 * k * FS) for k in range(1, 11)]
        assert [(e['value'], e['header']) for e in sent[4:]] == [
            (58, 'A'), (58, 'B'), (62, 'A'), (62, 'B'), (50, 'A'), (50, 'B')]
    assert any(at > sent[0]['at'] for at in reads)
    # With every decision missing, the ladder's key guarantee decides
    # ahead of its slot and misses a walked rung's (an existing limit:
    # a v13 -> v49 walk does the same), so only the hold is held to it.
    decisions = [e for e in probe.link_events if e['event'] == 'Decision'
                 and (not missing or e['at'] < round(3.75 * FS))]
    assert all(e['now_sample'] > e['decision_at'] for e in decisions)
    assert not [e for e in probe.link_events if e['event'] == 'Refused']
    assert not [e for e in decisions if e['missed_slots']]
    if missing:
        assert '[p4 error] no key selected in a sending slot' in output
        assert any(e['event'] == 'KeyGuarantee' for e in probe.link_events)
    else:
        assert '[p4 error]' not in output
        assert not [e for e in probe.link_events if e['event'] == 'KeyGuarantee']
        assert [e['at'] for e in probe.link_events if e['event'] == 'armed-repeat'] == [
            e['at'] for e in sent[:3]]


@pytest.mark.parametrize('rolled,missing', [(False, False), (True, False), (False, True)])
def test_row23_a_silent_read_past_the_due_keys_the_offering_fill_chirp_in_its_slot(rolled, missing):
    # Row 23 has gateway long evidence only; the chirp keeps its form and raster.
    probe, (m, first), reads, output = silent_fill(Kind.CHIRP, rolled=rolled, missing=missing)
    sent = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert len(sent) >= 9
    assert [e['at'] for e in sent] == [CYCLE * i for i in range(1, len(sent) + 1)]
    assert all((e['kind'], e['status'], e['payload'], e['final']) == (
        Kind.CHIRP, first.status, '', True) for e in sent)
    assert m._last_chirp == (first.status, b'')
    assert all(p.repeat and p.chirp_slot == i for i, p in enumerate(
        list(m._emissions.values())[1:], 1))
    assert any(at > sent[0]['at'] for at in reads)
    assert all(e['now_sample'] > e['decision_at'] for e in probe.link_events
               if e['event'] == 'Decision')
    assert not [e for e in probe.link_events if e['event'] == 'Refused']
    assert not [e for e in probe.link_events if e['event'] == 'Decision' and e['missed_slots']]
    if missing:
        assert '[p4 error] no key selected in a sending slot' in output
        assert any(e['event'] == 'KeyGuarantee' for e in probe.link_events)
    else:
        assert '[p4 error]' not in output
        assert not [e for e in probe.link_events if e['event'] == 'KeyGuarantee']
        assert len([e for e in probe.link_events if e['event'] == 'armed-repeat']) == len(sent)


@pytest.mark.parametrize('offer', [False, True])
def test_row02_an_unheard_hold_repeats_b_and_only_offers_spend_the_form_cap(offer):
    # Class B / FAILDOWN audit 4, rows 2/11/18, k0003 1488.061:
    # every empty normal spends its form; its lower offer remains empty.
    m, _ = machine(data='body', breakin='stock')
    m.counter = 2
    m.state = State.ISS_HOLD
    m._idle(0, offer=offer)
    first = m.keyed()
    for slot in range(1, 11):
        due = m.last.stream_sample + round(1.25 * FS)
        m._repeat()
        again = m.keyed()
        if slot < 3:
            assert (again.kind, again.status, again.payload, again.header, again.repeat) == (
                Kind.NORMAL, first.status, b'', 'B', True)
        else:
            # Row 12: the empty normal goes down behind v11 and v58, whose
            # A/B copies walk down under silence (rows 3/46).
            assert again.kind == Kind.SHORT and (again.value, again.header) == (
                (11, 58, 62, 50, 54)[(slot - 3) // 2], 'AB'[(slot - 3) % 2])
        assert again.stream_sample == due
    assert m.state == State.ISS_LADDER and not m.outbox.inflight
