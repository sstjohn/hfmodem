# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

# WHY: shared 1e-9 policy clears libm/SIMD last bits, not signal changes.
from hfmodem.tests.float_reference import fingerprint

from hfmodem.shrike import onair, p4breakintx, p4robustlongtx, p4robusttx, p4shorttx, p4turn, p4waveforms
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input, require_one_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_grant_flights_1212 import unasked
from hfmodem.tests.shrike.test_p4_client_turn_1125 import (
    at, client, hear, long_offer, request_after_normal,
)
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike import p4_stock_peer as stock
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack, word


CAPTURES = {
    'k4msu': 'onair-20261128T023030138870Z-2987032f-5e9a-471b-b7c7-4e1d2b99c3db',
    've3kpg': 'onair-20261128T045518928181Z-b06e38c4-6bed-4e11-ad62-6d0067a40fa3',
    'ws8eoc': 'onair-20261128T045724572227Z-6bd8e000-586a-40c9-b5ec-84eb6c62e6ea',
    'ws8eoc-1127': 'onair-20261127T175040551727Z-2cafc6e6-45c7-4ec5-b911-61358195c21c',
    've3kpg-standing': 'onair-20261128T050338387622Z-96f28624-1ec1-4443-977c-1a42c51b5f21',
    'ws8eoc-standing': 'onair-20261128T050512322215Z-c17ee6c1-be5b-4deb-a5c7-8debb146c974',
    've3kpg-retake': 'onair-20261128T155715670855Z-df472eb5-b6f7-4b7b-9afe-0c143123df12',
    'ws8eoc-repeat-word': 'onair-20261128T164917800957Z-b33a7de8-f013-4b33-9c41-09b3657c9de1',
    'k4msu-repeat-word': 'onair-20261128T165528772831Z-26316668-2d11-40e8-ade0-a74ab50926b2',
    've3kpg-1647': 'onair-20261128T164706677363Z-a1a80cc5-9d4b-4efb-b1e2-252db104a191',
    'k4msu-1711': 'onair-20261128T171108200766Z-dc512885-b546-407c-bdb4-ce5ff41ed93a',
    've3kpg-1712': 'onair-20261128T171230208959Z-52d231c5-6985-4876-8650-9eeaea65ec8c',
    'k4msu-standing': 'onair-20261128T045923842841Z-b16adcf1-a523-4c67-a536-56ab0a28ea85',
    'ws8eoc-data-w27': 'onair-20261128T165937656964Z-ca8bd610-3b1d-44cc-9f9e-df0592f10384',
}


def offered(kind=Kind.LONG, **options):
    m, a, rx = client(data='long', **options)
    if kind == Kind.LONG:
        long_offer(m, rx, at(83.508), 0x40)
        request = m.keyed()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, request.stream_sample, .796,
                                  packet_reply=True))
    else:
        request = request_after_normal(m, rx)
    assert (request.kind, request.status, request.payload, request.state) == (
        Kind.BODY, 0x40, b'', State.IRS_BREAKIN)
    return m, a, rx, request


def unoffered(**options):
    m, a, rx = client(data='long', **options)
    onset = at(10)
    hear(m, rx, packet(onset, Kind.NORMAL, 0, b'greeting'.ljust(128, b'\x1e')).observation)
    request_at = onset + at(.926)
    m._body(request_at, 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    m._decided.add(onset)
    rx.note_emission(Emission(Kind.BODY, Role.ISS, request_at, .796, packet_reply=True))
    assert not m._invited()
    return m, a, rx, request


def step(m, rx, name, last):
    onset = last.stream_sample + at(.924)
    hear(m, rx, word(name, onset, extent=.245, responds_to=None).observation)
    p = m.decide(onset + at(.30))
    assert p is not None and m.can_key(p)
    assert p.stream_sample == last.stream_sample + at(1.25)
    m.keyed(p.stream_sample)
    rx.note_emission(Emission(p.kind, Role.ISS, p.stream_sample,
                              3.28 if p.kind == Kind.LONG else .796,
                              packet_reply=p.kind == Kind.BODY))
    return p


@pytest.mark.parametrize('resolved', ['V27', 'X27'])
def test_a_provisional_v27_keys_v13_in_the_next_slot_and_withdraws_if_it_was_not_one(resolved):
    """S2 112.733, 113.060: the grant's last symbol lands 60 ms before v13."""
    m, a, rx, request = offered()
    onset = request.stream_sample + at(.925)
    heard = word('V27', onset, partial=True, responds_to=request.stream_sample)
    m.observe(heard, now=onset + at(.15))
    short = m.decide(onset + at(.15))
    assert (short.kind, short.value, short.stream_sample) == (
        Kind.SHORT, 13, request.stream_sample + at(1.25))
    outcome = Registered.CONFIRMED if resolved == 'V27' else Registered.CONTRADICTED
    m.observe(word(resolved, onset, outcome=outcome, replaced=heard.observation, extent=.245,
                   responds_to=request.stream_sample), now=onset + at(.25))
    if resolved == 'V27':
        assert m._next == short and m.state == State.ISS_LADDER
    else:
        assert m._next is None or m._next.kind != Kind.SHORT
        assert m.state != State.ISS_LADDER and a.tx_acked_bytes == 0


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.NORMAL])
@pytest.mark.parametrize('entry', ['current', 'ladder'])
def test_v27_answers_the_offered_turn_body_and_opens_13_60_long(kind, entry):
    m, a, rx, request = offered(kind, turn_entry=entry)
    queued = a._buffer_raw
    short = step(m, rx, 'V27', request)
    assert (short.kind, short.value, short.header) == (Kind.SHORT, 13, 'A')
    assert a.tx_acked_bytes == 0 and a._buffer_raw == queued
    short = step(m, rx, 'X27', short)
    assert (short.kind, short.value, short.header) == (Kind.SHORT, 60, 'A')
    long = step(m, rx, 'U27', short)
    assert (long.kind, long.status & 3, long.level) == (Kind.LONG, 2, 3)
    assert long.payload and a.tx_acked_bytes == 0 and a._buffer_raw == queued


def test_offered_turn_preserves_the_configured_v61_ladder():
    m, _, rx, request = offered(ladder_values=(61,))
    short = step(m, rx, 'V27', request)
    assert (short.kind, short.value) == (Kind.SHORT, 61)
    long = step(m, rx, 'U27', short)
    assert (long.kind, long.status & 3) == (Kind.LONG, 1)


@pytest.mark.parametrize('name', ['V27', 'W27'])
def test_offered_turn_accepts_a_confirmed_27_symbol_word_without_extent(name):
    m, _, _, request = offered()
    onset = request.stream_sample + at(.950)
    reg = word(name, onset, responds_to=request.stream_sample)
    reg = replace(reg, observation=replace(reg.observation, symbols_read=27))
    m.observe(reg, now=onset + at(.245))
    p = m.decide(onset + at(.30))
    assert p.stream_sample == request.stream_sample + at(1.25)
    assert (p.kind, p.value) == ((Kind.SHORT, 13) if name == 'V27' else (Kind.NORMAL, None))


def test_an_uninvited_w27_still_requires_the_gateway_body():
    m, _, rx, request = unoffered()
    hear(m, rx, word('W27', request.stream_sample + at(.924), extent=.245,
                    responds_to=None).observation)
    assert not any(e['event'] == 'turn' for e in m.link_events)
    assert m._next is None or not m._next.payload


def test_v27_answers_our_unoffered_request_and_opens_13_60_long_by_default():
    m, a, rx, request = unoffered()
    queued = a._buffer_raw
    short = step(m, rx, 'V27', request)
    assert (short.kind, short.value, short.header) == (Kind.SHORT, 13, 'A')
    short = step(m, rx, 'X27', short)
    assert (short.kind, short.value, short.header) == (Kind.SHORT, 60, 'A')
    long = step(m, rx, 'U27', short)
    assert (long.kind, long.status & 3, long.level) == (Kind.LONG, 2, 3)
    assert long.payload and a.tx_acked_bytes == 0 and a._buffer_raw == queued


@pytest.mark.parametrize('case', ['long', 'body', 'deferred-body'])
@pytest.mark.parametrize('requester', [offered, unoffered])
def test_unoffered_v27_does_not_preempt_a_gateway_packet_due(case, requester):
    m, _, _, request = requester()
    onset = request.stream_sample + at(.924)
    if case == 'long':
        m.peer_phase = replace(m.peer_phase, kind=Kind.LONG, cycle=at(3.75))
        if requester == offered:
            m.peer_phase = replace(m.peer_phase, onset=onset)
            m._invited_at = onset
    else:
        head = word('Y27', onset, extent=.8).observation
        pending = dict(word=head, accepted=False, text=False)
        if case == 'body':
            m.pending[onset] = pending
        else:
            incoming = packet(onset, Kind.BODY, 0).observation
            pending.update(accepted=True, body=incoming)
            m._defer(onset, pending, onset + at(m.t[Kind.BODY]))
    m.observe(word('V27', onset, extent=.245, responds_to=request.stream_sample),
              now=onset + at(.245))
    assert not any(e['event'] == 'turn' for e in m.link_events)
    assert m._next is None or m._next.state != State.ISS_LADDER


@pytest.mark.parametrize('name', ['V27', 'W27'])
@pytest.mark.parametrize('kind', [Kind.BODY, Kind.LONG])
@pytest.mark.parametrize('requester', [offered, unoffered])
def test_offered_answer_waits_for_pending_gateway_packet_and_resumes(name, kind, requester):
    m, _, rx, request = requester()
    onset = request.stream_sample + at(.924)
    head = word('Y27', onset, extent=.8 if kind == Kind.BODY else 3.28).observation
    pending = dict(word=head, accepted=False, text=False)
    if kind == Kind.LONG:
        pending['body'] = replace(packet(onset, kind, 0).observation,
                                  frame=None, provisional=True)
    m.pending[onset] = pending
    m.observe(word(name, onset, extent=.245, responds_to=request.stream_sample),
              now=onset + at(.245))
    assert not any(e['event'] == 'turn' for e in m.link_events)
    assert m.decide(onset + at(.30)) is None
    end = onset + at(m.t[kind])
    retry = m.decide(end-m.lead)
    if requester is offered:
        # A pending, unchecked packet has not granted our request. Its own
        # answer instant cannot authorize an off-grid crossing retry.
        assert retry is not None and not m.can_key(retry)
        m.refused('deadline', now=end-m.lead)
        end = request.stream_sample + at(3.75 if kind == Kind.BODY else 7.5)
        retry = m.decide(end-m.lead)
    assert retry is not None and m.can_key(retry)
    # Row 28: off a long crossing the unread head draws the waiting bytes.
    assert (retry.kind, retry.status, retry.state, retry.stream_sample) == (
        Kind.BODY, 0 if requester is unoffered and kind == Kind.BODY else 0x40,
        State.IRS_BREAKIN, end)
    m.keyed()
    rx.note_emission(Emission(Kind.BODY, Role.ISS, end, .796, packet_reply=True))
    short = step(m, rx, 'V27', retry)
    assert (short.kind, short.value) == (Kind.SHORT, 13)
    short = step(m, rx, 'X27', short)
    assert (short.kind, short.value) == (Kind.SHORT, 60)
    assert step(m, rx, 'U27', short).kind == Kind.LONG


def test_legacy_body_request_keeps_its_first_data_key_on_our_raster():
    m, _, rx, request = unoffered(breakin='body')
    onset = request.stream_sample + at(.950)
    hear(m, rx, word('V27', onset, extent=.245, responds_to=None).observation)
    data = m.decide(onset + at(.275))
    assert data is not None and data.kind == Kind.BODY and data.payload
    assert data.stream_sample == request.stream_sample + at(1.250)


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.NORMAL])
def test_w27_answers_the_offered_turn_body_with_a_normal_short(kind):
    m, a, rx, request = offered(kind)
    assert 'W27' in m.expected_words()
    normal = step(m, rx, 'W27', request)
    assert (normal.kind, normal.status, normal.header) == (Kind.NORMAL, 1, 'A')
    assert normal.payload and a.tx_acked_bytes == 0
    assert not any(e['event'] == 'handback-offer' for e in m.link_events)
    # The grant word again repeats the packet (k0003 1526.161).
    repeat = step(m, rx, 'W27', normal)
    assert (repeat.kind, repeat.status, repeat.payload, repeat.header) == (
        Kind.NORMAL, normal.status, normal.payload, 'B')
    assert a.tx_acked_bytes == 0


def offered_driver(monkeypatch, name, *, holdback=0., lead=.025, read_cost=.004,
                   requester=offered, sequence=False, managed=False, tx_outdir=None):
    m, a, rx, request = requester(prekey_lead=lead, managed_application=managed)
    onset = request.stream_sample + at(.924)
    due = request.stream_sample + at(1.25)
    names = (name, 'X27', 'U27') if sequence else (name,)
    audio = np.zeros(due + (len(names)-1)*at(1.25)
                     + at(3.38 if sequence and tx_outdir is not None else .1), np.float32)
    for index, answer in enumerate(names):
        start = onset + index*at(1.25)
        wave = stock.word(answer)
        audio[start:start+len(wave)] = wave
    stream = Stream(audio)
    stream.pos = request.stream_sample + at(.796)
    stream.holdback = at(holdback)
    stream.wall = stream.pos + stream.holdback
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice = at(min(.037, lead-.010))
    stream.clamp_late = lambda target: max(0, stream.sample_now()+stream.key_notice-target)
    take = stream.take_until

    def capture(end):
        part = take(end)
        stream.wall = max(stream.wall, stream.pos+stream.holdback)
        return part

    stream.take_until = capture
    tx = Tx(stream)
    if tx_outdir is not None:
        seed = tx
        rig = SimpleNamespace(ptt=lambda down: None, key_failure=lambda: None)
        tx = onair.RadioTx(rig, transmit=True, outdir=tx_outdir,
                           settle=seed.settle, record_audio=False)
        tx.live, tx.sessrx = stream, seed.sessrx
        tx.p4_probe = seed.p4_probe
        tx.p4_link_options = seed.p4_link_options
        tx.p4_link_host, tx.p4_link_mail = seed.p4_link_host, seed.p4_link_mail
        tx.admissions = []
        stream.samples = len(audio)
        stream.wait_until = lambda end: setattr(stream, 'wall', max(stream.wall, end))
        stream.flush_to = lambda end: setattr(stream, 'pos', max(stream.pos, end))

        def enqueue(waveform, *, at, settle, key, max_key, admit=None):
            if admit is not None:
                admit()
            assert tx._drained is not None
            assert stream.clamp_late(at) == 0
            tx.admissions.append((at, stream.pos, stream.sample_now(), tx.p4_tx_capture_end))
            key(True)
            stream.keyed_at = at-round(settle*FS)
            stream.keyed_s = settle+len(waveform)/FS
            key(False)
            return at, at+len(waveform)

        stream.transmit = enqueue
    tx.sessrx.p4 = rx
    rx.registrations.clear()
    tx.p4_link_host.arq = a
    tx.p4_probe.peer_breakin = True
    tx.p4_probe.emissions = []
    tx.p4_link_options.p4_link_timeout = (len(audio)-stream.pos)/FS
    tx.p4_link_options.p4_data = 'long'
    read = rx.read_window
    reads = []

    def timed(*args, **kwargs):
        start = stream.sample_now()
        independent = rx._watch_read_generation is not None
        records = read(*args, **kwargs)
        stream.wall = stream.sample_now()+at(read_cost)
        if not independent:
            reads.append((start, stream.sample_now()))
        return records

    monkeypatch.setattr(rx, 'read_window', timed)
    monkeypatch.setattr(onair, '_prekey_lead', lambda *args: at(lead))
    monkeypatch.setattr(p4turn, 'P4Turn', lambda *args, **kwargs: m)
    emit = tx._tx

    def transmit(waveform, label):
        emit(waveform, label)
        if not tx.refused:
            stream.pos = max(stream.pos, tx.tx_end)
            stream.wall = max(stream.wall, stream.pos)

    tx._tx = transmit
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        0, at(1.25), 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    head = next(e for e in tx.p4_probe.heard if e.get('word') == name
                and abs(e['onset_sample']-onset) < at(.02))
    onset = head['onset_sample']
    due = request.stream_sample+at(1.25)
    return tx, m, onset, due, reads


@pytest.mark.parametrize('name', ['V27', 'W27'])
def test_offered_turn_driver_admits_the_prepared_continuation_in_its_slot(monkeypatch, name):
    tx, m, onset, due, _ = offered_driver(monkeypatch, name)
    keys = tapes.keyed(tx.p4_probe)
    assert len(keys) == 1
    keyed, = keys
    assert any(e.get('word') == name and not e['provisional'] for e in tx.p4_probe.heard)
    assert abs(keyed['at']-due) < at(.005)
    if name == 'W27':
        assert (keyed['kind'], keyed['status'], keyed['state']) == (
            Kind.NORMAL, 1, State.ISS_DATA)
        payload = bytes.fromhex(keyed['payload'])
        assert payload
        waveform = p4shorttx.short_packet(payload, 1, header='A')
        assert keyed['waveform_sha256'] == fingerprint(waveform)
    else:
        assert (keyed['kind'], keyed['value'], keyed['state']) == (
            Kind.SHORT, 13, State.ISS_LADDER)
    assert not [e for e in tx.p4_probe.link_events if e['event'] == 'Refused']
    assert m.outbox.arq.tx_acked_bytes == 0


@pytest.mark.parametrize('name,requester', [('V27', offered), ('W27', offered),
                                           ('V27', unoffered)])
def test_25ms_read_deadline_keys_v13_on_a_provisional_v27_and_no_off_grid_request(
        monkeypatch, name, requester):
    tx, m, onset, due, reads = offered_driver(
        monkeypatch, name, holdback=.0191, lead=.049, read_cost=.025,
        requester=requester)
    deadline = due-at(.049)
    decisions = [e for e in tx.p4_probe.link_events if e['event'] == 'Decision'
                 and abs(e['at']-onset) < at(.02)]
    assert decisions
    decision = decisions[0]
    assert abs(decision['nominal_due']-due) <= 1
    assert decision['now_sample'] <= deadline
    assert decision['proposed_at'] is not None
    assert abs(decision['proposed_at']-due) <= 1
    assert reads and all(start >= deadline for start, end in reads)
    keys = tapes.keyed(tx.p4_probe)
    if name == 'V27':
        # S2 112.733, 113.060: the grant ends 60 ms before the first short,
        # which keys in that slot on the provisional read.
        keyed, = keys
        assert (keyed['kind'], keyed['value']) == (Kind.SHORT, 13)
        assert abs(keyed['at']-due) <= 1
        assert m.outbox.arq.tx_acked_bytes == 0
        return
    if requester is offered:
        # The unconfirmed word cannot move the long grid. This replay ends
        # before its next valid slot, so the prepared body is refused.
        assert not keys
        refusals = [e for e in tx.p4_probe.link_events if e['event'] == 'Refused']
        assert len(refusals) == 1 and refusals[0]['reason'] == 'deadline'
        assert abs(refusals[0]['at']-due) <= 1
        # The whole word was read in its slot, so the turn is ours all the same.
        turn, = [e for e in m.link_events if e['event'] == 'turn']
        assert turn['word'] == 'W27' and abs(turn['at']-onset) <= at(.02)
    else:
        keyed, = keys
        # The peer packet watch remains live while its word is unconfirmed.
        # A body repeat would cross that incumbent's next short packet.
        assert (keyed['kind'], keyed['word'], keyed['state']) == (
            Kind.WORD, 'Y27', State.IRS_BREAKIN)
        assert abs(keyed['at']-due) <= 1
        assert not [e for e in tx.p4_probe.link_events if e['event'] == 'Refused']
        assert not any(e['event'] == 'turn' for e in m.link_events)
    assert m.outbox.arq.tx_acked_bytes == 0


@pytest.mark.parametrize('holdback', [0., .0191])
@pytest.mark.parametrize('requester', [offered, unoffered])
@pytest.mark.parametrize('managed', [False, True])
def test_offered_turn_driver_admits_the_complete_prepared_ladder(
        monkeypatch, tmp_path, requester, holdback, managed):
    tx, m, _, due, _ = offered_driver(
        monkeypatch, 'V27', holdback=holdback, requester=requester, sequence=True,
        managed=managed, tx_outdir=tmp_path)
    keys = tapes.keyed(tx.p4_probe)
    assert [(k['kind'], k['value']) for k in keys] == [
        (Kind.SHORT, 13), (Kind.SHORT, 60), (Kind.LONG, None)]
    for index, keyed in enumerate(keys):
        assert abs(keyed['at']-due-index*at(1.25)) < at(.005)
        waveform = (p4robusttx.robust_short(keyed['value'], keyed['header'], fs=FS)
                    if keyed['kind'] == Kind.SHORT else
                    p4robustlongtx.robust_long(bytes.fromhex(keyed['payload']),
                                              keyed['status'], keyed['level'], fs=FS))
        assert keyed['waveform_sha256'] == fingerprint(waveform)
        admissions = [e for e in tx.p4_probe.link_events
                      if e['event'] == 'KeyAdmission' and e['at'] == keyed['at']]
        assert len(admissions) == 1
        assert admissions[0]['now_sample'] <= admissions[0]['admission_at']
        actual, capture_end, now, reserved_end = tx.admissions[index]
        assert actual == keyed['at']
        assert capture_end <= reserved_end == actual-at(.025)-at(holdback)
        assert now <= admissions[0]['admission_at']
    assert len(tx.admissions) == 3
    assert not [e for e in tx.p4_probe.link_events if e['event'] == 'Refused']
    assert m.outbox.arq.tx_acked_bytes == 0


@pytest.mark.parametrize('name', ['V27', 'W27'])
@pytest.mark.parametrize('requester', [offered, unoffered])
def test_late_offered_turn_confirmation_cannot_roll_a_cycle(name, requester):
    m, _, rx, request = requester(prekey_lead=.049)
    onset = request.stream_sample + at(.924)
    due = request.stream_sample+at(1.25)
    reg = rx.register(word(name, onset, extent=.245, responds_to=None).observation)
    m.observe(reg, now=due-m.lead+FS//1000+1)
    if name == 'W27':
        assert not any(e['event'] == 'turn' for e in m.link_events)
        assert m._next is None
        return
    # A V27 grant read after its slot is the grant all the same: the gateway
    # keeps V27 on its raster and the first packet goes a cycle later
    # (K4MSU-80 12-12 02:35Z: V27 at 49.114 and 34 more at 1.25 s).
    assert any(e['event'] == 'turn' for e in m.link_events)
    assert m._next.state != State.IRS_BREAKIN and m._next.stream_sample == due+at(1.25)


@pytest.mark.parametrize('name', ['V27', 'W27'])
@pytest.mark.parametrize('kind', [Kind.LONG, Kind.NORMAL])
@pytest.mark.parametrize('restored', [False, True])
def test_offered_turn_waveforms_are_reachable_before_the_answer(name, kind, restored):
    m, _, rx, request = offered(kind)
    if restored:
        m.data_kind = Kind.BODY
        m.ladder = ()
    prepared = p4waveforms.reachable_keys(m)
    continuation = step(m, rx, name, request)
    key = p4waveforms.cache_key(
        continuation.kind, continuation.word, continuation.value, continuation.header,
        continuation.payload, continuation.status, continuation.repeat,
        continuation.chirp_slot, continuation.level)
    assert key in prepared


@pytest.mark.parametrize('restored', [False, True])
def test_unoffered_v27_ladder_is_prepared_before_the_answer(restored):
    m, _, rx, request = unoffered()
    if restored:
        m.data_kind = Kind.BODY
        m.ladder = ()
    prepared = p4waveforms.reachable_keys(m)
    continuation = step(m, rx, 'V27', request)
    assert p4waveforms.cache_key(Kind.SHORT, value=continuation.value,
                                header=continuation.header) in prepared


@pytest.mark.parametrize('name', ['V27', 'W27'])
@pytest.mark.parametrize('requester', [offered, unoffered])
@pytest.mark.parametrize('case', ['partial', 'weak', 'unexpected', 'duplicate',
                                 'expired', 'unrelated', 'off-carrier', 'off-slot',
                                 'packet-span', 'unsupported-span', 'revoked', 'peer-watch'])
def test_offered_turn_answer_requires_a_full_owned_bare_word(name, requester, case):
    m, _, _, request = requester()
    reg = word(name, request.stream_sample + at(.924), extent=.245,
               responds_to=request.stream_sample)
    obs = replace(reg.observation, provisional=case == 'partial', weak=case == 'weak',
                  unexpected=case == 'unexpected')
    if case == 'off-carrier':
        obs = replace(obs, cfo_hz=113.)
    if case == 'off-slot':
        obs = replace(obs, stream_sample=obs.stream_sample + at(.1))
    if case == 'packet-span':
        obs = replace(obs, extent_s=.8)
    if case == 'unsupported-span':
        obs = replace(obs, extent_s=None)
    reg = replace(reg, observation=obs,
                  outcome={'duplicate': Registered.DUPLICATE,
                           'expired': Registered.EXPIRED}.get(case, Registered.NEW),
                  responds_to=-1 if case == 'unrelated' else request.stream_sample,
                  response_generation=7 if case == 'revoked' else None,
                  peer_watch_generation=7 if case == 'peer-watch' else None)
    m.observe(reg, now=obs.stream_sample + at(.245))
    if case == 'partial' and name == 'V27':
        # S2 112.733: the grant ends 60 ms before v13, which keys on this read.
        assert m.grant_unconfirmed() and m._next.state == State.ISS_LADDER
        return
    assert not any(e['event'] == 'turn' for e in m.link_events)
    assert m._next is None or m._next.state != State.ISS_LADDER


@pytest.mark.parametrize('counter', [0, 1, 3])
@pytest.mark.parametrize('queued', [False, True])
def test_stock_bare_v27_after_incomplete_greeting_keeps_answering(
        counter, queued):
    """Neither an empty queue nor gated setup bytes justify taking a mail turn."""
    m, a = machine(role='irs', data='long', breakin='stock', managed_application=True)
    ack = propose_ack(m, ack_frame(FS, b'greeting', counter))
    m.keyed()
    assert ack.peer_control is None
    if queued:
        a.on_host_data(b'waiting for prompt')
        m.allow_breakin = False
    onset = ack.stream_sample + at(.924)
    m.observe(word('V27', onset, extent=.245, responds_to=ack.stream_sample),
              now=onset + at(.245))
    assert m.state == State.IRS_ANSWER
    due = ack.stream_sample + at(1.25)
    reply = m.decide(due-m.lead)
    assert reply is None or reply.kind == Kind.WORD
    assert m.state == State.IRS_ANSWER
    assert not any(e['event'] == 'handback-seed' for e in m.link_events)
    assert not any(e['event'] == 'handback-offer' for e in m.link_events)


def test_gateway_body_is_empty_and_leaves_inflight_bytes_alone():
    """Paper arm C asks with an empty body; bytes already lent stay lent."""
    m, a = machine(role='irs', data='long', breakin='stock', managed_application=True)
    ack = propose_ack(m, ack_frame(FS, b'greeting', 1))
    m.keyed()
    a.on_host_data(b'already lent')
    inflight = m.outbox.transfer(31)
    a.on_host_data(b'queued next')
    queued = bytes(a._outbuf)
    onset = ack.stream_sample + at(.924)
    with patch.object(m.outbox, 'transfer', side_effect=AssertionError('double transfer')):
        m.observe(word('V27', onset, extent=.245, responds_to=ack.stream_sample),
                  now=onset + at(.245))
    due = ack.stream_sample + at(1.25)
    reply = m.decide(due-m.lead)
    assert (reply.kind, reply.status, reply.state, reply.stream_sample,
            reply.payload) == (Kind.BODY, 0x40, State.IRS_BREAKIN, due, b'')
    assert m.outbox.inflight == inflight
    assert bytes(a._outbuf) == queued


class NoCache:
    def __contains__(self, key):
        return False

    def __setitem__(self, key, value):
        pass


def replay(name, stop, queued=None, unread_normal_at=None):
    capture = OPERATOR_DATA / 'captures' / CAPTURES[name]
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    config = {k: v for k, v in recorded['config'].items() if k.startswith('p4_')}
    if unread_normal_at is not None:
        assert any(e['event'] == 'Decision' and e.get('decode_resolution') == 'never_decoded'
                   and abs(e['at'] - unread_normal_at) < at(.02)
                   for e in recorded['link_events'])
    tape = tapes.tape
    with (patch.dict(tapes.CAPTURES, {name: CAPTURES[name]}),
          patch.object(tapes, '_cache', NoCache()),
          patch.object(tapes, 'tape', lambda path: tape(path)[:at(stop)])):
        return tapes.replay(name, queued=queued, unread_normal_at=unread_normal_at,
                            **config)


def test_k4msu_2987032f_replay_through_the_first_divergent_key():
    capture = CAPTURES['k4msu']
    log_path = require_one_input(OPERATOR_DATA / 'working' / capture, 'pactor*.log')
    lines = [line.split(': ', 1)[1] for line in require_input(log_path).read_text().splitlines()
             if line.startswith(('mail: we said: ', 'mail: we queued: '))]
    assert lines
    probe = replay('k4msu', 88.20, queued=(83.2, ('\r'.join(lines) + '\r').encode('ascii')))
    keys = tapes.keyed(probe, 86.8)
    request, short = keys
    assert (request['kind'], request['status'], request['state']) == (
        Kind.BODY, 0x40, State.IRS_BREAKIN)
    assert abs(request['at'] / FS - 86.907854) < .001
    replies = [e for e in probe.heard if e.get('word') == 'V27'
               and not e['provisional'] and abs(e['onset_sample'] / FS - 87.858) < .01]
    assert replies
    assert (short['kind'], short['value'], short['state']) == (
        Kind.SHORT, 13, State.ISS_LADDER)
    assert abs(short['at'] - request['at'] - at(1.25)) <= 1
    assert not any(e['event'] == 'data-ack' for e in probe.link_events)


@pytest.mark.parametrize('name,onset', [('ve3kpg', 45.365), ('ws8eoc', 24.113),
                                      ('ws8eoc-1127', 25.360)])
def test_greeting_replays_with_empty_queue_keep_answering_bare_v27(name, onset):
    """An IRS word alone cannot manufacture a reason to take the mail turn."""
    probe = replay(name, onset + 1.00)
    assert any(e.get('word') == 'V27' and not e['provisional']
               and abs(e['onset_sample'] / FS - onset) < .015 for e in probe.heard)
    keys = tapes.keyed(probe, onset)
    assert keys and all(e['kind'] == Kind.WORD and e['state'] == State.IRS_ANSWER for e in keys)
    assert not any(e['event'] == 'handback-seed' for e in probe.link_events)
    assert not any(e['event'] == 'handback-offer' for e in probe.link_events)


@pytest.mark.parametrize('name,request_at,answer_at', [
    ('ve3kpg-standing', 35.687, 36.611),
    # The declared replay clock is about 14 ms ahead of the live arm here.
    ('ws8eoc-standing', 40.688, 41.614),
])
def test_standing_v27_replays_stop_at_the_first_v13_after_our_request(
        name, request_at, answer_at):
    capture = CAPTURES[name]
    log_path = require_one_input(OPERATOR_DATA / 'working' / capture, 'pactor*.log')
    lines = [line.split(': ', 1)[1] for line in require_input(log_path).read_text().splitlines()
             if line.startswith(('mail: we said: ', 'mail: we queued: '))]
    assert lines
    # WS8EOC's c3 copies at 36.012 and 38.512 are fill behind the extension
    # prefix; the flight acknowledged them with the proposal queued.
    with unasked(*{'ws8eoc-standing': (36.938, 39.438)}.get(name, ())):
        probe = replay(name, answer_at + .34,
                       queued=(34.6, ('\r'.join(lines) + '\r').encode('ascii')))
    request, short = tapes.keyed(probe, request_at - .05)
    assert (request['kind'], request['status'], request['payload'], request['state']) == (
        Kind.BODY, 0x40, '', State.IRS_BREAKIN)
    assert abs(request['at'] / FS - request_at) < .015
    assert not any(e.get('status', 0) & 0x40 for e in probe.heard
                   if e.get('status') is not None)
    turn, = [e for e in probe.link_events if e['event'] == 'turn']
    assert turn['responds_to'] == request['at']
    assert abs(turn['at'] / FS - answer_at) < .015
    # The turn is taken on the word's first read; WS8EOC's replay ends before
    # its last symbol is in.
    replies = [e for e in probe.heard if e.get('word') == 'V27'
               and e['onset_sample'] == turn['at']]
    assert replies
    reply = replies[0]
    assert abs((reply['onset_sample'] - request['at']) / FS - .924) < .015
    assert (short['kind'], short['value'], short['state']) == (
        Kind.SHORT, 13, State.ISS_LADDER)
    assert abs(short['at'] - request['at'] - at(1.25)) <= 1


def test_turn_waveform_reference_rejects_changed_block():
    wave = p4breakintx.changeover_packet(b'', 0x40, word='Y27')
    reference = fingerprint(wave)
    changed = wave.copy()
    start = max(0, int(np.argmax(np.abs(changed))) - 24)
    changed[start:start + 48] *= 1.001
    assert fingerprint(changed) != reference
