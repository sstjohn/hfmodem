# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Partial greetings and late standing-word confirmations, 05:38Z WS8EOC."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.shrike.test_p4_client_turn_1125 import STOCK, SID
from hfmodem.tests.shrike.test_p4_greeting_resegment_1010 import packet
from hfmodem.tests.shrike.test_p4_v27_turn_1204 import key
from hfmodem.winlink import B2FSession, MailClient

BANNER = b'RMS Trimode 1.4.4.0\r\nW9SSJ has '
REMAINDER = b'115 daily minutes remaining with WS8EOC '
FIRST_V27 = 737032


def setup(control=False):
    m, a = machine(role='irs', data='long', managed_application=True,
                   prekey_lead=.025, wall_clock=lambda: 0., **STOCK)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    delivered = []
    mail = MailClient(B2FSession('W9SSJ', target='WS8EOC'), a.on_host_data)
    def deliver(data):
        delivered.append(data)
        mail.on_link_data(data)
    m.adapter.host = SimpleNamespace(deliver=deliver, supervisor=lambda *args: None)
    mail.link_up()
    m.allow_breakin = False
    m.update_application_progress(120.)
    for kind, onset, status, data in [(Kind.BODY, 528473, 0, BANNER),
                                      (Kind.NORMAL, 648446, 1, REMAINDER)]:
        if control and kind == Kind.NORMAL:
            continue
        if kind == Kind.BODY:
            m.observe(rx.register(word('Y27', onset, extent=.8, responds_to=None).observation),
                      now=onset+12000)
        obs = packet(kind, onset/FS, status, data).observation
        m.observe(rx.register(obs), now=onset+41000)
        key(m, rx, onset+44448)
    if control:
        # Same timing, but the run follows v60/U27 instead of normal/V27.
        obs = Observation(Kind.SHORT, FS, 0, 648446, 648446, .758, 0., .6,
                          value=60, header='A', placed=True, walsh_peak=64)
        m.observe(rx.register(obs), now=689446)
        key(m, rx, 692894)
    return m, a, rx, mail, delivered


def first(m, rx):
    reg = rx.register(word('V27', FIRST_V27, extent=.243, responds_to=None).observation)
    m.observe(reg, now=749730)
    m.silence(752894-m.lead)
    key(m, rx, 752894)


def provisional(m, rx, onset=797150, now=808239, *, lease=False):
    reg = rx.register(word('V27', onset, partial=True, responds_to=None).observation)
    if lease:
        owner = P4Receiver(FS, admitted=True, breakin=True)
        owner.train_lease = SimpleNamespace(generation=123, active=m.last.stream_sample)
        reg = replace(reg, responds_to=m.last.stream_sample, response_generation=123, response_owner=owner)
    m.observe(reg, now=now)
    return reg


def confirm(m, rx, reg, now=824635, **changes):
    obs = replace(reg.observation, provisional=False, extent_s=.243, **changes)
    refined = rx.register(obs)
    m.observe(refined, now=now)
    return refined


@pytest.mark.parametrize('control', [False, True])
def test_the_second_physical_word_brings_back_our_ladder_without_mail_credit(control):
    # Live, eighteen copies drew U27 while the greeting waited, then the link closed.
    m, a, rx, mail, delivered = setup(control)
    first(m, rx)
    reg = provisional(m, rx)
    m.silence(812894-m.lead)
    key(m, rx, 812894)
    confirm(m, rx, reg)
    request = m.decide(872894-m.lead)
    # Class B, row 46 / W05 05:24Z (2d6917fd8): the V27 run establishes
    # the peer's receiver turn; an empty sender starts idle v13, not a
    # fresh empty request.
    assert (request.kind, request.value, request.payload, m.state) == (
        Kind.SHORT, 13, b'', State.ISS_LADDER)
    assert request.stream_sample == 872894 and m.can_key(request)
    assert not any(e['event'] == 'standing-v27-blocked' for e in m.link_events)
    assert b''.join(delivered) == BANNER+(b'' if control else REMAINDER)
    assert mail.session.stage == 'awaiting greeting' and not mail.session.sent_text
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('control', [False, True])
@pytest.mark.parametrize('confirmed_at,due', [(824635, 872894), (882000, 932894)])
def test_late_confirmation_with_eligible_output_uses_next_legal_slot(control, confirmed_at, due):
    m, a, rx, _, _ = setup(control)
    first(m, rx)
    reg = provisional(m, rx)
    m.silence(812894-m.lead)
    key(m, rx, 812894)
    m.allow_breakin = True
    a.on_host_data(SID)
    confirm(m, rx, reg, now=confirmed_at)
    proposal = m.decide(due-m.lead)
    assert proposal is not None and proposal.stream_sample == due
    # Class B, row 46 / W05 05:24Z (2d6917fd8): the confirmed run brings
    # back our sender, whose data turn opens on the ladder's v13.
    assert (proposal.kind, proposal.value, m.state) == (Kind.SHORT, 13, State.ISS_LADDER)
    assert proposal.control_run is not None and m.can_key(proposal)
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('change', ['short', 'carrier', 'packet', 'epoch', 'authority'])
@pytest.mark.parametrize('control', [False, True])
def test_late_confirmation_requires_original_authority_and_unbroken_evidence(change, control):
    m, a, rx, _, _ = setup(control)
    first(m, rx)
    reg = provisional(m, rx, lease=change == 'authority')
    m.silence(812894-m.lead)
    key(m, rx, 812894)
    if change == 'packet':
        obs = Observation(Kind.LONG, FS, 0, 810000, 810000, 3.3, 0., .6,
                          provisional=True, placed=True)
        m.observe(rx.register(obs), now=820000)
    elif change == 'epoch':
        m._close_receive_epoch('test turn')
        m._open_receive_epoch(820000)
    elif change == 'authority':
        reg.response_owner.revoke_train()
    changes = dict(extent_s=.230) if change == 'short' else dict(cfo_hz=113.) if change == 'carrier' else {}
    obs = replace(reg.observation, provisional=False, extent_s=.243)
    obs = replace(obs, **changes)
    m.allow_breakin = True
    a.on_host_data(SID)
    m.observe(rx.register(obs), now=824635)
    assert len(m._held_v27_run) < 2
    assert m._next is None or m._next.kind == Kind.WORD
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('index', range(6))
def test_recorded_source_fields_reach_application_without_counter_or_extension_loss(index):
    import json
    from pathlib import Path
    rows = json.loads((Path(__file__).with_name('fixtures') /
                       'p4-greeting-v27-1205/packets.json').read_text())
    row = rows[index]
    m, a = machine(role='irs', data='long', managed_application=True,
                   prekey_lead=.025, **STOCK)
    m.allow_breakin = False
    delivered = []
    m.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    words = []
    for frame in row['frames']:
        onset = frame['onset_sample']
        reg = packet(Kind(frame['kind']), onset/FS, frame['status'], bytes.fromhex(frame['data']))
        m.observe(reg, now=onset+41000)
        answer = m.decide(onset+44448-m.lead)
        assert answer is not None and m.can_key(answer)
        assert answer.ack_identity == (frame['status'], bytes.fromhex(frame['data']))
        words.append(answer.word)
        m.keyed()
    # Class B / rule 3, KB5LZK 05:33Z and WS8EOC-80 12-17
    # 14:14:47Z: only distinct identities change the taking word.
    assert words == [
        ['X27', 'V27'], ['X27', 'V27'], ['X27', 'V27', 'X27', 'V27'],
        ['X27', 'V27', 'V27', 'X27', 'V27', 'V27', 'V27'],
        ['X27', 'X27'], ['X27', 'V27', 'V27', 'X27', 'V27'],
    ][index]
    actual = b''.join(delivered)
    assert len(actual) == row['source_length']
    assert actual == bytes.fromhex(row['source_hex'])
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('change', ['epoch', 'crossing-long', 'short-refinement', 'authority'])
@pytest.mark.parametrize('control', [False, True])
def test_late_prepared_request_remains_revocable_until_key(change, control):
    m, a, rx, _, _ = setup(control)
    first(m, rx)
    reg = provisional(m, rx, lease=change == 'authority')
    m.silence(812894-m.lead)
    key(m, rx, 812894)
    m.allow_breakin = True
    a.on_host_data(SID)
    refined = confirm(m, rx, reg)
    request = m._next
    assert request is not None and m.can_key(request)
    waiting = bytes(a._buffer_raw)
    if change == 'epoch':
        m._close_receive_epoch('test turn')
        m._open_receive_epoch(828446)
    elif change == 'authority':
        reg.response_owner.revoke_train()
    elif change == 'crossing-long':
        obs = Observation(Kind.LONG, FS, 0, 828446, 828446, 3.3, 0., .6,
                          provisional=True, placed=True)
        m.observe(rx.register(obs), now=860000)
    else:
        m.observe(rx.register(replace(refined.observation, extent_s=.230)), now=860000)
    assert not m.can_key(request)
    assert a.tx_acked_bytes == 0
    # Rows 26/46: only the V27 run hands us the turn. A run disqualified
    # before its key leaves us the receiver we were, our bytes still queued.
    assert m.state == State.IRS_ANSWER and m.close_context is None
    assert waiting and bytes(a._buffer_raw) == waiting and not m.outbox.inflight
