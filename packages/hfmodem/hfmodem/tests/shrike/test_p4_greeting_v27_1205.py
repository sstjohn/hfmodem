# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Partial greetings and late standing-word confirmations, 05:38Z WS8EOC."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike.p4observation import Kind, Observation, Registered
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.shrike.test_p4_client_turn_1125 import STOCK, SID
from hfmodem.tests.shrike.test_p4_greeting_resegment_1010 import packet
from hfmodem.tests.shrike.test_p4_v27_turn_1204 import key
from hfmodem.winlink import B2FSession, MailClient

BANNER = b'RMS Trimode 1.4.4.0\r\nW9SSJ has '
REMAINDER = b'115 daily minutes remaining with WS8EOC '
ONSETS = (737032, 797150, 857018, 917015, 977012, 1037012, 1097010,
          1157013, 1217017, 1277038, 1337023, 1397022, 1457013,
          1517245, 1577020, 1637023, 1697028, 1757005)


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
    reg = rx.register(word('V27', ONSETS[0], extent=.243, responds_to=None).observation)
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
def test_eighteen_physical_words_confirm_after_repeat_once_without_mail_credit(control):
    m, a, rx, mail, delivered = setup(control)
    origin = m.last
    first(m, rx)
    for i, onset in enumerate(ONSETS[1:], 1):
        reg = provisional(m, rx, onset, 808239+(i-1)*60000)
        m.silence(812894+(i-1)*60000-m.lead)
        repeated = key(m, rx, 812894+(i-1)*60000)
        assert not repeated.current_slot_accepted
        assert repeated.ack_identity is None
        refined = confirm(m, rx, reg, 824635+(i-1)*60000)
        assert len(m._held_v27_run) == i+1
        m.observe(rx.register(refined.observation), now=824636+(i-1)*60000)
        assert len(m._held_v27_run) == i+1
    assert m._held_v27_run == list(ONSETS)
    blocked = [e for e in m.link_events if e['event'] == 'standing-v27-blocked']
    assert len(blocked) == 1
    assert blocked[0] == dict(event='standing-v27-blocked', at=797150,
        reason='standing V27; greeting incomplete; no eligible reply', copies=2,
        answer_at=752894, answer_origin=origin.stream_sample,
        accepted_target=origin.accepted_target, peer_control=origin.peer_control,
        receive_epoch=m._receive_epoch, application_deadline=120.)
    assert b''.join(delivered) == BANNER+(b'' if control else REMAINDER)
    assert mail.session.stage == 'awaiting greeting' and not mail.session.sent_text
    assert not mail.session.proposals and a.tx_acked_bytes == 0
    assert m.state == State.IRS_ANSWER and m.close_context is None and not m.app_done
    assert not any(e['event'] == 'turn' for e in m.link_events)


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
    assert (proposal.kind, proposal.purpose, proposal.status) == (Kind.BODY, 'gateway-irs', 0x40)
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
    for frame in row['frames']:
        onset = frame['onset_sample']
        reg = packet(Kind(frame['kind']), onset/FS, frame['status'], bytes.fromhex(frame['data']))
        m.observe(reg, now=onset+41000)
        answer = m.decide(onset+44448-m.lead)
        assert answer is not None and m.can_key(answer)
        # A late read may retain the original accepted_target on its repeat.
        # Compare the source identity to the actual keyed ACK, not a new target.
        recorded = next(e for e in row['keys']
                        if e['ack_identity'] == [frame['status'], frame['data']])
        assert answer.word == recorded['word']
        assert answer.ack_identity == (frame['status'], bytes.fromhex(frame['data']))
        m.keyed()
    actual = b''.join(delivered)
    assert len(actual) == row['source_length']
    assert actual == bytes.fromhex(row['source_hex'])
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('change', ['drained', 'gated', 'epoch', 'crossing-long', 'short-refinement', 'authority'])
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
    if change == 'drained':
        a._outbuf.clear()
    elif change == 'gated':
        m.allow_breakin = False
    elif change == 'epoch':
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
    assert m.state == State.IRS_ANSWER and m.close_context is None
