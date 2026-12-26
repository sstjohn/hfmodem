# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Calling-frequency opening: KE8PLM postmortem and P1 R08 Q/TL/QSYR."""
import pytest

from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_vchat import Desk, Host


def caller(*, readiness="<AWQ>"):
    desk = Desk(loc='EN63bb', **{
        'CONNECT W9SSJ KE8PLM': ['OK', 'CONNECTED W9SSJ KE8PLM 500', 'SN -2.4']})
    if readiness is not None:
        def connected():
            desk.host.data.incoming.append(v.frame_message(readiness))
            return ['OK', 'CONNECTED W9SSJ KE8PLM 500', 'SN -2.4']
        desk.host.replies['CONNECT W9SSJ KE8PLM'] = connected
    return desk


def test_default_cf_call_invites_free_slot_then_opens_only_after_qsyr():
    desk = caller()
    desk.hear('CQFRAME K7QB-1 500')
    sent_on = []
    def reply(data):
        sent_on.append((desk.flow.dial, data))
        desk.host.lines('BUFFER 0')
        if data == v.frame_message('<TL>'):
            desk.host.data.incoming.append(v.frame_message('<QSYR>'))
    desk.host.data.respond = reply
    desk.do('/call KE8PLM')
    target = v.slot_frequency(20, 2)
    assert sent_on == [
        (14_105_000, v.frame_message('<QSYF>000014103500</QSYF>')),
        (target, v.frame_message('<TL>')),
        (target, v.frame_message('de W9SSJ <R-02>')),
        (target, v.frame_message('<LOC:EN63bb>')),
    ]
    assert desk.tunes == [target] and desk.session.slot == 2
    assert not desk.kinds('error')


def test_dec19_kq4qwh_q_peer_that_stays_on_cf_brings_us_back_with_the_link_kept():
    # 20261219T160950407985Z: RX <Q> 16:28:44; our QSYF acked 16:29:18 after VARA
    # retries; we moved to 14104.25 and queued <TL> there, never acknowledged, while
    # KQ4QWH idled on CF until the link dropped at 16:30:32.
    desk = caller(readiness='<Q>')
    sent_on = []
    def peer(data):
        sent_on.append((desk.flow.dial, data))
        if desk.flow.dial == v.CALLING_HZ[20]:
            desk.host.lines('BUFFER 0')
    desk.host.data.respond = peer
    start = desk.host.now
    desk.do('/call KE8PLM')
    slot1 = v.slot_frequency(20, 1)
    assert sent_on == [(v.CALLING_HZ[20], v.frame_message('<QSYF>000014104250</QSYF>')),
                       (slot1, v.frame_message('<TL>'))]
    assert desk.tunes == [slot1, v.CALLING_HZ[20]] and desk.flow.dial == v.CALLING_HZ[20]
    assert desk.host.now - start < v.QSY_BACK_S + 5
    assert desk.host.client.connected and desk.flow.state is v.State.CONNECTED
    assert 'error: nothing heard on 14104.250; back on 14105.000' in desk.said


def test_explicit_cf_call_keeps_plain_cf_chat():
    desk = caller()
    desk.do('/call KE8PLM cf')
    assert desk.texts == [] and desk.tunes == []
    assert desk.session.steps is None
    desk.do('hello')
    assert desk.texts[-1] == '6 hello\n'


@pytest.mark.parametrize('stalled', ['delivery', 'qsyr', 'snr'])
def test_auto_qsy_yields_to_operator_at_every_peer_wait(stalled):
    desk = caller()
    if stalled == 'delivery':
        desk.host.data.respond = lambda data: None
    elif stalled == 'snr':
        desk.host.replies['CONNECT W9SSJ KE8PLM'] = lambda: (
            desk.host.data.incoming.append(v.frame_message('<AWQ>')) or
            ['OK', 'CONNECTED W9SSJ KE8PLM 500'])
        def reply(data):
            desk.host.lines('BUFFER 0')
            if data == v.frame_message('<TL>'):
                desk.host.data.incoming.append(v.frame_message('<QSYR>'))
        desk.host.data.respond = reply
    began = desk.host.now
    desk.session.command('/call KE8PLM')
    for _ in range(10):
        desk.session.tick()
    assert desk.host.now - began < 3
    assert desk.session.steps is not None
    assert desk.session.command('/quit') is False
    assert not any('de W9SSJ' in text for text in desk.texts)
    assert desk.tunes == ([] if stalled == 'delivery' else [v.slot_frequency(20, 1)])
    before, tunes, start = len(desk.texts), desk.tunes[:], desk.host.now
    desk.session.quit()
    assert desk.texts[before:] == []
    assert desk.tunes == tunes
    assert desk.session.steps is None and not desk.host.client.connected
    assert desk.host.now - start < 1


def test_manual_qsy_is_stepped_and_cannot_replace_an_active_exchange():
    desk = caller()
    desk.do('/call KE8PLM cf')
    desk.host.data.respond = lambda data: None
    began = desk.host.now
    desk.session.command('/qsy 15')
    assert desk.host.now - began < 1 and desk.session.steps is not None
    desk.tick()
    desk.tick()
    desk.session.command('/qsy 14')
    assert 'QSY to slot 15 already in progress: sending the invitation' in desk.said[-1]
    assert desk.texts == ['25 <QSYF>000014108750</QSYF>']
    assert desk.session.command('/quit') is False


@pytest.mark.parametrize('ready', ['<AWQ>', '<Q>', 'hello <Q> <S:VEB>', '<AWQ>\r\n<VW>'])
def test_no_invitation_or_move_until_current_peer_readiness(ready):
    desk = caller(readiness=None)
    desk.session.command('/call KE8PLM')
    for _ in range(5): desk.tick()
    assert desk.texts == [] and not desk.tunes
    assert 'readiness' in desk.flow.qsy_phase
    desk.host.data.incoming.append(v.frame_message(ready))
    desk.tick()
    desk.tick()
    assert any('<QSYF>' in x for x in desk.texts)


def test_readiness_timeout_preserves_cf_link_without_invitation():
    desk = caller(readiness=None)
    desk.session.command('/call KE8PLM')
    desk.host.now += 91
    desk.tick()
    assert desk.session.steps is None and desk.host.client.connected
    assert desk.texts == [] and not desk.tunes
    assert desk.flow.dial == v.CALLING_HZ[20]
    assert any('did not announce auto-QSY readiness' in x for x in desk.said)


@pytest.mark.parametrize('action', ['stop', 'bye', 'quit', 'disconnect'])
def test_readiness_wait_cancels_without_q_or_tune(action):
    desk = caller(readiness=None)
    desk.session.command('/call KE8PLM')
    if action == 'disconnect':
        desk.hear('DISCONNECTED')
        desk.tick()
    elif action == 'quit':
        desk.session.quit()
    else:
        desk.session.command('/' + action)
        if action == 'bye': desk.drive()
    assert not any('<QSYF>' in x for x in desk.texts) and not desk.tunes
    assert desk.flow.qsy_phase is None
    if action == 'stop':
        assert desk.host.client.connected and desk.session.steps is None


def test_prior_link_readiness_cannot_authorize_new_call():
    desk = caller(readiness=None)
    desk.host.client._text(v.frame_message('<AWQ>'))
    desk.session.command('/call KE8PLM')
    for _ in range(5): desk.tick()
    assert desk.texts == [] and not desk.tunes


def test_readiness_after_connect_request_but_before_connected_is_retained():
    desk = caller(readiness=None)
    def connected():
        desk.host.client._text(v.frame_message('<Q>'))
        return ['OK', 'PENDING', 'CONNECTED W9SSJ KE8PLM 500', 'SN -2.4']
    desk.host.replies['CONNECT W9SSJ KE8PLM'] = connected
    desk.session.command('/call KE8PLM')
    for _ in range(5): desk.tick()
    assert any('<QSYF>' in x for x in desk.texts)


def test_manual_cf_qsy_waits_and_coalesced_acceptance_opens():
    desk = caller(readiness=None)
    desk.do('/call KE8PLM cf')
    desk.receive('hello')
    desk.session.command('/qsy 15')
    assert desk.texts == [] and not desk.tunes
    def reply(data):
        desk.host.lines('BUFFER 0')
        if data == v.frame_message('<TL>'):
            desk.host.data.incoming.append(v.frame_message('<QSYR> welcome'))
    desk.host.data.respond = reply
    desk.host.data.incoming.append(v.frame_message('<Q>'))
    desk.drive()
    assert desk.flow.dial == v.slot_frequency(20, 15)
    assert desk.session.steps is None and any('de W9SSJ' in x for x in desk.texts)


def test_inbound_pending_discards_old_readiness_but_preserves_new_before_connected():
    desk = caller(readiness=None)
    c = desk.host.client
    c._text(v.frame_message('<AWQ>'))
    c._line('PENDING')
    # Retirement waits for call evidence; this is the boundary it must apply then.
    before = c.message_sequence
    c._text(v.frame_message('<Q>'))
    c._line('CONNECTED W9SSJ KE8PLM 500')
    assert c.link_message_start == before
    desk.session.command('/qsy 15')
    desk.tick()
    desk.tick()
    assert any('<QSYF>' in x for x in desk.texts)


def test_disconnected_peer_cannot_satisfy_wait_from_cached_readiness():
    desk = caller(readiness=None)
    desk.session.command('/call KE8PLM')
    c = desk.host.client
    c._text(v.frame_message('<AWQ>'))
    c.connected = False  # emulate link loss before the generator next advances
    desk.tick()
    assert not any('<QSYF>' in x for x in desk.texts) and not desk.tunes


def test_confirmed_abort_retires_complete_and_partial_capability():
    desk = caller(readiness=None)
    c = desk.host.client
    c.connected = True
    c._text(v.frame_message('<AWQ>'))
    c._text(b'5 <AW')
    desk.host.replies.update({'DISCONNECT': [], 'VERSION': ['VERSION test-host'], 'ABORT': ['OK']})
    c.finish(desk.flow.close_steps(timeout=.2))
    assert not c.connected and not c.messages and not c._messages.pending
    c._line('PENDING')
    c._line('CONNECTED W9SSJ WR9R 500')
    desk.session.command('/qsy 15')
    assert not any('<QSYF>' in x for x in desk.texts) and not desk.tunes


def test_duplicate_pending_preserves_current_partial_and_complete_readiness():
    desk = caller(readiness=None)
    c = desk.host.client
    c._line('PENDING')
    c._text(b'3 <Q')
    c._line('PENDING')
    c._text(b'>')
    c._line('PENDING')
    c._line('CONNECTED W9SSJ WR9R 500')
    desk.session.command('/qsy 15')
    desk.tick()
    desk.tick()
    assert any('<QSYF>' in x for x in desk.texts)


@pytest.mark.parametrize('first_end', ['stop', 'timeout'])
def test_readiness_wait_can_be_retried_then_closed(first_end):
    desk = caller(readiness=None)
    desk.session.command('/call KE8PLM')
    if first_end == 'stop':
        desk.session.command('/stop')
    else:
        desk.host.now += 91
        desk.tick()
    assert desk.host.client.connected and desk.session.steps is None
    desk.host.data.incoming.append(v.frame_message('<Q>'))
    desk.tick()
    desk.session.command('/qsy 15')
    desk.tick()
    desk.tick()
    assert any('<QSYF>' in x for x in desk.texts)
    desk.session.command('/bye')
    desk.drive()
    assert not desk.host.client.connected


@pytest.mark.parametrize('change', ['new_link', 'frequency'])
def test_suspended_readiness_wait_cannot_act_on_changed_context(change):
    desk = caller(readiness=None)
    desk.session.command('/call KE8PLM')
    c = desk.host.client
    if change == 'new_link':
        c._line('DISCONNECTED')
        c._line('PENDING')
        c._line('CONNECTED W9SSJ WR9R 500')
    else:
        desk.flow.dial = v.slot_frequency(20, 2)
    c._text(v.frame_message('<AWQ>'))
    desk.tick()
    assert not any('<QSYF>' in x for x in desk.texts) and not desk.tunes
    assert desk.session.steps is None


def test_rejected_outbound_attempt_does_not_keep_inbound_boundary_open():
    desk = caller(readiness=None)
    desk.host.replies['CONNECT W9SSJ KE8PLM'] = ['WRONG']
    desk.session.command('/call KE8PLM')
    c = desk.host.client
    assert not c._outbound_connect_pending
    c._text(v.frame_message('<AWQ>'))
    c._line('PENDING')
    c._line('CONNECTED W9SSJ WR9R 500')
    desk.session.command('/qsy 15')
    assert not any('<QSYF>' in x for x in desk.texts)


def parked(desk, peer='K1ABC', body='queued before contact'):
    return desk.session.parking.store.accept(owner='W9SSJ', sender='W9SSJ', recipient=peer,
                                             via='W9SSJ', subject='waiting', body=body,
                                             composed='2026-10-28 12:00:00', origin='local')[0]


def mail_wires(desk):
    return [text for text in desk.texts if '<SM>' in text]


def advance_mail(desk):
    for _ in range(8):
        desk.tick()


@pytest.mark.parametrize('split_utf8', [False, True])
def test_tl_sm_responder_custody_and_forwarding_precede_peer_report(split_utf8):
    desk = Desk()
    row = parked(desk)
    desk.hear('CONNECTED K1ABC W9SSJ 500', 'SN -7.0')
    assert not mail_wires(desk)
    assert desk.texts.count('4 <VW>') == 1
    desk.receive('<QSYF>000014105750</QSYF>')
    assert desk.flow.qsy_phase == 'waiting for peer arrival (<TL>)'
    # C4 establishes this aggregate ordering, but its passive transcript does
    # not preserve the full body. Exercise its shape with a synthetic UTF-8 body.
    text = '<TL>\r\n<SM><SBJ:Happy Sunday!><MSG:café\r\n73>'
    raw = v.frame_message(text)
    split = raw.index(b'\xc3\xa9') + 1 if split_utf8 else len(raw) - 1
    desk.host.data.incoming.append(raw[:split])
    desk.tick()
    assert not desk.mailbox.entries() and not mail_wires(desk)
    if split_utf8:
        assert desk.host.events[-1].kind == 'receiving'
        received = len(raw[:split].decode('utf-8', errors='ignore')) - len(str(len(text))) - 1
        assert desk.host.events[-1].raw == f'{received} {len(text)}'
    desk.host.data.incoming.append(raw[split:])
    advance_mail(desk)
    assert desk.mailbox.read(1)['body'] == 'café\r\n73'
    assert desk.texts.count('5 <SMR>') == desk.texts.count('6 <QSYR>') == 1
    assert desk.texts.index('6 <QSYR>') < desk.texts.index('5 <SMR>')
    assert len(mail_wires(desk)) == 1
    assert desk.flow.qsy_phase == 'waiting for peer opening signal report'
    assert desk.session.parking.store.get(row['id'])['state'] == 'in_flight'
    assert not any('de W9SSJ' in text for text in desk.texts)
    desk.receive('de K1ABC <R-07> <S:V>\r\n<SMR>')
    assert desk.session.parking.store.get(row['id'])['state'] == 'delivered'
    assert desk.session.steps is None and desk.host.client.connected


def test_requester_forwards_after_tl_before_qsyr_and_accepts_mail_during_wait():
    desk = caller()
    row = parked(desk, 'KE8PLM')
    desk.session.command('/call KE8PLM')
    advance_mail(desk)
    assert desk.flow.qsy_phase == 'waiting for peer acceptance (<QSYR>)'
    assert len(mail_wires(desk)) == 1
    assert desk.texts.index('4 <TL>') < desk.texts.index(mail_wires(desk)[0])
    assert desk.session.parking.store.get(row['id'])['state'] == 'in_flight'
    desk.receive('<QSYR>\r\n<SM><SBJ:reply><MSG:from the other endpoint>')
    advance_mail(desk)
    assert desk.mailbox.read(1)['body'] == 'from the other endpoint'
    assert desk.texts.count('5 <SMR>') == 1
    assert desk.session.parking.store.get(row['id'])['state'] == 'in_flight'
    desk.receive('<SMR>')
    assert desk.session.parking.store.get(row['id'])['state'] == 'delivered'


@pytest.mark.parametrize('away', [False, True])
def test_unsolicited_off_cf_present_and_away_start_delivery_once(away):
    desk = Desk()
    row = parked(desk)
    if away:
        desk.session.set_away('back later')
    desk.flow.dial = v.slot_frequency(20, 11)
    desk.hear('CONNECTED K1ABC W9SSJ 500')
    advance_mail(desk)
    desk.session.parking.start_delivery()
    desk.flow.mail_ready()
    advance_mail(desk)
    assert len(mail_wires(desk)) == 1
    assert desk.session.parking.store.get(row['id'])['attempts'] == 1
    if away:
        assert desk.texts.index(mail_wires(desk)[0]) > next(
            index for index, text in enumerate(desk.texts) if '<AWAY>' in text)


def test_direct_slot_call_starts_queue_after_opening_and_duplicate_hook_is_idempotent():
    desk = Desk(**{'CONNECT W9SSJ K1ABC': ['OK', 'CONNECTED W9SSJ K1ABC 500', 'SN 4.0']})
    row = parked(desk)
    desk.do('/call K1ABC 11')
    advance_mail(desk)
    desk.session.parking.start_delivery()
    assert len(mail_wires(desk)) == 1
    assert desk.texts.index(mail_wires(desk)[0]) > next(
        index for index, text in enumerate(desk.texts) if 'de W9SSJ' in text)
    assert desk.session.parking.store.get(row['id'])['attempts'] == 1


@pytest.mark.parametrize('repeat', [False, True])
def test_cq_answer_starts_queue_after_opening_once(repeat):
    from hfmodem.tests.contact.test_vchat import CQ_DONE, FRAME
    desk = Desk(**{FRAME: CQ_DONE})
    row = parked(desk)
    desk.session.command('/cq 1' + (' repeat' if repeat else ''))
    desk.drive(until=lambda: desk.flow.state is v.State.WAITING)
    desk.hear('SN 4.0', 'CONNECTED K1ABC W9SSJ 500')
    desk.drive()
    advance_mail(desk)
    desk.flow.mail_ready()
    assert len(mail_wires(desk)) == 1
    assert desk.texts.index(mail_wires(desk)[0]) > next(
        index for index, text in enumerate(desk.texts) if 'de W9SSJ' in text)
    assert desk.session.parking.store.get(row['id'])['attempts'] == 1


def test_away_second_mail_after_smr_drains_keeps_absolute_deadline_and_remainder():
    desk = Desk()
    first = parked(desk)
    second = parked(desk, body='remainder for next contact')
    desk.session.set_away('back later')
    desk.flow.dial = v.slot_frequency(20, 11)
    desk.hear('CONNECTED K1ABC W9SSJ 500')
    start = desk.session._linked_at
    advance_mail(desk)
    desk.receive('<SM><SBJ:one><MSG:first stock message>')
    advance_mail(desk)
    assert desk.texts.count('5 <SMR>') == 1 and desk.host.client.connected
    desk.host.now = start + 30
    desk.receive('<SM><SBJ:two><MSG:second stock message>')
    advance_mail(desk)
    assert len(desk.mailbox.entries()) == 2 and desk.texts.count('5 <SMR>') == 2
    assert desk.session._linked_at == start and desk.host.client.connected
    desk.session._run(.1 for _ in range(10000))
    desk.host.now = start + v.AWAY_LINK_S
    desk.tick()
    desk.drive()
    assert not desk.host.client.connected
    assert desk.session.parking.store.get(first['id'])['state'] == 'uncertain'
    assert desk.session.parking.store.get(second['id'])['state'] == 'queued'
    assert len(mail_wires(desk)) == 1


def test_vrp_top_level_rejects_once_and_never_treats_mail_body_as_peek():
    desk = Desk()
    desk.flow.dial = v.slot_frequency(20, 11)
    desk.hear('CONNECTED K1ABC W9SSJ 500')
    frame = v.frame_message('<VRP>')
    for byte in frame:
        desk.host.data.incoming.append(bytes([byte]))
        desk.tick()
    assert desk.texts.count('6 <VRPJ>') == 1
    desk.receive('<SM><SBJ:invalid><MSG:<VRP>>')
    assert desk.texts.count('6 <VRPJ>') == 1


def test_repeated_unchanged_buffer_reports_do_not_renew_mail_progress_timeout():
    desk = Desk()
    row = parked(desk)
    desk.host.data.respond = lambda payload: desk.host.lines('BUFFER 500')
    desk.flow.dial = v.slot_frequency(20, 11)
    desk.hear('CONNECTED K1ABC W9SSJ 500')
    advance_mail(desk)
    owner = desk.session.mail_ack
    started, sequence = owner.progress_at, desk.host.client.buffer_sequence
    assert owner.state == 'active' and desk.host.client.buffer == 500
    for elapsed in (30, 60, 90, 120, 150, 179):
        desk.host.now = started + elapsed
        desk.hear('BUFFER 500')
        assert owner.state == 'active' and owner.progress_at == started
    assert desk.host.client.buffer_sequence > sequence
    desk.host.now = started + 181
    desk.hear('BUFFER 500')
    assert owner.state == 'unresolved' and owner.busy
    assert desk.session.parking.store.get(row['id'])['state'] == 'uncertain'
    assert len(mail_wires(desk)) == 1


@pytest.mark.parametrize('reply', [
    "I can't QSY", 'CANNOT QSY', "I won't GO", 'I can not QSY', 'I will not GO',
    'NOT OK', 'NO QSY', "don't GO", 'unable to QSY', 'negative QSY',
    'OK but I cannot move', 'YES, not yet', 'I cant QSY', 'I wont GO', 'I dont QSY',
    'QSY?', 'When should I GO?', 'I might QSY',
])
def test_plain_qsy_requires_an_unnegated_affirmative(reply):
    host = Host()
    client = host.client
    client.connected = True
    flow = v.Flow(client, lambda hz: None, band=20, received_retune_steps=lambda hz, g: iter(()))
    flow.dial = flow.calling_hz
    steps = flow.plain_qsy_steps(1)
    try:
        next(steps)
        host.lines('BUFFER 0')
        client.poll()
        next(steps)
        client._text((reply + '\r').encode())
        next(steps)
        assert len(host.data.sent) == 1
        assert flow.qsy_phase == 'waiting for plain QSY acceptance'
    finally:
        steps.close()
        client.close()


@pytest.mark.parametrize('reply', ['OK', 'YES', 'Yes, QSY', 'GO', 'OK I can QSY'])
def test_plain_qsy_accepts_clear_affirmatives(reply):
    host = Host()
    client = host.client
    client.connected = True
    flow = v.Flow(client, lambda hz: None, band=20, received_retune_steps=lambda hz, g: iter(()))
    flow.dial = flow.calling_hz
    steps = flow.plain_qsy_steps(1)
    try:
        next(steps)
        host.lines('BUFFER 0')
        client.poll()
        next(steps)
        client._text((reply + '\r').encode())
        next(steps)
        assert host.data.sent[-1].decode().startswith('QSY in ')
    finally:
        steps.close()
        client.close()


@pytest.mark.parametrize('replacement', [False, True])
def test_plain_qsy_checks_link_generation_before_peer_arrival(tmp_path, replacement):
    desk = Desk(mailbox=tmp_path, session_options=dict(id_interval_s=0, closing_cwid=False))
    try:
        desk.hear('CONNECTED K1ABC W9SSJ 500')
        desk.host.data.incoming.append(b'hello\r')
        desk.tick()
        desk.session.command('/qsy 1')
        desk.tick()
        desk.host.data.incoming.append(b'OK\r')
        desk.tick()
        for _ in range(5):
            desk.tick()
        desk.host.now += 10
        desk.tick()
        desk.tick()
        assert desk.flow.qsy_phase == 'waiting for plain peer arrival'
        generation = desk.host.client.link_generation
        sent = len(desk.host.data.sent)
        if replacement:
            desk.host.lines('DISCONNECTED', 'CONNECTED K2ABC W9SSJ 500')
        desk.host.data.incoming.append(b'here\r')
        desk.tick()
        arrivals = [data for data in desk.host.data.sent[sent:] if b'Arrived' in data]
        if replacement:
            assert desk.host.client.link_generation != generation
            assert desk.session.peer == 'K2ABC'
            assert not arrivals
            assert desk.session.steps is None
        else:
            assert desk.host.client.link_generation == generation
            assert len(arrivals) == 1
    finally:
        desk.session.quit()
        desk.host.client.close()
        desk.session.parking.store.close()


@pytest.mark.parametrize('bbs', [False, True])
def test_plain_qsy_acceptance_window_starts_after_invitation_delivery(bbs):
    host = Host()
    client = host.client
    client.connected = True
    flow = v.Flow(client, lambda hz: None, band=20, received_retune_steps=lambda hz, g: iter(()))
    flow.dial = flow.calling_hz
    steps = flow.plain_qsy_steps(1, bbs=bbs)
    try:
        next(steps)
        assert client._sent_after is not None
        host.now += 61
        next(steps)
        assert len(host.data.sent) == 1
        assert flow.qsy_phase == 'waiting for plain invitation delivery'
        host.lines('BUFFER 0')
        client.poll()
        next(steps)
        next(steps)
        assert client._sent_after is None
        assert flow.qsy_phase == 'waiting for plain QSY acceptance'
        host.now += 59
        next(steps)
        assert len(host.data.sent) == 1
        client._text(b'OK\r')
        next(steps)
        assert host.data.sent[-1].decode().startswith('QSY in ')
    finally:
        steps.close()
        client.close()


def test_plain_qsy_acceptance_during_delivery_is_retained():
    host = Host()
    client = host.client
    client.connected = True
    flow = v.Flow(client, lambda hz: None, band=20, received_retune_steps=lambda hz, g: iter(()))
    flow.dial = flow.calling_hz
    steps = flow.plain_qsy_steps(1)
    try:
        next(steps)
        client._text(b'OK\r')
        next(steps)
        assert len(host.data.sent) == 1
        host.lines('BUFFER 0')
        client.poll()
        next(steps)
        next(steps)
        assert host.data.sent[-1].decode().startswith('QSY in ')
    finally:
        steps.close()
        client.close()



def test_plain_qsy_acceptance_expires_sixty_seconds_after_delivery():
    host = Host()
    client = host.client
    client.connected = True
    flow = v.Flow(client, lambda hz: None, band=20, received_retune_steps=lambda hz, g: iter(()))
    flow.dial = flow.calling_hz
    steps = flow.plain_qsy_steps(1)
    try:
        next(steps)
        host.now += 61
        host.lines('BUFFER 0')
        client.poll()
        next(steps)
        next(steps)
        host.now += 60
        with pytest.raises(StopIteration) as done:
            next(steps)
        assert done.value.value is False
        assert b'No QSY acceptance received' in host.data.sent[-1]
        assert client.connected and flow.dial == flow.calling_hz
    finally:
        steps.close()
        client.close()
