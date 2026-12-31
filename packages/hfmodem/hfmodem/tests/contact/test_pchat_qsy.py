# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import pytest

from hfmodem.contact import vchat as v
from hfmodem.contact.chat_channels import Channel
from hfmodem.contact.wire_profile import PchatWireProfile
from hfmodem.tests.contact.test_vchat import Desk

PROFILE = PchatWireProfile()
CF = 14_120_000


def linked(tmp_path, caller=False):
    d = Desk(mailbox=tmp_path)
    c = d.host.client
    c.wire_profile = d.flow.wire_profile = d.session.link.profile = PROFILE
    c._messages = PROFILE.parser()
    c.reports_snr = False
    d.flow._channel = Channel('pchat20', 'pactor', 20, CF, CF, 'pchat')
    d.flow.dial = CF
    d.hear('CONNECTED W9SSJ NC3Z 500' if caller else 'CONNECTED NC3Z W9SSJ 500')
    return d


def receive(d, data):
    d.host.data.incoming.append(data)
    d.tick()


def move(d):
    d.tick()
    d.tick()
    d.host.now += v.QSY_COUNTDOWN_S
    d.tick()
    d.tick()


@pytest.mark.parametrize('caller', [False, True])
def test_dec12_spec_ver_qsyd_bytes_follow_in_either_call_role(tmp_path, caller):
    d = linked(tmp_path, caller)
    generation = d.host.client.link_generation
    receive(d, PROFILE.frame('<VER>') + b'8 <QSYD>~#')
    assert d.host.data.sent[-1] == b'8 <QSYR>~#'
    assert not d.tunes
    move(d)
    assert d.tunes == [CF - 2500]
    receive(d, b'6 <TL>~#')
    d.drive()
    assert d.flow.state is v.State.CONNECTED
    assert d.host.client.link_generation == generation
    assert not any(x in d.sent for x in ('DISCONNECT', 'ABORT', 'CONNECT'))


def test_dec19_nc3z_ver_and_qsyd_in_one_record_after_our_q_move_us_to_slot_1(tmp_path):
    # 20261219T143433400544Z 14:35:07.263 TX b'5 <Q>~#'; 14:35:09.809 RX b'15 <VER>\r\n<QSYD>~#'.
    d = linked(tmp_path)
    assert d.host.data.sent[-1] == b'5 <Q>~#'
    receive(d, b'15 <VER>\r\n<QSYD>~#')
    assert d.host.data.sent[-1] == b'8 <QSYR>~#'
    assert not d.tunes
    move(d)
    assert d.tunes == [14_117_500]
    assert d.host.data.sent[-1] == b'6 <TL>~#'
    receive(d, b'6 <TL>~#')
    d.drive()
    assert d.flow.state is v.State.CONNECTED and d.flow.dial == 14_117_500
    assert not any(b'VER' in raw for raw in d.host.data.sent)


def test_qsy_tag_inside_a_chat_sentence_is_not_an_invitation(tmp_path):
    d = linked(tmp_path)
    receive(d, PROFILE.frame('send <QSYD> to move us'))
    d.tick()
    assert not d.tunes and b'8 <QSYR>~#' not in d.host.data.sent


def test_dec4_spec_qsyd_tl_sequence_arrives_at_14117_5(tmp_path):
    d = linked(tmp_path)
    receive(d, b'8 <QSYD>~#')
    move(d)
    receive(d, b'6 <TL>~#')
    d.drive()
    assert d.flow.dial == 14_117_500
    assert b'6 <TL>~#' in d.host.data.sent


def test_follower_waits_for_modem_delivery_before_countdown(tmp_path):
    d = linked(tmp_path)
    d.host.data.respond = lambda data: None
    receive(d, b'8 <QSYD>~#')
    move(d)
    assert not d.tunes
    d.hear('BUFFER 0')
    move(d)
    assert d.tunes == [CF - 2500]


def test_proposer_sends_observed_qsyd_and_requires_acceptance_then_arrival(tmp_path):
    d = linked(tmp_path, caller=True)
    generation = d.host.client.link_generation
    receive(d, b'5 <Q>~#')
    d.session.command('/qsy 1')
    d.tick()
    assert d.host.data.sent[-1] == b'8 <QSYD>~#', '\n'.join(d.said)
    assert not d.tunes
    receive(d, b'8 <QSYR>~#')
    move(d)
    assert d.tunes == [CF - 2500]
    receive(d, b'6 <TL>~#')
    d.drive()
    assert d.flow.state is v.State.CONNECTED
    assert d.host.client.link_generation == generation
    assert not any(b'QSYF' in raw for raw in d.host.data.sent)


@pytest.mark.parametrize('outcome', ['refusal', 'undecided', 'arrival-timeout'])
def test_proposer_failure_returns_to_calling_dial(tmp_path, outcome):
    d = linked(tmp_path)
    receive(d, b'7 <AWQ>~#')
    d.session.command('/qsy 1')
    d.tick()
    if outcome == 'refusal':
        receive(d, b'8 <QSYJ>~#')
    else:
        if outcome == 'arrival-timeout':
            receive(d, b'8 <QSYR>~#')
            move(d)
        else:
            receive(d, PROFILE.frame('one moment'))
        d.host.now += 25 if outcome == 'arrival-timeout' else 91
        d.tick()
    d.drive()
    assert d.flow.dial == CF
    assert d.tunes == ([CF - 2500, CF] if outcome == 'arrival-timeout' else [])
    assert any('QSY failed:' in line and
               ('returned to calling dial' if outcome == 'arrival-timeout' else 'on calling dial') in line
               for line in d.said)


def test_proposer_waits_past_the_countdown_for_a_peer_that_answered_otherwise(tmp_path):
    d = linked(tmp_path, caller=True)
    receive(d, PROFILE.frame('<Q>'))
    d.session.command('/qsy 1')
    d.tick()
    receive(d, PROFILE.frame('let me check the rig'))
    d.host.now += v.QSY_COUNTDOWN_S + 5
    d.tick()
    assert not d.tunes
    receive(d, PROFILE.frame('<QSYR>'))
    move(d)
    assert d.tunes == [CF - 2500]


def test_follower_failed_arrival_returns_to_calling_dial_at_25_seconds(tmp_path):
    d = linked(tmp_path)
    receive(d, b'8 <QSYD>~#')
    move(d)
    d.host.now += 24
    d.tick()
    assert d.tunes == [CF - 2500]
    assert d.flow.qsy_phase == 'waiting for peer arrival (<TL>)'
    d.host.now += 1
    d.tick()
    d.drive()
    assert d.tunes == [CF - 2500, CF]
    assert d.kinds('error')


def test_follower_without_retune_sends_refusal(tmp_path):
    d = linked(tmp_path)
    d.flow.received_retune_steps = None
    receive(d, b'8 <QSYD>~#')
    assert d.host.data.sent[-1] == b'8 <QSYJ>~#'
    assert d.flow.dial == CF


def test_follower_retune_exception_returns_to_calling_dial_and_reports(tmp_path):
    d = linked(tmp_path)
    def retune(target, generation):
        d.tunes.append(target)
        d.flow.received_tuned(target)
        if target != CF:
            raise ValueError('retune failed after moving')
        yield
    d.flow.received_retune_steps = retune
    receive(d, PROFILE.frame('<QSYD>'))
    move(d)
    d.drive()
    assert d.tunes == [CF - 2500, CF] and d.flow.dial == CF
    assert d.flow.state is v.State.FAILED
    assert d.session.steps is None and not d.flow.qsy_receiving
    assert 'retune failed after moving; returned to calling dial 14120.000 kHz' in d.kinds('error')[-1]['text']


@pytest.mark.parametrize('caller', [False, True])
@pytest.mark.parametrize('return_fails', [False, True])
def test_unconfirmed_move_returns_through_the_owner_before_reporting(tmp_path, caller, return_fails):
    d = linked(tmp_path, caller)
    confirmed = []
    def retune(target, generation):
        d.tunes.append(target)
        if target != CF:
            raise ValueError('slot readback failed')
        assert d.flow.dial is None
        assert not d.kinds('error')
        yield
        assert not d.kinds('error')
        if return_fails:
            raise OSError('calling readback failed')
        confirmed.append(target)
    d.flow.received_retune_steps = retune
    if caller:
        receive(d, PROFILE.frame('<Q>'))
        d.session.command('/qsy 1')
        d.tick()
        receive(d, PROFILE.frame('<QSYR>'))
    else:
        receive(d, PROFILE.frame('<QSYD>'))
    move(d)
    d.drive()
    assert d.tunes == [CF - 2500, CF]
    error = d.kinds('error')[-1]['text']
    assert 'slot readback failed' in error
    if return_fails:
        assert not confirmed and d.flow.dial is None
        assert d.flow.state is v.State.FAILED
        assert 'return to calling dial 14120.000 kHz failed: calling readback failed' in error
        assert 'rig dial unconfirmed; last confirmed dial 14120.000 kHz' in error
        assert 'returned' not in error
        d.session.status()
        assert any('frequency unverified' in line for line in d.said)
    else:
        assert confirmed == [CF] and d.flow.dial == CF
        assert 'returned to calling dial 14120.000 kHz' in error
    assert d.session.steps is None and not d.flow.qsy_receiving


def test_follower_configured_recovery_bound_starts_after_the_countdown(tmp_path):
    d = linked(tmp_path)
    d.flow.wire_profile = replace(PROFILE, qsy_recovery_s=2)
    receive(d, b'8 <QSYD>~#')
    move(d)
    assert d.tunes == [CF - 2500]
    assert d.flow.qsy_phase == 'waiting for peer arrival (<TL>)'
    d.host.now += 2
    d.tick()
    d.drive()
    assert d.tunes == [CF - 2500, CF] and d.flow.dial == CF
    assert any('recovery bound expired' in line for line in d.said)


def test_proposer_late_acceptance_leaves_the_full_arrival_wait(tmp_path):
    d = linked(tmp_path, caller=True)
    receive(d, PROFILE.frame('<Q>'))
    d.session.command('/qsy 1')
    d.tick()
    assert d.host.data.sent[-1] == PROFILE.frame('<QSYD>')
    d.host.now += 20
    receive(d, PROFILE.frame('<QSYR>'))
    move(d)
    assert d.tunes == [CF - 2500]
    d.host.now += 8
    receive(d, PROFILE.frame('<TL>'))
    d.drive()
    assert d.flow.state is v.State.CONNECTED and d.flow.dial == CF - 2500
    assert not d.kinds('error')


@pytest.mark.parametrize('caller', [False, True])
@pytest.mark.parametrize('arrival', ['<TL>', '<QSYR>', 'de NC3Z', 'hello'])
def test_any_decoded_record_24_seconds_after_retune_completes_qsy(tmp_path, caller, arrival):
    d = linked(tmp_path, caller=caller)
    if caller:
        receive(d, PROFILE.frame('<Q>'))
        d.session.command('/qsy 1')
        d.tick()
        receive(d, PROFILE.frame('<QSYR>'))
    else:
        receive(d, PROFILE.frame('<QSYD>'))
    move(d)
    assert d.tunes == [CF - 2500]
    d.host.now += 24
    receive(d, PROFILE.frame(arrival))
    d.drive()
    assert d.flow.state is v.State.CONNECTED and d.flow.dial == CF - 2500
    assert not d.kinds('error')


@pytest.mark.parametrize('caller', [False, True])
def test_slow_delivery_and_retune_do_not_spend_the_arrival_wait(tmp_path, caller):
    d = linked(tmp_path, caller=caller)
    released = []
    def retune(target, generation):
        while not released:
            yield
        d.tunes.append(target)
    d.flow.received_retune_steps = retune
    d.host.data.respond = lambda data: None
    if caller:
        receive(d, PROFILE.frame('<Q>'))
        d.session.command('/qsy 1')
        d.tick()
    else:
        receive(d, PROFILE.frame('<QSYD>'))
    d.host.now += 30
    d.hear('BUFFER 0')
    if caller:
        receive(d, PROFILE.frame('<QSYR>'))
    move(d)
    d.host.now += 30
    d.tick()
    assert not d.tunes and d.session.steps is not None
    released.append(True)
    d.tick()
    assert d.tunes == [CF - 2500]
    d.host.now += 24
    receive(d, PROFILE.frame('<TL>'))
    d.drive()
    assert d.flow.state is v.State.CONNECTED and d.flow.dial == CF - 2500


@pytest.mark.parametrize('caller', [False, True])
def test_arrival_ends_recovery_bound_before_waiting_for_our_opening_report(tmp_path, caller):
    d = linked(tmp_path, caller=caller)
    if caller:
        receive(d, PROFILE.frame('<Q>'))
        d.session.command('/qsy 1')
        d.tick()
        receive(d, PROFILE.frame('<QSYR>'))
    else:
        receive(d, PROFILE.frame('<QSYD>'))
    move(d)
    d.host.client.reports_snr = True
    d.host.client.snr = None
    receive(d, PROFILE.frame('<TL>'))
    d.host.now += 26
    d.tick()
    assert d.tunes == [CF - 2500] and d.session.steps is not None
    d.hear('SN 5')
    d.drive()
    assert d.flow.state is v.State.CONNECTED and d.flow.dial == CF - 2500


def test_follower_numeric_offset_beyond_followed_range_uses_qsyj(tmp_path):
    d = linked(tmp_path)
    receive(d, PROFILE.frame('<Q:1500>'))
    assert d.host.data.sent[-1] == b'8 <QSYJ>~#'
    assert not d.tunes


class Ear:
    """The receiver on both dials: silence, unless a test says otherwise."""

    def __init__(self, d):
        self.d, self.quiet, self.free, self.data, self.said = d, 60., True, False, []

    def quiet_s(self):
        return self.quiet

    def clear(self):
        return self.free

    def data_within(self, seconds):
        return self.data

    def hush(self):
        self.said.append(('hush', self.d.flow.dial))

    def speak(self):
        self.said.append(('speak', self.d.flow.dial))


def unanswered(tmp_path):
    """NC3Z on 2026-12-29 at 16:35:50Z: its <QSYD> arrives, and none of our packets do."""
    d = linked(tmp_path)
    d.flow.ear = Ear(d)
    d.host.data.respond = lambda data: None
    receive(d, b'8 <QSYD>~#')
    return d


def after(d, seconds):
    d.host.now += seconds
    d.tick()
    d.tick()


def test_follows_a_peer_that_moved_before_our_acceptance_reached_it(tmp_path):
    d = unanswered(tmp_path)
    after(d, v.QSY_COUNTDOWN_S - 1)
    assert not d.tunes
    after(d, 1)
    assert d.tunes == [CF - 2500] and d.flow.ear.said == [('hush', CF)]
    assert d.host.data.sent[-1] == b'8 <QSYR>~#'
    after(d, v.QSY_LISTEN_S)
    assert d.flow.ear.said[1:] == [('speak', CF - 2500)]
    assert d.host.data.sent[-1] == b'6 <TL>~#'
    d.host.data.respond = lambda data: d.host.lines('BUFFER 0')
    receive(d, b'6 <TL>~#')
    d.hear('BUFFER 0')
    d.drive()
    assert d.flow.state is v.State.CONNECTED and d.flow.dial == CF - 2500
    assert not d.kinds('error')


def test_stays_while_the_peer_is_still_heard_on_the_old_dial(tmp_path):
    d = unanswered(tmp_path)
    d.flow.ear.quiet = 2.
    after(d, 60)
    assert not d.tunes and not d.flow.ear.said
    d.hear('BUFFER 0')
    move(d)
    assert d.tunes == [CF - 2500] and not d.flow.ear.said


def test_a_followed_peer_not_found_in_25_seconds_ends_the_link(tmp_path):
    d = unanswered(tmp_path)
    after(d, v.QSY_COUNTDOWN_S)
    after(d, v.QSY_LISTEN_S)
    after(d, 24)
    assert 'ABORT' not in d.sent
    after(d, 1)
    d.drive()
    assert 'ABORT' in d.sent and 'DISCONNECT' not in d.sent
    assert 'nothing heard from the peer on 14117.500 kHz; ending the link' in d.kinds('error')[-1]['text']
    d.hear('DISCONNECTED')
    d.drive()
    d.tick()
    assert d.flow.dial == CF


def test_nothing_is_keyed_on_a_new_dial_in_use(tmp_path):
    d = unanswered(tmp_path)
    d.flow.ear.free = False
    after(d, v.QSY_COUNTDOWN_S)
    after(d, v.QSY_LISTEN_S)
    assert d.flow.ear.said == [('hush', CF)]
    after(d, v.QSY_HUSH_S)
    d.drive()
    assert b'6 <TL>~#' not in d.host.data.sent
    assert d.tunes[:2] == [CF - 2500, CF] and d.flow.ear.said == [('hush', CF), ('speak', CF)]
    assert '14117.500 kHz is in use; returned to calling dial' in d.kinds('error')[-1]['text']
    assert 'ABORT' in d.sent


def test_a_busy_new_dial_is_the_peers_own_when_its_data_reads(tmp_path):
    d = unanswered(tmp_path)
    d.flow.ear.free = False
    after(d, v.QSY_COUNTDOWN_S)
    d.flow.ear.data = True
    after(d, 1)
    d.drive()
    assert d.flow.dial == CF - 2500 and b'6 <TL>~#' in d.host.data.sent
    assert 'ABORT' not in d.sent


RUP = '8c7c7376bec407addb099620'


def beacon(raw=RUP):
    return dict(monitor=dict(unproto=True, event='rup', raw=raw, first_sample=221318, end_sample=879238,
                             frequency_offset=3.1, snr_db=8., fs=48000, source='calling', epoch=0))


@pytest.mark.parametrize('age, dial, ends', [(31, CF, True), (20, CF, False), (31, CF - 2500, False)])
def test_a_linked_peer_heard_beaconing_has_left(tmp_path, age, dial, ends):
    # NC3Z's beacon of 16:37:04Z, 63 s into our unanswered acknowledgements to it.
    d = linked(tmp_path)
    d.drive()
    d.host.now += age
    d.session.ingest_monitor(beacon(), channel='pchat20', band=20, dial_hz=dial)
    assert ('ABORT' in d.sent) == ends
    assert any('NC3Z was heard beaconing' in line for line in d.said) == ends


def test_another_stations_beacon_leaves_the_link_alone(tmp_path):
    d = linked(tmp_path)
    d.drive()
    d.host.now += 60
    d.session.contact['peer'] = 'KJ5XF'
    d.session.peer = 'KJ5XF'
    d.session.ingest_monitor(beacon(), channel='pchat20', band=20, dial_hz=CF)
    assert 'ABORT' not in d.sent
