# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_vchat import Desk, Host, BEACON, CQ_DONE, VERSION_STRING, wait


@pytest.mark.parametrize('version', [None, 'VERSION 4.9.0', 'VERSION test-host'])
@pytest.mark.parametrize('reply', [['WRONG'], ['WRONG COMMAND'], []])
def test_unknown_or_stock_host_never_receives_frame_cancellation(version, reply):
    host = Host(replies={'CANCELFRAME': reply})
    if version is not None:
        host.replies['VERSION'] = [version]
        host.client.initialize('W9SSJ')
        host.command.sent.clear()
    assert not host.client.cancel_frame()
    assert host.sent == []
    assert not host.client.pending and not host.client.closed


def test_stock_host_rejects_unknown_commands():
    host = Host()
    with pytest.raises(v.Unsupported):
        host.client.request('UNKNOWN')
    assert host.client.since(0) == ['WRONG']


@pytest.mark.parametrize('edges, message', [
    (['BUSY ON'], 'the calling frequency stayed busy; beacon not sent'),
    (['BUSY OFF'], 'beacon dropped while busy'),
    (['BUSY ON', 'BUSY OFF'], 'beacon dropped while busy')])
def test_stock_beacon_busy_drop_keeps_the_previous_message_and_hold(edges, message):
    host = Host(kiss=True)
    host.client.initialize('W9SSJ')
    host.command.sent.clear()
    host.kiss.respond = lambda data: host.lines(*edges)
    with pytest.raises(v.Unsupported, match=message):
        host.client.finish(host.client.beacon_steps('20AEN63BCW9SSJ', timeout=1))
    assert host.sent == []
    assert len(host.kiss.sent) == 1
    assert not host.client.pending and not host.client.calling
    assert [e for e in host.events if e.kind == 'held'] == (
        [] if edges == ['BUSY ON'] else [v.Event('held', 'beacon')])


@pytest.mark.parametrize('close', [False, True])
def test_stock_timeout_and_generator_close_do_not_cancel_or_leave_pending(close):
    desk = Desk(**{BEACON: ['OK']})
    client = desk.host.client
    before = len(desk.sent)
    steps = client.cq_steps(BEACON, timeout=1, retry=False)
    next(steps)
    if close:
        steps.close()
    else:
        desk.host.now += 2
        with pytest.raises(v.Unsupported, match='accepted but never keyed'):
            next(steps)
    assert desk.sent[before:] == [BEACON]
    assert not client.pending and not client.calling and not client.closed


@pytest.mark.parametrize('edges', [['BUSY ON'], ['BUSY ON', 'BUSY OFF']])
def test_busy_during_listen_off_holds_beacon_and_requires_fresh_clear(edges):
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    desk.host.replies['LISTEN OFF'] = edges + ['OK']
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert BEACON not in desk.sent
    held = [line for line in desk.said if line.startswith('beacon held:')]
    assert len(held) == 1
    assert 'channel became busy during LISTEN OFF (observed at ' in held[0]
    assert 'LISTEN CQ' == desk.sent[-1]
    desk.host.replies['LISTEN OFF'] = ['OK']
    desk.hear('BUSY OFF')
    wait(desk, v.BEACON_CLEAR_S - 1)
    assert BEACON not in desk.sent
    wait(desk, 2)
    assert desk.sent.count(BEACON) == 1


def test_busy_edge_cancels_an_accepted_beacon_before_client_abandons_it():
    desk = Desk(**{'VERSION': [VERSION_STRING], BEACON: ['OK', 'BUSY ON', 'BUSY OFF']})
    desk.do('/beacon now')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent.count('CANCELFRAME') == 1
    assert not desk.kinds('beacon') and not desk.host.client.calling
    assert any('request cancelled before keying' in line for line in desk.said)


@pytest.mark.parametrize('where', ['listen off', 'accepted'])
def test_a_one_shot_beacon_the_channel_held_goes_out_once_clear(where):
    desk = Desk(**{'VERSION': [VERSION_STRING], BEACON: CQ_DONE})
    if where == 'listen off':
        desk.host.replies['LISTEN OFF'] = ['BUSY ON', 'OK']
    else:
        desk.host.replies[BEACON] = ['OK', 'BUSY ON']
    desk.do('/beacon now')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.session.beacon_pending and not desk.kinds('beacon')
    assert any(line.startswith('beacon held: channel became busy') and 'goes out' in line for line in desk.said)
    desk.host.replies.update({'LISTEN OFF': ['OK'], BEACON: CQ_DONE})
    desk.hear('BUSY OFF')
    wait(desk, v.BEACON_CLEAR_S - 1)
    assert not desk.kinds('beacon')
    wait(desk, 2)
    assert len(desk.kinds('beacon')) == 1 and not desk.session.beacon_pending
    wait(desk, 60)
    assert len(desk.kinds('beacon')) == 1


@pytest.mark.parametrize('replies', [['OK', 'BUSY ON', 'BUSY OFF'], ['OK', 'BUSY ON']],
                         ids=['dropped', 'stayed busy'])
def test_a_host_that_cannot_cancel_frames_keeps_its_one_shot_beacon_too(replies):
    desk = Desk(**{BEACON: replies})
    assert not desk.host.client.supports_frame_cancel
    desk.do('/beacon now')
    wait(desk, v.BEACON_CLEAR_S + 25)
    assert desk.session.beacon_pending or desk.sent.count(BEACON) > 1
    assert any(line.startswith('beacon held:') and 'goes out' in line for line in desk.said)
    desk.host.replies[BEACON] = CQ_DONE
    desk.hear('BUSY OFF')
    wait(desk, 60)
    assert len(desk.kinds('beacon')) == 1 and not desk.session.beacon_pending


@pytest.mark.parametrize('command', ['/stop', '/beacon off'])
def test_a_held_one_shot_beacon_can_be_cancelled(command):
    desk = Desk(**{BEACON: CQ_DONE})
    desk.host.replies['LISTEN OFF'] = ['BUSY ON', 'OK']
    desk.do('/beacon now')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.session.beacon_pending
    desk.host.replies['LISTEN OFF'] = ['OK']
    desk.do(command)
    desk.hear('BUSY OFF')
    wait(desk, 60)
    assert BEACON not in desk.sent and not desk.session.beacon_pending


def test_one_stop_cancels_a_pending_beacon_and_ends_the_link():
    desk = Desk()
    desk.hear(f'CONNECTED K1ABC {desk.host.client.mycall} 500')
    assert desk.host.client.connected
    desk.session._beacon_now = 'now'
    desk.do('/stop')
    assert not desk.session.beacon_pending and not desk.host.client.connected


def test_beacon_timeout_and_generator_close_request_acknowledged_cancellation():
    for close in (False, True):
        desk = Desk(**{'VERSION': [VERSION_STRING], BEACON: ['OK']})
        client = desk.host.client
        steps = client.cq_steps(BEACON, timeout=1, retry=False)
        next(steps)
        if close:
            steps.close()
        else:
            desk.host.now += 2
            with pytest.raises(v.Unsupported):
                next(steps)
        assert desk.sent[-1] == 'CANCELFRAME'
        assert not client.pending and not client.calling


def test_active_frame_cannot_be_declared_cancelled_or_admit_a_band_change():
    desk = Desk(**{'VERSION': [VERSION_STRING], 'CANCELFRAME': ['FRAME ACTIVE']})
    assert not desk.host.client.cancel_frame()
    assert desk.host.client.pending and not desk.session.idle


def test_completion_in_the_cancellation_reply_is_not_replaced_by_pending_state():
    desk = Desk(**{'VERSION': [VERSION_STRING], 'CANCELFRAME': ['FRAME ACTIVE', *CQ_DONE[1:]]})
    assert not desk.host.client.cancel_frame()
    assert not desk.host.client.pending


def test_cancelling_a_frame_does_not_clear_an_incoming_pending_event():
    desk = Desk(**{'VERSION': [VERSION_STRING]})
    desk.hear('PENDING')
    assert desk.host.client.cancel_frame()
    assert desk.host.client.pending


def test_unacknowledged_cancellation_preserves_pending_state():
    desk = Desk(**{'VERSION': [VERSION_STRING], 'CANCELFRAME': ['WRONG']})
    with pytest.raises(v.HostError, match='cancellation unconfirmed'):
        desk.host.client.cancel_frame()
    assert desk.host.client.pending


def test_beacon_off_cancels_a_submitted_request_that_has_not_keyed():
    desk = Desk(**{'VERSION': [VERSION_STRING], BEACON: ['OK']})
    desk.session.command('/beacon now')
    for _ in range(100):
        desk.tick()
        if BEACON in desk.sent:
            break
    assert desk.session.steps is not None and not desk.host.client.ptt
    desk.session.command('/beacon off')
    assert desk.sent[-1] == 'CANCELFRAME'
    desk.drive()
    assert not desk.kinds('beacon') and desk.session.steps is None


def test_sustained_capture_loss_observed_during_listen_off_holds_automatic_beacon():
    desk = Desk(**{BEACON: CQ_DONE})
    health = dict(sustained_loss=False, text='synthetic capture delivery: 95%')
    desk.session.capture_health = lambda: health
    def listen_off():
        health['sustained_loss'] = True
        return ['OK']
    desk.host.replies['LISTEN OFF'] = listen_off
    desk.do('/beacon')
    wait(desk, 10)
    assert BEACON not in desk.sent and desk.sent[-1] == 'LISTEN CQ'
    assert len([line for line in desk.said if line.startswith('automatic beacons held:')]) == 1
    assert desk.session.beacon_pause_reason() == 'capture-delivery-loss'


def test_reconfigure_preserves_expiry_but_off_on_starts_fresh():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    expires = desk.session._beacon_expires
    wait(desk, v.BEACON_CLEAR_S + 1)
    last = desk.session._beacon_last
    desk.do('/beacon 20')
    assert desk.session._beacon_due == last + 1200
    assert desk.session._beacon_expires == expires
    desk.do('/beacon off')
    desk.host.now += 10
    desk.do('/beacon')
    assert desk.session._beacon_expires == desk.host.now + v.BEACON_LIFETIME_S
    assert desk.session._beacon_due == desk.host.now
    wait(desk, 61)
    assert desk.sent.count(BEACON) == 2


def test_beacon_expires_during_contact_and_does_not_resume():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    expires = desk.session._beacon_expires
    desk.hear('CONNECTED N0BBS W9SSJ 500')
    desk.host.now = expires
    desk.session._beacon_tick()
    assert desk.session.beacon is None
    assert desk.said[-1] == 'beacon expired after 24 hours'
    desk.hear('DISCONNECTED')
    wait(desk, 61)
    assert BEACON not in desk.sent


def test_band_change_keeps_expiry_but_requires_fresh_clear_period():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    expires = desk.session._beacon_expires
    desk.session.change_band(40)
    assert desk.session._beacon_expires == expires
    desk.host.now = expires
    desk.session._beacon_tick()
    assert desk.session.beacon is None
    assert not desk.kinds('beacon')


def test_invalid_interval_does_not_enable_or_renew():
    desk = Desk()
    desk.do('/beacon 0')
    assert desk.session.beacon is None and desk.session._beacon_expires is None
    desk.do('/beacon')
    expires = desk.session._beacon_expires
    desk.host.now += 100
    desk.do('/beacon -1')
    assert desk.session.beacon == 15 and desk.session._beacon_expires == expires


def test_a_five_minute_interval_runs_once_the_minimum_allows_it():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon min 5')
    desk.do('/beacon 5')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent.count(BEACON) == 1
    wait(desk, 301)
    assert desk.sent.count(BEACON) == 2


def test_now_when_disabled_and_pending_off():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.hear('BUSY ON')
    desk.do('/beacon now')
    wait(desk, 10)
    assert BEACON not in desk.sent
    desk.do('/beacon off')
    desk.hear('BUSY OFF')
    wait(desk, 6)
    assert BEACON not in desk.sent
    desk.do('/beacon now')
    wait(desk, 6)
    assert desk.sent.count(BEACON) == 1
    assert desk.session.beacon is None
    assert desk.session._beacon_last is None
    assert desk.session._beacon_due is None


def test_now_does_not_shift_repeating_schedule():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    wait(desk, 6)
    before = (desk.session._beacon_due, desk.session._beacon_last, desk.session._beacon_expires)
    desk.do('/beacon now')
    wait(desk, 6)
    assert desk.sent.count(BEACON) == 2
    assert before == (desk.session._beacon_due, desk.session._beacon_last, desk.session._beacon_expires)


@pytest.mark.parametrize('attr, why', [('connected', 'the link with a station is up'),
                                       ('pending', 'a transmission or operation is in progress'),
                                       ('ptt', 'a transmission or operation is in progress')])
def test_now_rejects_link_and_keying_and_names_which(attr, why):
    desk = Desk()
    setattr(desk.host.client, attr, True)
    desk.do('/beacon now')
    assert not desk.session._beacon_now
    assert desk.said[-1] == f'error: beacon now refused: {why}'


def test_off_during_frame_does_not_unkey_or_repopulate_timer():
    desk = Desk(**{BEACON: ['OK', 'PENDING', 'PTT ON']})
    desk.session.command('/beacon')
    for _ in range(100):
        desk.tick()
        if desk.host.client.ptt:
            break
    assert desk.host.client.ptt
    desk.session.command('/beacon off')
    assert desk.host.client.ptt and desk.session.steps is not None
    assert desk.session._beacon_last is desk.session._beacon_due is None
    desk.hear('PTT OFF', 'CANCELPENDING')
    desk.drive()
    assert desk.session._beacon_last is desk.session._beacon_due is None
    assert not any(x in desk.sent for x in ('ABORT', 'DISCONNECT'))


def test_now_hardware_and_operation_guards():
    for guard in ('line', '_closing', '_quitting', '_band_fault'):
        desk = Desk()
        setattr(desk if guard == 'line' else desk.session, guard, True)
        desk.do('/beacon now')
        assert not desk.session._beacon_now
    desk = Desk()
    desk.session.steps = iter([None])
    desk.session.command('/beacon now')
    assert not desk.session._beacon_now


def test_repeat_expiry_does_not_cancel_manual_request():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    desk.hear('BUSY ON')
    desk.do('/beacon now')
    desk.host.now = desk.session._beacon_expires
    desk.session._beacon_tick()
    assert desk.session.beacon is None and desk.session._beacon_now
    desk.hear('BUSY OFF')
    wait(desk, 6)
    assert desk.sent.count(BEACON) == 1


def test_force_bypasses_busy_and_clear_wait_without_changing_timer():
    command = 'CQFRAMEFORCE W9SSJ-9 500'
    desk = Desk(**{command: CQ_DONE})
    desk.do('/beacon')
    before = (desk.session._beacon_due, desk.session._beacon_expires, desk.session._beacon_last)
    desk.hear('BUSY ON')
    desk.do('/beacon force')
    desk.tick()
    desk.drive()
    assert desk.sent.count(command) == 1 and BEACON not in desk.sent
    assert before == (desk.session._beacon_due, desk.session._beacon_expires, desk.session._beacon_last)


def test_force_advanced_beacon_uses_scoped_host_command():
    command = 'BEACONFORCE 20AEN63bbW9SSJ'.upper()
    desk = Desk(kiss=True, loc='EN63bb', **{command: CQ_DONE})
    desk.hear('BUSY ON')
    desk.do('/beacon force')
    desk.tick()
    desk.drive()
    assert command in desk.sent
    assert not desk.host.kiss.sent


def test_force_unsupported_host_reports_failure_without_fallback():
    command = 'CQFRAMEFORCE W9SSJ-9 500'
    desk = Desk(**{command: ['WRONG']})
    desk.hear('BUSY ON')
    desk.do('/beacon force')
    desk.tick()
    desk.drive()
    assert any('unavailable or rejected' in x for x in desk.said)
    assert BEACON not in desk.sent and not desk.kinds('beacon')


def test_force_retains_connected_and_hardware_guards():
    for guard in ('connected', 'pending', 'ptt'):
        desk = Desk()
        setattr(desk.host.client, guard, True)
        desk.do('/beacon force')
        assert not desk.session._beacon_now
    desk = Desk()
    desk.line = True
    desk.do('/beacon force')
    assert not desk.session._beacon_now


def test_stop_cancels_manual_wait_without_disabling_repetition():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    desk.session._beacon_due = 10000
    desk.hear('BUSY ON')
    desk.do('/beacon now')
    desk.do('/stop')
    assert not desk.session._beacon_now and desk.session.beacon == 15
    desk.hear('BUSY OFF')
    wait(desk, 6)
    assert BEACON not in desk.sent


def test_manual_admission_failure_is_not_retried_each_tick():
    desk = Desk()
    desk.do('/beacon now')
    desk.session._band_fault = True
    wait(desk, 6)
    assert not desk.session._beacon_now
    assert len(desk.kinds('error')) == 1


def test_force_async_transport_refusal_never_reports_sent():
    command = 'CQFRAMEFORCE W9SSJ-9 500'
    desk = Desk(**{command: ['OK', 'PENDING', 'PTT ON', 'PTT OFF', 'WRONG', 'CANCELPENDING']})
    desk.do('/beacon force')
    desk.tick()
    desk.drive()
    assert not desk.kinds('beacon')
    assert any('unavailable or rejected' in x for x in desk.said)
    assert not any(x == 'one-shot beacon sent' for x in desk.said)


def test_pending_manual_follows_band_change_after_new_clear_period():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.hear('BUSY ON')
    desk.do('/beacon now')
    desk.session.change_band(40)
    wait(desk, 6)
    assert desk.sent.count(BEACON) == 1
    assert desk.kinds('beacon')[0]['dial_hz'] == 7105000


def test_manual_beacon_completion_without_keying_is_not_sent():
    for mode, command in [('now', BEACON), ('force', 'CQFRAMEFORCE W9SSJ-9 500')]:
        desk = Desk(**{command: ['OK', 'PENDING', 'CANCELPENDING']})
        desk.do('/beacon ' + mode)
        wait(desk, 6)
        assert not desk.kinds('beacon')
        assert not any(x == 'one-shot beacon sent' for x in desk.said)


def test_force_failure_waits_for_unkey_completion():
    command = 'CQFRAMEFORCE W9SSJ-9 500'
    desk = Desk(**{command: ['OK', 'PENDING', 'PTT ON', 'WRONG']})
    desk.session.command('/beacon force')
    desk.tick()
    assert desk.session.steps is not None and desk.host.client.ptt
    desk.hear('PTT OFF', 'CANCELPENDING')
    desk.drive()
    assert not desk.kinds('beacon')


HELD = '14105.0 is busy (a signal at 1325-1675 Hz); waiting for it to clear'


@pytest.mark.parametrize('command', ['/beacon now', '/beacon 15'], ids=['asked for', 'scheduled'])
def test_a_beacon_the_station_hears_a_signal_under_waits_and_says_so_once(command):
    busy = [True, True, False]

    def submit():
        if busy.pop(0):
            raise v.Occupied('a signal at 1325-1675 Hz', holder='a signal at 1325-1675 Hz')
        return CQ_DONE
    desk = Desk(**{BEACON: submit})
    desk.do(command)
    wait(desk, 4 * v.BEACON_CLEAR_S)
    assert not busy and desk.said.count(HELD) == 1
    assert any('beacon sent' in line for line in desk.said)
    assert not any('WRONG' in line or 'not sent' in line for line in desk.said)


@pytest.mark.parametrize('grid', [None, 'EN52WX'])
def test_forcing_a_beacon_cannot_put_the_station_id_in_the_next_slot(grid):
    from types import SimpleNamespace
    desk = Desk(kiss=True, loc=grid, **{'VERSION': [VERSION_STRING]})
    desk.session.air_protocol = 'vara'
    desk.session.beacon_identity = SimpleNamespace(mode='cw', tone_hz=750)
    desk.do('/beacon force')
    desk.tick()
    desk.drive()
    assert not desk.kinds('beacon')
    assert not any(cmd.startswith(('BEACONFORCE', 'CQFRAMEFORCE')) for cmd in desk.sent)
    assert any('no VARA beacon fits' in line for line in desk.said)
