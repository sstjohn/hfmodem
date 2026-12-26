# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest

from hfmodem.contact.beacon_hop import BeaconHop, HISTORY_S, hop_words
from hfmodem.contact.chat_roam import HOP_USAGE, PROTOCOLS
from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_vchat import Desk, BEACON, CQ_DONE, wait


def test_multimode_hop_accepts_ardop_with_bands_and_an_interval():
    assert hop_words(['40,20', 'ardop', 'every', '5'], HOP_USAGE, PROTOCOLS) == (
        False, [40, 20], 'ardop', 5)


def hopping_desk(command='/beacon hop 40 20', *, minimum=None, **replies):
    desk = Desk(**{BEACON: CQ_DONE, **replies})
    if minimum is not None:
        desk.do(f'/beacon min {minimum}')
    desk.do(command)
    return desk


def opportunity(desk):
    desk.host.now = desk.session.hopping.due
    desk.tick()
    wait(desk, v.BEACON_CLEAR_S + 1)
    desk.drive()


def test_rotation_beacons_on_arrival_resets_monitor_and_keeps_interval():
    desk = hopping_desk('/beacon hop 40 20 every 20')
    moves = []
    desk.session.slots = SimpleNamespace(retune=lambda *a: moves.append(a),
                                         poll=lambda: [], table=lambda: ([], 0))
    desk.session._transcripts = {1: ['old']}
    desk.tick()
    assert desk.flow.band == 40 and BEACON not in desk.sent
    assert moves == [(7_105_000, desk.flow.channel_plan)] and not desk.session._transcripts
    wait(desk, 6)
    assert [e['dial_hz'] for e in desk.kinds('beacon')] == [7_105_000]
    last = desk.session.hopping.last_tx[40]
    assert desk.session.hopping.due == last + 1200
    opportunity(desk)
    assert [e['dial_hz'] for e in desk.kinds('beacon')] == [7_105_000, 14_105_000]
    opportunity(desk)
    assert desk.flow.band == 40 and len(desk.kinds('beacon')) == 3
    assert [e['band_m'] for e in desk.kinds('band')] == [40, 20, 40]


@pytest.mark.parametrize('suffix', ['', '40 40', '99 20', '40 every 0', '40 every 4',
                                     '40 every', '40 every 15 20', 'auto every -1'])
def test_invalid_configuration_preserves_existing_schedule(suffix):
    desk = hopping_desk()
    before = (desk.session.hopping.bands, desk.session.hopping.due, desk.session._beacon_expires)
    desk.do('/beacon hop ' + suffix)
    assert (desk.session.hopping.bands, desk.session.hopping.due, desk.session._beacon_expires) == before
    assert desk.said[-1].startswith('error:')


def test_a_last_number_without_m_is_minutes_up_to_fifteen():
    desk = hopping_desk('/beacon hop 40 20 15')
    assert desk.session.hopping.bands == (40, 20) and desk.session.beacon == 15
    for bands in ('40 20 15m', '40 20 15 m', '40 20 15 every 15'):
        desk.do(f'/beacon hop {bands}')
        assert desk.session.hopping.bands == (40, 20, 15) and desk.session.beacon == 15
    desk.do('/beacon hop 40 20 25')
    assert desk.session.hopping.bands == (40, 20) and desk.session.beacon == 25
    desk.do('/beacon hop auto 40 20 every 30')
    assert desk.session.hopping.bands == (40, 20) and desk.session.beacon == 30


@pytest.mark.parametrize('spelling', ['80m 40M', '80,40', '80 m 40 m'])
def test_band_spellings(spelling):
    assert hopping_desk(f'/beacon hop {spelling} every 20').session.hopping.bands == (80, 40)


def test_a_refused_hop_names_the_word_it_did_not_understand():
    desk = hopping_desk('/beacon hop 80 xyz')
    assert desk.said[-1] == ("error: didn't understand 'xyz' in /beacon hop; "
                             'use /beacon hop [auto] BANDS [every MINUTES], bands named once')
    assert not desk.session.hopping.active


@pytest.mark.parametrize('mode', ['', 'auto '])
@pytest.mark.parametrize('minimum, minutes', [(5, 5), (5, 14), (15, 20)])
def test_dwell_and_cooldown_follow_the_beacon_minimum(mode, minimum, minutes):
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do(f'/beacon min {minimum}')
    desk.do(f'/beacon hop {mode}40 20 every {minutes}')
    hop = desk.session.hopping
    assert hop.minutes == minutes
    hop.last_tx[40] = desk.host.now
    assert hop.cooldown(40) == minimum * 60
    desk.host.now += minimum * 60
    assert hop.cooldown(40) == 0


@pytest.mark.parametrize('mode', ['', 'auto '])
def test_a_dwell_the_operator_names_lowers_the_minimum_to_it(mode):
    desk = hopping_desk(f'/beacon hop {mode}80 40 every 6')
    hop = desk.session.hopping
    assert hop.active and hop.minutes == 6 and desk.session.beacon_min == 6
    hop.last_tx[40] = desk.host.now
    assert hop.cooldown(40) == 360


@pytest.mark.parametrize('mode', ['', 'auto '])
def test_a_dwell_under_five_minutes_is_refused_naming_the_floor(mode):
    desk = hopping_desk(f'/beacon hop {mode}80 40 every 4')
    assert not desk.session.hopping.active and desk.session.beacon_min == 15
    assert desk.said[-1] == 'error: beacons are at least 5 min apart'


@pytest.mark.parametrize('mode', ['', 'auto '])
def test_omitted_dwell_still_defaults_to_fifteen_minutes(mode):
    desk = hopping_desk(f'/beacon hop {mode}40 20')
    assert desk.session.hopping.minutes == 15


def test_five_minute_rotation_beacons_on_each_arrival():
    desk = hopping_desk('/beacon hop 40 20 80 every 5', minimum=5)
    wait(desk, 6)
    first = desk.session.hopping.last_tx[40]
    for band in (20, 80, 40):
        assert desk.session.hopping.due == max(desk.session.hopping.last_tx.values()) + 300
        opportunity(desk)
        assert desk.flow.band == band
    assert [event['dial_hz'] for event in desk.kinds('beacon')] == [
        7_105_000, 14_105_000, 3_595_000, 7_105_000]
    assert desk.session.hopping.last_tx[40] - first >= 900


def test_naming_bands_to_hop_is_all_a_fresh_session_needs_to_beacon_on_them():
    # Naming a band to hop to is what makes it ready.
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon hop 80 40')
    desk.tick()
    assert desk.flow.band == 80 and not desk.session.hopping.paused
    wait(desk, 6)
    assert [e['dial_hz'] for e in desk.kinds('beacon')] == [3_595_000]
    opportunity(desk)
    assert desk.flow.band == 40 and [e['dial_hz'] for e in desk.kinds('beacon')] == [3_595_000, 7_105_000]


@pytest.mark.parametrize('word', ['ready', 'unready'])
def test_band_ready_is_no_command(word):
    desk = Desk()
    desk.do(f'/band {word}')
    assert desk.said[-1] == 'usage: /band N; /help band says more'
    assert desk.flow.band == 20 and not desk.tunes


@pytest.mark.parametrize('guard', ['connected', 'pending', 'ptt', 'line', 'steps', '_closing', '_quitting',
                                  '_follow_tuned', '_band_fault'])
def test_no_retune_or_beacon_during_contact_keying_close_or_follow(guard):
    desk = hopping_desk()
    if guard in ('connected', 'pending', 'ptt'):
        setattr(desk.host.client, guard, True)
    elif guard == 'line':
        desk.line = True
    else:
        setattr(desk.session, guard, iter([None]) if guard == 'steps' else True)
    desk.host.now += 4000
    desk.session._beacon_tick()
    assert desk.tunes == [] and BEACON not in desk.sent
    assert desk.session.hopping.due > desk.host.now


def test_resume_after_missed_opportunities_has_no_catch_up():
    desk = hopping_desk()
    desk.host.client.pending = True
    desk.host.now += 4000
    desk.session._beacon_tick()
    desk.host.client.pending = False
    wait(desk, 10)
    assert desk.tunes == [] and BEACON not in desk.sent
    opportunity(desk)
    assert desk.sent.count(BEACON) == 1


def test_busy_arrival_waits_and_does_not_sweep_other_bands():
    desk = hopping_desk()
    desk.tick()
    desk.hear('BUSY ON')
    wait(desk, 10)
    assert desk.flow.band == 40 and BEACON not in desk.sent
    assert len(desk.kinds('band')) == 1
    desk.hear('BUSY OFF')
    wait(desk, 6)
    assert desk.sent.count(BEACON) == 1


def test_busy_band_misses_opportunity_without_an_immediate_multi_band_attempt():
    desk = hopping_desk()
    desk.tick()
    desk.hear('BUSY ON')
    due = desk.session.hopping.due
    desk.host.now = due - 1
    desk.session._beacon_tick()
    assert len(desk.kinds('band')) == 1 and BEACON not in desk.sent
    desk.host.now = due
    desk.session._beacon_tick()
    assert [e['band_m'] for e in desk.kinds('band')] == [40, 20]
    assert BEACON not in desk.sent


def test_manual_band_change_queues_arrival_and_respects_last_actual_beacon():
    desk = hopping_desk()
    wait(desk, 6)
    desk.do('/band 80')
    wait(desk, 6)
    assert [e['dial_hz'] for e in desk.kinds('beacon')] == [7_105_000, 3_595_000]
    desk.do('/band 40')
    wait(desk, 6)
    assert len(desk.kinds('beacon')) == 2
    desk.host.now = desk.session.hopping.last_tx[40] + 900
    desk.tick()
    desk.drive()
    assert len(desk.kinds('beacon')) == 3


def test_manual_beacons_record_cooldown_across_off_and_mode_changes():
    desk = Desk(**{BEACON: CQ_DONE, 'CQFRAMEFORCE W9SSJ-9 500': CQ_DONE})
    desk.do('/beacon now')
    wait(desk, 6)
    last = desk.session.hopping.last_tx[20]
    desk.do('/beacon off')
    desk.do('/beacon hop 20')
    wait(desk, 6)
    assert desk.session.hopping.last_tx[20] == last
    assert desk.sent.count(BEACON) == 1
    # An explicit beacon keys through the cooldown, and restarts it.
    desk.do('/beacon force')
    wait(desk, 1)
    assert len(desk.kinds('beacon')) == 2 and desk.session.hopping.last_tx[20] > last


@pytest.mark.parametrize('command', ['/beacon off', '/beacon 20'])
def test_cancel_or_single_band_mode_cancels_pending_hop(command):
    desk = hopping_desk()
    desk.tick()
    desk.do(command)
    assert not desk.session.hopping.active
    desk.host.now += 2000
    wait(desk, 6)
    assert desk.flow.band == 40
    if command.endswith('off'):
        assert BEACON not in desk.sent


def test_expiry_and_quit_cancel_hopping():
    desk = hopping_desk()
    desk.host.now = desk.session._beacon_expires
    desk.session._beacon_tick()
    assert not desk.session.hopping.active and not desk.tunes
    desk = hopping_desk()
    desk.session.quit()
    assert not desk.session.hopping.active and BEACON not in desk.sent


def test_failed_retune_disarms_and_pauses_without_retry_loop():
    desk = hopping_desk()
    def fail(dial):
        raise v.HostError('readback failed')
    desk.session.band_tuner = fail
    wait(desk, 10)
    assert desk.armed[-1] is False and desk.session._band_fault
    assert desk.session.hopping.paused.startswith('band transition failed')
    assert len(desk.kinds('error')) == 1 and BEACON not in desk.sent


def test_incoming_setup_during_listen_off_aborts_hop():
    desk = hopping_desk()
    desk.host.replies['LISTEN OFF'] = ['OK', 'PENDING']
    desk.tick()
    assert desk.tunes == [] and desk.armed[-1] is False and BEACON not in desk.sent
    assert desk.session.hopping.paused


@pytest.mark.parametrize('event', ['PENDING', 'BUSY ON', 'physical'])
def test_arrival_beacon_rechecks_eligibility_after_disabling_listen(event):
    desk = hopping_desk()
    desk.tick()  # Complete the retune first; change eligibility at beacon admission.
    def respond():
        if event == 'physical':
            desk.line = True
            return ['OK']
        return ['OK', event]
    desk.host.replies['LISTEN OFF'] = respond
    wait(desk, 7)
    assert BEACON not in desk.sent and not desk.session.hopping.last_tx


@pytest.mark.parametrize('manual', [False, True])
def test_slot_monitor_failure_pauses_the_whole_band_transition(manual):
    desk = hopping_desk()
    def fail(*args):
        raise v.HostError('slot monitor reset failed')
    desk.session.slots = SimpleNamespace(retune=fail, poll=lambda: [], table=lambda: ([], 0))
    if manual:
        desk.do('/band 80')
    else:
        desk.tick()
    assert desk.session._band_fault and desk.armed[-1] is False
    assert desk.session.hopping.pending is None and desk.session.hopping.paused
    wait(desk, 10)
    assert BEACON not in desk.sent


@pytest.mark.parametrize('reply', [['OK', 'PENDING', 'CANCELPENDING'], ['WRONG'],
                                   ['OK', 'BUSY ON', 'BUSY OFF']])
def test_failed_or_unkeyed_beacon_is_not_recorded_as_delivery(reply):
    desk = hopping_desk(**{BEACON: reply})
    wait(desk, 7)
    assert not desk.kinds('beacon') and not desk.session.hopping.last_tx
    assert desk.flow.band == 40 and len(desk.kinds('band')) == 1


def test_off_during_hop_beacon_preserves_actual_completion_without_restarting():
    desk = hopping_desk(**{BEACON: ['OK', 'PENDING', 'PTT ON']})
    for _ in range(100):
        desk.tick()
        if desk.host.client.ptt:
            break
    assert desk.host.client.ptt
    desk.session.command('/beacon off')
    desk.hear('PTT OFF', 'CANCELPENDING')
    desk.drive()
    assert not desk.session.hopping.active and desk.session.hopping.last_tx[40]
    assert desk.session._beacon_due is None


def test_contact_after_arrival_cancels_pending_announcement():
    desk = hopping_desk()
    desk.tick()
    desk.host.client.pending = True
    desk.session._beacon_tick()
    assert desk.session.hopping.pending is None
    desk.host.client.pending = False
    wait(desk, 10)
    assert BEACON not in desk.sent


def chooser():
    clock = SimpleNamespace(now=1000, utc=172800 + 23 * 3600)
    hop = BeaconHop((80, 40, 20), lambda: clock.now, lambda: clock.utc)
    hop.configure(['auto'])
    return hop, clock


def test_auto_uses_unique_calls_adjacent_utc_hours_and_bounded_history():
    hop, clock = chooser()
    for _ in range(20):
        hop.observe(20, 'W1AAA', 'beacon')
    hop.observe(40, 'W2AAA', 'cq')
    hop.observe(40, 'W3AAA', 'beacon')
    assert hop.choose()[0] == 40
    clock.utc += 3600  # Across UTC midnight, 23 UTC remains adjacent.
    assert hop.evidence(40)[0] == 2
    clock.utc += HISTORY_S
    assert hop.evidence(40)[0] == 0
    assert hop.choose()[0] == 80  # No evidence: deterministic exploration.


def test_auto_explores_every_third_choice_and_skips_cooldown():
    hop, clock = chooser()
    hop.observe(20, 'W1AAA', 'beacon')
    hop.last_observed.update({80: 2, 40: 1, 20: 3})
    assert [hop.choose()[0] for _ in range(3)] == [20, 20, 40]
    hop.last_tx[20] = hop.last_tx[40] = clock.now
    assert hop.choose()[0] == 80
    hop.last_tx[80] = clock.now
    band, reason = hop.choose()
    assert band is None and reason.count('cooldown') == 3


def test_listening_time_survives_band_changes_but_excludes_gaps_and_contacts():
    hop, clock = chooser()
    hop.sample(20, True)
    clock.now += 1
    hop.sample(20, True)
    clock.now += 100
    hop.sample(20, False)
    hop.sample(40, True)
    clock.now += 1
    hop.sample(40, True)
    assert hop.evidence(20) == hop.evidence(40) == (0, 1)
    clock.utc += HISTORY_S + 3600
    hop.sample(40, False)
    assert not hop.listening


def test_auto_session_uses_heard_events_and_announces_choice():
    desk = hopping_desk('/beacon hop auto 40 20')
    desk.hear('CQFRAME K7QB-9 500')
    wait(desk, 6)
    assert desk.session.hopping.evidence(20)[0] == 1
    assert desk.flow.band == 20 and desk.sent.count(BEACON) == 1
    assert any('unique stations heard' in line for line in desk.said)


def test_beacon_now_keys_at_once_whatever_the_hop_schedule_and_cooldown_say():
    # An explicit /beacon now acts at once; schedules gate only automatic beacons.
    desk = hopping_desk('/beacon hop auto 80 40')
    hop = desk.session.hopping
    hop.last_tx.update({80: desk.host.now, 40: desk.host.now})
    sent = desk.sent.count(BEACON)
    desk.do('/beacon now')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent.count(BEACON) == sent + 1
    assert hop.last_tx[desk.flow.band] == desk.session.hopping.last_tx[desk.flow.band] > 0
    assert not any(line.startswith('error') for line in desk.said)


def test_beacon_now_during_a_link_is_refused_naming_the_link():
    desk = hopping_desk('/beacon hop auto 80 40')
    desk.hear('CONNECTED N0BBS W9SSJ 500')
    with pytest.raises(v.HostError, match='the link with N0BBS is up'):
        desk.session.check_beacon_now()


def test_beacon_now_names_the_stations_refusal():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.session.transmit_refusal = 'not transmitting: the station would not lend the rig for tuning'
    with pytest.raises(v.HostError, match='the station would not lend the rig'):
        desk.session.check_beacon_now()


def test_hop_auto_enabled_fresh_picks_a_band_that_has_never_beaconed():
    hop, clock = chooser()
    hop.configure(['auto', '80', '40'])
    band, reason = hop.choose()
    assert band in (80, 40) and 'excluded' not in reason


def test_an_operators_beacon_interval_lowers_the_minimum_and_four_is_refused():
    desk = Desk(**{BEACON: CQ_DONE})
    assert desk.session.beacon_min == 15
    desk.do('/beacon 5')
    assert desk.session.beacon == 5 and desk.session.beacon_min == 5
    hop = desk.session.hopping
    hop.last_tx[20] = desk.host.now
    assert hop.cooldown(20) == 300
    desk.do('/beacon 30')
    assert desk.session.beacon == 30 and desk.session.beacon_min == 5
    desk.do('/beacon 4')
    assert desk.session.beacon == 30 and desk.said[-1] == 'error: beacons are at least 5 min apart'
    desk.do('/beacon min 4')
    assert desk.session.beacon_min == 5 and desk.said[-1] == 'error: /beacon min MINUTES: 5 or more'
    desk.do('/beacon min 10')
    assert desk.session.beacon_min == 10 and desk.said[-1] == 'automatic beacons at least 10 min apart on each band'


def test_beacon_now_ignores_the_beacon_minimum():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon min 30')
    desk.do('/beacon now')
    wait(desk, v.BEACON_CLEAR_S + 1)
    desk.do('/beacon now')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent.count(BEACON) == 2
