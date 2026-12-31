# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Roam: VARA chat on a fake host and PACTOR chat on a simulated PTC, one fake Station and a real arbiter."""
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
import threading
from types import SimpleNamespace

import pytest

from hfhost.ptc import PtcClient
from hfmodem.contact import pchat, vchat
from hfmodem.contact.chat_channels import Channel
from hfmodem.contact.chat_roam import Roam, Stack, Stopped, builtin
from hfmodem.contact.vchat import HostError
from hfmodem.mailroom.chat import ChatRows
from hfmodem.core import band
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.station.arbiter import ERRAND, Refused, TxArbiter, TxRequest
from hfmodem.tests.bbs.test_ptc_entrance import Memory
from hfmodem.tests.contact.test_pchat_session import closing_id, key_late_beacon, recorded_chat as recorded_chat
from hfmodem.tests.contact.test_vchat import BEACON, CQ_DONE, Desk
from hfmodem.tests.station.test_listener import listener as listener


class FakeStation:
    """A CAT rig that reads back what it was told, unless told otherwise, and a real arbiter."""

    def __init__(self):
        self.events, self.unconfirmed = [], set()
        cat = SimpleNamespace(clock=lambda: 0, frequency=0, set_mode=lambda *a: True,
                              receiver_filters=lambda: (SimpleNamespace(mode='PKTUSB', passband_hz=3000), None))
        cat.freq = lambda: cat.frequency + 30_000 if cat.frequency in self.unconfirmed else cat.frequency

        @contextmanager
        def lease():
            yield True

        def tune(centre):
            cat.frequency = band.dial_hz(centre)
            self.events.append(('tune', cat.frequency))
        self.rig = SimpleNamespace(model='generic', cat=cat, tune=tune, dial=lambda: cat.frequency,
                                   operations=SimpleNamespace(lease=lease), hold=lambda deadline: lease())
        self.arbiter = TxArbiter(SimpleNamespace(samples=0), None)
        self.lanes = {}


@pytest.fixture
def desk():
    return Desk(**{BEACON: CQ_DONE})


def private_ptc(tmp_path, **clock):
    peer = SimPeer()
    host = PtcHost(peer, mycall='OLD', **clock)
    peer.attach(host)
    link = pchat.PtcLink(PtcClient(Memory(host), channel=31), 'N0CALL', **clock)
    link.open(idle=True)
    said = []
    session = pchat.chat(link, builtin('pchat20'), say=said.append, mailbox=ChatRows(tmp_path / 'vmail'),
                                    sleep=lambda seconds: host.tick())
    return SimpleNamespace(host=host, peer=peer, link=link, session=session, said=said)


@pytest.fixture
def ptc(tmp_path):
    return private_ptc(tmp_path)


@pytest.fixture
def wall():
    return [1_800_000_000.0]


@pytest.fixture
def roam(desk, ptc, wall):
    station, said = FakeStation(), []
    stacks = [Stack('vara', desk.session), Stack('pactor', ptc.session, ptc=ptc.link)]
    return Roam(station, stacks, builtin('vchat20'), say=said.append, clock=lambda: wall[0]), station, said


def unparked(roam):
    return [p for p, stack in roam.stacks.items() if stack.session.transmit_refusal is None]


def test_exactly_one_session_is_ever_unparked(roam, desk, ptc):
    roam, station, said = roam
    assert unparked(roam) == ['vara'] and station.arbiter.parked == {'pactor'}
    assert ptc.session.transmit_refusal == 'parked on vchat20' and ptc.host.wait_until is not None
    assert station.rig.dial() == 14_105_000 and desk.armed[-1] is True
    for line, protocol, dial in (('/band 40 pactor', 'pactor', 7_120_000), ('/channel vchat40', 'vara', 7_105_000),
                                 ('/band 20', 'vara', 14_105_000), ('/channel pchat20', 'pactor', 14_120_000),
                                 ('/band 40', 'pactor', 7_120_000)):
        assert roam.command(line)
        assert unparked(roam) == [protocol] and roam.active.protocol == protocol, line
        assert station.arbiter.parked == {'vara', 'pactor'} - {protocol}
        assert station.rig.dial() == dial and roam.active.session.flow.dial == dial
        assert (ptc.host.wait_until is None) == (protocol == 'pactor'), 'the PTC holds its calls exactly while parked'
        if protocol == 'pactor':
            assert desk.armed[-1] is False and 'LISTEN OFF' in desk.sent[-2:]
    assert ptc.session.flow.channel_plan.id == 'pchat40'
    assert roam.command('/band 40 pactor') and said[-1] == 'already on pchat40'


def test_a_parked_vara_slot_watch_hears_nothing_until_it_starts_afresh(roam, desk):
    from hfmodem.contact.slots import SlotWatch
    roam, _, _ = roam
    moves = []
    desk.session.slots = SimpleNamespace(paused=False, retune=lambda *a: moves.append(a),
                                         poll=lambda: [], table=lambda: ([], 0))
    roam.command('/band 40 pactor')
    assert desk.session.slots.paused and moves == []
    roam.command('/band 40 vara')
    assert not desk.session.slots.paused and moves == [(7_105_000, desk.session.flow.channel_plan)]
    watch = SlotWatch.__new__(SlotWatch)
    queued = []
    watch._in = SimpleNamespace(put_nowait=queued.append)
    watch._command_lock, watch._commands, watch._dropped, watch._hints_lost = threading.Lock(), deque(), 0, 0
    watch.paused = True
    watch.put([0.0] * 4)
    assert queued == [] and watch._dropped == 0, 'parked audio is dropped, not counted as a gap'
    watch.paused = False
    watch.put([1.0] * 4)
    assert queued == [[1.0] * 4]


def test_the_arbiter_refuses_a_parked_key():
    arbiter = TxArbiter(SimpleNamespace(samples=0), None)
    arbiter.park('pactor')
    with pytest.raises(Refused, match='pactor is parked'):
        arbiter.submit(TxRequest(ERRAND, -1, protocol='pactor'))
    assert arbiter.claim_contact('pactor') is None
    arbiter.unpark('pactor')
    token = arbiter.claim_contact('pactor')
    assert token is not None
    arbiter.release_contact('pactor', token)


def test_a_parked_ptc_scanner_hold_keeps_calls_away_but_leaves_the_rig_to_the_active_protocol():
    arbiter = TxArbiter(SimpleNamespace(samples=0), None)
    arbiter.park('pactor')
    boundary = arbiter.receive_boundary
    scan = arbiter.acquire_scan_hold('pactor', eligible=lambda: True)
    assert scan is not None and arbiter.receive_boundary == boundary, 'the active receiver keeps its generation'
    with arbiter.try_hold() as held:
        assert held
    contact = arbiter.claim_contact('vara')
    assert contact is not None
    arbiter.release_contact('vara', contact)
    arbiter.release_scan_hold(scan)
    arbiter.unpark('pactor')
    scan = arbiter.acquire_scan_hold('pactor', eligible=lambda: True)
    assert arbiter.claim_contact('vara') is None, 'an unparked scanner hold still holds the rig'
    arbiter.release_scan_hold(scan)


def test_the_vara_id_goes_out_on_the_old_dial_before_the_rig_leaves(roam, desk):
    roam, station, _ = roam
    keyed_on = []
    keyer = desk.session.keyer
    desk.session.keyer = lambda *a: keyed_on.append(station.rig.dial()) or keyer(*a)
    desk.hear('PTT ON', 'PTT OFF')
    assert desk.session.owed
    assert roam.command('/band 40 pactor')
    assert keyed_on == [14_105_000] and not desk.session.owed
    assert station.events[-1] == ('tune', 7_120_000) and roam.active.protocol == 'pactor'


def test_a_pactor_cq_owes_no_id_on_leaving(roam, desk, ptc):
    roam, station, _ = roam
    roam.command('/band 20 pactor')
    assert roam.command('/cq')
    for _ in range(200):
        roam.tick()
    assert ptc.peer.unproto
    # A PTC job that did not name us, as an unproto broadcast's would.
    ptc.session.client.direct.events.append(('keyed', 0))
    roam.tick()
    assert ptc.session.owed
    unproto = len(ptc.peer.unproto)
    assert roam.command('/band 20 vara')
    for _ in range(50):
        roam.tick()
    assert roam.active.protocol == 'vara' and desk.ids == []
    assert len(ptc.peer.unproto) == unproto and ptc.host.arq.last_connect is None
    assert station.arbiter.sent == 0, 'no CW ID went through the arbiter'


def test_the_listener_can_leave_the_dial_after_a_pactor_unproto_id(listener, recorded_chat):
    s, records = recorded_chat
    roam = Roam(listener, [Stack('pactor', s.session)], builtin('pchat40'), say=s.said.append)
    key_late_beacon(s)
    records.append(closing_id('unconfirmed'))
    roam.tick()
    assert not records and s.session.owed and listener.dial_hz == 7_120_000
    records.append(closing_id())
    roam.tick()
    assert not records and not s.session.owed
    roam.move(builtin('pchat20'))
    assert not s.lines('The closing ID for')
    assert listener.dial_hz == s.session.flow.dial == 14_120_000


def test_a_failed_readback_returns_to_the_previous_channel(roam, desk, ptc):
    roam, station, said = roam
    station.unconfirmed.add(7_120_000)
    roam.command('/band 40 pactor')
    assert any(line.startswith('not transmitting: station tune') for line in said)
    assert unparked(roam) == ['vara'] and station.rig.dial() == 14_105_000 and said[-1] == 'back on vchat20, listening'
    assert ptc.session.transmit_refusal is not None
    station.unconfirmed.clear()
    roam.command('/band 40 pactor')
    assert unparked(roam) == ['pactor']


def test_a_failed_return_leaves_everything_parked_until_band_retries(roam, desk, ptc):
    roam, station, said = roam
    station.unconfirmed.update({7_120_000, 14_105_000})
    roam.command('/band 40 pactor')
    assert unparked(roam) == [] and roam.active is None and roam.paused in said
    assert station.arbiter.parked == {'vara', 'pactor'} and desk.armed[-1] is False
    sent = len(desk.sent)
    roam.command('/cq')
    assert said[-1] == f'error: {roam.paused}' and len(desk.sent) == sent
    station.unconfirmed.clear()
    roam.command('/band 20')
    assert unparked(roam) == ['vara'] and roam.paused is None and desk.armed[-1] is True


def test_a_call_landing_while_leaving_cancels_the_move(roam, desk):
    roam, station, said = roam
    tunes = len(station.events)
    desk.host.replies['LISTEN OFF'] = ['OK', 'PENDING']
    roam.command('/band 40 pactor')
    assert said[-1] == 'error: a call landed while leaving; move cancelled'
    assert unparked(roam) == ['vara'] and len(station.events) == tunes and desk.armed[-1] is True


def test_a_stack_whose_owner_stops_leaves_and_the_session_carries_on(roam, desk, ptc):
    roam, station, said = roam

    def stopped(timeout=.1):
        raise ConnectionError('chat host failed')
    ptc.session.tick = stopped
    roam.tick(0)
    assert list(roam.stacks) == ['vara'] and unparked(roam) == ['vara'] and 'pactor' in station.arbiter.parked
    assert said[-1].startswith('pactor stopped: chat host failed;') and 'continues on vara alone' in said[-1]
    roam.command('/band 40 pactor')
    assert said[-1] == 'error: pactor is not running in this session'


def test_losing_the_active_stack_moves_to_the_other_protocol_on_the_band(roam, desk, ptc):
    roam, station, said = roam
    roam.command('/band 40 pactor')

    def stopped(timeout=.1):
        raise ConnectionError('PTC owner stopped')
    ptc.session.tick = stopped
    roam.tick(0)
    assert list(roam.stacks) == ['vara'] and unparked(roam) == ['vara']
    assert station.rig.dial() == 7_105_000 and roam.channel.id == 'vchat40'
    desk.session.tick = stopped
    with pytest.raises(Exception, match='no other protocol is running'):
        roam.tick(0)


def test_a_modem_that_did_not_start_leaves_the_other_carrying_the_session(desk):
    station, said = FakeStation(), []
    roam = Roam(station, [Stack('vara', desk.session)], builtin('pchat40'), say=said.append)
    assert said[0] == 'pactor stopped: it did not start; its channels leave the hop and the session continues on vara alone'
    assert roam.active.protocol == 'vara' and roam.channel.id == 'vchat40' and station.rig.dial() == 7_105_000


def test_builtin_channels():
    assert builtin('vchat40').calling_hz == 7_105_000 and builtin('vchat40').protocol == 'vara'
    assert (builtin('pchat60').protocol, builtin('pchat60').band) == ('pactor', 60)
    for ident in ('vchat60', 'pchat99', 'vara40', 'sclx'):
        with pytest.raises(ValueError):
            builtin(ident)


def test_a_parked_session_with_hopping_neither_retunes_nor_identifies(roam, desk):
    roam, station, _ = roam
    desk.do('/beacon hop 40 20')
    roam.command('/band 20 pactor')
    tunes, band_before = list(desk.tunes), desk.session.flow.band
    desk.hear('PTT ON', 'PTT OFF')
    assert desk.session.owed
    desk.host.now += 3600
    for _ in range(50):
        roam.tick(0)
    assert desk.tunes == tunes and desk.session.flow.band == band_before and desk.ids == []
    assert station.rig.dial() == 14_120_000 and roam.channel.id == 'pchat20'
    with station.arbiter.try_hold(protocol='vara') as held:
        assert not held, 'a parked protocol gets no retune hold'
    with station.arbiter.try_hold(protocol='pactor') as held:
        assert held


def test_a_parked_ptc_holding_the_real_scan_lease_leaves_vara_the_rig(desk, ptc):
    """The PTC's %W0 takes the arbiter's scanner lease, as the station's PTC owner does."""
    station, said = FakeStation(), []
    arbiter, held = station.arbiter, []
    link = ptc.link
    hold, release = link.hold_calls, link.release_calls

    def hold_calls():
        if not held:
            token = arbiter.acquire_scan_hold('pactor', eligible=lambda: True)
            if token is None:
                return False
            held.append(token)
        return hold()

    def release_calls():
        if held:
            arbiter.release_scan_hold(held.pop())
        release()
    link.hold_calls, link.release_calls = hold_calls, release_calls
    roam = Roam(station, [Stack('vara', desk.session), Stack('pactor', ptc.session, ptc=link)],
                builtin('vchat20'), say=said.append)
    assert held and arbiter.scan_held and unparked(roam) == ['vara']
    contact = arbiter.claim_contact('vara')
    assert contact is not None, 'VARA answers while the parked PTC holds the lease'
    arbiter.release_contact('vara', contact)
    roam.command('/band 40 pactor')
    assert unparked(roam) == ['pactor'] and not held and not arbiter.scan_held
    roam.command('/band 40 vara')
    assert unparked(roam) == ['vara'] and held
    arbiter.active_protocols = lambda: ('vara',)
    roam.command('/band 20 pactor')
    assert said[-1] == 'error: a call landed while leaving; move cancelled'
    assert unparked(roam) == ['vara'] and 'vara' not in arbiter.parked and station.rig.dial() == 7_105_000


def test_a_pactor_call_landing_as_it_parks_keeps_its_link(roam, ptc):
    roam, station, said = roam
    roam.command('/band 40 pactor')
    vacate = ptc.session.vacate

    def landed():
        vacate()
        assert station.arbiter.claim_contact('pactor') is not None
    ptc.session.vacate = landed
    tunes = len(station.events)
    roam.command('/band 40 vara')
    assert said[-1] == 'error: a call landed while leaving; move cancelled'
    assert unparked(roam) == ['pactor'] and 'pactor' not in station.arbiter.parked
    assert station.arbiter.contact_protocol == 'pactor' and len(station.events) == tunes


def test_a_session_that_cannot_start_listening_is_reported_and_stays_parked(roam, ptc):
    roam, station, said = roam

    def unpark(channel):
        raise OSError('PTC gone')
    ptc.session.unpark = unpark
    assert roam.command('/band 40 pactor')
    assert roam.active is None and 'pactor' in station.arbiter.parked and 'vara' in station.arbiter.parked
    assert said[-1] == roam.paused and 'PTC gone' in roam.paused


def test_a_listen_off_failure_is_reported_not_fatal(roam, desk):
    roam, station, said = roam

    def broken(command):
        raise OSError('host socket closed')
    desk.session.client.request = broken
    assert roam.command('/band 40 pactor')
    assert said[-1] == 'error: host socket closed' and roam.active.protocol == 'vara'
    assert desk.armed[-1] is True, 'staying, the session keys as before'


def test_a_channel_of_another_protocol_is_refused_at_construction(desk, ptc):
    ardop = Channel('ardop40', 'ardop', 40, 7_102_000, None, 'achat')
    with pytest.raises(ValueError, match='ardop40'):
        Roam(FakeStation(), [Stack('vara', desk.session), Stack('pactor', ptc.session, ptc=ptc.link)],
             ardop, say=print)


def test_the_parked_ptc_keeps_its_call_hold_past_the_ten_second_lapse(desk, tmp_path):
    now = [0.0]
    ptc = private_ptc(tmp_path, clock=lambda: now[0])
    Roam(FakeStation(), [Stack('vara', desk.session), Stack('pactor', ptc.session, ptc=ptc.link)],
         builtin('vchat20'), say=print)
    for _ in range(60):
        now[0] += .5
        ptc.session.tick(0)
        assert ptc.host.wait_until is not None and ptc.host.wait_until > now[0], f'calls taken at {now[0]} s'


def test_the_channel_follows_a_session_that_moved_itself(roam, desk):
    roam, station, said = roam
    desk.session.change_band(40, automatic=True)
    desk.drive()
    assert roam.channel.id == 'vchat40'
    roam.command('/band 20')
    assert said[-1] == 'on vchat20: 14105.000 kHz vara' and station.rig.dial() == 14_105_000


def pactor_beacon(ptc, roam, call='OE8RGL'):
    from hfmodem.shrike import pchat_unproto as sc
    ptc.host.channel(ptc.host.ptchn).rx += sc.envelope(1, call, '0A', 'JN66XN')
    for _ in range(40):
        roam.tick()


def test_one_book_numbered_once_across_both_stacks(roam, desk, ptc):
    roam, station, said = roam
    desk.hear('CQFRAME K7QB 500')
    roam.command('/band 40 pactor')
    pactor_beacon(ptc, roam)
    assert desk.session.heard is ptc.session.heard is roam.heard
    assert [(e.n, e.call, e.observation.protocol, e.band) for e in roam.heard] == [
        (1, 'K7QB', 'vara', 20), (2, 'OE8RGL', 'pactor', 40)]


def test_answer_moves_to_a_cross_protocol_row_then_answers_it_there(roam, desk, ptc):
    roam, station, said = roam
    roam.command('/band 40 pactor')
    pactor_beacon(ptc, roam)
    roam.command('/band 20 vara')
    roam.command('/answer 1')
    assert roam.active.protocol == 'pactor' and roam.channel.id == 'pchat40' and station.rig.dial() == 7_120_000
    for _ in range(10):
        roam.tick()
    assert ptc.link.peer == 'OE8RGL', 'answered on the channel it was heard on, after an earlier stay there'
    assert not any(line.startswith('CONNECT ') for line in desk.sent)


def test_a_stale_row_is_refused_before_the_rig_moves(roam, desk, ptc):
    roam, station, said = roam
    desk.hear('CQFRAME K7QB 500')
    roam.command('/band 40 pactor')
    tunes = len(station.events)
    desk.host.now += 15 * 60 + 1
    roam.command('/answer 1')
    assert said[-1] == 'error: heard observation is stale; wait for a fresh observation'
    assert roam.active.protocol == 'pactor' and len(station.events) == tunes
    assert not any(line.startswith('CONNECT ') for line in desk.sent)


def test_answer_moves_then_the_session_there_validates_against_its_plan(roam, desk, ptc):
    roam, station, said = roam
    roam.command('/band 40 pactor')
    pactor_beacon(ptc, roam)
    roam.command('/band 20 vara')
    moved = Channel('pchat40', 'pactor', 40, 7_121_000, 7_121_000, 'pchat')
    roam.lookup = lambda ident: moved if ident == 'pchat40' else builtin(ident)
    roam.command('/answer 1')
    assert roam.active.protocol == 'pactor' and station.rig.dial() == 7_121_000, 'moved before the plan check'
    assert said[-1] == 'error: heard destination changed; select a fresh observation'
    assert ptc.link.peer is None


def test_a_row_decoded_while_parked_is_not_booked(roam, desk, ptc):
    roam, station, said = roam
    pactor_beacon(ptc, roam)
    assert roam.heard == [], 'the PTC heard vchat20 audio, not pchat20'
    roam.command('/band 40 pactor')
    desk.hear('CQFRAME K7QB 500')
    assert roam.heard == []
    pactor_beacon(ptc, roam)
    assert [(e.call, e.observation.protocol, e.band) for e in roam.heard] == [('OE8RGL', 'pactor', 40)]


def test_an_answer_from_an_earlier_stay_holds_dial_peer_protocol_and_attachment(desk):
    desk.hear('CQFRAME K7QB 500')
    entry, session = desk.session.heard[0], desk.session
    session.flow._channel_revision += 1
    assert session.check_answer(1) is entry
    held = entry.observation
    for change, why in ((dict(dial_hz=14_106_000), 'destination changed'), (dict(peer='N0PE'), 'peer or bandwidth'),
                        (dict(protocol='pactor'), 'protocol/profile'), (dict(attachment_epoch='other'), 'stale')):
        entry.observation = replace(held, **change)
        with pytest.raises(ValueError, match=why):
            session.check_answer(1)


def pactor_link(ptc, roam):
    ptc.peer._far.on_host_connect('OE8RGL', 'N0CALL')
    ptc.peer.pump()
    ptc.peer.send(b'1oe8rgl\r')
    for _ in range(400):
        roam.tick()
        if ptc.session.client.connected:
            break
    assert ptc.session.contact is not None


def test_a_cross_channel_answer_or_call_never_ends_a_link(roam, desk, ptc):
    roam, station, said = roam
    desk.hear('CQFRAME K7QB 500')
    roam.command('/band 40 pactor')
    pactor_link(ptc, roam)
    tunes = len(station.events)
    for line in ('/answer 1', '/call K7QB', '/call K7QB vchat40'):
        roam.command(line)
        assert said[-1] == 'error: linked with OE8RGL; /bye first', line
    assert ptc.session.client.connected and roam.active.protocol == 'pactor' and len(station.events) == tunes


def test_the_channel_is_the_sessions_plan_where_no_channel_is_built_in(roam, desk):
    roam, station, said = roam
    roam.lookup = lambda ident: builtin(ident) if ident != 'vchat40' else builtin('nowhere')
    desk.session.change_band(40, automatic=True)
    desk.drive()
    assert (roam.channel.protocol, roam.channel.band) == ('vara', 40)


def test_answer_on_the_current_channel_needs_no_move(roam, desk):
    roam, station, said = roam
    tunes = len(station.events)
    desk.hear('CQFRAME K7QB 500')
    roam.command('/answer 1')
    assert len(station.events) == tunes and any(line.startswith('CONNECT W9SSJ K7QB') for line in desk.sent)
    roam.command('/answer 9')
    assert said[-1] == 'error: /answer N: N is 1 to 1'


def test_call_goes_where_the_call_was_last_heard_within_fifteen_minutes(roam, desk, ptc):
    roam, station, said = roam
    desk.hear('CQFRAME K7QB 500')
    roam.command('/band 40 pactor')
    roam.command('/call K7QB')
    assert roam.active.protocol == 'vara' and station.rig.dial() == 14_105_000
    assert any(line.startswith('CONNECT W9SSJ K7QB') for line in desk.sent)


def test_call_stays_here_when_the_call_was_heard_too_long_ago(roam, desk, ptc):
    roam, station, said = roam
    desk.hear('CQFRAME K7QB 500')
    roam.command('/band 40 pactor')
    desk.host.now += 15 * 60 + 1
    tunes = len(station.events)
    roam.command('/call K7QB')
    for _ in range(10):
        roam.tick()
    assert roam.active.protocol == 'pactor' and len(station.events) == tunes
    assert ptc.link.peer == 'K7QB', 'called here, on PACTOR'
    assert not any(line.startswith('CONNECT ') for line in desk.sent)


def test_call_on_a_named_channel(roam, desk):
    roam, station, said = roam
    roam.command('/call K7QB vchat40')
    assert roam.channel.id == 'vchat40' and station.rig.dial() == 7_105_000
    assert any(line.startswith('CONNECT W9SSJ K7QB') for line in desk.sent)
    roam.command('/call K7QB nowhere')
    assert said[-1] == 'error: no channel nowhere'


def test_pactor_call_options_are_refused_for_vara_before_the_rig_moves(roam, desk, ptc):
    roam, station, said = roam
    desk.hear('CQFRAME K7QB 500')
    roam.command('/band 40 pactor')
    tunes = len(station.events)
    for line in ('/call K7QB vchat40 p1', '/answer 1 robust'):
        roam.command(line)
        assert said[-1] == 'error: [p1|p2|p3|p4] [normal|robust|longpath] are PACTOR call options', line
    assert len(station.events) == tunes and roam.channel.id == 'pchat40'
    roam.command('/band 20 vara')
    roam.command('/call K7QB 3 normal')
    assert desk.said[-1] == 'error: [p1|p2|p3|p4] [normal|robust|longpath] are PACTOR call options'
    assert not any(line.startswith('CONNECT ') for line in desk.sent)


def test_the_type4_entry_knob_is_refused_for_vara_before_the_rig_moves(roam, desk, ptc):
    roam, station, said = roam
    desk.hear('CQFRAME K7QB 500')
    roam.command('/band 40 pactor')
    tunes = len(station.events)
    for line in ('/call K7QB vchat40 type4', '/answer 1 type4'):
        roam.command(line)
        assert said[-1] == 'error: type4 is a PACTOR call option', line
    assert len(station.events) == tunes and roam.channel.id == 'pchat40'
    roam.command('/band 20 vara')
    roam.command('/call K7QB type4')
    assert said[-1] == 'error: type4 is a PACTOR call option'
    roam.command('/call K7QB 3 type4')
    assert desk.said[-1] == 'error: type4 is a PACTOR call option'
    assert not any(line.startswith('CONNECT ') for line in desk.sent)


def test_pactor_call_options_go_with_the_call_to_the_channel_it_is_placed_on(roam, desk, ptc):
    roam, station, said = roam
    roam.command('/call K7QB pchat40 p2 normal')
    for _ in range(10):
        roam.tick()
    assert roam.channel.id == 'pchat40' and ptc.link.peer == 'K7QB'
    assert ptc.host.arq.last_connect == ('K7QB', 'normal') and ptc.host.settings['MYLEVEL'] == '2'


def test_a_frame_decoded_on_the_old_dial_during_the_move_is_not_booked_on_the_new_one(roam, desk, ptc):
    from hfmodem.shrike import pchat_unproto as sc
    roam, station, said = roam
    ptc.host.channel(ptc.host.ptchn).rx += sc.envelope(1, 'OE8RGL', '0A', 'JN66XN')
    for _ in range(40):
        ptc.host.tick()
    roam.command('/band 20 pactor')
    desk.host.lines('CQFRAME K7QB 500')
    roam.command('/band 20 vara')
    for _ in range(40):
        roam.tick()
    assert roam.heard == []
    pactor_beacon(ptc, roam)
    assert roam.heard == [], 'heard by the parked PTC'


def test_a_separate_receivers_rows_and_gaps_reach_a_parked_session(roam, ptc):
    from hfmodem.shrike import pchat_unproto as sc
    roam, station, said = roam
    raw = sc.envelope(1, 'OE8RGL', '0A', 'JN66XN')
    envelope = dict(monitor=dict(unproto=True, event='envelope', raw=raw.hex(), first_heard=1.0, last_heard=2.0,
                                 source='rx2', epoch=0))
    roam.command('/band 40 pactor')
    first = ptc.session.ingest_monitor(envelope, channel='monitor:rx2', band=40, dial_hz=7_130_000)
    roam.command('/band 40 vara')
    later = dict(envelope, monitor=dict(envelope['monitor'], first_heard=3.0, last_heard=4.0))
    assert ptc.session.ingest_monitor(later, channel='monitor:rx2', band=40, dial_hz=7_130_000) is not None
    ptc.session.ingest_monitor(dict(monitor=dict(unproto=True, event='gap', source='rx2', epoch=0)),
                               channel='monitor:rx2', band=40, dial_hz=7_130_000)
    assert first.observation.coverage_complete is False
    assert [e.observation.actionable for e in roam.heard] == [False, False]


def hop_to(roam, wall, minutes=15):
    wall[0] += minutes * 60
    roam.tick()


def test_the_hop_alternates_protocol_within_each_band(roam, desk, ptc, wall):
    roam, station, said = roam
    roam.command('/beacon hop 40 20')
    assert [c.id for c in roam.hop.channels] == ['vchat40', 'pchat40', 'vchat20', 'pchat20']
    roam.tick()
    seen = [roam.channel.id]
    for _ in range(4):
        hop_to(roam, wall)
        seen.append(roam.channel.id)
    assert seen == ['vchat40', 'pchat40', 'vchat20', 'pchat20', 'vchat40']
    assert [e[1] for e in station.events] == [14_105_000, 7_105_000, 7_120_000, 14_105_000, 14_120_000, 7_105_000]


def test_a_protocol_filter_hops_that_protocols_channels_alone(roam, desk, ptc, wall):
    roam, station, said = roam
    roam.command('/beacon hop 80 40 20 scl')
    assert [c.id for c in roam.hop.channels] == ['pchat80', 'pchat40', 'pchat20']
    assert said[-1].startswith('beacon hopping rotation, pactor only: pchat80, pchat40, pchat20, every 15 min')
    roam.tick()
    seen = [roam.channel.id]
    for _ in range(3):
        hop_to(roam, wall)
        seen.append(roam.channel.id)
    assert seen == ['pchat80', 'pchat40', 'pchat20', 'pchat80']
    roam.command('/beacon hop status')
    assert any(line.startswith('Beacon hopping rotation, pactor only every 15 min') for line in said)
    roam.command('/beacon hop auto VARAC 40')
    assert [c.id for c in roam.hop.channels] == ['vchat40'] and roam.hop.protocol == 'vara'


@pytest.mark.parametrize('spelling', ['80m 40M', '80,40', '80, 40', '80 m 40 m', '80m,40m every 20'])
def test_band_spellings(roam, spelling):
    roam, station, said = roam
    roam.command(f'/beacon hop {spelling}')
    assert [c.id for c in roam.hop.channels] == ['vchat80', 'pchat80', 'vchat40', 'pchat40'], said[-1]


@pytest.mark.parametrize('suffix, word', [('80 xyz', 'xyz'), ('80 40 80', '80'), ('80 pactor vara', 'vara'),
                                          ('80 every', 'every'), ('80 every 15 20', 'every')])
def test_a_refused_hop_names_the_word_it_did_not_understand(roam, suffix, word):
    roam, station, said = roam
    roam.command('/beacon hop ' + suffix)
    assert said[-1] == (f"error: didn't understand {word!r} in /beacon hop; "
                        'use /beacon hop [auto] BANDS [vara|pactor|ardop|mercury|data2g|aether|ion|ohf2800|modem73|js8|rpr|packet|sitor|sabir] '
                        '[every MINUTES], bands named once')
    assert not roam.hop.channels


def test_band_takes_the_same_spellings(roam):
    roam, station, said = roam
    roam.command('/band 40m scl')
    assert roam.channel.id == 'pchat40'


def test_operator_command_lines_reach_the_session_log(desk, ptc, wall):
    logged = []
    roam = Roam(FakeStation(), [Stack('vara', desk.session), Stack('pactor', ptc.session, ptc=ptc.link)],
                builtin('vchat20'), say=lambda text: None, log=logged.append, clock=lambda: wall[0])
    roam.command('/beacon hop 80 xyz')
    roam.command('hello there')
    assert logged == ['operator: /beacon hop 80 xyz']


def test_each_step_asks_one_beacon_on_arrival_once_clear_and_spaces_them(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20 every 5')
    roam.tick()
    assert roam.channel.id == 'vchat20' and desk.session.beacon_pending
    assert roam.beacon_min == 5 and roam.hop.minutes == 5
    for _ in range(80):
        roam.tick()
    assert BEACON in desk.sent and not desk.session.beacon_pending
    hop_to(roam, wall, 5)
    assert roam.channel.id == 'pchat20'
    hop_to(roam, wall, 2)
    hop_to(roam, wall, 3)
    assert roam.channel.id == 'vchat20' and desk.session.beacon_pending, 'five minutes since its last beacon'


def test_a_step_due_during_a_link_waits_a_full_interval(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20 40')
    roam.tick()
    desk.session.stop()
    desk.hear('CONNECTED N0BBS W9SSJ 500')
    tunes = len(station.events)
    hop_to(roam, wall)
    assert said[-1] == 'hop step deferred 15 min: a link, call or transmission is up'
    assert len(station.events) == tunes and roam.hop.due == wall[0] + 900
    desk.hear('DISCONNECTED')
    for _ in range(20):
        roam.tick()
    hop_to(roam, wall)
    assert roam.channel.id == 'pchat20'


def test_an_operator_command_acts_now_and_holds_the_hop_until_it_is_over(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20 40')
    roam.tick()
    desk.session.stop()
    hop_to(roam, wall, 10)
    roam.command('/cq')
    assert desk.session.intent == 'cq' and desk.session.steps is not None, 'the CQ started at once'
    assert roam.hop.held
    for _ in range(200):
        roam.tick()
        if any(line.startswith('CQFRAME W9SSJ') for line in desk.sent):
            break
    assert any(line.startswith('CQFRAME W9SSJ') for line in desk.sent) and roam.channel.id == 'vchat20'
    hop_to(roam, wall, 10)
    assert roam.channel.id == 'vchat20', 'held while the operator transmits'
    for _ in range(2000):
        roam.tick()
        if not roam.hop.held:
            break
    assert not roam.hop.held and roam.hop.due == wall[0] + 900, 'a full dwell where the contact ended'


def test_a_band_that_fails_leaves_the_hop_until_named(roam, desk, wall):
    roam, station, said = roam
    station.unconfirmed.add(7_120_000)
    roam.command('/beacon hop 40 every 5')
    roam.tick()
    desk.session.stop()
    hop_to(roam, wall, 5)
    assert roam.failed_bands == {40} and roam.channel.id == 'vchat40'
    hop_to(roam, wall, 5)
    hop_to(roam, wall, 5)
    assert roam.channel.id == 'vchat40' and roam.failed_bands == {40}
    station.unconfirmed.clear()
    roam.command('/band 40 pactor')
    assert roam.failed_bands == set() and roam.channel.id == 'pchat40'


def test_a_stopped_stacks_channels_leave_the_hop(roam, ptc, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20 40')

    def stopped(timeout=.1):
        raise ConnectionError('PTC owner stopped')
    ptc.session.tick = stopped
    for _ in range(4):
        hop_to(roam, wall)
        assert roam.active.protocol == 'vara'
    assert [c.id for c in roam._candidates()] == ['vchat20', 'vchat40']


def test_hop_auto_explores_then_scores_and_says_why(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop auto 40 20')
    roam.tick()
    assert 'hop to pchat20: explore: never here; tie, current band' in said and roam.channel.id == 'pchat20'
    said.clear()
    roam.command('/beacon hop status')
    assert said[0].startswith('Beacon hopping auto every 15 min')
    assert any(line.startswith('  vchat40:') for line in said) and said[-1].startswith('  pick ')


def test_a_hop_step_running_defers_answer_and_call(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20')
    roam.tick()
    assert desk.session.beacon_pending
    desk.session.intent, desk.session.steps = 'beacon', iter(())
    roam.command('/call K7QB vchat40')
    assert said[-1] == "/call goes once the hop's arrival beacon is out" and roam.channel.id == 'vchat20'
    desk.session.intent, desk.session.steps, desk.session._beacon_now = None, None, False
    roam.tick()
    assert roam.channel.id == 'vchat40' and any(line.startswith('CONNECT W9SSJ K7QB') for line in desk.sent)


def test_a_pending_arrival_beacon_gives_way_to_the_operator(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20')
    roam.tick()
    roam.command('/call K7QB vchat40')
    assert roam.channel.id == 'vchat40' and BEACON not in desk.sent
    assert any(line.startswith('CONNECT W9SSJ K7QB') for line in desk.sent)


def test_beacon_minimum_rules(roam, desk):
    roam, station, said = roam
    roam.command('/beacon 4')
    assert said[-1].startswith('error: beacons are at least 5 min apart') and roam.beacon_min == 15
    roam.command('/beacon 7')
    assert roam.beacon_min == 7 and desk.session.beacon == 7
    roam.command('/beacon hop 20 every 6')
    assert roam.beacon_min == 6 and desk.session.beacon is None
    roam.command('/beacon off')
    assert not roam.hop.channels


def test_quit_closes_both_sessions(roam, desk, ptc):
    roam, station, said = roam
    roam.quit()
    assert desk.session._quitting and ptc.session._quitting


def test_a_vara_to_pactor_hop_keys_the_owed_id_on_the_old_dial_first(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20')
    roam.tick()
    desk.session.stop()
    keyed_on, keyer = [], desk.session.keyer
    desk.session.keyer = lambda *a: keyed_on.append(station.rig.dial()) or keyer(*a)
    desk.hear('PTT ON', 'PTT OFF')
    assert desk.session.owed
    tunes = len(station.events)
    hop_to(roam, wall)
    assert roam.channel.id == 'pchat20' and keyed_on == [14_105_000] and not desk.session.owed
    assert station.events[tunes:] == [('tune', 14_120_000)]


def test_a_ptc_fault_during_a_hop_loses_pactor_and_vara_carries_on(roam, desk, ptc, wall):
    from hfhost.ptc import PtcError
    roam, station, said = roam
    roam.command('/beacon hop 20')
    roam.tick()
    desk.session.stop()

    def fault():
        raise PtcError('PTC stopped answering')
    ptc.link.release_calls = fault
    hop_to(roam, wall)
    assert list(roam.stacks) == ['vara'] and roam.channel.id == 'vchat20' and roam.active.protocol == 'vara'
    assert any(line.startswith('pactor stopped: PTC stopped answering') for line in said)
    assert [c.id for c in roam._candidates()] == ['vchat20']


def test_beacon_off_works_while_everything_is_parked_and_stays_off(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 40 20')
    station.unconfirmed.update({7_105_000, 14_105_000})
    roam.tick()
    assert roam.active is None and roam.hop.paused
    roam.command('/beacon off')
    assert said[-1] == 'beacon hopping off' and not roam.hop.channels
    station.unconfirmed.clear()
    roam.command('/band 20')
    assert roam.channel.id == 'vchat20' and 'beacon hopping resumes here' not in said
    hop_to(roam, wall)
    assert roam.channel.id == 'vchat20' and not desk.session.beacon_pending


def test_a_refused_call_does_not_hold_the_hop(roam, desk, wall):
    roam, station, said = roam
    roam.command('/beacon hop 20')
    roam.tick()
    desk.session.stop()
    roam.command('/call K7QB nowhere')
    assert said[-1] == 'error: no channel nowhere' and not roam.hop.held


def test_losing_the_last_protocol_ends_the_console_rather_than_reporting_an_error(roam, desk, ptc, wall):
    from hfhost.ptc import PtcError
    roam, station, said = roam
    roam.command('/band 20 pactor')
    del roam.stacks['vara']

    def fault():
        raise PtcError('PTC stopped answering')
    ptc.session.vacate = fault
    with pytest.raises(Stopped, match='no other protocol is running'):
        roam.command('/band 40')
    assert roam.active is None and roam.stacks == {} and 'pactor' in station.arbiter.parked


def test_losing_the_last_protocol_in_a_hop_step_ends_the_console(roam, desk, ptc, wall):
    from hfhost.ptc import PtcError
    roam, station, said = roam
    roam.command('/band 20 pactor')

    def stopped(timeout=.1):
        raise ConnectionError('VARA owner stopped')
    desk.session.tick = stopped
    roam.tick()
    roam.command('/beacon hop 20 40')
    roam.tick()
    assert list(roam.stacks) == ['pactor'] and roam.channel.id == 'pchat20'

    def fault():
        raise PtcError('PTC stopped answering')
    ptc.link.release_calls = fault
    with pytest.raises(Stopped):
        hop_to(roam, wall)
    assert roam.active is None and roam.stacks == {}


def test_a_dead_vara_owner_loses_vara_and_keeps_the_band(desk, ptc, wall):
    station, said = FakeStation(), []

    def stopped(work):
        raise ConnectionAbortedError('VARA station owner is not running')
    roam = Roam(station, [Stack('vara', desk.session, owner=stopped), Stack('pactor', ptc.session, ptc=ptc.link)],
                builtin('pchat20'), say=said.append, clock=lambda: wall[0])
    roam.command('/band 20 vara')
    assert list(roam.stacks) == ['pactor'] and roam.channel.id == 'pchat20' and roam.active.protocol == 'pactor'
    assert roam.failed_bands == set()
    assert any(line.startswith('vara stopped: VARA station owner is not running') for line in said)


def test_losing_vara_while_its_last_keying_holds_the_rig_moves_once_the_rig_is_lent(roam, desk, ptc):
    roam, station, said = roam
    roam.command('/band 40')
    held = station.arbiter.claim_contact('vara')
    assert held is not None

    def failed(timeout=.1):
        raise HostError('chat host failed: VARA station capture discontinuity/overflow')
    desk.session.tick = failed
    roam.tick(0)
    assert list(roam.stacks) == ['pactor'] and roam.active is None
    assert said[-1] == ('every session is parked: the station would not lend the rig for tuning; '
                        'pchat40 follows once it is lent')
    roam.tick(0)
    assert said[-1].startswith('every session is parked'), 'said once while it waits'
    station.arbiter.release_contact('vara', held)
    roam.tick(0)
    assert roam.active.protocol == 'pactor' and roam.channel.id == 'pchat40' and station.rig.dial() == 7_120_000
    assert roam.paused is None and roam.waiting is None and roam.failed_bands == set()
    assert unparked(roam) == ['pactor'] and station.arbiter.parked == {'vara'}


def test_a_move_the_station_will_not_lend_the_rig_for_waits_rather_than_dropping_the_band(roam, desk, ptc):
    roam, station, said = roam
    keying = station.arbiter.try_hold()
    assert keying.__enter__()
    roam.command('/band 40 pactor')
    assert roam.active is None and roam.waiting.id == 'vchat20' and roam.failed_bands == set()
    assert station.rig.dial() == 14_105_000, 'the rig never moved'
    roam.command('/cq')
    assert said[-1] == f'error: {roam.paused}'
    keying.__exit__(None, None, None)
    roam.tick(0)
    assert roam.active.protocol == 'vara' and roam.channel.id == 'vchat20' and roam.paused is None
    roam.command('/band 40 pactor')
    assert roam.active.protocol == 'pactor' and roam.channel.id == 'pchat40'


def test_quit_works_with_every_session_parked(roam, desk, ptc):
    roam, station, said = roam
    station.unconfirmed.update({7_120_000, 14_105_000})
    roam.command('/band 40 pactor')
    assert roam.active is None and roam.paused
    assert roam.command('/quit') is False
    assert not any(line.startswith('error:') for line in said)
    roam.quit()
    assert desk.session._quitting and ptc.session._quitting


# -- the operator is one across protocols ---------------------------------------------

def run(roam, ptc, done):
    for _ in range(800):
        ptc.host.tick()
        roam.tick(0)
        if done():
            return
    raise AssertionError('\n'.join(ptc.said[-20:]))


def pactor_caller(ptc, roam, call='OE8RGL'):
    ptc.peer._far.on_host_connect(call, 'N0CALL')
    ptc.peer.pump()
    ptc.peer.send(f'1{call.lower()}\r'.encode())
    run(roam, ptc, lambda: ptc.session.contact is not None)


@pytest.mark.parametrize('remind', [False, True])
def test_pactor_chat_reminder_never_writes_to_the_ptc(roam, ptc, remind):
    roam, _, _ = roam
    roam.command('/channel pchat20')
    session = ptc.session
    session.id_interval_s, session.id_reminder = 60., remind
    pactor_caller(ptc, roam)
    now = session.client.clock()
    session.client.clock = lambda: now
    before = bytes(ptc.peer.received)
    sent = ptc.host.arq.payload_ledger.accepted
    for interval in range(1, 4):
        now += 60
        for _ in range(5):
            ptc.host.tick()
            roam.tick(0)
        assert session.client.connected and not session._identifying
        assert ptc.host.arq.payload_ledger.accepted == sent
        assert bytes(ptc.peer.received) == before
        assert sum('type N0CALL in your text' in line for line in ptc.said) == (interval if remind else 0)


def test_away_set_on_vara_greets_a_pactor_caller_after_a_hop(roam, ptc):
    roam, _, _ = roam
    roam.command('/away Gone to the shed')
    roam.command('/channel pchat20')
    assert ptc.session.away == 'Gone to the shed'
    pactor_caller(ptc, roam)
    run(roam, ptc, lambda: b'<AWAY>' in bytes(ptc.peer.received))
    assert b'<AWAY>\r\nGone to the shed' in bytes(ptc.peer.received)
    assert 'away greeting sent to OE8RGL' in ptc.said


def test_away_set_with_every_session_parked_holds_where_one_unparks_and_back_clears_both(roam, desk, ptc):
    roam, station, said = roam
    roam.command('/auto off')
    assert not ptc.session.auto
    station.unconfirmed.update({7_120_000, 14_105_000})
    roam.command('/band 40 pactor')
    assert roam.active is None
    roam.command('/away')
    assert desk.session.away == ptc.session.away == vchat.DEFAULT_AWAY
    assert desk.session.auto and ptc.session.auto, 'away answers'
    assert desk.armed[-1] is False, 'nothing parked is armed by it'
    station.unconfirmed.clear()
    roam.command('/channel pchat20')
    assert roam.active.protocol == 'pactor' and ptc.session.away == vchat.DEFAULT_AWAY
    desk.session.new_vmails += 2
    roam.command('/back')
    assert desk.session.away is None and ptc.session.away is None
    assert ptc.said[-1] == 'back; 2 new VMails'
    roam.command('/channel vchat20')
    assert desk.session.away is None and desk.armed[-1] is True


def test_auto_and_verbose_follow_the_operator_and_power_reaches_the_rigs_cat(roam, desk, ptc):
    roam, _, _ = roam
    watts = []
    desk.session.power = lambda w: watts.append(w) or w or 20.0
    roam.command('/auto off')
    roam.command('/verbose on')
    roam.command('/channel pchat20')
    assert not ptc.session.auto and ptc.session.verbose
    assert 'auto-answer off' in ptc.said[-1]
    roam.command('/power 10')
    assert watts == [10.0] and desk.said[-1] == 'power set to 10 W (no clamp)'
    roam.command('/auto on')
    roam.command('/channel vchat20')
    assert desk.session.auto and desk.armed[-1] is True


def test_one_console_has_one_parking_store_and_both_stacks_park_vmail(tmp_path, wall):
    desk = Desk(mailbox=tmp_path / 'vmail', **{BEACON: CQ_DONE})
    ptc = private_ptc(tmp_path)
    assert desk.session.parking.store.available and ptc.session.parking.store.available
    roam = Roam(FakeStation(), [Stack('vara', desk.session), Stack('pactor', ptc.session, ptc=ptc.link)],
                builtin('vchat20'), say=[].append, clock=lambda: wall[0])
    store = desk.session.parking.store
    assert ptc.session.parking.store is store and store.available
    for channel in ('vchat20', 'pchat20'):
        roam.command(f'/channel {channel}')
        roam.command(f'/vmail park N0TEST from {channel}')
        roam.command('body')
        roam.command('.')
    roam.command('/status')
    assert any('VMail parking on' in line for line in ptc.said)
    assert not any('VMail parking unavailable' in line for line in ptc.said)
    on_disk = ChatRows(tmp_path / 'vmail').records
    assert [(row['owner'], row['subject']) for row in on_disk] == [
        ('W9SSJ', 'from vchat20'), ('N0CALL', 'from pchat20')]


def test_a_pactor_caller_is_not_offered_a_vmail_it_cannot_leave(roam, ptc):
    roam, _, _ = roam
    roam.command('/away')
    roam.command('/channel pchat20')
    pactor_caller(ptc, roam)
    run(roam, ptc, lambda: b'<AWAY>' in bytes(ptc.peer.received))
    assert b'<AWAY>\r\nAway from the station.' in bytes(ptc.peer.received)
    assert b'VMail' not in bytes(ptc.peer.received)


def test_the_away_echo_says_where_a_vmail_may_be_left(roam, desk, ptc):
    roam, _, _ = roam
    roam.command('/away')
    assert desk.said[-1].startswith(f'away: a caller gets <AWAY> and "{vchat.DEFAULT_AWAY}", '
                                    'callers on VARA may leave VMails, and is closed at')
    ptc.session.operator = vchat.Operator()
    ptc.session.command('/away')
    assert ', no VMail is offered, ' in ptc.said[-1]


def test_a_session_built_without_init_has_its_own_operator():
    a, b = vchat.Session.__new__(vchat.Session), vchat.Session.__new__(vchat.Session)
    a.auto = False
    assert not a.auto and b.auto and b.away is None and a.operator is not b.operator


def test_a_pactor_arrival_beacon_after_a_vara_beacon_goes_out(tmp_path):
    """12-11 2352Z: the hop from vchat40 to pchat40 had its arrival beacon refused (the host
    answered WRONG). The station counted the VARA beacon as unidentified, so its PTC
    refused U with an ID owed, though the beacon named us."""
    from hfmodem.shrike.station_runtime import StationPtcRuntime
    from hfmodem.station.arbiter import Identity
    from hfmodem.station.contact import ContactOwner
    station, said, now, wall = FakeStation(), [], [0.0], [1_800_000_000.0]
    # No interval: any unidentified burst owes the ID at once.
    station.arbiter.identity = Identity('W9SSJ', interval_s=0)
    desk = Desk(**{BEACON: lambda: station.arbiter.identity.note_transmitted() or CQ_DONE})
    desk.session.station_identified = station.arbiter.identity.note_sent
    ptc = private_ptc(tmp_path, clock=lambda: now[0])
    owner = ContactOwner(station.arbiter, 'pactor')
    runtime = SimpleNamespace(_other_active=lambda: False, contact=owner, link=SimpleNamespace(station=station))

    def validate():
        StationPtcRuntime._validate_unproto(runtime)
        owner.release_if(lambda: True)
    ptc.peer.validate_host_unproto = validate
    roam = Roam(station, [Stack('vara', desk.session), Stack('pactor', ptc.session, ptc=ptc.link)],
                builtin('vchat20'), say=said.append, clock=lambda: wall[0])

    def run(until):
        for _ in range(600):
            if until():
                return
            now[0] += .1
            desk.host.now += .1
            roam.tick()
        raise AssertionError(said[-2:] + ptc.said[-2:])
    roam.command('/beacon hop 40 every 10')
    run(lambda: BEACON in desk.sent and not desk.session.beacon_pending)
    assert roam.channel.id == 'vchat40'
    wall[0] += 600
    run(lambda: ptc.peer.unproto or any(line.startswith('beacon not sent') for line in ptc.said))
    assert roam.channel.id == 'pchat40' and len(ptc.peer.unproto) == 1, ptc.said[-3:]
    assert not station.arbiter.identity.due


@pytest.mark.parametrize('interval', ['15', '15 minutes', '15 min', '15m'])
def test_hop_accepts_minute_units(roam, interval):
    roam, _, said = roam
    roam.command('/beacon hop auto 80 40 vara every ' + interval)
    assert roam.hop.minutes == 15, said
    assert [c.id for c in roam.hop.channels] == ['vchat80', 'vchat40']


def test_operator_hop_ends_broadcast_hold_and_beacons_on_arrival(roam, desk):
    roam, _, said = roam
    # This fake host has no KISS port; selection itself sends no broadcast.
    desk.session.broadcast.idle = lambda **kw: None
    roam.command('/all cf')
    assert desk.session.broadcast.selected == desk.flow.dial
    roam.command('/beacon hop auto 80 40 vara every 5')
    assert 'broadcast hold ended for the hop' in desk.said
    roam.tick()
    for _ in range(200):
        roam.tick()
        if BEACON in desk.sent:
            break
    assert desk.session.broadcast.selected is None
    assert BEACON in desk.sent, (said, desk.said)


def test_a_bare_station_broadcasts_only_in_the_active_mode(roam, desk):
    roam, _, said = roam
    desk.session.broadcast.idle = lambda **kw: None
    roam.command('/all pactor cf')
    assert said[-1] == 'error: /all pactor needs pactor active. Use /band N pactor'
    assert desk.session.broadcast.selected is None
    roam.command('/all cf vara')
    assert desk.session.broadcast.selected == desk.flow.dial
