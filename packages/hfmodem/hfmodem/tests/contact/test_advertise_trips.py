# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest

from hfmodem.contact.chat_roam import CLEAR_WAIT_S, Roam, Stack, advertise_words, builtin
from hfmodem.contact.vchat import QSY_INVITE_S
from hfmodem.station.listener import MODES
from hfmodem.tests.contact.test_listener_chat import FakeSession
from hfmodem.tests.station.test_listener import listener as listener

HOME = 14_112_000


class Air:
    """What the fake sessions key, on which channel, and which channels are occupied."""

    def __init__(self, listener):
        self.listener, self.now, self.sent, self.busy, self.ids = listener, [100.], [], set(), []

    def here(self):
        return self.listener.channel.id

    def clear(self):
        return self.here() not in self.busy


class Trip(FakeSession):
    """A session that keys a pending beacon or broadcast on its next tick, once its channel is clear."""

    def __init__(self, mode, air):
        super().__init__()
        self.mode, self.air = mode, air
        self.hopping = SimpleNamespace(last_tx={})
        self.client = SimpleNamespace(connected=False, bandwidth=500, mycall='W9SSJ', link_generation=1,
                                      check_broadcast=self.check_broadcast, finish=self.identify)
        self.broadcast = SimpleNamespace(active=False, waiting=None, selected=None, outcome=None)
        self.flow.qsy_phase, self.flow.qsy_receiving = None, False
        self.peer, self.homes = None, []

    def check_broadcast(self, text):
        if self.mode == 'ardop' and len(text.encode()) > 36:
            raise ValueError('an ARDOP broadcast is one FEC frame')

    def _identify_steps(self):
        return ()

    def identify(self, steps):
        self.air.ids.append((self.mode, self.air.here()))
        self.owed = False

    def beacon_now(self):
        self.beacon_pending = True

    def stop(self):
        self.beacon_pending = False
        self.broadcast.waiting = None

    def command(self, line):
        self.calls.append(line)
        if line == '/all cf':
            self.broadcast.selected = self.flow.dial
        elif line.startswith('/all '):
            self.broadcast.waiting, self.broadcast.outcome = line[5:], None

    def end_broadcast_hold(self, purpose):
        self.broadcast.selected = None

    def on_calling_channel(self):
        return self.flow.dial == self.flow.channel_plan.calling_hz

    def take_home(self, dial):
        self.homes.append((self.air.here(), dial))

    def tick(self, timeout):
        if not self.air.clear():
            return
        if self.beacon_pending:
            self.beacon_pending = False
            self.hopping.last_tx[self.flow.band] = self.air.now[0]
            self.air.sent.append((self.air.here(), self.mode, 'beacon'))
        if self.broadcast.waiting is not None:
            text, self.broadcast.waiting = self.broadcast.waiting, None
            self.broadcast.outcome = 'complete'
            self.air.sent.append((self.air.here(), self.mode, text))


@pytest.fixture
def trip(listener):
    air = Air(listener)
    roam = Roam(listener, [Stack(mode, Trip(mode, air)) for mode in MODES], builtin('vchat20'),
                say=listener.warnings.append, clock=lambda: air.now[0])
    roam.command(f'/home {HOME}')
    return roam, air


def run(roam, air, seconds, until=lambda: False):
    for _ in range(int(seconds)):
        roam.tick(0)
        if until():
            return
        air.now[0] += 1


def home(roam):
    return roam.hop.advert.stage is None and roam.channel.dial_hz == HOME


def test_advertise_grammar_fits_the_hop_spellings():
    assert advertise_words('40 20 every 30'.split()) == ([40, 20], (), 30, None)
    assert advertise_words('40m,20 m pactor ardop every 30 min dwell 90s'.split()) == (
        [40, 20], ('pactor', 'ardop'), 30, 90)
    with pytest.raises(ValueError, match="didn't understand 'often'"):
        advertise_words('40 often'.split())


def test_home_is_off_the_calling_frequencies_and_advertising_needs_one(listener):
    roam = Roam(listener, [Stack(mode, FakeSession()) for mode in MODES], builtin('vchat20'),
                say=listener.warnings.append)
    roam.command('/advertise 40 every 30')
    assert listener.warnings[-1] == 'error: advertising needs a home dial: /home HZ, or launch with --dial'
    roam.command('/home 14105000')
    assert 'is a calling frequency' in listener.warnings[-1] and roam.home is None
    roam.command(f'/home {HOME}')
    assert roam.channel.dial_hz == HOME and listener.station.rig.hz == HOME
    roam.command('/home')
    assert listener.warnings[-1] == 'home 14112.000 kHz USB (20 m)'


def test_a_trip_visits_each_calling_frequency_beacons_and_broadcasts_per_mode_and_returns_home(trip):
    roam, air = trip
    roam.command('/advertise 40 20 every 30 dwell 60')
    run(roam, air, 3600, until=lambda: home(roam))
    assert home(roam) and listener_dial(roam) == HOME
    stops = ['vchat40', 'pchat40', 'vchat20', 'pchat20']
    assert list(dict.fromkeys(stop for stop, _, _ in air.sent)) == stops
    for stop in stops:
        here = [(mode, what) for at, mode, what in air.sent if at == stop]
        first = 'vara' if stop.startswith('vchat') else 'pactor'
        assert [mode for mode, what in here if what == 'beacon'][0] == first
        assert sorted(mode for mode, what in here if what == 'beacon') == sorted(MODES)
        broadcasts = {mode: what for mode, what in here if what != 'beacon'}
        assert set(broadcasts) == set(MODES)
        assert broadcasts['vara'] == broadcasts['pactor'] == 'W9SSJ BBS on 14112.0 USB · VARA PACTOR ARDOP'
        assert broadcasts['ardop'] == 'BBS 14112.0 USB VARA PACTOR ARDOP', 'the form one FEC frame carries'
        assert [what == 'beacon' for _, what in here] == [True] * 3 + [False] * 3, 'beacons first, then broadcasts'
    assert all(not s.session.broadcast.selected for s in roam.stacks.values())
    roam.command('/advertise status')
    status = roam.listener.warnings[-2:]
    assert 'next trip in' in status[0] and 'home 14112.000 kHz USB (20 m)' in status[0]
    assert status[1].startswith('  last trip: 0 min ago: vchat40: beacon vara, pactor, ardop; broadcast vara')


def listener_dial(roam):
    return roam.listener.station.rig.hz


def test_the_next_trip_goes_every_n_minutes_and_custom_text_is_sent(trip):
    roam, air = trip
    roam.command('/advertise text W9SSJ BBS 14112 Zork tonight')
    roam.command('/advertise 40 vara every 30 dwell 10')
    run(roam, air, 600, until=lambda: home(roam))
    first = len(air.sent)
    assert ('vchat40', 'vara', 'W9SSJ BBS 14112 Zork tonight') in air.sent
    assert [stop for stop, _, _ in air.sent] == ['vchat40'] * first, 'vara alone visits the VARA chat channels'
    run(roam, air, 29 * 60 - 60)
    assert len(air.sent) == first and home(roam)
    run(roam, air, 600, until=lambda: len(air.sent) > first and home(roam))
    assert len(air.sent) == 2 * first


@pytest.mark.parametrize('blocker', ['contact', 'typing', 'pending', 'broadcast'])
def test_a_trip_goes_only_when_idle_and_waits_while_a_contact_is_up(trip, blocker):
    roam, air = trip
    vara = roam.stacks['vara'].session
    typing = [False]
    roam.typing = lambda: typing[0]
    if blocker == 'contact':
        vara.contact, vara.client.connected = {'peer': 'K1ABC'}, True
    elif blocker == 'typing':
        typing[0] = True
    elif blocker == 'pending':
        vara.beacon_pending = True
        air.busy.add(roam.channel.id)
    roam.command('/advertise 40 every 30')
    if blocker == 'broadcast':
        vara.broadcast.selected = HOME
    run(roam, air, 300)
    assert not air.sent and roam.channel.dial_hz == HOME
    assert sum('advertising trip waits' in line for line in roam.listener.warnings) == 1
    vara.contact, vara.client.connected, typing[0] = None, False, False
    vara.beacon_pending, vara.broadcast.selected = False, None
    air.busy.clear()
    run(roam, air, 3600, until=lambda: air.sent and home(roam))
    assert air.sent and home(roam)


def test_an_occupied_stop_is_skipped_and_the_trip_goes_on(trip):
    roam, air = trip
    air.busy.add('vchat40')
    roam.command('/advertise 40 every 30 dwell 10')
    run(roam, air, 3600, until=lambda: home(roam))
    assert home(roam)
    assert not any(stop == 'vchat40' for stop, _, _ in air.sent)
    assert {mode for stop, mode, what in air.sent if stop == 'pchat40' and what == 'beacon'} == set(MODES)
    assert roam.hop.advert.last.startswith(f'vchat40: busy for {CLEAR_WAIT_S} s, skipped; pchat40: beacon')
    assert all(not s.session.beacon_pending for s in roam.stacks.values())


@pytest.mark.parametrize('stop, invited', [('vchat20', HOME), ('vchat40', None)], ids=['home-band', 'other-band'])
def test_a_caller_during_a_trip_is_answered_there_then_invited_home(trip, stop, invited):
    roam, air = trip
    roam.command(f'/advertise {stop[-2:]} vara every 30 dwell 120')
    run(roam, air, 600, until=lambda: roam.hop.advert.stage == 'dwell')
    assert roam.channel.id == stop
    vara = roam.stacks['vara'].session
    vara.contact, vara.client.connected, vara.peer = {'peer': 'K1ABC'}, True, 'K1ABC'
    run(roam, air, QSY_INVITE_S - 1)
    assert roam.hop.advert.stage == 'answering' and not vara.homes, "the caller's own QSY gets the first move"
    run(roam, air, 300)
    assert vara.homes == [(stop, invited)], 'home on its band, else a free slot off the calling frequency'
    assert roam.channel.id == stop
    vara.flow.dial = invited or vara.flow.dial + 2500
    run(roam, air, 300)
    assert roam.channel.id == stop, 'the station stays with the contact'
    vara.contact, vara.client.connected = None, False
    run(roam, air, 5, until=lambda: home(roam))
    assert home(roam)
    assert roam.hop.advert.last.endswith(f'{stop}: answered K1ABC')


def test_an_operator_call_during_a_trip_holds_it_and_is_never_moved_home(trip):
    roam, air = trip
    roam.command('/advertise 40 every 30 dwell 120')
    run(roam, air, 600, until=lambda: roam.hop.advert.stage == 'dwell')
    vara = roam.stacks['vara'].session
    vara.contact, vara.client.connected = {'peer': 'K1ABC'}, True
    roam._hold_hop()
    run(roam, air, 300)
    assert roam.hop.held and not vara.homes and roam.hop.advert.stage == 'dwell'
    vara.contact, vara.client.connected = None, False
    run(roam, air, 3600, until=lambda: home(roam))
    assert 'vchat40: cut short by a command at the console' in roam.hop.advert.last


def test_trip_retunes_owe_no_id_and_an_owed_id_goes_on_the_stop_it_was_earned_on(trip):
    roam, air = trip
    roam.command('/advertise 40 20 every 30 dwell 10')
    run(roam, air, 3600, until=lambda: home(roam))
    assert not air.ids, 'beacons and broadcasts name us; a retune is no reason to identify'
    roam.hop.due = air.now[0]
    run(roam, air, 600, until=lambda: roam.channel.id == 'pchat40' and roam.hop.advert.stage == 'dwell')
    roam.stacks['pactor'].session.owed = True
    run(roam, air, 3600, until=lambda: home(roam))
    assert air.ids == [('pactor', 'pchat40')]


def test_advertise_off_mid_trip_goes_home_and_beacon_hop_replaces_advertising(trip):
    roam, air = trip
    roam.command('/advertise 40 every 30')
    run(roam, air, 600, until=lambda: roam.hop.advert.stage == 'dwell')
    roam.command('/advertise off')
    assert roam.hop.advert is None and roam.channel.dial_hz == HOME
    roam.command('/advertise 40 every 30')
    roam.command('/beacon hop 40')
    assert roam.hop.advert is None and roam.listener.warnings[-1].startswith('beacon hopping rotation')
