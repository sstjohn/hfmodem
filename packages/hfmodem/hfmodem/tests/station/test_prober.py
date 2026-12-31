# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two stations finding each other by probe, on simulated channels and a clock that follows the audio."""
from dataclasses import replace
import re
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.bateleur import sim
from hfmodem.contact.chat_roam import FOLLOW_S, SILENT_S, Roam, Stack, home_channel
from hfmodem.contact import choose as choosing
from hfmodem.contact.choose import bits
from hfmodem.contact.peer import Book, Peer
from hfmodem.contact.talk import MOVE_S, PAUSE_S, Talk, Way
from hfmodem.core import mark
from hfmodem.core.config import MARK_MODES
from hfmodem.contact.vchat import AGAIN_S, HostError, Session as ChatSession
from hfmodem.core.regulatory import Control, profile
from hfmodem.sabir import sounding
from hfmodem.sabir.arq import wire
from hfmodem.station import openings
from hfmodem.station.arbiter import Refused, TransmitHistory
from hfmodem.station.listener import Listener, MODES
from hfmodem.station.prober import CLEAR_S, IDENT_S, Prober
from hfmodem.tests.contact.test_listener_chat import FakeSession
from hfmodem.tests.station.test_listener import Audio

FS = 48000
BLOCK = FS // 2


class Now:
    """The decoder's process, answering in step with the test."""
    def submit(self, work, *args):
        result = work(*args)
        return SimpleNamespace(done=lambda: True, result=lambda: result)

    def shutdown(self, **options):
        pass


class Identity:
    mode, tone_hz, owed = 'cw', 1500., False

    def burst(self):
        return np.zeros(FS)

    def note_sent(self):
        self.owed = False


class Session(FakeSession):
    auto = True
    transmit_refusal = None
    unreported_hang_up = None
    _end_unreported_link = ChatSession._end_unreported_link

    def stop(self):
        self.steps = None

    @property
    def stoppable(self):
        return self.client.connected or self.steps is not None

    def __init__(self, mycall):
        super().__init__()
        self.client.mycall, self.client.peer, self.client.resend = mycall, None, []
        self.client.clock, self.client.active_at, self.client.terminal_seen = lambda: 0., 0., False
        self.peer = 'K6XYZ'

    def call(self, call, **options):
        super().call(call, **options)
        self.steps = object()


class Ears(Listener):
    """A listener with no modems behind it, whose bursts go to the test's air."""
    def __init__(self, owner):
        self.station = SimpleNamespace(
            audio=owner.audio,
            arbiter=SimpleNamespace(identity=owner.identity, transmit_history=lambda: owner.keyed),
            rig=SimpleNamespace(profile=profile('part97', licence='general'), control=Control.LOCAL),
            cfg=SimpleNamespace(declared_power_w=40.))
        self.hosts, self.incoming, self.failed, self.heard, self.caps = {}, {}, {}, [], {}
        self.pending, self.services = set(), {}
        self.vara_bandwidth, self.channel, self.send, self.busy = 500, None, owner.send, ()

    def poll(self):
        pass

    def occupied(self, form):
        return 6. if self.dial_hz in self.busy else None

    def enter(self, channel):
        self.channel, self.dial_hz = channel, channel.calling_hz or channel.dial_hz


class Station:
    def __init__(self, call, dial_hz, modes=MODES):
        self.audio, self.said, self.sent, self.pending = Audio(), [], [], np.zeros(0)
        self.refuse, self.seconds, self.keyed = False, 0., TransmitHistory()
        self.identity = Identity()
        self.listener = Ears(self)
        self.roam = Roam(self.listener, [Stack(mode, Session(call)) for mode in modes],
                         home_channel(dial_hz), say=self.said.append, clock=lambda: self.seconds)
        self.roam.recognize = self.roam.upgrade = True
        self.roam.prober = Prober(self.listener, call, modems=lambda: bits(self.roam.stacks), reader=Now,
                                  quiet=lambda: all(s.session.steps is None for s in self.roam.stacks.values()),
                                  answering=lambda: all(s.session.auto for s in self.roam.stacks.values()),
                                  recognize=True, follows=lambda: self.roam.upgrade,
                                  declines=self.roam.declines, contacts=self.roam, say=self.said.append, clock=lambda: self.seconds)

        # A real send returns once the burst has gone out; here it plays afterwards.
        self.roam.prober.answer_s += sounding.DURATION_S

    @property
    def dial_hz(self):
        return self.listener.dial_hz

    def send(self, form, channel, slot, payload, *, override=False, admit=None):
        if self.refuse:
            raise Refused('the keying line is not verified low')
        self.sent.append((form.name, self.dial_hz))
        self.identity.owed = form.protocol != 'ident'
        if form.protocol == 'sabir':
            self.pending, self.sent_hz = np.concatenate([self.pending, payload.samples]), self.dial_hz


class Air:
    """Half a second at a time, each station hearing the other where their dials agree."""
    def __init__(self, here, there, *, snr_db=(10, 10), preset='awgn'):
        self.pair, self.snr_db, self.preset = (here, there), snr_db, preset
        self.delay_s = 0
        self.noise = np.random.default_rng(5)
        self.coming = [np.zeros(0), np.zeros(0)]

    def run(self, seconds, until=lambda: False):
        for _ in range(int(seconds * FS / BLOCK)):
            for i, one in enumerate(self.pair):
                other = self.pair[1 - i]
                if one.pending.size:
                    if one.sent_hz == other.dial_hz:
                        # The channel's own noise is left out, since the receiver adds its own.
                        faded = sim.channel(resample_poly(one.pending, 1, 5), snr_db=np.inf, preset=self.preset, seed=3)
                        self.coming[1 - i] = np.concatenate([self.coming[1 - i], np.zeros(round(self.delay_s * FS)),
                                                              resample_poly(faded, 5, 1)])
                    one.pending = np.zeros(0)
            for i, one in enumerate(self.pair):
                part, self.coming[i] = self.coming[i][:BLOCK], self.coming[i][BLOCK:]
                sigma = np.sqrt(10 ** (-self.snr_db[1 - i] / 10) * FS / 2 / 3000)
                heard = self.noise.normal(0, sigma, BLOCK)
                heard[:part.size] += part
                one.audio.feed(heard.astype(np.float32))
                one.seconds += BLOCK / FS
                one.driver.tick(0)
            if until():
                return True
        return False


def pair(*, there_hz=14_106_500, there_call='K6XYZ', there_modes=MODES, ways=None, **air):
    here, there = Station('W1AW', 7_103_200), Station(there_call, there_hz, there_modes)
    here.driver = Talk(here.roam, 'K6XYZ', ways or [Way('vara', 7_103_200, 500), Way('vara', 14_106_500, 500)],
                       say=here.said.append, find=True)
    there.driver = there.roam
    return here, there, Air(here, there, **air)


def placed(station):
    return [(mode, station.dial_hz) for mode, stack in station.roam.stacks.items()
            for call in stack.session.calls if call[0] == '/call']


def test_the_station_is_found_on_its_dial_and_called_by_the_modem_that_fits():
    here, there, air = pair(snr_db=(12, 12))
    here.driver.place()
    assert air.run(60, until=lambda: placed(here))
    assert placed(here) == [('pactor', 14_106_500)]
    assert here.sent == [('Sabir probe', 7_103_200)] * 2 + [('Morse ID', 7_103_200), ('Sabir probe', 14_106_500)]
    assert len(there.sent) == 1
    chosen, = (line for line in here.said if 'chosen' in line)
    assert chosen.startswith('K6XYZ hears you; PACTOR chosen: 1') and chosen.endswith('dB, steady: shortest turns')


@pytest.mark.parametrize('snr_db, modes, mode', [
    ((12, 0), MODES, 'vara'), ((0, 12), MODES, 'vara'), ((12, 12), ('vara',), 'vara')])
def test_the_weaker_direction_and_what_both_ends_have_decide(snr_db, modes, mode):
    here, there, air = pair(there_hz=7_103_200, there_modes=modes, snr_db=snr_db)
    here.driver.place()
    assert air.run(30, until=lambda: placed(here))
    assert placed(here)[0][0] == mode


def test_no_answer_waits_for_the_operator_before_a_plain_call():
    here, there, air = pair(there_hz=3_596_000)
    here.driver.place()
    air.run(70)
    assert [name for name, _ in here.sent].count('Sabir probe') == 4 and not there.sent and not placed(here)
    assert 'K6XYZ was not found by a probe' in here.said
    here.driver.command('')
    assert placed(here) == [('vara', 7_103_200)]


def test_a_dial_in_use_is_left_alone():
    here, there, air = pair(snr_db=(12, 12))
    here.listener.busy = (7_103_200,)
    here.driver.place()
    assert air.run(60, until=lambda: placed(here))
    assert {dial for _, dial in here.sent} == {14_106_500}
    assert 'cannot look on 7103.200 kHz: the frequency is in use' in here.said


def test_one_station_is_answered_three_times_a_minute():
    station = Station('K6XYZ', 7_103_200)
    asked = wire.Probe(wire.CALL, 'W1AW', 'K6XYZ', 7)
    for n in range(5):
        station.roam.prober._heard(asked, sounding.Path(10., 1., 1.), (n + 1) * 10 * FS)
    assert len(station.sent) == 3
    station.seconds += 61
    station.roam.prober._heard(asked, sounding.Path(10., 1., 1.), 100 * FS)
    assert len(station.sent) == 4


def test_probes_are_named_in_the_burst_display():
    here, there, air = pair(there_hz=7_103_200, there_modes=('vara', 'ardop'), snr_db=(12, 12))
    shown = []
    for station in here, there:
        station.listener.station.bursts = SimpleNamespace(
            put=lambda kind, *, sample, **fields: shown.append((kind, fields)))
    here.driver.place()
    assert air.run(30, until=lambda: placed(here))
    here.roam.prober.move('K6XYZ', bits(['ardop']), 7_103_200)
    air.run(20)
    assert shown == [('read', dict(protocol='sabir', said=said)) for said in (
        'probe from W1AW', 'probe answer from K6XYZ', 'W1AW asks us to change to ARDOP')]


def test_a_station_set_not_to_answer_stays_silent():
    here, there, air = pair(there_hz=7_103_200)
    for stack in there.roam.stacks.values():
        stack.session.auto = False
    here.driver.place()
    air.run(20)
    assert not there.sent


def test_a_probe_with_no_contact_after_it_is_identified():
    here, there, air = pair(there_hz=7_103_200)
    here.driver.place()
    assert air.run(30, until=lambda: there.sent)
    air.run(IDENT_S + 2)
    assert [name for name, _ in there.sent] == ['Sabir probe', 'Morse ID']


def test_a_probe_is_identified_only_on_its_own_dial():
    here, there, air = pair(there_hz=7_103_200)
    here.driver.place()
    assert air.run(30, until=lambda: there.sent)
    there.listener.dial_hz += 2500
    there.roam.prober.identify()
    assert there.sent == [('Sabir probe', 7_103_200)]
    there.listener.dial_hz = 7_103_200
    there.roam.prober.identify()
    assert there.sent[-1] == ('Morse ID', 7_103_200)


def test_a_refused_probe_is_said_and_nothing_is_called():
    here, there, air = pair()
    here.refuse = True
    here.driver.place()
    air.run(3)
    assert any('cannot look on' in line for line in here.said) and not placed(here)


def linked(here, mode):
    session = here.roam.stacks[mode].session
    session.steps, session.contact = None, object()
    session.client.peer = Peer('K6XYZ', 'plain', probes=True)
    here.driver.tick(0)
    return session


def test_a_move_calls_back_by_the_new_modem_and_returns_to_the_old_one():
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = linked(here, 'vara')
    here.driver.command('/move ardop')
    assert session.calls[-1] == ('bye', None)
    session.contact = None
    assert air.run(20, until=lambda: placed(here))
    assert [mode for mode, _ in placed(here)] == ['ardop']
    here.roam.stacks['ardop'].session.steps = None
    assert air.run(20, until=lambda: session.steps is not None)
    assert [mode for mode, _ in placed(here)] == ['vara', 'ardop']
    session.steps = None
    assert air.run(5, until=lambda: session.steps is not None)
    assert there.roam.awaited() == 'W1AW'
    session.steps = None
    here.driver.tick(0)
    assert 'Enter' in here.said[-1] and len(placed(here)) == 3


def test_a_move_without_a_modem_lets_a_probe_pick():
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)], snr_db=(12, 12))
    session = linked(here, 'vara')
    here.driver.command('/move')
    session.contact = None
    assert air.run(30, until=lambda: placed(here))
    assert [mode for mode, _ in placed(here)] == ['pactor']


def told(station, *, recognize=False, upgrade=False, peer=None, path=None):
    """`station` with those settings, and `peer` in its list of stations."""
    station.roam.recognize = station.roam.prober.recognize = recognize
    station.roam.upgrade = upgrade
    book = Book(path)
    if peer is not None:
        book.keep(peer)
    for stack in station.roam.stacks.values():
        stack.session.peers = book
    station.driver = Talk(station.roam, 'K6XYZ', [Way('vara', 7_103_200, 500)], say=station.said.append)
    return book


KNOWN = dict(marked=dict(marked=True), probed=dict(probes=True, modems=7))


@pytest.mark.parametrize('known', KNOWN)
def test_a_station_told_nothing_neither_probes_nor_answers_nor_changes_modem(known):
    here, there, air = pair(there_hz=7_103_200, snr_db=(12, 12))
    told(here, peer=Peer('K6XYZ', 'plain', **KNOWN[known]))
    prober, looked = here.roam.prober, []
    prober._reader = SimpleNamespace(submit=lambda *work: looked.append(work))
    here.driver.place()
    assert placed(here) == [('vara', 7_103_200)]
    prober.opened('ardop', 'W1AW', 'K6XYZ', True)
    session = linked(here, 'vara')
    session.client.snr, here.driver._caller, session.client.lines_heard = 12, True, 20
    session.client.peer.modems = 7
    air.run(PAUSE_S + 2)
    here.driver.command('x' * 4000)
    session.contact = None
    there.roam.prober.call('W1AW')
    air.run(20)
    here.driver.command('')
    assert not here.sent and not looked and not prober._audio.size
    assert [mode for mode, _ in placed(here)] == ['vara'] * 2
    assert not any(str(call).startswith('/bye') for call in session.calls)


def test_a_probe_asked_for_by_name_needs_no_setting():
    here, there, air = pair(there_hz=7_103_200, snr_db=(12, 12))
    told(here)
    here.driver = Talk(here.roam, 'K6XYZ', [Way('vara', 7_103_200, 500)], say=here.said.append, find=True)
    here.driver.place()
    assert air.run(30, until=lambda: placed(here))
    assert placed(here) == [('pactor', 7_103_200)]
    air.run(20)
    assert not here.roam.prober._audio.size


@pytest.mark.parametrize('recognize', [False, True])
@pytest.mark.parametrize('upgrade', [False, True])
@pytest.mark.parametrize('command', ['--find', '/move'])
def test_an_answered_search_is_for_one_call(command, recognize, upgrade):
    here, there, air = pair(there_hz=7_103_200, snr_db=(12, 12))
    book = told(here, recognize=recognize, upgrade=upgrade)
    here.roam.prober.met = book.answers_probes
    if command == '--find':
        here.driver = Talk(here.roam, 'K6XYZ', [Way('vara', here.dial_hz)], say=here.said.append, find=True)
        here.driver.place()
    else:
        session = linked(here, 'vara')
        here.driver.command(command)
        session.contact = None
    assert air.run(30, until=lambda: placed(here))
    session = linked(here, 'pactor')
    session.contact = None
    here.driver.tick(0)
    here.driver.command('')
    assert here.sent == [('Sabir probe', 7_103_200)]
    assert placed(here) == [('pactor', 7_103_200)] * 2


def test_turning_on_automatic_changes_warns_as_at_startup_without_recognition():
    here, there, air = pair()
    told(here, upgrade=True)
    warning = here.said[-1]
    told(here)
    here.driver.command('/move auto on')
    assert 'recognize is off' in warning and here.said.count(warning) == 2
    assert here.roam.upgrade and not here.roam.recognize


def test_a_station_that_only_recognizes_asks_once_and_calls_as_it_would():
    here, there, air = pair(there_hz=7_103_200, snr_db=(12, 12))
    book = told(here, recognize=True, peer=Peer('K6XYZ', 'plain', marked=True))
    here.roam.prober.met = book.answers_probes
    here.driver.place()
    assert air.run(30, until=lambda: placed(here))
    assert here.sent == [('Sabir probe', 7_103_200)] and placed(here) == [('vara', 7_103_200)]
    assert book.get('K6XYZ').probes
    assert not Talk(here.roam, 'K6XYZ', [Way('vara', 7_103_200, 500)], say=here.said.append).find


def test_a_station_that_only_recognizes_goes_along_with_no_move():
    there = parted()
    there.roam.upgrade = False
    asked(there, 'W1AW', 7_110_000)
    assert there.dial_hz == 7_153_200 and not there.sent
    assert there.said[-1].endswith('changing modem with hfmodem stations is off')


@pytest.mark.parametrize('known, mode', [('probed', 'pactor'), ('marked', 'vara')])
def test_upgrade_alone_acts_on_stations_that_answered_a_probe(known, mode):
    here, there, air = pair(there_hz=7_103_200, snr_db=(12, 12))
    told(here, upgrade=True, peer=Peer('K6XYZ', 'plain', **KNOWN[known]))
    assert any('recognize is off' in line for line in here.said)
    here.driver.place()
    assert air.run(30, until=lambda: placed(here))
    assert placed(here) == [(mode, 7_103_200)]


@pytest.mark.parametrize('recognize, upgrade', [(False, False), (True, False), (False, True)])
def test_status_says_what_is_on(recognize, upgrade):
    here = Station('W1AW', 7_103_200)
    here.roam.recognize, here.roam.upgrade = recognize, upgrade
    here.roam.mode_status()
    said = {True: 'on', False: 'off'}
    assert here.said[-1] == (f'Recognizing hfmodem stations: {said[recognize]}; '
                             f'changing modem with them: {said[upgrade]}')


def test_a_long_talk_moves_to_shorter_turns_by_itself():
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)], snr_db=(12, 12))
    session = linked(here, 'vara')
    session.client.peer.modems, session.client.snr, here.driver._caller = 7, 12, True
    air.run(PAUSE_S + 1)
    assert not session.calls
    session.client.lines_heard = MOVE_S // 4 + 1
    air.run(PAUSE_S - 1)
    assert not session.calls
    air.run(2)
    assert session.calls == [('bye', None)]
    session.contact = None
    assert air.run(30, until=lambda: placed(here))
    assert [mode for mode, _ in placed(here)] == ['pactor']


@pytest.mark.parametrize('still', [
    lambda talk, session: talk.command('/move auto off'),
    lambda talk, session: setattr(talk.roam, 'recognize', False),
    lambda talk, session: setattr(session.client, 'waiting', True),
    lambda talk, session: setattr(session.client.peer, 'probes', False),
    lambda talk, session: setattr(session.client.peer, 'dialect', 'terminal'),
    lambda talk, session: setattr(talk, '_caller', False),
    lambda talk, session: setattr(session.client, 'snr', 2)])
def test_a_talk_stays_put_when(still):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = linked(here, 'vara')
    session.client.peer.modems, session.client.snr, here.driver._caller = 3, 12, True
    session.client.lines_heard = 20
    still(here.driver, session)
    air.run(PAUSE_S + 2)
    assert not session.calls


def test_a_talk_does_not_change_modem_while_the_answer_is_awaited():
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = linked(here, 'vara')
    session.client.peer.modems, session.client.snr, here.driver._caller = 7, 12, True
    session.client.lines_heard = 20
    here.driver.tick(0)
    here.driver.command('is that so?')
    air.run(PAUSE_S + 2)
    assert not [line for line in session.calls if line.startswith('/bye')]


@pytest.fixture
def rates(monkeypatch):
    """ARDOP carries text ten times as fast as VARA."""
    for mode, rate in ('vara', 5), ('ardop', 50):
        row = (rate,) * len(choosing.MARGINS)
        table = dict.fromkeys(choosing.FADING, (row, row))
        monkeypatch.setitem(choosing.MODEMS, mode, replace(choosing.MODEMS[mode], text_rate=table))


def writing(here, **client):
    session = linked(here, 'vara')
    session.client.peer.modems, session.client.snr, here.driver._caller = 5, 12, True
    vars(session.client).update(client)
    here.driver.tick(0)
    return session


def test_the_saving_on_a_change_uses_the_fading_of_the_probe():
    here, _, _ = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = writing(here, snr=9)
    here.driver._path = (9, choosing.SLOW)
    assert here.driver._better(session, 3000) is None
    here.driver._path = (9, choosing.FAST)
    assert here.driver._better(session, 3000) == 'ardop'


def test_a_long_message_changes_modem_and_follows_on_the_new_link(rates):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)], snr_db=(12, 12),
                            there_modes=('vara', 'ardop'))
    session = writing(here)
    here.driver.command('hello')
    assert session.calls == ['hello']
    here.driver.command('x' * 400)
    here.driver.command('one more line')
    assert session.calls == ['hello', ('bye', None)]
    session.contact = None
    assert air.run(30, until=lambda: placed(here))
    assert [mode for mode, _ in placed(here)] == ['ardop']
    here.driver.command('and another')
    session = here.roam.stacks['ardop'].session
    session.steps, session.contact, session.peer, session.client.connected = None, object(), 'K6XYZ', True
    here.driver.tick(0)
    assert session.calls[-3:] == ['x' * 400, 'one more line', 'and another']
    assert not here.driver.held and not here.driver.kept


def test_a_message_of_many_lines_counts_what_the_modem_still_holds(rates):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = writing(here)
    here.driver.command('x' * 70)
    session.client.waiting = 350
    here.driver.command('y' * 70)
    assert session.calls == ['x' * 70, ('bye', None)]


@pytest.mark.parametrize('still', [
    lambda talk, session: talk.command('/move auto off'),
    lambda talk, session: setattr(talk.roam, 'recognize', False),
    lambda talk, session: setattr(session.client.peer, 'probes', False),
    lambda talk, session: setattr(session.client.peer, 'dialect', 'terminal'),
    lambda talk, session: setattr(session.client.peer, 'modems', 1),
    lambda talk, session: setattr(talk, '_caller', False)])
def test_a_long_message_goes_by_the_modem_in_use_when(still, rates):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = writing(here)
    still(here.driver, session)
    here.driver.command('x' * 400)
    assert session.calls == ['x' * 400]


def test_a_message_held_for_a_change_that_fails_goes_by_the_way_back(rates):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)], there_modes=('vara', 'ardop'))
    session = writing(here)
    there.listener.dial_hz = 7_110_000
    here.driver.command('x' * 400)
    session.contact = None
    assert air.run(80 + 30, until=lambda: placed(here))
    assert placed(here) == [('vara', 7_103_200)]
    session.steps, session.contact = None, object()
    here.driver.tick(0)
    assert session.calls[-1] == 'x' * 400


def test_nothing_typed_during_a_change_is_lost():
    here, there, air = both()
    here.driver.command('/move ardop')
    here.driver.command('typed while leaving')
    hang_up(here, there)
    there.driver.tick(0)
    there.driver.command('typed after the goodbye')
    here.driver.tick(0)
    here.driver.command('typed while calling')
    for one in here, there:
        session = one.roam.stacks['ardop'].session
        session.steps, session.contact = None, object()
        session.peer = 'K6XYZ' if one is here else 'W1AW'
        session.client.connected = True
        one.driver.tick(0)
    assert here.roam.stacks['ardop'].session.calls[-2:] == ['typed while leaving', 'typed while calling']
    assert there.roam.stacks['ardop'].session.calls[-1] == 'typed after the goodbye'


def test_text_that_never_went_is_told_on_leaving():
    here, there, air = both()
    hang_up(here)
    here.driver.tick(0)
    here.driver.command('are you there?')
    assert here.driver.command('/bye') is False
    assert here.said[-1] == 'not sent: are you there?'


def test_a_held_message_never_goes_to_another_station(rates):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = writing(here)
    here.driver.command('x' * 400)
    session.contact = None
    here.driver.tick(0)
    session.steps, session.contact, session.peer = None, object(), 'K9ZZZ'
    here.driver.tick(0)
    here.driver.command('hello K9ZZZ')
    assert session.calls[-1] == 'hello K9ZZZ' and here.driver.held == ['x' * 400]


@pytest.mark.parametrize('lost', [(), (0,), (1,), (0, 1), (0, 2), (1, 2), (1, 3), (0, 1, 2, 3)])
def test_a_change_of_modem_ends_in_a_call_whichever_probe_is_lost(lost):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)], snr_db=(12, 12))
    count = iter(range(100))
    for station in (here, there):
        def send(form, *args, station=station, send=station.listener.send, **options):
            send(form, *args, **options)
            if form.protocol == 'sabir' and next(count) in lost:
                station.pending = np.zeros(0)
        station.listener.send = send
    session = linked(here, 'vara')
    here.driver.command('/move')
    session.contact = None
    assert air.run(90, until=lambda: placed(here))
    assert placed(here)[0] in (('pactor', 7_103_200), ('vara', 7_103_200)) and there.dial_hz == here.dial_hz


@pytest.mark.parametrize('mode', ['vara', 'ardop'])
@pytest.mark.parametrize('calling, form', [(False, 0), (False, 1), (True, 0), (True, 1), (True, -1)])
def test_a_marked_opening_is_known_and_an_unmarked_one_is_not(mode, calling, form):
    for marked in (True, False):
        here, there, air = pair(there_hz=7_103_200, snr_db=(6, 6))
        prober, known = there.roam.prober, []
        prober.marks, prober.marked = MARK_MODES, known.append
        rate, bursts = openings.bursts(mode, *(('K6XYZ', 'W1AW') if calling else ('W1AW', 'K6XYZ')), calling)
        burst = bursts[form % len(bursts)]
        burst = mark.put(burst, rate) if marked else np.asarray(burst, float)
        here.pending, here.sent_hz = resample_poly(burst, FS // rate, 1) / burst.std(), here.dial_hz
        air.run(4)
        prober.opened(mode, 'K6XYZ', 'W1AW', calling)
        air.run(1)
        assert known == ['W1AW'] * marked


def opened_with_a_mark():
    here, there, air = pair(there_hz=7_103_200, snr_db=(6, 6))
    prober, known = there.roam.prober, []
    prober.marks, prober.marked = MARK_MODES, known.append
    rate, bursts = openings.bursts('ardop', 'W1AW', 'K6XYZ', False)
    burst = mark.put(bursts[0], rate)
    here.pending, here.sent_hz = resample_poly(burst, FS // rate, 1) / burst.std(), here.dial_hz
    return there, air, known


def test_opened_skips_the_mark_when_recognize_is_off():
    there, air, known = opened_with_a_mark()
    prober = there.roam.prober
    air.run(4)
    prober.recognize = False
    prober.opened('ardop', 'K6XYZ', 'W1AW', False)
    assert prober._look is None


def test_a_console_held_up_since_before_the_opening_still_finds_the_mark():
    there, air, known = opened_with_a_mark()
    prober = there.roam.prober
    poll, prober.poll = prober.poll, lambda: None
    air.run(4)
    prober.opened('ardop', 'K6XYZ', 'W1AW', False)
    prober.poll = poll
    air.run(1)
    assert known == ['W1AW']


def test_a_search_for_the_mark_outlives_the_process_that_ran_it():
    there, air, known = opened_with_a_mark()
    prober = there.roam.prober
    air.run(4)

    class Dies(Now):
        def submit(self, work, *args):
            raise OSError('the process ended')
    prober._reader = Dies()
    prober.opened('ardop', 'K6XYZ', 'W1AW', False)
    air.run(2)
    assert known == ['W1AW'] and prober._failures == 1


def test_a_station_does_not_find_its_own_mark():
    here, there, air = pair(there_hz=7_103_200, snr_db=(6, 6))
    prober, known = there.roam.prober, []
    prober.marks, prober.marked = MARK_MODES, known.append
    rate, bursts = openings.bursts('ardop', 'K6XYZ', 'W1AW', True)
    burst = mark.put(bursts[1], rate)
    here.pending, here.sent_hz = resample_poly(burst, FS // rate, 1) / burst.std(), here.dial_hz
    air.run(4)
    there.keyed = TransmitHistory(1, 4 * FS, 0, 0)
    air.run(.5)
    prober.opened('ardop', 'K6XYZ', 'W1AW', True)
    air.run(1)
    assert known == []


def test_a_mark_that_no_answer_bears_out_costs_one_probe():
    here, there, air = pair(there_hz=3_596_000)
    book = Book()
    book.mark('K6XYZ')
    for stack in here.roam.stacks.values():
        stack.session.peers = book
    here.driver.place()
    air.run(40, until=lambda: placed(here))
    assert here.sent == [('Sabir probe', 7_103_200)] and placed(here) == [('vara', 7_103_200)]
    assert not book.get('K6XYZ').marked


def test_a_station_that_no_longer_answers_is_called_as_usual_and_forgotten(tmp_path):
    here, there, air = pair(there_hz=7_103_200)
    there.roam.prober.recognize = False
    path = tmp_path / 'stations.json'
    old = Peer('K6XYZ', 'plain', probes=True, marked=True, modems=7, grid='CM87')
    told(here, recognize=True, upgrade=True, peer=old, path=path)
    here.driver.place()
    assert air.run(40, until=lambda: placed(here))
    assert here.sent == [('Sabir probe', 7_103_200)] and placed(here) == [('vara', 7_103_200)]
    assert Book(path).get('K6XYZ') == Peer('K6XYZ', 'plain', grid='CM87')
    here.roam.stacks['vara'].session.steps = None
    told(here, recognize=True, upgrade=True, path=path)
    here.driver.place()
    assert len(here.sent) == 1 and len(placed(here)) == 2


@pytest.mark.parametrize('mode', ['vara', 'pactor'])
def test_a_station_that_stopped_answering_cannot_cost_another_link(mode, tmp_path, rates):
    here, there, air = pair(there_hz=7_103_200)
    there.roam.prober.recognize = False
    path = tmp_path / 'stations.json'
    old = Peer('K6XYZ-7', 'plain', probes=True, modems=7)
    book = told(here, recognize=True, upgrade=True, peer=old, path=path)
    session = linked(here, mode)
    session.peer, session.client.peer = old.call, old
    here.driver.command('/move')
    session.contact = None
    assert air.run(130, until=lambda: placed(here))
    assert placed(here) == [(mode, 7_103_200)]
    assert not Book(path).get(old.call).probes
    # A fresh opening or the session's old copy cannot revive the failed probe.
    book.mark(old.call)
    session.steps, session.contact, session.outgoing = None, object(), True
    session.client.connected = True
    session.client.peer = Peer(old.call, 'plain', probes=True, modems=7)
    session.client.snr, session.client.lines_heard = 12, 100
    air.run(PAUSE_S + 2)
    here.driver.command('x' * 4000)
    assert session.calls[-1] == 'x' * 4000
    assert not here.driver.probes() and not here.driver.find and not here.driver.moving


@pytest.mark.parametrize('ssid', ['K6XYZ', 'K6XYZ-7'])
def test_a_false_find_costs_one_probe_whatever_the_ssid(ssid):
    here, there, air = pair(there_hz=3_596_000, ways=[Way('vara', dial, 500) for dial in (7_103_200, 14_106_500)])
    book = Book()
    for stack in here.roam.stacks.values():
        stack.session.peers = book
    book.mark(ssid)
    session = linked(here, 'vara')
    session.peer, session.client.peer = ssid, book.get(ssid)
    here.driver.find = False
    here.driver.command('/move')
    session.contact = None
    assert air.run(80 + 30, until=lambda: placed(here))
    assert here.sent.count(('Sabir probe', 7_103_200)) == 1 and placed(here) == [('vara', 7_103_200)]
    assert not book.get(ssid).marked
    # The same false find on the next link of this talk counts for nothing.
    book.mark(ssid)
    session.steps, session.contact, session.client.peer = None, object(), book.get(ssid)
    here.driver.tick(0)
    assert not here.driver.probes() and not here.driver.find


def test_a_mark_stays_when_the_frequency_was_too_busy_to_ask():
    here, there, air = pair(there_hz=7_103_200)
    book = Book()
    book.mark('K6XYZ')
    for stack in here.roam.stacks.values():
        stack.session.peers = book
    here.listener.busy = (7_103_200,)
    here.driver.place()
    air.run(40, until=lambda: placed(here))
    assert not here.sent and placed(here) == [('vara', 7_103_200)] and book.get('K6XYZ').marked


def test_retuning_with_a_search_due_harms_no_reader():
    here, there, air = pair()
    here.driver = here.roam
    prober = here.roam.prober
    quiet = np.random.default_rng(1).normal(0, .1, BLOCK).astype(np.float32)
    for dial in (7_104_000, 7_105_000, 7_106_000, 7_107_000):
        air.run(3)
        here.listener.dial_hz = dial
        for _ in range(3):
            here.audio.feed(quiet)
        prober.poll()
        prober.poll()
    assert prober._reader is not None and not prober._failures


def test_only_the_end_that_called_changes_modem_when_calls_cross():
    here, there, air = both()
    for one, outgoing in (here, False), (there, True):
        session = one.roam.stacks['vara'].session
        session.contact = None
        one.driver.tick(0)
        one.driver.calling, session.contact, session.outgoing = object(), object(), outgoing
        one.driver.tick(0)
    assert (here.driver._caller, there.driver._caller) == (False, True)


def test_each_change_asks_for_twice_the_saving(rates):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = writing(here)
    # 5 against 50 bytes a second: some 340 bytes save 60 s, and 680 save 120 s.
    assert here.driver._better(session, 400) == 'ardop'
    here.driver._change(400)
    assert here.driver._better(session, 400) is None and here.driver._better(session, 800) == 'ardop'


@pytest.mark.parametrize('answered', [True, False])
def test_a_new_call_waits_until_the_last_link_is_down_at_both_ends(answered):
    """A goodbye the other end missed leaves it on the old link, where it answers neither probe nor call."""
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = linked(here, 'vara')
    held = there.roam.stacks['vara'].session
    held.contact = held.steps = None if answered else object()
    here.driver.command('/move ardop')
    here.driver.command('typed while leaving')
    session.contact, began = None, here.seconds
    session.client.resend = ['on its way at the goodbye']
    assert air.run(80 + 30, until=lambda: placed(here))
    assert (here.seconds - began > 80) is not answered
    assert [name for name, _ in here.sent].count('Sabir probe') == (1 if answered else 2)
    session = here.roam.stacks['ardop'].session
    session.steps, session.contact, session.client.connected = None, object(), True
    here.driver.tick(0)
    assert session.calls[1:] == ['on its way at the goodbye', 'typed while leaving']


@pytest.mark.parametrize('probes', [True, False])
def test_an_answered_ardop_goodbye_is_followed_by_the_call(probes):
    """A station that answers probes is told of the modem first; any other gets the call at once."""
    here, there, air = pair(there_hz=7_103_200, ways=[Way('ardop', 7_103_200)])
    session = linked(here, 'ardop')
    session.client.peer.probes = probes
    here.driver.command('/move vara')
    session.contact, session.client.close_answered = None, True
    here.driver.tick(0)
    if probes:
        assert not placed(here) and air.run(12, until=lambda: placed(here))
        assert 'Moving to VARA...' in there.said
    assert placed(here) == [('vara', 7_103_200)] and len(here.sent) == probes


def holding(there, mode='vara'):
    """`there` still holds a link with W1AW, a station known by its mark."""
    session = there.roam.stacks[mode].session
    for stack in there.roam.stacks.values():
        stack.session.peers = Book()
    session.peers.mark('W1AW', True)
    session.peer, session.contact, session.client.connected = 'W1AW', object(), True
    session.client.clock = lambda: there.seconds
    dropped = []

    def drop():
        dropped.append(there.seconds)
        session.client.connected, session.contact = False, None
        session.unsent = 'W1AW', ['typed too late'], True
    session.drop = drop
    there.roam.prober.quiet = lambda: session.contact is None
    there.said.clear()
    return session, dropped


def test_a_station_that_missed_the_goodbye_sees_the_move_and_is_free_for_the_call():
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    held, dropped = holding(there)
    session = linked(here, 'vara')
    here.driver.command('/move ardop')
    there.seconds = SILENT_S
    session.contact, began = None, here.seconds
    assert air.run(80, until=lambda: placed(here))
    assert here.seconds - began < 20 and len(dropped) == 1 and placed(here) == [('ardop', 7_103_200)]
    assert there.said == ['Moving to ARDOP...'] and there.roam.awaited() == 'W1AW'
    # The link that follows takes what was typed for the last one, and before this one.
    there.roam.command('and this')
    held = there.roam.stacks['ardop'].session
    held.peer, held.contact, held.client.connected = 'W1AW', object(), True
    there.roam.tick(0)
    assert held.calls == ['typed too late', 'and this'] and held.client.terminal_seen
    there.roam.tick(0)
    assert there.roam.awaited() is None or there.seconds < dropped[0] + SILENT_S


@pytest.mark.parametrize('why', ['active', 'another', 'unknown', 'pactor'])
def test_a_link_in_use_ignores_a_probe(why):
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    held, dropped = holding(there, 'pactor' if why == 'pactor' else 'vara')
    if why == 'active':
        held.client.active_at = 1000.
    elif why == 'another':
        held.peers.mark('N0CALL', True)
        held.peer = 'N0CALL'
    elif why == 'unknown':
        held.peers.mark('W1AW', False)
    there.seconds = SILENT_S
    here.roam.prober.call('K6XYZ')
    air.run(12)
    assert not dropped and not there.sent and not there.said


def test_a_station_that_does_not_call_after_all_is_waited_for_no_longer():
    here, there, air = pair(there_hz=7_103_200)
    held, dropped = holding(there)
    there.seconds = SILENT_S
    here.roam.prober.move('K6XYZ', bits(['ardop']), 7_103_200)
    assert air.run(15, until=lambda: there.sent)
    air.run(FOLLOW_S + 2)
    assert there.said == ['Moving to ARDOP...', 'W1AW did not call', 'did not get through: typed too late']
    assert there.roam.awaited() is None and there.dial_hz == 7_103_200


def test_a_contact_s_own_id_covers_the_probe_before_it():
    here, there, air = pair(there_hz=7_103_200)
    here.driver.place()
    assert air.run(30, until=lambda: placed(here))
    session = here.roam.stacks[placed(here)[0][0]].session
    session.contact = object()
    air.run(IDENT_S + 5)
    # The console may be left before the contact has given it.
    here.roam.prober.identify()
    session.steps = session.contact = None
    here.driver.tick(0)
    assert here.identity.owed and 'Morse ID' not in [name for name, _ in here.sent]
    # The contact gave none, so the probe's goes out after all.
    air.run(IDENT_S + 2)
    assert here.sent[-1][0] == 'Morse ID'


def test_what_the_other_end_could_not_send_goes_on_the_next_link():
    station = Station('K6XYZ', 7_103_200)
    old, new = (station.roam.stacks[mode].session for mode in ('vara', 'ardop'))
    old.unsent, new.client.terminal_seen = ('W1AW', ['on its way at the goodbye'], True), False
    station.roam.tick(0)
    for call, sent in ('K1ABC', []), ('W1AW-7', ['on its way at the goodbye']), ('W1AW', ['on its way at the goodbye']):
        new.peer, new.contact, new.client.connected = call, object(), True
        station.roam.tick(0)
        assert new.calls == sent and new.client.terminal_seen is bool(sent)
        new.contact, new.client.connected = None, False


def test_the_next_link_with_a_station_uses_the_form_it_reads():
    station = Station('K6XYZ', 7_103_200)
    old, new = (station.roam.stacks[mode].session for mode in ('ardop', 'vara'))
    old.unsent = 'W1AW', None, True
    station.roam.tick(0)
    station.roam.command('after our own goodbye')
    assert not any('kept' in line for line in station.said)
    new.peer, new.contact = 'W1AW', object()
    station.roam.tick(0)
    assert new.client.terminal_seen


@pytest.mark.parametrize('lines, seconds, kept', [(['lost'], 1, True), ([], 1, False), (['lost'], AGAIN_S, False)])
def test_a_line_typed_after_the_link_was_lost_goes_with_the_others(lines, seconds, kept):
    station = Station('K6XYZ', 7_103_200)
    old, new = (station.roam.stacks[mode].session for mode in ('vara', 'ardop'))
    old.unsent = 'W1AW', lines, True
    station.roam.tick(0)
    station.seconds += seconds
    station.roam.tick(0)
    station.roam.command('and one more')
    new.peer, new.contact = 'W1AW', object()
    new.client.connected = True
    before = len(new.calls)
    station.roam.tick(0)
    assert (new.calls[before:] == ['lost', 'and one more']) is kept


def test_lines_are_kept_for_each_station_and_named_when_given_up():
    station = Station('K6XYZ', 7_103_200)
    session = station.roam.stacks['vara'].session
    for call in 'W1AW', 'K1ABC', 'N0CALL':
        session.unsent = call, [f'for {call}'], True
        station.roam.tick(0)
        station.seconds += 60
    session.peer, session.contact = 'W1AW', object()
    station.roam.tick(0)
    assert session.calls == ['for W1AW']
    session.contact, station.said[:] = None, []
    station.seconds = 60 + AGAIN_S
    station.roam.tick(0)
    assert station.said == ['not sent to K1ABC: for K1ABC']
    station.roam.quit()
    assert station.said[1:] == ['not sent to N0CALL: for N0CALL']


def test_a_move_while_talking_to_someone_else_calls_them_back():
    here, there, air = pair(there_hz=7_103_200, ways=[Way('vara', 7_103_200, 500)])
    session = linked(here, 'vara')
    session.peer = 'K1XYZ'
    here.driver.command('/move ardop')
    session.contact = None
    assert air.run(80 + 30, until=lambda: placed(here))
    assert here.roam.stacks['ardop'].session.calls[-1][1] == 'K1XYZ'


def test_a_move_needs_a_link():
    here, _, _ = pair()
    here.driver.command('/move ardop')
    assert here.said[-1] == 'error: not linked'


@pytest.mark.parametrize('asked, mine', [('K6XYZ-7', 'K6XYZ'), ('K6XYZ', 'K6XYZ-5'), ('K6XYZ-7', 'K6XYZ-5')])
def test_a_station_is_found_by_any_ssid(asked, mine):
    here, there, air = pair(there_hz=7_103_200, there_call=mine, snr_db=(12, 12))
    here.driver.call = asked
    here.driver.place()
    assert air.run(30, until=lambda: placed(here))
    assert here.roam.stacks['pactor'].session.calls[-1][1] == mine


def test_a_probe_for_another_station_is_not_answered():
    here, there, air = pair(there_hz=7_103_200, there_call='K6XYA')
    here.driver.place()
    air.run(25)
    assert not there.sent and not placed(here)


def test_an_answer_from_another_station_is_not_taken():
    here = Station('W1AW', 7_103_200)
    here.roam.prober.call('K6XYZ')
    for n, source in enumerate(('N0AAA', 'K6XYZ-7')):
        assert here.roam.prober.answer is None
        here.roam.prober._heard(wire.Probe(wire.ANSWER, source, 'W1AW', 7, 5, 1), sounding.Path(10., 1., 1.),
                                (n + 1) * 10 * FS)
    assert here.roam.prober.answer[0].source == 'K6XYZ-7'


def test_without_recognition_only_the_answer_due_is_recorded():
    here = Station('W1AW', 7_103_200)
    book = told(here)
    prober = here.roam.prober
    prober.met = book.answers_probes
    prober.call('K6XYZ')
    for n, call in enumerate(('N0AAA', 'K6XYZ')):
        here.seconds = n * (prober.answer_s + 1)
        prober._heard(wire.Probe(wire.ANSWER, call, 'W1AW', 7), sounding.Path(10., 1., 1.), (n + 1) * 10 * FS)
    assert not book.stations and prober.answer is None


def test_no_more_than_four_dials_are_searched():
    dials = [7_103_200, 7_110_000, 14_106_500, 14_110_000, 21_110_000]
    here, there, air = pair(there_hz=dials[-1], ways=[Way('vara', dial, 500) for dial in dials])
    here.driver.place()
    air.run(150, until=lambda: here.driver._finding is None)
    assert {dial for _, dial in here.sent} == set(dials[:4]) and not placed(here)


@pytest.mark.parametrize('theirs, ours', [(1, 3), (3, 1)])
def test_the_worse_fading_of_the_two_directions_counts(theirs, ours):
    here = Station('W1AW', 7_103_200)
    talk = Talk(here.roam, 'K6XYZ', [Way('vara', 7_103_200, 500)], say=here.said.append)
    path = SimpleNamespace(snr_db=7., fading=ours)
    talk._answered(7_103_200, wire.Probe(wire.ANSWER, 'K6XYZ', 'W1AW', 7, 7, theirs), path)
    assert placed(here) == [('vara', 7_103_200)] and 'fast fading' in ' '.join(here.said)


def test_an_answer_waits_for_a_clear_frequency_and_is_dropped_when_none_comes():
    here, there, air = pair(there_hz=7_103_200)
    there.listener.busy = (7_103_200,)
    here.driver.place()
    assert air.run(30, until=lambda: any('not answered' in line for line in there.said))
    assert not there.sent
    here, there, air = pair(there_hz=7_103_200)
    there.listener.busy = (7_103_200,)
    here.driver.place()
    assert air.run(15, until=lambda: there.roam.prober._owed)
    there.listener.busy = ()
    air.run(1)
    assert there.sent


def test_a_probe_heard_before_a_move_is_not_answered_after_it():
    here, there, air = pair(there_hz=7_103_200)
    found, slow = [], [True]

    def submit(work, *args):
        found.append(work(*args))
        return SimpleNamespace(done=lambda: not (slow[0] and found[-1]), result=lambda: found[-1])
    there.roam.prober._reader = SimpleNamespace(submit=submit)
    here.driver.place()
    assert air.run(20, until=lambda: any(found))
    there.roam.move(home_channel(14_106_500))
    slow[0] = False
    air.run(3)
    assert not there.sent


def test_a_reader_that_dies_is_replaced_then_left_off_with_one_notice():
    started = []

    class Broken(Now):
        def __init__(self):
            started.append(self)

        def submit(self, work, *args):
            raise OSError('the process ended')
    here, there, air = pair()
    here.driver = here.roam
    here.roam.prober._start, here.roam.prober._reader = Broken, Broken()
    air.run(12)
    assert len(started) == 3
    assert here.said.count('channel probes are off, the rest goes on: the process ended') == 1
    with pytest.raises(HostError):
        here.roam.prober.call('K6XYZ')


def both(mode='vara'):
    """Two stations in a contact, each with a talk of its own."""
    here, there, air = pair(there_hz=7_103_200, ways=[Way(mode, 7_103_200, 500)], snr_db=(12, 12))
    there.driver = Talk(there.roam, 'W1AW', [Way(mode, 7_103_200, 500)], say=there.said.append)
    there.roam.stacks[mode].session.peer = 'W1AW'
    for one, other in ((here, 'K6XYZ'), (there, 'W1AW')):
        session = one.roam.stacks[mode].session
        session.contact, session.client.peer = object(), Peer(other, 'plain', probes=True)
        one.driver.tick(0)
    return here, there, air


def hang_up(*stations):
    for one in stations:
        one.roam.stacks['vara'].session.contact = None


@pytest.mark.parametrize('find', [False, True])
@pytest.mark.parametrize('upgrade, modems', [(False, 7), (True, 7), (False, 0)])
def test_a_new_talk_after_a_goodbye_calls_without_asking_for_a_change(find, upgrade, modems):
    here, there, air = both('ardop')
    for station in here, there:
        station.roam.stacks['ardop'].session.contact = None
        station.driver.tick(0)
    there.roam.upgrade = upgrade
    there.roam.prober.modems = lambda: modems
    told(here, recognize=True, upgrade=True, peer=Peer('K6XYZ', probes=True, modems=7))
    here.driver = Talk(here.roam, 'K6XYZ', [Way('ardop', here.dial_hz)], say=here.said.append, find=find)
    here.driver.place()
    assert air.run(20, until=lambda: placed(here))
    assert placed(here) == [('pactor' if modems else 'ardop', here.dial_hz)]
    assert here.roam.prober.answer[0].modems == modems
    assert there.roam.following is None and not any('change' in line for line in there.said)


@pytest.mark.parametrize('automatic', [False, True])
def test_a_station_that_declines_a_change_is_called_back_by_ardop(automatic):
    here, there, air = both('ardop')
    there.roam.upgrade = False
    session = here.roam.stacks['ardop'].session
    session.client.connected = True
    session.client.peer.modems, session.client.snr, here.driver._caller = 7, 12, True
    if automatic:
        session.client.lines_heard = 20
        air.run(PAUSE_S + 2)
    else:
        here.driver.command('/move')
    assert session.calls == [('bye', None)]
    here.driver.command('still here')
    session.contact, session.client.connected, session.client.close_answered = None, False, True
    there.roam.stacks['ardop'].session.contact = None
    here.driver.tick(0)
    assert air.run(12, until=lambda: placed(here))
    assert placed(here) == [('ardop', 7_103_200)]
    assert there.roam.awaited() == 'W1AW' and not any('Moving' in line for line in there.said)
    assert any('K6XYZ' in line and 'stays' in line for line in here.said)
    session.steps, session.contact, session.outgoing = None, object(), True
    session.client.connected = True
    session.client.lines_heard = 100
    air.run(PAUSE_S + 2)
    assert session.calls[-1] == 'still here' and not here.driver.moving


def test_a_declined_modem_on_the_same_dial_keeps_the_mark_and_ends_the_wait():
    here, there, air = both()
    there.roam.upgrade = False
    book = Book()
    book.mark('K6XYZ')
    for stack in here.roam.stacks.values():
        stack.session.peers = book
    here.roam.stacks['vara'].session.client.peer = book.get('K6XYZ')
    here.roam.prober.met = book.answers_probes
    here.driver.command('/move ardop')
    hang_up(here, there)
    here.driver.tick(0)
    assert air.run(12, until=lambda: placed(here))
    assert placed(here) == [('vara', 7_103_200)] and there.roam.awaited() == 'W1AW'
    assert book.get('K6XYZ').probes and book.get('K6XYZ').marked
    assert any('K6XYZ' in line and 'stays' in line for line in here.said)
    assert any('ARDOP' in line and 'kHz' not in line for line in there.said)


@pytest.mark.parametrize('upgrade', [False, True])
def test_the_id_waits_for_the_call_after_a_missed_goodbye(upgrade):
    here, there, air = pair(there_hz=7_103_200)
    there.roam.upgrade = upgrade
    held, dropped = holding(there)
    session = linked(here, 'vara')
    here.driver.command('/move ardop')
    here.seconds = there.seconds = SILENT_S
    session.contact = None
    assert air.run(20, until=lambda: placed(here))
    assert len(dropped) == 1 and placed(here) == [('ardop' if upgrade else 'vara', here.dial_hz)]
    there.seconds = there.roam.prober.answered('W1AW') + FOLLOW_S - 1
    there.roam.tick(0)
    assert held.awaited() == 'W1AW'
    there.seconds += 2
    there.roam.tick(0)
    assert held.awaited() is None


def known_station(here, call='K6XYZ'):
    book = Book()
    book.keep(Peer(call, 'plain', probes=True, marked=True, modems=7))
    here.roam.prober.met = book.answers_probes
    for stack in here.roam.stacks.values():
        stack.session.peers = book
        stack.session.client.peer = book.get(call)
    return book


@pytest.mark.parametrize('command', ['/move', '/move vara'])
@pytest.mark.parametrize('call', ['K6XYZ', 'K6XYZ-7'])
def test_a_typed_move_retries_after_a_lost_refusal(command, call):
    here, there, air = both('ardop')
    here.driver.call = call
    session = here.roam.stacks['ardop'].session
    session.peer = call
    book = known_station(here, call)
    if call == 'K6XYZ-7':
        session.client.peer = None
    there.roam.upgrade = False
    here.driver.command(command)
    session.contact = there.roam.stacks['ardop'].session.contact = None
    assert air.run(12, until=lambda: there.pending.size)
    there.pending = np.zeros(0)
    assert air.run(35, until=lambda: placed(here))
    assert here.sent == [('Sabir probe', here.dial_hz)] * 2
    assert placed(here) == [('ardop', here.dial_hz)]
    assert book.get(call) == Peer(call, 'plain', probes=True, marked=True, modems=7)
    assert not here.driver._silent and any('stays on ARDOP' in line for line in here.said)


def test_one_lost_automatic_move_keeps_the_station_for_the_next_pause():
    here, there, air = both('ardop')
    book = known_station(here)
    session = here.roam.stacks['ardop'].session
    session.client.snr, session.client.lines_heard, here.driver._caller = 12, 20, True
    air.run(PAUSE_S + 2)
    assert here.driver.moving
    session.contact = there.roam.stacks['ardop'].session.contact = None
    session.client.close_answered = True
    assert air.run(12, until=lambda: there.pending.size)
    there.pending = np.zeros(0)
    assert air.run(30, until=lambda: placed(here))
    assert here.sent == [('Sabir probe', here.dial_hz)] and placed(here) == [('ardop', here.dial_hz)]
    assert book.get('K6XYZ').probes and book.get('K6XYZ').marked
    session.steps, session.contact, session.outgoing = None, object(), True
    session.client.lines_heard = 100
    air.run(PAUSE_S + 2)
    assert here.driver.moving


@pytest.mark.parametrize('reason', ['upgrade off', 'typing'])
def test_silence_on_a_frequency_change_preserves_the_station(reason):
    here, there, air = both()
    book = known_station(here)
    there.roam.upgrade = reason != 'upgrade off'
    there.roam.typing = lambda: reason == 'typing'
    here.driver.command('/move ardop 7110')
    hang_up(here, there)
    assert air.run(130, until=lambda: placed(here))
    assert not there.sent and placed(here) == [('vara', 7_103_200)]
    assert book.get('K6XYZ') == Peer('K6XYZ', 'plain', probes=True, marked=True, modems=7)
    assert not here.driver._silent


def test_an_answer_restores_probes_for_the_next_move():
    here, there, air = both()
    book = known_station(here)
    there.roam.prober.recognize = False
    here.driver.command('/move')
    hang_up(here, there)
    assert air.run(130, until=lambda: placed(here))
    assert not book.get('K6XYZ').probes and here.driver._silent == {'K6XYZ'}
    there.roam.prober.recognize = True
    for mode, command, target in [('vara', '/move', 'pactor'), ('pactor', '/move ardop', 'ardop')]:
        session = here.roam.stacks[mode].session
        session.steps, session.contact = None, object()
        here.driver.tick(0)
        here.driver.command(command)
        session.contact = None
        assert air.run(20, until=lambda: (target, here.dial_hz) in placed(here))
        assert book.get('K6XYZ').probes and not here.driver._silent


@pytest.mark.parametrize('result', ['success', 'timeout', 'no reply'])
def test_a_half_open_pactor_call_releases_before_the_ardop_return(result):
    here, there, air = both('ardop')
    air.delay_s = .040
    old = here.roam.stacks['ardop'].session
    old.client.close_answered = True
    old.client.resend = ['last line']
    here.driver.command('/move pactor')
    here.driver.command('still here')
    old.contact = there.roam.stacks['ardop'].session.contact = None
    assert air.run(20, until=lambda: placed(here))
    assert placed(here) == [('pactor', here.dial_hz)]
    half = there.roam.stacks['pactor'].session
    released = []

    def release():
        released.append(there.seconds)
        return True

    half.say, half.unreported_hang_up = there.said.append, release
    there.roam.prober.quiet = lambda: bool(released) and result != 'no reply'
    here.roam.stacks['pactor'].session.steps = None
    air.run(25)
    assert not released and len(placed(here)) == 1
    if result == 'no reply':
        air.run(80)
        assert released and len(placed(here)) == 1
    else:
        assert air.run(65, until=lambda: old.steps is not None)
        assert len(released) == 1 and there.roam.awaited() == 'W1AW'
        assert air.run(25, until=lambda: len(placed(here)) == 3)
        assert there.roam.awaited() == 'W1AW' and old.steps is not None
        if result == 'success':
            old.steps, old.contact, old.client.connected = None, object(), True
            here.driver.tick(0)
            here.driver.tick(0)
            assert old.calls[-2:] == ['last line', 'still here'] and not here.driver.held
            assert old.calls.count('still here') == 1
            return
        air.run(50)
        assert len(placed(here)) == 3 and old.steps is None
    assert here.driver.held == ['last line', 'still here'] and 'Unsent text kept' in here.said[-1]
    assert there.roam.awaited() is None and 'PACTOR did not connect with W1AW' in there.said
    if result == 'timeout':
        assert 'W1AW did not call' in there.said


def test_a_move_to_another_dial_takes_the_other_station_along_and_back():
    here, there, air = both()
    here.driver.command('/move ardop 7110')
    hang_up(here, there)
    assert air.run(20, until=lambda: placed(here))
    air.run(1)
    assert placed(here) == [('ardop', 7_110_000)] and there.dial_hz == 7_110_000
    here.roam.stacks['ardop'].session.steps = None
    air.run(30)
    assert there.dial_hz == 7_110_000 and len(placed(here)) == 1
    air.run(30)
    assert len(placed(here)) == 2 and there.dial_hz == here.dial_hz == 7_103_200
    assert 'W1AW did not call' in there.said and there.roam.awaited() == 'W1AW'


@pytest.mark.parametrize('khz', [7110, 14110])
def test_a_station_that_does_not_go_along_is_called_where_it_is(khz):
    here, there, air = both()
    if khz == 7110:
        for stack in there.roam.stacks.values():
            stack.session.auto = False
    here.driver.command(f'/move ardop {khz}')
    hang_up(here, there)
    if khz == 14110:
        assert any('may not' in line for line in here.said)
        return
    assert air.run(130, until=lambda: placed(here))
    assert not there.sent and here.dial_hz == there.dial_hz == 7_103_200
    assert placed(here) == [('vara', 7_103_200)]


@pytest.mark.parametrize('command', ['/move', '/move ardop', '/move ardop 7110'])
def test_two_moves_at_once_end_in_one_call(command):
    here, there, air = both()
    here.driver.command(command)
    there.driver.command(command)
    hang_up(here, there)
    assert air.run(40, until=lambda: placed(here))
    air.run(10)
    assert len(placed(here)) == 1 and not placed(there) and there.dial_hz == here.dial_hz


def asked(there, source, dial_hz, at_s=10):
    there.roam.prober._heard(wire.Probe(wire.MOVE, source, 'K6XYZ', bits(['ardop']), dial_hz=dial_hz),
                             sounding.Path(10., 1., 1.), at_s * FS)
    there.roam.tick(0)


def parted(call='W1AW'):
    there = Station('K6XYZ', 7_153_200)
    session = there.roam.stacks['vara'].session
    session.peer, session.contact = call, object()
    there.roam.tick(0)
    session.contact = None
    return there


def parted_auto_off():
    there = parted()
    for stack in there.roam.stacks.values():
        stack.session.auto = False
    return there


@pytest.fixture(params=['auto off', 'upgrade off'])
def declining(request):
    if request.param == 'auto off':
        there = parted_auto_off()
    else:
        there = parted()
        there.roam.upgrade = False
    there.seconds = 10
    there.roam.prober._end = there.roam.prober._unbroken = 10 * FS
    return there


@pytest.mark.parametrize('delay', [.5, 2])
@pytest.mark.parametrize('hold', ['busy again', 'old contact'])
def test_move_refusal_waits_for_the_station(declining, hold, delay):
    there = declining
    session = there.roam.stacks['vara'].session
    if hold == 'old contact':
        session.contact = object()
    else:
        there.listener.busy = (there.dial_hz,)
    asked(there, 'W1AW-7', there.dial_hz)
    assert not there.sent and there.roam.awaited() is None
    if hold == 'busy again':
        session.steps = object()
        there.listener.busy = ()
    there.roam.tick(0)
    assert not there.sent and there.roam.prober._owed is not None
    there.seconds += delay
    there.roam.prober._end += int(delay * FS)
    session.steps = session.contact = None
    there.roam.tick(0)
    assert len(there.sent) == 1 and there.roam.awaited() == 'W1AW'
    answer, _, _ = sounding.hear(there.pending)
    assert answer.kind == wire.ANSWER and answer.modems == 0
    assert there.roam.following[-1] == there.seconds + FOLLOW_S


@pytest.mark.parametrize('already_waiting', [False, True])
def test_move_refusal_is_discarded_during_another_contact(declining, already_waiting):
    there = declining
    other = there.roam.stacks['ardop'].session
    there.listener.busy = (there.dial_hz,)
    if already_waiting:
        asked(there, 'W1AW', there.dial_hz)
        assert there.roam.prober._owed is not None
    other.peer, other.contact = 'K1ABC', object()
    if not already_waiting:
        asked(there, 'W1AW', there.dial_hz)
    there.listener.busy = ()
    there.roam.tick(0)
    assert there.roam.prober._owed is None and other.contact is not None
    other.contact = None
    there.roam.tick(0)
    assert not there.sent and there.roam.awaited() is None


def test_auto_off_move_refusal_waits_if_the_decoder_finishes_during_close():
    there = parted_auto_off()
    session, dropped = holding(there)
    there.seconds = SILENT_S
    probe = wire.Probe(wire.MOVE, 'W1AW', 'K6XYZ', bits(['ardop']), dial_hz=there.dial_hz)
    there.roam.prober._reading = 0, Now().submit(lambda: (probe, sounding.Path(10., 1., 1.), SILENT_S * FS))
    there.roam.tick(0)
    assert not dropped and not there.sent and there.roam.prober._owed is not None
    session.contact, session.client.connected = None, False
    there.roam.tick(0)
    assert len(there.sent) == 1 and there.roam.awaited() == 'W1AW'


def test_move_refusal_expires_even_if_the_next_poll_is_clear(declining):
    there = declining
    there.listener.busy = (there.dial_hz,)
    asked(there, 'W1AW', there.dial_hz)
    assert there.roam.prober._owed is not None
    there.seconds += CLEAR_S + .5
    there.roam.prober._end += CLEAR_S * FS + BLOCK
    there.listener.busy = ()
    there.roam.tick(0)
    assert there.roam.prober._owed is None and not there.sent and there.roam.awaited() is None


def test_auto_off_move_declines_and_waits_only_for_the_last_peer(tmp_path):
    from hfmodem.tests.contact.test_vchat import Desk
    there = parted_auto_off()
    session = Desk(mycall='K6XYZ', mailbox=tmp_path).session
    session.auto = False
    there.roam.stacks['vara'].session = session
    asked(there, 'K1ABC', there.dial_hz)
    assert not there.sent and there.roam.awaited() is None
    asked(there, 'W1AW-7', there.dial_hz, 20)
    assert len(there.sent) == 1
    answer, _, _ = sounding.hear(there.pending)
    assert answer.kind == wire.ANSWER and answer.destination == 'W1AW-7' and answer.modems == 0
    assert not session.auto and session.accepts_callback('W1AW')
    assert not session.accepts_callback('K1ABC')
    there.seconds += 44
    assert session.accepts_callback('W1AW-7')
    there.seconds += 1
    assert not session.accepts_callback('W1AW')


@pytest.mark.parametrize('block', ['quiet', 'refusal', 'contact', 'recognition off', 'late', 'send refused'])
def test_auto_off_move_needs_permission_to_reply(monkeypatch, block):
    there = parted_auto_off()
    if block == 'quiet':
        monkeypatch.setattr('hfmodem.core.quiet.on', lambda: True)
    elif block == 'refusal':
        there.roam.stacks['vara'].session.transmit_refusal = 'parked'
    elif block == 'contact':
        there.roam.stacks['ardop'].session.contact = object()
    elif block == 'recognition off':
        there.roam.prober.recognize = False
    elif block == 'late':
        there.seconds += 61
    else:
        there.refuse = True
    asked(there, 'W1AW', there.dial_hz)
    assert not there.sent and there.roam.awaited() is None


def test_auto_off_move_checks_quiet_again_when_the_frequency_clears(monkeypatch):
    there = parted_auto_off()
    there.listener.busy = (there.dial_hz,)
    asked(there, 'W1AW', there.dial_hz)
    assert there.roam.prober._owed and not there.sent
    monkeypatch.setattr('hfmodem.core.quiet.on', lambda: True)
    there.listener.busy = ()
    there.roam.tick(0)
    assert not there.sent and there.roam.awaited() is None


def test_a_stranger_moves_nothing_and_is_shown_once():
    met = []
    for there in (Station('K6XYZ', 7_153_200), parted('K1ABC')):
        there.roam.prober.met = met.append
        for at_s in (10, 20):
            asked(there, 'W1AW', 7_160_000, at_s)
        assert there.dial_hz == 7_153_200 and not there.sent and not met
        assert [line for line in there.said if 'W1AW' in line] == [
            'W1AW asks you to 7160.000 kHz; staying here: no contact with it just now']


@pytest.mark.parametrize('hold, dial_hz, why', [
    ('', 14_110_000, 'outside this band'), ('', 7_299_000, 'outside this band'), ('', 6_998_600, 'outside this band'),
    ('', 7_000_000, "outside this station's limits"), ('', 7_123_900, "outside this station's limits"),
    ('typing', 7_110_000, 'you are typing'), ('late', 7_110_000, 'no contact with it just now'),
    ('off', 7_110_000, 'auto-answer is off')])
def test_a_move_of_the_last_contact_is_declined(hold, dial_hz, why):
    there = parted()
    there.roam.typing = lambda: hold == 'typing'
    there.seconds += 61 if hold == 'late' else 0
    for stack in there.roam.stacks.values():
        stack.session.auto = hold != 'off'
    asked(there, 'W1AW-7', dial_hz)
    assert there.dial_hz == 7_153_200 and not there.sent and there.said[-1].endswith(why)


def test_typing_begun_while_the_answer_goes_out_keeps_the_station_here():
    there = parted()
    there.roam.prober._heard(wire.Probe(wire.MOVE, 'W1AW', 'K6XYZ', bits(['ardop']), dial_hz=7_110_000),
                             sounding.Path(10., 1., 1.), 10 * FS)
    there.roam.typing = lambda: True
    there.roam.tick(0)
    assert there.dial_hz == 7_153_200 and there.said[-1].endswith('staying here: you are typing')


def test_a_second_invitation_while_waiting_is_dropped():
    there = parted()
    asked(there, 'W1AW', 7_110_000)
    assert there.dial_hz == 7_110_000
    asked(there, 'W1AW', 7_115_000, 20)
    assert there.dial_hz == 7_110_000 and there.said[-1].endswith('waiting for W1AW')
    there.seconds += 46
    there.roam.tick(0)
    there.roam.tick(0)
    assert there.dial_hz == 7_153_200


@pytest.mark.parametrize('later', [False, True])
def test_a_lost_answer_is_waited_out_before_the_old_dial_is_called(later):
    here, there, air = both()
    if later:
        here.roam.prober.mycall = here.roam.stacks['vara'].session.client.mycall = 'A1AW'
        there.roam.stacks['vara'].session.peer = 'A1AW'
        there.driver.tick(0)
    here.driver.command('/move ardop 7110')
    hang_up(here, there)

    def lost():
        there.pending = np.zeros(0)
        return there.dial_hz == 7_110_000
    assert air.run(40, until=lost)
    assert air.run(100, until=lambda: not lost()) and not placed(here)
    assert air.run(60, until=lambda: placed(here))
    assert placed(here) == [('vara', 7_103_200)] and there.dial_hz == here.dial_hz


def test_the_wait_after_a_lost_answer_is_told_and_stop_ends_it():
    here, there, air = both()
    for stack in there.roam.stacks.values():
        stack.session.auto = False
    here.driver.command('/move ardop 7110')
    hang_up(here, there)
    assert air.run(60, until=lambda: any('No answer yet' in line for line in here.said))
    assert re.fullmatch(r'No answer yet\. Calling again on 7103\.200 kHz in up to \d\d s; /stop to give up\.',
                        here.said[-1])
    here.driver.command('/stop')
    air.run(80)
    assert not placed(here) and here.dial_hz == 7_103_200


def test_a_move_no_probe_answers_goes_back_to_what_worked():
    here, there, air = both()
    there.roam.prober.recognize = False
    here.driver.command('/move')
    hang_up(here, there)
    assert air.run(120, until=lambda: placed(here))
    assert placed(here) == [('vara', 7_103_200)] and 'going back to what worked' in here.said


@pytest.mark.parametrize('khz', ['inf', 'nan', 'x', '99999'])
def test_a_move_to_no_frequency_keeps_the_link(khz):
    here, there, air = both()
    here.driver.command(f'/move ardop {khz}')
    assert here.said[-1].startswith('error: ') and not here.roam.stacks['vara'].session.calls


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('move', ['automatic', '/move ardop'])
def test_called_console_keeps_vmail_out_of_chat(tmp_path, reverse, move):
    from hfmodem.tests.contact.test_vchat import Desk
    caller, called, air = both()
    if reverse:
        caller, called = called, caller
    source, destination = caller.roam.prober.mycall, called.roam.prober.mycall
    link = f'CONNECTED {source} {destination} 500'
    desk = Desk(mycall=destination, mailbox=tmp_path)
    s = desk.session
    called.roam.stacks['vara'].session = s
    s.talking = True
    desk.hear(link)
    called.driver.tick(0)
    called.driver.command('/vmail send weather')
    called.driver.command('rain')
    assert s.compose == ('weather', ['rain'])
    session = caller.roam.stacks['vara'].session
    session.client.connected = True
    session.client.peer.modems, session.client.snr, caller.driver._caller = 7, 12, True
    if move == 'automatic':
        session.client.lines_heard = 20
        air.run(PAUSE_S + 2)
    else:
        caller.driver.command(move)
    assert caller.driver.moving
    session.contact, session.client.connected = None, False
    desk.host.lines('DISCONNECTED')
    assert air.run(30, until=lambda: placed(caller))
    assert caller.roam.prober.answer[0].modems == 0
    assert placed(caller) == [('vara', caller.dial_hz)]
    called.driver.command('wind')
    desk.hear(link)
    session.steps, session.contact, session.outgoing = None, object(), True
    session.client.connected, session.client.lines_heard = True, 100
    air.run(PAUSE_S + 2)
    assert not caller.driver.moving
    called.driver.command('sun')
    called.driver.command('.')
    assert desk.mailbox.read(1)['body'] == 'rain\r\nwind\r\nsun'
    assert not any('wind' in text or 'sun' in text or text.endswith('.\n') for text in desk.texts if '<SM' not in text)
    air.run(SILENT_S)
    assert caller.driver.moving
    s.parking.store.close()


def test_move_after_transfer_teardown_calls_back_on_the_same_modem():
    caller, called, air = both()
    sending = called.roam.stacks['vara'].session
    sending.can_change_modem = False
    called.driver.tick(0)
    caller.driver.command('/move ardop')
    hang_up(caller, called)
    sending.can_change_modem = True
    assert air.run(30, until=lambda: placed(caller))
    assert caller.roam.prober.answer[0].modems == 0
    assert placed(caller) == [('vara', caller.dial_hz)]


def test_a_busy_modem_cannot_extend_the_callback_window():
    there = parted()
    there.roam._wait_here('W1AW-7', ('ardop',))
    held = there.roam.stacks['ardop'].session
    held.steps = object()
    assert held.awaited() == 'W1AW'
    there.seconds += FOLLOW_S
    there.roam._follow()
    assert held.awaited() is None


@pytest.mark.parametrize('mode, width', [
    ('mercury', 500), ('mercury', 2300), ('mercury', 2750),
    ('data2g', 500), ('data2g', 1200), ('data2g', 2300),
    ('aether', 500), ('aether', 2300), ('ion', 2450), ('modem73', 2400), ('ohf2800', 500), ('ohf2800', 2800),
    ('sabir', 500), ('sabir', 1500), ('sabir', 2750)])
def test_probe_call_uses_the_widest_form_that_fits_at_both_ends(mode, width):
    dial = 7_103_200
    saved = Way(mode, dial, 2750 if mode == 'mercury' else None)
    here, there, _ = pair(there_hz=dial, there_modes=(mode,), ways=[saved])
    here.roam.move(home_channel(dial, width=max(2750, width)))
    there.roam.move(home_channel(dial, width=width))
    probe = wire.Probe(wire.ANSWER, 'K6XYZ', 'W1AW', bits([mode]), width_hz=there.roam.prober._width())
    assert here.driver._answered(dial, wire.Probe.unpack(probe.pack()), sounding.Path(10, 0, 1))
    assert placed(here) == [(mode, dial)]
    assert here.roam.stacks[mode].session.calls[-1][2]['bandwidth'] == width


def test_probe_advertises_the_answer_limit():
    here, _, _ = pair()
    here.roam.move(home_channel(here.dial_hz, width=2750))
    here.listener.config = SimpleNamespace(answer_bw=500)
    assert here.roam.prober._width() == 500


@pytest.mark.parametrize('local, remote', [(2400, 2500), (2500, 2400)])
def test_ion_needs_room_at_both_ends(local, remote):
    here, _, _ = pair()
    dial = here.dial_hz
    here.roam.move(home_channel(dial, width=local))
    probe = wire.Probe(wire.ANSWER, 'K6XYZ', 'W1AW', bits(['ion']), width_hz=remote)
    assert not here.driver._answered(dial, probe, sounding.Path(10, 0, 1))
    assert not placed(here)
    session = writing(here, snr=-10)
    session.client.peer.modems = bits(['vara', 'ion'])
    assert here.driver._better(session) is None


def test_sabir_has_no_timed_advantage_over_a_live_link():
    here, _, _ = pair()
    session = writing(here, snr=10)
    session.client.peer.modems = bits(['sabir'])
    assert here.driver._better(session, text=600) is None


@pytest.mark.parametrize('old, new', [('vara', 'ion'), ('ion', 'vara'), ('vara', 'sabir'), ('sabir', 'vara')])
def test_a_named_move_carries_the_next_line_once(old, new):
    dial = 7_103_200
    here, there, air = pair(there_hz=dial, there_modes=(old, new))
    for station in (here, there):
        station.roam.move(home_channel(dial, width=2450))
    before = linked(here, old)
    here.driver.command(f'/move {new}')
    assert before.calls == [('bye', None)]
    before.contact = None
    here.driver.command('a line while changing')
    assert air.run(30, until=lambda: placed(here))
    assert placed(here) == [(new, dial)]
    assert f'Moving to {new.upper()}...' in there.said
    here.roam.stacks[new].session.client.connected = True
    after = linked(here, new)
    assert after.calls[1:] == ['a line while changing']
    assert not here.driver.held and not here.driver.kept


@pytest.mark.parametrize('offered, width', [(('vara',), 2450), (('vara', 'ion'), 2300)])
def test_a_named_ion_move_needs_a_peer_that_can_answer_it(offered, width):
    dial = 7_103_200
    here, there, air = pair(there_hz=dial, there_modes=offered)
    there.roam.move(home_channel(dial, width=width))
    before = linked(here, 'vara')
    here.driver.command('/move ion')
    before.contact = None
    assert air.run(30, until=lambda: placed(here))
    assert placed(here) == [('vara', dial)]


@pytest.mark.parametrize('old, new', [('vara', 'data2g'), ('data2g', 'vara')])
def test_the_message_saving_uses_both_modems_rates(monkeypatch, old, new):
    here, _, _ = pair()
    session = linked(here, old)
    session.client.peer.modems = bits([old, new])
    session.client.snr, here.driver._caller = 12, True
    for mode, rate in [(old, 5), (new, 50)]:
        row = (rate,) * len(choosing.MARGINS)
        table = dict.fromkeys(choosing.FADING, (row, row))
        monkeypatch.setitem(choosing.MODEMS, mode, replace(choosing.MODEMS[mode], text_rate=table))
    assert here.driver._better(session, 30) is None
    assert here.driver._better(session, 600) == new


def test_scan_waits_for_identification_and_discards_other_dials():
    here, there, air = pair(there_hz=7_103_200)
    prober = there.roam.prober
    assert not prober.pending()
    here.driver.place()
    assert air.run(30, until=lambda: there.sent)
    assert prober.pending()
    air.run(IDENT_S + 2)
    assert not prober.pending()
    prober.retuned()
    prober.poll()
    assert not prober._audio.size
