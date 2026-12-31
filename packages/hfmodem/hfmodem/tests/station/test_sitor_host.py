# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""SITOR-A as the station's chat uses it: who called, whose turn it is, and what telex can say."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.lanner import arq
from hfmodem.lanner.identity import Identity
from hfmodem.station.contact import ContactOwner
from hfmodem.station.link import SitorLink
from hfmodem.station.sitor_host import SitorHost, telex
from hfmodem.tests.lanner.test_arq import Pair


class End:
    """A host on one of the pair's links, with the calls its modem would make."""

    def __init__(self, link, call, pair):
        self.link, self.pair, self.events, self.said = link, pair, [], []
        self.modem = NS(link=link, call=link.call, post=lambda fn: fn(), observer=None,
                        modem=NS(answering=True, answer_to=lambda own: setattr(link, 'own', list(own))))
        self.host = SitorHost(self.modem, lambda *event: self.events.append(event), say=self.said.append,
                              clock=lambda: pair.cycle * arq.CYCLE_S)
        link.tell = self.host.event
        self.host.command(f'MYCALL {call}')

    def lines(self, *kinds):
        return [value for kind, value in self.events if kind == 'line' and value.split()[0] in kinds]

    @property
    def text(self):
        return b''.join(value for kind, value in self.events if kind == 'data').decode()


@pytest.fixture
def pair():
    pair = Pair()
    pair.ends = End(pair.a, 'K1ABC', pair), End(pair.b, 'N0CALL', pair)
    step = pair.step

    def both():
        step()
        for end in pair.ends:
            end.host.turn()
    pair.step = both
    return pair


def test_a_caller_is_known_by_name_and_the_turn_goes_to_whoever_has_text(pair):
    caller, called = pair.ends
    caller.host.command('CONNECT K1ABC N0CALL')
    pair.until(lambda: called.lines('CONNECTED'))
    assert caller.lines('CONNECTED') == called.lines('CONNECTED') == ['CONNECTED K1ABC N0CALL 500']
    caller.host.write(b'play zork\r')
    pair.until(lambda: called.text)
    called.host.write(b'West of House\rIt\'s [dark] \xe2\x80\x94 "very"!\r>')
    called.host.write(b'more\r')
    pair.until(lambda: 'MORE' in caller.text)
    assert called.text == 'PLAY ZORK\r'
    assert [value for kind, value in caller.events if kind == 'delivered'] == [len(b'play zork\r')]
    assert caller.text == ('DE N0CALL. THIS LINK CARRIES ABOUT 6 CHARACTERS A SECOND.\r'
                           "WEST OF HOUSE\rIT'S (DARK) - 'VERY'.\rMORE\r")
    named = caller.lines('IDENTIFIED')
    assert named == ['IDENTIFIED']
    caller.host.write(b'g\r')
    caller.host.command('DISCONNECT')
    pair.until(lambda: caller.lines('DISCONNECTED') and called.lines('DISCONNECTED'))
    assert called.text == 'PLAY ZORK\rG\r'
    assert caller.lines('IDENTIFIED', 'DISCONNECTED') == named + ['DISCONNECTED']


def test_a_telex_machine_is_asked_who_it_is_and_its_first_lines_are_kept(pair):
    called, a = pair.ends[1], pair.a
    a.tell, a.answerback = lambda ev: None, '3000 COAST'
    a.call(Identity.of('N0CALL'))
    pair.ends[0].host.turn = lambda: None
    a.send('HELLO THERE\n')
    pair.until(lambda: a.state == a.SENDING and called.host._asked > 1)
    a.send('W1XYZ')
    a.over()
    pair.until(lambda: called.lines('CONNECTED'))
    assert called.lines('CONNECTED') == ['CONNECTED W1XYZ N0CALL 500']
    assert called.text == 'HELLO THERE\r3000 COAST\r'


def telex_caller(pair):
    """The caller's end as a machine with somebody typing at it, and no answerback."""
    a = pair.a
    a.tell, a.answerback = pair.events[0].append, ''
    pair.ends[0].host.turn = lambda: None
    return a


@pytest.mark.parametrize('call', ['VE3/W1AW', 'W1AW/VE3', 'W1AW/P', 'F/W1AW/P', 'W1AW'])
def test_a_caller_with_a_prefix_or_suffix_is_known_by_all_of_it(pair, call):
    called, a = pair.ends[1], telex_caller(pair)
    a.call(Identity.of('N0CALL'))
    a.send(f'N0CALL DE {call} K\n')
    pair.until(lambda: called.lines('CONNECTED'))
    assert called.lines('CONNECTED') == [f'CONNECTED {call} N0CALL 500']


def lose(pair, *, sending):
    """A contact in which the called station has text for K1ABC, and the path goes."""
    caller, called = pair.ends
    caller.host.command('CONNECT K1ABC N0CALL')
    pair.until(lambda: 'SECOND' in caller.text and pair.b.state == pair.b.RECEIVING)
    called.host.write(b'secret 12345 for k1abc alone\r')
    if sending:
        pair.until(lambda: 'SECRET' in caller.host._heard)
    pair.outage = range(pair.cycle, pair.cycle + 45)
    pair.until(lambda: pair.b.state == pair.b.LOST)
    return caller, called


@pytest.mark.parametrize('sending', [True, False])
def test_a_contact_that_broke_off_goes_on_once_the_caller_has_named_itself(pair, sending):
    caller, called = lose(pair, sending=sending)
    pair.until(lambda: 'ALONE' in caller.text)
    assert caller.text.replace('\r', '').endswith('SECRET 12345 FOR K1ABC ALONE')
    assert called.lines('CONNECTED', 'DISCONNECTED') == ['CONNECTED K1ABC N0CALL 500']
    assert 'SITOR-A: K1ABC is back' in called.said
    called.host.write(b'more\r')
    pair.until(lambda: 'MORE' in caller.text)
    caller.host.write(b'reply\r')
    pair.until(lambda: called.text == 'REPLY\r')


@pytest.mark.parametrize('sending', [True, False])
def test_somebody_else_who_calls_back_gets_nothing_of_the_lost_contact(pair, sending):
    caller, called = lose(pair, sending=sending)
    pair.outage = range(0)
    pair.a.drop()
    a = telex_caller(pair)
    before = len(pair.events[0])
    a.call(Identity.of('N0CALL'))
    a._rephasing = sending                  # a set that goes along with CS3
    a.send('K1ABC WAS HERE\nDE W1XYZ\n')
    a.over()
    called.host.write(b'and this\r')
    pair.until(lambda: len(called.lines('CONNECTED')) == 2)
    called.host.write(b'hello xyz\r')
    pair.until(lambda: 'HELLO XYZ' in ''.join(e.text for e in pair.events[0][before:] if e.kind == 'TEXT'))
    heard = ''.join(e.text for e in pair.events[0][before:] if e.kind == 'TEXT')
    assert not any(word in heard for word in ('SECRET', '12345', 'ALONE', 'AND THIS'))
    assert called.lines('CONNECTED', 'DISCONNECTED') == [
        'CONNECTED K1ABC N0CALL 500', 'DISCONNECTED', 'CONNECTED W1XYZ N0CALL 500']
    assert 'SITOR-A: W1XYZ called, not K1ABC' in called.said
    assert any(text.endswith('characters for K1ABC were not sent') for text in called.said)


def test_a_call_to_the_other_number_ends_the_lost_contact_first(pair):
    called, link = pair.ends[1], pair.b
    pair.ends[0].host.command('CONNECT K1ABC N0CALL')
    pair.until(lambda: called.lines('CONNECTED'))
    while link.state != link.LOST:
        link.receive((None,) * link.expects)
        called.host.turn()
    link.answer(Identity.parse('3000'))
    called.host.event(arq.Event('TEXT', 'DE W1XYZ\n'))
    assert called.lines('CONNECTED', 'DISCONNECTED') == [
        'CONNECTED K1ABC N0CALL 500', 'DISCONNECTED', 'CONNECTED W1XYZ N0CALL 500']


@pytest.mark.parametrize('cycles', [0, 1, 2, 3, 5])
def test_clearing_the_queue_keeps_our_callsign(pair, cycles):
    caller, called = pair.ends
    caller.host.command('CONNECT K1ABC N0CALL')
    pair.until(lambda: caller.lines('CONNECTED'))
    caller.host.write(b'not this\r')
    for _ in range(cycles):
        pair.step()
    caller.host.command('CLEANTXBUFFER')
    pair.until(lambda: caller.lines('IDENTIFIED'))
    pair.until(lambda: called.lines('CONNECTED'))
    assert called.lines('CONNECTED') == ['CONNECTED K1ABC N0CALL 500']
    assert 'NOT THIS' not in called.text


def test_letters_and_text_that_a_telex_machine_has():
    assert [Identity.of(c).signals for c in ('K1ABC', 'W1AW', 'VE3ABC', 'N0CALL-7', 'VE3/W1AW', 'W1AW/P')] == [
        'KABC', 'WWAW', 'VABC', 'NALL', 'WWAW', 'WWAW']
    assert telex('Café +?\r\n\r\n  >') == 'CAFE + ?\n'
    assert telex('“quoted” • 5°') == "'QUOTED' X 5 DEG"
    arq.Link.encode(telex(''.join(map(chr, range(9, 0x250))) + '\u2603'))


def test_the_lane_rests_and_answers_nobody_while_another_mode_has_the_contact():
    from hfmodem.lanner.arqmodem import CYCLE, burst
    from hfmodem.station.arbiter import TxArbiter
    arbiter = TxArbiter(None, None)
    station = NS(arbiter=arbiter, rig=None, audio=None, boundaries=None, cfg=NS(
        protocols={'sitor': NS(addresses=('32610',), options={})}))
    lane = SitorLink(station)
    sent = []
    lane.modem.modem._send, lane.modem.modem.turn = lambda *a: sent.append(a) or 1, 3000

    def called():
        """Two calls of 32610 on the lane."""
        audio = np.zeros(12 * CYCLE, np.float32)
        for k in range(8):
            block = burst(arq.call_blocks(Identity.parse('32610'))[k % 2])
            audio[k * CYCLE:k * CYCLE + len(block)] = block
        for at in range(0, len(audio), 480):
            lane.lane.push(NS(n0=called.at, samples=audio[at:at + 480], t=0.))
            called.at += 480
            lane.modem.step()
    called.at = 0
    other = ContactOwner(arbiter, 'vara')
    assert other.admit()
    called()
    assert lane.resting and not lane.active and not sent
    other.close()
    called()
    assert sent and lane.contact.token is not None
    lane.modem.link.drop()
    lane.modem.step()
    assert lane.contact.token is None
