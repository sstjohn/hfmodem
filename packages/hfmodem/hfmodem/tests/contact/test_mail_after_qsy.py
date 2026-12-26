# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Collecting parked mail across a QSY, against a relay with recorded behaviour.

The relay leaves the calling dial about 10 s after the invitation is delivered, idles
on the slot every 3.67 s, and once it has our <TL> sends <QSYR> and the parked mail in
one record. Nobody asks it for the mail.
"""
import pytest

from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_mail_collection import notice
from hfmodem.tests.contact.test_vchat import Desk

MAIL = '<SM><TME:2026-12-23 09:00:00><FRM:N0VM><SBJ:Test><MSG:hello\r\n73>'
SLOT = v.slot_frequency(20, 1)
COLLECTING = 'Collecting mail from K9TST once the QSY has ended'


class Relay:
    """`takes`: seconds after our move at which it has read our <TL>; None for never."""

    def __init__(self, *, takes=8, mail=MAIL, polls=True, delivers=2):
        self.desk = Desk(**{'CONNECT W9SSJ K9TST': self.connected})
        self.host, self.session, self.flow = self.desk.host, self.desk.session, self.desk.flow
        self.takes, self.mail, self.polls, self.delivers = takes, mail, polls, delivers
        self.due, self.wrote = [], []
        self.host.data.respond = self.wire

    def connected(self):
        self.host.data.incoming.append(v.frame_message('<VW>\r\n<AWQ>'))
        return ['OK', 'CONNECTED W9SSJ K9TST 500', 'SN -2.0']

    def at(self, seconds, action):
        self.due.append((self.host.now + seconds, action))

    def buffer(self, n):
        return lambda: self.host.lines(f'BUFFER {n}')

    def send(self, text):
        return lambda: self.host.data.incoming.append(v.frame_message(text))

    def wire(self, data):
        text = data.decode()
        self.wrote.append((self.flow.dial, text.partition(' ')[2]))
        self.host.lines(f'BUFFER {len(data)}')
        if self.flow.dial == SLOT and text == '4 <TL>':
            self.moved = self.host.now
            if self.polls:
                for n in range(60):
                    self.at(10 + 3.67 * n, lambda: self.session.diagnostic('peer_heard'))
            if self.takes is not None:
                self.at(self.takes, self.buffer(0))
                self.at(self.takes + 2, self.send('\r\n'.join(['<QSYR>'] + [self.mail] * bool(self.mail))))
        elif self.flow.dial != SLOT or self.takes is not None:
            self.at(self.delivers, self.buffer(0))

    def run(self, until, seconds=200):
        end = self.host.now + seconds
        while not until():
            assert self.host.now < end, self.desk.said
            now = [action for at, action in self.due if at <= self.host.now]
            self.due = [entry for entry in self.due if entry[0] > self.host.now]
            for action in now:
                action()
            self.host.now += .05
            self.desk.tick()

    def settled(self):
        return self.session.steps is None and not self.session._held

    def call(self, phase=None):
        """Call the relay, up to `phase` of the move."""
        self.session.command('/call K9TST')
        if phase is not None:
            self.run(lambda: self.flow.qsy_phase == phase)

    @property
    def said(self):
        return self.desk.legacy_said

    def tags(self):
        return [text for _, text in self.wrote]


ACCEPTANCE = 'waiting for peer acceptance (<QSYR>)'


def test_the_mail_comes_with_the_acceptance_and_a_later_collect_says_so():
    r = Relay()
    r.call()
    r.run(r.settled)
    assert r.flow.dial == SLOT and r.host.client.connected and not r.desk.kinds('error')
    assert r.desk.mailbox.read(1)['from'] == 'N0VM' and r.tags().count('<SMR>') == 1
    before = list(r.wrote)
    r.session.command('/vmail collect')
    assert r.said[-1] == '1 VMail received; anything more from K9TST comes by itself'
    assert r.wrote == before and r.session.steps is None


@pytest.mark.parametrize('takes', [28, 45, 70])
def test_a_relay_heard_on_the_slot_is_waited_for_past_the_35_s(takes):
    r = Relay(takes=takes)
    r.call()
    r.run(r.settled)
    assert r.flow.dial == SLOT and len(r.desk.mailbox.entries()) == 1
    assert not r.desk.kinds('error')


@pytest.mark.parametrize('polls, bound, said', [
    (True, 90, 'heard on 14104.250 but no contact; back on 14105.000'),
    (False, v.QSY_BACK_S, 'nothing heard on 14104.250; back on 14105.000')])
def test_a_relay_that_never_accepts_leaves_the_link_on_the_calling_dial(polls, bound, said):
    r = Relay(takes=None, polls=polls)
    r.call(ACCEPTANCE)
    r.run(lambda: r.flow.dial == v.CALLING_HZ[20])
    assert bound <= r.host.now - r.moved < bound + 2
    r.run(r.settled)
    assert f'error: {said}' in r.said and r.host.client.connected
    assert r.flow.qsy_phase is None and r.flow.qsy_until is None


def test_the_end_of_the_wait_moves_each_time_the_relay_is_heard():
    r = Relay(takes=None)
    r.call(ACCEPTANCE)
    r.run(lambda: r.host.now > r.moved + 1)
    assert r.flow.qsy_until == pytest.approx(r.moved + v.QSY_BACK_S, abs=.2)
    r.run(lambda: r.host.now > r.moved + 11)
    assert r.flow.qsy_until == pytest.approx(r.moved + 10 + v.QSY_BACK_S, abs=.3)


def test_commands_typed_during_the_move_leave_it_running_and_follow_it():
    """Local settings apply at once; a repeated collect and a BBS list leave one of each to run."""
    r = Relay(takes=20)
    r.call(ACCEPTANCE)
    moving, sent = r.session.steps, list(r.wrote)
    for line in ('/vmail collect', '/vmail collect', '/verbose', '/follow all', '/bbs list', ''):
        assert r.session.command(line)
        assert r.session.steps is moving and r.flow.qsy_phase == ACCEPTANCE, line
    assert r.wrote == sent
    assert r.said.count(COLLECTING) == 1
    assert any(line.startswith('BBS list queued') for line in r.said)
    r.run(lambda: '<BLR>' in r.tags())
    assert r.flow.dial == SLOT and len(r.desk.mailbox.entries()) == 1
    tags = r.tags()
    assert tags.count('<QSYF>000014104250</QSYF>') == 1 and tags.count('<BLR>') == 1
    assert tags.index('<TL>') < tags.index('<SMR>') < tags.index('<BLR>')


@pytest.mark.parametrize('line', ['/bbs get 1', '/email send a@b.example c@d.example Hi', '/inquire heard',
                                  '/tag SMR', '/exact hi', '/clear', '/cq 3', '/call K1ABC cf'])
def test_a_command_that_starts_something_waits_for_the_qsy(line):
    r = Relay(takes=None)
    r.call(ACCEPTANCE)
    moving, sent, tunes = r.session.steps, list(r.wrote), list(r.desk.tunes)
    r.session.command(line)
    r.session.command(line)
    assert r.session.steps is moving and (r.wrote, r.desk.tunes) == (sent, tunes)
    assert r.said[-2:] == [f'{line} waits for the QSY to end', f'{line} already waits for the QSY to end']


def sent_text(r, *lines):
    return [text.strip() for text in r.tags() if text.strip() in lines]


def test_text_waits_only_while_the_invitation_is_going_out():
    r = Relay()
    r.call('waiting for invitation delivery')
    r.session.command('one')
    assert 'one\n' not in r.tags() and r.said[-1] == 'Text waits for the QSY to end'
    r.run(lambda: r.flow.qsy_phase == ACCEPTANCE)
    r.session.command('two')
    assert not sent_text(r, 'one', 'two')
    r.run(r.settled)
    r.session.command('three')
    assert sent_text(r, 'one', 'two', 'three') == ['one', 'two', 'three']


def test_text_with_nothing_waiting_goes_out_during_the_wait_for_acceptance():
    r = Relay(takes=None)
    r.call(ACCEPTANCE)
    r.session.command('one')
    assert sent_text(r, 'one') == ['one'] and not r.session._held


def test_text_follows_a_command_that_waits():
    r = Relay()
    r.call(ACCEPTANCE)
    for line in ('/exact two', 'three'):
        r.session.command(line)
    assert not sent_text(r, 'two', 'three')
    r.run(r.settled)
    assert sent_text(r, 'two', 'three') == ['two', 'three']


def test_text_typed_while_kept_lines_run_goes_behind_them():
    r = Relay()
    r.call('waiting for invitation delivery')
    for line in ('one', 'two', 'three'):
        r.session.command(line)
    r.desk.tick = r.session.tick        # one kept line for each tick
    r.run(lambda: r.session.steps is None and len(r.session._held) == 2)
    r.session.command('four')
    assert r.said[-1] == 'Text waits for the lines before it'
    r.run(r.settled)
    assert sent_text(r, 'one', 'two', 'three', 'four') == ['one', 'two', 'three', 'four']


def test_a_vmail_begun_behind_waiting_text_keeps_its_own_body():
    r = Relay()
    r.call('waiting for invitation delivery')
    for line in ('one', '/vmail send Test', 'body', '', 'end', '.'):
        r.session.command(line)
    r.run(r.settled)
    assert sent_text(r, 'one', 'body', 'end', '.') == ['one']
    mail = [text for text in r.tags() if text.startswith('<SM>')]
    assert len(mail) == 1 and 'body\r\n\r\nend' in mail[0]


@pytest.mark.parametrize('report, heard', [('SN --', False), ('SN -7.0', True)])
def test_only_a_measured_signal_counts_as_the_peer_heard(report, heard):
    r = Relay(takes=None, polls=False)
    r.call(ACCEPTANCE)
    r.run(lambda: r.host.now > r.moved + 5)
    before = r.host.client.heard_at
    r.host.lines(report)
    r.desk.tick()
    assert (r.host.client.heard_at != before) is heard


@pytest.mark.parametrize('line', ['/stop', '/bye'])
def test_stop_and_bye_end_the_move_and_name_what_was_not_sent(line):
    r = Relay(takes=None, polls=False)
    r.call(ACCEPTANCE)
    r.session.command('/inquire heard')
    r.session.command(line)
    r.run(lambda: not r.host.client.connected and r.session.steps is None)
    r.desk.tick()
    assert 'Link ended; not sent: /inquire heard' in r.said
    assert '<LHR>' not in r.tags() and not r.session._held


def test_a_collect_on_a_failed_move_invites_the_relay_again():
    r = Relay(takes=None, polls=False)
    r.call(ACCEPTANCE)
    r.session.command('/vmail collect')
    r.run(lambda: r.flow.dial == v.CALLING_HZ[20])
    r.takes = 8
    r.at(4, r.buffer(0))                # the greeting left over from the slot is taken here
    r.run(lambda: r.desk.mailbox.entries())
    assert r.tags().count('<QSYF>000014104250</QSYF>') == 2
    assert r.flow.dial == SLOT


def test_a_relay_without_mail_is_reported_once():
    r = Relay(mail=None)
    r.call()
    r.run(r.settled)
    r.session.command('/vmail collect')
    asked = r.host.now
    none = 'No VMail from K9TST in 90 s; /bye ends the link'
    r.run(lambda: none in r.said)
    assert 90 <= r.host.now - asked < 93
    end = r.host.now + 120
    r.run(lambda: r.host.now > end)
    assert r.said.count(none) == 1


def test_a_notice_from_before_a_band_change_still_collects():
    r = Relay()
    notice(r.desk, source='K9TST')
    r.flow._channel_revision += 1
    r.session.command('/vmail collect K9TST')
    r.run(lambda: r.desk.mailbox.entries())
    assert r.flow.dial == SLOT and not r.desk.kinds('error')
