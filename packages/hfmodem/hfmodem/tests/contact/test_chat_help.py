# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`/help` against the code that takes the commands."""
import inspect
import re
from types import SimpleNamespace

import pytest

from hfmodem.bbs.frontends.vchat import VchatEntrance
from hfmodem.contact import chat_help
from hfmodem.contact.chat_roam import Roam
from hfmodem.contact.mail_parking import MailParking
from hfmodem.contact.vchat import Session
from hfmodem.tests.contact.test_advertise_trips import trip as trip
from hfmodem.tests.contact.test_vchat import Desk
from hfmodem.tests.station.test_listener import listener as listener

SAMPLES = {'MINUTES': '15', 'BANDS': '80 40', 'BAND': '40', 'SLOT': '3', 'KHZ': '14105', 'HZ': '14112000',
           'GAME': '1', 'COLOUR': 'white', 'MOVE': 'e4', 'WHITE': 'W1AW', 'BLACK': 'N0CALL', 'CALL': 'N0CALL',
           'TO_EMAIL': 'a@example.net', 'REPLY_EMAIL': 'b@example.net', 'N': '1', 'TAG': 'SNR', 'VALUE': '4', 'LETTERS': 'VB',
           'TEXT': 'hello', 'SQUARE': 'B4', 'SPEED': 'fast', 'NUMBER': '12345', 'DIGI,DIGI': 'N0CALL-1', 'COMMAND': 'beacon', 'MODE': 'vara', 'MODES': 'vara', 'ID': 'pchat20', 'SECONDS': '60'}


def taken(*functions):
    """The /words these functions compare a line against."""
    return {word for f in functions for word in re.findall(r"'(/[a-z0-9]+)'", inspect.getsource(f))}


def spelled(form):
    """A usage line as an operator would type it."""
    form = re.sub(r'([a-z]+)\|[a-z|]+', r'\1', form.replace('[', '').replace(']', ''))
    return ' '.join(SAMPLES.get(word, word) for word in form.split())


def forms(entry, skip=()):
    """Each way of typing a command that its help shows."""
    detail = [re.split(r'  +|;|, /', line)[0] for line in entry.detail.splitlines() if line.startswith('/')]
    return [spelled(form) for form in detail or [entry.usage] if not form.startswith(tuple(skip) or '\0')]


def test_help_lists_every_command_and_no_other():
    code = taken(Session._local, Session.command, Session._command, Roam.command, Roam._command,
                 Roam._send_command, VchatEntrance.command, MailParking.local_command)
    assert set(chat_help.ENTRIES) == code


def test_the_shared_session_alone_lists_its_own_commands():
    assert {e.word for e in chat_help.ENTRIES.values() if e.multimode} == (
        taken(Roam.command, Roam._command, Roam._send_command)
        - taken(Session._local, Session.command, Session._command))


def test_full_screen_help_lists_what_the_full_screen_chat_takes():
    textual_chat = pytest.importorskip('hfmodem.ui.textual_chat')
    screen = {word: e for word, e in chat_help.ENTRIES.items() if e.screen}
    assert set(screen) == taken(textual_chat.parse_action)
    for entry in screen.values():
        for form in forms(entry, entry.line_only):
            assert textual_chat.parse_action(form), form
    hint = inspect.getsource(textual_chat.ActionPalette.compose)
    for form in re.findall(r'/[a-z][^·\\\']*', hint):
        assert textual_chat.parse_action(spelled(form)), form


@pytest.mark.parametrize('session', [{}, {'multimode': True}, {'screen': True}])
def test_help_fits_a_terminal(session):
    said = [chat_help.START, *chat_help.overview(**session)]
    for word in chat_help.ENTRIES:
        said += chat_help.explain(word, **session)
    assert [line for line in said if len(line) > 80] == []


def test_every_form_the_help_shows_is_understood():
    for entry in chat_help.ENTRIES.values():
        if entry.multimode or entry.word == '/quit':
            continue
        for form in forms(entry):
            desk = Desk()
            desk.hear('CONNECTED W9SSJ KF0RKC 500')
            desk.session.command(form)
            assert not any(line.startswith(('usage:', 'error: usage', 'No command')) for line in desk.said), form


@pytest.mark.parametrize('form', [form for entry in chat_help.ENTRIES.values() if entry.multimode
                                  for form in forms(entry)])
def test_every_form_of_the_shared_session_is_understood(trip, form):
    assert not refused(trip[0], form)


@pytest.mark.parametrize('form', ['/advertise statuz', '/mode morse', '/channel nowhere', '/home here',
                                  '/monitor morse on', '/monitor vara'])
def test_a_wrong_form_of_the_shared_session_is_refused(trip, form):
    assert refused(trip[0], form)


def refused(roam, form):
    roam.runtimes = SimpleNamespace(restart=lambda mode: None, stop=lambda mode: None,
                                    retire=lambda mode, **how: None)
    passed_on = []
    if form.startswith('/js8'):
        js8 = SimpleNamespace(native=SimpleNamespace(
            command=lambda line: None, speeds=lambda: ('slow', 'normal', 'fast'),
            station=SimpleNamespace(inbox=SimpleNamespace(messages=()))))
        roam.stacks['js8'] = SimpleNamespace(session=SimpleNamespace(
            client=SimpleNamespace(bridge=js8, connected=False), owed=False, stoppable=False, beacon_pending=False))
    for stack in roam.stacks.values():
        stack.session.command = lambda line: passed_on.append(line) or True
    before = len(roam.listener.warnings)
    roam.command(form)
    return passed_on + [line for line in roam.listener.warnings[before:]
                        if line.startswith(('error', 'usage', 'No command')) and line != 'error: vara is running']


def test_help_for_one_command():
    desk = Desk()
    desk.do('/help auto')
    assert '/auto [on|off]: answer incoming calls, or not' in desk.said
    assert any('--answer-bw HZ' in line for line in desk.said)
    assert any('/auto off' in line for line in desk.said) and any('--mail' in line for line in desk.said)
    desk.do('/help mode')
    assert 'Only in console chat' in desk.said[-1]
    desk.do('/help /beacn')
    assert desk.said[-1] == 'No command /beacn. Did you mean /beacon? /help lists them.'
