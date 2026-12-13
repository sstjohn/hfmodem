# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The acknowledgement word, replayed over every answered packet on the
two-station tapes.

`fixtures/p4-ack-answers-1210.tsv` has one row per packet a reference modem
answered: the word its receiver keyed last, the packet, the word it drew and
what the sender keyed next. The receiver rows go through `ack_word` and the
sender rows through `sender_reaction`. A row the machine does not give is an
expected failure under its tape instant."""

import csv
from pathlib import Path

import pytest

from hfmodem.shrike.p4turn import ADVANCES, ack_word, sender_reaction
from hfmodem.tests.evidence import require_input

TABLE = require_input(Path(__file__).parent / 'fixtures' / 'p4-ack-answers-1210.tsv',
                      allow_module_level=True)
WORDS = ('X27', 'V27', 'T27', 'W27', 'U27', 'Z27')

RECEIVER_UNEXPLAINED = {
    'w0913 491.286': 'T27 is the first word to v7; the caller advances on it',
    'w0913 493.456': 'V27 to the opening body',
    'k0054a 137.036': 'V27 to the opening body',
    'mon 4008.223': 'U27 to a first chirp behind V27, and the chirp comes again',
    'S1 103.030': 'W27 grants the request',
    'S1 104.28': 'V27 behind the W27 grant, sender unheard',
    'S1 107.380': 'W27 to the request body',
    'S2 71.210': 'X27 to the second copy, and the same bytes come again as SF8',
    'B1 22:42.247': 'U27 to a chirp behind X27, and the sender goes on',
    'B2 28:42.167': 'V27 to the packet behind a request no grant answered on tape',
}
SENDER_UNEXPLAINED = {
    'w0913 493.456': 'the opening body goes on behind V27',
    'k0054a 137.036': 'the opening body goes on behind V27',
    'mon 4008.223': 'the chirp comes again behind a changed word',
    'S2 71.210': 'the same bytes come again as SF8 behind a changed word',
    'B2 28:42.167': 'the sender goes on behind V27 with no grant on tape',
}


def table():
    with TABLE.open(newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    last = {}
    for row in rows:
        station = row['tape'], row['sender']
        # A receiver whose last word went unread on tape has an unknown register.
        row['register'] = (None if row['receiver_prev_word'] == '(none)'
                           and last.get(station) == '(not heard)'
                           else 'V27' if row['receiver_prev_word'] == '(none)'
                           else row['receiver_prev_word'])
        last[station] = row['answer']
        row['id'] = f"{row['tape']} {row['instant']}"
    return rows


def announces(row):
    value = row['value_or_status']
    return row['form'] == 'RS' and value[1:].isdigit() and int(value[1:]) >= 48


def packets(row):
    """The classes the receiver may have put this packet in, from what the
    sender did next; None where the tape does not say."""
    following, level = row['sender_next'], row['next_form_level']
    if row['answer'] not in WORDS or row['register'] not in WORDS:
        return None
    if row['form'] == 'REQ':
        return ('request',)
    if following == 'rep':
        return (None, 'refused')
    if following == 'down':
        return ('refused',)
    if following in ('adv', 'end'):
        return ('announce' if announces(row) else {'up': 'up', 'down': 'down'}.get(level, 'taken'),)
    return None


def reactions(row):
    """The reactions that fit what the sender keyed next."""
    following, level = row['sender_next'], row['next_form_level']
    word = 'Y27' if row['answer'] == 'Y27+body' else row['answer']
    if row['form'] == 'REQ' or word not in (*WORDS, 'Y27') or row['register'] is None:
        return None
    if following == 'adv':
        return word, {'up': ('up',), 'down': ('down',), 'same': ('advance', 'long')}.get(level, ADVANCES)
    return word, {'rep': ('repeat', 'reform'), 'down': ('reform',), 'turn': ('yield',),
                  'end': ('advance',)}.get(following)


def cases(select, unexplained):
    found = [pytest.param(row, select(row), id=row['id'],
                          marks=[pytest.mark.xfail(strict=True, reason=unexplained[row['id']])]
                          if row['id'] in unexplained else [])
             for row in table() if select(row) is not None and select(row)[-1] is not None]
    assert unexplained.keys() <= {case.id for case in found}
    return found


@pytest.mark.parametrize('row, classes', cases(packets, RECEIVER_UNEXPLAINED))
def test_the_receiver_keys_the_taped_word(row, classes):
    assert row['answer'] in {ack_word(row['register'], packet) for packet in classes}


@pytest.mark.parametrize('row, fit', cases(reactions, SENDER_UNEXPLAINED))
def test_the_sender_does_what_the_tape_shows(row, fit):
    word, expected = fit
    assert sender_reaction(row['register'], word) in expected


def test_the_table_is_the_whole_tape_set():
    rows = table()
    assert len(rows) == 273
    assert len(cases(packets, RECEIVER_UNEXPLAINED)) == 184
    assert len(cases(reactions, SENDER_UNEXPLAINED)) == 182


def test_the_idle_ladder_draws_its_taped_words():
    # k0003 1483.060-1486.810: v13, v12, v11, v10 behind a grant.
    register, keyed = 'V27', []
    for packet in ('taken', 'up', 'taken', 'up'):
        register = ack_word(register, packet)
        keyed.append(register)
    assert keyed == ['X27', 'T27', 'X27', 'T27']


def test_a_repeat_already_answered_draws_the_other_plain_word():
    # mon 4064.474 X27, 4068.219 V27 to the identical chirp.
    assert ack_word(ack_word('V27', 'taken'), 'taken') == 'V27'


def test_an_announcing_short_never_draws_the_same_word_twice_running():
    # WS8EOC-80 12-11 06:02Z: v53/B drew U27 twenty-four times running and
    # came again every time. No tape row answers a short from 48 up while the
    # register is U27.
    def answers(register, packets):
        keyed = []
        for packet in packets:
            register = ack_word(register, packet)
            keyed.append(register)
        return keyed

    assert answers('X27', ('announce',) * 3) == ['U27', 'X27', 'U27']
    assert answers('X27', ('announce', None)) == ['U27', 'U27']
