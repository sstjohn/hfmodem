# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The messages two chat programs exchange to play a game, read as they came.

Nothing here answers one, and a value is kept as raw text.
"""
from dataclasses import asdict, dataclass
import re

MEANS = {'P': 'invitation', 'PR': 'acceptance', 'PJ': 'refusal', 'PM': 'move',
         'PA': 'end', 'PE': 'rematch', 'PU': 'resume'}
TAG = re.compile(r'<(?:(P):([^<>]*)|(P[RJMAEU])(?::([^<>]*))?)>')
#: The other program's games that are not played here.
LISTED = {'1': 'Tic-Tac-Toe', '2': 'Connect Four'}
#: The answers to a shot. Nothing else a move is likely to say looks like one.
SHOT_ANSWER = re.compile(r'[MH]|S[1-5]')
CHESS_MOVE = re.compile(r'[KQRBNP]?[a-h][1-8][-x:]?[a-h][1-8](?:[=/(]?[QRBNqrbn]\)?)?[+#]*'
                        r'|[KQRBNP]?[A-H][1-8][-X:]?[A-H][1-8]=?[QRBN]?|([O0])-?\1(?:-?\1)?[+#]*'
                        r'|[KQRBN][a-h]?[1-8]?x?[a-h][1-8][+#]*|[a-h]x[a-h][1-8](?:=?[QRBN])?[+#]*')


@dataclass(frozen=True)
class Message:
    tag: str
    value: str | None
    raw: str
    #: The value cut at its commas, for a resume.
    fields: tuple = ()

    @property
    def means(self):
        return MEANS[self.tag]


def _message(match):
    tag = match[1] or match[3]
    value = match[2] if match[1] else match[4]
    return Message(tag, value, match[0], tuple(value.split(',')) if tag == 'PU' and value is not None else ())


def read(text):
    """The game messages in `text`, in order."""
    return [_message(match) for match in TAG.finditer(text)]


def located(text):
    """Each game message with where it starts and ends in `text`."""
    return [(_message(match), *match.span()) for match in TAG.finditer(text)]


def chat(text):
    """What `text` says beside its game messages."""
    return TAG.sub('', text).strip()


def told(messages):
    """Which game these are from, as far as they show it, or ''."""
    moves = [m.value or '' for m in messages if m.tag == 'PM']
    if any(SHOT_ANSWER.fullmatch(move) for move in moves):
        return 'Battleship'
    if any(CHESS_MOVE.fullmatch(move) for move in moves):
        return 'chess'
    numbers = [m.value if m.tag == 'P' else m.fields[0] for m in messages if m.tag == 'P' or m.fields]
    return next((LISTED[n] for n in numbers if n in LISTED), '')


def describe(messages):
    """The game in a phrase for the operator."""
    game = told(messages)
    number = next((m.value if m.tag == 'P' else m.fields[0] for m in messages if m.tag == 'P' or m.fields), None)
    return f'looks like {game}' if game else f'game number {number}' if number else 'which game is still to be seen'


def row(message):
    return asdict(message) | {'fields': list(message.fields)}
