# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What the operator may do in a chat session that cannot transmit."""
from ..core import quiet
from . import chat_state

#: Commands that only read, retune or set something here, whatever follows them.
LOCAL = frozenset(('/status', '/help', '/heard', '/gateways', '/slots', '/follow', '/channel', '/band', '/home', '/mode', '/clear',
                   '/verbose', '/monitor', '/pskreporter', '/power', '/report', '/back', '/stop', '/restart', '/quit',
                   '/chess'))
#: The rest that do, by what follows: an empty tuple is the command alone.
PARTLY = {'/auto': ((), ('off',)), '/beacon': (('off',), ('hop', 'status')), '/advertise': (('off',), ('status',)),
          '/all': (('status',), ('help',), ('off',), ('clear',)), '/bbs': (('answer', 'off'),), '/email': (('status',),),
          '/vmail': ((), ('pending',), ('parked',)), '/js8': ((), ('inbox',), ('auto', 'off'), ('heartbeat', 'off'))}
#: Typed actions, reads apart, that stay here.
ACTIONS = frozenset(('chat.cancel_wait', 'chat.close', 'chat.exit', 'buffer.clear', 'follow.set', 'band.set',
                     'broadcast.clear', 'broadcast.off', 'away.back', 'verbose.set', 'pskreporter.off',
                     'chess.command', 'report.command', 'vmail.dismiss'))


def refuses(line):
    """Whether a line the operator typed is one a quiet session does not take."""
    if not quiet.on() or not (words := line.split()) or words[0] in LOCAL:
        return False
    rest = tuple(words[1:])
    return rest not in PARTLY.get(words[0], ()) and not (words[0] == '/vmail' and len(rest) == 1 and rest[0].isdigit())


def refuses_action(kind, action=None):
    """The same for a typed action; without `action`, whether every one of its kind is refused."""
    if not quiet.on() or kind in ACTIONS or chat_state.ACTIONS[kind][1] is chat_state.Effect.R:
        return False
    return kind != 'auto.set' or action is not None and action.on
