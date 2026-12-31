# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which contact endings went wrong, and the line that tells the operator what to do about one."""

REPORT_HINT = 'Not what you expected? `hfmodem report` packs this contact up for the developers.'

#: Endings either operator chose, or a protocol's own finish.
CLEAN = ('disconnect', 'close acknowledged', 'peer closed', 'host abort', 'partner replaced',
         'partner reset', 'stopped locally', 'operator',
         'link closed', 'listen o', 'listen reset')

#: What a recorded reason means to somebody who has never read a protocol.
PLAIN = (
    ('process exit', 'the program stopped during the contact'),
    ('peer silent', 'the other station went silent'),
    ('observed quiet', 'the other station went silent'),
    ('close silence', 'the other station went silent while signing off'),
    ('close deadline', 'signing off took too long'),
    ('close refused', 'the other station would not sign off'),
    ('close acknowledged', 'both stations signed off'),
    ('max retries', 'too many repeats without an answer'),
    ('retry budget', 'too many repeats without an answer'),
    ('recovery budget', 'too many repeats without an answer'),
    ('no decod', 'nothing readable came from the other station'),
    ('never read', 'the other station stopped reading us'),
    ('break-in unanswered', 'the other station did not hand over the channel'),
    ('capture closed', 'the program closed during the contact'),
    ('owner closed', 'the program closed during the contact'),
    ('interrupted', 'the contact was interrupted'),
    ('host abort', 'stopped from this end'),
    ('stopped locally', 'stopped from this end'),
    ('peer closed', 'the other station signed off'),
    ('disconnect', 'disconnected normally'),
    ('link closed', 'disconnected normally'),
    ('listen', 'stopped from this end'),
)


class CallAnswer(str):
    """A warning from a matching reply to our call before the link came up."""

    def report(self):
        print(f'  call answered: {self}', flush=True)


def mail_end(ended, *, complete=None):
    if isinstance(ended, CallAnswer):
        ended = 'no link'
    elif complete is not None:
        print('mail: exchange complete — closing' if complete else 'mail: exchange failed — ' + ended, flush=True)
    print(f'session ended: {ended}', flush=True)


def ended_badly(reason):
    reason = str(reason or '').lower()
    return not any(reason.startswith(clean) for clean in CLEAN)


def in_plain_words(reason):
    reason = str(reason or '')
    for phrase, plain in PLAIN:
        if phrase in reason.lower():
            return plain
    return reason.partition(' (')[0] or 'the program stopped during the contact'
