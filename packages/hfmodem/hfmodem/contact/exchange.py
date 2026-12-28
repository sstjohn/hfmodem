# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Contact decisions are pure; advancing requires a completed approved over."""
from dataclasses import dataclass, replace
from .frame import Over


@dataclass
class Contact:
    own_call: str
    state: str = 'CQ'
    partner: str = ''
    heard: Over | None = None
    copied: Over | None = None      # what the partner's overs add up to, whatever else is heard
    report_sent: str = ''
    exchanged: bool = False
    edit_revision: int = 0

    def receive(self, over):
        if self.partner and over.de in self.partner:        # K5T is K5TMH with its end lost
            over = self.copied = self._with_copied(replace(over, de=over.de and self.partner))
        elif not self.partner:
            over = self._with_copied(over)
        self.heard = over
        if not self.partner:
            self.state = 'CONFIRM' if over.de else 'LISTEN'
        elif over.de and over.de != self.partner:
            self.state = 'CONFIRM'
        elif over.end == 'clear':
            self.state = 'CLOSE'
        elif over.free:
            self.state = 'FREE'
        else:
            self.state = 'CLOSE' if self.exchanged else 'EXCHANGE'
        return self.state

    def _with_copied(self, over):
        return replace(over, **{key: getattr(over, key) or getattr(self.copied, key)
                                for key in ('report', 'name', 'qth')}) if self.copied else over

    def missing(self):
        """The first part of the exchange still to be copied."""
        for key, said in (('de', 'call'), ('report', 'report'), ('name', 'name')):
            if not getattr(self.copied, key, '') and not (key == 'de' and self.partner):
                return said
        return 'location' if not self.copied.qth else ''

    def confirm(self, call):
        same = bool(self.partner) and self.partner in call
        if not same:
            self.report_sent, self.exchanged = '', False
        self.copied = self._with_copied(self.heard) if self.heard and same else self.heard
        self.partner = call
        self.state = 'EXCHANGE'
        self.edit_revision += 1

    def sent(self, kind):
        if kind == 'fill' and not self.partner:
            self.copied = self.heard            # its call was asked for, and the rest of the over stands
        if kind == 'cq':
            self.state = 'LISTEN'
        elif kind == 'exchange':
            self.exchanged = True
            self.state = 'LISTEN'
        elif kind == 'close':
            self.state = 'LOGGED'
        else:
            self.state = 'LISTEN'

    def reset(self):
        self.partner, self.heard, self.copied, self.report_sent = '', None, None, ''
        self.exchanged, self.state = False, 'CQ'
        self.edit_revision += 1
