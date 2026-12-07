# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Application dialects, independent of link carriage."""
from dataclasses import dataclass
from typing import Protocol


class WireProfile(Protocol):
    name: str
    protocol: str
    max_text_bytes: int
    max_receive_bytes: int
    max_vmail_characters: int

    def frame(self, text: str) -> bytes: ...
    def tag(self, name: str, value=None) -> str: ...
    def vmail(self, mail) -> bytes: ...
    def parser(self): ...


@dataclass(frozen=True)
class VaraWireProfile:
    name: str = 'varac'
    protocol: str = 'vara'
    max_text_bytes: int = 1_000_000
    max_receive_bytes: int = 1_000_010
    max_vmail_characters: int = 500
    verified_services: frozenset = frozenset(('mail', 'email', 'files', 'bbs', 'directory', 'heard'))

    def frame(self, text):
        from .varac import frame_message
        if len(text.encode('utf-8')) > self.max_text_bytes:
            raise ValueError('encoded text exceeds wire profile limit')
        return frame_message(text)

    def tag(self, name, value=None):
        from .varac import emit_tag
        return emit_tag(name, value)

    def vmail(self, mail):
        text = mail.wire()
        return self.frame(text[:-1]) + b'>'

    def parser(self):
        from .varac import MessageParser
        return MessageParser()

    def permits(self, channel, service):
        return (channel.protocol, channel.profile) == (self.protocol, self.name) and service in self.verified_services
