# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Application dialects, independent of link carriage."""
from dataclasses import dataclass
import re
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
    name: str = 'vchat'
    protocol: str = 'vara'
    max_text_bytes: int = 1_000_000
    max_receive_bytes: int = 1_000_010
    max_vmail_characters: int = 500
    verified_services: frozenset = frozenset(('mail', 'email', 'files', 'bbs', 'directory', 'heard'))
    #: Unverified services an explicit operator command may use, on any dial; never advertised.
    operator_services: frozenset = frozenset()
    auto_qsy: bool = True
    #: Whether a peer's QSY invitation is followed; a profile that initiates QSY follows one too.
    follow_qsy: bool = True
    #: One QSY slot, for <QSYU>/<QSYD>.
    slot_hz: int = 750
    #: <QSYR> before the move, then the 10 s countdown, as the PACTOR edition does; VARA
    #: A VARA chat station answers <QSYR> once the inviter's <TL> reaches the new dial.
    accept_before_move: bool = False
    #: Seconds to the peer's arrival after a move before the link is given up.
    qsy_recovery_s: int = 90
    #: <S:...> letters as the operator reads them; empty keeps the VARA chat VMail/email/AI/BBS bits.
    service_names: tuple = ()
    #: Whether close, idle, level-change and cluster tags are glossed for the operator.
    tag_notes: bool = False
    #: What ends a typed line: a VARA chat newline; PACTOR chat text records end at their terminator.
    line_end: str = '\n'
    #: What closes each record inside its count; VARA chat records have none.
    terminator: str = ''
    #: Seconds a link may stay on the calling frequency; None leaves it there.
    calling_limit_s: int | None = None

    def frame(self, text):
        from .vchat import frame_message
        if len(text.encode('utf-8')) > self.max_text_bytes:
            raise ValueError('encoded text exceeds wire profile limit')
        return frame_message(text)

    def tag(self, name, value=None):
        from .vchat import emit_tag
        return emit_tag(name, value)

    def vmail(self, mail):
        return self.frame(mail.wire())

    def parser(self):
        from .vchat import MessageParser
        return MessageParser()

    def permits(self, channel, service, operator=False):
        from .chat_channels import PROFILES
        return (PROFILES.get(self.protocol) == self.name
                and (service in self.verified_services or operator and service in self.operator_services))


@dataclass(frozen=True)
class ArdopWireProfile(VaraWireProfile):
    name: str = 'achat'
    protocol: str = 'ardop'
    auto_qsy: bool = False
    follow_qsy: bool = True
    accept_before_move: bool = True
    qsy_recovery_s: int = 25
    verified_services: frozenset = frozenset()
    operator_services: frozenset = frozenset(('bbs',))

    def frame(self, text):
        return byte_counted(text, self.max_text_bytes)

    def parser(self):
        return TerminatedParser(b'~#')


@dataclass(frozen=True)
class PchatWireProfile(VaraWireProfile):
    """VARA chat records over a PACTOR link, each closed by a counted `~#`.

    Every complete connected record heard on 2026-12-03/04 ends in `~#` inside its
    byte count (`8 <QSYD>~#`, `5 <Q>~#`, `24 de N1ZZZ <S:VB>\\r\\n<AWQ>~#`), plain
    text included, and two PACTOR-3 fields sent in 8-bit ASCII mode carry it as
    literal bytes, so it is not a decoding artifact.
    """
    name: str = 'pchat'
    protocol: str = 'pactor'
    max_text_bytes: int = 4096
    max_receive_bytes: int = 65536
    verified_services: frozenset = frozenset()
    #: Directory and file requests may use CF; interactive BBS entry stays off CF.
    operator_services: frozenset = frozenset(('directory', 'files', 'bbs'))
    auto_qsy: bool = False
    follow_qsy: bool = True
    slot_hz: int = 2500
    accept_before_move: bool = True
    #: Local arrival wait after our retune completes, not a peer timer.
    qsy_recovery_s: int = 25
    #: V is VMail with attachments, not VMail as such.
    service_names: tuple = (('A', 'AI gateway'), ('E', 'email gateway'), ('B', 'BBS'),
                            ('C', 'cluster'), ('V', 'VMail with attachments'))
    tag_notes: bool = True
    line_end: str = ''
    terminator: str = '~#'
    #: SV1UY, 2026-10-04: a PACTOR link left on the calling frequency drops at 4 minutes.
    calling_limit_s: int | None = 240

    def frame(self, text):
        return byte_counted(text + self.terminator, self.max_text_bytes)

    def tag(self, name, value=None):
        if name in ('QSYD', 'QSYU') and value is None:
            return f'<{name}>'
        return super().tag(name, value)

    def parser(self):
        return TerminatedParser(self.terminator.encode())

    def vmail(self, mail):
        return self.frame(mail.wire())


def byte_counted(text, limit):
    # VARA chat counts UTF-16 units; non-ASCII over PACTOR and ARDOP is unobserved,
    # so their records keep the byte count TerminatedParser reads.
    content = text.encode('utf-8')
    if len(content) > limit:
        raise ValueError('encoded text exceeds wire profile limit')
    return str(len(content)).encode('ascii') + b' ' + content


class TerminatedParser:
    """Counted records, sent with a terminator, read whether or not it came.

    Stray line ends or terminators between records are skipped and a
    terminator inside or just past the count is removed; anything else that
    is not a count is rejected for the caller to show.
    """

    def __init__(self, terminator):
        self.terminator = terminator
        self.pending = bytearray()
        self._junk = re.compile(rb'(?:[\r\n ]|' + re.escape(terminator) + rb')*')

    def feed(self, chunk, *, final=False):
        self.pending.extend(chunk)
        records = []
        while True:
            del self.pending[:self._junk.match(self.pending).end()]
            header = re.match(rb'([0-9]{1,9}) ', self.pending)
            if header is None:
                if not records and (len(self.pending) > 9 or not self.pending.isdigit() and self.pending
                                    and not self.terminator.startswith(bytes(self.pending))):
                    raise ValueError('Invalid VARA chat message length')
                return records
            end = header.end() + int(header[1])
            if int(header[1]) > 1_000_000:
                raise ValueError('VARA chat message exceeds receive limit')
            if len(self.pending) < end:
                return records
            records.append(bytes(self.pending[header.end():end]).removesuffix(self.terminator))
            del self.pending[:end]
