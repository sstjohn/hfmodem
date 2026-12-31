# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CHAT record conventions and link limits."""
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
    name: str = 'vchat'
    protocol: str = 'vara'
    max_text_bytes: int = 1_000_000
    max_receive_bytes: int = 1_000_010
    max_vmail_characters: int = 500
    verified_services: frozenset = frozenset(('mail', 'email', 'files', 'bbs', 'directory', 'heard'))
    #: Unverified services an explicit operator command may use, on any dial; never advertised.
    #: With 'mail', 'directory' or 'files' here, a peer that asks for them is answered as on VARA.
    operator_services: frozenset = frozenset()
    auto_qsy: bool = True
    #: Whether a peer's QSY invitation is followed; a profile that initiates QSY follows one too.
    follow_qsy: bool = True
    #: One QSY slot, for <QSYU>/<QSYD>.
    slot_hz: int = 750
    #: <QSYR> before the move, then the 10 s countdown, on the wide plan.
    #: A CHAT station answers <QSYR> once the inviter's <TL> reaches the new dial.
    accept_before_move: bool = False
    #: Seconds to the peer's arrival after a move before the link is given up.
    qsy_recovery_s: int = 90
    #: <S:...> letters as the operator reads them; empty keeps the CHAT VMail/email/AI/BBS bits.
    service_names: tuple = ()
    #: Whether close, idle, level-change and cluster tags are glossed for the operator.
    tag_notes: bool = False
    #: The peer is a packet terminal: CR-ended lines both ways, and no chat grammar.
    terminal: bool = False
    #: The most a BBS page carries.
    board_page_bytes: int = 600
    #: Seconds a disconnect may take before the link is dropped here alone.
    close_s: int = 10
    #: What ends a typed line: a CHAT newline; CHAT over PACTOR text records end at their terminator.
    line_end: str = '\n'
    #: What closes each record inside its count; CHAT over VARA records have none.
    terminator: str = ''
    octets: bool = False
    direction_tags: bool = False
    width_spacing: bool = False
    cq_width: int | None = None
    #: Seconds a link may stay on the calling frequency; None leaves it there.
    calling_limit_s: int | None = None
    #: How much longer than usual this link's exchanges are given.
    pace: int = 1

    @property
    def takes_mail(self):
        return 'mail' in self.verified_services | self.operator_services

    def frame(self, text):
        from .vchat import frame_message
        return frame_message(text + self.terminator, octets=self.octets, limit=self.max_text_bytes)

    def tag(self, name, value=None):
        from .vchat import emit_tag
        return emit_tag(name, value, direction_tags=self.direction_tags)

    def vmail(self, mail):
        return self.frame(mail.wire())

    def parser(self):
        from .vchat import MessageParser
        return MessageParser(octets=self.octets)

    def peer(self, call, placed):
        """Who is at the other end where the mode itself says; None where only the contact shows it."""
        return None

    def permits(self, channel, service, operator=False):
        from .chat_channels import MODES
        return (self.protocol in MODES and MODES[self.protocol].profile == self.name
                and (service in self.verified_services or operator and service in self.operator_services))


@dataclass(frozen=True)
class ArdopWireProfile(VaraWireProfile):
    name: str = 'achat'
    octets: bool = True
    width_spacing: bool = True
    protocol: str = 'ardop'
    auto_qsy: bool = False
    follow_qsy: bool = True
    accept_before_move: bool = True
    qsy_recovery_s: int = 25
    verified_services: frozenset = frozenset()
    operator_services: frozenset = frozenset(('bbs', 'mail', 'directory', 'files'))

@dataclass(frozen=True)
class MercuryWireProfile(ArdopWireProfile):
    name: str = 'mchat'
    protocol: str = 'mercury'


@dataclass(frozen=True)
class Data2gWireProfile(ArdopWireProfile):
    name: str = 'dchat'
    protocol: str = 'data2g'


@dataclass(frozen=True)
class Js8WireProfile(VaraWireProfile):
    """Plain text both ways: a JS8 station types and reads lines, and knows no records or tags."""
    name: str = 'js8'
    board_page_bytes: int = 240
    pace: int = 8
    #: A move goes this far, clear of the JS8 and FT8 stations around the calling dial.
    slot_hz: int = 3000
    qsy_recovery_s: int = 600
    protocol: str = 'js8'
    auto_qsy: bool = False
    follow_qsy: bool = False
    verified_services: frozenset = frozenset()
    operator_services: frozenset = frozenset(('bbs',))

    def peer(self, call, placed):
        """Whoever is there types, and the modem cuts what they are sent to size."""
        from .peer import Peer
        return Peer(call, 'terminal', line=100_000)


@dataclass(frozen=True)
class PacketWireProfile(VaraWireProfile):
    """Packet, Robust or at 300 baud: people at packet terminals, and the boards and nodes they call."""
    name: str = 'rchat'
    protocol: str = 'rpr'
    auto_qsy: bool = False
    follow_qsy: bool = False
    verified_services: frozenset = frozenset()
    operator_services: frozenset = frozenset(('bbs',))
    terminal: bool = True
    #: Two frames, about 12 s at 200 bit/s.
    board_page_bytes: int = 240
    close_s: int = 45
    line_end: str = ''

    def peer(self, call, placed):
        """A caller types; the boards and nodes a call is placed to wait at a prompt."""
        from .peer import Peer
        return Peer(call, 'terminal' if placed else 'packet', 'utf-8', line=100_000)

    def tag(self, name, value=None):
        raise ValueError(f'a packet terminal reads no <{name}>')


@dataclass(frozen=True)
class HfPacketWireProfile(PacketWireProfile):
    name: str = 'hchat'
    protocol: str = 'packet'


@dataclass(frozen=True)
class SitorWireProfile(VaraWireProfile):
    """Plain text both ways, in lines a telex machine has room for."""
    name: str = 'tchat'
    protocol: str = 'sitor'
    auto_qsy: bool = False
    follow_qsy: bool = False
    verified_services: frozenset = frozenset()
    operator_services: frozenset = frozenset(('bbs',))
    #: About 40 s.
    board_page_bytes: int = 240
    pace: int = 3
    close_s: int = 60

    def peer(self, call, placed):
        from .peer import Peer
        return Peer(call, 'terminal' if placed else 'plain', line=69)


@dataclass(frozen=True)
class PchatWireProfile(VaraWireProfile):
    name: str = 'pchat'
    protocol: str = 'pactor'
    #: Room for the largest file or directory record.
    max_text_bytes: int = 65_600
    max_receive_bytes: int = 65_700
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
    octets: bool = True
    direction_tags: bool = True
    #: SV1UY, 2026-10-04: a PACTOR link left on the calling frequency drops at 4 minutes.
    calling_limit_s: int | None = 240
