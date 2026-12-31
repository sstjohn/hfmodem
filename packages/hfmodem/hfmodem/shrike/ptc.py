# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SCS PTC-IIIusb emulation: the host interface Winlink already knows how to drive.

shrike presents itself to host software as an **SCS PTC-IIIusb, firmware 4.1 /
BIOS 2.90** on a serial port. That model is the obvious one to be: it is the
PACTOR-3-capable member of the PTC family that every Winlink client of the era
supports, its manual is public, and its hostmode is the one Pat's PACTOR driver
targets. The version string is the manual's own banner (Display 10.1.1) and is
what ``%V`` reports; see unknowns.HOST_IDENT for what we could not confirm.

There are two layers here and they are separate on purpose:

  * a **terminal-mode command interpreter** -- the ``cmd:`` prompt. Every client
    configures the modem here (MYCALL, PTCHN, tone/mode settings) and then sends
    ``JHOST4`` to hand over to
  * **CRC hostmode** (core.hostmode), where one reserved channel -- the PTCHN
    channel, default 4 -- *is* the PACTOR link. Connect, disconnect, data both
    ways and link state all ride that channel; channel 254 carries the status
    bytes and 255 is the extended poll.

Nothing in here knows how a waveform is made and nothing in ARQ knows about
serial ports: PtcHost implements :class:`shrike.arq.ArqIO` and hands the FSM's
PHY-bound calls to an injected peer -- :class:`onair.RadioTx` on a radio, and
:class:`SimPeer`, a stand-in station on an ideal channel, without one.

WHICH PROTOCOL a burst is rendered in is decided here and nowhere else. A link
opens in PACTOR-1 because a connect burst is PACTOR-1, and `upgrade` moves it to
the best of `UPGRADE_TARGETS` the peer has not contradicted -- or to the one the
peer asked for, when a grant arrives and `_take_grant` is armed to take it.
Neither the ARQ FSM above nor the peer below knows the answer: the FSM says what
it wants sent and the peer renders whatever it is handed.

Driven by a real client, not just by its own test: Pat 1.0.0 (whose PACTOR
driver is harenber/ptc-go) opened this on a pty, ran its whole init script,
switched to CRC hostmode, connected, exchanged a Winlink B2F handshake in both
directions and disconnected cleanly. See unknowns.HOST_* for what that run did
not touch.
"""
from __future__ import annotations

from hfmodem.core.recording import contact_established, inherit_boundaries


import math
import re
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Callable, Optional

from . import cipher as CIPHER, compress, host_cwid, p1rx, pactor1, placement, robust, spec, unproto
from hfmodem.core import hostmode
from hfmodem.core.identification import validate_call
from .arq import (CS_ACK, CS_BREAKIN, CS_NAK, CS_REQUEST, CS_SPEED_UP, ENTRY_GRANT_CYCLES,
                  IRS, ISS, LADDERS, P1_SPEED_LEVEL, P3_CS6_HOLD_REPEATS,
                  P3_CS6_REFUSED_PACKETS, REFUSED, UNKEYED,
                  SEQ_MOD, ArqIO, PactorArq, State, answers_call)
from .completion import Completion, then
from .p1arq import AckPhase, KeyedBlock, ReceiveSpeed, RejectedBlock, SendTurn, SpeedExchange
from .p4host import P4LateFrame
from .spec import Protocol

FIRMWARE = "4.1"
BIOS = "2.90"
# The start banner in the manual's layout (Display 10.1.1). Clients wait for the
# prompt after it, and Winlink Express identifies the modem by %V; the model and
# version lines are kept for anything that reads them, and the last names this
# program.
BANNER = (
    "\r\n****************************************\r\n"
    "*    SCS PTC-IIIusb Multimode Controller                 *\r\n"
    f"*    Firmware     Version V.{FIRMWARE}      Level 3         *\r\n"
    f"*    BIOS Version {BIOS}                               *\r\n"
    "*    hfmodem shrike PTC emulation                    *\r\n"
    "****************************************\r\n"
)
PROMPT = "\r\ncmd: "
WAIT_SECONDS = 10.0        # the %W WAIT state always times out [10.4.37]
TRX_CHANNEL = 253          # transparent channel to the transceiver port [10.7]
BUSY_HOLD_S = 3.5          # "it remains so for at least 3.5 seconds" [6.90]

# PACTOR-1 does not have a NAK codeword, and looking for one is what made every
# answer shrike sent equivalent.
#
# The protocol description settles it: "CS1..3 have the same function as their
# AMTOR counterparts; CS4 serves as the speed change control." In AMTOR/SITOR-A
# the receiving station acknowledges by ALTERNATING between two control signals --
# the acknowledgement is the TOGGLE, not the codeword. Repeating the previous one
# is how a retransmission is requested. A constant CS2, which is what shrike sent
# for a whole session, reads as "send that again", forever, which is exactly what
# a real gateway did in response to it.
#
# So the mapping from the FSM's logical intent is stateful, and lives with the
# link rather than in a lookup table.  (PACTOR-1 protocol description §3.)


# --------------------------------------------------------------------------- #
# Which protocols a link may be run in
# --------------------------------------------------------------------------- #

TRANSMITTABLE: frozenset[Protocol] = frozenset(
    {Protocol.PACTOR1, Protocol.PACTOR2, Protocol.PACTOR3})
"""Protocols shrike will key. Every other one is receive-only or absent.

`pactor2.data_burst` renders shaped marker and data as one phase walk. An
independent decoder reads our SL1-3 short and long fields. `p2rx.decode_bursts`
recovers 31 CRC-valid fields from 32 HB9AK SL3 bursts.

HB9AK carries alternating P2 control signals; AI4Y's answers to K4MCK carry
CS1 and bridge entry 6. `pactor2.control_signal` and `p2rx.control_signal_at`
implement their measured alphabet. A completed native P2 link with a stock peer
has not been recorded.

The link follows a peer into P2, or offers P2 behind a flag (`UPGRADE_TARGETS`,
`PtcHost.offer_pactor2`). Shaped SL4 short and long renders decode through
`p2rx` in both carrier arrangements. No off-air SL4 recording exists; no
independent decoder has positively decoded SL4; independent trials were silent
and inconclusive (CANNOT SAY). `arq.P2_LADDER` caps adaptation at SL3."""

UPGRADE_TARGETS: tuple[Protocol, ...] = (Protocol.PACTOR3,)
"""What a PACTOR-1 link may OFFER to upgrade into, uninvited, best first.

Best first because the choice is usually made by trying: `PtcHost.upgrade` takes
the head of this list that the link has not already been contradicted on, and a
peer answering in PACTOR-1 is the contradiction. With one entry that is "try
PACTOR-3 once, and stay in PACTOR-1 if the peer cannot follow"; with two it walks
the list.

Usually, because a commercial gateway will say so outright: `0x59A` in the answer
slot is the grant, and a station that has one does not have to guess which
protocol the peer can read. `PtcHost._take_grant` is that path, and it is taken
by default: the peer's grant is a bound on how far the link goes, and the only
honest answer to a bound the far end has just widened is to use it.

PACTOR-2 IS NOT IN THIS LIST AND IS TRANSMITTABLE. Following a peer into
PACTOR-2 answers a station that has already keyed the waveform. No
PACTOR-1-to-PACTOR-2 transition is recorded; the recorded PACTOR-1 upgrade
completions go directly to PACTOR-3. K4MCK's robust-call bridge instead spends
two slots in PACTOR-2 before entering PACTOR-3. So the
offer is `PtcHost.offer_pactor2`, default off, and it is appended AFTER
PACTOR-3 -- tried only once this link has been contradicted on PACTOR-3, never
in front of it.

Of 558 Winlink PACTOR channels, 473 offer PACTOR-3 and 85 more can be improved on
only with PACTOR-2 -- 83 of those offering PACTOR-2 and nothing else above
PACTOR-1. That is what the flag is for, and it is a third of the network."""


ANNOUNCE_6A9_CYCLES = 3
"""Consecutive `0x6A9` answers to our first packet before it is resent as
plain PACTOR-1.

Of the four values bits 4-5 can take, only `0x01` has ever been acknowledged;
`0x11` drew `0x6A9` fifteen cycles running with the counter frozen
(pactor-capability.md section 5). A callee capped at PACTOR-2 is predicted to
answer our `0x31` the same way, and every one of those cycles charges the retry
budget, so without this the link was torn down at cycle 9 where a PACTOR-1-only
caller, which never sets the bits, would have carried it."""


GRANT_ENTRY_SL = 1
"""The speed level the PACTOR-3 phase opens at when the peer GRANTED it.

Not `ArqConfig.entry_sl`, and the difference is what the grant buys. Level 1 is
the case-0 packet on tones 5 and 12 -- the two tones every speed level shares --
so it is the one packet a receiver that has been tracking a PACTOR-1 raster can
acquire, and that is what both references key: `p3rx.levels_present` scores the
first PACTOR-3 segment of `pos_pactor1_local.wav` and
of `PIII_Complete_1.wav` at level 1, channels 5 and 12 lit and the
PACTOR-1 FSK pair dark. Traffic retains that acquired level unless the peer
commands a change or `ArqConfig.traffic_sl` explicitly overrides it.

An UNINVITED upgrade still opens at `entry_sl`, because there is nobody known to
be listening for the entry packet and level 3 is the level an independent monitor
acquires cold."""


P1_STATUS_P2 = 0x10
P1_STATUS_P3 = 0x20
"""Status bits 4 and 5 of a caller's PACTOR-1 data packet, read as the called
station reads them. Both set (0x35 DL6MAA, 0x31 W4DNA) draws `0x59A`; bit 4
alone (0x11) draws `0x6A9`; neither draws an ordinary acknowledgement -- the
2x2 in docs/protocols/pactor/pactor-capability.md sec 5."""

ROBUST_GRANT = "P2 entry 6"
"""Grant PACTOR-3 to a robust caller with one leading IDLE, or as a
fallback for two. The caller's entry follows at the next counter."""

ROBUST_GRANT_P4 = "P2 entry 7"
"""Grant PACTOR-4 to a robust caller with at least two leading IDLEs.
The caller's robust shorts begin in the next slot."""

ROBUST_GRANT_ENTRY = {ROBUST_GRANT: 6, ROBUST_GRANT_P4: 7}

P1_GRANT_P4 = "P1 CS1"
"""A PACTOR-4 station's answer to an ordinary caller that asks for PACTOR-4
(0x21): CS1, in the shift of the cycle before instead of the alternate one. The
caller's robust shorts begin in the next slot."""

GRANTED = {pactor1.CS_59A: Protocol.PACTOR3, pactor1.CS_6A9: Protocol.PACTOR2,
           ROBUST_GRANT: Protocol.PACTOR3, P1_GRANT_P4: Protocol.PACTOR4}
"""The protocol each called-side grant word admits."""

P4_GRANT_BUDGET = 31
"""An initial request or acceptance and thirty repeats in silence."""

GRANT_BUDGET = ENTRY_GRANT_CYCLES + 1
"""P2 or P3 grants one PACTOR-1 phase may key before the called station acknowledges
in PACTOR-1 instead.

A grant acknowledges the packet it answers, but a caller that will not take it
reads it as nothing and repeats, so a grant held forever freezes the link --
the frozen counter every gateway on record shows a declining announcer. No
recording shows a stock station giving up, so the bound is our own caller's:
the first grant plus the `ENTRY_GRANT_CYCLES` repeats its entry campaign
spends before it returns to PACTOR-1 for the rest of the contact."""


P1_HISPEED_RETRIES = 4
"""Repeat requests at 200 Bd before a PACTOR-1 link drops itself back to 100.

`PACTOR_RETRY_HISPEED`, off hf-pactor's `hfkernel/fsk/pactor.c` -- the budget
every 200 Bd state there is entered with, against the 30 of `params.pactor.retry`
at 100 Bd. THE REFERENCE SPENDS IT AT THE IRS, whose exhaustion is answered with
the CS4 that orders the sender down; its ISS never gears itself down at all, and
on both links this figure was wanted for we were the ISS. CS4 is not ours to send
-- M.1798 sec 4 gives the sending station no gear command -- but the rate we key
is, so the same figure bounds the same fact from the other end.
docs/protocols/pactor/pactor1-timing.md sec 4 carries the split.

It bounds the one thing the ordinary retry budget cannot see: a peer that answers
every cycle, at zero bit errors, asking again for a packet it is not decoding."""

NOT_ALLOWED = 'encryption is required, but answer_cipher_modes is "none"'

# The peer's cycle counts exactly across a fade: K4MSU-80 12-23 22:43Z was heard again five
# cycles after its last answer, on the grid to a hundredth of a cycle, with the jump between.
P1_JUMP_MAX_GAP = 16
P1_JUMP_GRID_SLACK = .1
"""How far apart, in cycles, two PACTOR-1 reads may be and still judge a phase
jump, and how far off a whole cycle their spacing may sit. A read's time moves
tens of milliseconds with the search that found it; 0.1 cycle is 125 ms."""


# WA8DED link states as reported in field f of the L command [WA8DED guide].
LINK_DISCONNECTED, LINK_SETUP, LINK_DISCONNECT_REQ, LINK_INFO = 0, 1, 3, 4

# Terminal commands whose canonical spelling we know; the capitals are the
# minimum abbreviation the PTC accepts, exactly as the manual writes them.
_CANONICAL = [
    "MYcall", "PTChn", "MAXError", "REMote", "CHOBell", "TOnes", "MARk", "SPAce",
    "CWid", "CWSpeed", "CONType", "CONIntegrity", "Connect", "Disconnect", "DD",
    "MOde", "CLr", "DAte", "TIme",
    "STatus", "Listen", "MAXSum",
    "SERBaud", "TXdelay", "PDuplex", "PDTimer", "HCr", "ADdlf", "TERm", "BAud", "FSKAmpl",
    "PSKAmpl", "MYSelcall", "MYLevel", "MAXErr", "CHeck", "CMsg", "Quit",
    "RESTart", "VERsion", "JHOST", "PT", "PR", "PAC", "AES",
    "ESCchr", "BKchr", "CHOchr", "QRTChr", "ENTRYType",
    "LICENSE", "ARX", "BRightn", "LFignore", "TRX", "UMlauts", "CSDelay", "Unproto",
]
_ABBREV = {c.upper(): "".join(ch for ch in c if ch.isupper()) for c in _CANONICAL}
_ABBREV["MYAUX"] = "MYAUX"
_ABBREV["WITHDRAW"] = "WITHDRAW"

# This PACTOR endpoint has no AMTOR, remote command/mailbox or automatic text
# conversion. Below P3 the encoder already uses ASCII fallback for umlauts
# rather than the optional German code symbols. Advertise the actual disabled
# profiles instead of accepting ineffective enables.
_DISABLED_SETTINGS = ('ARX', 'CHOBELL', 'CMSG', 'REMOTE', 'LFIGNORE',
                      'ADDLF', 'HCR', 'UMLAUTS')


def _split_command(text: str) -> tuple[str, str]:
    """A hostmode command word and its argument.

    Hostmode commands are one letter, or `@X`/`%X`, and the argument follows
    with or without a space: BPQ32 sends `I<call>` and `%W0`, ptc-go sends
    `C <call>` and `L`.
    """
    head = 2 if text[:1] in "@%" or text[:2].upper() == "DD" else 1
    return text[:head].upper(), text[head:].strip()


@dataclass
class _Channel:
    """One hostmode channel's outbound queues."""
    link: list[str] = field(default_factory=list)      # code 3 events, oldest first
    rx: bytearray = field(default_factory=bytearray)   # code 7 payload
    echo: bytearray = field(default_factory=bytearray) # code 8 confirmed payload
    heard: bytearray = field(default_factory=bytearray) # listen-mode text, idle only

    def pending(self) -> bool:
        return bool(self.link or self.rx or self.echo or self.heard)

    def contact_output(self) -> bool:
        return bool(self.link or self.rx or self.echo)


class _TerminalEvent(str):
    """Link-history text whose host delivery must follow the contact's output."""


def stray_pactor1_word(host, ev) -> bool:
    """A PACTOR-1 control word read while the peer is sending us PACTOR-2.

    The sending station owes us packets and no control signal, and a PACTOR-2
    packet can hold a PACTOR-1 word's twelve bits: a changeover read out of an
    SL2 packet between two of our own stations took their link down. A peer that
    did go back shows it with a CRC-valid PACTOR-1 packet."""
    return (ev.kind == "cs" and ev.protocol == Protocol.PACTOR1
            and host.protocol == Protocol.PACTOR2 and host.arq.role == IRS
            and host.arq.state in (State.CONNECTED, State.DISCONNECTING))


class PtcHost(ArqIO):
    """A PTC-IIIusb on a wire: terminal menu, CRC hostmode, and a PACTOR link."""

    wait_until: Optional[float] = None
    """Deadline of the %W WAIT state [10.4.37], or None outside it.

    %W0's "1" answer promises the scanner that no call will be taken while it
    retunes, and the promise always lapses after ten seconds whether or not %W1
    releases it."""

    busy_until: Optional[float] = None
    """How long the channel goes on counting as busy after a decoded signal [6.90]."""

    _arq_type = PactorArq

    #: What `use_cipher` was given: the setting, the provider and the regulatory profile.
    _cipher_allowed = False
    _cipher_provider = None
    regulatory = ""

    def __init__(self, peer=None, mycall: str = "SCSPTC", ptchn: int = 4, *,
                 calendar_clock=time.monotonic, clock=None):
        self.peer = peer
        self._owner = None
        self._time = time if clock is None else SimpleNamespace(monotonic=clock)
        self._calendar_clock = calendar_clock
        self._calendar_at = datetime.now(timezone.utc)
        self._calendar_tick = calendar_clock()
        self.rf_scope = None
        self.settings: dict[str, str] = {"MYCALL": mycall.upper(), "PTCHN": str(ptchn), "AES": "0", "TERM": "0"}
        self.settings.update({name: '0' for name in _DISABLED_SETTINGS})
        self.settings.update(PDUPLEX='0', PDTIMER='12')  # stock defaults [6.68, 6.69]
        self.settings.update(TONES='4', MARK='1400', SPACE='1600', BRIGHTN='6',
                             CWID='0 0', TRX_SCAN='0', TRX_DUMP='0')
        self.settings.update(ESCCHR='27', BKCHR='25', CHOCHR='25', QRTCHR='4')
        if peer is None:
            self.settings['CWSPEED'] = '160'  # logical SCS default [6.29]
            self.settings['CSDELAY'] = '5'  # logical SCS default [6.24]
        elif callable(getattr(peer, 'get_host_control', None)):
            self.settings['CWSPEED'] = str(peer.get_host_control('CWSPEED'))
            try:
                self.settings['CSDELAY'] = str(peer.get_host_control('CSDELAY'))
            except ValueError:
                pass  # An older backend has no response-phase capability.
        # The announcement's callsign case. Both completions on tape send it
        # lowercase (`1dl6maa`, `1w4dna`); every arm of ours sent it upper.
        self.announce_lower = True
        # The announcement's leading digit: "maximal verfuegbare
        # Software-Levelnummer". 1 is what every caller on today's air sends.
        self.level_digit = 1
        # Function blocks (`compress.supervisor_block` text), one queued every
        # `supervisor_every` acknowledgements, each behind the announcement.
        self.supervisor_schedule: tuple[str, ...] = ()
        self.supervisor_every = 3
        # `--after-connect p1-robust`: the peer's ACK of our first P1 data
        # packet starts the P4 probe, as N9VC's caller keyed its robust shorts.
        self.p4_after_first_ack = False
        self.p1_robust_stall = 0
        self.p1_stalled = 0
        self._first_packet_requests = 0
        # ...or a CS1 whose shift phase
        # repeats the cycle before: a Trimode gateway that decoded our bit-5
        # packet 1 answers that way and waits for our P4 short (KY2D->N9VC).
        self.p1_stall_shorts = False
        self.p1_jump_accepted = False
        self._p1_last_sense: tuple[float, bool] | None = None
        self._p1_phase_jump = False
        self.hostmode = False
        self._attachment_started = False
        self.listening = False
        #: Reports the chat beacons and CQs in the text heard, for a station that is to.
        self.overheard = None
        self.unproto_mode, self.unproto_copies = '1', unproto.COPIES
        self.unproto_job: Optional[unproto.Job] = None
        #: Whether the next unproto job may key its wide lead; each job takes it and sets it back.
        self.unproto_robust = True
        self._unproto_input_at = 0.0
        self._listener = unproto.Collector(source='ptc')
        #: The baud of the P1 unproto listen last read text from.
        self.heard_baud = None
        self.autostatus = False
        self.arq = self._arq_type(self)
        self.settings["CONTYPE"] = str(self.arq.cfg.contype)
        self.settings["CONINTEGRITY"] = str(self.arq.cfg.conintegrity)
        # The call this station last answered: the caller's tone offset, and the
        # end of its frame, which the called side's cycle runs from.
        self.called_by: Optional[p1rx.Connect] = None
        self.called_at: Optional[float] = None
        # Which bit rate this PACTOR-1 link runs at, decided by the codeword the
        # called station answers with and NOT by us. CS1 means it read our 200 Bd
        # redundancy section cleanly and the link starts at 200; CS4 means it did
        # not and the link starts at 100. Answering a CS1 at 100 Bd transmits into
        # a receiver listening at 200, and the link is then deaf with nothing on
        # the air to break the deadlock. See docs/protocols/pactor/pactor1-timing.md.
        #
        # 100 until told otherwise: a link that never got an answer never got a
        # speed either, and 100 is the slower, safer default. Set before the
        # protocol below, which reads it for the field size.
        self.p1_baud = 100
        # The link starts in PACTOR-1 -- that is what a connect burst is -- and
        # stays there until it is upgraded. Setting it also sets the field size:
        # PACTOR-1's 100 Bd field is 8 bytes, 7 in a changeover packet where the
        # CS3 head takes the other one, and PACTOR-3's comes from the speed level.
        self._cipher_ceiling = 4            # the PACTOR level the cipher keeps this link to
        self.protocol = Protocol.PACTOR1
        # Upgrade targets this link has tried and been contradicted on. Per link,
        # not per station: a peer that cannot follow says so by answering in
        # PACTOR-1, and that says nothing about the next station we call.
        self._ruled_out: set[Protocol] = set()
        self._p1_tx = SendTurn()
        self._p1_header_inverted = False
        self._hispeed_tries = 0
        self.robust_bridge_active = False
        self.robust_entry_from_bridge = False
        self._robust_link_owed = False   # a forced entry's link, reported once answered
        self.robust_entry_exhausted = False
        self.pactor2_only = False
        self._p2_setup_acked = False
        self.p2_announcement_end: int | None = None
        # MYLevel-2 policy: P1 setup/fallback, experimental 0x6A9 -> P2,
        # and no P3 grants, unsolicited upgrades, or follows.
        self.p2_grant_6a9 = False
        """Read `0x6A9` after our `0x31` as the peer granting PACTOR-2.

        stock reference facts (12-12) §3 names `0x6A9` the P2 callee's accept, and W6IDS
        and KC0TPS answered our P2 SL1 entry after it with P2 CS3 and CS1
        (2026-12-07). The station's MYLevel 3 turns it on
        (`station_runtime._apply_level`); arms keep `--p2-6a9-grant`. On, the
        word caps this contact at PACTOR-2 and enters it as `pactor2_only` does,
        with that entry's bounded budget and fall back to PACTOR-1."""
        self._p2_ceiling_from_grant = False
        self.p2_callers = lambda call: False
        """Whether `call` is granted PACTOR-2 when it calls and asks for more (`untaken.UntakenP3`)."""
        self._announce_6a9 = 0
        self._announcement_withdrawn = False
        self._announcement_answered = False
        self.stay_in_pactor1 = False
        """Hold the link in PACTOR-1, whatever it could be upgraded to.

        Two reasons, and neither is a debug switch. 83 of 558 Winlink PACTOR
        channels are PACTOR-2 only, and every upgrade offered to one of those is
        four cycles spent transmitting a waveform nobody is reading. And an
        upgrade fires on the first acknowledged packet with traffic behind it --
        so a session run to find out whether the peer acknowledges at all
        changes protocol on exactly the cycle it is trying to observe. One
        variable at a time is the whole of the diagnosis.
        """
        self.stay_in_pactor3 = False
        """Take the upgrade at the first acknowledgement and hold the link there.

        The mirror of `stay_in_pactor1` and it exists for the second of that
        flag's two reasons: an upgrade that happens on its own, on whichever
        cycle the buffer happens to be non-empty, and is taken back by whichever
        of two rules the peer trips first, is not a variable an operator can hold
        still for a rig test. Under this the offer is taken with or without
        traffic behind it and neither rule can undo it, so what the session
        measures is what a gateway does with our PACTOR-3.

        A BREAK-IN IS STILL FOLLOWED. The peer seizing the channel says nothing
        about what it can decode -- there is no PACTOR-3 changeover packet to
        seize it with, so ours go out in PACTOR-1 too -- and a station that will
        not follow one holds a link nobody else is on. The upgrade is offered
        again on the next acknowledged packet, which under this flag is the next
        one there is.
        """
        self.no_p3_fallback = False
        """After entering P3, retain it through retries and teardown.

        Unlike stay_in_pactor3, this does not change when an upgrade is offered.
        Lower-protocol replies cannot acknowledge P3 traffic or force a return
        to P1. The driver's hold limit and ARQ teardown still end the contact.
        """
        self._p3_fallback_reported = False
        self._grant_at: float | None = None
        self.p3_changeover_answer = "auto"
        self.p3_qrt_confirm = False
        """Opt-in post-QRT marker experiment; wait for its separate ACK reply."""
        self.p3_changeover_p1_cs = False
        """Opt-in: answer a PACTOR-3 changeover packet with a PACTOR-1 codeword.

        The link stays at PACTOR-3 and so does the alternation -- only the
        renderer changes, and only for the CS1/CS2 that answers the changeover.
        Wider than that there is nothing to render: PACTOR-1 has four codewords,
        its CS4 is a speed-DOWN to 100 Bd where PACTOR-3's demands a speed-up,
        and it has no CS5 or CS6 at all, so a gear command keyed in PACTOR-1
        would say something other than what the FSM asked for."""
        self._p3_answering_changeover = False
        self.p3_changeover_grade = None
        self._p3_reply_phase = None
        self._rx_qrt = None
        self._p3_reply_long = None
        self.p1_act_on_grant = True
        """Take the peer's `0x59A` as the command to key PACTOR-3 that it is.

        ON, because a link goes as far as both ends can carry it. Two bounds set
        that distance and nothing else does: what this station can key, and what
        the peer will have. `0x59A` in the answer slot is the far end naming the
        second bound out loud -- it can read PACTOR-3 and it is asking for the
        entry packet -- so a station that decodes that word and stays in
        PACTOR-1 is declining a capability the peer just offered it, at a
        gateway that may serve nothing else (WS8EOC: "only accept Pactor levels
        above 2 - Disconnecting"). Refusing is the thing that needs saying out
        loud, so it is the flag; taking it is the posture, so it is the default.

        The first bound is `arq.ENTRY_RUNGS_GROUNDED` and the protocols missing
        from `TRANSMITTABLE`: what we cannot key reliably is written down where
        it is used rather than left to a docstring, and it is the only thing
        that stops us short of what the peer allowed.

        Off, the grant is named in the log and nothing else happens -- which is
        how every PACTOR-3 this station has ever transmitted went out uninvited,
        and what "the peer refuses our PACTOR-3" was measured against: peers
        with no reason to be listening for one. See `_take_grant`, and
        `p1_grant_only` for the other half of what the old opt-in flag meant.
        """
        self.offer_pactor2 = False
        """Offer PACTOR-2 uninvited, once PACTOR-3 is ruled out for this link.

        OFF, and the reason is a null in the corpus rather than a doubt about the
        waveform. Our PACTOR-2 packets are read from outside at three speed
        levels; HB9AK and AI4Y carry PACTOR-2 control signals, and no recording
        holds a PACTOR-1 link transitioning into PACTOR-2. The recorded
        PACTOR-1 upgrades go directly to PACTOR-3; K4MCK's robust-call bridge
        spends two slots in PACTOR-2 before PACTOR-3. No recording establishes
        what a station expects when offered P2. An operator enables the offer
        for a trial; a session does not enable it on its own.

        What FOLLOWING a peer into PACTOR-2 costs is a different question and it
        is answered the other way (`_follow_peer`, default on): there the peer
        has already keyed the waveform, so the ladder is one it named itself.

        On, `UPGRADE_TARGETS` gains PACTOR-2 behind PACTOR-3 and nothing else
        changes -- the rung is tried only where PACTOR-3 has been ruled out for
        this link, which is a peer that answered our PACTOR-3 in PACTOR-1. What
        it keys is `arq.P2_LADDER.entry_sl`: a speed-level-1 short packet,
        DBPSK on both carriers, with the nine-pulse frame marker in front of it
        naming its own level and length.
        """
        self.grant_pactor2 = False
        """As the called station, answer a PACTOR-2 announcement with `0x6A9`.

        OFF: a stock gateway sends that word to a bit-4-only announcement, but
        no recording holds the PACTOR-2 entry a caller keys after it. See
        `_read_announcement`; `0x59A` for PACTOR-3 needs no flag.
        """
        self.p1_grant_only = False
        """Refuse the UNINVITED upgrade, so a grant is the only door into PACTOR-3.

        Not a posture -- an experiment control. An arm that asks what a gateway
        does with an INVITED PACTOR-3 has to be the only thing that can put one
        on the air, and an uninvited upgrade off the next acknowledged packet is
        a second variable which arrives first. `stay_in_pactor1` cannot do this:
        it declines the grant along with everything else, and it is also a
        promise the channel sense reads as 1200-1800 Hz (`core.occupied`), which
        no grant may break. So the two contradict each other, `_take_grant`
        declines under `stay_in_pactor1`, and the parser refuses the pair.
        """
        # Once per link, and armed for `upgrade` to spend on the next
        # acknowledgement -- which is the one the grant itself carries. Armed
        # with the words `upgrade` names the door by.
        self._grant_taken = False
        self._entry_grant = None
        self._grant_pending = False
        # The called station's half: the word replacing our next PACTOR-1
        # acknowledgement, and how many this PACTOR-1 phase has keyed.
        self._grant_word = None
        self._grants_keyed = 0
        self._grant_counter = 0
        self._grant_keyed = False
        # A Robust Call we answered and whose opening has not been read yet: our
        # controls are the FSK answer word. The robust caller's first line carries
        # no level digit (`kj5xf`, K4MCK's), so `_take_caller` keeps it whole.
        self.robust_answering = False
        self._caller_digit = True
        # Set by a driver that runs the called side of the robust bridge
        # (`onair._answer_robust_call`); without one a robust call is not answered.
        self.robust_callee = False
        # ...and one that runs the called side of the PACTOR-4 opening.
        self.p4_callee = False
        # An UNINVITED PACTOR-3 phase is open and nothing has come back from it.
        # The granted half of the same state is `arq.entry_pending`, which stays
        # off this door: that flag holds the buffer back and routes the render
        # through `send_entry_packet`, and an uninvited upgrade keys its traffic
        # instead -- 5aa3f1bc, because the peer's first look at a waveform it
        # must acquire cold should be a full field rather than fill. The packet
        # asks the same question either way, so `_entry_answered` takes either.
        self._uninvited_entry = False
        self._burst_at = None
        self._burst_sample = None
        self.log_lines: list[str] = []

        # The station-side application this link's payload belongs to, when the
        # station is its own client rather than serving one — winlink's
        # MailClient is the shape: `link_up()` on connect, `on_link_data(blob)`
        # per delivery, `done` when its exchange is over. With an app attached,
        # delivered payload goes to it instead of the hostmode channel buffer:
        # a link has one reader, and a station speaking its own mail has no
        # hostmode client polling the channel.
        self.app = None
        self.app_breakin_allowed = True  # app_turns' greeting gate, for the ARQ
        self.p3_mail_active = False
        # Hostmode bytes are opaque: an external mail client has no attached
        # application/session for ARQ to inspect. Keep the byte-retention policy
        # armed for this contact even if the host leaves hostmode afterwards.
        self.p3_host_data_active = False
        self._p4_sf8_admit = None
        self._modem = hostmode.Modem(self._dispatch)
        self._wait_reply_key = None
        self._line = bytearray()
        self._terminal_discard = False
        self._terminal_converse = self._terminal_command = False
        self._terminal_pending = bytearray()
        self.terminal_retired = deque(maxlen=16)
        self._channels: dict[int, _Channel] = {}
        self._txbuf = 0            # bytes accepted from the host, not yet acked
        self._cipher_up = False             # the link's calls are known
        self._cipher_clear = False          # settled as a link in the clear
        self._cipher_stuck = False          # a packet was withheld
        self._cipher_ended = False          # its failure has been told
        self._cipher_text = False           # the peer sent text before the mode was known
        self._cipher_aired = b""            # what this station has sent before it is known
        self._setup_bytes = b""    # the PACTOR-1 announcement, while it is owed
        # PAYLOAD, EACH WAY, AND ONLY PAYLOAD. Both move on an acknowledgement
        # that carried a field: idle fill decodes to nothing and never reaches
        # `deliver`, and an empty packet's ack leaves `_txbuf` where it was. So a
        # pair that has not changed across a cycle is a link on which nothing was
        # said, whatever went out over it -- which is what `onair._HoldBudget`
        # asks them, and why a codeword cannot answer for them.
        self.phase_power = None
        """The arm's RF-power plan (`onair._PhasePower`), or None for nobody's.

        A PACTOR-1 packet and a PACTOR-3 entry cannot be put on the air at two
        powers from the audio side of a rig whose ALC reads their crest factors
        differently, so an arm that wants them at two powers hands this layer
        something that writes the rig's own level -- and this layer is where it
        belongs, because the transitions are the link's rather than the
        session loop's. Three of them call in (`_phase_power`); nothing else
        does, and with none of it here the rig is never written to at all.
        """
        self.sent_total = 0
        self.wire_sent_total = 0
        self.host_output_limit = 65536
        self.host_output_timeout = 30.0
        self.host_output_deadline = None
        self.host_output_failure = None
        self._host_output_abort_pending = False
        self._field_truncated = False
        self._sent_base = 0
        self.rcvd_total = 0
        self._laststatus: Optional[bytes] = None
        self._link_up = False
        self._irs_ticks = 0        # base ticks since this end last became the IRS
        self._p2_peer_sl = 1       # the level of the peer's PACTOR-2 traffic
        self._caller_line: Optional[bytearray] = None
        self._disconnect_asked = False
        self.capture_failure = None
        self._bridge_grant_p3 = self._robust_grant_p4 = False
        self._ended_contact = -1
        # Per-channel MYCALL [10.4.5]; channel 0's is the one a channel falls
        # back to when its link ends. BPQ32's SCS driver sets one per stream.
        self._callsigns: dict[int, str] = {}
        if peer is not None:
            peer.attach(self)

    def enable_owner(self, *, limit=64, defer_connect=False):
        """Opt into same-thread controls at PACTOR operation boundaries."""
        if self._owner is not None:
            raise ValueError('PTC contact owner is already configured')
        if self.arq.state not in (State.DISCONNECTED, State.LISTENING) or not self.contact_ready():
            raise ValueError('PTC owner requires an idle channel with retired output')
        if defer_connect and not callable(getattr(self.peer, 'connect_burst', None)):
            raise ValueError('PTC deferred connect requires a transmit producer')
        from .owner import PtcOwner
        self._owner = PtcOwner(self, limit=limit, defer_connect=defer_connect)
        self.rf_scope = self._owner.operation
        return self._owner

    def reopen_owner(self):
        """Start a fresh serial attachment after the previous owner fully retired.

        Controller settings and unconfirmed history survive a serial reopen;
        parser/output/CRC state was disposed by attachment_lost. The station
        must retire its old producer/capture before opening the new endpoint.
        """
        previous = self._owner
        if previous is None:
            raise ValueError('PTC attachment has no owner to reopen')
        previous.check(retired_ok=True)
        if (not previous.retired or not previous._retirement_done
                or previous.in_operation or previous._draining or previous.contact_active
                or self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                or not self.contact_ready()):
            raise ValueError('previous PTC attachment has not fully retired')
        port = getattr(self.peer, 'live', None)
        if port is not None and getattr(port, 'closed', False) is not True:
            raise ValueError('previous PTC capture port has not retired')
        from .owner import PtcOwner
        owner = PtcOwner(self, limit=previous.limit, defer_connect=previous.defer_connect)
        self._owner, self.rf_scope = owner, owner.operation
        return owner

    def _check_owner(self):
        if self._owner is not None:
            self._owner.check()

    def _request_host(self, name, *args, **kwargs):
        if self.unproto_job is not None:
            if name == 'connect':
                raise ValueError('UNPROTO TRANSMISSION ACTIVE')
            if name in ('disconnect', 'abort'):
                self._end_unproto(abort=name == 'abort')
                return None
        if self._owner is not None:
            return self._owner.request(name, *args, **kwargs)
        return getattr(self.arq, 'on_host_' + name)(*args, **kwargs)

    def _host_control(self, ch, name):
        try:
            self._request_host(name)
        except ValueError as exc:
            return hostmode.reply_text(ch, hostmode.FAIL, str(exc))
        return hostmode.reply(ch, hostmode.OK)

    # -- which protocol this link is in -----------------------------------
    @property
    def protocol(self) -> Protocol:
        """The PACTOR level this link's packets and control signals are in.

        The one place the answer lives, because three things have to agree on it:
        which renderer a burst goes to, which
        demodulators the receiver runs, and how many bytes a packet's field holds.
        A PACTOR-3 field size on a PACTOR-1 link would chop a callsign
        announcement short.
        """
        return self._protocol

    @protocol.setter
    def protocol(self, p: Protocol) -> None:
        if not self.allows_protocol(p):
            raise ValueError("protocol exceeds the host MYLevel ceiling")
        self._protocol = p
        if p in LADDERS:
            self.arq.ladder = LADDERS[p]
        if p is Protocol.PACTOR1:
            self._p1_field(self.p1_baud)
        else:
            self._p1_tx.speed = SpeedExchange.READY
            self.arq.p1_receive.speed = ReceiveSpeed()
            self._hispeed_tries = 0
            # A ladder's field size is the speed level's, so the override comes
            # off rather than being set to something.
            self.arq.payload_bytes_override = None
            self.arq.breakin_bytes_override = None

    def _phase_power(self, protocol: Protocol, why: str) -> None:
        """Tell the arm's power plan which protocol the link is in now.

        THREE TRANSITIONS AND NOT THE SETTER, which is the seam it looks like it
        should be. `protocol` is assigned from `__init__`, from `_end_link`'s
        reset and from `upgrade` -- and `upgrade` runs on the acknowledgement
        path, which chains straight into `arq._start_next_packet` and keys in
        the same cycle. A CAT write there would be a write in the pre-key
        window, which is the one place this must never be. So the calls are made
        where the transition is READ instead: `_take_grant`, a cycle's
        turnaround in front of the entry packet, and the two places a link comes
        back to PACTOR-1 with nothing keyed behind them.
        """
        if self.phase_power is not None:
            self.phase_power.select(protocol, why)

    @property
    def uninvited_entry(self) -> bool:
        return self._uninvited_entry

    @property
    def breakin_due(self) -> bool:
        """Whether this cycle's tick may key a changeover packet.

        Asked BEFORE the listen window, because the changeover is the one burst
        placed against the peer's transmission rather than on our own boundary
        (`onair.RadioTx._breakin_key`) and the window in front of it has to close
        early enough to reach that instant. What licenses the packet is decided
        inside that same window -- the CS3 is only sent behind a packet that
        decoded -- so the answer here is the FSM's standing intent rather than
        its arming, and it errs towards a window that closes early instead of a
        key that cannot be made. A cycle that then keys a control signal keys it
        on the boundary, unmoved.

        BOTH PROTOCOLS, and the PACTOR-3 half is the same measurement as the
        PACTOR-1 one. The reference peer's CS3 answering DL6MAA's 82-symbol
        entry lands at +891.2 ms from that packet's phase reference -- 71.2 ms
        after its audio ends, the lead `onair.BREAKIN_LEAD_S` carries -- so the
        instant is a property of the turnaround rather than of the waveform. It
        was gated on PACTOR-1 only while the PACTOR-3 changeover packet did not
        exist to place; `placement.CHANGEOVER` is read off both directions of a
        real session now, and `breakin_now` says so.
        """
        return self.arq.taking_link

    def upgrade(self, payload_waiting: bool) -> bool:
        """Leave PACTOR-1 for the best protocol not already ruled out. [arq.ArqIO]

        THE TARGET IS A CHOICE, not a constant, and unless the peer names it it has
        to be discovered rather than looked up. PACTOR's connect answer is one bit
        and it is a rate, and there is no codeword or state meaning "I cannot" --
        so absent a grant the only way to learn what a peer can do is to transmit
        something and see what comes back. `UPGRADE_TARGETS` is the order to try
        them in, `_ruled_out` is what this link has already been contradicted on,
        and the contradicting is done by `_follow_peer` when the peer answers in
        PACTOR-1 and by `fall_back` when it stops answering at all.

        A GRANT IS THE OTHER DOOR. `_take_grant` arms `_grant_pending` on the
        peer's `0x59A`, which arrives as an acknowledgement, so the offer below
        is taken on that acknowledgement whether or not there is traffic behind
        it -- the peer asked for the waveform, and the slot it asked for it in is
        the next one. It opens at `GRANT_ENTRY_SL` rather than `entry_sl`, and
        under `p1_grant_only` it is the ONLY door: the offer below is refused
        so the arm has one variable and does not need `stay_in_pactor1`, which
        would decline the grant along with everything else.

        AND AN EMPTY BUFFER DOES NOT DECLINE IT. The payload guard below belongs
        to the uninvited offer: it asks whether the upgrade is worth a cycle of
        the peer's acquisition, and a grant has already answered that -- the peer
        spent its own answer slot asking for the waveform. A granted link with
        nothing to carry keys an IDLE packet and waits, and the IRS takes the
        channel off it with the CS3 the reference peer answers an entry packet
        with (pactor3.md, "the answer is a break-in, and a break-in is an
        answer"), which is how a caller waiting on a greeting gets one. It is
        the ordinary case: `arq.PactorArq.on_rx_grant` carries nothing out of the
        PACTOR-1 phase, so a granted link keys idle packets until the host
        writes, which is what the reference caller does after its own entry.

        The FSM decides WHEN, on every acknowledgement of a data packet
        (`arq.PactorArq._on_ack`), so a link that has fallen back gets another
        offer as soon as PACTOR-1 has again proved it carries data. This is a
        no-op unless the link is in PACTOR-1 with a target left to try, and it
        answers TRUE only when it actually moved the link -- the FSM arms its
        silence timer on that, because an unanswered change has to be undone.

        NOT ONTO AN EMPTY BUFFER. `payload_waiting` is what the FSM has left to
        send at the moment of the offer, and an upgrade taken without it hands
        the peer an IDLE PACKET as its first PACTOR-3 frame -- 59 bytes of fill
        to acquire a new waveform on, carrying nothing either end can use. The
        upgrade is worth a cycle of the peer's acquisition only when there is
        traffic behind it to be carried at four times the rate, so it waits for
        the traffic; a link that never has any is a link PACTOR-1 was already
        fast enough for. `stay_in_pactor3` is the one thing that overrides it,
        because a rig test wants the waveform on the air whether or not there is
        traffic to put under it.
        """
        # A grant armed before an operator stop must not be consumed by the
        # final ACK. Discard only the offer, never terminal intent or its timer.
        if self.arq.terminal_pending:
            self._grant_pending = False
            return False
        # `_on_ack` is the one caller, so this is the acknowledgement half of
        # the entry packet's answer. `on_rx_event` carries the other half.
        self._entry_answered()
        if self.protocol is not Protocol.PACTOR1 or self.stay_in_pactor1:
            return False
        granted, self._grant_pending = self._grant_pending, False
        if not granted:
            if self.pactor2_only:
                # An ordinary ACK accepts the setup in P1. Let a P1-only
                # peer get its turn rather than waiting forever for 0x6A9.
                self._p2_setup_acked = True
            if self.p1_grant_only or self.pactor2_only:
                return False
            if not payload_waiting and not self.stay_in_pactor3:
                return False
        for target in self._upgrade_targets():
            if target not in self._ruled_out:
                self.protocol = target
                self.arq.speed_level = GRANT_ENTRY_SL if granted \
                    else self.arq.entry_level
                self.arq.entry_pending = granted and target is Protocol.PACTOR3
                self._uninvited_entry = not granted \
                    and target is Protocol.PACTOR3
                why = granted or "uninvited"
                self.log(f"link upgraded to {target} at "
                         f"SL{self.arq.speed_level} {why}")
                if target is Protocol.PACTOR3:
                    self._announce_p3_speed_policy()
                return True
        return False

    def _announce_p3_speed_policy(self) -> None:
        policy = self.arq.cfg.p3_speed_policy
        rules = ("CS4 climbs only on a queue above the field and always "
                 "acknowledges, MAXTry 1, as ISS a repeated CS6 is held "
                 f"{P3_CS6_HOLD_REPEATS} times"
                 if policy == "stock" else
                 f"CS4 climbs, MAXTry {self.arq.cfg.p3_max_try}, "
                 "as ISS a repeated CS6 is held without bound")
        self.log(f"P3 speed policy {policy}: {rules}; as IRS a refused CS6 "
                 f"is not asked again for {P3_CS6_REFUSED_PACKETS} packets")

    def _upgrade_targets(self) -> tuple[Protocol, ...]:
        """`UPGRADE_TARGETS`, with the PACTOR-2 rung appended where it is armed.

        AFTER, never before: PACTOR-3 is contradicted by a peer answering in
        PACTOR-1, and that contradiction is what makes the second rung worth
        keying at all. `offer_pactor2` is where the null this stands on is
        written down."""
        targets = ((Protocol.PACTOR2,) if self.pactor2_only else
                   UPGRADE_TARGETS + ((Protocol.PACTOR2,) if self.offer_pactor2 else ()))
        return tuple(p for p in targets if self.allows_protocol(p))

    def allows_protocol(self, protocol: Protocol | str) -> bool:
        # Local offers honor MYLevel. Only a confirmed grant continuing our
        # active robust bridge can establish the per-contact P3 exception, and
        # only the caller's entry behind our entry 7 the P4 one. A payload
        # cipher's own ceiling has no exception.
        if int(protocol[-1]) > self._cipher_ceiling:
            return False
        return (int(protocol[-1]) <= int(self.settings.get("MYLEVEL", "4"))
                or protocol == Protocol.PACTOR3 and self._bridge_grant_p3
                or protocol == Protocol.PACTOR4 and self._robust_grant_p4)

    def p1_announcement_bits(self, requested: int) -> int:
        """Intersect native announcement experiments with the host ceiling.

        An explicit level-1 ceiling announces no upgrade. The experimental P2
        entry has its own one-bit announcement; do not turn an ordinary P3
        announcement into a P2 offer unless that entry path is actually armed.
        Arms without a host ceiling retain their existing wire experiment.
        A withdrawn announcement (`_withdraw_announcement`) announces nothing.

        Nor does a called station: the announcement is the caller's, and the
        called one answers it. Stock stations, PACTOR-4 ones among them, send
        their PACTOR-1 data with both bits clear.
        """
        if self.arq.answering or self._announcement_withdrawn:
            return 0
        if self.arq.terminal_pending:
            # New text needs an ordinary ACK. Repeats keep the status and
            # CRC of the keyed block so the receiver can combine copies.
            packet = self.arq._inflight
            return packet.p1_keyed.announcement if packet and packet.p1_keyed else 0
        if 'MYLEVEL' not in self.settings:
            return requested
        if not self.allows_protocol(Protocol.PACTOR2):
            return 0
        if self.pactor2_only:
            return requested & 1
        if not self.allows_protocol(Protocol.PACTOR3):
            return 0
        return requested

    def _announcing(self) -> bool:
        """The caller's first packet is still unanswered: nothing acknowledged
        or granted on this contact. Silence never withdraws it -- that is the
        `0x21` cell, which we never send, and a late `0x59A` can still land in
        those cycles (WS8EOC, 2026-09-11)."""
        return (self.protocol is Protocol.PACTOR1 and self.arq.role == ISS
                and not self.arq.answering and self.arq.state == State.CONNECTED
                and not self.arq.acked and not self._announcement_answered)

    def _note_announcement_refused(self, ev) -> None:
        if ev.kind != 'unassigned' or ev.spare != pactor1.CS_6A9:
            self._announce_6a9 = 0
            return
        if self._announcement_withdrawn or not self._announcing():
            return
        self._announce_6a9 += 1
        if self._announce_6a9 >= ANNOUNCE_6A9_CYCLES:
            # A peer that can read PACTOR-3 grants it with 0x59A; this one did
            # not, so no uninvited PACTOR-3 follows the plain resend either.
            self._ruled_out.add(Protocol.PACTOR3)
            self._withdraw_announcement(f"{self._announce_6a9} x 0x6A9 with the counter frozen")

    def _withdraw_announcement(self, why: str) -> None:
        """Clear status bits 4-5 for the rest of the contact. `0x01` is the one
        announcement ever acknowledged, so the link carries on in PACTOR-1."""
        self._announcement_withdrawn = True
        self.log(f"announcement withdrawn ({why}): the repeat goes out as plain "
                 "PACTOR-1 (0x01 at counter 1) and the link stays in PACTOR-1")

    def _entry_answered(self, *, keep_speed: bool = False) -> None:
        """Finish entry, retaining its speed unless explicitly overridden.

        A CS4 answer finishes entry before ARQ applies the command. In that
        case `keep_speed` bypasses the experimental traffic preset, so the
        increase is relative to the entry actually sent. Completing entry
        later, from `upgrade` during the ACK, used to overwrite that increase.

        The entry packet asks one question -- can you acquire this waveform? --
        and until something comes back the link holds `GRANT_ENTRY_SL`, which is
        the level a station tracking a PACTOR-1 raster can find rather than a
        level to carry traffic at: five bytes a cycle.

        BOTH DOORS ASK IT. This was gated on `arq.entry_pending` alone, which
        `upgrade` sets only on a grant, so the milestone -- and the `entry read`
        column the console scores off its line -- could not fire on an uninvited
        upgrade at all. All 27 uninvited entries on record scored zero there by
        construction. `_uninvited_entry` is the other door's half of the same
        state, and it is a second flag rather than a widening of the first
        because `entry_pending` also decides what gets RENDERED: the uninvited
        door opens at `ArqConfig.entry_sl` with the traffic in the field, and
        what comes back answers it just as much.

        AND THE ANSWER IS NOT ALWAYS AN ACKNOWLEDGEMENT. In both reference
        recordings the one speed-level-1 packet on the air is answered CS3
        BREAK-IN, in the turnaround the acknowledgement would have come back in
        -- the IRS reads the entry packet, and what it has to say is its own
        greeting rather than a codeword. A break-in settles the packet in flight
        through `arq.PactorArq._yield_link`, which never reaches `_on_ack`, so a
        spend that lived only on the acknowledgement path was never made against
        the answer the recordings actually carry, and the link held speed level 1
        for the whole of its PACTOR-3 phase.

        IT IS NOT ALWAYS A BREAK-IN EITHER, and that is a property of the
        receiver rather than of the protocol. The break-in's twenty-symbol head
        has to be aimed at; the data packet a cycle behind it is a whole cycle
        wide and comes out of the blind pass. `rxfront.decode_events` over
        `PIII_Complete_1` finds the second and not the first. So any PACTOR-3
        packet the peer sends while the entry packet stands spends this, and
        `arq.PactorArq.on_rx_packet` yields the link on the same frame.
        """
        if self.protocol is Protocol.PACTOR1 \
                or not (self.arq.entry_pending or self._uninvited_entry):
            return
        self._uninvited_entry = False
        self.arq.note_entry_window_truncated(False)
        self.arq.entry_pending = False
        self._entry_grant = None
        if self.protocol is Protocol.PACTOR3:
            self.arq.confirm_p3_entry()
        if not keep_speed:
            self.arq.speed_level = self.arq.traffic_level
        suffix = " (peer speed command follows)" if keep_speed else ""
        self.log(f"the peer answered the entry packet -> SL{self.arq.speed_level}{suffix}")
        if self._robust_link_owed:
            self._robust_link_owed = False
            self.arq.announce_link()
            self._admit_typeahead()

    def fall_back(self, why: str, *, rule_out: bool = True) -> bool | None:
        """The upgrade window ran out: go back to what was carrying data.
        [arq.ArqIO, after `arq.UPGRADE_SILENCE_CYCLES` cycles]

        `_follow_peer` handles the peer that CONTRADICTS the upgrade, which it
        may do only once the upgrade has been answered at all. This is every
        other case: a station that could not follow keeps answering in a protocol
        our own upgraded receiver has largely stopped listening for, so what
        reaches this layer is nothing at all -- and a PACTOR-1 frame that does
        reach it inside the window is held back by `_stale_pactor1`, so the count
        runs either way.

        `why` IS THE CALLER'S FINDING AND IS NOT RESTATED. This end used to
        write its own verdict here -- `the peer never took the entry packet` --
        on top of whatever `_on_nak`'s window had concluded, and it names the
        far end in every one of the three states the receiver can be in. On
        2026-08-26 it printed while WS8EOC was sending the PACTOR-3 grant at zero
        bit errors, and went on doing so for twenty-one more cycles; that
        sentence is what a whole investigation then read as a refusal. Absence is
        evidence on this link in a way it is almost nowhere else -- the IRS owes
        the ISS a control signal every cycle -- but it is only evidence about the
        peer once our own carrier and our own readers are out of the way, and
        `arq._upgrade_window_ended` is what says which of those it was.

        `rule_out` IS WHETHER THE FINDING IS ABOUT THE STATION OR ABOUT THE
        CHANNEL. Silence across the upgrade window is a verdict on what the peer
        can decode and the target is closed for the link. A repeat train
        (`arq.UNREAD_RUNG_REPEATS`) is not: the peer is answering every cycle,
        and what the count measures is that our field is not arriving. So that
        caller declines the verdict, the target stays open, and the link can
        climb again on the next grant.
        """
        if self.protocol is not Protocol.PACTOR1:
            return self._fall_back_to_pactor1(why, rule_out=rule_out)

    def fail_down_entry(self) -> bool | None:
        """Return a robust bridge's unread entry to its PACTOR-2 waveform.

        An entry on a PACTOR-1 grant stays: a peer that has sent `0x59A` reads
        PACTOR-3 only, and one in six takes the fourth copy or a later one."""
        if (self.arq._p3_entry_confirmed or self.no_p3_fallback or self.stay_in_pactor3
                or not self.robust_entry_from_bridge):
            return False
        # Its first actual ACK still owes the host link event; no grant
        # delivered user bytes.
        self.protocol = Protocol.PACTOR2
        self.arq.entry_pending = False
        self._uninvited_entry = True
        self.robust_entry_from_bridge = False
        self._entry_grant = None
        self._phase_power(Protocol.PACTOR2, 'entry fail-down')
        self.arq.requeue_inflight()
        self.log("P3 entry FAILDOWN: three unconfirmed keyed copies -> PACTOR-2; "
                 "link setup still unconfirmed")

    def note_entry_grant_repeat(self, reply_token=None) -> None:
        a = self.arq
        if (self._entry_grant is None or self.protocol != Protocol.PACTOR3
                or a.state != State.CONNECTED or a.role != ISS
                or not a.entry_pending or a.terminal_pending):
            return
        a.note_entry_grant_repeat(reply_token)

    @property
    def p3_grant_intact(self) -> bool:
        """The original P1 grant and the current entry share a capture clock."""
        grant = self._entry_grant
        return (grant is not None and grant[0] == pactor1.CS_59A
                and getattr(getattr(self.peer, 'live', None), 'lost', 0) == grant[2])

    def prepare_p1_entry_goodbye(self, *, local: bool = False) -> bool:
        """Select terminal P1 QRT for an operator close or current owned grant."""
        a = self.arq
        if (self.protocol is not Protocol.PACTOR3
                or a.state != State.CONNECTED or a.role != ISS
                or not (a.entry_pending or self._uninvited_entry)
                or a._p3_entry_confirmed):
            return False
        if local:
            if not a.answering_grant:
                return False
        elif not self.no_p3_fallback or not a.upgrade_unanswered or not a._entry_p1_current:
            return False
        a.retain_unconfirmed('P3 entry unconfirmed; terminal P1 QRT only')
        # Remove traffic from the active seam only after preserving it. No
        # fallback data or new entry may consume these bytes during the close.
        a._outbuf.clear()
        if a._inflight is not None:
            # Entry consumed a local counter, not a peer acknowledgement.
            # The P1 QRT must replace it under the still-unacknowledged counter.
            a._next_seq = a._inflight.seq
        a._inflight = None
        a.entry_pending = self._uninvited_entry = False
        self._entry_grant = None
        a._unanswered_upgrade = None
        a._upgrade_granted = a._upgrade_asked = False
        a._upgrade_reply_owed = a._upgrade_owned_grant = False
        a._entry_p1_current = False
        a._entry_p1_close = True
        a._entry_local_close = local
        a.cycle_long = False
        self.protocol = Protocol.PACTOR1
        self._grant_pending = False
        self._phase_power(Protocol.PACTOR1, 'unconfirmed entry terminal QRT')
        reason = ('operator close of granted P3 entry' if local else
                  'current P1 grant after never-confirmed P3 entry')
        self.log(reason + ' -> P1 QRT only; transfer unconfirmed, bytes retained')
        return True

    def _fall_back_to_pactor1(self, why: str, *,
                              rule_out: bool = True) -> bool | None:
        """Run the link in PACTOR-1 again, and stop offering what it was in.

        Ruled out for the rest of this LINK, which is what keeps it from
        flapping: the FSM offers an upgrade on every acknowledgement, so without
        this the very next one would put the link straight back into the protocol
        that just failed. `upgrade` then walks on to the next target, or leaves
        the link in PACTOR-1 when there is none.

        Re-chunking is the other half. The packet in flight was built to the old
        protocol's field -- 59 bytes at speed level 3 against 8 at 100 Bd -- and
        the renderer truncates silently, so it goes back into the buffer to be
        split rather than out as it stands.

        `rule_out` is also what separates a verdict on the peer's CAPABILITY from
        a changeover, which is why `stay_in_pactor3` is refused here rather than
        at the two call sites: the flag suspends the two rules that read a peer
        as unable to follow, and leaves the break-in that reads it as taking the
        channel alone.
        """
        if self.robust_entry_from_bridge and self.arq.entry_pending:
            self.robust_entry_exhausted = True
            self.log(f"{why}; robust P3 entry unanswered: listen only")
            return False
        if self.arq._p3_entry_confirmed and self.protocol is Protocol.PACTOR3:
            self.log(f"{why}; established PACTOR-3 cannot fall back")
            return False
        # --no-p3-fallback refuses a verdict on the peer's capability, not
        # its changeover: a P1 break-in on an unconfirmed entry is followed.
        if self.no_p3_fallback and rule_out and self.protocol is Protocol.PACTOR3:
            if not self._p3_fallback_reported:
                self.log(f"{why}; --no-p3-fallback retains PACTOR-3 "
                         "until the link or hold budget ends")
                self._p3_fallback_reported = True
            return False
        if rule_out and self.stay_in_pactor3:
            self.log(f"{why}, but the link is held in {self.protocol}")
            # Refused, and said so: the upgrade stays unconfirmed, so no
            # PACTOR-1 word can go on to acknowledge its payload.
            return False
        if rule_out:
            self._ruled_out.add(self.protocol)
        else:
            # AND THE GRANT COMES BACK WITH IT. `_grant_taken` is a latch, so a
            # retreat that is not a verdict would still forfeit the waveform
            # for the rest of the contact -- the peer may key `0x59A` every
            # cycle and this station would never act on one again. A fallback
            # that declines to rule the target out is saying the evidence was
            # about the channel; the peer's next grant is new evidence.
            self._grant_taken = False
            self._grants_keyed = 0
        self.protocol = Protocol.PACTOR1
        self.arq.cycle_long = False          # PACTOR-1 has no long cycle
        self._entry_grant = None
        # The entry packet holds the buffer back, and a link that has stopped
        # trying to enter has to let it go again or it keys empty PACTOR-1
        # packets at a peer that can read them. The entry packet itself does not
        # come down with it: an empty field is not information, and nothing
        # acknowledged it -- that is why we are here -- so it goes back rather
        # than out again at 8 bytes a cycle with nothing in it.
        self._uninvited_entry = False
        self._grant_word = None
        if self.arq.entry_pending:
            self.arq.requeue_inflight()
            self.arq.entry_pending = False
        self.arq.rechunk_inflight()
        self._phase_power(Protocol.PACTOR1, "the link fell back")
        self.log(f"{why} -> link falls back to PACTOR-1")

    def _follow_peer(self, protocol: Optional[str],
                     breakin: bool = False) -> None:
        """Transmit whatever the peer is transmitting.

        CAPABILITY IS WHAT A STATION TRANSMITS. PACTOR has no capability field, no
        negotiation and no refusal, so there is nothing to ask a peer and nothing
        it can tell us -- but a decoded frame is a statement about the far end that
        cannot be forged, and it is the whole of what we can know. So the link runs
        in the protocol the peer was last heard using, in both directions:

          * a station that decodes a higher-level frame follows the peer up, which
            is how the answering station -- which never sends a data packet and so
            never reaches the ISS's decision -- ever leaves PACTOR-1 at all;
          * a station that decodes a PACTOR-1 frame on a link it believes is
            higher goes back, AND RULES THAT TARGET OUT for the rest of the link.
            That is what makes the ISS's unilateral upgrade recoverable against a
            peer that cannot follow, and the next upgrade offer moves on to the
            next target. It may not act on the FIRST PACTOR-1 frame after an
            upgrade, though: a PACTOR-1-only station answers every cycle whether
            or not it decoded us, so that frame is older than the upgrade and is
            a verdict on nothing. `_stale_pactor1` is what it meets instead, and
            `arq.UPGRADE_SILENCE_CYCLES` is what ends the link's patience.

        A peer transmitting something we cannot transmit back is NOT followed.
        Adopting a protocol we have no renderer for would key nothing at all,
        which is worse than answering in PACTOR-1 -- the peer can still read that,
        and it is the one protocol every PACTOR station has.

        PACTOR-2 IS FOLLOWED AS OF 2026-09-02, and it is the branch this rule was
        written for. A peer leading into it has keyed the waveform, which is the
        strongest statement PACTOR has: it has said what it can read and it is
        waiting for an answer in it. Hearing that and answering in PACTOR-1 was
        this station declining a bound the far end had just named -- and it is a
        different question from OFFERING PACTOR-2 uninvited, which is off by
        default because no recording holds one (`offer_pactor2`). The frame's own
        marker names the level and the length, so `arq.P2_LADDER` is what the
        traffic is chunked to from the moment the follow happens.

        A CHANGEOVER PACKET IS THE ONE PACTOR-1 FRAME THAT RULES NOTHING OUT. A
        PACTOR-1 break-in says the peer is seizing the channel, not that it could
        not follow us -- a PACTOR-1-only station and one simply taking its turn
        key the same frame. The link still goes back, because that is what the
        peer is transmitting; it just gets to climb again on the next
        acknowledged packet. (Ours no longer drops to PACTOR-1 to break in --
        see `breakin_now` -- so this is a reading of the PEER and not a mirror of
        anything we do.)

        A speed-level-1 packet cannot drive any of this on its own -- see
        `on_rx_event`.
        """
        heard = None if protocol is None else Protocol(protocol)
        if heard is not None and not self.allows_protocol(heard):
            return
        if self.pactor2_only and heard not in (None, Protocol.PACTOR1, Protocol.PACTOR2):
            return
        if heard is None or heard is self.protocol:
            return
        # Until the peer answers our entry in P3 the link is still PACTOR-1 on
        # its side, so even --no-p3-fallback follows its changeover.
        if self.arq._p3_entry_confirmed and self.protocol is Protocol.PACTOR3:
            return
        if heard is Protocol.PACTOR1:
            self._fall_back_to_pactor1(
                "peer sent PACTOR-1" + ("" if not breakin else " to change over"),
                rule_out=not breakin)
        elif heard in TRANSMITTABLE:
            if self.arq.role == ISS and not breakin:
                # Stale news from a turnaround race, not a peer to follow: a
                # higher-protocol frame heard while WE hold the link is the
                # packet the peer had in flight before it decoded our break-in.
                # Following it up put this end in PACTOR-3 for exactly one
                # cycle, and the peer's next PACTOR-1 acknowledgement -- of our
                # own PACTOR-1 packet -- then read as a contradiction and ruled
                # PACTOR-3 out for the rest of the link. The upward follow is
                # how the ANSWERING station leaves PACTOR-1, and the answering
                # station is the IRS; the ISS leaves it through `upgrade`, on
                # its own acknowledged packet.
                return
            # A changeover explicitly hands us the receiving role. Follow
            # before ARQ yields and renders its ACK, including a late entry
            # response received after our local fallback to PACTOR-1.
            self.protocol = heard
            self.arq.speed_level = self.arq.entry_level
            self.log(f"peer is transmitting {heard} -> link follows")
            if heard is Protocol.PACTOR3:
                self._announce_p3_speed_policy()
        else:
            self.log(f"peer is transmitting {heard}, which shrike cannot "
                     f"transmit -- answering in {self.protocol}")

    def _stale_pactor1(self, ev) -> bool:
        """Keep P1 replies from acknowledging an unconfirmed higher-mode packet.

        Before this gate, the recorded uninvited upgrades keyed one SL3 packet
        and returned to P1 a cycle later on CS1. The IRS builds its reply from
        the preceding received packet: that first CS1 could acknowledge the P1
        packet ahead of the upgrade, while the new P3 packet was still awaiting
        acquisition. Following the P1 reply immediately ended every such offer;
        letting it acknowledge the new packet would retire unconfirmed bytes.

        Keep repeating the pending packet through the bounded ARQ window so a
        peer can combine successive receptions. Later P1 replies are not
        necessarily old, but cannot acknowledge a P3 packet either. A decoded
        higher-mode response confirms the transition. P1 break-in remains exempt:
        it takes the channel instead of acknowledging the entry.
        """
        if ev.protocol != Protocol.PACTOR1 or not self.arq.upgrade_unanswered:
            return False
        if ev.breakin if ev.kind == "packet" else ev.cs == pactor1.CS_CHANGEOVER:
            return False
        self.log("peer sent PACTOR-1 while the upgrade remains unconfirmed "
                 "-- keeping the P3 packet pending; not a P3 acknowledgement")
        return True

    def _take_grant(self, ev) -> None:
        """The peer commanded PACTOR-3: key the entry packet in the next slot.

        `0x59A` IN THE ANSWER SLOT IS THE GRANT, and it is an acknowledgement as
        much as a command -- it arrives where the codeword answering our
        announcement packet would, and the granted station's very next burst is
        PACTOR-3. Measured twice: grant at 12.443 s and PACTOR-3 tone energy at
        12.60 s in `pos_pactor1_local.wav`, 4.412 s
        and 4.610 s in `PIII_Complete_1.wav`. One turnaround, not one
        cycle, and neither station changes its slot timing to do it.

        SO IT GOES IN IN THE CYCLE IT ARRIVED IN and nothing here computes a
        delay: `arq.PactorArq.on_rx_grant` moves the link, sets `GRANT_ENTRY_SL`
        and keys the entry packet, and `onair.RadioTx._tx` lands the burst on the
        grid's next boundary as it does every other. The entry packet takes the
        slot the next PACTOR-1 packet would have had.

        AND IT IS THE ANSWER TO THE PACKET IN FLIGHT, which in every arm on
        record is the callsign announcement -- nine keyings of it at KB5LZK on
        2026-09-11, each answered with a repeat request, then the grant.
        `on_rx_grant` settles it there and carries nothing into PACTOR-3, which
        is what both reference callers do.

        ONLY IN PACTOR-1, ONLY AS THE CALLER, ONLY ONCE. Every measured grant is
        a called station commanding the caller that announced the capability; a
        link already in PACTOR-3 has nothing left to grant, and a station that
        answered a call is the one that grants, not the one granted. Once,
        because a peer waiting for the entry packet repeats the word every
        cycle -- and because two readers find the same burst, the anchored one
        and the sweep.

        AND A GRANT THAT ARRIVES IN A TEARDOWN IS REFUSED OUT LOUD. Only
        `CONNECTED` can take one. The entry packet is the first burst of a link
        CONTINUING, and by `DISCONNECTING` our QRT is already on the air and
        repeating every cycle until the peer answers it (`arq.GOODBYE_CYCLES`);
        PACTOR-1 has nothing that un-says a goodbye, so taking the grant here
        would key a new waveform at a station that may have torn the link down
        on our own word. The refusal stands; the silence does not.

        WS8EOC, 2026-09-11: five `0x59A`
        at zero bit errors all arrived behind `max retries -> QRT`, every one
        dropped by this gate with no line anywhere, so the arm could only report
        that no entry packet was keyed and not that the peer had asked for one.
        A witness 160 mi from the gateway puts its FIRST grant a full cycle in
        FRONT of that QRT. So what a grant read in `DISCONNECTING` is evidence
        of is the teardown: a peer still commanding PACTOR-3 has not read our
        goodbye, and the budget that decided to send one counted its silence
        wrong. The line says that, because it is the only place the session gets
        told where to look.
        """
        if (ev.protocol == Protocol.PACTOR1 and self.arq.rx_listener is not None
                and ev.spare in (pactor1.CS_59A, pactor1.CS_6A9)):
            self.arq._tell_rx(grant=3 if ev.spare == pactor1.CS_59A else 2)
        # stock reference facts (12-12) §3: 0x6A9 selects P2. N5TW-40 12-17
        # 04:18Z grants our P4-route setup without --p2-6a9-grant.
        p2_grant = ((self.p2_grant_6a9 or self.p4_after_first_ack) and not self.pactor2_only
                    and ev.spare == pactor1.CS_6A9)
        experimental = self.pactor2_only or p2_grant
        target = Protocol.PACTOR2 if experimental else Protocol.PACTOR3
        if not self.allows_protocol(target):
            return
        expected = pactor1.CS_6A9 if experimental else pactor1.CS_59A
        if not self.p1_act_on_grant or ev.spare != expected:
            return
        trigger = "0x6A9 experimental entry response" if experimental else "0x59A grant"
        if self._grant_taken or self.stay_in_pactor1:
            return
        if self.protocol is not Protocol.PACTOR1 or self.arq.answering \
                or self.arq.role != ISS:
            return
        if self.arq.state != State.CONNECTED:
            self.log(f"{trigger} REFUSED in {self.arq.state}: an entry packet "
                     f"is the first burst of a link continuing, and only a "
                     f"CONNECTED link has one to continue. A goodbye already "
                     f"keyed is not retracted -- and a peer still commanding "
                     f"PACTOR-3 has not read it, so the budget that ended this "
                     f"link is what to go and look at")
            return
        packet = self.arq._inflight
        # stock reference facts §3: KY4RY 21:46Z / N5UXT 21:53Z grant P3,
        # N5TW-40 12-17 04:18Z grants P2 to the P4-route 0x21 setup.
        offered = 2 if self.p4_after_first_ack else 1 if experimental else 3
        keyed = packet.p1_keyed if packet is not None else None
        announced = keyed.announcement if keyed and keyed.baud == self.p1_baud else 0
        matches = announced & offered == offered
        if self.arq.terminal_pending:
            # The grant acknowledges the opening block even when we cannot
            # enter the granted mode. Its repeats cannot settle later text.
            if (ev.protocol == Protocol.PACTOR1 and (matches or announced == 2)
                    and self.arq._qrt_pending and self._announcing()
                    and self._carries_announcement(packet.payload)):
                self._settle_p1_ack_phase(packet, self._p1_tx.expected(packet.seq))
                self.arq.on_rx_cs(CS_ACK)
                return
            self.log(f"{trigger} REFUSED: termination already pending; "
                     "no new entry and the goodbye deadline is unchanged")
            return
        if not matches:
            return
        self._grant_taken, self._grant_pending = True, "on the peer's grant"
        self._announcement_answered = True
        # stock reference facts §3: the grant settles P1 into P2/P3; a later PSK
        # acknowledgement is not k0003's CS1 acceptance into P4 shorts.
        self.p4_after_first_ack = False
        if p2_grant:
            self.pactor2_only = self._p2_ceiling_from_grant = True
            self.log("0x6A9 to our announcement read as a PACTOR-2 grant "
                     "(P1 setup): this contact is capped at PACTOR-2")
        if not experimental and ev.protocol == Protocol.PACTOR1:
            self._entry_grant = (expected, getattr(ev, 'sense', None),
                                 getattr(getattr(self.peer, 'live', None), 'lost', 0))
            self._grant_at = ev.t
        # AND IT OVERRULES WHAT SILENCE IMPLIED. `_ruled_out` is inference: the
        # peer answered an uninvited PACTOR-3 in PACTOR-1, or stopped answering,
        # and neither says it cannot read one. `0x59A` is the peer saying it can,
        # which is the better evidence -- so an uninvited attempt that failed
        # first may not be what closes the door on an invitation that came after.
        self._ruled_out.clear()
        if self.pactor2_only:
            self.log("0x6A9 experimental entry response -> PACTOR-2 SL1 "
                     "in the next transmit slot")
        elif experimental:
            self.log("0x6A9 experimental entry response -> selected entry waveform")
        else:
            self.log("0x59A grant -> PACTOR-3 entry packet in the next transmit slot")
        # HERE, and not behind `on_rx_grant`: that call queues the entry packet
        # and the cycle keys it on the next boundary, so this is the last
        # instant with a whole turnaround in front of the carrier the new level
        # is for.
        self._phase_power(Protocol.PACTOR2 if self.pactor2_only else Protocol.PACTOR3,
                          f"the peer's {trigger}")
        self._settle_p1_ack_phase(packet, self._p1_tx.expected(packet.seq))
        self.arq.on_rx_grant()

    def _read_announcement(self, status: int) -> None:
        """As the called station, decide what answers the caller's PACTOR-1 packet.

        THE CALLED STATION COMMANDS THE UPGRADE (pactor3.md sec 17.1): the
        caller's announcement sets status bits 4 and 5, and `0x59A` goes back in
        the slot its acknowledgement would take, at the acknowledgement's own
        timing -- 1030.8 ms after the caller's slot boundary, the same as CS1
        (pactor1-control-signals.md sec 3). The answer is what the caller asks
        for, capped by what this station allows:

            caller asks 4 (bit 5 alone), and we allow 4 and
            have a driver for it                       -> CS1, shift repeated
            caller asks 3 (both bits), or 4, and we allow 3    -> 0x59A
            caller asks 2 (bit 4 alone), or 3 with us capped
            at 2, and `grant_pactor2`                          -> 0x6A9
            anything else                                      -> acknowledgement

        Bit 4 alone draws `0x6A9` from a stock gateway (KB5LZK, 2026-08-30,
        fifteen cycles running), but no recording holds the PACTOR-2 entry that
        should follow it, so that row is off by default. Any acknowledgement of
        bit 5 alone accepts PACTOR-4, so a station without it answers `0x59A`,
        as stock stations do, and the caller goes to PACTOR-3.

        A CRC-valid packet re-decides it, so a caller that stops announcing is
        acknowledged at once. A repeated P4 request renews its grant.
        """
        granted = GRANTED.get(self._grant_word)
        if (granted is not None and self._grants_keyed
                and status & spec.STATUS_SEQ != self._grant_counter):
            # A NEW PACTOR-1 packet behind our grant: the caller took the grant
            # as the acknowledgement it is, tried the entry, and is back. That
            # is its answer for this link, as it is when we are the caller
            # (`_fall_back_to_pactor1`).
            self._ruled_out.add(granted)
            self.log(f"caller back in PACTOR-1 after our grant -> {granted} "
                     f"ruled out for this link")
        word = None
        if (self.arq.answering and self.arq.role == IRS
                and self.arq.state == State.CONNECTED
                and self.protocol is Protocol.PACTOR1 and not self.stay_in_pactor1
                and not status & (spec.STATUS_CHANGEOVER | spec.STATUS_QRT)
                and status & (P1_STATUS_P2 | P1_STATUS_P3)):
            asks = 3 if status & P1_STATUS_P3 else 2
            allows = (3 if self._grantable(Protocol.PACTOR3) and not self.pactor2_only
                      else 2 if self._grantable(Protocol.PACTOR2) else 1)
            level = min(asks, allows)
            if (status & (P1_STATUS_P2 | P1_STATUS_P3) == P1_STATUS_P3 and allows == 3
                    and self.p4_callee and self._grantable(Protocol.PACTOR4)):
                word = P1_GRANT_P4
                if self._grant_word != word:
                    self.peer.repeat_p1_shift()
                else:
                    # The caller still repeats its request: the budget is for silence.
                    self._grants_keyed = 0
            elif level == 3:
                word = pactor1.CS_59A
            elif level == 2 and (self.grant_pactor2 or self._p2_ceiling_from_grant):
                word = pactor1.CS_6A9
        if word is not None and self._grants_keyed >= self._grant_budget():
            word = self._grant_spent()
        counter = status & spec.STATUS_SEQ
        if (word, counter) != (self._grant_word, self._grant_counter):
            self._grant_keyed = False
        self._grant_word, self._grant_counter = word, counter

    def _grantable(self, protocol: Protocol) -> bool:
        """Allowed, and not already contradicted on this link: a caller that
        came back from it in PACTOR-1 has answered the question a grant asks."""
        return self.allows_protocol(protocol) and protocol not in self._ruled_out

    def _grant_budget(self):
        return P4_GRANT_BUDGET if self.p4_entry_due() else GRANT_BUDGET

    def _grant_spent(self) -> None:
        if self._grant_word is not None:
            self.log(f"{self._grants_keyed} grants and no entry packet read "
                     f"-> acknowledging in {self.protocol}")
        if self._grant_word == P1_GRANT_P4:
            # A caller still asking is granted PACTOR-3 next, on its own budget.
            self._ruled_out.add(Protocol.PACTOR4)
            self._grants_keyed = 0
        self._grant_word = None

    def _grant_for(self, index: int) -> int:
        block = self.arq.p1_receive.accepted
        if (self._grant_word is None or index not in (pactor1.CS_ACK_A, pactor1.CS_ACK_B)
                or not self.arq.answering or self.arq.role != IRS
                or self.arq.state != State.CONNECTED or (block is not None and block.final)):
            return index
        if self._grants_keyed >= self._grant_budget():
            self._grant_spent()
            return index
        # The caller is named by the packet this answers, after its announcement is read.
        if (self._grant_word == pactor1.CS_59A and not self._grants_keyed
                and self._grantable(Protocol.PACTOR2)
                and self.p2_callers(self.arq.dxcall)):
            self.log(f"{self.arq.dxcall} took none of our PACTOR-3 packets last time -> granting PACTOR-2")
            self.pactor2_only = self._p2_ceiling_from_grant = True
            self._grant_word = pactor1.CS_6A9
        return pactor1.CS_ACK_A if self._grant_word == P1_GRANT_P4 else self._grant_word

    def _p1_control_emitted(self, sent, index: int, counter: int, reject: bool, turn, speed):
        if sent is None and getattr(self.peer, "refused", False) is True:
            sent = REFUSED
        if sent in (REFUSED, UNKEYED):
            if sent == REFUSED and self.arq.role == IRS and self.arq.state in (State.CONNECTED, State.DISCONNECTING):
                self.arq.note_missed_slot()
            return sent
        if turn is self.arq.p1_receive and self.protocol is Protocol.PACTOR1:
            turn.speed = speed
        p4 = self._grant_word == P1_GRANT_P4
        self._grant_keyed = (index == (pactor1.CS_ACK_A if p4 else self._grant_word)
                             and counter == self._grant_counter)
        if self._grant_keyed:
            self._grants_keyed += 1
            word = (f"{P1_GRANT_P4} PACTOR-4" if p4
                    else "0x59A" if index == pactor1.CS_59A else "0x6A9")
            self.log(f"{word} grant keyed ({self._grants_keyed} this phase) -> "
                     "entry packet due in the caller's next slot")
        if reject:
            self._p1_reject_sent()
        return sent

    def awaiting_granted_entry(self) -> bool:
        """Whether the codeword just keyed was a grant: a cycle behind it that
        read nothing is the caller keying the entry packet we commanded, which
        a PACTOR-1 receiver cannot read before its key (`arq` asks, before it
        charges the cycle as silence)."""
        return self._grant_keyed and self._grant_word is not None

    def _granted_entry(self, ev) -> bool:
        """The packet is the entry our grant commanded: the protocol the word
        granted, and the counter after the announcement's -- DL6MAA's 0x35
        announcement (counter 1) is followed by its entry at 0x1a (counter 2).
        Nothing else lifts the rule that a lone speed-level-1 frame may not move
        the link. The slot is not checked: this layer has no clock."""
        granted = GRANTED.get(self._grant_word)
        return (granted is not None and self._grant_keyed
                and ev.protocol == granted
                and ev.packet[1] & spec.STATUS_SEQ
                == (self._grant_counter + 1) % SEQ_MOD)

    def refuses_call(self, variant: str) -> str:
        """Why this station leaves a call of `variant` unanswered; empty if it answers.

        A Robust Call is owed the whole called side of the bridge, so it needs a
        driver that runs one, and PACTOR-3 to grant with entry 6."""
        if not answers_call(self.arq.cfg.contype, variant):
            return f"CONType {self.arq.cfg.contype}"
        if variant.lower() != "robust":
            return ""
        if not self.robust_callee:
            return "no robust bridge on this receiver"
        if self.stay_in_pactor1 or self.pactor2_only or not self._grantable(Protocol.PACTOR3):
            return "PACTOR-3 not allowed"
        return ""

    def take_robust_opening(self) -> None:
        """The caller's k9 opening was read: our controls are PACTOR-2 words now."""
        self.robust_answering = False

    def take_robust_callsign(self, sl: int, status: int, payload: bytes) -> None:
        """Receive as a PACTOR-2 IRS. Leading IDLEs request the upgrade.

        With no prefix the link stays in PACTOR-2. The packet counter
        determines which PACTOR-3 entry can take up an entry 6 grant.
        """
        self.robust_answering = False
        counter = status & spec.STATUS_SEQ
        idles = robust.leading_idles(payload, status)
        self.protocol = Protocol.PACTOR2
        self.arq.speed_level = sl
        self._grants_keyed, self._grant_keyed = 0, False
        self._grant_word = None
        if idles and self.allows_protocol(Protocol.PACTOR3):
            self._grant_word = ROBUST_GRANT
            if (idles >= 2 and self.p4_callee and self._cipher_ceiling >= 4
                    and self.allows_protocol(Protocol.PACTOR4)):
                self._grant_word = ROBUST_GRANT_P4
        self._grant_counter = counter
        self.log(f"robust callsign packet read at counter {counter} -> PACTOR-2 IRS "
                 + (f"granting with {self._grant_word}" if self._grant_word else "with no grant"))
        self.arq.on_rx_packet(sl, payload, status, True, protocol=Protocol.PACTOR2)
        # The bridge owned this slot and keyed its answer; no tick will
        # consume the packet's latch, so the next slot's silence would read
        # as already answered and key nothing.
        self.arq._rx_this_cycle = False

    def robust_entry_due(self) -> bool:
        """Whether our robust or PACTOR-4 grant stands and the caller's entry has not read.
        Host traffic waits for it: a break-in keyed now goes out in a protocol
        the caller may never enter."""
        return self._grant_word in ROBUST_GRANT_ENTRY or self._grant_word == P1_GRANT_P4

    def p4_entry_due(self) -> bool:
        """Whether a PACTOR-4 grant stands and no short has answered it."""
        return self._grant_word in (ROBUST_GRANT_P4, P1_GRANT_P4)

    def take_p4_entry(self) -> None:
        """The caller's first PACTOR-4 short read: the grant is spent."""
        self.log(f"PACTOR-4 opening read after {self._grants_keyed} {self._grant_word} "
                 "-> link in PACTOR-4")
        self._grant_word, self._robust_grant_p4 = None, True
        self.protocol = Protocol.PACTOR4

    def key_robust_grant(self):
        """An unanswered entry 7 gives way to entry 6 on its own budget."""
        if self._grant_word == ROBUST_GRANT_P4 and self._grants_keyed >= P4_GRANT_BUDGET:
            self.log(f"{self._grants_keyed} entry 7 grants and no PACTOR-4 short read "
                     "-> granting PACTOR-3 with entry 6")
            self._grant_word, self._grants_keyed = ROBUST_GRANT, 0
        entry = ROBUST_GRANT_ENTRY[self._grant_word]
        sent = self.peer.send_p2_cs(entry)
        if sent not in (REFUSED, UNKEYED) and getattr(self.peer, "refused", False) is not True:
            self._grants_keyed += 1
            self._grant_keyed = True
            self.log(f"P2 entry {entry} grant keyed ({self._grants_keyed} this phase) "
                     f"-> PACTOR-{entry - 3} entry due in the caller's next slot")
        return sent

    def take_robust_answer(self) -> None:
        """Begin P2 setup; an FSK robust answer grants no P3 entry.

        K4MSU and VE3KPG on 2026-12-03 took the k9 opening and callsign
        bridge, then admitted P3 with P2 entry 6. Direct P3 entries left
        both peers repeating their FSK answers. Only `take_bridge_grant`
        may enter P3 from this setup exchange.
        """
        if not self.stay_in_pactor1 and not self.robust_bridge_active:
            self.enter_robust_bridge()

    def enter_robust_bridge(self, *, resume: bool = False) -> bool:
        """Own the P2 setup exchange without imposing a P2 protocol ceiling."""
        if (not self.allows_protocol(Protocol.PACTOR2)
                or self.arq.terminal_pending or self.arq.robust_answer is None
                or not (self.arq.state == State.CONNECTED or self.arq.robust_setup)
                or (self.protocol is not Protocol.PACTOR1
                    and not (resume and self.protocol is Protocol.PACTOR3
                             and self.arq.entry_pending))):
            return False
        if resume:
            self.arq.requeue_inflight()
        self.protocol = Protocol.PACTOR2
        self._phase_power(Protocol.PACTOR2, "the robust bridge")
        self.pactor2_only = False
        self.arq.speed_level = 1 if self.arq.robust_answer == p1rx.ROBUST_SLOW_ENTRY else 2
        self.arq._next_seq = 1
        self.arq.entry_pending = False
        self._grant_pending = self._uninvited_entry = False
        self._grant_taken |= resume
        self.robust_bridge_active = True
        self.log(f"robust answer entry {self.arq.robust_answer} -> PACTOR-2 bridge at counter 1, "
                 f"level {self.arq.speed_level}")
        return True

    def take_bridge_ack(self, entry: int, *, tail: bytes = b"") -> bool:
        """Continue as native P2 ISS after the callsign packet is delivered;
        `tail` is the rest of a callsign line that packet could not hold."""
        # The bridge owns counter 1; CS1 still answers the preceding opening.
        if (entry != 1 or not self.robust_bridge_active
                or self.protocol is not Protocol.PACTOR2
                or not (self.arq.state == State.CONNECTED or self.arq.robust_setup)
                or self.arq.role != ISS or self.arq.terminal_pending):
            return False
        self.robust_bridge_active = False
        self._robust_link_up(tail)
        self.arq.take_entry(seq=2, upgraded=True, confirmed=True)
        self.log("bridge CS2 acknowledged counter 1 -> native PACTOR-2 ISS at counter 2")
        return True

    def take_bridge_drop(self) -> None:
        """The callee's CS5 to the level-2 callsign packet: repeat it at level 1."""
        self.arq.speed_level = 1
        self.log("bridge CS5 -> callsign packet repeats at level 1")

    def _robust_link_up(self, tail: bytes = b"") -> None:
        """The callee took our callsign: report the link, and let the rest of
        the line, then what the host typed during setup, ride the packets that follow."""
        self.arq.on_robust_callsign_taken()
        if tail:
            self.arq.queue_protocol_data(tail)
        self._admit_typeahead()

    def take_bridge_grant(self, *, forced: bool = False, tail: bytes = b"",
                          counter: int = 1) -> bool:
        """Commit the confirmed P2 grant as a P3 SL1 entry, once; `tail` follows it."""
        if self.arq.terminal_pending:
            self._grant_pending = False
            self.log("entry 6 ignored: disconnect pending")
            return False
        if not self.robust_bridge_active or self.protocol is not Protocol.PACTOR2:
            self.log("bridge grant ignored: bridge inactive")
            return False
        if forced and not self.allows_protocol(Protocol.PACTOR3):
            self.log("forced P3 entry refused: MYLevel ceiling")
            return False
        # A confirmed entry 6 is the peer's commanded continuation of the
        # bridge we placed. Follow it for this contact; retain the configured
        # ceiling for future calls and never override terminal operator intent.
        self._bridge_grant_p3 = not forced
        self.protocol = Protocol.PACTOR3
        self.arq.speed_level = GRANT_ENTRY_SL
        self.arq.entry_pending = True
        self._uninvited_entry = self._grant_pending = False
        self._ruled_out.clear()
        why = "FORCED P3 ENTRY (no entry 6)" if forced else "the bridge's entry 6"
        self._phase_power(Protocol.PACTOR3, why)
        self.robust_entry_from_bridge = True
        self.robust_bridge_active = False
        # Entry 6 grants A1; it does not confirm A1/B1/A2 (stock facts §3).
        self.arq.on_robust_callsign_taken(announce=False)
        if tail:
            self.arq.queue_protocol_data(tail)
        self._robust_link_owed = True
        entry_counter = (counter + 1) % SEQ_MOD
        self.arq.take_entry(seq=entry_counter, upgraded=True)
        self._grant_taken = True
        self.log(f"{why}: PACTOR-2 -> PACTOR-3 entry packet at counter {entry_counter}")
        return True

    def take_bridge_p4_grant(self, *, tail: bytes = b"") -> bool:
        """Entry 7 to our two-IDLE callsign packet starts the PACTOR-4 opening."""
        if self.arq.terminal_pending or not self.robust_bridge_active:
            return False
        self.protocol = Protocol.PACTOR4
        self.robust_bridge_active, self._grant_taken = False, True
        self._robust_link_up(tail)
        self.log("the bridge's entry 7: PACTOR-2 -> PACTOR-4 opening")
        return True

    # -- identity ---------------------------------------------------------
    @property
    def ptchn(self) -> int:
        return int(self.settings["PTCHN"])

    @property
    def mycall(self) -> str:
        return self.settings["MYCALL"]

    @property
    def answer_calls(self) -> tuple[str, ...]:
        aux = self.settings.get("MYAUX", "")
        return tuple(dict.fromkeys((self.mycall, *aux.split(",")))) if aux else (self.mycall,)

    def channel(self, n: int) -> _Channel:
        return self._channels.setdefault(n, _Channel())

    def call_for(self, ch: int) -> str:
        """The callsign this channel connects under, channel 0's being the one a
        channel falls back to after a disconnect [10.4.5]."""
        return self._callsigns.get(ch) or self.mycall

    def set_listen(self, on: bool) -> None:
        """PACTOR listen mode, default 1 [10.4.31 %L, terminal LIsten 6.49].

        Listen is monitoring, and it arms the receiver. Turning it off does not
        stop a PTC in standby answering a call addressed to MYCALL -- the manual
        names no command that does, and BPQ32's SCS driver sends `LISTEN 0` in
        its init script while serving inbound connects all day -- so `%L 0`
        leaves the FSM where it is.
        """
        self._check_owner()
        self.listening = on
        self.settings["LISTEN"] = "1" if on else "0"
        if on:
            self.arq.on_host_listen(True)

    UNPROTO_IDLE_S = 240
    """"After approximately 4 minutes of idle transmissions, an automatic QRT is
    carried out" [6.100]: a job the host leaves open that long is ended."""

    def _unproto(self, arg: str) -> bool:
        """`U [mode][*copies]` [6.100]; True when it started a job.

        PACTOR-1 modes 1 (100 Bd) and 2 (200 Bd) start one; `*n` alone sets the
        copies; a bare U starts the mode last used. The documented PACTOR-2/3/4
        modes are refused rather than taken.
        """
        match = re.fullmatch(r'(\d*)\s*(?:\*\s*(\d+))?', arg.strip())
        if match is None:
            raise ValueError('UNPROTO TAKES A MODE AND *COPIES')
        mode, copies = match[1], int(match[2]) if match[2] else self.unproto_copies
        if not 1 <= copies <= unproto.MAX_COPIES:
            raise ValueError(f'UNPROTO COPIES MUST BE 1..{unproto.MAX_COPIES}')
        if mode and mode not in ('1', '2'):
            raise ValueError(f'UNPROTO MODE {mode} IS NOT SUPPORTED; PACTOR-1 MODES 1 AND 2 ARE')
        if match[2] and not mode:
            self.unproto_copies = copies
            return False
        if (self.unproto_job is not None or self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                or not self.contact_ready()
                or self._owner is not None and (self._owner.contact_active or self._owner.connect_pending)):
            raise ValueError('CHANNEL BUSY')
        if not callable(getattr(self.peer, 'send_unproto', None)):
            raise ValueError('UNPROTO IS NOT SUPPORTED BY THIS TRANSMITTER')
        validate = getattr(self.peer, 'validate_host_unproto', None)
        if validate is not None:
            validate()
        self.unproto_mode, self.unproto_copies = mode or self.unproto_mode, copies
        self.unproto_job = unproto.Job(100 if self.unproto_mode == '1' else 200, copies,
                                       getattr(self.peer, 'unproto_max_s', None), self.unproto_robust)
        self.unproto_robust = True
        self._unproto_input_at = self._time.monotonic()
        return True

    def _admit_unproto(self, blob: bytes) -> None:
        self.unproto_job.admit(blob)
        self._unproto_input_at = self._time.monotonic()

    def _end_unproto(self, *, abort: bool) -> None:
        """D or the QRT character sends what the job holds, then ends it [6.37]; DD drops it."""
        if abort:
            self.unproto_job = None
            self._terminal_converse = False
        else:
            self.unproto_job.closed = True

    @property
    def unproto_due(self) -> bool:
        return self.unproto_job is not None and self.unproto_job.closed

    def key_unproto(self) -> None:
        """Key the ended job, whole; the channel is idle again once it is on the air."""
        job = self.unproto_job
        try:
            self.peer.send_unproto(bytes(job.data), job.baud, job.copies, robust=job.robust)
        except BaseException as exc:
            self.unproto_failed(str(exc) or type(exc).__name__)
            raise
        self.payload_confirmed(bytes(job.data))
        if self.unproto_job is job:
            self.unproto_job = None
        self._terminal_converse = False

    def unproto_failed(self, reason: str) -> None:
        """End the job unkeyed, posting why before the channel leaves PACTOR-FEC."""
        self.log(f'unproto not sent: {reason}')
        self.channel(self.ptchn).link.append(f'({self.ptchn}) UNPROTO NOT SENT: {reason}')
        self.unproto_job = None
        self._terminal_converse = False

    def hear(self, samples, first_sample: int, epoch: int = 0) -> None:
        """Listen mode [6.49]: P1 unproto text heard in standby, for the PACTOR channel."""
        if (not self.listening or self.unproto_job is not None
                or self.arq.state not in (State.DISCONNECTED, State.LISTENING)):
            return
        for event in self._listener.push(samples, first_sample, epoch):
            if event.kind != 'text' or not event.data:
                continue
            if self.overheard is not None:
                self.overheard.pactor(event.data)
            heard = self.channel(self.ptchn).heard
            if len(heard) + len(event.data) > self.host_output_limit:
                self.log(f'listen output full: {len(event.data)} heard bytes dropped')
            else:
                heard += event.data
                self.heard_baud = event.observation.baud

    def begin_scan_hold(self) -> bool:
        if self.peer is None:
            return True  # A host-only logical engine has no transmitter.
        acquire = getattr(self.peer, 'begin_scan_hold', None)
        release = getattr(self.peer, 'end_scan_hold', None)
        return bool(callable(acquire) and callable(release) and acquire())

    def end_scan_hold(self) -> None:
        if self.peer is not None:
            self.peer.end_scan_hold()

    def enter_wait(self) -> bool:
        """Take no calls while the scanner retunes [10.4.37]."""
        if not self.arq.acquire_scan_hold():
            return False
        self.wait_until = self._time.monotonic() + WAIT_SECONDS
        return True

    def release_wait(self) -> None:
        """%W1, or the state's own ten-second lapse [10.4.37]."""
        self.arq.release_scan_hold()
        self.wait_until = None
        self._modem.retire_response(self._wait_reply_key)
        self._wait_reply_key = None

    # ==================================================================== #
    # Serial byte stream
    # ==================================================================== #
    def open(self) -> bytes:
        """Bytes the modem emits when the port comes up."""
        self._check_owner()
        return (BANNER + PROMPT).encode("latin-1")

    def feed(self, chunk: bytes) -> bytes:
        """Consume host bytes, return what the modem answers."""
        self._check_owner()
        self.service_host_output()
        if self.hostmode:
            return self._modem.feed(chunk)
        out = bytearray(self.drain_terminal_output())
        for i, b in enumerate(chunk):
            if self.hostmode:                       # JHOST4 mid-chunk
                return bytes(out) + self._modem.feed(chunk[i:])
            out += self._terminal_byte(b)
        return bytes(out) + self.drain_terminal_output()

    def tick(self, *, elapsed_ticks: int = 1, cycle_ticks: int = 1) -> None:
        """Age base slots and service one opportunity; never replay missed TX.

        A driver stepping whole cycles supplies its current raster's tick count
        as ``cycle_ticks`` and the actual elapsed slots as ``elapsed_ticks``.
        The default remains one tick on the 1.25 s grid.
        """
        self._check_owner()
        self.service_host_output()
        if self.unproto_due and (self._owner is None or not self._owner.defer_connect):
            try:
                self.key_unproto()
            except ConnectionAbortedError:
                raise
            except ConnectionError:
                pass        # posted as UNPROTO NOT SENT
        if self.protocol == Protocol.PACTOR3 and self.arq.state in (State.CONNECTED, State.DISCONNECTING):
            if not self.arq.settle_peer_presence(elapsed_ticks=elapsed_ticks):
                return
            if self.app is not None:
                from ..winlink import MailClient
                if isinstance(self.app, MailClient) and self.app.progress is None:
                    from .p3progress import MailProgress
                    self.app.progress = MailProgress(self.app, self.arq)
            progress = getattr(self.app, 'progress', None)
            if progress is not None and not self.arq.entry_pending:
                progress.poll()
        self._duplex_turns(elapsed_ticks)
        response_emitted = (self.peer.p3_slot_keyed()
                            if self.protocol == Protocol.PACTOR3 and self.peer is not None
                            else None)
        self.arq.on_cycle(elapsed_ticks=elapsed_ticks, cycle_ticks=cycle_ticks,
                          response_emitted=response_emitted)
        if self.peer is not None:
            self.peer.pump()
            self.peer.cycle()
        self.service_cipher()

    def feed_audio(self, audio, fs: int = 48000) -> None:
        """Live receive: decode incoming audio and drive the FSM with real events.

        The on-air counterpart to the SimPeer loopback. It runs the same decode
        path shrike.monitor renders as text (shrike.rxfront) straight into
        PactorArq, so the monitor is a faithful dry-run of this receiver:

          connect -> on_rx_connect   a PACTOR-1 link-setup burst naming us
          cs      -> on_rx_cs         the control signals a session actually
                                      turns on -- the connect-answer, ACK, NAK
          packet  -> on_rx_packet     a CRC-valid header; its status byte drives
                                      the turn-around (seq / QRT / changeover)

        A packet event carries whatever the frame can actually deliver: a PACTOR-1
        data frame or a CRC-valid PACTOR-3 data field hands up its payload, while a
        P3 case-0 header has no user data of its own, so it delivers nothing and
        only drives the sequence and turnaround. Header bytes are never passed off
        as received text. detect / fsk events are informational.
        """
        from . import rxfront
        if fs != rxfront.FS:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(int(fs), rxfront.FS)
            audio = resample_poly(audio, rxfront.FS // g, int(fs) // g)
        listening = self.arq.state == State.LISTENING
        for ev in rxfront.decode_events(
                audio, mycall=self.answer_calls if listening else None,
                strict=self.arq.cfg.conintegrity == 1):
            self.on_rx_event(ev)

    def on_rx_event(self, ev, *, p1_late=False) -> None:
        """Drive the FSM from one decoded rxfront event. Shared by feed_audio (a
        whole buffer at once) and the streaming sound-card loop in shrike.live, so a
        live session and a replayed WAV take the identical path into PactorArq."""
        if self.arq._entry_local_close:
            # The local close follows its slot independently of ARQ replies.
            # SessionRx still records these decodes for the grid's air guard,
            # including the whole packet behind a CS3 head.
            return
        # Refusing a protocol *transition* is insufficient: the same event can
        # still acknowledge originals, deliver data or change role in ARQ.
        # Apply the ceiling before every special receive path as well.
        heard = ('PACTOR-4' if getattr(ev, 'p4', None) is not None else
                 ev.protocol if ev.kind in ('cs', 'packet') else None)
        if heard is not None and (not self.allows_protocol(heard)
                or self.pactor2_only and heard not in (Protocol.PACTOR1, Protocol.PACTOR2)):
            self.busy_until = self._time.monotonic() + BUSY_HOLD_S
            self.log(f'{heard} ignored: exceeds the local PACTOR ceiling')
            return
        if heard == Protocol.PACTOR2:
            self._p2_level_heard(ev)
        if (self.arq._p3_entry_confirmed
                and self.protocol is Protocol.PACTOR3
                and ev.kind in ("cs", "packet")
                and ev.protocol in (Protocol.PACTOR1, Protocol.PACTOR2)):
            # A lower-mode ACK or break-in cannot settle P3 bytes or change
            # our role once the peer has answered our entry in P3. Repeated grants use the unassigned
            # path below and remain evidence of an answering peer.
            self.log(f"rx {ev.protocol} {ev.kind}: PACTOR-3 hold "
                     "keeps the PACTOR-3 state unchanged")
            return
        if stray_pactor1_word(self, ev):
            self.log("rx PACTOR-1 cs while receiving PACTOR-2: not the peer's")
            return
        if self.arq._mail_cs4_wait is not None:
            if ev.kind == "cs" and ev.protocol == Protocol.PACTOR3:
                self.arq.on_rx_cs(self._counter_logical_cs(ev))
                return
            # The peer's own packet is the ARQ's to judge: its turn, its QRT,
            # or under "hold" the air it is holding.
            if not (ev.kind == "packet" and ev.protocol == Protocol.PACTOR3
                    and ev.packet is not None and ev.packet[3]):
                return
        if self.robust_bridge_active and not self.arq.terminal_pending:
            return
        if (self._grant_word in ROBUST_GRANT_ENTRY and ev.kind == "packet"
                and ev.protocol == Protocol.PACTOR2):
            # The callsign packet again: our grant went unread, and the
            # acknowledgement of the repeat is the grant once more.
            if ev.packet is not None and ev.packet[3]:
                sl, status, payload, _ = ev.packet
                self.arq.on_rx_packet(sl, payload, status, True, protocol=Protocol.PACTOR2)
            return
        if getattr(ev, "p4", None) is not None:
            if self.arq._entry_p1_close:
                return
            self.arq._entry_p1_current = False
            self.arq.on_rx_p4(ev.p4)
            return
        if (self.arq._entry_p1_close and ev.kind in ('cs', 'packet', 'unassigned')
                and ev.protocol != Protocol.PACTOR1):
            return  # Only a P1 answer can settle the terminal P1 exchange.
        if (self.protocol is Protocol.PACTOR3
                and self.arq.state in (State.CONNECTED, State.DISCONNECTING)):
            # Any observed peer signal defeats a claim of consecutive quiet,
            # even when it supplies no complete grant or delivery evidence.
            if self.arq.entry_pending:
                self.arq._entry_activity = True
                if ev.kind == 'cs' and ev.protocol == Protocol.PACTOR1:
                    self.arq.note_entry_p1_word()
            # Only the next owned, selected P1 grant can restore close evidence.
            self.arq._entry_p1_current = False
            if (ev.protocol == Protocol.PACTOR3
                    and (ev.kind == 'cs' and ev.cs in range(6)
                         or ev.kind == 'packet' and ev.packet is not None and ev.packet[3])):
                # A genuine higher-mode reply forbids this close exception for
                # the whole contact, even if it only asks to repeat entry.
                self.arq._p3_entry_confirmed = True
        elif self.arq.p2_entry_pending and self.arq.state is State.CONNECTED:
            self.arq._entry_activity = True
            if ev.kind == 'cs' and ev.protocol == Protocol.PACTOR1:
                self.arq.note_entry_p1_word()
        # Anything the front end reports is a signal on the channel that is not
        # noise, which is what the status byte's Channel-Busy means [6.90].
        self.busy_until = self._time.monotonic() + BUSY_HOLD_S
        if ev.kind == 'cs':
            self._note_announcement_refused(ev)
        if ev.kind in ("cs", "packet") and self.arq.state == State.CONNECTING \
                and ev.protocol != Protocol.PACTOR1:
            # NOT AN ANSWER TO OUR CALL, whatever it decoded to. Every PACTOR-2
            # and PACTOR-3 session is entered through a PACTOR-1 connect, and the
            # higher phase opens about three cycles AFTER the PACTOR-1 answer
            # (docs/protocols/pactor/pactor2.md sec 6,
            # docs/protocols/pactor/pactor3.md sec 17.1) -- so a station keying one
            # already holds a link, and it is not ours, because ours is not up.
            # Neither a data packet nor a codeword carries an address, so the
            # protocol a frame arrives in is the only thing this phase has to
            # separate the station we called from an exchange we can hear.
            #
            # The scan that found it is left wide on purpose: a receiver reporting
            # what is on the frequency is the operator's business, and being
            # unable to bring our link up is this station's.
            #
            # AND IT DOES NOT BUY A RETRY. `note_peer_heard` forgives a cycle on
            # energy that identifies nobody, because nobody is who it could be --
            # including the station we called, keying too poorly to decode [see
            # arq.note_peer_heard and the WS8EOC session behind it]. This frame is
            # the opposite: it decoded, and what it decoded to is a station three
            # cycles into somebody else's link. Spending it makes an occupied
            # frequency the reason we go on calling over the occupant, which
            # inverts the yield.
            #
            # MEASURED on rig-session-20260813-235522, calling WS8EOC at
            # 10146200 Hz. One control signal decoded in the whole session -- a
            # PACTOR-3 CYCLE-TOG at zero bit errors in cycle 15, refused at line
            # 96 -- and the presence it recorded was spent five cycles later, at
            # line 119, as "still transmitting -> not counting this retry". The
            # call then ran to cycle 30: 13 bursts, 12.5 s of carrier, 32% of the
            # air, on a frequency whose only readable occupant was not ours.
            self.log(f"{ev.protocol} is not an answer to a call -- still calling")
            return
        if self.arq._rx_close_pending and not (
                ev.kind == "packet" and ev.packet is not None
                and ev.packet[3] and ev.packet[1] & spec.STATUS_QRT
                and ev.protocol == self.protocol):
            return
        if ev.kind in ("cs", "packet") and self._stale_pactor1(ev):
            return
        if ev.kind == "connect":
            called = ev.connect.callsign.upper()
            if called in self.answer_calls:
                why = self.refuses_call(ev.connect.variant)
                if why:
                    self.log(f"{ev.connect.variant} Call to {called} not answered ({why})")
                    return
                if self.arq.state == State.LISTENING:
                    self.called_by = ev.connect
                    self.called_at = ev.t
                # Set across the answer, which `send_cs` renders, and kept only
                # if the call took: a call the ARQ ignored (scan hold, host
                # output still draining) leaves no robust state for the next.
                robust = ev.connect.variant.lower() == "robust"
                self.robust_answering, self._caller_digit = robust, not robust
                self.arq.on_rx_connect("", called, ev.connect.variant)
                if robust and not (self.arq.state == State.CONNECTED and self.arq.answering
                                   and self.arq.connect_variant == "robust"):
                    self.robust_answering, self._caller_digit = False, True
        elif ev.kind == "p1reply":
            # PRESENCE ONLY -- and presence does not bring a link up.
            #
            # A correctly-timed PACTOR-1 burst does not establish the link: other
            # stations do transmit in the peer's slot, and it would report
            # CONNECTED to a station whose reply was never decoded. One sweep
            # arm logged a connect to W6IDS off 14 bursts and not one zero-error
            # control signal. A burst is a burst; it can be QRM, another station,
            # or the tail of someone else's exchange.
            #
            # The bar is a DECODED control signal, which the receiver now
            # delivers at zero errors against a distance-8 code. Presence is
            # still worth logging -- it says the frequency is not dead and the
            # call may be being heard -- but it is not an answer.
            if self.arq.state == State.CONNECTING:
                self.log("peer burst heard (not decoded) -- still calling")
        elif ev.kind == "cs":
            gap = P4_GRANT_BUDGET if self.waiting_for_p4 else P1_JUMP_MAX_GAP
            self._p1_phase_jump = (self._p1_phase_repeats(ev, gap)
                                   and ev.cs == pactor1.CS_ACK_A)
            if self.arq.state == State.CONNECTING:
                # WHILE WE ARE CALLING, THE PHASE DECIDES THIS AND NOT `protocol`.
                # A call is a PACTOR-1 connect, its answer is a PACTOR-1 codeword,
                # and the guard above has already refused anything that arrived in
                # another protocol -- while `self.protocol` is what WE would
                # transmit, which a link that has not come up yet has no business
                # reading a peer's codeword through. Asking it sent the answer to
                # a call down the in-session path whenever a previous link had
                # left the protocol upgraded, where CS3 -- never bare, so never an
                # answer -- brings a link up and hands the channel away.
                #
                # A connect is answered with CS1 or CS4 and with NOTHING ELSE, and
                # what the answer calls for is a PACKET. "Sobald das erste
                # gueltige CS empfangen und synchronisiert ist, wird das erste
                # normale Datenpaket mit Head=AA (HEX) und Paketzaehler=1
                # ausgesendet."
                #
                # This used to accept any of the four, and two of them are not
                # answers: CS2 is the other half of the in-session acknowledge
                # alternation, and CS3 is never bare at all -- it is the head of
                # the break-in packet. Either one arriving here is a decode off a
                # station that is not talking to us, or an exchange we have walked
                # in on. Both brought a link up.
                #
                # Not routed through on_rx_cs, because during setup the codeword
                # is not carrying its in-session meaning: CS1 says our 200 Bd
                # redundancy section arrived clean, CS4 says it did not, and CS4
                # mid-session means something else entirely. Treating a setup
                # answer as an in-session codeword made shrike hand over a link
                # that had not been established and then sit acknowledging a
                # station that was waiting for a packet.
                # Refused, and it buys no retry either, for the reason the
                # PACTOR-2/3 guard above gives: a codeword read at radius 1 in a
                # slot we are not the sender of names an exchange, and it is not
                # ours.
                if ev.cs not in (pactor1.CS_ACK_A, pactor1.CS_SPEED):
                    self.log(f"CS{(ev.cs or 0) + 1} is not an answer to a call "
                             f"-- still calling")
                    return
                # Remember it: the peer repeating this same codeword next cycle
                # is asking for the packet again, not breaking in. Without this
                # the first repeat read as a fresh break-in and handed over a
                # link that was one packet old.
                #
                # AND IT IS WHY A RUN OF THE ANSWER MEANS "NOT YET", which is worth
                # spelling out because the opposite reading is the natural one and
                # it is wrong. Suspecting that a peer's unbroken CS1 run was really
                # an acknowledgement we were deaf to -- that seeding this deadlocked
                # the link -- is refuted without needing the air. "An accepting
                # station sends its answer every cycle until the caller's first data
                # packet decodes" (docs/protocols/pactor/pactor1-control-signals.md
                # sec 5). So if the answer was CS1 and the acknowledgement of packet
                # #1 were ALSO CS1, the caller could not tell "still waiting" from
                # "got it", and the protocol would have no way to start. Acceptance
                # has to be a CHANGE of codeword, which is exactly the rule below.
                #
                # An unbroken run of the connect answer at zero errors therefore
                # says one thing only: our first data packet has not decoded, once
                # per cycle, for the length of the run.
                # Both memories, and the second is what carries the first-block
                # exception: "CS4 dient als 'REQUEST'-CS fuer den ersten
                # 100-Bd-Block, Bestaetigung erfolgt mittels CS1 oder CS3." A CS4
                # answer followed by another CS4 is that request, not a speed
                # offer, and the speed-up branch is unreachable until CS1 or CS3
                # has acknowledged the first block.
                self._answer_link_setup(ev.cs)
            else:
                # A 20-bit codeword at mutual distance 12, read at radius 1 or
                # less, is evidence about the far end that nothing else in the
                # receiver produces -- so a control signal may carry the link
                # across in either direction on its own.
                if self.arq.state == State.CONNECTED or (
                        self.arq.state == State.DISCONNECTING
                        and ev.cs == pactor1.CS_CHANGEOVER):
                    # A break-in HEAD is the front of a changeover packet, so it
                    # carries the same exemption the packet does.
                    self._follow_peer(ev.protocol,
                                      breakin=ev.cs == pactor1.CS_CHANGEOVER)
                cs = self._logical_cs(ev)
                if (cs == CS_SPEED_UP and self.protocol is Protocol.PACTOR3
                        and self.arq.state == State.CONNECTED and self.arq.role == ISS
                        and self.arq.tx_seq is not None and not self.arq.terminal_pending):
                    if self._uninvited_entry and self.arq._inflight is not None:
                        # The stint's first P3 answer cannot repeat an earlier
                        # P3 word, so `p3_cs4_parity` exempts it like the entry.
                        self.arq._inflight.uninvited = True
                    self._entry_answered(keep_speed=True)
                if cs == CS_BREAKIN:
                    self._entry_answered()
                    if ev.protocol == Protocol.PACTOR3 and self.arq.unconfirmed_breakin:
                        # A CS3 head with an unread body can be the peer's old
                        # turn repeated. Keep bytes and the saved IRS epoch until
                        # a CRC-valid body/phase or a real ACK settles the turn.
                        self.arq.on_unconfirmed_breakin_head()
                        return
                if (ev.protocol == Protocol.PACTOR3 and ev.cs in range(6)
                        and self.arq.state in (State.CONNECTED, State.DISCONNECTING)):
                    self._entry_answered(keep_speed=cs in (CS_REQUEST, CS_NAK,
                                                          CS_SPEED_UP))
                if cs == CS_REQUEST and self._first_packet_request():
                    self.arq.note_p1_decoded()
                    return
                self.arq.on_rx_cs(cs)
        elif ev.kind == "packet":
            sl, status, payload, ok = ev.packet
            if ok and self.arq.cipher is not None and (payload := self._opened(ev)) is None:
                # Not acknowledged. Once the goodbye is due in PACTOR-1, its CS3
                # needs a packet that was read to stand behind.
                p1 = ev.protocol == Protocol.PACTOR1
                payload, ok = b"", p1 and self._cipher_ended
                if p1 and not ok:
                    return self.arq.on_rx_packet(sl, payload, status, True,
                                                 protocol=ev.protocol, hold=True)
            rejected = self.arq.p1_receive.rejected
            recut = (rejected is not None and self.arq.role == IRS
                     and ev.protocol == self.protocol == Protocol.PACTOR1)
            if recut and ok:
                held = rejected.held_counter
                counter = status & spec.STATUS_SEQ
                if (ev.baud == 200 and held in (None, counter) and not p1_late
                        and self.arq.p1_receive.speed.risen_on == counter):
                    # The sender lacks the first 200 Bd acknowledgement. Behind
                    # the speed-up's CS4 it takes our REJECT as a repeat request.
                    self.arq.p1_receive.rejected, recut = None, False
                elif ev.baud != 100 or (held is not None and held != counter):
                    return self.arq.on_rx_packet(sl, payload, status, ok,
                                                 protocol=ev.protocol, hold=True)
            if ev.protocol == Protocol.PACTOR3:
                # This frame owns the next answer. It can replace an older
                # queued ACK with a CS3 packet, which may itself be refused;
                # that refusal must not release the old packet's ACK instead.
                cancel = getattr(self.peer, "cancel_pending_cs", None)
                if cancel is not None:
                    cancel()
            # A LONE SPEED-LEVEL-1 ACCEPT MAY NOT MOVE THE LINK. Level 1 carries no
            # constant headers, so it can never be header-anchored and comes out of
            # real band noise at about 5e-7 per position -- roughly one per fifteen
            # captures. Levels 2 to 6 are anchored and clean: zero confirmed in
            # 1.57 million positions. So the protocol follow, which is a permanent
            # change to what this station transmits, is driven by the levels that
            # cannot be manufactured, and a level 1 frame still delivers its
            # payload and its sequence like any other.
            #
            # A CHANGEOVER PACKET IS EXEMPT, and its head is why: it reports the
            # two-carrier geometry as level 1 because that is the comb it rides,
            # but nothing about it was found by a blind scan. `rxfront._cs_event`
            # only reaches this frame from a CS3 already read at zero bit errors
            # of twenty, and the frame still faced the CRC and `p3rx.confirmed`
            # behind it.
            #
            # AND IT IS PACTOR-3'S LEVEL 1, not level 1 as a number. PACTOR-2's
            # floor is not found by a blind scan either: `p2rx.find_markers`
            # arms on a nine-pulse codeword at 0.94 of its ceiling and the level
            # is read off that marker, so a level-1 PACTOR-2 frame is anchored
            # where a level-1 PACTOR-3 one is precisely not.
            #
            # AND NOT THE ENTRY PACKET WE GRANTED. A blind scan did not find
            # that one: we commanded it in the previous slot, and level 1 is
            # what the caller keys there.
            granted = ok and ev.protocol != Protocol.PACTOR1 and self._granted_entry(ev)
            if ok and (self.arq.state == State.CONNECTED
                       or (ev.breakin and self.arq.state == State.DISCONNECTING)) \
                    and (sl != 1 or ev.breakin or granted
                         or ev.protocol != Protocol.PACTOR3):
                self._follow_peer(ev.protocol, breakin=ev.breakin)
                if self._grant_word is not None and self.protocol is not Protocol.PACTOR1:
                    if granted:
                        self.log(f"granted entry read -> link in {self.protocol}")
                    self._grant_word, self._grants_keyed = None, 0
            # The same spend a bare CS3 makes above: a break-in IS the answer to
            # the entry packet in both reference recordings, and reading the rest
            # of the packet must not cost the link what reading only its head
            # bought (`_entry_answered`). A PACTOR-3 packet from the peer with no
            # break-in head on it spends it too, and for the reason
            # `arq.PactorArq.on_rx_packet` yields on one: it is the same answer,
            # read a cycle later, and it says the same thing about the waveform.
            entry = self.arq.entry_pending
            previous_role = self.arq.role
            repeated_stint = False
            if ok and ev.breakin and ev.protocol == Protocol.PACTOR3 \
                    and self.arq.unconfirmed_breakin \
                    and not self.arq.qrt_peer_acked(sl, payload, status):
                recover = getattr(self.peer, "recover_p3_turn", None)
                if recover is not None:
                    repeated_stint = bool(recover(ev))
            self._p3_answering_changeover = (ev.breakin
                                          and ev.protocol == Protocol.PACTOR3)
            self.p3_changeover_grade = (getattr(ev, "changeover_grade", None)
                                        if self._p3_answering_changeover else None)
            self._p3_reply_phase = ev.t
            if ok and status & spec.STATUS_QRT:
                self._rx_qrt = ev
            self._p3_reply_long = False if ev.breakin else ev.cycle_long
            rate_down = (ev.protocol == self.protocol == Protocol.PACTOR1
                         and ev.baud == 100 and (recut or self.p1_baud == 200))
            # A late trial CRC lends characters but cannot undo a keyed refusal.
            if ok and ev.baud and not (p1_late and ev.baud == 200 and self.p1_baud == 100):
                self._follow_peer_rate(ev.baud, breakin=ev.breakin)
            try:
                self.arq.on_rx_packet(sl, payload, status, ok,
                                      breakin=ev.breakin, protocol=ev.protocol,
                                      cycle_long=ev.cycle_long,
                                      repeated_stint=repeated_stint, packet_phase=ev.t,
                                      p1_rate_down=rate_down, p1_late=p1_late,
                                      p1_baud=ev.baud)
            finally:
                self._p3_answering_changeover = False
                self.p3_changeover_grade = None
                self._p3_reply_phase = self._p3_reply_long = None
            if previous_role == ISS and self.arq.role == IRS:
                # A whole changeover packet can arrive without its head ever
                # passing _logical_cs. Its accepted role change ends our trial
                # just as a separately decoded CS3 does.
                self._p1_tx.speed = SpeedExchange.READY
                self._hispeed_tries = 0
            if ok and entry and self.protocol is not Protocol.PACTOR1:
                self._entry_answered()
        else:
            self.log(f"rx {ev.kind}: {ev.text}")
            if ev.kind == "unassigned":
                # Standing rule / stock reference facts (12-12) §7: KY4RY 21:46Z
                # and N5UXT 21:53Z's 0x59A words are decoded peer traffic.
                if ev.protocol == Protocol.PACTOR1:
                    self.arq.note_p1_decoded()
                # A REPEAT OF THE GRANT IS A DIAGNOSIS, and `_take_grant` is a
                # no-op after the first one, so acting on the word only there
                # threw every later copy away. What it says is in that method's
                # own reading of `0x59A`: the peer commands PACTOR-3 once a cycle
                # for as long as it is waiting for the entry packet, so a copy
                # arriving after we have keyed one is the far end saying it did
                # not read what we sent.
                selected = (pactor1.CS_6A9 if self.pactor2_only
                            else pactor1.CS_59A)
                if ev.spare == selected:
                    self.arq.note_upgrade_unread(
                        p1=ev.protocol == Protocol.PACTOR1
                        and getattr(self, '_entry_reply_current', True),
                        reply_token=getattr(self, '_entry_reply_token', None))
                self._take_grant(ev)
                self._note_announcement_refused(ev)
                # AND IT IS THE PEER BEING THE IRS. Twelve bits at zero errors
                # in the slot the receiving station owes us is that station
                # answering, whatever the word means -- so it refutes the
                # stranded-ISS reading the changeover rests on, which is a
                # different question from what the word asks for above.
                self.arq.note_peer_answering()
        # Bare PACTOR-1 FSK is not an answer -- no callsign, no codeword, nothing
        # that could bring a link up -- but it does say somebody is keying on this
        # frequency, and a caller that gives up while the far end is still calling
        # never completes anything. It only holds the retry budget open.
        #
        # ALL THREE SHAPE KINDS, because presence is a question about the air and
        # every one of them answers it. `detect` was left out on the strength of
        # its name; what it measures is a carrier pair over the guard bands, which
        # `rxfront._p2_present` says in its own docstring is a geometry and not a
        # protocol. Over the nine hold cycles that spent the link-dead budget in
        # the 2026-08-18 clamped arm it is the only kind to reach
        # here in two of them, and the traffic underneath it decodes off disk as
        # PACTOR-1.
        #
        # AND `unassigned`, which is stronger than any of them and was weaker
        # than all three: a codeword read at zero of twelve bits is a station
        # transmitting on our raster, and leaving it out meant a cycle carrying
        # one counted as a silent cycle while undecoded energy in the same slot
        # would not have. Three arms on 2026-08-22 spent a give-up budget that
        # way, `0x59A` at zero bit errors in every cycle of it. What the word
        # ASKS FOR is `_take_grant`'s business above; that somebody sent it is
        # this line's.
        if ev.kind in ("p1reply", "fsk", "detect", "unassigned"):
            self.arq.note_peer_heard()

    # ==================================================================== #
    # Terminal mode -- the cmd: prompt
    # ==================================================================== #
    def _calendar_now(self):
        return self._calendar_at + timedelta(seconds=self._calendar_clock() - self._calendar_tick)

    def _set_calendar(self, name, argument):
        # IIIusb 4.1 §§6.33/6.93 require two digits in every position and
        # allow omitted separators. Trimode uses colons in DATE as well.
        separator = '[.:]?' if name == 'DATE' else ':?'
        match = re.fullmatch(r'(\d{2})(' + separator + r')(\d{2})\2(\d{2})',
                             argument, re.ASCII)
        if match is None:
            raise ValueError(f'invalid {name} format')
        first, _, second, third = match.groups()
        a, b, c = int(first), int(second), int(third)
        current = self._calendar_now()
        if name == 'DATE':
            current = current.replace(year=(1900 if c >= 90 else 2000) + c, month=b, day=a)
        else:
            current = current.replace(hour=a, minute=b, second=c, microsecond=0)
        self._calendar_at, self._calendar_tick = current, self._calendar_clock()
        return current.strftime('%d.%m.%y' if name == 'DATE' else '%H:%M:%S')

    def _terminal_byte(self, b: int) -> bytes:
        if b == int(self.settings['ESCCHR']):
            self._line.clear()
            self._terminal_discard = False
            self._terminal_command = True
            return PROMPT.encode()
        if self._terminal_converse and not self._terminal_command:
            try:
                if b == int(self.settings['QRTCHR']):
                    self._request_host('disconnect')
                elif b in (int(self.settings['BKCHR']), int(self.settings['CHOCHR'])):
                    action = ('breakin' if b == int(self.settings['BKCHR']) and self.arq.role == IRS
                              else 'over' if b == int(self.settings['CHOCHR']) else 'breakin')
                    self._request_host(action)
                else:
                    self._admit_terminal(bytes([b]))
            except ValueError as exc:
                return hostmode.host_text(f'\r\n*** ERROR: {exc}\r\n')
            return b''  # TERM 0 uses local echo; TERM 1 waits for peer credit.
        if self._terminal_discard:
            if b == 13:
                self._terminal_discard = False
                return b"\r\n*** ERROR: command line too long\r\n" + PROMPT.encode()
            return b""
        if b == 10:                                  # <LF> ignored on input [5.1]
            return b""
        if b == 13:
            line, self._line[:] = bytes(self._line), b""
            was_converse = self._terminal_converse
            answer = self._command(line.decode("latin-1"))
            self._terminal_command = self._terminal_converse and answer.startswith(b'*** ERROR:')
            prompt = (not self._terminal_converse or self._terminal_command) and not (
                was_converse and not self._terminal_converse and self.channel(self.ptchn).pending())
            return b'\r\n'+answer+(PROMPT.encode() if prompt else b'')
        if b == 8:
            if self._line:
                del self._line[-1]
                return b"\b \b"
            return b""
        if len(self._line) >= 4096:
            self._line.clear()
            self._terminal_discard = True
            return b""
        self._line.append(b)
        return bytes((b,)) if 32 <= b < 127 else b""

    def _command(self, line: str) -> bytes:
        # "The command that switches a TNC/PTC into hostmode is <ESC>JHOST4<CR>"
        # [10.9.6]. ptc-go sends the bare word, so both forms have to read.
        word, _, arg = line.strip().lstrip("\x1b").partition(" ")
        arg = arg.strip()
        if not word:
            return b""
        name = self._resolve(word)
        if name is None:
            if word.isascii() and all(32 <= ord(c) < 127 for c in word):
                return b'*** ERROR: unsupported command\r\n'
            # Unreadable input -- a stray hostmode frame, line noise. The host is
            # mid-handshake; answering with an error would only confuse it.
            return b""
        if name == "JHOST":
            # JHOST4 and JHOST 4 both occur. 1 is plain WA8DED hostmode, 4 and 5
            # the CRC one [10.4.6]; 5 differs only in a FAX channel we do not
            # have, so it is served as 4 [unknowns.HOST_JHOST5].
            param = word[5:] or arg
            if param not in ('0', '1', '4', '5') or word[5:] and arg:
                return b'*** ERROR: supported host modes are 0, 1, 4 and 5\r\n'
            if param in ("1", "4", "5"):
                if self._attachment_started:
                    if self._owner is not None and self._owner.in_operation:
                        self._owner.request('abort')
                        return b'*** ERROR: HOSTMODE REENTRY WAITS FOR ARQ OPERATION\r\n'
                    self.attachment_lost(reentry=True)
                self._attachment_started = True
                self.hostmode = True
                self._retire_typeahead('hostmode entry')
                self._terminal_converse = self._terminal_command = False
                self._modem.reset(crc=param != "1")   # [10.9.6]
                self.settings["%M"] = "0"            # reset at hostmode start [10.4.32]
                self.channel(0).rx += BANNER.encode("latin-1")
            return b""
        if name == "QUIT":
            return b"*** ERROR: no submenu active\r\n"   # already in the main menu
        if name == "VERSION":
            return hostmode.host_text(f"*** {self._version()}\r\n")
        if name == 'LICENSE':
            # PTC-IIIusb 4.1 6.46: P3 is always enabled; this command has
            # no argument and returns a dummy string. Use the manual's example
            # for this declared emulation, never an installed key or agreement.
            if arg:
                return b'*** ERROR: LICENSE takes no argument\r\n'
            return b'LICENSE: 010000141714CB53 ABCDEFGHIJKL\r\n'
        if name == "RESTART":
            self.settings["%M"] = "0"
            return BANNER.encode("latin-1")
        if name == "CONNECT":
            if not self.contact_ready():
                return b"*** ERROR: previous contact output not retired\r\n"
            return self._call(arg)
        if name == "DISCONNECT":               # [6.37], and DD [6.34]
            try:
                self._request_host('disconnect')
            except ValueError as exc:
                return hostmode.host_text(f'*** ERROR: {exc}\r\n')
            return b""
        if name == "DD":
            self._request_host('abort')
            return b""
        if name == "UNPROTO":
            try:
                self._terminal_converse = self._unproto(arg) or self._terminal_converse
            except ValueError as exc:
                return hostmode.host_text(f"*** ERROR: {exc}\r\n")
            return b""
        if name == "CLR":
            self._retire_typeahead('terminal CLR')
            self.arq.clear_unsent()
            return b""
        if name == "WITHDRAW":
            self._retire_typeahead('terminal WITHDRAW')
            try:
                self._request_host('withdraw')
            except ValueError as exc:
                return hostmode.host_text(f'*** ERROR: {exc}\r\n')
            return b""
        if name in ('PR', 'PAC'):
            return b'*** ERROR: packet personality is not implemented on this endpoint\r\n'
        if name == 'PT':
            if arg:
                return b'*** ERROR: PT takes no argument\r\n'
            return b""
        if name == 'TRX':
            # Express disables the internal scanner and dump path at startup.
            # Neither is the station's independently owned radio/scanner.
            match = re.fullmatch(r'([A-Z]+)\s*0', arg.upper())
            command = match[1] if match else ''
            if command and 'SCAN'.startswith(command):
                self.settings['TRX_SCAN'] = '0'
            elif command.startswith('DU') and 'DUMP'.startswith(command):
                self.settings['TRX_DUMP'] = '0'
            else:
                return b'*** ERROR: only TRX SCAN 0 and TRX DUMP 0 are supported\r\n'
            return b''
        if arg:
            try:
                self._store(name, arg)
            except ValueError as exc:
                return hostmode.host_text(f"*** ERROR: {exc}\r\n")
            return b""
        if name in ('CWSPEED', 'CSDELAY') and name not in self.settings:
            return f'*** ERROR: {name} is not supported by this transmitter\r\n'.encode('ascii')
        if name in ('DATE', 'TIME'):
            value = self._calendar_now().strftime('%d.%m.%y' if name == 'DATE' else '%H:%M:%S')
            return f'*** {name}: {value}\r\n'.encode('ascii')
        return hostmode.host_text(f"*** {name}: {self.settings.get(name, '0')}\r\n")

    def _call(self, arg: str) -> bytes:
        """Terminal `C [%|!]CALL`, and a bare `C` re-dials [PTC-IIIusb 4.1 §6.22]."""
        try:
            self._request_host('connect', self.mycall, arg.split()[0] if arg else "")
        except ValueError as exc:
            return hostmode.host_text(f"*** ERROR: {exc}\r\n")
        self._terminal_converse = True
        # The manual prints the operator it took -- "(ROBUST CONNECT)" is its
        # wording; the longpath marker follows its shape.
        marker = {"robust": " (ROBUST CONNECT)", "longpath": " (LONGPATH)"}
        return hostmode.host_text(f"*** NOW CALLING {self.arq.dxcall}"
                                  f"{marker.get(self.arq.connect_variant, '')}\r\n")

    def _store(self, name: str, arg: str) -> None:
        """Validate and apply effective settings before recording readback."""
        if name == "MYAUX":
            calls = arg.upper().replace(",", " ").split()
            for call in calls:
                pactor1.address_image(call)
                pactor1.call_b_bytes(call)
            arg = ",".join(dict.fromkeys(calls))
        if name in _DISABLED_SETTINGS and arg != '0':
            raise ValueError(f'{name} supports the disabled profile only')
        if name == 'CWID':
            arg = host_cwid.parse(arg)
            if (arg != self.settings['CWID'] and (
                    self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                    or self._owner is not None and self._owner.contact_active)):
                raise ValueError('CWID changes require an idle contact')
            if arg == '4 2':
                validate_call(self.mycall, 'PTC CWID MYCALL')
                if int(self.settings.get('CWSPEED', '160')) > 100:
                    raise ValueError('CWID requires CWSpeed at most 100 letters/minute')
        if name == 'MYCALL' and self.settings['CWID'] == '4 2':
            validate_call(arg, 'PTC CWID MYCALL')
            if ((self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                 or self._owner is not None and self._owner.contact_active)
                    and arg.upper() != self.mycall):
                raise ValueError('CWID identity changes require an idle contact')
        if name == 'CWSPEED' and self.settings['CWID'] == '4 2' and int(arg) > 100:
            raise ValueError('CWID requires CWSpeed at most 100 letters/minute')
        if name == 'TONES' and arg != '4':
            raise ValueError('the native transmitter supports TONES 4 only')
        if name in ('MARK', 'SPACE', 'BRIGHTN'):
            low, high = (0, 7) if name == 'BRIGHTN' else (300, 2700)
            if not arg.isascii() or not arg.isdecimal() or not low <= int(arg) <= high:
                raise ValueError(f'{name} must be {low}..{high}')
            # MARK/SPACE are saved parameters used only by TONES 2 [6.54/6.88].
            # TONES 4 fixes the actual pair. BRightn has no function on IIIusb
            # [6.16]; 0 is the retained consumer startup compatibility value.
            arg = str(int(arg))
        if name == 'AES' and arg != '0':
            raise ValueError('AES encryption is not implemented')
        if name == 'PDUPLEX' and arg not in ('0', '1'):
            raise ValueError('PDUPLEX must be 0 or 1')
        if name == 'TERM':
            if arg not in ('0', '1'):
                raise ValueError('supported terminal modes are TERM 0 and TERM 1')
        if name in ('ESCCHR', 'BKCHR', 'CHOCHR', 'QRTCHR'):
            value = int(arg)
            if not 1 <= value <= 127 or (name in ('BKCHR','CHOCHR') and value in (8,13,32,30,17,19)):
                raise ValueError('invalid terminal control character')
            for other in ('ESCCHR', 'BKCHR', 'CHOCHR', 'QRTCHR'):
                if other != name and {other, name} != {'BKCHR','CHOCHR'} and value == int(self.settings[other]):
                    raise ValueError('terminal control characters conflict')
            arg = str(value)
        validate = getattr(self.peer, 'validate_host_setting', None)
        if validate is not None:
            validate(name, arg)
        if name in ('DATE', 'TIME'):
            arg = self._set_calendar(name, arg)
        if name == 'PDTIMER':
            # The link's own timer, not a transmitter control, and the manual
            # sets no idle-channel condition on it [6.68].
            if not 2 <= int(arg) <= 30:
                raise ValueError('PDTIMER must be 2..30')
            arg = str(int(arg))
        if name in ('FSKAMPL', 'PSKAMPL', 'TXDELAY', 'CWSPEED', 'CSDELAY'):
            value = int(arg)
            low, high = {'TXDELAY': (1, 31), 'CSDELAY': (1, 31),
                         'CWSPEED': (40, 1200)}.get(name, (30, 3000))
            if not low <= value <= high:
                raise ValueError(f'{name} must be {low}..{high}')
            arg = str(value)
            if (self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                    and arg != self.settings.get(name)):
                raise ValueError(f'{name} changes require an idle channel')
            if (name == 'CSDELAY' and self._owner is not None and self._owner.contact_active
                    and arg != self.settings.get(name)):
                raise ValueError('CSDelay changes require an idle contact')
            if self.peer is not None:
                apply = getattr(self.peer, 'set_host_control', None)
                if apply is None:
                    raise ValueError(f'{name} is not supported by this transmitter')
                apply(name, value)
        if name == 'MAXERROR':
            value = int(arg)
            if not 30 <= value <= 255:
                raise ValueError('MAXError must be 30..255')
            if (self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                    and value != self.arq.cfg.host_error_limit):
                raise ValueError('MAXError changes require an idle channel')
            self.arq.cfg = replace(self.arq.cfg, host_error_limit=value)
            arg = str(value)
        if name == "PTCHN":
            if not 1 <= int(arg) <= 31:
                raise ValueError("PTChn must be 1..31")
            if int(arg) != self.ptchn and (self.arq.state not in
                    (State.DISCONNECTED, State.LISTENING) or not self.contact_ready()):
                raise ValueError("channel has an active contact or unread output")
        if name == "MODE":
            if arg not in ('0', '1', '2'):
                raise ValueError('MODE must be 0, 1 or 2')
            if (self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                    and arg != self.settings.get('MODE', '0')):
                raise ValueError('MODE changes require an idle channel')
        if name == 'ENTRYTYPE' and arg not in ('4', '6'):
            raise ValueError('ENTRYType must be 4 or 6')
        if name == "MYLEVEL":
            if not 1 <= int(arg) <= 4:
                raise ValueError("MYLevel must be 1..4")
            if (self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                    and arg != self.settings.get("MYLEVEL")):
                raise ValueError("MYLevel changes require an idle channel")
        if name in ("CONTYPE", "CONINTEGRITY"):
            # Validated by the config's own rules, and before it is stored: a
            # value the ARQ refuses is one the host never gets told we took.
            self.arq.cfg = replace(self.arq.cfg, **{name.lower(): int(arg)})
        if name == "LISTEN":
            self.set_listen(arg != "0")
        if name == "STATUS":
            # BPQ32's init script opens with STATUS 2 and its driver says outright
            # that automatic status must be enabled for it [6.90, 10.6.1].
            self.autostatus = arg.strip() == "2"
        self.settings[name] = arg.upper() if name == "MYCALL" else arg

    def _resolve(self, word: str) -> Optional[str]:
        """Map a possibly-abbreviated command word to its canonical upper-case name."""
        if not word.isascii() or not word.replace("%", "").replace("@", "").isalnum():
            return None
        w = word.upper()
        if w.startswith("JHOST"):
            return "JHOST"
        for canon, abbrev in _ABBREV.items():
            if canon.startswith(w) and w.startswith(abbrev):
                return canon
        return None

    def _version(self) -> str:
        return f"SCS PTC-IIIusb Firmware {FIRMWARE} BIOS {BIOS}"

    # ==================================================================== #
    # Hostmode -- channel dispatch
    # ==================================================================== #
    def _dispatch(self, pkt: hostmode.Packet) -> bytes:
        # JHOST0 hands the port back to the terminal parser from any channel, so
        # a client that reconnects can re-run its whole open sequence [10.2].
        if pkt.is_command and pkt.text.strip().upper() == "JHOST0":
            self.hostmode = False
            self._terminal_converse = self.arq.state in (State.CONNECTING, State.CONNECTED, State.DISCONNECTING)
            self._terminal_command = False
            return hostmode.reply(pkt.channel, hostmode.OK)
        if (pkt.is_command and pkt.channel in (0, self.ptchn)
                and pkt.text.strip().upper().startswith('AES')):
            # Trimode sends the full terminal verb directly in hostmode. It
            # must not become WA8DED setting A with the argument "ES 0".
            return self._setting(pkt.channel, 'AES', pkt.text.strip()[3:].strip())
        if pkt.channel == 255:
            if not pkt.is_command or pkt.text.strip().upper() != 'G':
                return hostmode.reply_text(255, hostmode.FAIL, 'EXPECTED G')
            return self._poll_all()
        if pkt.channel == 254:
            return self._status(pkt)
        if pkt.channel == self.ptchn:
            return self._pactor(pkt)
        return self._other(pkt)

    def _poll_all(self) -> bytes:
        """Extended hostmode: which channels have something waiting [10.5]."""
        live = [n for n, ch in sorted(self._channels.items()) if ch.pending()]
        # Auto status is triggered by a change in byte 1 or byte 3 [10.6] -- the
        # PACTOR level in byte 2 moving on an upgrade is not a status change.
        cur, last = self._status_bytes(), self._laststatus
        if self.autostatus and (last is None or (cur[0], cur[2]) != (last[0], last[2])):
            live.append(254)
        return hostmode.reply(255, hostmode.MSG, bytes(n + 1 for n in live))

    def _status(self, pkt: hostmode.Packet) -> bytes:
        """Status channel: G[0..3] returns that many status bytes plus one [10.6]."""
        text = pkt.text.strip().upper()
        arg = text[1:].strip()
        if not pkt.is_command or not text.startswith('G') or arg not in ('', '0', '1', '2', '3'):
            return hostmode.reply_text(254, hostmode.FAIL, 'EXPECTED G0..G3')
        n = int(arg or '0') + 1
        self._laststatus = self._status_bytes()
        return hostmode.reply(254, hostmode.DATA, self._laststatus[:n])

    def _answering_contact(self) -> bool:
        # KA3ZAI 12-11 2047Z: a contact held for a call being answered is busy;
        # NC3Z 12-17: the same contact after our own teardown is not a new call.
        owner = self._owner
        return (owner is not None and owner.contact_active
                and getattr(owner, 'contacts', None) != self._ended_contact)

    def _status_bytes(self) -> bytes:
        """The four status bytes of manual 10.6, byte 1 built per 6.90."""
        connected = (self.arq.state in (State.CONNECTED, State.DISCONNECTING)
                     and not self._robust_link_owed)
        if self.unproto_job is not None:
            mode, status = 0b100, (0b010 if self.unproto_job.data else 0b011)  # PACTOR-FEC
        elif (self.arq.state == State.CONNECTING or self._robust_link_owed
              or not connected and self._answering_contact()):
            # A call being answered is ARQ setup before the ARQ links.
            mode, status = 0b010, 0b110                     # PACTOR-ARQ, SYNCH
        elif connected:
            mode, status = 0b010, (0b010 if self._txbuf else 0b011)   # TRAFFIC/IDLE
        elif self.listening:
            mode, status = 0b110, 0b111                     # LISTEN
        elif self.busy_until is not None and self._time.monotonic() < self.busy_until:
            # "An occupied HF channel is indicated by a status value of 247 ...
            # only given in the STBY condition, and not in Listen mode" [6.90],
            # which is what a scanning client holds its transmission off.
            mode, status = 0b111, 0b111                     # Channel-Busy
        else:
            mode, status = 0b000, 0b111                     # STANDBY / IGNORE
        direction = 0b1000 if connected and self.arq.role == ISS or self.unproto_job is not None else 0
        # Byte 2 is the PACTOR level the link is actually running at, which is 1
        # until it upgrades. Reporting 3 for a PACTOR-1 link told the host the one
        # thing about the session it could not see for itself, wrongly.
        level = int(self.protocol[-1]) if connected else 0
        # Byte 3 has to be derived the same way. The ARQ's stored speed level
        # survives a fallback (`arq.PactorArq.speed_level` says so), and a link
        # that fell back to PACTOR-1 -- which `fall_back` makes routine -- kept
        # reporting the PACTOR-3 entry level it was no longer running at.
        sl = (P1_SPEED_LEVEL if self.protocol is Protocol.PACTOR1
              else self.arq.speed_level - 1)
        return bytes((0x80 | mode << 4 | direction | status,
                      level,
                      sl if connected else 0,
                      self._df()))

    def _df(self) -> int:
        """Byte 4, the receive offset from 1500 Hz as SCS's modem reports it:
        int8(f - 1500) across 1373..1627 Hz and -128 outside it.
        -128 is also the manual's "no estimate yet" [10.6], which is what a
        receiver that has measured nothing reports."""
        f = getattr(getattr(self.peer, "sessrx", None), "receive_centre_hz", None)
        if f is None and self.arq.answering and self.called_by is not None:
            f = spec.CENTER_FREQ_HZ + self.called_by.offset_hz
        if f is None or not 1373 <= f <= 1627:
            return 0x80
        return int(f - spec.CENTER_FREQ_HZ) & 0xFF

    def _other(self, pkt: hostmode.Packet) -> bytes:
        """Any channel that is not the PACTOR one: idle Packet-Radio channels."""
        if pkt.channel == TRX_CHANNEL and not pkt.is_command:
            # There is no transceiver behind this port, and answering OK to CAT
            # bytes we then drop is the one answer a host cannot recover from
            # [10.7, unknowns.HOST_TRX_CHANNEL].
            return hostmode.reply(pkt.channel, hostmode.FAIL)
        if not pkt.is_command:
            return hostmode.reply_text(pkt.channel, hostmode.FAIL, "NO PAYLOAD CHANNEL")
        text = pkt.text.strip()
        verb, arg = _split_command(text)
        if verb == "G":
            return self._get(pkt.channel, text)
        if verb == "L":
            return self._answer_link_status(pkt.channel, arg)
        if verb == "I":
            return self._callsign(pkt.channel, arg)
        if verb in ("C", "D", "DD"):
            return hostmode.reply(pkt.channel, hostmode.OK)   # no link on this channel
        return self._setting(pkt.channel, verb, arg)

    # -- the PACTOR channel ----------------------------------------------
    def _pactor(self, pkt: hostmode.Packet) -> bytes:
        ch = pkt.channel
        if not pkt.is_command and self.unproto_job is not None:
            try:
                self._admit_unproto(pkt.data)
            except ValueError as exc:
                return hostmode.reply_text(ch, hostmode.FAIL, str(exc))
            return hostmode.reply(ch, hostmode.OK)
        if not pkt.is_command:
            if (self.arq.state != State.CONNECTED
                    or self.arq._qrt_pending and not self._disconnect_asked
                    or self.arq._p3_app_failed or self.host_output_failure
                    or self._owner is not None and not self._owner.admitting_data):
                return hostmode.reply_text(ch, hostmode.FAIL, "CHANNEL NOT ACCEPTING DATA")
            if self.arq.payload_ledger.pending + len(pkt.data) > 65536:
                return hostmode.reply_text(ch, hostmode.FAIL, "TRANSMIT BUFFER FULL")
            if not self.arq.on_host_data(pkt.data, before_qrt=self._disconnect_asked):
                return hostmode.reply_text(ch, hostmode.FAIL, "CHANNEL NOT ACCEPTING DATA")
            self.p3_host_data_active = bool(pkt.data) or self.p3_host_data_active
            return hostmode.reply(ch, hostmode.OK)

        text = pkt.text.strip()
        if text.startswith("#"):
            # BPQ32's SCS driver calls this "a hidden feature where you can send
            # any normal mode command in host mode by preceding it with a #", and
            # sends its dirty disconnect and its MYLevel that way.
            response = self._command(text[1:])
            if response.startswith(b"*** ERROR:"):
                return hostmode.reply(ch, hostmode.FAIL, response.rstrip(b"\r\n"))
            return hostmode.reply(ch, hostmode.OK)

        verb, arg = _split_command(text)
        if verb == "G":
            return self._get(ch, text)
        if verb == "L":
            return self._answer_link_status(ch, arg)
        if verb == "C":
            if self.arq.state in (State.CONNECTED, State.DISCONNECTING):
                return hostmode.reply_text(ch, hostmode.FAIL,
                                           "CHANNEL ALREADY CONNECTED")
            if not self.contact_ready():
                return hostmode.reply_text(ch, hostmode.FAIL, "PREVIOUS CONTACT OUTPUT NOT RETIRED")
            try:
                self._request_host('connect', self.call_for(ch),
                                         arg.split()[0] if arg else "")
            except ValueError as exc:
                return hostmode.reply_text(ch, hostmode.FAIL, str(exc))
            return hostmode.reply(ch, hostmode.OK)
        if verb == "DD":
            # Not in chapter 10, but ptc-go's forceDisconnect sends exactly this
            # and BPQ32 sends `#DD`, so the verb stays
            # [unknowns.HOST_UNDOCUMENTED_COMMANDS].
            return self._host_control(ch, 'abort')
        if verb == "D":
            # "If the Disconnect command is given twice, one after the other,
            # then the link is broken immediately" [10.4.2]. "One after the
            # other" is per link, not per packet: every client polls G and L
            # between its commands, so spending the first D on a poll would put
            # the hard break out of reach of the clients it is there for.
            # A D that finds no link closed nothing, so it is not the first of
            # two: Pat's D can land just after the far end's QRT, and armed
            # here it made the next link's first D a hard break.
            live = self.arq.state in (State.CONNECTED, State.DISCONNECTING)
            response = self._host_control(ch, 'abort' if self._disconnect_asked else 'disconnect')
            if live and response == hostmode.reply(ch, hostmode.OK):
                self._disconnect_asked = True
            return response
        if verb == "I":
            return self._callsign(ch, arg)
        if verb == "U":
            try:
                self._unproto(arg)
            except ValueError as exc:
                return hostmode.reply_text(ch, hostmode.FAIL, str(exc))
            return hostmode.reply(ch, hostmode.OK)
        if verb == "V":
            return hostmode.reply_text(ch, hostmode.MSG, self._version())
        if verb == "@B":
            return hostmode.reply_text(ch, hostmode.MSG, "65536")
        if verb.startswith("%"):
            return self._percent(ch, text)
        return self._setting(ch, verb, arg)

    def _percent(self, ch: int, text: str) -> bytes:
        code, arg = text[1:2].upper(), text[2:].strip()
        if code == "V":
            return hostmode.reply_text(ch, hostmode.MSG, f"{FIRMWARE} {BIOS}")
        if code == "T":
            if arg:
                self._sent_base = self.sent_total
            return hostmode.reply_text(ch, hostmode.MSG,
                                       str(self.sent_total - self._sent_base))
        if code == "L":
            if not arg:
                return hostmode.reply_text(ch, hostmode.MSG,
                                           self.settings.get("LISTEN", "1"))
            self.set_listen(arg != "0")
            return hostmode.reply(ch, hostmode.OK)
        if code == "B":
            return hostmode.reply_text(ch, hostmode.MSG, "SCS - DSP MULTI MODEM 1200")
        if code == "W":
            # Scan sync [10.4.37]: 1 = safe to retune, and the answer itself is
            # the promise -- the WAIT state it enters takes no call for ten
            # seconds, whether %W1 releases it or the state lapses on its own.
            if arg == "1":
                self.release_wait()
                return hostmode.reply_text(ch, hostmode.MSG, "")
            free = self.enter_wait()
            if free:
                self._wait_reply_key = self._modem.response_key
            return hostmode.reply_text(ch, hostmode.MSG, "1" if free else "0")
        if code == "M":
            if not arg:
                return hostmode.reply_text(ch, hostmode.MSG,
                                           self.settings.get("%M", "0"))
            if arg not in ("0", "1"):
                return hostmode.reply_text(ch, hostmode.FAIL, "1")
            if arg == "0" and self.channel(ch).echo:
                return hostmode.reply_text(ch, hostmode.FAIL, "SENT ECHO STILL PENDING")
            self.settings["%M"] = arg
            return hostmode.reply(ch, hostmode.OK)
        if code == "C":
            self.arq.clear_unsent()
            return hostmode.reply(ch, hostmode.OK)
        # Changeover [PTC hostmode manual]: %O reverses the link either way -- it
        # breaks in when receiving, and hands over when the transmit buffer has
        # been sent and confirmed. %I only breaks in (IRS only), %Q only hands
        # over: it puts an over token at the end of the transmit buffer and never
        # breaks in.
        if code == "O":
            return self._host_control(ch, 'changeover')
        if code == "I":
            return self._host_control(ch, 'breakin')
        if code == "Q":
            return self._host_control(ch, 'over')
        return hostmode.reply_text(ch, hostmode.FAIL, 'UNSUPPORTED COMMAND')

    def _answer_link_status(self, ch: int, arg: str) -> bytes:
        """L, for the channel in the argument or the one the packet arrived on.

        10.4.8 gives L a channel parameter; the WA8DED guide sends a bare L to
        the channel of interest. ptc-go and BPQ32 both send the bare form, and
        this tree's own client sends `L <ch>` on channel 0, so both must read.
        """
        target = int(arg) if arg.isdigit() else ch
        if target == self.ptchn:
            return hostmode.reply_text(ch, hostmode.MSG, self._link_status())
        chan = self._channels.get(target)
        waiting = (len(chan.link), math.ceil(len(chan.rx) / hostmode.MAX_DATA)) \
            if chan else (0, 0)
        # "Only items a and b are displayed for channel 0" [WA8DED guide].
        fields = waiting if target == 0 else waiting + (0, 0, 0, LINK_DISCONNECTED)
        return hostmode.reply_text(ch, hostmode.MSG, " ".join(str(v) for v in fields))

    def _callsign(self, ch: int, arg: str) -> bytes:
        """I, the station callsign, which is set per channel [10.4.5]."""
        if not arg:
            return hostmode.reply_text(ch, hostmode.MSG, self.call_for(ch))
        if self.settings['CWID'] == '4 2':
            try:
                validate_call(arg, 'PTC CWID MYCALL')
                if ((self.arq.state not in (State.DISCONNECTED, State.LISTENING)
                     or self._owner is not None and self._owner.contact_active)
                        and arg.upper() != self.call_for(ch)):
                    raise ValueError('CWID identity changes require an idle contact')
                validate = getattr(self.peer, 'validate_host_setting', None)
                if validate is not None:
                    validate('MYCALL', arg)
            except ValueError as exc:
                return hostmode.reply_text(ch, hostmode.FAIL, str(exc))
        if ch == 0:
            self.settings["MYCALL"] = arg.upper()
        else:
            self._callsigns[ch] = arg.upper()
        return hostmode.reply(ch, hostmode.OK)

    def _setting(self, ch: int, verb: str, arg: str) -> bytes:
        """Only implemented host parameters may enter the settings map.

        "If the command is successful and returns information (like any command
        without an argument), a code 1 transmission will be the reply" [WA8DED
        guide]; every hostmode parameter in 10.4 is documented with such a
        read-back form.
        """
        # M N disables AX.25 monitoring in the consumer startup. This PACTOR
        # personality has no packet monitor; enabling filters is unsupported.
        # The M vocabulary is documented separately from terminal commands
        # [10.4.9]; a generic one-letter store invents unsupported effects.
        if verb == 'M':
            if not arg:
                return hostmode.reply_text(ch, hostmode.MSG, 'N')
            if arg.upper() == 'N':
                return hostmode.reply(ch, hostmode.OK)
        if verb != 'AES':
            return hostmode.reply_text(ch, hostmode.FAIL, 'UNSUPPORTED PARAMETER')
        if not arg:
            return hostmode.reply_text(ch, hostmode.MSG, self.settings['AES'])
        try:
            self._store(verb, arg)
        except ValueError as exc:
            return hostmode.reply_text(ch, hostmode.FAIL, str(exc))
        return hostmode.reply(ch, hostmode.OK)

    def _get(self, ch: int, text: str) -> bytes:
        """Establishment precedes payload; retirement follows RX and echo."""
        arg = text[1:].strip()
        chan = self.channel(ch)
        if (chan.link and arg != "0" and not (
                isinstance(chan.link[0], _TerminalEvent) and (chan.rx or chan.echo))):
            event = chan.link.pop(0)
            if not chan.pending():
                self.host_output_deadline = None
            return hostmode.reply_text(ch, hostmode.LINK, event)
        if chan.rx and arg != "1":
            n = min(len(chan.rx), hostmode.MAX_DATA)
            blob, chan.rx[:] = bytes(chan.rx[:n]), chan.rx[n:]
            return hostmode.reply(ch, hostmode.DATA, blob)
        if chan.echo and arg != "1":
            n = min(len(chan.echo), hostmode.MAX_DATA)
            blob, chan.echo[:] = bytes(chan.echo[:n]), chan.echo[n:]
            return hostmode.reply(ch, hostmode.SENT_ECHO, blob)
        if chan.heard and self.arq.state not in (State.DISCONNECTED, State.LISTENING):
            chan.heard.clear()          # never delivered as a contact's text
        if chan.heard and arg != "1":
            n = min(len(chan.heard), hostmode.MAX_DATA)
            blob, chan.heard[:] = bytes(chan.heard[:n]), chan.heard[n:]
            return hostmode.reply(ch, hostmode.DATA, blob)
        return hostmode.reply(ch, hostmode.OK)

    def contact_ready(self) -> bool:
        return (not self.channel(self.ptchn).contact_output() and not self.host_output_failure
                and not self._terminal_pending)

    def _admit_terminal(self, blob):
        if self.unproto_job is not None:
            return self._admit_unproto(blob)
        # QRTChr closes "at the end of the transmitted text" [6.77]; what is
        # typed after it is not part of that text.
        if (self.host_output_failure or self.arq._qrt_pending or self.arq._p3_app_failed
                or self._owner is not None and not self._owner.admitting_data):
            raise ValueError('CHANNEL NOT ACCEPTING DATA')
        if len(self._terminal_pending)+self.arq.payload_ledger.pending+len(blob) > 65536:
            raise ValueError('TRANSMIT BUFFER FULL')
        if self.arq.state == State.CONNECTING:
            self._terminal_pending += blob
        elif self.arq.state == State.CONNECTED and self.arq.on_host_data(blob):
            self.p3_host_data_active = bool(blob) or self.p3_host_data_active
        else:
            raise ValueError('CHANNEL NOT ACCEPTING DATA')

    def _retire_typeahead(self, reason):
        if self._terminal_pending:
            self.terminal_retired.append(dict(remote=self.arq.dxcall, original=bytes(self._terminal_pending), reason=reason))
            self.log(f'{len(self._terminal_pending)} terminal typeahead bytes retained without delivery credit: {reason}')
            self._terminal_pending.clear()

    def payload_confirmed(self, blob: bytes) -> None:
        self.sent_total += len(blob)
        if ((self.hostmode and self.settings.get("%M", "0") == "1")
                or (not self.hostmode and self.settings['TERM'] == '1')):
            self._queue_host_output(self.channel(self.ptchn).echo, blob)

    def wire_confirmed(self, n: int) -> None:
        self.wire_sent_total += n

    def _queue_host_output(self, queue: bytearray, blob: bytes) -> None:
        chan = self.channel(self.ptchn)
        limit = self.host_output_limit
        if not self.hostmode and self.settings['TERM'] == '0' and (self._line or self._terminal_command):
            limit = min(limit, 2000)  # SCS 4.1 6.92 command-input receive hold
        if (self.host_output_failure
                or len(chan.rx) + len(chan.echo) + len(blob) > limit):
            self.host_output_failure = self.host_output_failure or "HOST OUTPUT OVERFLOW"
            self.log(f"{self.host_output_failure}: {len(blob)} output bytes retired")
            if self.arq.state in (State.CONNECTED, State.CONNECTING, State.DISCONNECTING):
                # A settlement/delivery callback runs inside an ARQ transition.
                # Retire the link at the next owner servicing boundary instead
                # of clearing its inflight packet out from under that transition.
                self._host_output_abort_pending = True
            return
        queue += blob

    def drain_terminal_output(self) -> bytes:
        """Return one bounded asynchronous output item on the modem owner.

        The serial endpoint services this without waiting for input or ticking
        ARQ. TERM 0 pauses received text during command entry. Establishment
        precedes payload; final link text follows all RX and confirmed echo.
        Hostmode output remains exclusively polled through its G commands.
        """
        self._check_owner()
        if self.hostmode or self.settings['TERM'] == '0' and (self._line or self._terminal_command):
            return b''
        chan = self.channel(self.ptchn)
        if chan.link and not isinstance(chan.link[0], _TerminalEvent):
            return hostmode.host_text('\r\n'+chan.link.pop(0)+'\r\n')
        if chan.heard and self.arq.state not in (State.DISCONNECTED, State.LISTENING):
            chan.heard.clear()
        for queue in (chan.rx, chan.echo, chan.heard):
            if queue:
                data = bytes(queue[:4096])
                del queue[:4096]
                if not chan.pending():
                    self.host_output_deadline = None
                return data
        if chan.link:
            event = chan.link.pop(0)
            if not chan.pending():
                self.host_output_deadline = None
            return hostmode.host_text('\r\n'+event+'\r\n'+PROMPT)
        self.host_output_deadline = None
        return b''

    def _admit_typeahead(self) -> None:
        """Hand text typed while the link was being set up to the link, once it is up."""
        if (self.arq.state == State.CONNECTED and self._terminal_pending
                and not self._robust_link_owed and not self.host_output_failure and not self.arq._qrt_pending
                and not self.arq._p3_app_failed
                and (self._owner is None or self._owner.admitting_data)):
            pending = bytes(self._terminal_pending)
            if self.arq.on_host_data(pending):
                self._terminal_pending.clear()
                self.p3_host_data_active = True

    def service_host_output(self) -> None:
        """Owner-clock servicing: a stopped poller never retains RF state."""
        self._check_owner()
        if self.wait_until is not None and self._time.monotonic() >= self.wait_until:
            self.release_wait()
        if (self.unproto_job is not None and not self.unproto_job.closed
                and self._time.monotonic() - self._unproto_input_at >= self.UNPROTO_IDLE_S):
            self.unproto_job.closed = True
        self.service_cipher()
        self._admit_typeahead()
        if self._host_output_abort_pending:
            self._host_output_abort_pending = False
            # Standing rule "never fix a stall by disconnecting": a local
            # output fault is no operator command or P1 MAXErr (section 7).
            # No stock tape authorizes closing a decoding peer on this fault.
            if (self.protocol != Protocol.PACTOR1 or self.arq.state != State.CONNECTED
                    or self.arq._qrt_pending or self.arq.p1_link_lost):
                self._request_host('abort')
        if (self.host_output_deadline is not None
                and self._time.monotonic() >= self.host_output_deadline
                and self.channel(self.ptchn).pending()):
            if not self.host_output_failure:
                self.host_output_failure = "HOST OUTPUT DRAIN TIMEOUT"
                self.log(self.host_output_failure)
            self.host_output_deadline = None

    # -- payload cipher ---------------------------------------------------
    def use_cipher(self, modes: str, regulatory: str = "") -> None:
        """Take the station's `answer_cipher_modes`. An installed provider is
        loaded here, before any call, because loading can take seconds."""
        self.regulatory = regulatory
        self._cipher_allowed = modes != "none"
        self._cipher_provider = CIPHER.provider()

    def cipher_ceiling(self, mycall: str, dxcall: str, *, calling: bool = True) -> int:
        """The PACTOR level that an installed cipher keeps a link to."""
        if not self._cipher_allowed or self._cipher_provider is None:
            return 4
        try:
            return int(self._cipher_provider.ceiling(
                CIPHER.LinkContext(mycall, dxcall, True) if calling
                else CIPHER.LinkContext(dxcall, mycall, False)))
        except Exception:
            return 1                    # `open` fails too, says why, and ends the link

    def dial_cipher(self, mycall: str, dxcall: str) -> None:
        provider = self._cipher_provider
        if isinstance(provider, CIPHER.Unusable):
            raise ValueError(provider.reason)
        link = CIPHER.LinkContext(mycall, dxcall, True)
        if provider is not None and not self._cipher_allowed:
            try:
                required = provider.required(link)
            except Exception as exc:
                raise ValueError(CIPHER.failed(exc)) from None
            if required:
                raise ValueError(NOT_ALLOWED)
        self._new_cipher(link)

    @property
    def may_encrypt(self) -> bool:
        return self._cipher_allowed and self._cipher_provider is not None

    @property
    def encrypted(self) -> bool:
        """What this station sends is encrypted, or may yet be."""
        return self.arq.cipher is not None and self.arq.cipher.active

    def withheld(self, sealed: bool) -> bool:
        """Whether a data packet must stay off the air, since its field has not
        been through the link's cipher. The link then ends."""
        if sealed or self._cipher_provider is None or self._cipher_clear:
            return False
        cipher = self.arq.cipher
        if cipher is not None:
            cipher.error = cipher.error or "a packet was not encrypted"
        elif not self._cipher_ended:
            self.cipher_lost("a packet was not encrypted")
        self._cipher_stuck = True
        return True

    def _new_cipher(self, link) -> None:
        self.arq.cipher = None
        self._cipher_clear = self._cipher_stuck = False
        self._cipher_ended = self._cipher_up = self._cipher_text = False
        self._cipher_aired = b""
        self._cipher_ceiling = 4
        if self._cipher_provider is not None:
            self._cipher_ceiling = self.cipher_ceiling(
                *((link.calling, link.called) if link.local_is_caller
                  else (link.called, link.calling)), calling=link.local_is_caller)
            if self._cipher_ceiling < 4:
                self.p4_after_first_ack = False
            self.arq.cipher = CIPHER.LinkCipher(self._cipher_provider, link, self._cipher_allowed,
                                                self._cipher_ceiling)

    def _cipher_link_up(self, dxcall: str) -> None:
        if not self._cipher_allowed and self._cipher_provider is None:
            return
        self._cipher_up = True
        if self.arq.cipher is not None:
            self.arq.cipher.up = True
        if self._cipher_provider is None:
            self.log(f"{CIPHER.settled(dxcall, '')}: no PACTOR payload cipher is installed")

    def _opened(self, ev) -> bytes | None:
        """The text of the peer's packet, or None when it cannot be read."""
        _, status, payload, _ = ev.packet
        p1 = ev.protocol == Protocol.PACTOR1
        if p1 and status & spec.STATUS_QRT:
            return payload
        arq, cipher = self.arq, self.arq.cipher
        sending = cipher.sending
        # With something still queued here, the peer has not taken our whole turn.
        # Its changeover head, read ahead of the packet, may have moved the role.
        text = cipher.open(*ev.counted_field(), turned=not arq._outbuf and (
            ev.breakin or arq.role == ISS and arq.entry_pending),
            sent=bool(self._cipher_aired) and bytes(arq._outbuf) in self._cipher_aired)
        if arq.answering and sending and not cipher.sending and arq._outbuf:
            # The caller has read the answer to its setup that is queued to be cut again.
            arq.settle_bytes(arq.lend_bytes(len(arq._outbuf)))
        if text is None:
            return b"" if status & spec.STATUS_QRT else None
        return self._field_text(text, status, ev.protocol)

    @staticmethod
    def _field_text(field, status, protocol) -> bytes:
        return (pactor1.packet_payload if protocol == Protocol.PACTOR1 else spec.field_payload)(field, status)

    def service_cipher(self) -> None:
        """Take the link's encryption a step on: ask for the turn its setup
        needs, release the text that waits for it, or end the link."""
        cipher, arq = self.arq.cipher, self.arq
        if cipher is None:
            return
        if self._cipher_text and not cipher.settled:
            cipher.progress()
        self._cipher_text = False
        mode = cipher.poll()
        if (cipher.error is None and arq.state == State.CONNECTED and self._cipher_up
                and not cipher.settled and not self._robust_link_owed):
            if mode is not None:
                self._cipher_settled(mode)
            elif not cipher.working and arq.role == ISS and not arq._over_pending:
                # What is missing can only come in the peer's turn.
                arq.on_host_over()
        # A goodbye breaks in at the next tick, so it waits while this slot's
        # packet, already answered, has yet to have its own. On a long cycle
        # counted in short ticks, any tick past the first has had it.
        if cipher.error is not None and not self._cipher_ended and (
                self.protocol is Protocol.PACTOR4 or not arq._rx_this_cycle or arq._subtick):
            self.cipher_lost(cipher.error)
        if self._cipher_stuck and self._cipher_ended:
            # What was cut again after the failure, or the half of an escape
            # left behind a packet, cannot be sealed: the goodbye goes instead.
            self._cipher_stuck = False
            arq.drop_withheld()

    def _cipher_settled(self, mode: str) -> None:
        cipher, call = self.arq.cipher, self.arq.dxcall
        if not mode:
            calls = (self.arq.mycall, call)
            try:
                if self._cipher_provider.required(CIPHER.LinkContext(
                        *(calls[::-1] if self.arq.answering else calls), not self.arq.answering)):
                    cipher.error = (NOT_ALLOWED if not self._cipher_allowed else
                                    "encryption is required, and the link is in the clear")
            except Exception as exc:
                cipher.error = CIPHER.failed(exc)
            if cipher.error is not None:
                return
        if self._cipher_allowed or mode:
            self.log(CIPHER.settled(call, mode))
        if mode and self.regulatory == "part97":
            self.log(CIPHER.part97_notice(mode, call))
        if mode and self._cipher_ceiling < int(self.settings.get("MYLEVEL", "4")):
            self.log(f"{CIPHER.NOTICE}this link stays at PACTOR-{self._cipher_ceiling} or below, "
                     "the levels the payload cipher serves")
        cipher.settled = True
        if not mode:
            self.arq.cipher, self._cipher_ceiling, self._cipher_clear = None, 4, True
        self.arq.take_waiting()

    def cipher_lost(self, why: str) -> None:
        """End a link whose encryption cannot go on."""
        self._cipher_ended = True
        message = f"{CIPHER.NOTICE}ending the link with {self.arq.dxcall}: {why}"
        self.log(message)
        if not self.hostmode and self.app is None:
            self.channel(self.ptchn).link.append(message)
        self.arq.drop_waiting()
        self.arq.requeue_unkeyed()
        self.arq.clear_unsent()
        self._request_host('disconnect')

    def attachment_lost(self, *, reentry=False) -> None:
        """Explicit output disposition on endpoint loss or hostmode reentry."""
        if self._owner is not None:
            if reentry:
                self._owner.reset()
            else:
                self._owner.retire()
            return
        self._attachment_lost_now()

    def _attachment_lost_now(self) -> None:
        self.release_wait()
        if self.arq.state in (State.CONNECTED, State.CONNECTING, State.DISCONNECTING):
            self.arq.on_host_abort()
        if any(c.pending() for c in self._channels.values()):
            self.log("attachment retired unread host output")
        self._channels.clear()
        self.host_output_deadline = self.host_output_failure = None
        self._host_output_abort_pending = False
        self.settings["%M"] = "0"
        # Neither a partial terminal command nor a CRC retransmission belongs
        # to the next attachment. JHOST reentry immediately selects its new
        # framing again; a closed serial endpoint returns to the prompt.
        self.hostmode = False
        self._attachment_started = False
        self._line.clear()
        self._terminal_discard = False
        self._retire_typeahead('attachment lost')
        self._terminal_converse = self._terminal_command = False
        self._modem.reset()

    def _link_status(self) -> str:
        """Six-field L layout, separating queued work from an actual RF offer.

        The declared PACTOR profile counts queued hostmode-sized wire chunks and one
        successfully offered payload field. An unkeyed/refused construction is
        still queued work; idle/control packets never hold host flow control.
        Exact SCS buffer allocation remains a separate stock comparison.
        """
        state = {State.CONNECTING: LINK_SETUP, State.CONNECTED: LINK_INFO,
                 State.DISCONNECTING: LINK_DISCONNECT_REQ}.get(
                     self.arq.state, LINK_DISCONNECTED)
        if state == LINK_INFO and self.setup_unconfirmed:
            state = LINK_SETUP
        chan = self.channel(self.ptchn)
        packet = self.arq._inflight
        offered = (len(packet.payload) if packet is not None and packet.sent_at_level else 0)
        unsent = math.ceil(max(0, self._txbuf-offered) / hostmode.MAX_DATA)
        if self.unproto_job is not None:
            unsent = math.ceil(len(self.unproto_job.data) / hostmode.MAX_DATA)
        unacked = int(bool(offered))
        retries = packet.retries if unacked else 0
        return " ".join(str(v) for v in (
            len(chan.link),                                    # a: link msgs waiting
            math.ceil(len(chan.rx) / hostmode.MAX_DATA),       # b: rx frames waiting
            unsent,                                            # c: not transmitted
            unacked,                                           # d: not acknowledged
            retries,                                           # e: retries
            state))                                            # f: link state

    # ==================================================================== #
    # ArqIO -- the FSM's view of us
    # ==================================================================== #
    def connect_burst(self, mycall: str, dxcall: str) -> None:
        if self._owner is not None and self._owner.defer_connect_burst(mycall, dxcall):
            return
        if self.peer is not None:
            self.peer.connect_burst(mycall, dxcall)

    def _p1_field(self, baud: int) -> None:
        """Tell the link layer how much a packet at this rate can carry."""
        self.arq.payload_bytes_override = pactor1.DATA_FIELD[baud]
        self.arq.breakin_bytes_override = pactor1.BREAKIN_FIELD[baud]

    def breakin_now(self) -> None:
        """We are about to seize the channel. [arq.ArqIO]

        Called BEFORE the field is chunked, which is the whole reason it is a
        seam of its own rather than a branch in `send_packet`: a changeover
        packet's field is 7 bytes at 100 Bd and 3 in PACTOR-3, against the 59 an
        ordinary speed-level-3 packet carries, and a chunk built to the wrong one
        is silently truncated by the renderer.

        THE LINK STAYS IN PACTOR-3 ACROSS IT.
        `placement.CHANGEOVER` is read off both directions of a real session
        rather than constructed, so the packet goes out in the protocol the link
        is in and the link stays where it is. Falling back would cost more than
        a cycle: under `p1_grant_only` the grant is the only door back
        into PACTOR-3 and `_grant_taken` has closed it, so the first changeover
        would end the session's PACTOR-3 phase for good.

        The field is three bytes whatever the speed level, because the changeover
        packet is not keyed at one -- it is two carriers and 56 rows however fast
        the traffic behind it runs.

        """
        if self.protocol is Protocol.PACTOR1:
            return
        if self.protocol is Protocol.PACTOR2:
            from . import pactor2

            self.arq.breakin_bytes_override = (
                pactor2.changeover_path(self.p2_changeover_level).crc_bytes - 3)
            return
        self.arq.breakin_bytes_override = placement.CHANGEOVER.crc_bytes - 3

    @property
    def p2_changeover_level(self) -> int:
        """The level a PACTOR-2 changeover body is coded at: the level of the
        traffic it breaks into (stock reference facts (12-12) §4.6). Ours while we send;
        the peer's last packet's while we break in, less one for every T."""
        if self.arq.role == ISS and not self.arq.unconfirmed_breakin:
            return self.arq.speed_level
        return self._p2_peer_sl

    def _p2_level_heard(self, ev) -> None:
        """Stock's breaking-in side "repeats at its level and steps down only
        on T" (§4.6): NC3Z answered Q four times and then T to every SL1 body we
        keyed into its SL2 turn, 20 m 2026-12-19."""
        if ev.kind == 'packet' and ev.packet is not None and ev.packet[3] and not ev.breakin:
            self._p2_peer_sl = ev.packet[0]
        elif ev.kind == 'cs' and ev.cs == CS_NAK and self.arq.unconfirmed_breakin:
            self._p2_peer_sl = max(1, self._p2_peer_sl - 1)
        elif (ev.kind == 'cs' and ev.cs == CS_BREAKIN and self.protocol is Protocol.PACTOR2
                and self.arq.role == ISS and not self.arq.unconfirmed_breakin):
            # The body behind this word is at our level, and is read once we have yielded.
            self._p2_peer_sl = self.arq.speed_level

    @property
    def asking_for_a_grant(self) -> bool:
        """Whether a grant is still the only way this link reaches PACTOR-3.
        [arq.ArqIO]

        NARROWER THAN "the announcement is on the air", and the September 13
        arm is why: VE3KPG was called with `--p1-grant-only`, so the 0x71 packet
        that handed the turn away on #1 came from an arm where the grant was the
        ONLY door and the announcement was the whole of the ask. Status bits 4-5
        alone do not say that. They are the default on every arm that is not
        carrying mail (`onair._arm_defaults`), including arms whose PACTOR-3
        comes from an uninvited upgrade and arms that never leave PACTOR-1 --
        and on those the hold costs a changeover nothing else in the session can
        ask for: an ISS with a drained buffer holds the link until the peer
        breaks in, and bit 6 is the only thing that invites one.

        So the hold bites exactly while `_take_grant` could still fire -- a
        grant this link would act on, with no grant taken yet -- and the other
        half of the rule lives where it belongs, on the entry packet.
        `arq.PactorArq._start_next_packet` holds the request while
        `entry_pending` stands, whatever drew the entry, so an ANNOUNCING arm
        that draws a grant keeps bit 6 down from the grant until the peer has
        read the entry.
        """
        return (self.protocol is Protocol.PACTOR1
                and (self.p1_grant_only or self.p2_announcement_pending)
                and self.p1_act_on_grant and not self.stay_in_pactor1
                and not self._grant_taken)

    @property
    def p2_announcement_pending(self) -> bool:
        """Declare P2 during setup, not over ordinary P1 fallback traffic."""
        return (self.pactor2_only and not self._p2_setup_acked
                and not self._grant_taken and Protocol.PACTOR2 not in self._ruled_out)

    def _coding_capacity(self, sl, *, breakin=False, maximum=None, long=None):
        long = self.arq.cycle_long if long is None else long
        if self.protocol == Protocol.PACTOR1:
            capacity = (pactor1.BREAKIN_FIELD if breakin else pactor1.DATA_FIELD)[self.p1_baud]
        elif self.protocol == Protocol.PACTOR2:
            from . import pactor2
            paths = (pactor2.PATHS_LONG if long
                     and hasattr(self.peer, 'send_p2_long_packet') else pactor2.PATHS)
            capacity = (pactor2.changeover_path(self.p2_changeover_level)
                        if breakin and hasattr(self.peer, 'send_p2_breakin')
                        else paths[sl-1]).crc_bytes - 3
        else:
            from . import placement
            paths = (placement.LONG_PATHS if long
                     and hasattr(self.peer, 'send_long_packet') else placement.SPEED_PATHS)
            capacity = (placement.CHANGEOVER if breakin else paths[sl]).crc_bytes - 3
        return capacity if maximum is None else min(maximum, capacity)

    def _carries_announcement(self, payload):
        # The announcement goes out as plain ASCII whatever MODE says: the
        # 0x31 packet our standalone flights were granted on. DL6MAA's tape
        # sends it Huffman-coded at 0x35; gateways grant both.
        setup = self._setup_bytes
        return bool(setup) and payload[:len(setup)] == setup

    @property
    def _text_mode(self) -> int:
        return int(self.settings.get('MODE', '0'))

    def payload_count(self, payload, capacity, *, breakin=False, long=None):
        mode = self._text_mode
        if (not mode or self.arq.entry_pending or self.arq.p2_entry_pending or not payload
                or self._carries_announcement(payload)):
            return min(len(payload), capacity)
        capacity = self._coding_capacity(self.arq._sl, breakin=breakin, maximum=capacity,
                                         long=long)
        # Bound per-field work even for a highly repetitive full host queue.
        return compress.encode_field(payload[:capacity*32], capacity, mode=mode,
                                     protocol=self.protocol).consumed

    def coded_packet(self, sl, payload, status, *, breakin=False, long=None):
        """Pure original-character-to-field conversion, also used by previews."""
        if self.arq.cipher is None:
            return self._coded(sl, payload, status, breakin=breakin, long=long)
        return self._sealed(sl, payload, status, breakin=breakin, long=long)

    def _sealed(self, sl, payload, status, *, breakin, long):
        """The packet's whole counted field, filled here and then encrypted.

        A PACTOR-1 QRT's field is the link address, which the wire supplies."""
        p1 = self.protocol is Protocol.PACTOR1
        if p1 and status & spec.STATUS_QRT and not breakin:
            return self._coded(sl, payload, status, breakin=breakin, long=long)
        if p1 and (status >> 2) & 7 not in (1, 2):
            status &= ~spec.STATUS_TYPE     # PACTOR-1's status has no room for the rest
        sent = len(payload)
        data, status, field = self._coded(sl, payload, status, breakin=breakin, long=long)
        n = self._coding_capacity(sl, breakin=breakin, long=long)
        consumed = min(sent, n) if field is None else field.consumed
        if not data and n < 4 and not status & spec.STATUS_TYPE:
            # So short a field reads as fill only under a coded data type.
            status |= int(spec.DataType.PMC_ENGLISH) << 2
        data = spec.filled(data[:n], n, status)
        wire = status
        if p1:
            sl = 2 if self.p1_baud == 200 else 1
            wire = self._p1_wire_status(status, breakin)
        elif breakin:
            sl = self.p2_changeover_level if self.protocol is Protocol.PACTOR2 else 1
        form = CIPHER.Field(int(self.protocol[-1]), sl,
                            bool(self.arq.cycle_long if long is None else long) and not (p1 or breakin),
                            breakin, wire, not payload)
        sealed = self.arq.cipher.seal(data, form)
        if sealed is None:
            sealed = b""                # no `Sealed`, so `withheld` stops it
        return sealed, status, compress.EncodedField(sealed, (status >> 2) & 7, consumed, 8 * n)

    def _p1_wire_status(self, status: int, breakin: bool) -> int:
        """The status byte a PACTOR-1 packet goes out with. A changeover packet
        has no hand-over request, and the transmitter adds the announcement."""
        if breakin:
            return status & ~(0x30 | spec.STATUS_CHANGEOVER)
        bits45 = getattr(self.peer, 'p1_packet_bits45', None)
        bits = 0 if bits45 is None else bits45(status & spec.STATUS_SEQ,
                                              qrt=bool(status & spec.STATUS_QRT))
        return status & ~0x30 | bits << 4

    def _coded(self, sl, payload, status, *, breakin, long):
        entry_type = self.settings.get('ENTRYTYPE')
        if entry_type and self.arq.entry_pending and not payload:
            # EXPERIMENT KNOB for the NC3Z A/B, to be removed or adopted after
            # it; not an SCS command. KJ5XF's stock entry, which NC3Z acquired,
            # declares type 4 (PMC German, 0x12) over the same template where ours
            # says 6 (PMC English).
            return payload, (status & ~(7 << 2)) | int(entry_type) << 2, None
        mode = self._text_mode
        if (not mode or not payload or self.arq.entry_pending or self.arq.p2_entry_pending
                or (status >> 2) & 7 or self.protocol == Protocol.PACTOR1
                and status & spec.STATUS_QRT or self._carries_announcement(payload)):
            return payload, status, None
        capacity = self._coding_capacity(sl, breakin=breakin, long=long)
        field = compress.encode_field(payload, capacity, mode=mode, protocol=self.protocol)
        return field.data, (status & ~(7 << 2)) | (int(field.data_type) << 2), field

    def send_packet(self, sl: int, payload: bytes, status: int,
                    breakin: bool = False) -> Optional[int]:
        coded, status, field = self.coded_packet(sl, payload, status, breakin=breakin)
        sealed, p1 = isinstance(coded, CIPHER.Sealed), self.protocol is Protocol.PACTOR1
        if not (p1 and status & spec.STATUS_QRT and not breakin):
            if self.withheld(sealed):
                return REFUSED
        if self.peer is not None:
            self.peer.carries = (self._field_text(coded.text, status, self.protocol) if sealed else coded,
                                 status, self.protocol, sealed and coded.encrypted)
        cipher = self.arq.cipher
        result = self._send_packet_wire(sl, coded, status, breakin=breakin)
        if sealed and result != REFUSED and not cipher.settled:
            self._cipher_aired += CIPHER.characters(coded.text, status, self.protocol)
        return self._packet_rendered(result, coded, field)

    def _packet_rendered(self, result, coded, field):
        if field is None or result == REFUSED:
            return result
        if result is not None and result < len(coded):
            # The link fails, not the attachment: the application stays on
            # the endpoint and hears this link end like any other.
            self._field_truncated = self._host_output_abort_pending = True
            self.log('ENCODED TRANSMIT FIELD TRUNCATED')
            return REFUSED
        return field.consumed

    def _send_packet_wire(self, sl: int, payload: bytes, status: int,
                    breakin: bool = False) -> Optional[int]:
        """Send a data packet in whatever protocol the link is actually in.

        Same seam as send_cs, and for the same reason: an un-upgraded link is
        PACTOR-1, and rendering a PACTOR-3 frame onto it is as good as silence.

        `status` arrives in PACTOR-3's layout and the two are NOT the same byte:
        P3 spends bits 2-4 on the data type and bit 5 on a long-cycle request,
        P1 spends bits 2-3 on the Datenmodus and has no long cycle at all. Only
        the mod-4 counter sits in the same place. So the flags are translated
        rather than forwarded -- and only the counter used to survive the trip,
        which left the changeover request and the QRT with nowhere to go and no
        way for shrike to give a PACTOR-1 peer its turn.

        The break-in case is settled a step earlier, in `breakin_now`.

        THE ENTRY PACKET IS ITS OWN CALL, because its arrangement is pinned
        rather than taken from the cycle -- see `onair.RadioTx.send_entry_packet`
        for what that costs when it is not. Which rung of the ladder we are on is
        `arq.PactorArq.entry_variant`, and the only thing it changes here is the
        acquisition preamble; the field it changes in the FSM.

        THE FIELD EACH SEAM RENDERED COMES BACK THROUGH HERE, unread, and so
        does a seam's `arq.REFUSED`. This is a router and not a renderer, so what
        it knows is which seam a packet went to and not how many bytes that seam
        could build, nor whether the guard let the burst out -- and the difference
        matters: `SimPeer` is a second link layer that carries whatever it is
        handed, where `onair.RadioTx` and the audio harness build a fixed-size
        frame and cut the rest away. A router that answered for both would
        report a truncation that never happened. `arq.PactorArq._sent` reads
        whatever the seam says, and a seam that says nothing is unmeasured.
        """
        if self.robust_entry_exhausted or self._field_truncated or self.host_output_failure:
            return REFUSED
        if self.peer is None:
            return None
        p1 = self.protocol is Protocol.PACTOR1
        if (p1 and status & spec.STATUS_QRT and not breakin
                and hasattr(self.peer, "send_p1_packet")):
            called = self.arq.mycall if self.arq.answering else self.arq.dxcall
            payload = pactor1.qrt_field(called, self.p1_baud)
        if self.protocol is Protocol.PACTOR2 \
                and hasattr(self.peer, "send_p2_packet"):
            if breakin and hasattr(self.peer, "send_p2_breakin"):
                return self.peer.send_p2_breakin(payload, status,
                                                 level=self.p2_changeover_level)
            if self.arq.cycle_long and hasattr(self.peer, "send_p2_long_packet"):
                return self.peer.send_p2_long_packet(sl, payload, status)
            return self.peer.send_p2_packet(sl, payload, status)
        if not p1 and self.arq.entry_pending and not breakin:
            if self.arq.entry_variant == "p4chirp" \
                    and hasattr(self.peer, "send_p4_entry_packet"):
                return self.peer.send_p4_entry_packet(payload, status)
            if self.arq.entry_variant == "p2sl1" \
                    and hasattr(self.peer, "send_p2_entry_packet"):
                return self.peer.send_p2_entry_packet(payload, status)
            if hasattr(self.peer, "send_entry_packet"):
                return self.peer.send_entry_packet(
                    sl, payload, status,
                    acquire=self.arq.entry_variant == "burst")
        if breakin and p1 and hasattr(self.peer, "send_p1_breakin"):
            # On trial like any 200 Bd packet: the peer's CS2 is the only
            # answer an unread changeover draws (`_request_at_speed`).
            if self.p1_baud == 200 and not self._hispeed_tries:
                self._hispeed_tries = 1
            sent = self.peer.send_p1_breakin(
                payload, self.p1_baud, status & spec.STATUS_SEQ,
                qrt=bool(status & spec.STATUS_QRT),
                **({'data_type': (status >> 2) & 7} if (status >> 2) & 7 in (1, 2) else {}))
            return self._p1_data_emitted(sent)
        if p1 and hasattr(self.peer, "send_p1_packet"):
            # The header follows the counter (odd AA, even 55) unless a
            # speed-down has reversed it, and the reversal holds for the rest
            # of the sending turn, repeats included.
            header = (pactor1.DATA_HEADER if status & 1 else pactor1.SYNC_HEADER)
            if self._p1_header_inverted:
                header ^= 0xFF
            sent = self.peer.send_p1_packet(
                payload, self.p1_baud, status & spec.STATUS_SEQ, header=header,
                changeover_request=bool(status & spec.STATUS_CHANGEOVER),
                qrt=bool(status & spec.STATUS_QRT),
                **({'data_type': (status >> 2) & 7} if (status >> 2) & 7 in (1, 2) else {}))
            return self._p1_data_emitted(sent)
        # The cycle length is link state the FSM holds, not a flag in the status
        # byte -- bit 5 is the REQUEST, and a long packet can carry it clear
        # (DL6MAA at 47.87 s) while a short one carries it set (16.61 s). The
        # changeover packet is exempt: it is the same 0.81 s shape on both cycle
        # lengths, measured either side of the reference's long train.
        if self.arq.cycle_long and not breakin \
                and hasattr(self.peer, "send_long_packet"):
            return self.peer.send_long_packet(sl, payload, status)
        return self.peer.send_packet(sl, payload, status, breakin=breakin)

    def send_p3_terminal(self, header_bit: int = 1):
        """Render the opt-in terminal marker without queuing host bytes."""
        from .arq import REFUSED
        send = getattr(self.peer, "send_p3_terminal", None)
        if self.protocol is not Protocol.PACTOR3 or send is None:
            return REFUSED
        return send(header_bit)

    def _p1_data_emitted(self, sent):
        def finish(result):
            if result in (REFUSED, UNKEYED) or getattr(self.peer, "refused", False) is True:
                return REFUSED
            return result

        return then(sent, finish) if isinstance(sent, Completion) else finish(sent)

    def p1_packet_keyed(self, packet) -> KeyedBlock:
        bits = 0
        if packet.breakin:
            # A new sending turn restarts the header phase: every SCS gateway
            # on file sends counter 1 under AA after its break-in (12-07..12-09).
            self._p1_header_inverted = False
            self._p1_tx.phase = AckPhase(packet.seq, pactor1.CS_ACK_A)
        elif not packet.status & spec.STATUS_QRT:
            bits = getattr(self.peer, "p1_announcement_sent", None)
            if not isinstance(bits, int):
                bits = self.p1_announcement_bits(3)
        return KeyedBlock(self.p1_baud, bits)

    def send_cs(self, cs_index: int) -> None:
        """Send a control signal in whatever protocol the link is actually in.

        The two are different waveforms -- PACTOR-1's are 12-bit codewords in
        FSK, PACTOR-3's 20-bit in DBPSK on tones 5 and 12 -- and a link that has
        not been upgraded is still PACTOR-1. Routing every control signal to the
        PACTOR-3 renderer meant answering WS8EOC's PACTOR-1 break-in with a
        waveform it has no reason to be listening for, which is the same as not
        answering. The FSM speaks in logical control signals and should not have
        to know; this is where the protocol is known.

        The alternation is part of that translation in ALL THREE, so every
        renderer is reached through it. A peer with no `send_p1_cs` renders
        nothing at all -- `SimPeer` is a second link layer on an ideal channel,
        not a station -- and takes the FSM's own alphabet unchanged.

        PACTOR-2's codeword is the same twenty bits on a different physical
        layer, so it shares `_counter_cs_for` outright and differs only in which
        seam renders it. That mapping is the packet counter's, which every
        protocol above PACTOR-1 puts in the status byte, so there is nothing
        PACTOR-3 about it but its old name.

        `p3_changeover_p1_cs` is the one place the link's protocol and the
        burst's are allowed to differ, and `_p3_answering_changeover` is the cycle
        it is allowed in.
        """
        if self.peer is None:
            return
        if (self._grant_word in ROBUST_GRANT_ENTRY and self.protocol is Protocol.PACTOR2
                and hasattr(self.peer, "send_p2_cs")):
            # Every answer until the granted entry reads is the grant again.
            # Past its budget the caller is still in PACTOR-2 and is answered
            # there, with the counter's own word: VE3KPG answered our callsign
            # packet with CS2 and we went on as a native P2 ISS (`take_bridge_ack`).
            if self._grant_word == ROBUST_GRANT and (
                    self._grants_keyed >= GRANT_BUDGET or self.p2_callers(self.arq.dxcall)):
                self._ruled_out.add(Protocol.PACTOR3)
                self._grant_spent()
            else:
                return self.key_robust_grant()
        if not hasattr(self.peer, "send_p1_cs"):
            return self.peer.send_cs(cs_index)
        elif self.protocol is Protocol.PACTOR1 and self.robust_answering:
            return self.peer.send_robust_answer()
        elif self.protocol is Protocol.PACTOR1:
            a = self.arq
            turn = a.p1_receive
            index = self._grant_for(self._p1_cs_for(cs_index))
            reject = (index == pactor1.CS_SPEED and self.p1_baud == 200
                      and cs_index in (CS_NAK, CS_REQUEST) and not self.p1_reject_pending)
            speed = turn.speed if index == pactor1.CS_SPEED else ReceiveSpeed()
            if (index in (pactor1.CS_ACK_A, pactor1.CS_ACK_B)
                    and self._grant_word is None and a.role == IRS):
                ask = (a.cfg.speed_up == "auto" and a.state == State.CONNECTED
                       and not a.terminal_pending and not a._breakin_pending
                       and not a._turn_ack_owed and not self.robust_bridge_active)
                index, speed = turn.speed_reply(self.p1_baud, read=cs_index == CS_ACK,
                                                 after=a.cfg.speed_up_after if ask else None)
            counter = self._grant_counter
            sent = self.peer.send_p1_cs(index)
            if isinstance(sent, Completion):
                return then(sent, lambda sent: self._p1_control_emitted(
                    sent, index, counter, reject, turn, speed))
            return self._p1_control_emitted(sent, index, counter, reject, turn, speed)
        elif self.protocol is Protocol.PACTOR2 \
                and hasattr(self.peer, "send_p2_cs"):
            return self.peer.send_p2_cs(self._counter_cs_for(cs_index))
        else:
            index = self._counter_cs_for(cs_index)
            if self.protocol is Protocol.PACTOR3:
                return self.peer.send_cs(index,
                    p1_codeword=(self.p3_changeover_p1_cs and self._p3_answering_changeover
                                 and index in (CS_ACK, CS_REQUEST)),
                    unread=cs_index == CS_REQUEST,
                    maxdown=self.arq.p3_maxdown,
                    packet_phase=self._p3_reply_phase, cycle_long=self._p3_reply_long)
            return self.peer.send_cs(index)

    def _answer_link_setup(self, cs_index: int) -> None:
        """The called station answered: bring the link up and send packet #1.

        The caller does not send control signals -- they travel the other way,
        from the receiving station. Answering with one leaves the far end waiting
        for a packet that never arrives, which it reports by repeating its answer
        until it gives up.
        """
        # The answer names the speed, and BOTH answers are accepts. CS1 (index 0)
        # = the 200 Bd redundancy section arrived clean, so the link runs at 200
        # and our first packet carries 20 data bytes; CS4 (index 3) = it did not,
        # and the link runs at 100 with 8. "Wird es fehlerfrei empfangen, wird mit
        # CS1 geantwortet, ansonsten mit CS4, was zur sofortigen
        # Geschwindigkeitsreduzierung auf 100 Baud fuehrt." A verdict on the
        # channel, not on the caller.
        #
        # CS4 here is emphatically NOT a refusal, and reading it as one would have
        # been the more expensive mistake: the protocol has no refusal codeword
        # and no refusal state -- a station that does not want a call says
        # nothing. See docs/protocols/pactor/pactor1-control-signals.md, "A
        # refused call is silence".
        if cs_index == pactor1.CS_ACK_A:
            self.p1_baud = 200
            # AND THE 200 IS ON TRIAL FROM HERE, exactly as the one a CS4 offers
            # is. The answer scored a 240 ms redundancy section, not the 960 ms
            # packet behind it, and an unbroken run of the answer says once per
            # cycle that the packet has not decoded (pactor1-control-signals.md
            # §5). Both sessions that lost a gateway to an unreadable emission
            # spent that run at full rate: WS8EOC answered CS1 six times at zero
            # bit errors on 2026-08-28 and KB5LZK seven on 2026-08-29, and
            # packet #1 went out at 200 Bd on every one of those cycles and on
            # every cycle after.
            self._hispeed_tries = 1
        else:
            self.p1_baud = 100
        self._p1_field(self.p1_baud)
        self.log(f"peer answered (CS{cs_index + 1}) -> link at {self.p1_baud} Bd, "
                 f"first data packet Head=AA count=1")
        self.arq.on_rx_cs(CS_ACK)          # link up, we remain the sending station
        if self.protocol is Protocol.PACTOR1 \
                and self.arq.state == State.CONNECTED:
            self._p1_tx.setup(cs_index)
            # Queued rather than transmitted directly, so the FSM owns it: an
            # unacknowledged packet is retransmitted on every cycle that does not
            # acknowledge it, which IS the fixed time raster PACTOR runs on. Sent
            # straight down to the peer it went out once, nothing was in flight,
            # and the next cycle had nothing to say -- so the far end asked again
            # into silence. A field of IDLE (0x1E) is what a packet with nothing
            # to carry carries.
            # The content is specified, not arbitrary: "Die ersten uebertragenen
            # Zeichen enthalten Informationen ueber maximal verfuegbare
            # Software-Levelnummer, gefolgt vom MASTER-Rufzeichen, abgeschlossen
            # mit CR (Beispiel: 1DF4KV <CR>)." A real off-air packet confirms the
            # form exactly -- W4DNA's first packet reads b"1w4dna\r".
            #
            # Level 1: that is what shrike speaks, and every link starts at the
            # lowest level anyway ("daher wird jede Verbindung zunaechst auf dem
            # kleinsten Level (1) gestartet").
            self._setup_bytes = self.p1_setup_payload()
            (self.arq.queue_protocol_data if self.arq.cipher is None
             else self.arq.on_host_supervisor)(self._setup_bytes)

    def p1_setup_payload(self) -> bytes:
        cipher = self.arq.cipher
        call = self.mycall.lower() if self.announce_lower or cipher is not None else self.mycall
        return (str(self.level_digit).encode("ascii")
                + (b"" if cipher is None else cipher.request()) + f"{call}\r".encode("ascii"))

    def _logical_cs(self, ev) -> int:
        """A decoded control signal as the FSM's logical event.

        The mirror of :meth:`_p1_cs_for`, and it has to exist for the same
        reason: the acknowledgement is the ALTERNATION, so CS1 and CS2 are BOTH
        acknowledgements and differ only in which packet they answer. Passing the
        codeword index straight through made CS2 arrive as a repeat-request, so a
        peer acknowledging on the wrong phase looked like it was rejecting us --
        which it did, on the very first handshake, once the transmit side started
        alternating properly.

        EVERY PROTOCOL ABOVE PACTOR-1 says the same thing and says it with the
        counter, so both get :meth:`_counter_logical_cs` rather than the rules
        below. Those are PACTOR-1's own: its CS4 carries a speed offer with a
        spec clause of its own, and the acknowledgement is read from a REPEAT
        because PACTOR-1's alternation is a local toggle rather than a number on
        the air.
        """
        from .arq import CS_BREAKIN
        proto = getattr(ev, "protocol", None)
        if proto in (Protocol.PACTOR2, Protocol.PACTOR3):
            return self._counter_logical_cs(ev)
        if proto != "PACTOR-1":
            return ev.cs
        tx = self._p1_tx
        if ev.cs == pactor1.CS_CHANGEOVER:
            tx.speed = SpeedExchange.READY
            self._hispeed_tries = 0
            return CS_BREAKIN
        if (self.protocol is not Protocol.PACTOR1 or self.arq.role != ISS
                or self.arq.state not in (State.CONNECTED, State.DISCONNECTING)):
            return CS_REQUEST

        packet = self.arq._inflight or self.arq._goodbye_over
        if packet is None or packet.p1_keyed is None:
            # A word heard before the first key cannot request a repeat.
            return CS_REQUEST
        if packet.p1_keyed.baud != self.p1_baud:
            return self._request_at_speed()

        held = tx.observe(ev.cs)
        expected = tx.expected(packet.seq, breakin=packet.breakin)
        if ev.cs == pactor1.CS_SPEED:
            # A SPEED-UP IS THE RECEIVER'S TO END. A held CS4 is the trial still
            # running; the word that differs from the one before the CS4 returns
            # the block to 100 and the same word acknowledges it at 200
            # (hf-pactor `tx_100_200_cs1/2`). W6IDS ends its own: 2026-12-08
            # 07:32Z one held CS4 then the other word, 14:38Z one held CS4 then
            # the same word at 200. At 2026-12-09 03:50Z we left on the fifth by
            # ourselves, and it read none of the thirty 100 Bd blocks behind that.
            if held and tx.speed is SpeedExchange.TRIAL_200:
                return CS_REQUEST
            if held:
                return self._request_at_speed()
            if self.p1_baud == 200:
                self._fall_back_to_100("REJECT", rejected=packet)
                return CS_REQUEST
            if tx.speed is SpeedExchange.FIRST_100:
                return CS_REQUEST
            # CS4 replaces the ACK for the 100 Bd block.
            self._settle_p1_ack_phase(packet, expected)
            self.p1_baud = 200
            self._p1_field(200)
            self._hispeed_tries = 1
            tx.speed = SpeedExchange.TRIAL_200
            self.log("peer sent CS4 (speed-up) -> link rises to 200 Bd, 20-byte field")
            return CS_ACK
        if ev.cs != expected:
            if tx.speed is SpeedExchange.TRIAL_200:
                self._fall_back_to_100("peer declined the speed-up")
                return CS_REQUEST
            return self._request_at_speed()

        self._settle_p1_ack_phase(packet, ev.cs)
        self._hispeed_tries = 0
        return CS_ACK

    def _settle_p1_ack_phase(self, packet, index: int) -> None:
        self._p1_tx.settle(packet.seq, index)

    def _counter_logical_cs(self, ev) -> int:
        """A twenty-bit codeword as the FSM's event, read by exchange history.

        MEASURED off `PIII_Complete_1.wav`, thirty consecutive confirmations at
        zero bit errors of twenty at mutual distance twelve: the answer to a
        packet whose status-byte counter is EVEN is CS1 and the answer to an ODD
        one is CS2, unbroken through the SL3-SL6 ladder, both cycle lengths, and
        across every changeover. So CS2 is an acknowledgement, and reading it as
        a repeat request deadlocks the link on the first packet a real peer
        confirms -- which is packet 1, the first one there is.

        WHY: stock SCS behaviour after ordinary CS5 expects CS1 for the lower
        packet, then CS2 for the next, independently of counter and VH. At
        SL1 long the restarted VH requests 1 while that first ACK is CS1.
        P3SEND2-1217's WS8EOC-40 15:23:16Z and K4MSU-40 15:27:29Z stalled
        on c3 because parity rejected that CS1. Our tapes still contain no
        ordinary odd-counter stock-ISS descent; their measured MAXTry returns
        retain their established phase.

        CS3 to CS6 keep the meanings M.1798 §4 gives them and pass through. Each
        of them ALSO answers this cycle's packet -- the IRS emits exactly one
        control signal per cycle -- and `arq.on_rx_cs` is where that is acted on.
        """
        from .arq import CS_ACK, CS_REQUEST
        seq = self.arq.tx_seq
        if seq is None or ev.cs not in (CS_ACK, CS_REQUEST):
            return ev.cs
        expected = (self.arq.p3_tx_ack
                    if self.protocol is Protocol.PACTOR3
                    and not self.arq.terminal_confirm_pending else seq & 1)
        if expected is None:
            expected = seq & 1
        if self.protocol is Protocol.PACTOR3 and self.arq.p3_entry_ack(ev.cs):
            return CS_ACK
        if ev.cs != expected and self.arq.p3_ack_after_cs6(ev.cs):
            return CS_ACK
        return CS_ACK if ev.cs == expected else CS_REQUEST

    def p3_control_receipt(self, cs_index: int) -> int:
        """Physical receipt for a synchronous reply without a driver callback."""
        word = getattr(self.peer, '_p3_emitted_cs', None)
        return word if isinstance(word, int) else self._counter_cs_for(cs_index)

    def _counter_cs_for(self, cs_index: int) -> int:
        """The FSM's logical control signal as a codeword index, by the counter.

        The transmit half of :meth:`_counter_logical_cs`, and the reason a real
        ISS can read us at all: an IRS that answers every packet CS1 tells the
        peer, on every odd counter, to send that packet again.

        There is no toggle to keep because there is nothing to keep it in step
        with -- the phase is the peer's own counter, arriving in every status
        byte. A duplicate is answered with the codeword the accepted packet took,
        which is "still on that one", and a changeover restarts both the counter
        and the alternation with it.

        A CS6 or CS4 in the acknowledgement slot moves nothing either. Across 488
        advances in the corpus none followed an off-parity CS1/CS2; VE3KPG-80
        0924-0010 and VE1YZ-40 0921-0539 took CS2 for counter 3 at the first try
        behind our CS6 on 2. Moving the phase on our CS6 (1653d8a8) answered
        WS8EOC-80 0924-0249's repeated counter 2 with CS2 thirty-six times, a
        repeat request on 2's parity, until the gateway hung up.

        SO A REPEAT REQUEST IS THE HELD ACKNOWLEDGEMENT, exactly as in PACTOR-1:
        the codeword is a function of what has been accepted, and a cycle that
        accepted nothing leaves it where it was. There is no separate "again"
        word to key -- CS2 is not one, it is the answer to an odd counter -- and
        keying it against an even packet in flight would confirm a packet that
        never arrived. CS5 is the exception the six meanings do carry: a NAK, and
        one that drops a speed level with it.

        The other five codewords have their own meanings and their own indices,
        which the FSM's alphabet already numbers (`arq.CS_ACK` .. `CS_CYCLE_TOG`
        ARE the six codewords); only the acknowledgement is ambiguous.

        P3 alternates from the word that acknowledged the last counter.
        A different word for a present copy becomes the held word only when keyed.
        """
        from .arq import CS_ACK, CS_REQUEST
        if cs_index not in (CS_ACK, CS_REQUEST):
            return cs_index
        if self.protocol is Protocol.PACTOR3:
            trial = self.arq.p3_trial_response()
            if trial is not None:
                return trial
            down = self.arq._p3_irs.down
            # CS5 on a changeover grants SL5.
            if (down is not None and down.word == CS_NAK
                    and not getattr(self, '_p3_answering_changeover', False)):
                return CS_NAK
            if cs_index == CS_ACK and (word := self.arq.p3_copy_ack) is not None:
                return word
            return CS_REQUEST if (self.arq.rx_seq & 1) ^ self.arq.p3_ack_phase else CS_ACK
        return CS_REQUEST if self.arq.rx_seq & 1 else CS_ACK

    def _request_at_speed(self) -> int:
        """A repeat request, counted while 200 Bd is still unacknowledged.

        A RUN OF REQUESTS AT 200 Bd IS THE 200 FAILING, and nothing else bounds
        it: the retry budget counts SILENCE, and a codeword at zero bit errors is
        the reverse channel working, so a peer that can hear us at 100 and not at
        200 would ask for the same packet for as long as the session lasted.

        BOTH WAYS A LINK REACHES 200 Bd ARM IT, and for a while only the CS4
        speed-up did, on the reading that a CS1 connect answer's run is "not yet"
        rather than a rate the peer cannot read. It is both, and the run is how
        long "not yet" is allowed to last: memory-ARQ has combined that many looks
        at one 960 ms packet by the fourth cycle, and the reverse channel arriving
        clean every cycle throughout is the channel saying the rate is the
        difference. Not acting on that is on file twice -- WS8EOC six CS1
        on 2026-08-28, KB5LZK seven on 2026-08-29, packet #1 at 200 Bd on every
        cycle of both, and each gateway then left PACTOR-1 for an emission nothing
        here reads.

        THE COUNT SPENDS DECODED CODEWORDS ONLY, so it cannot fire on a fade or a
        dead band, and a single acknowledgement -- any CHANGE of codeword --
        disarms it. It never reaches a cycle nothing was read in: those are
        `arq._on_nak`'s, where the answer-band sign-off and `max_retries` live.
        """
        # A P4 announcement can be accepted by a shift jump while the word
        # stays CS1 (0929-2208). Only the peer's CS4 may lower its rate.
        if self.p4_after_first_ack and not self.arq.acked:
            return CS_REQUEST
        if self._hispeed_tries and not (self.p1_jump_accepted
                                        or self._jump_accepts_first_packet()):
            self._hispeed_tries += 1
            if self._hispeed_tries > P1_HISPEED_RETRIES:
                self._fall_back_to_100("no 200 Bd packet acknowledged")
        return CS_REQUEST

    @property
    def p1_header_reversed(self) -> bool:
        """A speed-down has the packet header running against the counter."""
        return self._p1_header_inverted

    def _fall_back_to_100(self, why: str, *, rejected=None) -> None:
        self.p1_baud = 100
        self._p1_field(100)
        self._hispeed_tries = 0
        packet = self.arq._inflight or self.arq._goodbye_over
        counter = packet.seq if packet is not None else self.arq._next_seq % SEQ_MOD
        self._p1_tx.restart_at_100(counter, reject=rejected is not None)
        if rejected is not None:
            self._p1_header_inverted = bool(counter & 1)
        if packet is not None:
            packet.p1_keyed = packet.sent_sl = None
        self.arq.rechunk_inflight(drop_breakin_head=rejected is not None)
        self.log(f"link falls back to 100 Bd ({why})")

    def _follow_peer_rate(self, baud: int, *, breakin: bool) -> None:
        """A decoded PACTOR-1 data packet names the rate its sender is on.

        The receiving half of this link never learned the rate any other way:
        `_command_100` keys the CS4 and leaves the rate alone, because a peer
        may not obey. KB5LZK-30 on 2026-09-23 did obey -- its next packets at
        100 Bd -- and our changeover packet went out at 200 thirty times to a
        station holding CS2 for it. So the packet sets the rate our next
        turn keys at, in both directions.
        """
        if (baud == self.p1_baud or self.protocol is not Protocol.PACTOR1
                or self.arq.state != State.CONNECTED
                or not (breakin or self.arq.role == IRS)):
            return
        self.p1_baud = baud
        self._p1_field(baud)
        self.log(f"peer packet at {baud} Bd -> link at {baud} Bd")

    def _command_100(self, why: str) -> int:
        """CS4 as the receiving station's REJECT: send that again at 100 Bd.

        The mirror of :meth:`_fall_back_to_100`, which is the same clause read
        from the sending side -- "kann immer nach einem fehlerhaften Paket ein
        CS4 senden, was auf der TX-Seite immer als 'REJECT' interpretiert wird",
        pactor1-control-signals.md sec 4.3. This station has acted on a peer's
        CS4 since the link layer existed and has never keyed one, so an IRS whose
        200 Bd packets would not decode answered with the held acknowledgement --
        "send that again, at the rate that just failed" -- until the silence
        budget signed the link off. KB5LZK 40 m 2026-09-17 13:54: thirteen peer
        packets at 200 Bd, two decoded, eleven CS1 keyed, QRT on the eighth
        silent cycle.

        THE LINE IS THE POINT. The far ends here are gateways of unknown build
        and no two PACTOR firmwares are obliged to read this the same way, so
        what we can command is settled on the air and not from the desk: 390 peer
        packets across the working record arrive at 100 Bd, which proves these
        stations TRANSMIT at the rate and not that any of them will drop to it
        when asked. Naming the instant in the transcript is how the next arm
        answers that -- the peer's own rate is in every packet line after it.
        """
        self.log(f"commanding the peer down to 100 Bd (CS4 = REJECT): {why}")
        return pactor1.CS_SPEED

    def _p1_cs_for(self, cs_index: int) -> int:
        """Map an ACK or repeat to the last accepted counter's ACK phase.

        A new receiving turn starts in raw parity, so an unread counter-zero
        changeover draws CS2. REJECT can reseed that phase at any counter.
        """
        from .arq import CS_BREAKIN, CS_CYCLE_TOG, CS_SPEED_UP
        if cs_index == CS_BREAKIN:
            return pactor1.CS_CHANGEOVER
        if cs_index in (CS_SPEED_UP, CS_CYCLE_TOG):
            return pactor1.CS_SPEED
        if self.p1_reject_pending:
            return pactor1.CS_SPEED
        if self.arq.p1_receive.speed.requested_on is not None:
            return self.arq.p1_receive.owed
        if cs_index == CS_NAK:
            if self.p1_baud == 200:
                return self._command_100("a packet would not decode at 200 Bd")
            cs_index = CS_REQUEST
        # AND A RUN OF CYCLES THAT DECODE NOTHING IS THE SAME FINDING ABOUT THE
        # SAME CHANNEL, arrived at with no packet to fail a CRC: the demodulator
        # produced no frame at all, so nothing reached `on_rx_packet` and the
        # cycle answers with the held acknowledgement. That is the state that
        # cost KB5LZK, and it is exactly the evidence `_request_at_speed` spends
        # in the other direction -- a run at 200 Bd IS the 200 failing -- so it
        # is spent here on the same count, `P1_HISPEED_RETRIES`, and the fifth
        # cycle asks.
        #
        # THE AIRTIME IS IDENTICAL. A codeword is keyed in this cycle either way,
        # so this is a substitution and not an addition, and the protocol bounds
        # the rest itself: "CS4 in Folge (ohne zwischenzeitliches richtiges CS)
        # werden als 'Request' interpretiert", which is what the held codeword
        # already means. The first one acts and every repeat degrades to the
        # cycle we would have keyed anyway -- which is why it goes out every
        # cycle rather than once, on a channel that is losing transmissions.
        #
        # ON EVIDENCE OF A PEER AND NOT ON SILENCE ALONE. "Nothing decoded"
        # cannot tell a fading station from a departed one, and a codeword keyed
        # at a departed one is noise into an empty channel. `arq.peer_reads` is
        # the floor: at least one frame of the peer's read on THIS link, and
        # since the run of dead cycles is consecutive and any decode resets it,
        # the reading it stands on is at most this many cycles old. A station
        # that is fading has it (KB5LZK carried four codewords in 27 s); a link
        # that never read the far end at all does not.
        #
        # NOT `note_peer_raster_burst`, which the ISS spends for the same kind of
        # refutation. Its comb is corroborated by three CRC frames, so on a link
        # where nothing decodes it is the reading we do not have; it names no
        # station, where a decode names the protocol and the counter; and it is
        # consumed in `_on_nak` alone, so read from here it would latch. The
        # ranking is `note_peer_heard`'s own.
        if (cs_index == CS_REQUEST and self.p1_baud == 200
                and self.arq.role is IRS and self.arq.peer_reads
                and self.arq._silent_cycles >= P1_HISPEED_RETRIES):
            return self._command_100(
                f"{self.arq._silent_cycles} cycles decoded nothing at 200 Bd, "
                f"{self.arq.peer_reads} frames read on this link")
        return self.arq.p1_receive.owed

    def _p1_reject_sent(self) -> None:
        self.arq.p1_receive.rejected = RejectedBlock()
        self._grant_spent()

    @property
    def p1_reject_pending(self) -> bool:
        return (self.protocol is Protocol.PACTOR1
                and self.arq.p1_receive.rejected is not None)

    def reset_p1_send_turn(self) -> None:
        self._p1_tx = SendTurn()

    def p1_packet_accepted(self, status: int, *, breakin: bool, first_recut: bool) -> None:
        block = self.arq.p1_receive.accepted
        if breakin:
            self._grant_spent()
        elif first_recut or not block.recut:
            self._read_announcement(status)

    def connected(self, mycall: str, dxcall: str) -> None:
        if not self.hostmode and self.app is None:
            self._terminal_converse = True
        # A connect burst names only the called station. SCS's firmware names
        # the caller off the first line it sends -- the announcement, `1W9SSJ`
        # -- and reports the link once it has.
        if self.arq.answering:
            self._caller_line = bytearray()
            # Host text waits until the caller is known.
            self._new_cipher(CIPHER.LinkContext("", self.arq.mycall, False))
        else:
            self._link_established(dxcall)

    def _link_established(self, dxcall: str) -> None:
        inherit_boundaries(self.arq, self)
        if getattr(self.arq, '_recording_key', None) is not None:
            contact_established(self.arq, 'pactor', self.arq.mycall, dxcall)
        self._link_up = True
        target = ""
        if self.arq.answering and (self.settings.get("MYAUX") or self.arq.mycall != self.mycall):
            target = f" via {self.arq.mycall}"
        self.channel(self.ptchn).link.append(f"({self.ptchn}) CONNECTED to {dxcall}{target}")
        self._cipher_link_up(dxcall)
        if self.app is not None:
            self.app.link_up()

    def app_turns(self, *, allow_breakin: bool = True) -> None:
        """The link's turn discipline for an attached application, once a cycle.

        A hostmode client works the channel itself — %O when it has said its
        piece, %I when it has something to say — and an attached app has
        nobody to press those keys. The discipline is the same one an operator
        runs, driven by the one thing this layer can see, the buffer: an ISS
        whose data is sent and confirmed owes the peer its turn, and an IRS
        holding an answer takes the channel to give it. B2F is request and
        response all the way down, so "buffer drained" is exactly "our turn is
        over". Idempotent by way of the ARQ's own pending flags, so calling it
        every cycle is the intended use.

        A receive-first application may withhold its automatic break-in while
        waiting for a reply to become ready. Queued link setup bytes alone do
        not establish that the application has an answer. This does not cancel
        explicit host commands, handing over a drained buffer, or teardown.
        """
        # B2F can queue its final FQ and become done in the same callback.
        # An IRS must still take the turn to send it. _txbuf includes bytes
        # already in flight and falls only as the peer acknowledges them.
        self.app_breakin_allowed = allow_breakin
        if (self.app is None or self.arq.state != State.CONNECTED
                or (self.app.done and self._txbuf == 0)):
            return
        if getattr(getattr(self.app, 'progress', None), 'expired', False):
            return
        if self.arq.role == ISS and self._txbuf == 0:
            self.arq.on_host_over()
        elif allow_breakin and self.arq.role == IRS and self._txbuf > 0:
            self._drop_stale_setup()
            self.arq.on_host_breakin()

    @property
    def pduplex(self) -> bool:
        """Whether this modem changes over by itself, as stock does at PDUPLEX 1.

        At every level: stock's rule names none, and a PACTOR-2 IRS left out
        of it answered NC3Z's idle packets for fifty seconds with our text
        queued (20 m 2026-12-19). An attached application has `app_turns`."""
        return self.app is None and self.settings['PDUPLEX'] == '1'

    def _duplex_turns(self, elapsed_ticks: int) -> None:
        """PDUPLEX 1, once a cycle [5.12, 6.68, 6.69].

        An ISS whose buffer is sent and confirmed hands the link over; an IRS
        with data queued breaks in once it has been the IRS for PDTimer
        seconds. LinBPQ's node code turns the link no other way. Neither turn
        is taken while the link is still finding its level: an over on an
        unread entry asks a station that cannot yet read us to take the channel.
        """
        a = self.arq
        connected = a.state == State.CONNECTED
        self._irs_ticks = self._irs_ticks + elapsed_ticks if connected and a.role == IRS else 0
        if (not self.pduplex or not connected or a.entry_pending or self._uninvited_entry
                or self.asking_for_a_grant or not self._link_up):
            return
        if a.role == ISS and self._txbuf == 0:
            a.on_host_over()
        elif (a.role == IRS and self._txbuf
              and self._irs_ticks * a.slot_s >= int(self.settings['PDTIMER'])):
            a.on_host_breakin()

    def _drop_stale_setup(self) -> None:
        """The changeover carries the application's first bytes, not the link's.

        The announcement is the PACTOR-1 phase's own business -- level and
        callsign, queued by `_answer_link_setup`. Behind an application that has
        an answer ready it is neither: the changeover
        packet's field is three bytes, and a gateway waiting for a login gets
        `1w9` instead of `;FW`. 0913-2143 keyed those three bytes eight times
        with the whole B2F login queued behind them.

        ONLY WITH SOMETHING BEHIND IT, which is what makes this a reordering
        rather than a loss: an empty changeover is worse than a stale one, and
        before the greeting completes the announcement is still the only thing
        the link has to say. The bytes are unsent -- `drop_queued_prefix`
        refuses anything that has been offered to the peer -- so nothing the
        far end has seen is affected.
        """
        setup = self._setup_bytes
        if not setup or self._txbuf <= len(setup) or self.arq.cipher is not None:
            return
        if self.arq.drop_queued_prefix(setup):
            self._setup_bytes = b""
            self.log(f"the application has an answer -> {len(setup)} unsent "
                     f"link-setup bytes dropped ahead of it")

    def cancel_peer_transmissions(self) -> None:
        cancel = (getattr(self.peer, 'cancel_peer_transmissions', None)
                  or getattr(self.peer, 'cancel_pending_cs', None))
        if cancel is not None:
            cancel()

    def defer_rx_close(self) -> bool:
        return (self.protocol == Protocol.PACTOR3
                and bool(getattr(self.peer, "defer_p3_cs", False)))

    def on_rx_ack_emitted(self) -> None:
        self.arq.on_rx_ack_emitted()

    def rx_close_watch(self):
        """Save the physical word before teardown resets the receive phase."""
        if self._rx_qrt is None or self._rx_qrt.protocol != self.protocol:
            return None
        if self.protocol == Protocol.PACTOR1:
            word = self.arq.p1_receive.owed
        elif self.protocol == Protocol.PACTOR3:
            word = self.p3_control_receipt(CS_ACK)
        elif self.protocol == Protocol.PACTOR2:
            word = self._counter_cs_for(CS_ACK)
        else:
            return None
        prepare = getattr(self.peer, "prepare_close_watch", None)
        if prepare is not None:
            return prepare(self._rx_qrt, word)

    def on_cs_emitted(self, cs_index: int) -> None:
        self.arq.on_cs_emitted(cs_index)

    def disconnected(self) -> None:
        """The link is down, and everything that described it goes down with it.

        A CONNECT is not a fresh process. `onair` runs one call per run, but the
        hostmode `C` command does not -- it is how Winlink Express and Pat drive
        this modem, and they call station after station down a channel list on one
        PtcHost. Every field below is about a link rather than about this station:
        which protocol the packets are in, which rate the PACTOR-1 phase runs at, which
        upgrades the far end refused, which half of the CS1/CS2 alternation is
        owed, what the last codeword was. Held across a teardown, the next call
        opens in the previous contact's waveform -- rendering PACTOR-3 at a station
        whose connect burst was PACTOR-1, chopping the callsign announcement to the
        wrong field size, and reading a stranger's codeword through a protocol this
        link never had. `PactorArq._finish_disconnected` already does exactly this
        for its own half; this is the other half, and the seam it calls.

        `_ruled_out` is per link by its own comment -- "a peer that cannot follow
        says so by answering in PACTOR-1, and that says nothing about the next
        station we call" -- which was true of the comment and not of the code.
        """
        self._cipher_ended = self._cipher_up = self._cipher_text = False
        self._cipher_ceiling = 4
        self._retire_typeahead('contact ended before transmission')
        self._rx_qrt = None
        self._terminal_converse = self._terminal_command = False
        self._line.clear()
        peer = self.arq.dxcall or "?"
        capture_suffix = (f": capture fault: {self.capture_failure}"
                          if self.capture_failure else "")
        # A call that never came up did not disconnect, it failed, and that is
        # the distinction a client's retry logic reads [10.4.10].
        if self.arq.transfer_unconfirmed is not None:
            retained = self.arq.transfer_unconfirmed
            # One terminal event carries both the client's failure discriminator
            # and the reason. A normal disconnect first can make a client stop
            # polling before it sees a separate unconfirmed notice.
            self.channel(self.ptchn).link.append(_TerminalEvent(
                f"({self.ptchn}) LINK FAILURE with {peer}{capture_suffix}: transfer unconfirmed; "
                f"counter {retained['counter']}, field {len(retained['field'])}B "
                f"and suffix {len(retained['suffix'])}B retained in modem history; "
                "not queued for retry"))
        else:
            event = ("DISCONNECTED fm" if self._link_up else "LINK FAILURE with")
            self.channel(self.ptchn).link.append(_TerminalEvent(f"({self.ptchn}) {event} {peer}{capture_suffix}"))
        self.host_output_deadline = self._time.monotonic() + self.host_output_timeout
        progress = getattr(self.app, "progress", None)
        if progress is not None:
            progress.link_down()
        # This retires the active contact's accounting, not retained bytes or a
        # peer acknowledgement. Do not call buffer(0), which counts as sent.
        self._txbuf = 0
        self._end_link()
        self.capture_failure = None
        self._bridge_grant_p3 = self._robust_grant_p4 = False
        if self._owner is not None and self._owner.contact_active:
            self._ended_contact = getattr(self._owner, 'contacts', None)

    def _end_link(self) -> None:
        """Forget everything that was true of the link that just ended.

        `protocol` is the one with teeth, because three readers downstream take
        it as this call's waveform:

          * `onair._SessionRx._readers` puts it at the head of the frame scan --
            the reader that runs on the audio the cycle's answer hangs on -- so a
            call following an upgraded link scans PACTOR-3 first for an answer
            that can only arrive as a PACTOR-1 codeword;
          * `send_cs` and `send_packet` render in it, and a call is a PACTOR-1
            exchange in both directions until it is upgraded;
          * `_answer_link_setup` queues the spec's mandatory first data packet
            only on a PACTOR-1 link, so a call that DID get its answer then
            transmits nothing and the peer repeats until it gives up.

        The link is what ends, not the station: `stay_in_pactor1` is the
        operator's and stays set.
        """
        cancel = getattr(self.peer, "cancel_pending_cs", None)
        if cancel is not None:
            cancel()
        if (self.p1_stall_shorts and self._link_up and self.protocol is Protocol.PACTOR1
                and not (self.arq.acked or self._grant_taken or self.p1_jump_accepted)):
            self.log("the station never acknowledged our PACTOR-4 request; "
                     "some answer only a call at P3")
        self.p1_stalled = self._first_packet_requests = 0
        self.p1_jump_accepted = False
        self.p3_mail_active = False
        self.p3_host_data_active = False
        self.robust_bridge_active = False
        self.robust_entry_from_bridge = self.robust_entry_exhausted = False
        self._robust_link_owed = False
        self._field_truncated = False
        self._ruled_out.clear()
        self.p1_baud = 100
        self.protocol = Protocol.PACTOR1
        self._phase_power(Protocol.PACTOR1, "the link ended")
        self._p3_fallback_reported = False
        # A grant is spent once per contact, not once per modem process.
        # Hostmode clients reuse this object when calling the next gateway.
        self._grant_taken = self._grant_pending = False
        self._grant_at = None
        self._entry_grant = None
        self._grant_word, self._grants_keyed, self._grant_keyed = None, 0, False
        self.robust_answering, self._caller_digit = False, True
        self._p2_setup_acked = False
        self.p2_announcement_end = None
        if self._p2_ceiling_from_grant:
            self.pactor2_only = self._p2_ceiling_from_grant = False
        self._announce_6a9 = 0
        self._announcement_withdrawn = self._announcement_answered = False
        self._uninvited_entry = False
        self._hispeed_tries = 0
        self._p1_header_inverted = False
        self.reset_p1_send_turn()
        self._setup_bytes = b""
        self._p1_last_sense, self._p1_phase_jump = None, False
        self._link_up = False
        self._caller_line = None
        self._disconnect_asked = False
        # "The value is reset at the end of each connection" [10.4.35 %T]. It is
        # the host's register that restarts, not the counter itself: `sent_total`
        # is what `onair._Link` reads once a cycle to tell a link that is still
        # moving from one that has gone quiet, and a counter that rewinds at
        # teardown reads there as a final cycle of traffic. It pushed a hold's
        # idle deadline twelve cycles past the goodbye that had already been sent.
        self._sent_base = self.sent_total
        # The channel goes back to channel 0's callsign after a disconnect [10.4.5].
        self._callsigns.pop(self.ptchn, None)

    def supervisor(self, code: str, params: bytes) -> None:
        if self._p4_sf8_admit is not None and not self._p4_sf8_admit():
            raise P4LateFrame
        super().supervisor(code, params)
        if self.arq.cipher is not None and (reply := self.arq.cipher.record(code, params)):
            self.arq.on_host_supervisor(reply)
        if code == "B":
            self.log(f"<<ID: {params.decode('cp437')}>>")

    @property
    def waiting_for_p4(self):
        return (self.p4_after_first_ack and self._announcing()
                and getattr(self.peer, 'p1_announcement_sent', None) == 2)

    def _p1_phase_repeats(self, ev, max_gap=P1_JUMP_MAX_GAP) -> bool:
        """Does this PACTOR-1 codeword break the shift alternation since the last read?

        The peer inverts its shift every cycle, so a read n cycles after the last
        one should differ in sense exactly when n is odd; anything else is a
        phase jump. Unread cycles in between are judged too: on 2026-11-02 a lost
        slot hid WS8EOC's acceptance, which the next read, two cycles on, still
        showed. Past `max_gap` cycles, or off the cycle grid, the count
        of inversions is not trusted. Read off the peer's own codewords, not our
        grid, which the call phase may hold apart from them.
        """
        if ev.protocol != Protocol.PACTOR1 or ev.sense is None:
            return False
        last, self._p1_last_sense = self._p1_last_sense, (ev.t, bool(ev.sense))
        if last is None:
            return False
        cycles = (ev.t - last[0]) / self.arq.slot_s
        n = round(cycles)
        if not 1 <= n <= max_gap or abs(cycles - n) > P1_JUMP_GRID_SLACK:
            return False
        return (last[1] == bool(ev.sense)) == bool(n % 2)

    def forget_p1_phase(self) -> None:
        """Captured audio went missing, so read times no longer count cycles across it."""
        self._p1_last_sense = None

    def _jump_accepts_first_packet(self) -> bool:
        return (self.p1_stall_shorts and self._p1_phase_jump
                and not self.p1_stalled and not self.arq.acked and self.protocol is Protocol.PACTOR1
                and getattr(self.peer, "_p1_bits45_keyed", False))

    def _first_packet_request(self) -> bool:
        if (not (self.p1_robust_stall or self.p1_stall_shorts)
                or self.p1_stalled or self.p1_jump_accepted
                or self.arq.acked or self.protocol is not Protocol.PACTOR1):
            return False
        self._first_packet_requests += 1
        if self._jump_accepts_first_packet():
            self.p1_jump_accepted = True
            self.log(f"first P1 packet: CS1 in the shift phase of the cycle before "
                     f"(request {self._first_packet_requests}) -- the peer's "
                     "acceptance of the announcement -> keying the P4 shorts")
            probe = getattr(self.peer, "p4_probe", None)
            if probe is not None:
                probe.trigger_word = "P1 phase-jump acceptance"
            # Before the ARQ's callback, so the repeat of packet 1 never airs.
            self.peer.send_p4_entry_packet(b"", 0)
            return self.waiting_for_p4
        # k0003 1453.484 -> CS1 1454.520 -> v7: P1 acceptance owns entry.
        # K4MSU-40 12-16 20:54Z keeps CS4 past twelve requests; no tape or
        # turn-table row authorizes P4 entry from their count (rules 2/3 are P4).
        if self._first_packet_requests == self.p1_robust_stall:
            self.log(f"first P1 packet still unacknowledged after "
                     f"{self._first_packet_requests} request observations; continuing P1")
        return False

    @property
    def setup_unconfirmed(self) -> bool:
        """The link's upgrade has no answer yet: an unconfirmed entry.
        Host text cannot move in it, so L reports link setup."""
        return (self._robust_link_owed
                or self.protocol is not Protocol.PACTOR1
                and (self.arq.entry_pending or self._uninvited_entry))

    def acknowledged(self, n: int) -> None:
        # k0003's CS1 accepts the announcement into P4; stock reference facts
        # §2 QRT acknowledgement ends P1 and cannot grant a new opening.
        if n == 1 and self.p4_after_first_ack and not self.arq.terminal_pending:
            self.peer.send_p4_entry_packet(b"", 0)
        k, due = divmod(n, self.supervisor_every)
        if due or not 0 < k <= len(self.supervisor_schedule):
            return
        block = compress.supervisor_block(self.supervisor_schedule[k - 1])
        tx = f"supervisor tx: {chr(block[1])} {block[2:-1].decode()}".rstrip()
        self.log(f"{tx} (cycle {n})")
        self.arq.on_host_supervisor(block)

    def deliver(self, blob: bytes) -> None:
        if self._p4_sf8_admit is not None and not self._p4_sf8_admit():
            raise P4LateFrame
        self.rcvd_total += len(blob)
        if self._caller_line is not None:
            # A cipher's setup makes the announcement longer than one packet, and
            # its rest can follow our grant into a higher level.
            if (self.protocol is Protocol.PACTOR1 or not self._caller_digit
                    or self.arq.cipher is not None and self._caller_line):
                blob = self._take_caller(blob)
                if not blob:
                    return
            else:
                # A link we followed into a higher level: its announcement
                # went by before we were listening.
                self._caller_line = None
                self._link_established(self.arq.dxcall)
        self._cipher_text = self.arq.cipher is not None
        if self.app is not None:
            answered = getattr(self.app, "answered", 0)
            self.app.on_link_data(blob)
            if getattr(self.app, "answered", 0) > answered:
                self.arq.confirm_retained()
        else:
            self._queue_host_output(self.channel(self.ptchn).rx, blob)
        # The channel buffer serves a hostmode client; an onair session has none,
        # so without this line received data reached nobody -- a link could carry
        # a whole message and the operator never saw a byte of it. The link layer
        # has already decoded the wire coding, so this is the message itself.
        self.log(f"rx data {len(blob)}B: {blob.decode('cp437')!r}")

    def _take_caller(self, blob: bytes) -> bytes:
        """Read the caller's call off its first line; return what follows it.

        The level digit is dropped, the rest upper-cased and cut to eight
        characters, and a line with two or fewer ends the link, as in SCS's
        firmware. The line itself is the modem's and never reaches the host.
        """
        line, cr, rest = blob.partition(b"\r")
        self._caller_line += line
        cipher = self.arq.cipher
        if cipher is not None and cipher.active and not (self._caller_line.isascii()
                                                and self._caller_line.decode("ascii").isprintable()):
            cipher.error = ("the first packet names no caller: the other station's key "
                            "is not this one, or its link is in the clear")
            return b""
        if not cr:
            return b""
        call = self._caller_line[int(self._caller_digit):][:8].decode("latin-1").upper()
        self._caller_line = None
        if len(call) < 3:
            self.log(f"first line names no caller ({call!r}) -> disconnect")
            self.arq.on_host_disconnect()
            return b""
        self.arq.dxcall = call
        self._link_established(call)
        return rest

    def buffer(self, nbytes: int) -> None:
        # RF queue size includes escapes and protocol bytes. Only the explicit
        # payload_confirmed callback may credit %T or delayed sent echoes.
        self._txbuf = nbytes + sum(map(len, self.arq.payload_ledger.waiting))

    def log(self, msg: str) -> None:
        self.log_lines.append(msg)


# --------------------------------------------------------------------------- #
# A stand-in remote station, until the PACTOR-3 transmitter lands.

class SimPeer:
    """A remote station on an ideal channel: a second :class:`PactorArq` at the
    far end, decoding what we send and answering with real control signals.

    `reply` is the far end's application: what it returns is short-circuited into
    the host's receive queue, which keeps a request/response test one-directional
    and cheap. :meth:`send` is the honest path -- the far end queues the data on
    its own link layer and transmits it once it holds the channel, so a test can
    drive a real changeover in both directions.
    """

    def __init__(self, reply=None, greeting: bytes = b""):
        self.host: Optional[PtcHost] = None
        self.received = bytearray()
        self.reply = reply                  # callable(bytes) -> bytes | None
        self.greeting = greeting            # sent once the far end sees the link
        self._far = PactorArq(_FarIO(self))
        self._far.on_host_listen(True)
        self._to_far: list[tuple] = []
        self._to_near: list[tuple] = []
        self.controls: dict[str, int] = {}  # logical simulation, no audio output
        self.unproto: list[tuple[bytes, int, int]] = []   # (data, baud, copies) per keyed job

    def attach(self, host: PtcHost) -> None:
        self.host = host

    def set_host_control(self, name: str, value: int) -> None:
        self.controls[name] = value

    def get_host_control(self, name: str) -> int:
        if name == 'CWSPEED':
            return self.controls.get(name, 160)
        if name == 'CSDELAY':
            return self.controls.get(name, 5)
        raise ValueError(f'unsupported simulator control {name}')

    def begin_scan_hold(self) -> bool:
        # A queued receive/connect is already owner work, not idle standby.
        return not self._to_near and not self._to_far

    def end_scan_hold(self) -> None:
        pass

    @property
    def role(self) -> Optional[str]:
        return self._far.role

    def send(self, blob: bytes) -> None:
        """Queue data at the far end, to go out when it holds the channel."""
        self._far.on_host_data(blob)

    def breakin(self) -> None:
        """Far end grabs the channel (CS3)."""
        self._far.on_host_breakin()

    def over(self) -> None:
        """Far end hands the channel back once its buffer is confirmed."""
        self._far.on_host_over()

    @property
    def sending(self) -> bool:
        """Bytes still queued or in flight at the far end."""
        return bool(self._far._outbuf) or self._far._inflight is not None

    def connect_burst(self, mycall, dxcall):
        self._to_far.append(("connect", (mycall, dxcall,
                                         self.host.arq.connect_variant)))

    def send_packet(self, sl, payload, status, breakin=False):
        # The physical header describes this emission; status requests the next.
        self._to_far.append(("packet", (sl, payload, status, True, breakin,
                                        None, self.host.arq.cycle_long)))

    def send_cs(self, cs_index):
        self._to_far.append(("cs", (cs_index,)))

    def send_unproto(self, data, baud, copies, *, robust=True):
        self.unproto.append((data, baud, copies))

    def p3_slot_keyed(self) -> bool | None:
        return None

    def cycle(self) -> None:
        """Clock the far end's cycle grid, then settle the exchange."""
        self._far.on_cycle()
        self.pump()

    def pump(self) -> None:
        for _ in range(200):
            if not (self._to_far or self._to_near):
                return
            for queue, fsm in ((self._to_far, self._far), (self._to_near, self.host.arq)):
                while queue:
                    kind, args = queue.pop(0)
                    getattr(fsm, {"connect": "on_rx_connect", "packet": "on_rx_packet",
                                  "cs": "on_rx_cs"}[kind])(*args)
        raise RuntimeError("SimPeer did not settle")

    def _far_connected(self) -> None:
        if self.greeting:
            self.host.deliver(self.greeting)

    def _far_delivered(self, blob: bytes) -> None:
        self.received += blob
        if self.reply is not None:
            answer = self.reply(blob)
            if answer:
                self.host.deliver(answer)


class _FarIO(ArqIO):
    def __init__(self, peer: SimPeer):
        self.peer = peer

    def connect_burst(self, mycall, dxcall):
        self.peer._to_near.append(("connect", (mycall, dxcall,
                                               self.peer._far.connect_variant)))

    def send_packet(self, sl, payload, status, breakin=False):
        self.peer._to_near.append(("packet", (sl, payload, status, True, breakin,
                                             None, self.peer._far.cycle_long)))

    def send_cs(self, cs_index):
        self.peer._to_near.append(("cs", (cs_index,)))

    def connected(self, mycall, dxcall):
        self.peer._far_connected()

    def deliver(self, blob):
        self.peer._far_delivered(blob)


# --------------------------------------------------------------------------- #
# Serial front end

def serve(host: PtcHost, device: Optional[str] = None, *,
          verbose: bool = True, stop_event=None,
          on_ready: Optional[Callable[[str], None]] = None,
          output_limit: int = 256 * 1024, drain_timeout: float = 30.0) -> None:
    """Serve one trusted, exclusive serial attachment until closed or stopped.

    The PTY is a local Unix endpoint, not a Windows COM implementation. After
    the first client bytes, closing its last descriptor retires this endpoint;
    callers create a fresh endpoint for another attachment. The owner never
    blocks on host output, and missed wall-clock slots age once without
    replaying historical transmissions. This demo clock is not the production
    station's sample-clock driver.
    """
    from .serial_endpoint import PtcSerialEndpoint

    endpoint = PtcSerialEndpoint(host, output_limit=output_limit,
                                 drain_timeout=drain_timeout)
    try:
        name = endpoint.open(device)
        if verbose:
            print(f"PTC-IIIusb (fw {FIRMWARE}) on {name}   MYCALL {host.mycall} "
                  f"PTCHN {host.ptchn}", flush=True)
        slot = host.arq.slot_s
        next_tick = time.monotonic() + slot
        if on_ready is not None:
            on_ready(name)
        while stop_event is None or not stop_event.is_set():
            now = time.monotonic()
            if not endpoint.service(timeout=max(0.0, min(0.1, next_tick - now))):
                break
            now = time.monotonic()
            if now >= next_tick:
                elapsed = 1 + int((now - next_tick) // slot)
                host.tick(elapsed_ticks=elapsed)
                next_tick += elapsed * slot
                if host.arq.slot_s != slot:
                    slot = host.arq.slot_s
                    next_tick = time.monotonic() + slot
    except KeyboardInterrupt:
        pass
    finally:
        endpoint.close()


def main() -> int:
    """Serve the PTC emulation on a pty. A named function so it can be a console
    script; `python -m hfmodem.shrike.ptc` still reaches it through the block below."""
    import argparse

    ap = argparse.ArgumentParser(description="shrike as an SCS PTC-IIIusb")
    ap.add_argument("--device", help="bind an existing serial device instead of a pty")
    ap.add_argument("--mycall", default="N0CALL")
    ap.add_argument("--cycle", type=float, default=1.25, help="ARQ cycle seconds")
    args = ap.parse_args()

    # The stand-in station greets like a Winlink RMS because, as far as B2F is
    # concerned, it is one: a real answering session out of hfmodem.winlink,
    # so a client on the pty can run an actual mail exchange end to end.
    from ..winlink import B2FSession
    rms = B2FSession("SHRIKE", role="answering", target=args.mycall)
    peer = SimPeer(reply=rms.feed, greeting=rms.start())
    host = PtcHost(peer, mycall=args.mycall)
    host.arq.cfg.cycle_s = args.cycle
    serve(host, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
